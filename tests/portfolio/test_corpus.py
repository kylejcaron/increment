"""Portable evidence from actual native experiment results."""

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


def _experiment(eid, arms, *, small=False):
    # Each individual-arm sample covariance is [[2, 1], [1, 4]].
    u = sqrt(1.5) * np.array([-1, -1, 1, 1])
    v = u / 2 + sqrt(2.625) * np.array([-1, 1, -1, 1])
    paired_rows = list(zip(u, v, strict=True))
    if small:
        paired_rows = [paired_rows[0], paired_rows[-1]]
    rows = []
    for arm, (x, y) in arms.items():
        for dx, dy in paired_rows:
            rows.append((len(rows), arm, x + dx, y + dy))
    frame = pd.DataFrame(rows, columns=["unit", "arm", "quality", "spend"])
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


def test_corpus_round_trip_preserves_native_effects_and_an_unrun_trial():
    from increment.portfolio import EvidenceCorpus, TrialEvidence

    experiment, reader = _experiment("observed", {"C": (0, 0), "A": (0, -2), "B": (-3, 0)})
    try:
        paired = capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("spend", "quality"))
        )
    finally:
        reader.close()
    observed = TrialEvidence.capture(
        _registration("observed", paired.run.manifest_hash), paired.run, joint=paired
    )
    missing = TrialEvidence(
        registration=_registration("missing", None, version=None),
        unavailable_reason="cancelled before readout",
    )
    replayed = EvidenceCorpus.from_json(
        EvidenceCorpus(trials=(observed, missing), selection="outcome_independent").to_json()
    )
    assert replayed.trials[0].unavailable_reason == "cancelled before readout"
    assert replayed.trials[0].registration.expected_manifest is None
    kept = replayed.trials[1]
    assert kept.registration.definition_version == "catalog-v1"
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
