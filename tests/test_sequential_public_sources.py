"""Bernoulli decisions, portable replay, and immutable source continuation."""

from datetime import date, timedelta
from fractions import Fraction
from typing import Any, cast

import pytest

from increment import (
    View,
    artifacts,
    from_definitions,
    from_frame,
    from_moments,
    from_unit_day_artifact,
    workflows,
)
from increment.artifacts import publish_unit_day_artifact
from increment.breakout.estimates import LiftEstimates
from increment.errors import CapabilityError, InvalidRequestError
from increment.estimators import SequentialCompliancePolicy, SequentialRegistration
from increment.frame import MetricSpec, synthesise_metric
from increment.results import LiftEstimate
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan, ExperimentMetric, InferenceSpec
from increment.sequential_source import (
    frame_observation_mapping,
    native_observation_mapping,
    sequential_definition_id,
)
from increment.workflows import experiment_definition, export_moments, sequential_snapshot
from tests.analysis_factory import bound_source, held_source, make_binding, view_readout
from tests.sequential_cases import registration


def _assert_cross_source_readouts_equal(left, right):
    identity_fields = {"source_snapshot_id", "family_id"}
    assert [row.model_dump(exclude=identity_fields) for row in left] == [
        row.model_dump(exclude=identity_fields) for row in right
    ]
    assert [row.source_snapshot_id for row in left] != [row.source_snapshot_id for row in right]


def _plan(specs, law, *, cells=None, date=None, exposure_date="exposure", design=None):
    design = design if design is not None else Randomized(control_group="control")
    base = registration(law, cells=cells)
    reg = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "definitions_id": sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                design,
                transformations=specs,
                source_mapping=frame_observation_mapping(
                    unit="unit", group="arm", date=date, exposure_date=exposure_date
                ),
            ),
        }
    )
    return AnalysisPlan(
        primary="outcome", inference=InferenceSpec(kind="always_valid", registration=reg)
    )


def gaussian_plan(
    specs,
    *,
    law="gaussian",
    cells=None,
    source_id="frame",
    alpha=0.05,
    q=0.10,
    secondaries=None,
    unit="user_id",
    group="variant",
    date=None,
    exposure_date="exposure",
):
    """Registered test declarations, independent of all observed values."""
    from fractions import Fraction

    from increment.estimators import SequentialCell

    design = Randomized(control_group="control")
    base = registration(law)
    models = tuple(base.models[0].model_copy(update={"metric": spec.name}) for spec in specs)
    reg = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "source_id": source_id,
            "models": models,
            "q": Fraction(q),
            "definitions_id": sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                design,
                transformations=specs,
                source_mapping=frame_observation_mapping(
                    unit=unit, group=group, date=date, exposure_date=exposure_date
                ),
            ),
            "roster": cells
            if cells is not None
            else tuple(
                SequentialCell(
                    metric=spec.name,
                    group_id="treatment",
                    family=True,
                    alpha=Fraction(alpha),
                )
                for spec in specs
            ),
        }
    )
    return AnalysisPlan(
        alpha=alpha,
        q=q,
        secondaries=secondaries or [spec.name for spec in specs],
        inference=InferenceSpec(kind="always_valid", registration=reg),
    )


def _frame(c, t, *, offset=0):
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "unit": f"{offset + i:08d}-{arm}",
                "arm": arm,
                "outcome": value,
                "exposure": offset + i,
            }
            for i, pair in enumerate(zip(c, t, strict=True))
            for arm, value in zip(("control", "treatment"), pair, strict=True)
        ]
    )


def _analysis(frame, specs, plan):
    return from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )


def _summary_pair(frame, specs, plan):

    return from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )


def _row(analysis: tuple[Any, Any]):
    rows = view_readout(*analysis)
    assert isinstance(rows, LiftEstimates)
    assert {row.multiplicity_status for row in rows} == {"declared_plan"}
    return rows[0]


def test_sequential_readout_refuses_execution_context_before_evidence_read():
    from increment.evidence import EvidenceScope
    from increment.kernel.context import EvidenceExecutionContext
    from increment.readouts import run
    from increment.readouts._provider import native_scope_provider

    specs = [MetricSpec(name="outcome", type="conversion")]
    _, resolver = _analysis(_frame([0, 1] * 20, [1, 1] * 20), specs, _plan(specs, "bernoulli"))
    source = cast(Any, held_source(resolver))
    context = EvidenceExecutionContext(
        native_scope_provider(source),
        EvidenceScope(metrics=tuple(source.context.metrics), configs=tuple(source.context.configs)),
        run_id="sequential-borrow",
    )
    context.close()
    try:
        with pytest.raises(InvalidRequestError) as refused:
            run(source, execution_context=context)
        assert refused.value.code == "kernel.context.closed"
    finally:
        resolver.close()


def test_boolean_sequential_checkpoint_reloads_from_moments_with_bool_control(tmp_path):
    import pyarrow.parquet as pq

    specs = [MetricSpec(name="outcome", type="conversion")]
    design = Randomized(control_group="true")
    base = registration("bernoulli")
    source_mapping = frame_observation_mapping(unit="unit", group="arm", exposure_date="exposure")
    legacy = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "control_group": "true",
            "roster": [
                {**base.roster[0].model_dump(), "group_id": "false"},
            ],
            "definitions_id": sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                design,
                transformations=specs,
                source_mapping=source_mapping,
            ),
        }
    )
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", registration=legacy),
    )
    frame = _frame([0, 1] * 24, [1, 1] * 24)
    frame["arm"] = frame["arm"].map({"control": True, "treatment": False})
    analysis_experiment, analysis_resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=design,
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    snapshot = sequential_snapshot(analysis_experiment, analysis_resolver)
    path = tmp_path / "boolean-checkpoint.parquet"
    export_moments(analysis_experiment, analysis_resolver, path)
    payload = pq.read_table(path).to_pylist()
    assert "group_id" not in payload[0]
    replay_experiment, replay_resolver = from_moments(payload, metrics=specs, control=True)
    assert sequential_snapshot(replay_experiment, replay_resolver) == snapshot


def test_registered_whole_window_family_scope_reports_registration_q():
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = gaussian_plan(
        specs, law="bernoulli", q=0.2, source_id="experiment", unit="unit", group="arm"
    )
    experiment, resolver = _analysis(_frame([0, 1] * 20, [1, 1] * 20), specs, plan)

    rows = view_readout(experiment, resolver)
    assert rows.metadata.scope.families
    registration_q = float(plan.inference.registration.q)
    assert all(row.family_q == registration_q for row in rows)
    assert all(
        scope.family.q == registration_q
        for scope in rows.metadata.scope.families
        if scope.family is not None
    )


def _registered_uptake_family(*, panel=False, inference="always_valid", **plan_fields):
    """An encouragement run whose compliance policy registers the uptake cell in the family.

    Uptake is 24/96 in control and 72/96 in treatment; ``s`` is 48/96 in each arm. A
    ``panel`` run exposes every unit on one day and captures its as-of checkpoint two
    weeks later, after every two-day window has closed. Under ``asymptotic_mean``
    inference ``s`` is a scalar mean beside the exact Bernoulli uptake cell.
    """
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24).rename(columns={"outcome": "clicked"})
    frame["s"] = frame["exposure"] % 2
    window = 2 if panel else None
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked", window_days=window),
        exclusion_restriction=ExclusionRestriction(justification="the prompt acts through clicks"),
        allocation={"control": 0.5, "treatment": 0.5},
    )
    plan = AnalysisPlan(
        q=0.1,
        inference=InferenceSpec(kind=inference),
        compliance=SequentialCompliancePolicy(alpha=Fraction(1, 20), family=True),
        **plan_fields,
    )
    start = date(2025, 1, 1)
    layout: dict[str, Any] = {"shape": "summary", "exposure_date": "exposure"}
    capture: dict[str, Any] = {}
    if panel:
        frame["day"] = frame["exposed"] = start
        layout = {
            "shape": "panel",
            "date": "day",
            "exposure_date": "exposed",
            "observation_end": start + timedelta(days=20),
        }
        capture = {"as_of": start + timedelta(days=14)}
    experiment, resolver = from_frame(
        frame,
        unit="unit",
        group="arm",
        metrics=[MetricSpec(name="s", type="conversion", window_days=window)],
        design=design,
        uptake="clicked",
        plan=plan,
        **layout,
    )
    workflows.capture_sequential(experiment, resolver, finalized=True, **capture)
    return experiment, resolver


@pytest.mark.parametrize("estimands", [("itt",), ("compliance",)])
def test_registered_asof_family_lists_the_members_a_request_leaves_out(estimands):
    experiment, resolver = _registered_uptake_family(panel=True, secondaries=["s"])
    rows = view_readout(
        experiment,
        resolver,
        View(view="asof", grain="asof", completion_policy=True),
        estimands=estimands,
    )

    (row,) = rows
    assert row.estimand == estimands[0]
    (family,) = [scope for scope in rows.metadata.scope.families if scope.name == "secondary"]
    assert {(cell.metric, cell.estimand, cell.ds) for cell in family.members} == {
        ("s", "itt", row.ds),
        ("uptake", "compliance", row.ds),
    }
    assert row.family_id == family.family_id
    # The look's e-BH at q = 0.1 over m = 2 selects R = 1, the uptake cell: q * R / m.
    assert row.family_threshold == pytest.approx(0.1 * 1 / len(family.members))


def test_registered_uptake_cell_is_a_member_of_the_secondary_family():
    from math import log

    from scipy.special import betaln

    rows = view_readout(
        *_registered_uptake_family(secondaries=["s"]), estimands=("itt", "compliance")
    )

    (family,) = [scope for scope in rows.metadata.scope.families if scope.name == "secondary"]
    assert {(cell.metric, cell.group_id, cell.estimand) for cell in family.members} == {
        ("s", "treatment", "itt"),
        ("uptake", "treatment", "compliance"),
    }
    uptake, s = (next(row for row in rows if row.metric == name) for name in ("uptake", "s"))
    # e-BH at q = 0.1 over m = 2: log e 20.70 clears log(2 / 0.1) at k = 1, and log e -4.13
    # misses log(2 / 0.2) at k = 2, so R = 1.
    assert float(uptake.require_exact_sequential_result().log_e) == pytest.approx(
        betaln(25, 73) + betaln(73, 25) + 192 * log(2), abs=1e-10
    )
    assert float(s.require_exact_sequential_result().log_e) == pytest.approx(
        2 * betaln(49, 49) + 192 * log(2), abs=1e-10
    )
    for row in (uptake, s):
        assert row.family_id == family.family_id
        assert row.family_size == len(family.members) == 2
        assert row.family_threshold == pytest.approx(0.1 * 1 / 2)
    assert (uptake.family_procedure, uptake.family_q) == ("e_bh", 0.1)
    assert uptake.multiplicity_status == "declared_plan"
    assert (uptake.discovery, s.discovery) == (True, False)


@pytest.mark.parametrize("inference", ["always_valid", "asymptotic_mean"])
def test_registered_uptake_cell_without_secondaries_is_a_one_member_family(inference):
    rows = view_readout(
        *_registered_uptake_family(primary="s", inference=inference),
        estimands=("itt", "compliance"),
    )

    (family,) = [scope for scope in rows.metadata.scope.families if scope.name == "secondary"]
    assert [(cell.metric, cell.estimand) for cell in family.members] == [("uptake", "compliance")]
    uptake = next(row for row in rows if row.metric == "uptake")
    assert uptake.family_id == family.family_id
    assert uptake.family_size == len(family.members) == 1
    # e-BH at q = 0.1 over m = 1: log e 20.70 clears log(1 / 0.1), so R = 1.
    assert uptake.family_threshold == pytest.approx(0.1)
    assert (uptake.family_procedure, uptake.family_q, uptake.discovery) == ("e_bh", 0.1, True)
    # The one member is the exact Bernoulli uptake cell, whatever law the primary has.
    assert uptake.family_guarantee == "finite_sample"
    assert family.family is not None and family.family.validity_regime == "finite_sample"


def test_family_with_a_registered_uptake_cell_decides_after_reopen(tmp_path):
    from increment import run
    from increment.decide import decide
    from increment.store import ParquetResultsStore, Run

    experiment, resolver = _registered_uptake_family(secondaries=["s"])
    saved = cast(Run, run(experiment, resolver, estimands=("itt", "compliance")).run)
    store = ParquetResultsStore(tmp_path)
    store.put(saved)
    handle = store.open_run(saved.experiment_id, saved.analysis_spec_hash, saved.run_id)

    decisions = decide(handle, experiment.registration)

    metric_of = {cell.identity.hash(): cell.identity.key.metric for cell in handle.envelope().cells}
    (family,) = [family for family in decisions.families if family.procedure == "e_bh"]
    members = {metric_of[member.identity_hash]: member for member in family.members}
    assert members.keys() == {"s", "uptake"}
    assert (members["s"].status, members["s"].discovery) == ("retain", False)
    assert members["uptake"].status == "not_evaluated"
    assert members["uptake"].reason_codes == ("decision.not_evaluated.monitoring_view",)
    assert members["uptake"].discovery is True
    # The uptake cell's discovery is one of the family's R = 1 rejections.
    assert family.status == "reject"


def test_asof_family_of_a_registered_uptake_cell_alone_is_not_decided():
    from dataclasses import replace

    from increment import run

    experiment, resolver = _registered_uptake_family(panel=True, primary="s")
    asof = View(view="asof", grain="asof", completion_policy=True)

    result = run(replace(experiment, views=(asof,)), resolver, estimands=("itt", "compliance"))

    (family,) = [family for family in result.decisions.families if family.procedure == "e_bh"]
    (uptake,) = family.members
    # The look's e-BH over m = 1 selects the uptake cell, but an as-of look only monitors.
    assert uptake.discovery is True
    assert family.status == "not_evaluated"


def test_explicit_view_corrections_are_unchanged():
    from increment.decision import MultiplicityFamily
    from increment.semantics.models import MultiplicitySpec

    asof = MultiplicityFamily(name="asof", axes=("metric", "arm"))
    unadjusted_breakout = MultiplicityFamily(name="breakout", axes=("metric", "arm", "segment"))
    corrected_breakout = MultiplicityFamily(
        name="breakout",
        correction="e_bh",
        q=0.1,
        axes=("metric", "arm", "segment"),
        guarantee="fdr",
    )
    for view_fields, expected in (
        ({}, (asof, corrected_breakout, unadjusted_breakout)),
        (
            {"view_multiplicity": MultiplicitySpec(correction="none")},
            (asof, unadjusted_breakout, unadjusted_breakout),
        ),
    ):
        _, resolver = _registered_uptake_family(secondaries=["s"], **view_fields)
        policies = cast(Any, held_source(resolver)).context.plan.view_policies
        assert (
            policies.asof,
            policies.randomized_breakout,
            policies.encouragement_breakout,
        ) == expected


@pytest.mark.slow
@pytest.mark.parametrize(
    "law,c,t",
    [
        ("bernoulli", [0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24),
    ],
)
def test_frame_current_wire_and_moments_replay_same_actual_decision(tmp_path, law, c, t):
    import pandas as pd
    import pyarrow.parquet as pq

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, law)
    frame = _frame(c, t)
    analysis = _analysis(frame, specs, plan)
    original = _row(analysis)
    assert original.stat_sig()
    assert original.require_lift().value > 0
    lower = original.require_sequential_result().bounds.lower
    assert lower is not None and lower > 1

    # Mutating caller data cannot rewrite the captured exact observations.
    frame.loc[:, "outcome"] = 0
    assert _row(analysis).require_sequential_result() == original.require_sequential_result()
    snapshot = sequential_snapshot(*analysis)
    assert workflows.capture_sequential(*analysis, finalized=True, previous=snapshot) == snapshot

    path = tmp_path / "checkpoint.parquet"
    export_moments(*analysis, path=path)
    payload = pq.read_table(path).to_pylist()
    assert payload[0]["moments_format"] == 10
    assert '"wire_version":5' in payload[0]["decision_plan"]
    legacy_payload = [dict(payload[0], moments_format=8)]
    with pytest.raises(CapabilityError) as legacy:
        from_moments(legacy_payload, metrics=specs, control="control")
    assert legacy.value.code == "sequential.continuation.legacy"
    replay = from_moments(payload, metrics=specs, control="control")
    assert sequential_snapshot(*replay) == snapshot
    replayed = _row(replay)
    assert replayed.require_sequential_result() == original.require_sequential_result()
    assert replayed.source_snapshot_id == original.source_snapshot_id
    assert replayed.family_id == original.family_id
    previous_format = [dict(payload[0], moments_format=9)]
    previous_format[0].pop("source_identity")
    previous_replay = from_moments(previous_format, metrics=specs, control="control")
    try:
        previous_snapshot = sequential_snapshot(*previous_replay)
        assert previous_snapshot == snapshot
        previous_result = _row(previous_replay)
        assert previous_result.require_sequential_result() == original.require_sequential_result()
        assert previous_result.source_snapshot_id != original.source_snapshot_id
    finally:
        previous_replay[1].close()
    projected = view_readout(*replay).to_frame(backend="pandas")
    assert isinstance(projected, pd.DataFrame)
    assert projected["sequential_log_e"].iloc[0] == pytest.approx(
        float(original.require_exact_sequential_result().log_e), rel=1e-15
    )
    assert projected["sequential_lower"].iloc[0] > 0
    assert projected["lift"].iloc[0] > 0


def test_sequential_frame_columns_are_numeric():
    import polars as pl

    from increment import run

    specs = [MetricSpec(name="outcome", type="conversion")]
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24)
    frame["segment"] = ["x", "x", "y", "y"] * (len(frame) // 4)

    def build(inference):
        return from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=design,
            metrics=specs,
            plan=AnalysisPlan(primary="outcome", inference=inference),
            exposure_date="exposure",
        )

    result = run(*build(InferenceSpec(kind="always_valid")))
    projected = result.to_frame(backend="polars")
    rows = result.readout()
    assert isinstance(projected, pl.DataFrame) and isinstance(rows, LiftEstimates)
    sequential = rows[0].require_exact_sequential_result()
    assert projected.schema["sequential_log_e"] == pl.Float64
    assert projected.schema["sequential_alpha"] == pl.Float64
    assert projected["sequential_log_e"][0] == pytest.approx(float(sequential.log_e), rel=1e-15)
    assert projected["sequential_alpha"][0] == pytest.approx(float(sequential.bounds.alpha))

    experiment, reader = build(InferenceSpec(kind="always_valid", segments={"segment": ("x", "y")}))
    breakout = View(view="breakout", grain="total")
    segmented = run(experiment.with_views(breakout), reader, views=[breakout])
    projected = segmented.to_frame(backend="polars")
    assert isinstance(projected, pl.DataFrame)
    assert projected.schema["sequential_log_e"] == pl.Float64
    assert projected.schema["sequential_alpha"] == pl.Float64


def test_checkpoint_export_preserves_captured_assignment_counts_and_omits_legacy_counts(
    tmp_path,
):
    import json

    import pyarrow.parquet as pq

    from increment.estimators import capture_sequential_snapshot
    from increment.semantics.design import Randomized
    from increment.sources import ASSIGNMENT_COUNTS_FIELD, MomentsSource, export_source_moments

    specs = [MetricSpec(name="outcome", type="conversion")]
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    frame = _frame([0, 1] * 24, [1, 1] * 24)
    analysis = _analysis(frame, specs, _plan(specs, "bernoulli"))
    _row(analysis)
    snapshot = sequential_snapshot(*analysis)
    assert snapshot.assignment_counts == {"control": 48, "treatment": 48}

    path = tmp_path / "checkpoint-counts.parquet"
    export_moments(*analysis, path=path)
    payload = pq.read_table(path).to_pylist()
    assert json.loads(payload[0][ASSIGNMENT_COUNTS_FIELD]) == {
        "control": 48,
        "treatment": 48,
    }
    replay_experiment, replay_resolver = from_moments(payload, metrics=specs, design=design)
    assert (
        sequential_snapshot(replay_experiment, replay_resolver).assignment_counts
        == snapshot.assignment_counts
    )

    legacy_snapshot = capture_sequential_snapshot(
        snapshot.registration,
        [
            {
                "unit_id": row["unit"],
                "group_id": row["arm"],
                "values": {"outcome": row["outcome"]},
                "segments": {},
            }
            for row in frame.to_dict(orient="records")
        ],
        source_id=snapshot.registration.source_id,
        definitions_id=snapshot.registration.definitions_id,
        finalized=True,
        reveal_cursor=snapshot.reveal_cursor,
    )
    payload[0]["sequential_snapshot"] = legacy_snapshot.model_dump_json()
    payload[0].pop(ASSIGNMENT_COUNTS_FIELD, None)
    legacy_source = MomentsSource(
        payload,
        metrics=workflows.metrics(*analysis),
        study_id=str(payload[0]["experiment_id"]),
        design=design,
    )
    legacy_path = tmp_path / "legacy-checkpoint-counts.parquet"
    export_source_moments(legacy_source, legacy_path, observational_refusal=lambda _metric: None)
    legacy_wire = pq.read_table(legacy_path).to_pylist()
    assert ASSIGNMENT_COUNTS_FIELD not in legacy_wire[0]

    legacy_replay_experiment, legacy_replay_resolver = from_moments(
        legacy_wire, metrics=specs, design=design
    )
    legacy_results = view_readout(legacy_replay_experiment, legacy_replay_resolver)
    assert legacy_results.metadata is not None
    integrity = next(iter(legacy_results.metadata.scope.by_source.values())).integrity[0]
    assert integrity.status == "not_checked_missing_counts"


@pytest.mark.parametrize(
    ("moments_format", "replays"),
    [
        pytest.param(10, False, id="current-format-refuses"),
        pytest.param(9, True, id="legacy-format-replays"),
    ],
)
def test_checkpoint_stamp_over_snapshot_without_counts_follows_moments_format(
    tmp_path, moments_format, replays
):
    import pyarrow.parquet as pq

    from increment.estimators import capture_sequential_snapshot
    from increment.semantics.design import Randomized
    from increment.sources import ASSIGNMENT_COUNTS_FIELD, SOURCE_IDENTITY_FIELD

    specs = [MetricSpec(name="outcome", type="conversion")]
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    frame = _frame([0, 1] * 24, [1, 1] * 24)
    analysis = _analysis(frame, specs, _plan(specs, "bernoulli"))
    _row(analysis)
    snapshot = sequential_snapshot(*analysis)
    path = tmp_path / "stamped-without-snapshot-counts.parquet"
    export_moments(*analysis, path=path)
    payload = pq.read_table(path).to_pylist()
    assert payload[0][ASSIGNMENT_COUNTS_FIELD] is not None

    countless_snapshot = capture_sequential_snapshot(
        snapshot.registration,
        [
            {
                "unit_id": row["unit"],
                "group_id": row["arm"],
                "values": {"outcome": row["outcome"]},
                "segments": {},
            }
            for row in frame.to_dict(orient="records")
        ],
        source_id=snapshot.registration.source_id,
        definitions_id=snapshot.registration.definitions_id,
        finalized=True,
        reveal_cursor=snapshot.reveal_cursor,
    )
    payload[0]["sequential_snapshot"] = countless_snapshot.model_dump_json()
    payload[0]["moments_format"] = moments_format
    if replays:
        payload[0].pop(SOURCE_IDENTITY_FIELD, None)

    if not replays:
        with pytest.raises(CapabilityError) as refused:
            from_moments(payload, metrics=specs, design=design)
        assert refused.value.code == "sequential.source.invalid"
        return

    replay_experiment, replay_resolver = from_moments(payload, metrics=specs, design=design)
    assert sequential_snapshot(replay_experiment, replay_resolver).assignment_counts is None
    readout = view_readout(replay_experiment, replay_resolver)
    assert readout.metadata is not None
    integrity = next(iter(readout.metadata.scope.by_source.values())).integrity[0]
    assert integrity.status == "not_checked_missing_counts"


def _accounted_checkpoint_payload(tmp_path):
    """A registered checkpoint of 20/20 assigned units plus two unassigned audit units."""
    import pandas as pd
    import pyarrow.parquet as pq

    from increment.sources import UNASSIGNED_LABEL
    from tests.binary_sequential_cases import ROUTES, unit_rows

    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    rows = unit_rows(seed=17, n=20)
    enrollment = rows[0]["enrollment"]
    rows += [
        {"user_id": f"unassigned-{i}", "variant": None, "purchase": 0, "enrollment": enrollment}
        for i in (1, 2)
    ]
    specs = [MetricSpec(name="purchase", type="conversion")]
    analysis = from_frame(
        pd.DataFrame(rows),
        shape="summary",
        unit="user_id",
        group="variant",
        design=design,
        on_unassigned="exclude",
        metrics=specs,
        plan=AnalysisPlan(primary="purchase", inference=ROUTES["always_valid"].inference),
        experiment_id="exp",
        exposure_date="enrollment",
    )
    snapshot = sequential_snapshot(*analysis)
    assert snapshot.assignment_counts == {"control": 20, "treatment": 20, UNASSIGNED_LABEL: 2}
    path = tmp_path / "accounted-checkpoint.parquet"
    export_moments(*analysis, path=path)
    payload = pq.read_table(path).to_pylist()
    return payload, design, specs, snapshot


def test_checkpoint_export_replays_every_captured_assignment_count(tmp_path):
    import json

    from increment.sources import ASSIGNMENT_COUNTS_FIELD

    payload, design, specs, snapshot = _accounted_checkpoint_payload(tmp_path)
    assert json.loads(payload[0][ASSIGNMENT_COUNTS_FIELD]) == dict(snapshot.assignment_counts)

    replay_experiment, replay_resolver = from_moments(payload, metrics=specs, design=design)
    assert cast(Any, held_source(replay_resolver)).unit_counts() == dict(snapshot.assignment_counts)
    assert (
        sequential_snapshot(replay_experiment, replay_resolver).assignment_counts
        == snapshot.assignment_counts
    )


@pytest.mark.parametrize(
    "stamp",
    [
        pytest.param("not json", id="malformed"),
        pytest.param({"control": 21, "treatment": 20}, id="disagrees-with-snapshot"),
        pytest.param({"control": 20, "treatment": 20, "extra": 1}, id="extra-label"),
    ],
)
def test_checkpoint_assignment_stamp_that_disagrees_with_snapshot_is_refused(tmp_path, stamp):
    import json

    from increment.sources import ASSIGNMENT_COUNTS_FIELD

    payload, design, specs, _ = _accounted_checkpoint_payload(tmp_path)
    payload[0][ASSIGNMENT_COUNTS_FIELD] = stamp if isinstance(stamp, str) else json.dumps(stamp)

    with pytest.raises(CapabilityError) as refused:
        from_moments(payload, metrics=specs, design=design)
    assert refused.value.code == "sequential.source.invalid"


def test_checkpoint_arms_only_assignment_stamp_recovers_snapshot_counts(tmp_path):
    """Checkpoints stamped before accounting labels were exported still replay their full counts."""
    import json

    from increment.sources import ASSIGNMENT_COUNTS_FIELD

    payload, design, specs, snapshot = _accounted_checkpoint_payload(tmp_path)
    payload[0][ASSIGNMENT_COUNTS_FIELD] = json.dumps({"control": 20, "treatment": 20})

    replay_experiment, replay_resolver = from_moments(payload, metrics=specs, design=design)
    assert cast(Any, held_source(replay_resolver)).unit_counts() == dict(snapshot.assignment_counts)


def test_checkpoint_without_assignment_stamp_replays_sealed_snapshot_counts(tmp_path):
    from increment.sources import ASSIGNMENT_COUNTS_FIELD

    payload, design, specs, snapshot = _accounted_checkpoint_payload(tmp_path)
    del payload[0][ASSIGNMENT_COUNTS_FIELD]

    replay_experiment, replay_resolver = from_moments(payload, metrics=specs, design=design)
    assert cast(Any, held_source(replay_resolver)).unit_counts() == dict(snapshot.assignment_counts)
    assert (
        sequential_snapshot(replay_experiment, replay_resolver).assignment_counts
        == snapshot.assignment_counts
    )


def test_checkpoint_assignment_counts_are_immutable_after_validation():
    from typing import cast

    specs = [MetricSpec(name="outcome", type="conversion")]
    analysis = _analysis(
        _frame([0, 1] * 24, [1, 1] * 24),
        specs,
        _plan(specs, "bernoulli"),
    )
    _row(analysis)
    snapshot = sequential_snapshot(*analysis)
    with pytest.raises(TypeError):
        cast(dict[str, int], snapshot.assignment_counts)["control"] = 0
    restored = type(snapshot).model_validate_json(snapshot.model_dump_json())
    assert restored.assignment_counts == {"control": 48, "treatment": 48}


def test_continuation_without_new_capture_counts_does_not_reuse_parent_totals():
    from typing import cast

    from increment.estimation.assignment_integrity import assignment_integrity
    from increment.estimators import capture_sequential_snapshot
    from tests.sequential_cases import records

    declaration = registration("bernoulli")
    previous = capture_sequential_snapshot(
        declaration,
        records([0], [1]),
        source_id=declaration.source_id,
        definitions_id=declaration.definitions_id,
        finalized=True,
        assignment_counts={"control": 100, "treatment": 100},
    )
    continued = capture_sequential_snapshot(
        declaration,
        records([0, 0], [1, 1]),
        source_id=declaration.source_id,
        definitions_id=declaration.definitions_id,
        finalized=True,
        previous=previous,
    )
    assert continued.ancestors[-1].assignment_counts == {
        "control": 100,
        "treatment": 100,
    }
    with pytest.raises(TypeError):
        cast(dict[str, int], continued.ancestors[-1].assignment_counts)["control"] = 0
    restored = type(continued).model_validate_json(continued.model_dump_json())
    assert restored.assignment_counts is None
    assert restored.ancestors[-1].assignment_counts == {
        "control": 100,
        "treatment": 100,
    }
    assert continued.assignment_counts is None
    integrity = assignment_integrity(
        Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        continued.assignment_counts,
    )
    assert integrity.status == "not_checked_missing_counts"
    assert integrity.observed is None


@pytest.mark.slow
def test_frame_zero_event_prefix_append_and_rewrite_do_not_reset_process():
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    early = _frame([0] * 4, [0] * 4)
    first = _analysis(early, specs, plan)
    first_row = _row(first)
    assert first_row.lift is None
    assert first_row.require_sequential_result().point_reason
    assert not first_row.stat_sig()
    from increment.tables import estimates_to_readout

    displayed = estimates_to_readout([first_row])[0]
    assert displayed["lift"] is None
    assert displayed["sequential_point_reason"]
    assert displayed["sequential_log_e"] == pytest.approx(
        float(first_row.require_exact_sequential_result().log_e), rel=1e-15
    )
    assert displayed["posterior_prob_favorable"] is None
    assert displayed["stat_sig"] is False
    from increment.result_envelope import ResultCell

    (cell,) = first_row.as_cells()
    assert cell.summary is not None
    assert cell.summary.alpha == pytest.approx(first_row.require_sequential_result().decision_alpha)
    assert cell.summary.reason == first_row.require_sequential_result().point_reason
    # With no events a relative lift is bounded only below, by -100%.
    assert (cell.summary.lower, cell.summary.upper) == (-1.0, None)
    assert cell.summary.intervals == ((-1.0, None),)
    json_cell = ResultCell.from_payload(cell.to_payload())
    (arrow_cell,) = ResultCell.from_arrow(ResultCell.to_arrow([cell]))
    for restored in (json_cell, arrow_cell):
        assert restored.summary is not None
        assert restored.summary.alpha == cell.summary.alpha
        assert restored.summary.reason == cell.summary.reason
        assert restored.summary.intervals == ((-1.0, None),)
    from increment import run

    snapshot = sequential_snapshot(*first)
    later = pd.concat(
        [early, _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24, offset=4)], ignore_index=True
    )
    experiment, resolver = _summary_pair(later, specs, plan)
    linked = sequential_snapshot(experiment, resolver, previous=snapshot)
    assert linked.parent_id == snapshot.prefix_id
    assert linked.arm("outcome", "control").n == 100
    assert _rejects(run(experiment, resolver))
    rewritten = later.copy()
    rewritten.loc[0, "outcome"] = 1
    with pytest.raises(CapabilityError) as raised:
        sequential_snapshot(*_summary_pair(rewritten, specs, plan), previous=snapshot)
    assert raised.value.code == "sequential.continuation.rewrite"


def test_registration_rejected_before_dataframe_protocol_is_touched():
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    reg = plan.inference.registration
    wrong = SequentialRegistration.model_validate({**reg.model_dump(), "source_id": "other"})
    wrong_plan = AnalysisPlan(
        primary="outcome", inference=InferenceSpec(kind="always_valid", registration=wrong)
    )

    class UnreadFrame:
        def __getattribute__(self, name):
            raise AssertionError(f"dataframe was accessed before registration rejection: {name}")

    with pytest.raises(CapabilityError) as raised:
        _analysis(UnreadFrame(), specs, wrong_plan)
    assert raised.value.code == "sequential.source.invalid"


def test_gaussian_frame_registration_refuses_before_dataframe_access():
    specs = [MetricSpec(name="outcome", type="mean")]
    plan = _plan(specs, "gaussian")

    class UnreadFrame:
        def __getattribute__(self, name):
            raise AssertionError(f"dataframe accessed before Gaussian refusal: {name}")

    with pytest.raises(CapabilityError) as raised:
        _analysis(UnreadFrame(), specs, plan)
    assert raised.value.code == "sequential.route.unsupported"


def test_summary_reveal_order_follows_exposure_not_row_order():
    """Rows sorted by outcome must reveal the same sequence as rows in exposure order."""
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24)
    by_outcome = frame.sort_values(["outcome", "unit"], ascending=[False, True], ignore_index=True)
    in_order = _analysis(frame, specs, plan)
    outcome_sorted = _analysis(by_outcome, specs, plan)
    assert sequential_snapshot(*outcome_sorted) == sequential_snapshot(*in_order)
    assert (
        _row(outcome_sorted).require_sequential_result()
        == _row(in_order).require_sequential_result()
    )


def test_summary_reveal_order_ranks_day_labels_numerically():
    """``d10`` follows ``d9``; lexicographic label order would reveal it after ``d1``."""
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24)
    labelled = frame.assign(exposure=[f"d{day}" for day in frame["exposure"]])
    assert sequential_snapshot(*_analysis(labelled, specs, plan)) == sequential_snapshot(
        *_analysis(frame, specs, plan)
    )


def test_sparse_panel_sequential_cohort_and_continuation_match_dense() -> None:
    """Sparse zero events preserve finalized cohorts and continuation state."""
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    registration = plan.inference.registration
    assert registration is not None
    reveal = registration.reveal.model_copy(update={"longest_window_days": 2})
    plan = plan.model_copy(
        update={
            "inference": InferenceSpec(
                kind="always_valid",
                registration=registration.model_copy(update={"reveal": reveal}),
            )
        }
    )
    days = [date(2026, 1, day) for day in range(1, 5)]
    sparse_rows = []
    dense_rows = []
    for unit_index in range(8):
        exposure = days[0] if unit_index % 2 == 0 else days[2]
        event = float(unit_index % 3 == 0)
        for day in days:
            row = {
                "unit": f"u{unit_index}",
                "arm": "control" if unit_index < 4 else "treatment",
                "day": day,
                "exposed": exposure,
                "outcome": event if day == exposure else 0.0,
            }
            dense_rows.append(row)
            if day == exposure:
                sparse_rows.append(row)

    def source(rows):
        return from_frame(
            pd.DataFrame(rows),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            observation_end=days[-1],
            plan=plan,
        )

    sparse = source(sparse_rows)
    dense = source(dense_rows)
    early = [
        workflows.capture_sequential(*analysis, finalized=True, as_of=days[1])
        for analysis in (sparse, dense)
    ]
    assert early[0] == early[1]
    assert len(early[0].records) == 4
    continued = [
        workflows.capture_sequential(*analysis, finalized=True, as_of=days[3], previous=snapshot)
        for analysis, snapshot in zip((sparse, dense), early, strict=True)
    ]
    assert continued[0] == continued[1]
    assert continued[0].parent_id == early[0].prefix_id
    assert len(continued[0].records) == 8
    assert continued[0].states == continued[1].states


def test_panel_capture_clamps_cursor_to_observation_end_and_continues_after_extension():
    """A capture requested after the declared observation end is dated at that end, and a
    source whose end is later extended continues from it."""
    import pandas as pd

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    registration = plan.inference.registration
    assert registration is not None
    reveal = registration.reveal.model_copy(update={"longest_window_days": 2})
    plan = plan.model_copy(
        update={
            "inference": InferenceSpec(
                kind="always_valid",
                registration=registration.model_copy(update={"reveal": reveal}),
            )
        }
    )
    days = [date(2026, 1, day) for day in range(1, 5)]
    rows = []
    for unit_index in range(8):
        exposure = days[0] if unit_index % 2 == 0 else days[2]
        rows.extend(
            {
                "unit": f"u{unit_index}",
                "arm": "control" if unit_index < 4 else "treatment",
                "day": day,
                "exposed": exposure,
                "outcome": float(unit_index % 3 == 0) if day == exposure else 0.0,
            }
            for day in days
        )

    def source(observation_end):
        return from_frame(
            pd.DataFrame(rows),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            observation_end=observation_end,
            plan=plan,
        )

    experiment, resolver = source(days[1])
    for invalid in (1, "not-a-date", date(2026, 1, 1).isoformat() + "T00:00:00+00:00"):
        with pytest.raises(CapabilityError) as raised:
            workflows.capture_sequential(experiment, resolver, finalized=True, as_of=invalid)
        assert raised.value.code == "sequential.source.invalid"
    with pytest.raises(CapabilityError) as unread:
        sequential_snapshot(experiment, resolver)
    assert unread.value.code == "sequential.capture.required"
    snapshot = workflows.capture_sequential(
        experiment, resolver, finalized=True, as_of=days[3].isoformat()
    )
    assert snapshot.reveal_cursor == days[1]
    assert len(snapshot.records) == 4
    assert sorted(state.n for state in snapshot.states) == [2, 2]
    asof = View(view="asof", grain="asof", completion_policy=True)
    (row,) = view_readout(experiment, resolver, asof)
    assert row.ds == days[1]
    continued = workflows.capture_sequential(
        *source(days[3]), finalized=True, as_of=days[3], previous=snapshot
    )
    assert continued.reveal_cursor == days[3]
    assert continued.parent_id == snapshot.prefix_id


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("day_type", ["int64", "uint64"], ids=["signed", "unsigned"])
def test_panel_capture_invalid_numeric_as_of_refuses_without_checkpoint(backend, day_type):
    """Invalid capture days refuse before arithmetic and leave no checkpoint."""
    import numpy as np
    import polars as pl
    import pyarrow as pa

    specs = [MetricSpec(name="outcome", type="conversion", window_days=1)]
    table = pa.table(
        {
            "unit": ["c1", "c1", "t1", "t1"],
            "arm": ["control", "control", "treatment", "treatment"],
            "day": pa.array([0, 1, 0, 1], type=day_type),
            "exposed": pa.array([0] * 4, type=day_type),
            "outcome": [1.0, 0.0, 1.0, 1.0],
        }
    )
    frame: Any = {"pandas": table.to_pandas(), "polars": pl.from_arrow(table), "pyarrow": table}[
        backend
    ]
    analysis = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=_plan(specs, "bernoulli", date="day", exposure_date="exposed"),
    )
    for index, as_of in enumerate(
        (
            date(2026, 1, 1),
            float("nan"),
            True,
            "1",
            float("inf"),
            2**63,
            np.float64(2**63),
            np.uint64(2**64 - 1),
        )
    ):
        with pytest.raises(CapabilityError) as raised:
            workflows.capture_sequential(*analysis, finalized=True, as_of=as_of)
        assert raised.value.code == "sequential.source.invalid"
        if index >= 4:
            assert dict(raised.value.context) == {
                "reason": "as_of is outside the signed 64-bit range "
                "(-9223372036854775808 to 9223372036854775807) of the numeric day column"
            }
    with pytest.raises(CapabilityError) as unread:
        sequential_snapshot(*analysis)
    assert unread.value.code == "sequential.capture.required"


def test_empty_pandas_object_calendar_cutoff_does_not_reclassify_typed_labels():
    from datetime import datetime

    import pandas as pd
    import pyarrow as pa

    specs = [MetricSpec(name="outcome", type="conversion", window_days=1)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    end = date(2026, 1, 2)
    for calendar_hint in ("cutoff", "exposure", "unused-label"):
        frame = pd.DataFrame(
            {
                "unit": pd.Series(dtype="str"),
                "arm": pd.Series(dtype="str"),
                "day": pd.Series(dtype=object),
                "exposed": pd.Series(
                    dtype="datetime64[us]" if calendar_hint == "exposure" else object
                ),
                "outcome": pd.Series(dtype=float),
            }
        )
        if calendar_hint == "unused-label":
            frame["unused_calendar"] = pd.Series(dtype="datetime64[us]")
        cutoff = "d1" if calendar_hint == "unused-label" else end
        analysis = from_frame(
            frame,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            observation_end=None if calendar_hint == "exposure" else cutoff,
        )
        snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of=cutoff)
        assert snapshot.records == ()
        assert snapshot.assignment_counts == {"control": 0, "treatment": 0}
        assert snapshot.reveal_cursor == (
            "d1" if calendar_hint == "unused-label" else datetime(2026, 1, 2)
        )

    for frame in (
        pd.DataFrame(
            {
                "unit": pd.Series(dtype="str"),
                "arm": pd.Series(dtype="str"),
                "day": pd.Series(dtype="string"),
                "exposed": pd.Series(dtype="string"),
                "outcome": pd.Series(dtype=float),
            }
        ),
        pa.table(
            {
                "unit": pa.array([], type=pa.string()),
                "arm": pa.array([], type=pa.string()),
                "day": pa.array([], type=pa.string()),
                "exposed": pa.array([], type=pa.string()),
                "outcome": pa.array([], type=pa.float64()),
            }
        ),
    ):
        with pytest.raises(InvalidRequestError) as raised:
            from_frame(
                frame,
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="exposed",
                control="control",
                metrics=specs,
                experiment_id="experiment",
                plan=plan,
                observation_end=end,
            )
        assert raised.value.code == "source.panel.observation_end"
        assert raised.value.context["axis_kind"] == "label"
        assert raised.value.context["issue"] == "wrong_kind"


@pytest.mark.parametrize("scratch_budget", [0, 64 * 1024 * 1024])
def test_sparse_panel_sequential_state_matches_dense_and_streamed_kernels(
    scratch_budget: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sequential capture and estimates agree across daily panel kernels."""
    import pandas as pd

    import increment.frame as frame_module

    monkeypatch.setattr(frame_module, "_DAY_PANEL_SCRATCH_BUDGET_BYTES", scratch_budget)
    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    registration = plan.inference.registration
    assert registration is not None
    reveal = registration.reveal.model_copy(update={"longest_window_days": 2})
    plan = plan.model_copy(
        update={
            "inference": InferenceSpec(
                kind="always_valid",
                registration=registration.model_copy(update={"reveal": reveal}),
            )
        }
    )
    days = [date(2026, 1, day) for day in range(1, 5)]
    rows = [
        {
            "unit": f"u{unit_index}",
            "arm": "control" if unit_index < 4 else "treatment",
            "day": days[unit_index % len(days)],
            "exposed": days[0] if unit_index % 2 == 0 else days[2],
            "outcome": float(unit_index % 3 == 0) if unit_index % len(days) == 0 else 0.0,
        }
        for unit_index in range(8)
    ]

    def analyze(budget: int):
        monkeypatch.setattr(frame_module, "_DAY_PANEL_SCRATCH_BUDGET_BYTES", budget)
        return from_frame(
            pd.DataFrame(rows),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            observation_end=days[-1],
            plan=plan,
        )

    source_experiment, source_resolver = analyze(scratch_budget)
    daily = view_readout(
        source_experiment, source_resolver, View(view="daily", grain="daily", values=True)
    )
    snapshot = workflows.capture_sequential(
        source_experiment, source_resolver, finalized=True, as_of=days[-1]
    )
    result = view_readout(source_experiment, source_resolver)[0]
    other_experiment, other_resolver = analyze(64 * 1024 * 1024 if scratch_budget == 0 else 0)
    other_daily = view_readout(
        other_experiment, other_resolver, View(view="daily", grain="daily", values=True)
    )
    other_snapshot = workflows.capture_sequential(
        other_experiment, other_resolver, finalized=True, as_of=days[-1]
    )

    assert sorted(daily, key=lambda row: (row.ds, row.group_id)) == sorted(
        other_daily, key=lambda row: (row.ds, row.group_id)
    )
    assert snapshot.records == other_snapshot.records
    assert snapshot.states == other_snapshot.states
    assert snapshot.prefix_id == other_snapshot.prefix_id
    assert result == view_readout(other_experiment, other_resolver)[0]
    assert len(snapshot.records) == 8


def test_sequential_summary_without_exposure_refuses_before_reading_frame():
    from tests.sequential_cases import UnreadFrame

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")

    with pytest.raises(InvalidRequestError) as raised:
        from_frame(
            UnreadFrame(),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            exposure_date=None,
        )
    assert raised.value.code == "source.frame.sequential_exposure_date"
    assert raised.value.context["constructor"] == "from_unit_summary"


def test_sequential_panel_without_exposure_refuses_before_reading_frame():
    from tests.sequential_cases import UnreadFrame

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli", date="day", exposure_date=None)

    with pytest.raises(InvalidRequestError) as raised:
        from_frame(
            UnreadFrame(),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
        )
    assert raised.value.code == "source.frame.sequential_exposure_date"
    assert raised.value.context["constructor"] == "from_unit_panel"


def test_panel_run_before_capture_requires_capture():
    """A registered panel holds no checkpoint until one is captured, so reading it first
    refuses with the capture route."""
    from increment import run

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    frame = _frame([0, 1] * 4, [1, 1] * 4)
    frame["day"] = 0
    frame["exposed"] = 0
    experiment, reader = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
    )
    with pytest.raises(CapabilityError) as raised:
        run(experiment, reader)
    assert raised.value.code == "sequential.capture.required"
    assert "route" in raised.value.context


@pytest.mark.parametrize(
    "law,metric_type",
    [("gaussian", "mean"), ("gaussian_ratio", "ratio")],
)
def test_non_bernoulli_public_compilation_refuses_before_source_access(law, metric_type):
    from increment.plan import compile_decision_plan

    specs = [
        MetricSpec(
            name="outcome",
            type=metric_type,
            numerator="num" if metric_type == "ratio" else None,
            denominator="den" if metric_type == "ratio" else None,
        )
    ]
    plan = _plan(specs, law)
    metrics = [synthesise_metric(specs[0])]
    with pytest.raises(CapabilityError) as raised:
        compile_decision_plan(
            plan,
            metrics,
            path="frame",
            design=Randomized(control_group="control"),
        )
    assert raised.value.code == "sequential.route.unsupported"


@pytest.mark.slow
@pytest.mark.parametrize(
    "axis", ["date", "datetime", "numeric", "numeric_float", "iso", "structured"]
)
def test_panel_common_window_only_reveals_finalized_units_and_current_asof(axis, tmp_path):
    import pyarrow.parquet as pq

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24)
    from datetime import datetime

    def label(day):
        if axis == "numeric":
            return day
        if axis == "numeric_float":
            return float(day)
        if axis == "structured":
            return f"d{day}"
        value = date(2025, 1, 1) + timedelta(days=day)
        if axis == "iso":
            return value.isoformat()
        if axis == "datetime":
            return datetime.combine(value, datetime.min.time())
        return value

    start = label(0)
    frame["day"] = start
    frame["exposed"] = start
    analysis = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        observation_end=label(20),
    )
    with pytest.raises(CapabilityError) as missing_horizon:
        workflows.capture_sequential(*analysis, finalized=True)
    assert missing_horizon.value.code == "sequential.source.invalid"
    empty = workflows.capture_sequential(*analysis, finalized=True, as_of=start)
    assert not empty.records
    assert not _row(analysis).stat_sig()
    full = workflows.capture_sequential(*analysis, finalized=True, as_of=label(14))
    assert len(full.records) == 192
    assert full.parent_id == empty.prefix_id
    assert _row(analysis).stat_sig()
    daily = view_readout(*analysis, View(view="asof", grain="asof", completion_policy=True))
    assert len(daily) == 1
    assert daily[0].multiplicity_status == "declared_plan"
    assert daily[0].sequential_result == _row(analysis).require_sequential_result()
    assert daily[0].n_control == 96
    assert daily[0].ds == label(14)
    assert type(daily[0].ds) is type(label(14))
    from increment.breakout.estimates import DailyLiftEstimate
    from increment.sequential_state import snapshot_from_json

    restored = snapshot_from_json(full.model_dump_json())
    assert restored == full
    assert type(restored.reveal_cursor) is type(label(14))
    from increment.estimation.readout_types import ReadoutResults

    scoped_daily = type(daily)(daily, metadata=daily.metadata, sequential_snapshot=full)
    restored_daily = ReadoutResults.model_validate_json(scoped_daily.model_dump_json())
    assert restored_daily.metadata is not None
    assert restored_daily.metadata == daily.metadata
    if axis in ("date", "datetime", "numeric", "numeric_float", "structured"):
        assert type(restored_daily.metadata.scope.families[0].identity_look) is type(label(14))
    assert DailyLiftEstimate.model_validate_json(daily[0].model_dump_json()) == daily[0]
    path = tmp_path / "panel-checkpoint.parquet"
    export_moments(*analysis, path)
    replay = from_moments(pq.read_table(path).to_pylist(), metrics=specs, control="control")
    assert sequential_snapshot(*replay) == full
    assert _row(replay).sequential_result == _row(analysis).sequential_result
    replayed_daily = view_readout(*replay, View(view="asof", grain="asof", completion_policy=True))
    assert list(replayed_daily) == list(daily)
    assert type(replayed_daily[0].ds) is type(label(14))


@pytest.mark.parametrize("axis", ["calendar", "nullable_unsigned", "string"])
def test_empty_registered_panel_with_observation_end_can_capture_before_enrollment(axis, tmp_path):
    """A registered panel with no rows yet keeps its declared observation end, and a capture
    before enrollment reveals no unit through the requested day."""
    import pandas as pd
    import pyarrow as pa

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    if axis == "nullable_unsigned":
        frame: Any = pd.DataFrame(
            {
                "unit": pd.Series([], dtype="string"),
                "arm": pd.Series([], dtype="string"),
                "day": pd.Series([], dtype="UInt64"),
                "exposed": pd.Series([], dtype="UInt64"),
                "outcome": pd.Series([], dtype="float64"),
            }
        )
        as_of, end = 1, 4
    else:
        day_type = pa.date32() if axis == "calendar" else pa.string()
        frame = pa.table(
            {
                "unit": pa.array([], pa.string()),
                "arm": pa.array([], pa.string()),
                "day": pa.array([], day_type),
                "exposed": pa.array([], day_type),
                "outcome": pa.array([], pa.float64()),
            }
        )
        as_of, end = (date(2026, 1, 1), date(2026, 1, 4)) if axis == "calendar" else ("d1", "d4")
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    experiment, resolver = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        metrics=specs,
        experiment_id="experiment",
        observation_end=end,
        plan=_plan(specs, "bernoulli", date="day", exposure_date="exposed", design=design),
        design=design,
    )
    snapshot = workflows.capture_sequential(experiment, resolver, finalized=True, as_of=as_of)
    assert not snapshot.records
    assert snapshot.reveal_cursor == as_of
    import pyarrow.parquet as pq

    from increment import run

    path = tmp_path / "empty-checkpoint.parquet"
    export_moments(experiment, resolver, path=path)
    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, design=design
    )
    result = run(replay_experiment, replay_resolver, estimands=("itt",))
    assert result is not None
    readout = view_readout(replay_experiment, replay_resolver)
    integrity = next(iter(readout.metadata.scope.by_source.values())).integrity[0]
    assert integrity.status == "not_checked_missing_counts"
    assert integrity.code == "integrity.counts_missing"


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_string_day_panel_capture_before_the_first_day_reveals_no_unit(backend):
    """A capture as of a label before a string-day panel's first day reveals no unit
    through that day, as it does on a calendar or numeric day column."""
    import polars as pl
    import pyarrow as pa

    specs = [MetricSpec(name="outcome", type="conversion", window_days=1)]
    table = pa.table(
        {
            "unit": ["c1", "c1", "t1", "t1"],
            "arm": ["control", "control", "treatment", "treatment"],
            "day": ["d1", "d2"] * 2,
            "exposed": ["d1"] * 4,
            "outcome": [1.0, 0.0, 1.0, 1.0],
        }
    )
    frame: Any = {"pandas": table.to_pandas(), "polars": pl.from_arrow(table), "pyarrow": table}[
        backend
    ]
    analysis = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=_plan(specs, "bernoulli", date="day", exposure_date="exposed"),
    )
    snapshot = workflows.capture_sequential(*analysis, finalized=True, as_of="d0")
    assert not snapshot.records
    assert snapshot.reveal_cursor == "d0"


@pytest.mark.slow
def test_registered_asof_secondary_family_is_joint_per_look():
    specs = [
        MetricSpec(name=name, type="conversion", window_days=2)
        for name in ("outcome", "other", "third")
    ]
    from increment.estimators import SequentialCell

    cells = (
        SequentialCell(metric="outcome", group_id="treatment", family=False, alpha=Fraction(1, 20)),
        SequentialCell(metric="other", group_id="treatment", family=True, alpha=Fraction(1, 40)),
        SequentialCell(metric="third", group_id="treatment", family=True, alpha=Fraction(1, 40)),
    )
    plan = gaussian_plan(
        specs,
        cells=cells,
        law="bernoulli",
        secondaries=["other", "third"],
        source_id="experiment",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
    ).model_copy(update={"primary": "outcome"})
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24)
    frame["other"] = frame["outcome"]
    frame["third"] = frame["outcome"]
    start = date(2025, 1, 1)
    frame["day"] = start
    frame["exposed"] = start
    experiment, resolver = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        observation_end=start + timedelta(days=20),
    )
    workflows.capture_sequential(
        experiment, resolver, finalized=True, as_of=start + timedelta(days=14)
    )

    results = view_readout(
        experiment, resolver, View(view="asof", grain="asof", completion_policy=True)
    )

    assert {row.metric for row in results} == {"outcome", "other", "third"}
    assert results.metadata is not None
    families = results.metadata.scope.families
    assert len(families) == 2
    secondary_family = next(
        family for family in families if any(member.metric == "other" for member in family.members)
    )
    assert secondary_family.complete
    assert {member.metric for member in secondary_family.members} == {"other", "third"}
    assert {row.family_id for row in results if row.metric in {"other", "third"}} == {
        secondary_family.family_id
    }
    assert {(row.metric, row.family_size) for row in results} == {
        ("outcome", None),
        ("other", 2),
        ("third", 2),
    }
    projected = results.to_frame(backend="polars")
    assert set(zip(projected["metric"], projected["family_size"], strict=True)) == {
        ("outcome", None),
        ("other", 2),
        ("third", 2),
    }


@pytest.mark.slow
def test_current_envelope_rejects_relabeling_duplicate_rows_and_legacy(tmp_path):
    import pyarrow.parquet as pq

    specs = [MetricSpec(name="outcome", type="conversion")]
    experiment, resolver = _analysis(
        _frame([0, 1] * 8, [1, 1] * 8), specs, _plan(specs, "bernoulli")
    )
    path = tmp_path / "checkpoint.parquet"
    export_moments(experiment, resolver, path)
    payload = pq.read_table(path).to_pylist()
    for mutation in (
        [{**payload[0], "experiment_id": "other"}],
        [payload[0], payload[0]],
        [{**payload[0], "moments_format": 7}],
    ):
        with pytest.raises(CapabilityError):
            from_moments(mutation, metrics=specs, control="control")


_SUBNORMAL = 5e-324


@pytest.mark.slow
@pytest.mark.parametrize(
    "c,t,decisive",
    [
        pytest.param(
            [1.0, 2.5, -0.75, 3.0] * 24 + [_SUBNORMAL, 2.0],
            [6.0, 10.5, 14.25, 18.0] * 24 + [3 * _SUBNORMAL, 9.0],
            True,
            id="decisive-signed-subnormal",
        ),
        pytest.param(
            [1.0, 2.5, -0.75, 3.0] * 24 + [_SUBNORMAL, 1e300],
            [6.0, 10.5, 14.25, 18.0] * 24 + [3 * _SUBNORMAL, -1e300],
            False,
            id="extreme-magnitude",
        ),
    ],
)
def test_exported_checkpoint_replays_exact_rationals_and_refuses_mutated_ones(
    tmp_path, c, t, decisive
):
    """A genuinely valid export replays state, hashes, decisions and bounds exactly;
    the same envelope with one rational rewritten in scientific notation refuses
    with the shared wire code, so a malformed-registration error cannot stand in."""
    import json
    import re

    import pyarrow.parquet as pq

    from increment.sequential_state import snapshot_from_json

    specs = [MetricSpec(name="outcome", type="mean")]
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    analysis = from_frame(
        _frame(c, t),
        shape="summary",
        unit="unit",
        group="arm",
        design=design,
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    row = _row(analysis)
    result = row.require_asymptotic_sequential_result()
    snapshot = sequential_snapshot(*analysis)
    wire = snapshot.model_dump_json()
    components = [
        part.lstrip("+-")
        for spelled in re.findall(r'"[+-]?[0-9]+(?:/[0-9]+)?"', wire)
        for part in spelled.strip('"').split("/")
    ]
    # A subnormal's 2**1074 denominator and 300-digit numerators travel as plain
    # integer quotients; the extreme frame also carries a signed mean.
    assert any(state.mean[0].denominator % 2**1074 == 0 for state in snapshot.states)
    assert max(map(len, components)) > 300
    assert row.stat_sig() is decisive
    if decisive:
        lower = result.bounds.components[0].lower
        assert lower is not None and lower > 1
    else:
        lowest = min(state.mean[0] for state in snapshot.states)
        assert lowest < 0 and f'"{lowest}"' in wire

    path = tmp_path / "checkpoint.parquet"
    export_moments(*analysis, path)
    payload = pq.read_table(path).to_pylist()
    assert payload[0]["moments_format"] == 10
    replay = from_moments(payload, metrics=specs, control="control")
    replayed = sequential_snapshot(*replay)
    assert replayed == snapshot
    assert replayed.states == snapshot.states
    assert replayed.registration == snapshot.registration
    assert (replayed.registration_id, replayed.prefix_id) == (
        snapshot.registration_id,
        snapshot.prefix_id,
    )
    assert snapshot_from_json(replayed.model_dump_json()) == snapshot
    replayed_row = _row(replay)
    assert replayed_row.require_asymptotic_sequential_result() == result
    assert replayed_row.require_lift() == row.require_lift()
    assert replayed_row.stat_sig() is row.stat_sig()
    assert workflows.capture_sequential(*analysis, finalized=True, previous=replayed) == snapshot

    envelope = json.loads(payload[0]["sequential_snapshot"])
    rewrites = {
        "SequentialArmState.mean": lambda s: s["states"][0]["mean"].__setitem__(0, "1e50000"),
        "SequentialArmState.scatter": lambda s: s["states"][1]["scatter"][0].__setitem__(
            0, "1e50000"
        ),
        "SequentialRegistration.q": lambda s: s["registration"].__setitem__("q", "1e50000"),
        "ScalarMeanModel.rho": lambda s: s["registration"]["models"][0].__setitem__(
            "rho", "1e50000"
        ),
    }
    for field, rewrite in rewrites.items():
        mutated = json.loads(json.dumps(envelope))
        rewrite(mutated)
        with pytest.raises(InvalidRequestError) as refused:
            from_moments(
                [{**payload[0], "sequential_snapshot": json.dumps(mutated)}],
                metrics=specs,
                control="control",
            )
        assert refused.value.code == "sequential.wire.rational_invalid"
        assert refused.value.context["field"] == field
        assert "1e50000" not in str(refused.value)
    # The compiled plan carries the same registration and must retain the same refusal.
    plan_payload = json.loads(payload[0]["decision_plan"])
    plan_payload["inference"]["registration"]["q"] = "1e50000"
    with pytest.raises(InvalidRequestError) as wrapped:
        from_moments(
            [{**payload[0], "decision_plan": json.dumps(plan_payload)}],
            metrics=specs,
            control="control",
        )
    assert wrapped.value.code == "sequential.wire.rational_invalid"
    assert wrapped.value.context["field"] == "SequentialRegistration.q"
    assert "1e50000" not in str(wrapped.value)


def _declare_fixture_trigger(definition) -> None:
    """A fact-based trigger whose feed the fixture's evidence certifies."""
    definition["fact_sources"][0]["facts"].append({"name": "triggered_event", "column": None})
    definition["exposures"].append({"name": "triggered", "fact": "triggered_event"})
    definition["experiments"][0]["trigger"] = "triggered"


def _fixture_trigger_event(unit: str) -> dict:
    """Units below index 12 trigger half an hour after assignment, before any outcome."""
    from datetime import UTC, datetime

    return {
        "unit_id": unit,
        "event": "triggered_event",
        "value": 0.0,
        "ts": datetime(2025, 1, 1, 0, 30, tzinfo=UTC),
    }


def _certified_fixture_evidence():
    from datetime import UTC, datetime

    from increment.artifacts import SourceSnapshotEvidence

    certified = datetime(2025, 1, 31, tzinfo=UTC)
    return SourceSnapshotEvidence(certified, {"events": certified, "uptake_events": certified})


def _native_inputs(
    law,
    *,
    uptake_only=False,
    unbounded_retention=False,
    triggered=False,
    registration_q=None,
    window_days=2,
):
    from datetime import UTC, datetime

    # All declarations precede construction or reading of either source table.
    from typing import Any

    import ibis
    import pandas as pd

    from increment.semantics.models import Definitions

    fact_sources: list[dict[str, Any]] = [
        {
            "name": "events",
            "sql": "SELECT * FROM events",
            "timestamp_column": "ts",
            "entities": ["unit_id"],
            "facts": [{"name": "outcome_event", "column": "value"}],
        }
    ]
    definition: dict[str, Any] = {
        "dialect": "duckdb",
        "fact_sources": fact_sources,
        "exposures": [
            {
                "name": "assigned",
                "sql": "SELECT unit_id, ts, group_id FROM enrolled",
            }
        ],
        "metrics": [
            {
                "name": "outcome",
                "type": "conversion" if law == "bernoulli" else "mean",
                "entity": "unit_id",
                "fact": "outcome_event",
                "window_days": window_days,
                "preferred_direction": "increase",
                **({"aggregation": "sum"} if law in ("gaussian", "scalar_mean") else {}),
            }
        ],
        "experiments": [
            {
                "name": "experiment",
                "exposure": "assigned",
                "unit": "unit_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-20",
                "plan": {"primary": "outcome"},
            }
        ],
    }
    if unbounded_retention:
        definition["metrics"].append(
            {
                "name": "stay",
                "type": "retention",
                "entity": "unit_id",
                "fact": "outcome_event",
                "threshold_days": 1,
                "preferred_direction": "increase",
            }
        )
    if triggered:
        _declare_fixture_trigger(definition)
    from increment.estimators import SequentialCell, SequentialModel
    from increment.semantics.design import Encouragement

    design: Randomized | Encouragement = Randomized(control_group="control")
    if law == "gaussian_ratio":
        definition["metrics"] = [
            {
                "name": "outcome",
                "type": "ratio",
                "entity": "unit_id",
                "numerator": {
                    "fact": "outcome_event",
                    "aggregation": "sum",
                    "window_days": window_days,
                },
                "denominator": {
                    "fact": "denominator_event",
                    "aggregation": "sum",
                    "window_days": window_days,
                },
                "preferred_direction": "increase",
            }
        ]
        definition["fact_sources"][0]["facts"].append(
            {"name": "denominator_event", "column": "value"}
        )
    if uptake_only:
        design = Encouragement.model_validate(
            {
                "control_group": "control",
                "one_sided": False,
                "uptake": {"fact": "clicked", "window_days": window_days},
                "exclusion_restriction": {"justification": "inert encouragement"},
            }
        )
        fact_sources.append(
            {
                "name": "uptake_events",
                "sql": "SELECT * FROM uptake_events",
                "timestamp_column": "ts",
                "entities": ["unit_id"],
                "facts": [{"name": "clicked", "column": None}],
            }
        )
    defs = Definitions.model_validate(definition)
    if law == "scalar_mean":
        from tests.asymptotic_cases import mean_registration

        base = mean_registration()
    else:
        base = registration(law)
    base = (
        base.model_copy(update={"q": Fraction(str(registration_q))})
        if registration_q is not None
        else base
    )
    if uptake_only:
        model = SequentialModel.model_validate(
            {**base.models[0].model_dump(), "metric": "uptake", "observable": "uptake"}
        )
        base = SequentialRegistration.model_validate(
            {
                **base.model_dump(),
                "models": (model,),
                "roster": (
                    SequentialCell(metric="uptake", group_id="treatment", estimand="compliance"),
                ),
            }
        )
    reg = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "definitions_id": sequential_definition_id(
                defs.metrics,
                design,
                source_mapping=native_observation_mapping(defs, defs.experiments[0]),
            ),
        }
    )
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(
            kind="asymptotic_mean" if law == "scalar_mean" else "always_valid", registration=reg
        ),
        compliance=SequentialCompliancePolicy(alpha=reg.roster[0].alpha) if uptake_only else None,
    )
    experiment = defs.experiments[0].model_copy(update={"plan": plan})
    defs = defs.model_copy(update={"experiments": (experiment,)})
    if law == "bernoulli":
        control, treatment = [0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24
    elif law == "gaussian_ratio":
        control, treatment = _paired_ratio_values()
    else:
        control, treatment = [1, 2, 3, 4] * 24, [6, 10, 14, 18] * 24
    enrolled, events = [], []
    for i, pair in enumerate(zip(control, treatment, strict=True)):
        for arm, value in zip(("control", "treatment"), pair, strict=True):
            unit = f"{i:08d}-{arm}"
            enrolled.append(
                {"unit_id": unit, "group_id": arm, "ts": datetime(2025, 1, 1, tzinfo=UTC)}
            )
            values = value if isinstance(value, tuple) else (value,)
            for event, component in zip(
                ("outcome_event", "denominator_event"), values, strict=False
            ):
                if component:
                    events.append(
                        {
                            "unit_id": unit,
                            "event": event,
                            "value": float(component),
                            "ts": datetime(2025, 1, 1, 1, tzinfo=UTC),
                        }
                    )
            if triggered and i < 12:
                events.append(_fixture_trigger_event(unit))
    connection = ibis.duckdb.connect()
    connection.create_table("enrolled", pd.DataFrame(enrolled))
    if uptake_only:
        connection.create_table(
            "uptake_events", pd.DataFrame([{**row, "event": "clicked"} for row in events])
        )
    else:
        connection.create_table("events", pd.DataFrame(events))
    return connection, defs, design


def _native_fixture(
    law, *, uptake_only=False, unbounded_retention=False, triggered=False, registration_q=None
):

    connection, defs, design = _native_inputs(
        law,
        uptake_only=uptake_only,
        unbounded_retention=unbounded_retention,
        triggered=triggered,
        registration_q=registration_q,
    )
    try:
        analysis = make_binding(
            connection,
            defs,
            experiment=defs.experiments[0],
            design=design,
            metrics=list(defs.metrics) if unbounded_retention else None,
            source_snapshot_evidence=_certified_fixture_evidence() if triggered else None,
        )
    except BaseException:
        connection.disconnect()
        raise
    return connection, defs, analysis


def _native_pair(tmp_path, law):
    """Bind the native fixture's declarations through the public definitions builder."""
    import yaml

    connection, defs, _ = _native_inputs(law)
    path = tmp_path / "native-definitions.yaml"
    path.write_text(yaml.safe_dump(defs.model_dump(mode="json")))
    try:
        experiment, resolver = from_definitions(
            path, connection, experiment_name="experiment", store="none"
        )
    except BaseException:
        connection.disconnect()
        raise
    return connection, defs, experiment, resolver


def _sequential_row(result, population="assigned"):
    """The retained row behind a run's one sequential cell for ``population``."""
    from increment.declarations import thaw

    (cell,) = (cell for cell in result.cells if cell.identity.key.analysis_population == population)
    row = thaw(cell.components["sequential"][1].fields)
    assert row["multiplicity_status"] == "declared_plan"
    return row


def _rejects(result) -> bool:
    return all(verdict.status == "reject" for verdict in result.decisions.cells)


def _asof_history(experiment, resolver):
    """Run the completed-window as-of lift view of ``experiment``."""
    from dataclasses import replace

    from increment import run

    scope = View(view="asof", grain="asof", completion_policy=True)
    return run(replace(experiment, views=(scope,)), resolver)


def _assert_cross_source_payloads_equal(left, right):
    from increment.declarations import thaw

    identity_fields = {"source_snapshot_id", "family_id"}
    left_rows = [thaw(cell.row_payload["data"]) for cell in left.cells]
    right_rows = [thaw(cell.row_payload["data"]) for cell in right.cells]
    assert left_rows
    assert [{k: v for k, v in row.items() if k not in identity_fields} for row in left_rows] == [
        {k: v for k, v in row.items() if k not in identity_fields} for row in right_rows
    ]
    assert [row["source_snapshot_id"] for row in left_rows] != [
        row["source_snapshot_id"] for row in right_rows
    ]


@pytest.mark.slow
def test_from_definitions_auto_binding_preserves_omitted_q(tmp_path):
    import json

    import yaml

    from increment.semantics.models import InferenceSpec

    connection, defs, seeded_analysis = _native_fixture("bernoulli")
    try:
        experiment = defs.experiments[0]
        plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="always_valid"))
        auto_experiment = experiment.model_copy(
            update={
                "plan": plan,
                "allocation": {"control": 0.5, "treatment": 0.5},
                "allocation_scheme": "independent",
            }
        )
        auto_defs = defs.model_copy(update={"experiments": (auto_experiment,)})
        payload = auto_defs.model_dump(mode="json")
        payload["experiments"][0]["plan"].pop("q", None)
        definitions_path = tmp_path / "automatic.yaml"
        definitions_path.write_text(yaml.safe_dump(payload))

        automatic_experiment, automatic_resolver = from_definitions(
            definitions_path, connection, experiment_name="experiment", store="none"
        )
        try:
            bound_plan = experiment_definition(automatic_experiment, automatic_resolver).plan
            assert bound_plan.inference is not None
            assert bound_plan.inference.registration is not None
            assert "q" not in bound_plan.model_fields_set
            from increment.query.artifact_contract import compile_unit_day_artifact_context

            context = compile_unit_day_artifact_context("experiment", auto_defs)
            assert "plan_q_explicit" not in json.loads(context.canonical_json)
            workflows.capture_sequential(
                automatic_experiment, automatic_resolver, finalized=True, as_of=date(2025, 1, 16)
            )
            assert len(view_readout(automatic_experiment, automatic_resolver)) == 1
        finally:
            cast(Any, automatic_resolver).close()
    finally:
        seeded_analysis[1].close()


@pytest.mark.slow
def test_omitted_plan_q_survives_native_and_artifact_replay():
    import json
    from contextlib import nullcontext
    from datetime import date
    from typing import Any, cast

    from increment.evidence import (
        EvidenceCapabilities,
        EvidenceProvider,
        EvidenceScopeResult,
        MomentsRequest,
    )
    from increment.query.artifact_digest import canonical_json
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from increment.query.source import _artifact_source_context
    from increment.semantics.artifact import ArtifactContext, _artifact_context_digest

    connection, defs, native = _native_fixture("bernoulli", registration_q=0.20)
    try:
        workflows.capture_sequential(*native, finalized=True, as_of=date(2025, 1, 16))
        native_row = _row(native)
        context = artifact_context(defs, defs.experiments[0], "error")
        context_payload = json.loads(context.canonical_json)
        assert "plan_q_explicit" not in context_payload
        assert context_payload["experiment"]["plan"]["q"] == 0.1

        # Older contexts serialized the default q without recording explicitness.
        legacy_payload = json.loads(context.canonical_json)
        legacy_canonical = canonical_json(legacy_payload)
        legacy_context = ArtifactContext(
            context_format=context.context_format,
            canonical_json=legacy_canonical,
            sha256=_artifact_context_digest(legacy_canonical),
        )

        _restored_experiment, legacy_source_context = _artifact_source_context(legacy_context)
        assert legacy_source_context.plan.q_explicit is False

        # The new explicit-default marker must survive context replay and keep
        # the registration-q refusal active before the source can read evidence.
        explicit_experiment = defs.experiments[0].model_copy(
            update={"plan": defs.experiments[0].plan.model_copy(update={"q": 0.1})}
        )
        explicit_defs = defs.model_copy(update={"experiments": (explicit_experiment,)})
        explicit_context = artifact_context(explicit_defs, explicit_experiment, "error")
        explicit_payload = json.loads(explicit_context.canonical_json)
        assert explicit_payload["plan_q_explicit"] is True
        assert explicit_payload["experiment"]["plan"]["q"] == 0.1
        _restored_experiment, explicit_source_context = _artifact_source_context(explicit_context)
        assert explicit_source_context.plan.q_explicit is True

        from increment import readouts

        class UnreadSource(EvidenceProvider):
            capabilities = frozenset({"total"})
            breakouts = ()
            shape = None

            def __init__(self):
                self.context = explicit_source_context
                self.moment_calls = 0
                self.scope_calls = 0
                self.evidence = EvidenceCapabilities(
                    kind="moments",
                    grains=frozenset({"total"}),
                    breakouts=(),
                    shape=None,
                    operations=frozenset(),
                    unit_rows=False,
                    raw_outcomes=False,
                    method_fit="none",
                    compliance_axis="none",
                    count_grains=frozenset(),
                    populations=frozenset({"assigned"}),
                    sequential_capture="none",
                    scalar=None,
                    available_covariates=frozenset(),
                )

            def moments(self, request: MomentsRequest):
                self.moment_calls += 1
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def breakout_method_moments(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def unit_rows(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def method_fit(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def compliance(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def compliance_series(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def counts(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def capture_sequential(self, request):
                raise AssertionError("mismatched explicit artifact q must refuse before reads")

            def scope(self, request):
                self.scope_calls += 1
                return EvidenceScopeResult(nullcontext(self), request)

        unread = UnreadSource()
        with pytest.raises(CapabilityError) as mismatched:
            readouts.run(cast(Any, unread))
        assert mismatched.value.code == "sequential.source.invalid"
        assert unread.moment_calls == 0
        assert unread.scope_calls == 0

        store = WarehouseArtifactStore(connection, schema_name="artifacts")
        reference = publish_unit_day_artifact(*native, store=store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        with adopted[1]:
            workflows.capture_sequential(*adopted, finalized=True, as_of=date(2025, 1, 16))
            artifact_row = _row(adopted)
            assert (
                artifact_row.require_sequential_result() == native_row.require_sequential_result()
            )
            assert artifact_row.family_q == native_row.family_q
    finally:
        native[1].close()


@pytest.mark.slow
@pytest.mark.parametrize("law", ["bernoulli", "scalar_mean"])
@pytest.mark.integration
def test_native_artifact_and_current_wire_replay_actual_likelihood(tmp_path, law):
    import pyarrow.parquet as pq

    from increment import run
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from increment.workflows import capture_sequential

    connection, defs, experiment, resolver = _native_pair(tmp_path, law)
    try:
        with pytest.raises(CapabilityError):
            run(experiment, resolver)
        with pytest.raises(CapabilityError) as missing_horizon:
            capture_sequential(experiment, resolver, finalized=True)
        assert missing_horizon.value.code == "sequential.source.invalid"
        first = capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 16))
        native_result = run(experiment, resolver)
        native_row = _sequential_row(native_result)
        assert _rejects(native_result)
        assert (
            capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 16))
            == first
        )
        context = artifact_context(defs, defs.experiments[0], "error")
        store = WarehouseArtifactStore(connection, schema_name="artifacts")
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted_experiment, adopted = from_unit_day_artifact(
            store, reference, expected_context=context
        )
        with adopted:
            with pytest.raises(CapabilityError) as missing_horizon:
                capture_sequential(adopted_experiment, adopted, finalized=True)
            assert missing_horizon.value.code == "sequential.source.invalid"
            captured = capture_sequential(
                adopted_experiment, adopted, finalized=True, as_of=date(2025, 1, 16)
            )
            assert captured.states == first.states
            assert captured.prefix_id == first.prefix_id
            adopted_result = run(adopted_experiment, adopted)
            assert (
                _sequential_row(adopted_result)["sequential_result"]
                == native_row["sequential_result"]
            )
            assert _rejects(adopted_result)
            native_daily = _asof_history(experiment, resolver)
            _assert_cross_source_payloads_equal(
                _asof_history(adopted_experiment, adopted), native_daily
            )
            path = tmp_path / "artifact-checkpoint.parquet"
            export_moments(adopted_experiment, adopted, path)
            replayed_experiment, replayed = from_moments(
                pq.read_table(path).to_pylist(),
                metrics=[
                    MetricSpec(
                        name="outcome", type="mean" if law == "scalar_mean" else "conversion"
                    )
                ],
                control="control",
            )
            assert (
                _sequential_row(run(replayed_experiment, replayed))["sequential_result"]
                == native_row["sequential_result"]
            )
            _assert_cross_source_payloads_equal(
                _asof_history(replayed_experiment, replayed), native_daily
            )
        # New units enter after every previously finalized unit in reveal order.
        connection.raw_sql(
            "INSERT INTO enrolled VALUES "
            "('00000096-control', 'control', TIMESTAMPTZ '2025-01-02 00:00:00+00'), "
            "('00000096-treatment', 'treatment', TIMESTAMPTZ '2025-01-02 00:00:00+00')"
        )
        treatment_value = 1
        connection.raw_sql(
            "INSERT INTO events VALUES ('00000096-treatment', 'outcome_event', "
            f"{treatment_value}, TIMESTAMPTZ '2025-01-02 01:00:00+00')"
        )
        appended = capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 17))
        assert appended.parent_id == first.prefix_id
        assert appended.records[: len(first.records)] == first.records
        assert len(appended.records) == len(first.records) + 2
        next_reference = publish_unit_day_artifact(experiment, resolver, store)
        next_experiment, next_artifact = from_unit_day_artifact(
            store, next_reference, expected_context=context
        )
        with next_artifact:
            continued = capture_sequential(
                next_experiment,
                next_artifact,
                finalized=True,
                as_of=date(2025, 1, 17),
                previous=first,
            )
            assert continued == appended
            assert (
                _sequential_row(run(next_experiment, next_artifact))["sequential_result"]
                == _sequential_row(run(experiment, resolver))["sequential_result"]
            )
        # A source correction cannot use an omitted previous= to reset its retained prefix.
        connection.raw_sql(
            "UPDATE enrolled SET group_id = 'treatment' WHERE unit_id = '00000000-control'"
        )
        with pytest.raises(CapabilityError) as raised:
            capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 16))
        assert raised.value.code == "sequential.continuation.rewrite"
    finally:
        resolver.close()


@pytest.mark.integration
def test_workflow_capture_in_a_shared_run_borrows_its_single_capture(tmp_path, monkeypatch):
    """A run's sequential capture reads the run's pinned view and validates the source."""
    from increment import run
    from increment.evidence import (
        EvidenceExecutionContext,
        EvidenceScope,
        SequentialCaptureRequest,
        evidence_provider,
    )

    connection, _, experiment, resolver = _native_pair(tmp_path, "bernoulli")
    (tmp_path / "other").mkdir()
    other_connection, _, other_experiment, other_resolver = _native_pair(
        tmp_path / "other", "bernoulli"
    )
    source = cast(Any, held_source(resolver))
    execute = source._pinned_source_execution
    pinned: list[object] = []

    def counted(*args, **kwargs):
        pinned.append(source)
        return execute(*args, **kwargs)

    monkeypatch.setattr(source, "_pinned_source_execution", counted)
    request = SequentialCaptureRequest(finalized=True, as_of=date(2025, 1, 16))
    context = EvidenceExecutionContext(
        evidence_provider(source),
        EvidenceScope(
            metrics=tuple(source.context.metrics),
            configs=tuple(source.context.configs),
            snapshot=True,
            execution=True,
        ),
        run_id="shared",
    )
    try:
        assert run(experiment, resolver, capture=request).readout()
        assert pinned == [held_source(resolver)]
        assert sequential_snapshot(experiment, resolver).records
        context.open()
        for capture in (request, None):
            with pytest.raises(InvalidRequestError) as foreign:
                run(other_experiment, other_resolver, capture=capture, execution_context=context)
            assert foreign.value.code == "kernel.context.undeclared_stream"
            assert foreign.value.context["stream"] == "source_ref"
    finally:
        context.close()
        resolver.close()
        other_resolver.close()
        connection.disconnect()
        other_connection.disconnect()


@pytest.mark.slow
def test_native_gaussian_capture_refuses_before_public_replay():
    with pytest.raises(CapabilityError) as raised:
        _native_fixture("gaussian")
    assert raised.value.code == "sequential.route.unsupported"


@pytest.mark.slow
@pytest.mark.parametrize("publication", [False, True])
def test_assignment_validation_cannot_split_the_source_snapshot(monkeypatch, publication):
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore

    connection, defs, native = _native_fixture("bernoulli")
    try:
        expected = workflows.capture_sequential(*native, finalized=True, as_of=date(2025, 1, 16))
        expected_result = _row(native).require_sequential_result()

        source = bound_source(native[1])
        source_type = type(source)
        validate = source_type._validate_mixed_assignments

        def rewrite_live_inputs_after_assignment_validation(pinned):
            validate(pinned)
            connection.raw_sql("UPDATE events SET value = value + 100, ts = ts + INTERVAL 365 DAY")
            connection.raw_sql(
                "UPDATE enrolled SET group_id = 'treatment' WHERE unit_id = '00000000-control'"
            )

        monkeypatch.setattr(
            source_type,
            "_validate_mixed_assignments",
            rewrite_live_inputs_after_assignment_validation,
        )
        if publication:
            context = artifact_context(defs, defs.experiments[0], "error")
            store = WarehouseArtifactStore(connection, schema_name="artifacts")
            reference = publish_unit_day_artifact(*native, store=store)
            adopted = from_unit_day_artifact(store, reference, expected_context=context)
            with adopted[1]:
                snapshot = workflows.capture_sequential(
                    *adopted, finalized=True, as_of=date(2025, 1, 16)
                )
                assert snapshot.prefix_id == expected.prefix_id
                assert _row(adopted).require_sequential_result() == expected_result
        else:
            snapshot = workflows.capture_sequential(
                *native, finalized=True, as_of=date(2025, 1, 16)
            )
            assert snapshot == expected
            assert _row(native).require_sequential_result() == expected_result
        # The live rewrite occurred; equality above comes from the pinned inputs.
        changed = connection.table("events").to_pyarrow().to_pylist()
        assert all(row["value"] > 100 for row in changed)
    finally:
        native[1].close()


@pytest.mark.parametrize("observable", ["uptake", "outcome"])
def test_metric_free_sequential_frames_require_uptake_only_registration(tmp_path, observable):
    import pyarrow.parquet as pq

    from increment.errors import CodedError
    from increment.estimators import SequentialCell
    from increment.semantics.design import Encouragement

    design = Encouragement.model_validate(
        {
            "control_group": "control",
            "one_sided": False,
            "uptake": {"fact": "clicked"},
            "exclusion_restriction": {"justification": "uptake only"},
        }
    )
    base = registration("bernoulli")
    model = base.models[0].model_copy(update={"metric": observable, "observable": observable})
    reg = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "models": (model,),
            "roster": (
                SequentialCell(
                    metric=observable,
                    group_id="treatment",
                    estimand="compliance" if observable == "uptake" else "itt",
                ),
            ),
            "definitions_id": sequential_definition_id(
                [],
                design,
                transformations=[],
                source_mapping=frame_observation_mapping(
                    unit="unit", group="arm", uptake="clicked", exposure_date="exposure"
                ),
            ),
        }
    )
    plan = AnalysisPlan(
        inference=InferenceSpec(kind="always_valid", registration=reg),
        compliance=SequentialCompliancePolicy(alpha=reg.roster[0].alpha),
    )
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24).rename(columns={"outcome": "clicked"})

    def build():
        return from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            metrics=[],
            design=design,
            plan=plan,
            experiment_id=reg.source_id,
            exposure_date="exposure",
        )

    if observable == "outcome":
        with pytest.raises(CodedError) as rejected:
            build()
        assert rejected.value.code == "sequential.source.invalid"
        return
    analysis_experiment, analysis_resolver = build()
    snapshot = workflows.capture_sequential(analysis_experiment, analysis_resolver, finalized=True)
    rows = view_readout(analysis_experiment, analysis_resolver, estimands=("compliance",))
    assert isinstance(rows, LiftEstimates) and len(rows) == 1
    checkpoint = rows[0].require_sequential_result().checkpoint
    assert checkpoint.control.successes == 24 and checkpoint.treatment.successes == 72
    path = tmp_path / "metric-free-checkpoint.parquet"
    export_moments(analysis_experiment, analysis_resolver, path)
    for replay_plan in (None, plan):
        replay_experiment, replay_resolver = from_moments(
            pq.read_table(path).to_pylist(), metrics=[], design=design, plan=replay_plan
        )
        assert sequential_snapshot(replay_experiment, replay_resolver) == snapshot
        assert list(
            view_readout(replay_experiment, replay_resolver, estimands=("compliance",))
        ) == list(rows)


@pytest.mark.parametrize(
    "kind,family,baseline_rate",
    [
        ("always_valid", False, None),
        ("always_valid", True, None),
        ("always_valid", None, None),
        ("asymptotic_mean", False, None),
        ("asymptotic_mean", True, None),
        ("asymptotic_mean", None, None),
        ("always_valid", False, 0.25),
        ("always_valid", True, 0.25),
    ],
)
def test_automatic_metric_free_sequential_compliance(kind, family, baseline_rate):
    from increment.errors import CodedError
    from increment.semantics.design import Encouragement

    design = Encouragement.model_validate(
        {
            "control_group": "control",
            "allocation": {"control": 0.5, "treatment": 0.5},
            "uptake": {"fact": "clicked"},
            "exclusion_restriction": {"justification": "uptake only"},
        }
    )
    frame = _frame([0, 0, 0, 1] * 24, [0, 1, 1, 1] * 24).rename(columns={"outcome": "clicked"})
    plan = AnalysisPlan(
        inference=InferenceSpec(kind=kind, baseline_rate=baseline_rate),
        compliance=None
        if family is None
        else SequentialCompliancePolicy(alpha=0.05, family=family),
    )

    def build():
        return from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            metrics=[],
            design=design,
            uptake="clicked",
            exposure_date="exposure",
            plan=plan,
        )

    if family is None or kind == "asymptotic_mean":
        with pytest.raises(CodedError) as rejected:
            build()
        assert rejected.value.code == "sequential.source.invalid"
        return
    experiment, resolver = build()
    workflows.capture_sequential(experiment, resolver, finalized=True)
    (row,) = view_readout(experiment, resolver, estimands=("compliance",))
    checkpoint = row.require_sequential_result().checkpoint
    assert checkpoint.control.n == checkpoint.treatment.n == 96
    assert checkpoint.control.successes == 24 and checkpoint.treatment.successes == 72
    from math import log

    from scipy.special import betaln

    from increment.sequential_source import DEFAULT_BERNOULLI_PRIOR_WEIGHT

    a, b = (
        (1.0, 1.0)
        if baseline_rate is None
        else (
            DEFAULT_BERNOULLI_PRIOR_WEIGHT * baseline_rate,
            DEFAULT_BERNOULLI_PRIOR_WEIGHT * (1 - baseline_rate),
        )
    )
    expected_log_e = (
        betaln(a + 24, b + 72) + betaln(a + 72, b + 24) - 2 * betaln(a, b) + 192 * log(2)
    )
    assert float(row.require_exact_sequential_result().log_e) == pytest.approx(
        expected_log_e, abs=1e-10
    )


@pytest.mark.slow
def test_direct_artifact_source_captures_encouragement_sequential_state():
    from datetime import UTC, datetime

    import pandas as pd

    from increment.query.artifact_contract import unit_day_artifact_extension_catalog
    from increment.query.artifact_reader import ArtifactMomentSource
    from increment.query.session import WarehouseArtifactStore

    connection, defs, (experiment, resolver) = _native_fixture(
        "bernoulli", uptake_only=True, triggered=True
    )
    try:
        events = []
        for arm in ("control", "treatment"):
            for index in range(96):
                unit_id = f"{index:08d}-{arm}"
                events.append(
                    {
                        "unit_id": unit_id,
                        "event": "outcome_event",
                        "value": float(index % 2),
                        "ts": datetime(2025, 1, 1, 1, tzinfo=UTC),
                    }
                )
                if index < 12:
                    events.append(
                        {
                            "unit_id": unit_id,
                            "event": "triggered_event",
                            "value": None,
                            "ts": datetime(2025, 1, 2, tzinfo=UTC),
                        }
                    )
        connection.create_table("events", pd.DataFrame(events))
        context = artifacts.artifact_context(experiment, resolver)
        store = WarehouseArtifactStore(connection, schema_name="direct_sequential")
        extensions = [
            entry.request
            for entry in unit_day_artifact_extension_catalog(context)
            if entry.request.kind
            in {"trigger_population", "trigger_measure_stats", "encouragement_uptake"}
        ]
        reference = publish_unit_day_artifact(experiment, resolver, store, extensions=extensions)
        with ArtifactMomentSource.open(
            store,
            reference,
            expected_context=context,
        ) as source:
            snapshot = source.capture_sequential(finalized=True, as_of=date(2025, 1, 16))

        assert snapshot.registration.models[0].observable == "uptake"
        assert snapshot.records
    finally:
        resolver.close()
        connection.disconnect()


@pytest.mark.slow
def test_native_uptake_only_capture_and_wire_never_need_the_outcome_table(tmp_path):
    import pyarrow.parquet as pq

    from increment.breakout.estimates import LiftEstimates

    connection, _defs, (native_experiment, native_resolver) = _native_fixture(
        "bernoulli", uptake_only=True
    )
    try:
        assert "events" not in connection.list_tables()
        snapshot = workflows.capture_sequential(
            native_experiment, native_resolver, finalized=True, as_of=date(2025, 1, 16)
        )
        rows = view_readout(native_experiment, native_resolver, estimands=("compliance",))
        assert rows[0].metric == "uptake" and rows[0].estimand == "compliance"
        assert "estimation.engine.open_ended_sequential" not in {
            advisory.code for record in rows.metadata.cells for advisory in record.advisories
        }
        assert isinstance(rows, LiftEstimates)
        assert len(rows) == 1 and rows[0].stat_sig()
        checkpoint = rows[0].require_sequential_result().checkpoint
        assert checkpoint.control.n == checkpoint.treatment.n == 96
        assert checkpoint.control.successes == 24
        assert checkpoint.treatment.successes == 72
        daily = view_readout(
            native_experiment,
            native_resolver,
            View(view="asof", grain="asof", completion_policy=True),
            estimands=("compliance",),
        )
        assert len(daily) == 1 and daily[0].ds == date(2025, 1, 16)
        path = tmp_path / "uptake-checkpoint.parquet"
        export_moments(native_experiment, native_resolver, path)
        for specs in ([], [MetricSpec(name="outcome", type="conversion")]):
            replay_experiment, replay_resolver = from_moments(
                pq.read_table(path).to_pylist(),
                metrics=specs,
                design=bound_source(native_resolver).context.design,
            )
            assert sequential_snapshot(replay_experiment, replay_resolver) == snapshot
            _assert_cross_source_readouts_equal(
                view_readout(replay_experiment, replay_resolver, estimands=("compliance",)), rows
            )
            replayed_daily = view_readout(
                replay_experiment,
                replay_resolver,
                View(view="asof", grain="asof", completion_policy=True),
                estimands=("compliance",),
            )
            _assert_cross_source_readouts_equal(replayed_daily, daily)
    finally:
        native_resolver.close()


@pytest.mark.slow
def test_uptake_checkpoint_ignores_unbounded_outcome_retention_in_the_catalog(tmp_path):
    """A compliance-only checkpoint reads uptake, never the outcome table, so a
    retention metric in the source catalog neither makes the facade's completed
    windows contradictory nor trips its encouragement guard; any request that
    consumes outcomes keeps both refusals. The portable replay keeps that same
    catalog (an empty one would not exercise the exemption); the unit-day
    artifact route is the parity case
    `audit-compliance-only-sequential-unbounded-retention-catalog`."""
    import pyarrow.parquet as pq

    from increment.errors import CodedError

    connection, _, native = _native_fixture("bernoulli", uptake_only=True, unbounded_retention=True)
    try:
        assert "events" not in connection.list_tables()
        as_of = date(2025, 1, 16)
        snapshot = workflows.capture_sequential(*native, finalized=True, as_of=as_of)
        uptake_rows = view_readout(*native, estimands=("compliance",))
        assert len(uptake_rows) == 1 and uptake_rows[0].metric == "uptake"
        assert "estimation.engine.open_ended_sequential" not in {
            advisory.code for record in uptake_rows.metadata.cells for advisory in record.advisories
        }
        (row,) = view_readout(
            *native,
            scope=View(view="asof", grain="asof", completion_policy=True),
            estimands=("compliance",),
        )
        assert row.estimand == "compliance" and row.ds == as_of
        assert row.sequential_result is not None
        checkpoint = row.sequential_result.checkpoint
        assert checkpoint.control.n == checkpoint.treatment.n == 96
        assert checkpoint.control.successes == 24 and checkpoint.treatment.successes == 72
        daily = view_readout(
            *native,
            scope=View(view="asof", grain="asof", completion_policy=True),
            estimands=("compliance",),
        )
        from dataclasses import replace

        from increment import run

        path = tmp_path / "uptake-retention-catalog.parquet"
        export_moments(*native, path=path)
        replay_rows = pq.read_table(path).to_pylist()
        experiment, resolver = from_moments(
            replay_rows,
            metrics=[
                MetricSpec(name="outcome", type="conversion", window_days=2),
                MetricSpec(name="stay", type="retention", threshold_days=1),
            ],
            design=bound_source(native[1]).context.design,
        )
        experiment = replace(
            experiment,
            views=(
                View(view="run", grain="total"),
                View(view="asof", grain="asof", completion_policy=True),
            ),
        )
        combined = run(
            experiment,
            resolver,
            estimands=("compliance",),
        )
        assert {cell.identity.key.metric for cell in combined.cells} == {"uptake"}
        assert {cell.identity.key.estimand for cell in combined.cells} == {"compliance"}
        replay = from_moments(
            pq.read_table(path).to_pylist(),
            metrics=[
                MetricSpec(name="outcome", type="conversion", window_days=2),
                MetricSpec(name="stay", type="retention", threshold_days=1),
            ],
            design=bound_source(native[1]).context.design,
        )
        assert [metric.name for metric in workflows.metrics(*replay)] == ["outcome", "stay"]
        assert sequential_snapshot(*replay) == snapshot
        replayed_daily = view_readout(
            *replay,
            scope=View(view="asof", grain="asof", completion_policy=True),
            estimands=("compliance",),
        )
        _assert_cross_source_readouts_equal(replayed_daily, daily)

        # Every request that reads outcomes still meets the retention guards.
        for source in (native, replay):
            for estimands in (("itt",), ("itt", "compliance"), None):
                with pytest.raises(CodedError) as refused:
                    view_readout(
                        *source,
                        scope=View(view="asof", grain="asof", completion_policy=True),
                        estimands=estimands,
                    )
                assert refused.value.code == "breakout.retention.encouragement", estimands
    finally:
        native[1].close()


def _paired_ratio_values():
    return ([(1, 1), (2, 1), (3, 2), (4, 3)] * 24, [(8, 1), (12, 2), (18, 3), (22, 2)] * 24)


@pytest.mark.slow
def test_frame_gaussian_ratio_refuses_before_public_capture(tmp_path):
    specs = [
        MetricSpec(name="outcome", type="ratio", numerator="outcome", denominator="denominator")
    ]
    plan = _plan(specs, "gaussian_ratio")
    control, treatment = _paired_ratio_values()
    frame = _frame([x for x, _ in control], [x for x, _ in treatment])
    frame["denominator"] = [
        component for pair in zip(control, treatment, strict=True) for _numerator, component in pair
    ]
    with pytest.raises(CapabilityError) as raised:
        _analysis(frame, specs, plan)
    assert raised.value.code == "sequential.route.unsupported"


@pytest.mark.slow
def test_scalar_mean_maturity_boundary_matches_frame_native_and_artifact():
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore

    connection, defs, native = _native_fixture("scalar_mean")
    try:
        plan = defs.experiments[0].plan
        assert plan is not None and plan.inference is not None
        reg = plan.inference.registration
        assert reg is not None
        start = date(2025, 1, 1)
        boundary = start + timedelta(days=reg.reveal.longest_window_days - 1)
        specs = [MetricSpec(name="outcome", type="mean", window_days=2)]
        frame_reg = SequentialRegistration.model_validate(
            {
                **reg.model_dump(),
                "definitions_id": sequential_definition_id(
                    [synthesise_metric(spec) for spec in specs],
                    Randomized(control_group="control"),
                    transformations=specs,
                    source_mapping=frame_observation_mapping(
                        unit="unit", group="arm", date="day", exposure_date="exposed"
                    ),
                ),
            }
        )
        frame = _frame([1, 2, 3, 4] * 24, [6, 10, 14, 18] * 24)
        frame["day"] = frame["exposed"] = start
        panel = from_frame(
            frame,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            control="control",
            metrics=specs,
            experiment_id="experiment",
            observation_end=boundary,
            plan=plan.model_copy(
                update={"inference": InferenceSpec(kind="asymptotic_mean", registration=frame_reg)}
            ),
        )
        store = WarehouseArtifactStore(connection, schema_name="artifacts")
        reference = publish_unit_day_artifact(*native, store=store)
        context = artifact_context(defs, defs.experiments[0], "error")
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        with adopted[1]:
            sources = (panel, native, adopted)
            for source in sources:
                empty = workflows.capture_sequential(
                    *source, finalized=True, as_of=boundary - timedelta(days=1)
                )
                assert not empty.records
            snapshots = [
                workflows.capture_sequential(*source, finalized=True, as_of=boundary)
                for source in sources
            ]
            assert [len(snapshot.records) for snapshot in snapshots] == [192, 192, 192]
            assert snapshots[0].states == snapshots[1].states == snapshots[2].states
            assert (
                _row(panel).require_lift()
                == _row(native).require_lift()
                == _row(adopted).require_lift()
            )
    finally:
        native[1].close()


def _role_plan(specs, *, alpha, q):
    """Always-valid plan carrying a primary, two family secondaries and a guardrail."""
    from fractions import Fraction

    from increment.estimators import (
        JointReveal,
        PredictivePrior,
        SequentialCell,
        SequentialModel,
    )

    design = Randomized(control_group="control")
    prior = PredictivePrior(kind="beta", a=1, b=1)
    reg = SequentialRegistration(
        source_id="experiment",
        definitions_id=sequential_definition_id(
            [synthesise_metric(spec) for spec in specs],
            design,
            transformations=specs,
            source_mapping=frame_observation_mapping(
                unit="unit", group="arm", exposure_date="exposure"
            ),
        ),
        control_group="control",
        committed_before_data=True,
        reveal=JointReveal(
            filtration_id="joint-units-v1",
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=14,
        ),
        models=tuple(
            SequentialModel(
                metric=spec.name,
                law="bernoulli",
                control_prior=prior,
                treatment_prior=prior,
                positive_population_control=True,
            )
            for spec in specs
        ),
        roster=(
            SequentialCell(metric="checkout", group_id="treatment", alpha=Fraction(alpha)),
            SequentialCell(
                metric="signups", group_id="treatment", alpha=Fraction(alpha), family=True
            ),
            SequentialCell(
                metric="sessions", group_id="treatment", alpha=Fraction(alpha), family=True
            ),
            SequentialCell(
                metric="refunds",
                group_id="treatment",
                alpha=Fraction(alpha),
                alternative="less",
                null_lift=Fraction(1, 50),
            ),
        ),
        q=Fraction(q),
    )
    return AnalysisPlan(
        alpha=alpha,
        q=q,
        primary="checkout",
        secondaries=["signups", "sessions"],
        guardrails=[ExperimentMetric(metric="refunds", margin=0.02)],
        inference=InferenceSpec(kind="always_valid", registration=reg),
    )


@pytest.mark.slow
def test_always_valid_plan_reports_every_role_at_its_declared_budget():
    """Contract: the primary at alpha, each guardrail one-sided at alpha unsplit,
    and the secondaries as an e-BH family at q -- every role reported, and only
    family members carry a discovery verdict."""
    from fractions import Fraction

    import pandas as pd

    alpha, q = 0.05, 0.20
    specs = [
        MetricSpec(name="checkout", type="conversion"),
        MetricSpec(name="signups", type="conversion"),
        MetricSpec(name="sessions", type="conversion"),
        MetricSpec(name="refunds", type="conversion", preferred_direction="decrease"),
    ]
    plan = _role_plan(specs, alpha=alpha, q=q)
    frame = pd.DataFrame(
        [
            {
                "unit": f"{i:08d}-{arm}",
                "arm": arm,
                "checkout": int(arm == "treatment" and i % 2 == 0 or i % 4 == 0),
                "signups": int(arm == "treatment" and i % 3 != 0 or i % 5 == 0),
                "sessions": int(i % 2 == 0),
                "refunds": int(i % 7 == 0),
                "exposure": i,
            }
            for i in range(100)
            for arm in ("control", "treatment")
        ]
    )
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    observed = {}
    for row in view_readout(experiment, resolver):
        # run() is typed as a union; these are arm rows, not contrasts.
        assert isinstance(row, LiftEstimate)
        assert row.multiplicity_status == "declared_plan"
        observed[row.metric] = (
            row.role,
            row.inference,
            row.alternative,
            row.require_sequential_result().decision_alpha,
            row.discovery,
            row.family_axes,
        )
    assert observed["checkout"] == (
        "primary",
        "always_valid",
        "two-sided",
        Fraction(alpha),
        None,
        None,
    )
    assert observed["refunds"] == ("guardrail", "always_valid", "less", Fraction(alpha), None, None)
    assert observed["signups"][:3] == ("secondary", "always_valid", "two-sided")
    assert observed["sessions"][:3] == ("secondary", "always_valid", "two-sided")
    assert observed["signups"][4] is True and observed["signups"][5] == ("metric", "arm")
    assert observed["sessions"][4] is False and observed["sessions"][5] == ("metric", "arm")


def test_missing_sequential_allocation_explains_actual_design_and_recovers():
    import copy
    import pickle

    from increment.errors import CapabilityError

    spec = MetricSpec(name="outcome", type="mean")
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
    frame = _frame([0, 1, 2], [1, 3, 5])

    with pytest.raises(CapabilityError) as refused:
        from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(control_group="control"),
            metrics=[spec],
            experiment_id="experiment",
            plan=plan,
            exposure_date="exposure",
        )

    refusal = refused.value
    assert refusal.code == "sequential.source.invalid"
    assert refusal.context["required"] == "actual assignment allocation"
    assert refusal.context["route"] == "design.allocation"
    for restored in (copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
        assert type(restored) is type(refusal)
        assert restored.code == refusal.code
        assert restored.context == refusal.context

    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5}),
        metrics=[spec],
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    rows = view_readout(experiment, resolver)
    assert len(rows) == 1
    assert rows[0].metric == "outcome"


@pytest.mark.integration
def test_definition_sequential_allocation_guides_to_experiment_field(tmp_path):
    import copy
    import pickle

    import yaml

    from increment.errors import CapabilityError

    connection, definitions, seeded_analysis = _native_fixture("scalar_mean")
    corrected = None
    try:
        experiment = definitions.experiments[0]
        plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
        missing = experiment.model_copy(update={"plan": plan, "allocation": None})
        missing_definitions = definitions.model_copy(update={"experiments": (missing,)})
        path = tmp_path / "automatic.yaml"
        path.write_text(yaml.safe_dump(missing_definitions.model_dump(mode="json")))

        with pytest.raises(CapabilityError) as refused:
            from_definitions(path, connection, experiment_name="experiment", store="none")

        refusal = refused.value
        assert refusal.code == "sequential.source.invalid"
        assert refusal.context["required"] == "actual assignment allocation"
        assert refusal.context["route"] == "experiment.allocation"
        assert refusal.context["mechanism"] == "randomized"
        for restored in (copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
            assert type(restored) is type(refusal)
            assert restored.code == refusal.code
            assert restored.context == refusal.context

        declared = missing.model_copy(update={"allocation": {"control": 0.5, "treatment": 0.5}})
        corrected_definitions = definitions.model_copy(update={"experiments": (declared,)})
        path.write_text(yaml.safe_dump(corrected_definitions.model_dump(mode="json")))
        corrected = from_definitions(path, connection, experiment_name="experiment", store="none")
        workflows.capture_sequential(*corrected, finalized=True, as_of=date(2025, 1, 20))
        rows = view_readout(*corrected)
        assert len(rows) == 1
        assert rows[0].metric == "outcome"
    finally:
        if corrected is not None:
            cast(Any, corrected[1]).close()
        seeded_analysis[1].close()
        connection.disconnect()


def test_encouragement_sequential_allocation_keeps_its_design_and_recovers():
    import copy
    import pickle

    import pandas as pd

    from increment.errors import CapabilityError
    from increment.semantics.design import Encouragement, UptakeSpec

    frame = pd.DataFrame(
        [
            {
                "unit": f"{arm}{i}",
                "arm": arm,
                "outcome": float(i + shift),
                "clicked": i % 2,
                "exposure": i,
            }
            for arm, shift in (("control", 0), ("treatment", 2))
            for i in range(8)
        ]
    )
    spec = MetricSpec(name="outcome", type="mean")
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
    design = Encouragement(control_group="control", uptake=UptakeSpec(fact="clicked"))

    with pytest.raises(CapabilityError) as refused:
        from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=design,
            uptake="clicked",
            metrics=[spec],
            experiment_id="encouragement",
            plan=plan,
            exposure_date="exposure",
        )

    refusal = refused.value
    assert refusal.code == "sequential.source.invalid"
    assert refusal.context["route"] == "design.allocation"
    assert refusal.context["mechanism"] == "encouragement"
    for restored in (copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
        assert type(restored) is type(refusal)
        assert restored.code == refusal.code
        assert restored.context == refusal.context

    corrected_design = design.model_copy(update={"allocation": {"control": 0.5, "treatment": 0.5}})
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=corrected_design,
        uptake="clicked",
        metrics=[spec],
        experiment_id="encouragement",
        plan=plan,
        exposure_date="exposure",
    )
    assert isinstance(corrected_design, Encouragement)
    rows = view_readout(experiment, resolver, estimands=("itt",))
    assert len(rows) == 1
    assert rows[0].metric == "outcome"


def _arm_frame(arm, outcomes):
    import pandas as pd

    return pd.DataFrame(
        [
            {"unit": f"{i:08d}-{arm}", "arm": arm, "outcome": value, "exposure": i}
            for i, value in enumerate(outcomes)
        ]
    )


def test_treatment_only_bernoulli_frame_abstains_and_replays_without_a_decision(tmp_path):
    import pyarrow.parquet as pq

    from increment.estimation.results import row_decision_available

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    analysis = _analysis(_arm_frame("treatment", [1] * 12), specs, plan)
    original = _row(analysis)
    assert original.stat_sig() is False
    assert original.require_sequential_result().bounds.status == "abstained"
    assert row_decision_available(original) is False

    path = tmp_path / "checkpoint.parquet"
    export_moments(*analysis, path=path)
    payload = pq.read_table(path).to_pylist()
    replay = from_moments(payload, metrics=specs, control="control")
    replayed = _row(replay)
    assert replayed.require_sequential_result() == original.require_sequential_result()
    assert row_decision_available(replayed) is False


def test_bernoulli_control_revealed_later_restores_the_decision():
    import pandas as pd

    from increment.estimation.results import row_decision_available

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    before = _row(_analysis(_arm_frame("treatment", [1] * 12), specs, plan))
    assert row_decision_available(before) is False

    revealed = pd.concat([_arm_frame("treatment", [1] * 12), _arm_frame("control", [0] * 12)])
    after = _row(_analysis(revealed, specs, plan))
    assert after.stat_sig() is True
    assert after.require_sequential_result().bounds.status == "interval"
    assert row_decision_available(after) is True


def test_zero_event_enrolled_control_keeps_its_decision():
    import pandas as pd

    from increment.estimation.results import row_decision_available

    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = _plan(specs, "bernoulli")
    frame = pd.concat([_arm_frame("treatment", [1] * 12), _arm_frame("control", [0] * 12)])
    row = _row(_analysis(frame, specs, plan))
    assert row.stat_sig() is True
    assert row.require_sequential_result().bounds.lower > 0
    assert row_decision_available(row) is True


pytestmark = pytest.mark.integration


def _finalized_checkpoint_panel(controls):
    """One finalized assigned checkpoint: `controls` control units and two treatment units."""
    import pyarrow as pa

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    units = [f"c{i}" for i in range(controls)] + ["t0", "t1"]
    arms = ["control"] * controls + ["treatment"] * 2
    frame = pa.table(
        {
            "unit": pa.array(units, pa.string()),
            "arm": pa.array(arms, pa.string()),
            "day": pa.array(["d1"] * len(units), pa.string()),
            "exposed": pa.array(["d1"] * len(units), pa.string()),
            "outcome": pa.array([0.0] * len(units), pa.float64()),
        }
    )
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    experiment, resolver = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        metrics=specs,
        experiment_id="experiment",
        observation_end="d4",
        plan=_plan(specs, "bernoulli", date="day", exposure_date="exposed", design=design),
        design=design,
    )
    workflows.capture_sequential(experiment, resolver, finalized=True, as_of="d4")
    return experiment, resolver


@pytest.mark.parametrize(("controls", "failed"), [(21, True), (20, False)])
def test_registered_asof_projection_keeps_checkpoint_integrity_and_roster(controls, failed):
    """The as-of projection of one finalized assigned checkpoint keeps that checkpoint's
    integrity result and its declared roster."""
    experiment, resolver = _finalized_checkpoint_panel(controls)
    rows = view_readout(
        experiment, resolver, View(view="asof", grain="asof", completion_policy=True)
    )
    scope = next(iter(rows.metadata.scope.by_source.values()))
    (integrity,) = scope.integrity
    assert (integrity.status == "failed") == failed
    assert integrity.observed == {"control": controls, "treatment": 2}
    assert integrity.expected == {"control": 0.5, "treatment": 0.5}
    checkpoint = view_readout(experiment, resolver)
    (checkpoint_integrity,) = next(iter(checkpoint.metadata.scope.by_source.values())).integrity
    assert integrity == checkpoint_integrity
    roster = next(r for r in scope.rosters if r.analysis_population == "assigned")
    checkpoint_roster = next(
        r
        for r in next(iter(checkpoint.metadata.scope.by_source.values())).rosters
        if r.analysis_population == "assigned"
    )
    assert roster == checkpoint_roster


def test_registered_asof_checkpoint_integrity_and_roster_survive_reopen(tmp_path):
    """A saved as-of-only run reopens with the checkpoint's failed assignment check and roster."""
    from dataclasses import replace

    from increment import RunResult, run
    from increment.store import ParquetResultsStore

    experiment, resolver = _finalized_checkpoint_panel(21)
    asof = View(view="asof", grain="asof", completion_policy=True)
    store = ParquetResultsStore(tmp_path)
    result = run(
        replace(experiment, views=(asof,)),
        resolver,
        results_store=store,
    )
    handle = store.open_run(
        result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
    )
    reopened = RunResult.from_handle(handle, registration=experiment.registration)

    assert result.metadata is not None
    assert reopened.metadata is not None
    saved_scope = next(iter(result.metadata.scope.by_source.values()))
    reopened_scope = next(iter(reopened.metadata.scope.by_source.values()))
    (integrity,) = reopened_scope.integrity
    assert integrity.status == "failed"
    assert reopened_scope.integrity == saved_scope.integrity
    assert reopened_scope.rosters == saved_scope.rosters
    assert reopened.decisions.program.status == "not_evaluated"
    assert reopened.decisions.program.reason_codes == ("decision.primary.not_evaluated",)
