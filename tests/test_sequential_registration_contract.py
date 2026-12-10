"""Pre-data observation identity, compliance policy and public runtime behavior."""

from datetime import date, timedelta
from fractions import Fraction
from typing import Any

import pytest
from ibis.backends.duckdb import Backend as DuckDBBackend

from increment import View, from_frame, from_moments, from_unit_day_artifact, workflows
from increment.artifacts import publish_unit_day_artifact
from increment.errors import CapabilityError, CodedError, InvalidRequestError
from increment.estimation.results import LiftEstimate
from increment.estimators import (
    SequentialCell,
    SequentialCompliancePolicy,
    SequentialRegistration,
)
from increment.frame import MetricSpec
from increment.semantics.sequential import ScalarMeanModel
from increment.workflows import (
    capture_sequential,
    experiment_definition,
    export_moments,
    sequential_snapshot,
)
from tests.analysis_factory import make_binding, view_readout
from tests.sequential_cases import UnreadFrame
from tests.test_sequential_public_sources import (
    _analysis,
    _frame,
    _native_fixture,
    _native_inputs,
    _native_pair,
    _plan,
    _row,
)


def _uptake_design():
    """The encouragement identification the uptake fixtures are built with."""
    from increment.semantics.design import Encouragement

    return Encouragement.model_validate(
        {
            "control_group": "control",
            "one_sided": False,
            "uptake": {"fact": "clicked", "window_days": 2},
            "exclusion_restriction": {"justification": "inert encouragement"},
        }
    )


@pytest.mark.parametrize("role", ["unit", "group", "date", "exposure_date"])
def test_initial_panel_mapping_mismatch_refuses_before_frame_access(role):
    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    plan = _plan(specs, "bernoulli", date="day", exposure_date="exposed")
    mapping = {"unit": "unit", "group": "arm", "date": "day", "exposure_date": "exposed"}
    mapping[role] = "another_column"
    with pytest.raises(CapabilityError) as exc:
        from_frame(
            UnreadFrame(),
            shape="panel",
            unit=mapping["unit"],
            group=mapping["group"],
            date=mapping["date"],
            exposure_date=mapping["exposure_date"],
            control="control",
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
        )
    assert exc.value.code == "sequential.source.invalid"


@pytest.mark.parametrize("role", ["unit", "group"])
def test_initial_summary_mapping_mismatch_refuses_before_frame_access(role):
    specs = [MetricSpec(name="outcome", type="conversion")]
    mapping = {"unit": "unit", "group": "arm"}
    mapping[role] = "another_column"
    with pytest.raises(CapabilityError) as exc:
        from_frame(
            UnreadFrame(),
            shape="summary",
            unit=mapping["unit"],
            group=mapping["group"],
            control="control",
            metrics=specs,
            experiment_id="experiment",
            plan=_plan(specs, "bernoulli"),
            exposure_date="exposure",
        )
    assert exc.value.code == "sequential.source.invalid"


@pytest.mark.integration
@pytest.mark.parametrize("recipe", ["exposure", "outcome"])
def test_initial_native_mapping_mismatch_refuses_before_querying_new_recipe(recipe):

    connection, definitions, (original_experiment, original_resolver) = _native_fixture("bernoulli")
    try:
        field = "exposures" if recipe == "exposure" else "fact_sources"
        declarations = getattr(definitions, field)
        changed = declarations[0].model_copy(update={"sql": "SELECT * FROM must_never_be_read"})
        definitions = definitions.model_copy(update={field: (changed, *declarations[1:])})
        with pytest.raises(CapabilityError) as exc:
            source_experiment, source_resolver = make_binding(
                connection,
                definitions,
                experiment=experiment_definition(original_experiment, original_resolver),
            )
            capture_sequential(
                source_experiment, source_resolver, finalized=True, as_of=date(2025, 1, 16)
            )
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


def _explicit_mean_plan(specs, design):
    """A caller-written asymptotic registration bound to *design*."""
    from increment.frame import synthesise_metric
    from increment.semantics.models import AnalysisPlan, InferenceSpec
    from increment.sequential_source import frame_observation_mapping, sequential_definition_id
    from tests.asymptotic_cases import mean_model, mean_registration

    registration = mean_registration(
        definitions_id=sequential_definition_id(
            [synthesise_metric(s) for s in specs],
            design,
            transformations=specs,
            source_mapping=frame_observation_mapping(
                unit="unit", group="arm", date=None, exposure_date="exposure"
            ),
        ),
        models=(mean_model("outcome"),),
    )
    return AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="asymptotic_mean", registration=registration),
    )


@pytest.mark.grid("each declared non-independent scheme on both laws and both registration routes")
@pytest.mark.parametrize("law", ["bernoulli", "scalar_mean"])
@pytest.mark.parametrize("scheme", ["blocked", "adaptive", "quota", "fixed_counts"])
@pytest.mark.parametrize("registered", ["automatic", "explicit"])
def test_non_independent_assignment_refuses_before_frame_access(law, scheme, registered):
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme=scheme,
    )
    if law == "bernoulli":
        specs = [MetricSpec(name="outcome", type="conversion")]
        kind = "always_valid"
        explicit = _plan(specs, "bernoulli", design=design)
    else:
        specs = [MetricSpec(name="outcome", type="mean")]
        kind = "asymptotic_mean"
        explicit = _explicit_mean_plan(specs, design)
    automatic = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind=kind))
    plan = explicit if registered == "explicit" else automatic
    with pytest.raises(CapabilityError) as exc:
        from_frame(
            UnreadFrame(),
            shape="summary",
            unit="unit",
            group="arm",
            exposure_date="exposure",
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            design=design,
        )
    assert exc.value.code == "sequential.route.unsupported"
    assert exc.value.context["allocation_scheme"] == scheme


@pytest.mark.parametrize("scheme", [None, "independent"])
def test_independent_or_omitted_assignment_still_registers_automatically(scheme):
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme=scheme,
    )
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="always_valid"))
    experiment, resolver = _summary(_arm_rows(("control", "treatment")), specs, plan, design)
    assert sequential_snapshot(experiment, resolver) is not None
    assert design.allocation_scheme == scheme


def test_negative_bernoulli_null_ratio_refuses_at_registration():
    from tests.sequential_cases import registration

    with pytest.raises(InvalidRequestError) as exc:
        registration(
            cells=(
                SequentialCell(
                    metric="outcome",
                    group_id="treatment",
                    null_lift=Fraction(-2),
                ),
            )
        )
    assert exc.value.code == "sequential.registration.invalid"


def test_public_frame_raw_checkpoint_smoke():
    specs = [MetricSpec(name="outcome", type="conversion")]
    analysis = _analysis(_frame([0, 1], [1, 1]), specs, _plan(specs, "bernoulli"))
    row = _row(analysis)
    result = row.require_sequential_result()
    assert result.checkpoint.control.successes == 1
    assert result.checkpoint.treatment.successes == 2
    assert result.bounds.lower is not None
    assert row.require_lift().value == 1
    assert type(row).model_validate_json(row.model_dump_json()) == row


@pytest.mark.slow
@pytest.mark.parametrize("uptake_only", [False, True])
def test_public_run_uses_captured_randomized_or_encouragement_state_without_live_moments(
    uptake_only,
):
    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=uptake_only)
    try:
        snapshot = capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 16))
        estimands = ("compliance",) if uptake_only else ("itt",)
        expected = list(view_readout(experiment, resolver, estimands=estimands))
        object_types = connection.raw_sql(
            "SELECT table_name, table_type FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchall()
        for name, object_type in object_types:
            if object_type == "VIEW":
                connection.drop_view(name)
            else:
                connection.drop_table(name)
        actual = list(view_readout(experiment, resolver, estimands=estimands))
        assert actual == expected
        assert len(actual) == 1 and actual[0].stat_sig()
        assert actual[0].require_sequential_result().checkpoint.prefix_id == snapshot.prefix_id
    finally:
        connection.disconnect()


@pytest.mark.integration
@pytest.mark.parametrize(
    "field,value",
    [
        ("alpha", Fraction(1, 10)),
        ("alternative", "less"),
        ("null_lift", Fraction(1, 4)),
        ("family", True),
    ],
)
def test_uptake_registration_must_match_explicit_compiled_policy(field, value):
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = experiment_definition(experiment, resolver).plan
        assert plan is not None and plan.inference is not None
        reg = plan.inference.registration
        assert reg is not None
        cell = reg.roster[0].model_copy(update={field: value})
        reg = SequentialRegistration.model_validate({**reg.model_dump(), "roster": (cell,)})
        policy = SequentialCompliancePolicy(alpha=Fraction(1, 20))
        changed = plan.model_copy(
            update={
                "inference": plan.inference.model_copy(update={"registration": reg}),
                "compliance": policy,
            }
        )
        with pytest.raises(CapabilityError) as exc:
            compile_decision_plan(
                changed, workflows.metrics(experiment, resolver), design=_uptake_design()
            )
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_matching_compliance_family_q_compiles():
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = experiment_definition(experiment, resolver).plan
        assert plan is not None and plan.inference is not None
        registration = plan.inference.registration
        assert registration is not None
        cell = registration.roster[0].model_copy(update={"family": True})
        registration = registration.model_copy(update={"roster": (cell,)})
        changed = plan.model_copy(
            update={
                "inference": plan.inference.model_copy(update={"registration": registration}),
                "compliance": SequentialCompliancePolicy(
                    alpha=cell.alpha,
                    family=True,
                ),
            }
        )
        compiled = compile_decision_plan(
            changed, workflows.metrics(experiment, resolver), design=_uptake_design()
        )
        assert compiled.q == float(registration.q)
    finally:
        connection.disconnect()


@pytest.mark.integration
@pytest.mark.parametrize("registered_q", [Fraction(1, 2), Fraction(0.1) + Fraction(1, 10**100)])
def test_compliance_family_q_must_match_compiled_plan(registered_q):
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = experiment_definition(experiment, resolver).plan
        assert plan is not None and plan.inference is not None
        registration = plan.inference.registration
        assert registration is not None
        cell = registration.roster[0].model_copy(update={"family": True})
        registration = registration.model_copy(update={"q": registered_q, "roster": (cell,)})
        changed = plan.model_copy(
            update={
                "inference": plan.inference.model_copy(update={"registration": registration}),
                "compliance": SequentialCompliancePolicy(
                    alpha=cell.alpha,
                    family=True,
                ),
            }
        )
        with pytest.raises(CapabilityError) as exc:
            compile_decision_plan(
                changed, workflows.metrics(experiment, resolver), design=_uptake_design()
            )
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_multiple_uptake_models_refuse_single_compliance_policy():
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = experiment_definition(experiment, resolver).plan
        assert plan is not None and plan.inference is not None
        registration = plan.inference.registration
        assert registration is not None
        second_model = registration.models[0].model_copy(update={"metric": "uptake_2"})
        second_cell = registration.roster[0].model_copy(update={"metric": "uptake_2"})
        registration = registration.model_copy(
            update={
                "models": (*registration.models, second_model),
                "roster": (*registration.roster, second_cell),
            }
        )
        changed = plan.model_copy(
            update={"inference": plan.inference.model_copy(update={"registration": registration})}
        )
        with pytest.raises(CapabilityError) as exc:
            compile_decision_plan(
                changed, workflows.metrics(experiment, resolver), design=_uptake_design()
            )
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_uptake_column_override_must_match_initial_registration():
    from increment.frame import synthesise_metric
    from increment.semantics.models import AnalysisPlan, InferenceSpec
    from increment.sequential_source import frame_observation_mapping, sequential_definition_id

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        design = _uptake_design()
        specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
        declared = experiment_definition(experiment, resolver).plan
        assert declared is not None and declared.inference is not None
        registered = declared.inference.registration
        assert registered is not None
        reg = SequentialRegistration.model_validate(
            {
                **registered.model_dump(),
                "definitions_id": sequential_definition_id(
                    [synthesise_metric(s) for s in specs],
                    design,
                    transformations=specs,
                    source_mapping=frame_observation_mapping(
                        unit="unit",
                        group="arm",
                        date="day",
                        exposure_date="exposed",
                        uptake="clicked",
                    ),
                ),
            }
        )
        plan = AnalysisPlan(
            inference=InferenceSpec(kind="always_valid", registration=reg),
            compliance=SequentialCompliancePolicy(alpha=reg.roster[0].alpha),
        )
        with pytest.raises(CapabilityError) as exc:
            from_frame(
                UnreadFrame(),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="exposed",
                uptake="different_clicked_column",
                metrics=specs,
                design=design,
                experiment_id=reg.source_id,
                plan=plan,
            )
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_compliance_shortcut_without_uptake_refuses_before_checkpoint_or_outcomes():
    connection, _, (experiment, resolver) = _native_fixture("bernoulli")
    try:
        connection.drop_table("events")
        with pytest.raises(CapabilityError) as exc:
            view_readout(experiment, resolver, estimands=("compliance",))
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_encouragement_asof_requires_completion_before_capture():
    from increment.errors import InvalidRequestError

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        with pytest.raises(InvalidRequestError) as exc:
            view_readout(
                experiment, resolver, View(view="asof", grain="asof"), estimands=("compliance",)
            )
        assert exc.value.code == "readout.encouragement.asof_completion"
        with pytest.raises(CapabilityError) as missing:
            view_readout(
                experiment,
                resolver,
                View(view="asof", grain="asof", completion_policy=True),
                estimands=("compliance",),
            )
        assert missing.value.code == "sequential.capture.required"
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_compliance_policy_wire_roundtrip_and_mismatch_rejection():
    from increment.decision_wire import compiled_plan_from_dict, compiled_plan_to_dict
    from increment.errors import WireFormatError
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = compile_decision_plan(
            experiment_definition(experiment, resolver).plan,
            workflows.metrics(experiment, resolver),
            design=_uptake_design(),
        )
        payload = compiled_plan_to_dict(plan)
        assert compiled_plan_from_dict(payload) == plan
        bad = {**payload, "compliance": None}
        with pytest.raises(WireFormatError) as exc:
            compiled_plan_from_dict(bad)
        assert exc.value.code == "wire.compiled_plan.compliance_mismatch"
    finally:
        connection.disconnect()


@pytest.mark.parametrize("correction", ["bh", "bonferroni"])
def test_breakout_registered_q_mismatch_precedes_missing_checkpoint(correction):
    from increment import MultiplicitySpec
    from tests.test_sequential_public_sources import gaussian_plan

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    cells = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            segment=(("segment", name),),
            family=correction == "bh",
            alpha=Fraction(1, 40),
        )
        for name in ("A", "B")
    )
    requested_q = 0.2
    plan = gaussian_plan(specs, law="bernoulli", cells=cells, date="day", exposure_date="exposed")
    plan = plan.model_copy(
        update={
            "q": requested_q,
            "view_multiplicity": MultiplicitySpec(
                correction=correction, q=requested_q if correction == "bh" else None
            ),
        }
    )
    import pyarrow as pa

    experiment, resolver = from_frame(
        pa.table(
            {
                "user_id": ["c", "t"],
                "variant": ["control", "treatment"],
                "day": [0, 0],
                "exposed": [0, 0],
                "segment": ["A", "A"],
                "outcome": [0, 1],
            }
        ),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        plan=plan,
    )
    with pytest.raises(CapabilityError) as exc:
        view_readout(experiment, resolver, View(view="breakout", grain="total"))
    assert exc.value.code == "sequential.source.invalid"


@pytest.mark.parametrize("arms", [("treatment",), ("t0", "t1")])
def test_breakout_bonferroni_allocation_precedes_missing_checkpoint(arms):
    import pyarrow as pa

    from increment import MultiplicitySpec
    from tests.test_sequential_public_sources import gaussian_plan

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    cells = tuple(
        SequentialCell(
            metric="outcome",
            group_id=arm,
            segment=(("segment", name),),
            alpha=Fraction(1, 20 * len(arms)),
        )
        for arm in arms
        for name in ("A", "B")
    )
    plan = gaussian_plan(specs, law="bernoulli", cells=cells, date="day", exposure_date="exposed")
    plan = plan.model_copy(
        update={
            "primary": "outcome",
            "secondaries": (),
            "view_multiplicity": MultiplicitySpec(correction="bonferroni"),
        }
    )
    experiment, resolver = from_frame(
        pa.table(
            {
                "user_id": ["c", "t"],
                "variant": ["control", arms[0]],
                "day": [0, 0],
                "exposed": [0, 0],
                "segment": ["A", "A"],
                "outcome": [0, 1],
            }
        ),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed",
        control="control",
        metrics=specs,
        plan=plan,
    )
    with pytest.raises(CapabilityError) as exc:
        view_readout(experiment, resolver, View(view="breakout", grain="total"))
    assert exc.value.code == "sequential.source.invalid"


@pytest.mark.integration
def test_corrected_compliance_breakout_retains_pre_read_scope_refusal():
    from increment import MultiplicitySpec
    from increment.errors import UnsupportedRequestError
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = experiment_definition(experiment, resolver).plan
        assert plan is not None
        plan = plan.model_copy(
            update={
                "view_multiplicity": MultiplicitySpec(correction="bonferroni"),
            }
        )
        with pytest.raises(UnsupportedRequestError) as exc:
            compile_decision_plan(
                plan,
                workflows.metrics(experiment, resolver),
                design=_uptake_design(),
                estimands=("compliance",),
            )
        assert exc.value.code == "plan.corrected_encouragement_breakout"
    finally:
        connection.disconnect()


@pytest.mark.slow
def test_artifact_initial_mapping_rejects_changed_saved_recipe_before_relation_access(
    monkeypatch,
):
    from contextlib import contextmanager

    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore

    connection, definitions, (experiment, resolver) = _native_fixture("bernoulli")
    relation_reads = []
    try:
        store = WarehouseArtifactStore(connection, schema_name="artifacts")
        ref = publish_unit_day_artifact(experiment, resolver, store)
        changed = definitions.fact_sources[0].model_copy(
            update={"sql": "SELECT * FROM must_never_be_read"}
        )
        definitions = definitions.model_copy(update={"fact_sources": (changed,)})
        wrong = artifact_context(definitions, definitions.experiments[0], "error")
        original_open_snapshot = store.open_snapshot

        class SnapshotWithChangedContext:
            def __init__(self, snapshot):
                self.snapshot = snapshot

            def __getattr__(self, name):
                return getattr(self.snapshot, name)

            def read_manifest(self, *args, **kwargs):
                manifest = self.snapshot.read_manifest(*args, **kwargs)
                return manifest.model_copy(update={"context": wrong})

            def verify_relation(self, relation, *, expected_role):
                relation_reads.append(expected_role)
                raise AssertionError("sequential recipe validation must precede relation reads")

        @contextmanager
        def open_snapshot_with_changed_context(reference):
            with original_open_snapshot(reference) as snapshot:
                yield SnapshotWithChangedContext(snapshot)

        monkeypatch.setattr(store, "open_snapshot", open_snapshot_with_changed_context)
        with pytest.raises(CapabilityError) as exc:
            from_unit_day_artifact(store, ref, expected_context=wrong)
        assert exc.value.code == "sequential.source.invalid"
        assert relation_reads == []
    finally:
        connection.disconnect()


def test_automatic_registration_normalizes_weights_and_tunes_before_capture():
    import math

    from increment import AnalysisPlan, InferenceSpec, Randomized

    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="asymptotic_mean", expected_decision_sample_size=321),
    )
    experiment, resolver = from_frame(
        _frame([1, 2, 3], [4, 6, 8]),
        shape="summary",
        unit="unit",
        group="arm",
        exposure_date="exposure",
        metrics={"outcome": "mean"},
        design=Randomized(control_group="control", allocation={"control": 0.6, "treatment": 0.1}),
        plan=plan,
    )
    registration = sequential_snapshot(experiment, resolver).registration
    model = registration.models[0]
    assert isinstance(model, ScalarMeanModel)
    assert model.treatment_probability == Fraction(0.1) / (Fraction(0.6) + Fraction(0.1))
    tuned = 321 * float(model.rho) ** 2
    assert tuned - math.log1p(tuned) == pytest.approx(
        -2 * math.log(float(registration.roster[0].alpha)), rel=1e-12
    )


def test_automatic_family_allocation_preserves_subnormal_tails():
    from increment import AnalysisPlan, InferenceSpec, Randomized

    frame = _frame([1, 2, 3], [4, 6, 8])
    frame["other"] = frame["outcome"] + 1
    q = float.fromhex("0x0.0000000000001p-1022")
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        exposure_date="exposure",
        metrics={"outcome": "mean", "other": "mean"},
        design=Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5}),
        plan=AnalysisPlan(
            secondaries=("outcome", "other"),
            q=q,
            inference=InferenceSpec(kind="asymptotic_mean"),
        ),
    )
    registration = sequential_snapshot(experiment, resolver).registration
    assert all(cell.alpha == Fraction(q) / 2 for cell in registration.roster)
    assert sum(cell.alpha for cell in registration.roster) == Fraction(q)


def _final_window_day(experiment, resolver):
    """The last day of the registered reveal window for the native fixture."""

    inference = experiment_definition(experiment, resolver).plan.inference
    assert inference is not None and inference.registration is not None
    return date(2025, 1, 1) + timedelta(days=inference.registration.reveal.longest_window_days - 1)


@pytest.mark.slow
def test_native_and_artifact_capture_include_the_final_window_day(tmp_path):
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore

    connection, definitions, experiment, resolver = _native_pair(tmp_path, "scalar_mean")
    try:
        final_day = _final_window_day(experiment, resolver)
        before = capture_sequential(
            experiment, resolver, finalized=True, as_of=final_day - timedelta(days=1)
        )
        assert len(before.records) == 0
        completed = capture_sequential(experiment, resolver, finalized=True, as_of=final_day)
        assert len(completed.records) == 192
        context = artifact_context(definitions, definitions.experiments[0], "error")
        store = WarehouseArtifactStore(connection, schema_name="final_day_artifacts")
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted_experiment, adopted = from_unit_day_artifact(
            store, reference, expected_context=context
        )
        with adopted:
            restored = capture_sequential(
                adopted_experiment, adopted, finalized=True, as_of=final_day
            )
            assert restored.records == completed.records
            assert restored.states == completed.states
            assert restored.prefix_id == completed.prefix_id
    finally:
        resolver.close()
        connection.disconnect()


@pytest.mark.slow
def test_native_registration_freeze_survives_artifact_publish_and_reopen(tmp_path):
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore

    connection, definitions, experiment, resolver = _native_pair(tmp_path, "scalar_mean")
    try:
        final_day = _final_window_day(experiment, resolver)
        early = capture_sequential(
            experiment, resolver, finalized=True, as_of=final_day - timedelta(days=1)
        )
        assert len(early.records) == 0 and not early.frozen
        completed = capture_sequential(
            experiment, resolver, finalized=True, as_of=final_day, freeze=["outcome"]
        )
        assert completed.frozen[0].cell.metric == "outcome"
        with pytest.raises(CapabilityError) as raised:
            capture_sequential(
                experiment, resolver, finalized=True, as_of=final_day, previous=early
            )
        assert raised.value.code == "sequential.continuation.rewrite"
        assert sequential_snapshot(experiment, resolver).frozen == completed.frozen
        context = artifact_context(definitions, definitions.experiments[0], "error")
        store = WarehouseArtifactStore(connection, schema_name="freeze_artifacts")
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted_experiment, adopted = from_unit_day_artifact(
            store, reference, expected_context=context
        )
        with adopted:
            restored = capture_sequential(
                adopted_experiment, adopted, finalized=True, as_of=final_day, previous=completed
            )
            assert restored.frozen == completed.frozen
            assert restored.prefix_id == completed.prefix_id
            with pytest.raises(CapabilityError) as raised:
                capture_sequential(
                    adopted_experiment, adopted, finalized=True, as_of=final_day, previous=early
                )
            assert raised.value.code == "sequential.continuation.rewrite"
            assert sequential_snapshot(adopted_experiment, adopted).frozen == completed.frozen
    finally:
        resolver.close()
        connection.disconnect()


@pytest.mark.slow
def test_automatic_native_registration_survives_artifact_reopen(tmp_path):
    import yaml

    from increment import Definitions, run
    from increment.builders import from_definitions
    from increment.declarations import thaw
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore

    def retained_rows(result):
        rows = [thaw(cell.components["sequential"][1].fields) for cell in result.cells]
        assert rows
        return rows

    connection, definitions, _ = _native_inputs("scalar_mean")
    try:
        payload = definitions.model_dump(mode="json")
        payload["experiments"][0]["allocation"] = {"control": 0.5, "treatment": 0.5}
        payload["experiments"][0]["start"] = "2025-01-01T00:00:00Z"
        payload["experiments"][0]["end"] = "2025-01-20T00:00:00Z"
        payload["experiments"][0]["plan"] = {
            "primary": "outcome",
            "inference": {"kind": "asymptotic_mean"},
        }
        declared = Definitions.model_validate(payload)
        path = tmp_path / "automatic.yaml"
        path.write_text(yaml.safe_dump(declared.model_dump(mode="json")))
        context = artifact_context(declared, declared.experiments[0], "error")
        experiment, resolver = from_definitions(path, connection, experiment_name="experiment")
        first = capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 16))
        native = run(experiment, resolver)
        assert all(verdict.status == "reject" for verdict in native.decisions.cells)
        expected = retained_rows(native)
        store = WarehouseArtifactStore(connection, schema_name="automatic_artifacts")
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted_experiment, adopted = from_unit_day_artifact(
            store, reference, expected_context=context
        )
        with adopted:
            restored = capture_sequential(
                adopted_experiment, adopted, finalized=True, as_of=date(2025, 1, 16)
            )
            assert restored == first
            actual = retained_rows(run(adopted_experiment, adopted))
            identity_fields = {"source_snapshot_id", "family_id"}
            assert [
                {key: value for key, value in row.items() if key not in identity_fields}
                for row in actual
            ] == [
                {key: value for key, value in row.items() if key not in identity_fields}
                for row in expected
            ]
            assert {row["source_snapshot_id"] for row in actual}.isdisjoint(
                row["source_snapshot_id"] for row in expected
            )
    finally:
        connection.disconnect()


@pytest.mark.slow
def test_registered_native_context_preserves_legacy_policy_digest():
    import hashlib
    import json
    from datetime import UTC, datetime

    from increment.query.artifact_contract import (
        ARTIFACT_DOMAIN_ROOT,
        compile_unit_day_artifact_context,
    )
    from increment.query.artifact_digest import canonical_json

    connection, definitions, _ = _native_fixture("scalar_mean")
    try:
        experiment = definitions.experiments[0].model_copy(
            update={
                "start": datetime(2025, 1, 1, tzinfo=UTC),
                "end": datetime(2025, 1, 20, tzinfo=UTC),
            }
        )
        definitions = definitions.model_copy(update={"experiments": (experiment,)})
        context = compile_unit_day_artifact_context("experiment", definitions)
        legacy = json.loads(context.canonical_json)
        legacy["experiment"]["plan"]["inference"].pop("expected_decision_sample_size", None)
        legacy_json = canonical_json(legacy)
        legacy_digest = hashlib.sha256(
            ARTIFACT_DOMAIN_ROOT + b"context\x00" + legacy_json.encode()
        ).hexdigest()
        assert context.sha256 == legacy_digest
    finally:
        connection.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize("typed", [False, True])
def test_legacy_sequential_wire_rejected_before_payload_rehydration(typed):
    from increment.decision_wire import (
        WireCompiledDecisionPlan,
        compiled_plan_from_dict,
        compiled_plan_to_dict,
        compiled_plan_to_dto,
    )
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = compile_decision_plan(
            experiment_definition(experiment, resolver).plan,
            workflows.metrics(experiment, resolver),
            design=_uptake_design(),
        )
        payload = compiled_plan_to_dict(plan)
        assert payload["wire_version"] == 5
        payload["wire_version"] = 2
        payload["procedures"] = None
        if typed:
            payload["inference"] = compiled_plan_to_dto(plan).inference
        with pytest.raises(CapabilityError) as exc:
            if typed:
                WireCompiledDecisionPlan.model_validate(payload)
            else:
                compiled_plan_from_dict(payload)
        assert exc.value.code == "sequential.continuation.legacy"
    finally:
        connection.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize("cell_alpha", [Fraction(1, 40), Fraction(1, 20)])
def test_same_arm_segmented_compliance_cells_conserve_policy_alpha(cell_alpha):
    from increment.estimators import AlwaysValid
    from increment.plan import compile_decision_plan

    connection, _, (experiment, resolver) = _native_fixture("bernoulli", uptake_only=True)
    try:
        plan = experiment_definition(experiment, resolver).plan
        assert plan is not None and plan.inference is not None
        assert plan.inference.registration is not None
        registration = plan.inference.registration
        cell = registration.roster[0]
        cells = (
            cell.model_copy(update={"segment": (("region", "north"),), "alpha": cell_alpha}),
            cell.model_copy(update={"segment": (("region", "south"),), "alpha": cell_alpha}),
        )
        registration = registration.model_copy(update={"roster": cells})
        changed = plan.model_copy(
            update={
                "inference": plan.inference.model_copy(update={"registration": registration}),
                "compliance": SequentialCompliancePolicy(alpha=Fraction(1, 20)),
            }
        )
        if cell_alpha == Fraction(1, 20):
            with pytest.raises(CapabilityError) as exc:
                compile_decision_plan(
                    changed, workflows.metrics(experiment, resolver), design=_uptake_design()
                )
            assert exc.value.code == "sequential.source.invalid"
            return
        compiled = compile_decision_plan(
            changed, workflows.metrics(experiment, resolver), design=_uptake_design()
        )
        assert isinstance(compiled.inference, AlwaysValid)
        retained = compiled.inference.registration.roster
        assert len(retained) == 2
        assert sum((cell.alpha for cell in retained), Fraction(0)) == Fraction(1, 20)
        assert {cell.group_id for cell in retained} == {"treatment"}
    finally:
        connection.disconnect()


@pytest.mark.slow
def test_legacy_sequential_snapshot_rejected_before_record_replay():
    import json

    from increment.sequential_state import snapshot_from_json

    connection, _, (experiment, resolver) = _native_fixture("bernoulli")
    try:
        snapshot = capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 16))
        payload = json.loads(snapshot.model_dump_json())
        payload["version"] = 1
        payload["records"] = "invalid legacy records must not be decoded"
        with pytest.raises(CapabilityError) as exc:
            snapshot_from_json(json.dumps(payload))
        assert exc.value.code == "sequential.continuation.legacy"
    finally:
        connection.disconnect()


@pytest.mark.parametrize("kind", ["registration", "snapshot", "checkpoint"])
def test_direct_legacy_declarations_refuse_before_field_validation(kind):
    from types import MappingProxyType

    from increment.estimation.sequential_result import SequentialCheckpoint
    from increment.sequential_state import SequentialSnapshot

    model = {
        "registration": SequentialRegistration,
        "snapshot": SequentialSnapshot,
        "checkpoint": SequentialCheckpoint,
    }[kind]
    with pytest.raises(CapabilityError) as exc:
        model.model_validate(MappingProxyType({"version": 1}))
    assert exc.value.code == "sequential.continuation.legacy"


@pytest.mark.parametrize("typed", [False, True])
def test_fixed_wire_refuses_sequential_version_before_payload_rehydration(typed):
    from increment.decision_wire import (
        WireCompiledDecisionPlan,
        compiled_plan_from_dict,
        compiled_plan_to_dict,
        compiled_plan_to_dto,
    )
    from increment.errors import CodedError
    from increment.plan import compile_decision_plan
    from increment.semantics.design import Randomized

    experiment, resolver = _analysis(
        _frame([0, 1], [0, 1]), [MetricSpec(name="outcome", type="conversion")], None
    )
    plan = compile_decision_plan(
        None,
        workflows.metrics(experiment, resolver),
        path="frame",
        design=Randomized(control_group="control"),
    )
    payload = compiled_plan_to_dict(plan)
    assert compiled_plan_from_dict(payload) == plan
    payload["wire_version"] = 5
    payload["procedures"] = None
    if typed:
        payload["inference"] = compiled_plan_to_dto(plan).inference
    with pytest.raises(CodedError) as exc:
        if typed:
            WireCompiledDecisionPlan.model_validate(payload)
        else:
            compiled_plan_from_dict(payload)
    assert exc.value.code == "wire.payload.invalid"


@pytest.mark.slow
def test_fixed_moments_sequential_stamp_requires_sequential_envelope(tmp_path):
    import pyarrow.parquet as pq

    from increment import AnalysisPlan
    from tests.analysis_factory import lift_rows

    connection, definitions, _ = _native_fixture("bernoulli")
    try:
        experiment = definitions.experiments[0].model_copy(
            update={"plan": AnalysisPlan(primary="outcome")}
        )
        definitions = definitions.model_copy(
            update={
                "experiments": (experiment,),
                "metrics": tuple(
                    metric.model_copy(update={"window_days": None})
                    for metric in definitions.metrics
                ),
            }
        )
        source_experiment, source_resolver = make_binding(
            connection, definitions, experiment=experiment
        )
        path = tmp_path / "fixed.parquet"
        export_moments(source_experiment, source_resolver, path)
        payload = pq.read_table(path).to_pylist()
        assert payload and payload[0]["moments_format"] == 12
        supported_experiment, supported_resolver = from_moments(
            payload, metrics=[MetricSpec(name="outcome", type="conversion")], control="control"
        )
        assert (
            lift_rows(view_readout(supported_experiment, supported_resolver))[0].require_lift()
            == lift_rows(view_readout(source_experiment, source_resolver))[0].require_lift()
        )
        with pytest.raises(CapabilityError) as exc:
            from_moments(
                [
                    dict(row, record_kind="sequential_checkpoint", moments_format=9)
                    for row in payload
                ],
                metrics=[MetricSpec(name="outcome", type="conversion")],
                control="control",
            )
        assert exc.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


@pytest.mark.slow
def test_sequential_moments_format8_refuses_before_replay(tmp_path):
    import pyarrow.parquet as pq

    connection, _, (source_experiment, source_resolver) = _native_fixture("bernoulli")
    try:
        capture_sequential(
            source_experiment, source_resolver, finalized=True, as_of=date(2025, 1, 16)
        )
        path = tmp_path / "sequential.parquet"
        export_moments(source_experiment, source_resolver, path)
        payload = pq.read_table(path).to_pylist()
        assert payload and payload[0]["moments_format"] == 10
        supported_experiment, supported_resolver = from_moments(
            payload, metrics=[MetricSpec(name="outcome", type="conversion")], control="control"
        )
        assert sequential_snapshot(supported_experiment, supported_resolver) == sequential_snapshot(
            source_experiment, source_resolver
        )
        with pytest.raises(CapabilityError) as exc:
            from_moments(
                [dict(row, moments_format=8) for row in payload],
                metrics=[MetricSpec(name="outcome", type="conversion")],
                control="control",
            )
        assert exc.value.code == "sequential.continuation.legacy"
    finally:
        connection.disconnect()


# -- Automatic exact multi-arm and predeclared frame segments: the manual
# registration is the oracle; the automatic plan must construct its form.


def _arm_rows(arms, *, n=60, offset=0, levels=None):
    rows = []
    for i in range(n):
        for k, arm in enumerate(arms):
            unit = offset + i
            rows.append(
                {
                    "unit": f"{unit:05d}-{arm}",
                    "arm": arm,
                    "outcome": int((unit * 7 + 3 * k) % 10 < 3 + 2 * k),
                    "other": int((unit * 5 + k) % 10 < 4 + k),
                    "exposure": unit,
                    "segment": levels[unit % len(levels)] if levels else "all",
                }
            )
    import pandas as pd

    return pd.DataFrame(rows)


def _summary(frame, specs, plan, design) -> tuple[Any, Any]:
    return from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        exposure_date="exposure",
        metrics=specs,
        design=design,
        experiment_id="experiment",
        plan=plan,
    )


def _explicit_bernoulli(specs, roster, *, design, q=Fraction(0.1), date=None):
    """A caller-written exact registration over these cells, independent of the builder."""
    from increment.estimators import JointReveal, SequentialModel
    from increment.frame import synthesise_metric
    from increment.sequential_source import (
        bernoulli_prior,
        frame_observation_mapping,
        sequential_definition_id,
    )
    from increment.sequential_state import canonical_id

    prior = bernoulli_prior(None)
    binding = sequential_definition_id(
        [synthesise_metric(s) for s in specs],
        design,
        transformations=specs,
        source_mapping=frame_observation_mapping(
            unit="unit", group="arm", date=date, exposure_date="exposed" if date else "exposure"
        ),
    )
    return SequentialRegistration(
        source_id="experiment",
        definitions_id=binding,
        control_group="control",
        committed_before_data=True,
        reveal=JointReveal(
            filtration_id=canonical_id({"binding": binding, "reveal": "joint_units_v1"}),
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=max((s.window_days or 0 for s in specs), default=0),
        ),
        models=tuple(
            SequentialModel(
                metric=s.name,
                law="bernoulli",
                control_prior=prior,
                treatment_prior=prior,
                positive_population_control=True,
            )
            for s in specs
        ),
        roster=roster,
        q=q,
    )


def _rows(readout):
    return [row.model_dump() for row in readout]


@pytest.mark.slow
def test_automatic_exact_multi_arm_matches_the_manual_registration_end_to_end(tmp_path):
    import pyarrow.parquet as pq

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "a": 0.25, "b": 0.25})
    specs = [
        MetricSpec(name="outcome", type="conversion"),
        MetricSpec(name="other", type="conversion"),
    ]
    automatic = AnalysisPlan(
        primary="outcome", secondaries=["other"], inference=InferenceSpec(kind="always_valid")
    )
    roster = tuple(
        SequentialCell(
            metric=metric,
            group_id=arm,
            alpha=Fraction(0.05) / 2 if metric == "outcome" else Fraction(0.05),
            family=metric == "other",
        )
        for metric in ("outcome", "other")
        for arm in ("a", "b")
    )
    manual = automatic.model_copy(
        update={
            "inference": InferenceSpec(
                kind="always_valid",
                registration=_explicit_bernoulli(specs, roster, design=design),
            )
        }
    )
    arms = ("control", "a", "b")
    first = _arm_rows(arms)
    auto_source_experiment, auto_source_resolver = _summary(first, specs, automatic, design)
    manual_source_experiment, manual_source_resolver = _summary(first, specs, manual, design)
    snapshot = sequential_snapshot(auto_source_experiment, auto_source_resolver)
    assert snapshot == sequential_snapshot(manual_source_experiment, manual_source_resolver)
    rows = view_readout(auto_source_experiment, auto_source_resolver)
    assert _rows(rows) == _rows(view_readout(manual_source_experiment, manual_source_resolver))
    assert {(r.metric, r.group_id, r.role) for r in rows} == {
        (metric, arm, role)
        for metric, role in (("outcome", "primary"), ("other", "secondary"))
        for arm in ("a", "b")
    }
    assert {r.discovery for r in rows if r.metric == "other"} <= {True, False}
    assert all(r.discovery is None for r in rows if r.metric == "outcome")
    assert all(r.require_sequential_result().checkpoint.status == "current" for r in rows)

    # Idempotent replay, then an appended prefix, agree with the manual form.
    assert (
        capture_sequential(
            auto_source_experiment, auto_source_resolver, finalized=True, previous=snapshot
        )
        == snapshot
    )
    import pandas as pd

    later = pd.concat([first, _arm_rows(arms, offset=60)], ignore_index=True)
    auto_later_experiment, auto_later_resolver = _summary(later, specs, automatic, design)
    manual_later_experiment, manual_later_resolver = _summary(later, specs, manual, design)
    appended = capture_sequential(
        auto_later_experiment, auto_later_resolver, finalized=True, previous=snapshot
    )
    assert appended.parent_id == snapshot.prefix_id
    assert appended == capture_sequential(
        manual_later_experiment, manual_later_resolver, finalized=True, previous=snapshot
    )
    assert _rows(view_readout(auto_later_experiment, auto_later_resolver)) == _rows(
        view_readout(manual_later_experiment, manual_later_resolver)
    )

    # Export/import keeps every arm's cell and state.
    path = tmp_path / "multi-arm.parquet"
    export_moments(auto_later_experiment, auto_later_resolver, path)
    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, control="control"
    )
    assert sequential_snapshot(replay_experiment, replay_resolver) == appended
    assert _rows(view_readout(replay_experiment, replay_resolver)) == _rows(
        view_readout(auto_later_experiment, auto_later_resolver)
    )

    # A changed roster, assignment or prefix refuses to continue.
    with pytest.raises(CapabilityError) as roster_changed:
        capture_sequential(
            *_summary(later, specs, automatic.model_copy(update={"q": 0.2}), design),
            finalized=True,
            previous=snapshot,
        )
    assert roster_changed.value.code == "sequential.continuation.rewrite"
    grown = Randomized(
        control_group="control", allocation={"control": 0.5, "a": 0.2, "b": 0.2, "c": 0.1}
    )
    with pytest.raises(CapabilityError) as assignment_changed:
        capture_sequential(
            *_summary(later, specs, automatic, grown), finalized=True, previous=snapshot
        )
    assert assignment_changed.value.code == "sequential.continuation.rewrite"
    rewritten = later.copy()
    rewritten.loc[0, "outcome"] = 1 - rewritten.loc[0, "outcome"]
    with pytest.raises(CapabilityError) as prefix_changed:
        capture_sequential(
            *_summary(rewritten, specs, automatic, design), finalized=True, previous=snapshot
        )
    assert prefix_changed.value.code == "sequential.continuation.rewrite"
    with pytest.raises(CapabilityError) as unregistered_arm:
        _summary(_arm_rows(("control", "a", "c")), specs, automatic, design)
    assert unregistered_arm.value.code == "sequential.source.invalid"


@pytest.mark.slow
def test_automatic_segments_match_the_manual_breakout_and_retain_absent_levels(tmp_path):
    import pyarrow.parquet as pq

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    levels = ("x", "y", "absent")
    automatic = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": levels}),
    )
    roster = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            segment=(("segment", level),),
            family=True,
            alpha=Fraction(0.1) / 3,
        )
        for level in levels
    )
    manual = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(
            kind="always_valid", registration=_explicit_bernoulli(specs, roster, design=design)
        ),
    )
    frame = _arm_rows(("control", "treatment"), levels=("x", "y"))
    auto_source = _summary(frame, specs, automatic, design)
    manual_source = _summary(frame, specs, manual, design)
    snapshot = sequential_snapshot(*auto_source)
    assert snapshot == sequential_snapshot(*manual_source)
    assert {(state.segment, state.n > 0) for state in snapshot.states} == {
        ((("segment", "x"),), True),
        ((("segment", "y"),), True),
        ((("segment", "absent"),), False),
    }
    rows = view_readout(*auto_source, View(view="breakout", grain="total"))
    assert _rows(rows) == _rows(view_readout(*manual_source, View(view="breakout", grain="total")))
    by_level = {row.dimension_value: row for row in rows}
    assert set(by_level) == set(levels)
    absent = by_level["absent"]
    assert absent.discovery is False
    assert absent.sequential_result is not None
    assert absent.sequential_result.checkpoint.status == "missing"
    assert all(row.family_axes == ("metric", "arm", "segment") for row in rows)

    # Whole-window and as-of views keep their existing segmented refusals.
    for source in (auto_source, manual_source):
        with pytest.raises(CapabilityError) as refused:
            view_readout(*source)
        assert refused.value.code == "sequential.source.invalid"

    # A replayed checkpoint retains the segmented state; a moments cube still
    # declares no breakout dimension.
    path = tmp_path / "segments.parquet"
    export_moments(*auto_source, path)
    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, control="control"
    )
    assert sequential_snapshot(replay_experiment, replay_resolver) == snapshot
    with pytest.raises(CapabilityError) as no_catalog:
        view_readout(replay_experiment, replay_resolver, View(view="breakout", grain="total"))
    assert no_catalog.value.code == "evidence.breakout_unavailable"

    # An undeclared level in the data joins no cell; a redeclared family refuses.
    extra = _arm_rows(("control", "treatment"), levels=("x", "y", "z"), offset=60)
    assert capture_sequential(*auto_source, finalized=True, previous=snapshot) == snapshot
    import pandas as pd

    grown_experiment, grown_resolver = _summary(
        pd.concat([frame, extra], ignore_index=True), specs, automatic, design
    )
    appended = capture_sequential(
        grown_experiment, grown_resolver, finalized=True, previous=snapshot
    )
    assert appended.parent_id == snapshot.prefix_id
    assert {state.segment[0][1] for state in appended.states} == set(levels)
    redeclared = automatic.model_copy(
        update={"inference": InferenceSpec(kind="always_valid", segments={"segment": ("x", "y")})}
    )
    with pytest.raises(CapabilityError) as family_changed:
        capture_sequential(
            *_summary(frame, specs, redeclared, design), finalized=True, previous=snapshot
        )
    assert family_changed.value.code == "sequential.continuation.rewrite"


@pytest.mark.slow
def test_direct_frame_totals_construction_reads_registered_segments_like_from_frame():
    import narwhals as nw

    from increment.frame import FrameTotalsSource, from_unit_summary
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    levels = ("x", "y")
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": levels}),
    )
    frame = _arm_rows(("control", "treatment"), levels=levels)
    built = from_unit_summary(
        frame,
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        design=design,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    direct = FrameTotalsSource(
        frame=nw.from_native(frame, eager_only=True),
        unit="unit",
        group="arm",
        moments=[],
        metrics=specs,
        control="control",
        experiment_id="experiment",
        design=design,
        plan=built.plan,
        exposure_date="exposure",
        synthesised_metrics=built.context.metrics,
    )
    snapshot = built.sequential_snapshot()
    assert direct.sequential_snapshot() == snapshot
    assert {state.segment[0][1] for state in snapshot.states} == set(levels)


@pytest.mark.slow
def test_direct_frame_totals_refuses_a_registered_segment_column_absent_from_the_frame():
    import narwhals as nw

    from increment.frame import FrameTotalsSource, from_unit_summary
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": ("x", "y")}),
    )
    frame = _arm_rows(("control", "treatment"), levels=("x", "y"))
    built = from_unit_summary(
        frame,
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        design=design,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    with pytest.raises(InvalidRequestError) as direct:
        FrameTotalsSource(
            frame=nw.from_native(frame.drop(columns=["segment"]), eager_only=True),
            unit="unit",
            group="arm",
            moments=[],
            metrics=specs,
            control="control",
            experiment_id="experiment",
            design=design,
            plan=built.plan,
            exposure_date="exposure",
            synthesised_metrics=built.context.metrics,
        )
    # The public factory validates the same column before projection.
    with pytest.raises(InvalidRequestError) as factory:
        _summary(frame.drop(columns=["segment"]), specs, plan, design)
    assert factory.value.code == "source.frame.metric_missing"
    assert direct.value.code == factory.value.code
    assert direct.value.context.keys() == factory.value.context.keys()
    assert direct.value.context["missing"] == factory.value.context["missing"]


@pytest.mark.slow
def test_automatic_segments_on_a_unit_panel_match_the_manual_registration():
    import pyarrow as pa

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    levels = ("x", "y")
    automatic = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": levels}),
    )
    roster = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            segment=(("segment", level),),
            family=True,
            alpha=Fraction(0.05),
        )
        for level in levels
    )
    manual = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(
            kind="always_valid",
            registration=_explicit_bernoulli(specs, roster, design=design, date="day"),
        ),
    )
    rows = []
    for i in range(40):
        for arm in ("control", "treatment"):
            for day in range(3):
                rows.append(
                    {
                        "unit": f"{i:04d}-{arm}",
                        "arm": arm,
                        "day": day,
                        "exposed": 0,
                        "segment": levels[i % 2],
                        "outcome": int(
                            day == 1 and (i * 7 + (5 if arm == "treatment" else 0)) % 10 < 5
                        ),
                    }
                )
    table = pa.Table.from_pylist(rows)

    def panel(plan):
        experiment, resolver = from_frame(
            table,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=design,
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            observation_end=10,
        )
        capture_sequential(experiment, resolver, finalized=True, as_of=2)
        return experiment, resolver

    breakout = View(view="breakout", grain="total")
    auto_experiment, auto_resolver = panel(automatic)
    manual_experiment, manual_resolver = panel(manual)
    assert sequential_snapshot(auto_experiment, auto_resolver) == sequential_snapshot(
        manual_experiment, manual_resolver
    )
    auto_rows = view_readout(auto_experiment, auto_resolver, breakout)
    assert _rows(auto_rows) == _rows(view_readout(manual_experiment, manual_resolver, breakout))
    assert {row.dimension_value for row in auto_rows} == set(levels)


@pytest.mark.slow
@pytest.mark.parametrize("key", ["safe", "v0"])
def test_panel_segment_named_like_a_scratch_column_keeps_occupied_and_absent_cells(key):
    """A declared segment key may match a model scratch column name.

    Eight units, four per arm, all observed at level x; z is declared and unobserved.
    Expected counts come from the event table below, not from the implementation.
    """
    import pyarrow as pa

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    levels = ("x", "z")
    automatic = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={key: levels}),
    )
    roster = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            segment=((key, level),),
            family=True,
            alpha=Fraction(0.05),
        )
        for level in levels
    )
    manual = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(
            kind="always_valid",
            registration=_explicit_bernoulli(specs, roster, design=design, date="day"),
        ),
    )
    converted = {0, 1, 4, 5, 6}
    rows = []
    for i in range(8):
        arm = "control" if i < 4 else "treatment"
        for day in range(3):
            rows.append(
                {
                    "unit": f"{i:04d}-{arm}",
                    "arm": arm,
                    "day": day,
                    "exposed": 0,
                    key: "x",
                    "outcome": int(day == 1 and i in converted),
                }
            )
    table = pa.Table.from_pylist(rows)

    def panel(plan):
        return from_frame(
            table,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=design,
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            observation_end=10,
        )

    def chained(plan):
        experiment, resolver = panel(plan)
        early = capture_sequential(experiment, resolver, finalized=True, as_of=1)
        continued = capture_sequential(
            experiment, resolver, finalized=True, as_of=2, previous=early
        )
        return experiment, resolver, early, continued

    experiment, resolver, early, snapshot = chained(automatic)
    assert (early.reveal_cursor, snapshot.reveal_cursor) == (1, 2)
    assert snapshot == chained(manual)[3]
    assert {(state.segment, state.n > 0) for state in snapshot.states} == {
        (((key, "x"),), True),
        (((key, "z"),), False),
    }
    for group, successes in (("control", 2), ("treatment", 3)):
        state = snapshot.arm("outcome", group, ((key, "x"),))
        assert (state.n, state.successes) == (4, successes)
        assert snapshot.arm("outcome", group, ((key, "z"),)).n == 0

    rows = view_readout(experiment, resolver, View(view="breakout", grain="total"))
    by_level = {row.dimension_value: row for row in rows}
    assert set(by_level) == set(levels)
    assert by_level["z"].discovery is False
    assert by_level["z"].sequential_result.checkpoint.status == "missing"


@pytest.mark.slow
@pytest.mark.parametrize("key", ["safe", "d0"])
def test_panel_ratio_segment_named_like_a_denominator_column_keeps_every_cell(key):
    """A ratio model's denominator scratch column must not collide with a declared key.

    Eight units, four per arm, observed at level x only; z is declared and unobserved.
    The ratio metric and a conversion metric share the panel, so both model roles run.
    """
    import pyarrow as pa

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [
        MetricSpec(name="amount", type="ratio", numerator="num", denominator="den", window_days=2),
        MetricSpec(name="conv", type="conversion", window_days=2),
    ]
    levels = ("x", "z")
    plan = AnalysisPlan(
        primary="amount",
        inference=InferenceSpec(kind="asymptotic_mean", segments={key: levels}),
    )
    converted = {0, 1, 4, 5, 6}
    rows = []
    for i in range(8):
        arm = "control" if i < 4 else "treatment"
        for day in range(3):
            rows.append(
                {
                    "unit": f"{i:04d}-{arm}",
                    "arm": arm,
                    "day": day,
                    "exposed": 0,
                    key: "x",
                    "num": 1 + i % 3 if day == 1 else 0,
                    "den": 2 if day == 1 else 0,
                    "conv": int(day == 1 and i in converted),
                }
            )
    table = pa.Table.from_pylist(rows)
    experiment, resolver = from_frame(
        table,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        design=design,
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        observation_end=10,
    )
    snapshot = capture_sequential(experiment, resolver, finalized=True, as_of=2)
    occupied = {
        (metric, group, ((key, "x"),), True)
        for metric in ("amount", "conv")
        for group in ("control", "treatment")
    }
    absent = {
        (metric, group, ((key, "z"),), False)
        for metric in ("amount", "conv")
        for group in ("control", "treatment")
    }
    assert {
        (state.metric, state.group_id, state.segment, state.n > 0) for state in snapshot.states
    } == occupied | absent
    for group, successes in (("control", 2), ("treatment", 3)):
        state = snapshot.arm("conv", group, ((key, "x"),))
        assert (state.n, state.mean) == (4, (Fraction(successes, 4),))
        assert snapshot.arm("amount", group, ((key, "x"),)).n == 4


@pytest.mark.integration
def test_automatic_segments_under_an_explicit_bh_view_read_out_at_the_view_level():
    """A declared BH breakout view selects at its own q, and the readout requires
    the registration to carry that level: the automatic roster is registered
    at the view's q and reads out exactly like the manual form written there,
    where a registration left at the plan's q would refuse at the family."""
    from increment import MultiplicitySpec
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    levels = ("x", "y")
    automatic = AnalysisPlan(
        primary="outcome",
        view_multiplicity=MultiplicitySpec(correction="bh", q=0.3),
        inference=InferenceSpec(kind="always_valid", segments={"segment": levels}),
    )
    roster = tuple(
        SequentialCell(
            metric="outcome",
            group_id="treatment",
            segment=(("segment", level),),
            family=True,
            alpha=Fraction(0.05),
        )
        for level in levels
    )
    manual = automatic.model_copy(
        update={
            "inference": InferenceSpec(
                kind="always_valid",
                registration=_explicit_bernoulli(specs, roster, design=design, q=Fraction(0.3)),
            )
        }
    )
    frame = _arm_rows(("control", "treatment"), levels=levels)
    auto_source_experiment, auto_source_resolver = _summary(frame, specs, automatic, design)
    manual_source_experiment, manual_source_resolver = _summary(frame, specs, manual, design)
    assert sequential_snapshot(auto_source_experiment, auto_source_resolver) == sequential_snapshot(
        manual_source_experiment, manual_source_resolver
    )
    assert sequential_snapshot(
        auto_source_experiment, auto_source_resolver
    ).registration.q == Fraction(0.3)
    rows = view_readout(
        auto_source_experiment, auto_source_resolver, View(view="breakout", grain="total")
    )
    assert _rows(rows) == _rows(
        view_readout(
            manual_source_experiment, manual_source_resolver, View(view="breakout", grain="total")
        )
    )
    assert {row.family_q for row in rows if row.method_role == "decision"} == {0.3}
    plan_level = automatic.model_copy(
        update={
            "inference": InferenceSpec(
                kind="always_valid",
                registration=_explicit_bernoulli(specs, roster, design=design),
            )
        }
    )
    with pytest.raises(CapabilityError) as refused:
        view_readout(
            *_summary(frame, specs, plan_level, design), View(view="breakout", grain="total")
        )
    assert refused.value.code == "sequential.source.invalid"


def test_automatic_segments_under_encouragement_keep_the_breakout_estimand_refusal():
    """The manual segmented form under an encouragement design constructs and then
    refuses at run_breakout for want of a declared estimand; the automatic form
    must refuse there too, with the same reason, not earlier with a new one."""
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(justification="inert encouragement"),
        allocation={"control": 0.5, "treatment": 0.5},
    )
    specs = [MetricSpec(name="outcome", type="conversion")]
    automatic = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": ("x", "y")}),
        compliance=SequentialCompliancePolicy(alpha=Fraction(1, 20)),
    )
    frame = _arm_rows(("control", "treatment"), levels=("x", "y"))
    frame["clicked"] = [int(arm != "control" and i % 3 != 0) for i, arm in enumerate(frame["arm"])]
    experiment, resolver = _summary(frame, specs, automatic, design)
    roster = sequential_snapshot(experiment, resolver).registration.roster
    assert {(c.metric, c.estimand, c.segment[0][1]) for c in roster} == {
        (metric, estimand, level)
        for metric, estimand in (("outcome", "itt"), ("uptake", "compliance"))
        for level in ("x", "y")
    }
    assert all(not c.family for c in roster)
    assert {c.alpha for c in roster if c.estimand == "compliance"} == {Fraction(1, 40)}
    with pytest.raises(CapabilityError) as refused:
        view_readout(experiment, resolver, View(view="breakout", grain="total"))
    assert refused.value.code == "sequential.route.unsupported"


@pytest.mark.slow
def test_automatic_exact_multi_arm_on_definitions_matches_the_manual_plan():
    from increment.plan import bind_automatic_sequential_plan
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, Definitions, InferenceSpec
    from increment.sequential_source import native_observation_mapping
    from tests.parity_harness import dataset as ds

    plan = AnalysisPlan(primary="purchase_rate", inference=InferenceSpec(kind="always_valid"))
    definition = ds.multiplicity_definitions_dict(plan=plan)
    definition["metrics"] = [m for m in definition["metrics"] if m["name"] == "purchase_rate"]
    defs = Definitions.model_validate(definition)
    experiment = defs.experiment("exp")
    assert experiment is not None
    design = Randomized(control_group="control", allocation=ds.multiplicity_allocation())
    metrics = [m for m in defs.metrics if m.name in experiment.metric_names]
    mapping = native_observation_mapping(defs, experiment, on_mixed_assignment="error")
    bound = bind_automatic_sequential_plan(
        experiment.plan, metrics, design=design, source_id="exp", source_mapping=mapping
    )
    assert bound is not None and bound.inference is not None
    registration = bound.inference.registration
    assert registration is not None
    assert {(c.group_id, c.alpha) for c in registration.roster} == {
        ("treatment_a", Fraction(0.05) / 2),
        ("treatment_b", Fraction(0.05) / 2),
    }
    manual = plan.model_copy(
        update={"inference": InferenceSpec(kind="always_valid", registration=registration)}
    )
    as_of = ds._EXPERIMENT_END - timedelta(days=1)
    connection = ds.duckdb_connection(ds.multiplicity_event_rows())
    try:
        automatic_source_experiment, automatic_source_resolver = make_binding(
            connection, defs, experiment="exp", plan=bound
        )
        manual_source_experiment, manual_source_resolver = make_binding(
            connection, defs, experiment="exp", plan=manual
        )
        snapshot = capture_sequential(
            automatic_source_experiment, automatic_source_resolver, finalized=True, as_of=as_of
        )
        assert snapshot == capture_sequential(
            manual_source_experiment, manual_source_resolver, finalized=True, as_of=as_of
        )
        assert len(snapshot.records) == 240
        rows = view_readout(automatic_source_experiment, automatic_source_resolver)
        assert _rows(rows) == _rows(view_readout(manual_source_experiment, manual_source_resolver))
        assert {r.group_id for r in rows if isinstance(r, LiftEstimate)} == {
            "treatment_a",
            "treatment_b",
        }
        segmented = bind_automatic_sequential_plan(
            plan.model_copy(
                update={
                    "inference": InferenceSpec(
                        kind="always_valid", segments={"store": ("s0", "s1")}
                    )
                }
            ),
            metrics,
            design=design,
            source_id="exp",
            source_mapping=mapping,
        )
        relational_experiment, relational_resolver = make_binding(
            connection, defs, experiment="exp", plan=segmented
        )
        with pytest.raises(CapabilityError) as refused:
            capture_sequential(
                relational_experiment, relational_resolver, finalized=True, as_of=as_of
            )
        assert refused.value.code == "sequential.route.unsupported"
    finally:
        connection.disconnect()


# -- Typed Boolean/null segment labels: the canonical-string frame is the oracle.

_BOOL_LABELS = {"true": True, "false": False, "__null__": None}
_BOOL_KINDS = ("pandas", "polars", "arrow")


def typed_segment_frame(frame, kind, *, column="segment"):
    """*frame* with *column* rebuilt as the nullable Boolean column its canonical strings name."""
    import pandas as pd

    values = [_BOOL_LABELS[label] for label in frame[column]]
    base = frame.drop(columns=column)
    if kind == "pandas":
        return base.assign(**{column: pd.array(values, dtype="boolean")})
    if kind == "polars":
        import polars as pl

        return pl.from_pandas(base).with_columns(pl.Series(column, values, dtype=pl.Boolean))
    import pyarrow as pa

    return pa.Table.from_pandas(base, preserve_index=False).append_column(
        column, pa.array(values, pa.bool_())
    )


def _occupancy(snapshot):
    return {(state.segment[0][1], state.n > 0) for state in snapshot.states}


@pytest.mark.parametrize("kind", _BOOL_KINDS)
@pytest.mark.parametrize("registered", ["automatic", "explicit"])
@pytest.mark.integration
def test_boolean_and_null_summary_segments_match_the_canonical_string_oracle(kind, registered):
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    levels = ("true", "false", "__null__", "absent")
    if registered == "automatic":
        plan = AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(kind="always_valid", segments={"segment": levels}),
        )
    else:
        roster = tuple(
            SequentialCell(
                metric="outcome",
                group_id="treatment",
                segment=(("segment", level),),
                family=True,
                alpha=Fraction(0.1) / len(levels),
            )
            for level in levels
        )
        plan = AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(
                kind="always_valid",
                registration=_explicit_bernoulli(specs, roster, design=design),
            ),
        )
    canonical = _arm_rows(("control", "treatment"), levels=levels[:3])
    oracle_experiment, oracle_resolver = _summary(canonical, specs, plan, design)
    typed_experiment, typed_resolver = _summary(
        typed_segment_frame(canonical, kind), specs, plan, design
    )

    snapshot = sequential_snapshot(typed_experiment, typed_resolver)
    assert snapshot == sequential_snapshot(oracle_experiment, oracle_resolver)
    assert _occupancy(snapshot) == {(level, level != "absent") for level in levels}
    rows = view_readout(typed_experiment, typed_resolver, View(view="breakout", grain="total"))
    assert _rows(rows) == _rows(
        view_readout(oracle_experiment, oracle_resolver, View(view="breakout", grain="total"))
    )
    by_level = {row.dimension_value: row for row in rows}
    assert set(by_level) == set(levels)
    for level, row in by_level.items():
        status = row.sequential_result.checkpoint.status
        assert (status == "missing") is (level == "absent")


@pytest.mark.parametrize("kind", _BOOL_KINDS)
@pytest.mark.integration
def test_boolean_and_null_panel_segments_match_the_canonical_string_oracle(kind):
    import pandas as pd

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    levels = ("true", "false", "__null__", "absent")
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": levels}),
    )
    canonical = pd.DataFrame(
        [
            {
                "unit": f"{i:04d}-{arm}",
                "arm": arm,
                "day": day,
                "exposed": 0,
                "segment": levels[i % 3],
                "outcome": int(day == 1 and (i * 7 + (5 if arm == "treatment" else 0)) % 10 < 5),
            }
            for i in range(60)
            for arm in ("control", "treatment")
            for day in range(3)
        ]
    )

    def capture(frame):
        source = from_frame(
            frame,
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=design,
            metrics=specs,
            experiment_id="experiment",
            plan=plan,
            observation_end=10,
        )
        capture_sequential(*source, finalized=True, as_of=2)
        return source

    oracle_experiment, oracle_resolver = capture(canonical)
    typed_experiment, typed_resolver = capture(typed_segment_frame(canonical, kind))
    snapshot = sequential_snapshot(typed_experiment, typed_resolver)
    assert snapshot == sequential_snapshot(oracle_experiment, oracle_resolver)
    assert _occupancy(snapshot) == {(level, level != "absent") for level in levels}
    assert _rows(
        view_readout(typed_experiment, typed_resolver, View(view="breakout", grain="total"))
    ) == _rows(
        view_readout(oracle_experiment, oracle_resolver, View(view="breakout", grain="total"))
    )


def test_boolean_segment_levels_must_be_canonical():
    """A Boolean column labels its units "true", "false" or "__null__", so a family that
    declares none of those levels could never fill a cell and refuses when it is built.
    The registration retains its levels sorted, and the refusal names them so."""
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    rows = _arm_rows(("control", "treatment"), levels=("true", "false"))
    frame = rows.drop(columns="segment").assign(is_new=rows["segment"] == "true")

    def build(levels):
        plan = AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(kind="always_valid", segments={"is_new": levels}),
        )
        return _summary(frame, specs, plan, design)

    with pytest.raises(InvalidRequestError) as raised:
        build(("True", "False"))
    assert raised.value.code == "sequential.registration.invalid"
    assert raised.value.context["dimension"] == "is_new"
    assert raised.value.context["declared"] == ("False", "True")
    assert raised.value.context["canonical"] == ("false", "true", "__null__")
    build(("true", "false"))


def test_segmented_whole_window_read_names_breakout_route():
    """A segmented family is read by segment; a whole-window read names the breakout view."""
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(kind="always_valid", segments={"segment": ("a", "b")}),
    )
    experiment, reader = _summary(
        _arm_rows(("control", "treatment"), levels=("a", "b")), specs, plan, design
    )
    with pytest.raises(CapabilityError) as raised:
        view_readout(experiment, reader, View(view="run"))
    assert raised.value.code == "sequential.source.invalid"
    assert "route" in raised.value.context


def test_segment_named_like_a_role_column_keeps_every_role_intact():
    """A registered segment that is also the group column labels units by its own values
    and leaves the group column intact."""
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec

    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    specs = [MetricSpec(name="outcome", type="conversion")]
    frame = _arm_rows(("control", "treatment"))
    oracle_frame = frame.assign(seg=frame["arm"])
    levels = ("control", "treatment")
    oracle_experiment, oracle_resolver = _summary(
        oracle_frame,
        specs,
        AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(kind="always_valid", segments={"seg": levels}),
        ),
        design,
    )
    overlapped_experiment, overlapped_resolver = _summary(
        frame,
        specs,
        AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(kind="always_valid", segments={"arm": levels}),
        ),
        design,
    )
    key = lambda s: (s.group_id, s.segment[0][1], s.n, s.mean)  # noqa: E731
    assert sorted(
        map(key, sequential_snapshot(overlapped_experiment, overlapped_resolver).states)
    ) == sorted(map(key, sequential_snapshot(oracle_experiment, oracle_resolver).states))


def test_pre_normalization_bool_null_prefix_replays_but_cannot_be_relabelled_forward():
    """The frozen prefix recorded raw ``True``/``None`` spellings; it replays unchanged, an
    identical string prefix still continues, and canonical labels never continue it."""
    import json
    from pathlib import Path

    import pandas as pd

    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, InferenceSpec
    from tests.capability_consumers_auxiliary import (
        assert_refusal,
        assert_replay_only,
        assert_support,
    )

    rows = json.loads(
        (
            Path(__file__).parent / "fixtures" / "sequential_bool_null_prefix_prerelease.json"
        ).read_text()
    )
    frozen = rows[0]["sequential_snapshot"]
    specs = [MetricSpec(name="outcome", type="conversion")]
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    old = ("True", "False", "None")
    plan = AnalysisPlan(
        primary="outcome",
        inference=InferenceSpec(
            kind="always_valid", segments={"segment": (*old, "true", "false", "__null__")}
        ),
    )

    replay_experiment, replay_resolver = from_moments(rows, metrics=specs, control="control")
    replayed = sequential_snapshot(replay_experiment, replay_resolver)
    assert_replay_only("stored_bool_null_continuation", "raw_bool_null_replay", replayed)
    assert replayed.model_dump_json() == frozen
    previous = replayed

    spelled = _arm_rows(("control", "treatment"), levels=old)
    captured = sequential_snapshot(*_summary(spelled, specs, plan, design))
    assert captured.records == previous.records
    assert captured.states == previous.states
    assert captured.assignment_counts == {"control": 60, "treatment": 60}
    later = pd.concat([spelled, _arm_rows(("control", "treatment"), offset=60, levels=old)])
    appended = capture_sequential(
        *_summary(later, specs, plan, design), finalized=True, previous=previous
    )
    assert appended.parent_id == previous.prefix_id
    assert_support("stored_bool_null_continuation", "same_spelling_continuation", appended)

    canonical = _arm_rows(("control", "treatment"), levels=("true", "false", "__null__"))
    for kind in _BOOL_KINDS:
        relabelled_experiment, relabelled_resolver = _summary(
            typed_segment_frame(canonical, kind), specs, plan, design
        )
        with pytest.raises(CapabilityError) as refused:
            capture_sequential(
                relabelled_experiment, relabelled_resolver, finalized=True, previous=previous
            )
        assert refused.value.code == "sequential.continuation.rewrite"
        assert_refusal(
            "stored_bool_null_continuation",
            "canonical_relabel_refused",
            refused.value,
            stage="read",
        )
    panel_source_experiment, panel_source_resolver = from_frame(
        canonical.assign(day=0),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="day",
        metrics=specs,
        design=design,
        experiment_id="experiment",
        plan=plan,
    )
    try:
        with pytest.raises(CapabilityError) as panel_refused:
            capture_sequential(
                panel_source_experiment,
                panel_source_resolver,
                finalized=True,
                as_of=0,
                previous=previous,
            )
        assert_refusal(
            "stored_bool_null_continuation",
            "panel_legacy_unbounded_prefix_refused",
            panel_refused.value,
            stage="read",
        )
    finally:
        panel_source_resolver.close()


@pytest.mark.slow
def test_registered_native_and_artifact_capture_share_source_identity():
    from increment.errors import CodedError
    from increment.plan import bind_automatic_sequential_plan
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan, Definitions, InferenceSpec
    from increment.sequential_source import native_observation_mapping
    from tests.capability_consumers_auxiliary import assert_support
    from tests.parity_harness import dataset as ds

    plan = AnalysisPlan(primary="purchase_rate", inference=InferenceSpec(kind="always_valid"))
    definition = ds.multiplicity_definitions_dict(plan=plan)
    definition["metrics"] = [m for m in definition["metrics"] if m["name"] == "purchase_rate"]
    defs = Definitions.model_validate(definition)
    experiment = defs.experiment("exp")
    assert experiment is not None
    design = Randomized(control_group="control", allocation=ds.multiplicity_allocation())
    metrics = [m for m in defs.metrics if m.name in experiment.metric_names]
    mapping = native_observation_mapping(defs, experiment, on_mixed_assignment="error")
    assert set(mapping) == {"source_mapping_format", "recipe_sha256"}
    bound = bind_automatic_sequential_plan(
        experiment.plan, metrics, design=design, source_id="exp", source_mapping=mapping
    )
    as_of = ds._EXPERIMENT_END - timedelta(days=1)
    connection = ds.duckdb_connection(ds.multiplicity_event_rows())
    try:
        native_experiment, native_resolver = make_binding(
            connection, defs, experiment="exp", plan=bound
        )
        store = WarehouseArtifactStore(connection, schema_name="artifacts")  # ty: ignore[invalid-argument-type]
        context = artifact_context(defs, experiment, "error")
        ref = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted_experiment, adopted_resolver = from_unit_day_artifact(
            store, ref, expected_context=context
        )
        native_snapshot = capture_sequential(
            native_experiment, native_resolver, finalized=True, as_of=as_of
        )
        artifact_snapshot = capture_sequential(
            adopted_experiment, adopted_resolver, finalized=True, as_of=as_of
        )
        assert_support(
            "experiment_window_compatibility", "window_native_supported", native_snapshot
        )
        assert_support(
            "experiment_window_compatibility", "window_artifact_supported", artifact_snapshot
        )
        # Native (naive UTC) and artifact (aware UTC) producers must emit identical record
        # proofs for the same source, and each must continue the other's checkpoint.
        assert native_snapshot.registration == artifact_snapshot.registration
        assert native_snapshot.states == artifact_snapshot.states
        assert len(native_snapshot.records) == len(artifact_snapshot.records)
        assert [p.digest for p in native_snapshot.records] == [
            p.digest for p in artifact_snapshot.records
        ]
        later = as_of + timedelta(days=1)
        continued = capture_sequential(
            adopted_experiment,
            adopted_resolver,
            finalized=True,
            as_of=later,
            previous=native_snapshot,
        )
        native_next = capture_sequential(
            native_experiment,
            native_resolver,
            finalized=True,
            as_of=later,
            previous=native_snapshot,
        )
        assert [p.digest for p in continued.records] == [p.digest for p in native_next.records]
        assert continued.states == native_next.states
        native_from_artifact = capture_sequential(
            native_experiment,
            native_resolver,
            finalized=True,
            as_of=later,
            previous=artifact_snapshot,
        )
        assert [p.digest for p in native_from_artifact.records] == [
            p.digest for p in continued.records
        ]
        assert native_from_artifact.states == continued.states
        recaptured = capture_sequential(
            adopted_experiment,
            adopted_resolver,
            finalized=True,
            as_of=later,
            previous=native_snapshot,
        )
        assert recaptured == continued

        reopened = WarehouseArtifactStore(connection, schema_name="artifacts")  # ty: ignore[invalid-argument-type]
        reopened_experiment, reopened_resolver = from_unit_day_artifact(
            reopened, ref, expected_context=context
        )
        reopened_next = capture_sequential(
            reopened_experiment,
            reopened_resolver,
            finalized=True,
            as_of=later,
            previous=native_snapshot,
        )
        assert reopened_next == continued

        raw = {"definitions": defs.model_dump(include={"dialect"}), "on_mixed_assignment": "error"}
        legacy = bind_automatic_sequential_plan(
            experiment.plan, metrics, design=design, source_id="exp", source_mapping=raw
        )
        with pytest.raises(CodedError) as refused:
            make_binding(connection, defs, experiment="exp", plan=legacy)
        assert refused.value.code == "sequential.source.invalid"
    finally:
        connection.disconnect()


def _exact_second_definitions():
    from increment.semantics.models import AnalysisPlan, Definitions, InferenceSpec
    from tests.parity_harness import dataset as ds

    plan = AnalysisPlan(primary="purchase_rate", inference=InferenceSpec(kind="always_valid"))
    definition = ds.multiplicity_definitions_dict(plan=plan)
    definition["metrics"] = [m for m in definition["metrics"] if m["name"] == "purchase_rate"]
    allocation = {"control": 0.5, "treatment_a": 0.5}
    definition["experiments"][0].update(start="2025-01-01", end="2025-01-10", allocation=allocation)
    return Definitions.model_validate(definition), allocation


def _exact_second_rows(mutate=None):
    """Two arms of exact-second exposures; the first enrollment is 2025-01-01 00:00:00 naive."""
    import datetime as dt

    from tests.parity_harness import dataset as ds

    start = dt.datetime(2025, 1, 1, 0, 0, 0)
    rows = []
    for i in range(32):
        when = start + dt.timedelta(hours=i)
        arm = ("control", "treatment_a")[i % 2]
        rows.append(ds._row(f"u{i:03d}", when, "exposure", group_id=arm, experiment_id="exp"))
        if i % 8 in (1, 2, 6, 7):
            rows.append(ds._row(f"u{i:03d}", when + dt.timedelta(hours=1), "purchase", revenue=1.0))
    pad = dt.datetime(2025, 1, 3, 12)
    rows.append(ds._row("bg", pad, "purchase", revenue=0.0))
    rows.append(ds._row("bg", pad, "session_end", sess=0))
    if mutate is not None:
        mutate(rows)
    return rows


def _bind_exact_second(connection, defs, allocation):
    from increment.plan import bind_automatic_sequential_plan
    from increment.semantics.design import Randomized
    from increment.sequential_source import native_observation_mapping
    from tests.analysis_factory import make_binding

    experiment = defs.experiment("exp")
    metrics = [m for m in defs.metrics if m.name in experiment.metric_names]
    design = Randomized(control_group="control", allocation=allocation)
    mapping = native_observation_mapping(defs, experiment, on_mixed_assignment="error")
    bound = bind_automatic_sequential_plan(
        experiment.plan, metrics, design=design, source_id="exp", source_mapping=mapping
    )
    return make_binding(connection, defs, experiment="exp", plan=bound)


def _change_actual_instant(rows):
    import datetime as dt

    rows[0]["event_at"] = rows[0]["event_at"] + dt.timedelta(hours=5)


def _flip_assignment(rows):
    rows[0]["group_id"] = "treatment_a"


def _drop_an_outcome(rows):
    rows[:] = [r for r in rows if not (r["user_id"] == "u001" and r["event"] == "purchase")]


def _swap_reveal_order(rows):
    rows[0]["event_at"], rows[1]["event_at"] = rows[1]["event_at"], rows[0]["event_at"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mutate", "expected_change"),
    [
        (_change_actual_instant, "order"),
        (_flip_assignment, "assignment"),
        (_drop_an_outcome, "values_or_definitions"),
        (_swap_reveal_order, "order"),
    ],
    ids=["instant", "assignment", "outcome", "unit-order"],
)
def test_exact_second_native_checkpoint_refuses_a_genuinely_changed_source(mutate, expected_change):
    from increment.errors import CodedError
    from tests.parity_harness import dataset as ds

    defs, allocation = _exact_second_definitions()
    connection = ds.duckdb_connection(_exact_second_rows())
    try:
        experiment, resolver = _bind_exact_second(connection, defs, allocation)
        prefix = capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 2))
    finally:
        connection.disconnect()
    changed = ds.duckdb_connection(_exact_second_rows(mutate=mutate))
    try:
        experiment, resolver = _bind_exact_second(changed, defs, allocation)
        with pytest.raises(CodedError) as refused:
            capture_sequential(
                experiment, resolver, finalized=True, as_of=date(2025, 1, 3), previous=prefix
            )
        assert refused.value.code == "sequential.continuation.rewrite"
        assert refused.value.context["changed"] == expected_change
    finally:
        changed.disconnect()


@pytest.mark.integration
def test_a_registration_from_before_window_days_were_bound_refuses_new_native_capture():
    """The frozen registration hashed a source recipe without the derived window days, which
    cannot say which window the data was computed under, so it never continues."""
    import json
    from pathlib import Path

    from increment.errors import CodedError
    from increment.semantics.models import AnalysisPlan, Definitions
    from increment.sequential_source import native_observation_mapping
    from tests.capability_consumers_auxiliary import assert_refusal
    from tests.parity_harness import dataset as ds

    frozen = json.loads(
        (
            Path(__file__).parent / "fixtures" / "unit_day_artifact_legacy_window_identities.json"
        ).read_text()
    )["native_registration"]
    defs = Definitions.model_validate(frozen["definitions"])
    experiment = defs.experiment("exp")
    assert experiment is not None
    legacy_plan = AnalysisPlan.model_validate(frozen["plan"])
    assert native_observation_mapping(defs, experiment) != frozen["source_mapping"]
    connection = ds.duckdb_connection(ds.multiplicity_event_rows())
    try:
        with pytest.raises(CodedError) as refused:
            make_binding(connection, defs, experiment="exp", plan=legacy_plan)
        assert refused.value.code == "sequential.source.invalid"
        assert_refusal(
            "experiment_window_compatibility",
            "window_old_native_refused",
            refused.value,
            stage="construction",
        )
    finally:
        connection.disconnect()


def _capture_with_exposure_at(instant: str):
    """Capture the exact-second cohort with one exposure rewritten as a TIMESTAMP_NS instant."""
    from tests.parity_harness import dataset as ds

    defs, allocation = _exact_second_definitions()
    connection = ds.duckdb_connection(_exact_second_rows())
    assert isinstance(connection, DuckDBBackend)
    try:
        connection.raw_sql("ALTER TABLE events ALTER event_at TYPE TIMESTAMP_NS")
        connection.raw_sql(
            f"UPDATE events SET event_at = TIMESTAMP_NS '{instant}' "
            "WHERE user_id = 'u000' AND event = 'exposure'"
        )
        experiment, resolver = _bind_exact_second(connection, defs, allocation)
        return capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 2))
    finally:
        connection.disconnect()


@pytest.mark.slow
def test_whole_microsecond_timestamp_ns_exposure_captures():
    """Control: a TIMESTAMP_NS exposure exact to the microsecond captures normally."""
    captured = _capture_with_exposure_at("2025-01-01 00:00:00.000001")
    assert captured.records


@pytest.mark.slow
def test_sub_microsecond_exposure_refuses_capture_before_truncation():
    """A nanosecond exposure cannot be proved without rounding, so capture refuses it."""
    with pytest.raises(CodedError) as refused:
        _capture_with_exposure_at("2025-01-01 00:00:00.000000001")
    assert refused.value.code == "sequential.source.invalid"
    assert refused.value.context["hazard"] == "sub_microsecond_instant"


@pytest.mark.slow
def test_frozen_writer_text_prefix_refuses_new_release_continuation():
    """A version 2 checkpoint from the pinned writer refuses warehouse continuation before comparison."""
    import hashlib
    from pathlib import Path

    from increment.sequential_state import SequentialSnapshot
    from tests.parity_harness import dataset as ds

    fixture = Path(__file__).parent / "fixtures" / "sequential_legacy_text_prefix.json"
    text = fixture.read_text()
    # The frozen writer bytes have no trailing newline; the repository's end-of-file hook adds one.
    frozen = text.removesuffix("\n")
    assert hashlib.sha256(frozen.encode()).hexdigest() == (
        "698c26d525abd89950f8d9f66768676e38a8920c9ebff718c7c98ae721b5a5c8"
    )
    legacy = SequentialSnapshot.model_validate_json(text)
    defs, allocation = _exact_second_definitions()
    connection = ds.duckdb_connection(_exact_second_rows())
    try:
        experiment, resolver = _bind_exact_second(connection, defs, allocation)
        with pytest.raises(CodedError) as refused:
            capture_sequential(
                experiment, resolver, finalized=True, as_of=date(2025, 1, 3), previous=legacy
            )
        assert refused.value.code == "sequential.continuation.legacy"
        assert refused.value.context["stored_version"] == 2
        assert refused.value.context["continuing_version"] == 3
    finally:
        connection.disconnect()


def _make_aware(rows):
    import datetime as dt

    for row in rows:
        row["event_at"] = row["event_at"].replace(tzinfo=dt.UTC)


def _record_digest(payload):
    import hashlib
    import json

    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _exact_second_warehouse_snapshot():
    from tests.parity_harness import dataset as ds

    defs, allocation = _exact_second_definitions()
    connection = ds.duckdb_connection(_exact_second_rows())
    try:
        experiment, resolver = _bind_exact_second(connection, defs, allocation)
        return capture_sequential(experiment, resolver, finalized=True, as_of=date(2025, 1, 3))
    finally:
        connection.disconnect()


@pytest.mark.slow
def test_exact_second_naive_and_aware_sources_match_hashlib_oracle():
    """Naive and UTC-aware exact-second exposures produce the digest an independent oracle computes."""
    from increment.query.artifact_publish import artifact_context
    from tests.parity_harness import dataset as ds

    defs, allocation = _exact_second_definitions()
    experiment = defs.experiment("exp")
    metrics = [m for m in defs.metrics if m.name in experiment.metric_names]
    assert experiment is not None
    digests = []
    for mutate in (None, _make_aware):
        connection = ds.duckdb_connection(_exact_second_rows(mutate))
        try:
            bound, resolver = _bind_exact_second(connection, defs, allocation)
            snapshot = capture_sequential(bound, resolver, finalized=True, as_of=date(2025, 1, 3))
            recipe = artifact_context(defs, experiment, "error", metrics=metrics).sha256
        finally:
            connection.disconnect()
        first = snapshot.records[0]
        assert first.unit_id == "u000"
        expected = _record_digest(
            {
                "unit": "u000",
                "assignment": "control",
                "segments": [],
                "values": [["purchase_rate", ["0"]]],
                "definitions": snapshot.registration.definitions_id,
                "source_identity": {
                    "first_exposure": "2025-01-01T00:00:00.000000Z",
                    "source_recipe": recipe,
                },
            }
        )
        assert first.digest == expected
        digests.append(first.digest)
    assert digests[0] == digests[1]


@pytest.mark.slow
def test_warehouse_capture_writes_version_three_and_frame_capture_keeps_version_two():
    from increment.sequential_state import capture_sequential_snapshot

    warehouse = _exact_second_warehouse_snapshot()
    assert warehouse.version == 3
    frame = capture_sequential_snapshot(
        warehouse.registration,
        [],
        source_id=warehouse.registration.source_id,
        definitions_id=warehouse.registration.definitions_id,
        finalized=True,
    )
    assert frame.version == 2


@pytest.mark.slow
def test_warehouse_checkpoint_refuses_frame_continuation():
    from increment.sequential_state import capture_sequential_snapshot

    warehouse = _exact_second_warehouse_snapshot()
    with pytest.raises(CodedError) as refused:
        capture_sequential_snapshot(
            warehouse.registration,
            [],
            source_id=warehouse.registration.source_id,
            definitions_id=warehouse.registration.definitions_id,
            finalized=True,
            previous=warehouse,
        )
    assert refused.value.code == "sequential.continuation.rewrite"
    assert refused.value.context["stored_version"] == 3
    assert refused.value.context["continuing_version"] == 2


@pytest.mark.slow
@pytest.mark.parametrize(
    ("stored", "continuing", "code"),
    [(2, 3, "sequential.continuation.legacy"), (3, 2, "sequential.continuation.rewrite")],
)
def test_link_refuses_a_version_mismatch_before_comparing_records(stored, continuing, code):
    """Linking a snapshot to a parent of another proof version refuses on version alone.

    Both snapshots are otherwise identical, so the refusal can only come from the version
    guard that runs before any record is compared.
    """
    from increment.sequential_source import link_snapshot

    warehouse = _exact_second_warehouse_snapshot()
    parent = warehouse.model_copy(update={"version": stored})
    child = warehouse.model_copy(update={"version": continuing})
    with pytest.raises(CodedError) as refused:
        link_snapshot(child, parent)
    assert refused.value.code == code
    assert refused.value.context["stored_version"] == stored
    assert refused.value.context["continuing_version"] == continuing
