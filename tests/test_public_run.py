from fractions import Fraction
from typing import Any, cast

import pandas as pd
import pytest

from increment import (
    AnalysisPlan,
    RunResult,
    View,
    from_definitions,
    from_frame,
    from_moments,
    run,
)
from increment.decision_wire import compiled_plan_from_dict
from increment.frame import MetricSpec, synthesise_metric
from increment.kernel.contracts import Registration
from increment.plan import compile_decision_plan
from tests.analysis_factory import view_readout
from tests.capability_consumers_auxiliary import assert_refusal, assert_support


def test_top_level_run_surface_is_public():
    assert callable(run)
    assert RunResult.__name__ == "RunResult"


def test_top_level_run_returns_a_validated_in_memory_result():
    from dataclasses import replace

    import pytest

    from increment.errors import CodedError
    from increment.store import Run

    plan = AnalysisPlan(primary="value")
    metric = synthesise_metric(MetricSpec(name="value", type="mean"))
    compiled = compile_decision_plan(plan, [metric], path="frame")
    registration = Registration.from_plan(compiled)
    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
                "arm": ["control"] * 4 + ["treatment"] * 4,
                "value": [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
        plan=plan,
        experiment_id="exp",
    )
    try:
        result = run(experiment, resolver, run_id="run-1")
    finally:
        resolver.close()

    assert isinstance(result, RunResult)
    assert result.cells == result.run.cells
    assert len(result.effects) == len(result.cells) == 1
    assert result.decisions.run_id == "run-1"
    assert result.run.decision_plan is not None
    assert registration.matches(compiled_plan_from_dict(result.run.decision_plan.plan_payload))
    assert all(
        cell.identity.scope is not None
        and cell.identity.scope.population == cell.identity.key.analysis_population
        for cell in result.cells
    )
    assert result.decisions.cells[0].membership == "member"
    assert result.decisions.cells[0].family_id is not None

    assert isinstance(result.run, Run)
    with pytest.raises(CodedError) as mismatch:
        replace(result.run, registration_hash="sha256:" + "0" * 64)
    assert mismatch.value.code == "store.run.identity_mismatch"
    assert result.decisions.cells[0].status == "reject"
    assert result.decisions.families[0].status == "reject"


_LOWER = [1.0, 1.01, 0.99, 1.0]
_HIGHER = [2.0, 2.01, 1.99, 2.0]


def _guardrail_case_inputs(direction="increase", alternative="two-sided"):
    from increment import ExperimentMetric

    plan = AnalysisPlan(
        primary="value",
        guardrails=[ExperimentMetric(metric="guard", margin_abs=0.5)],
        alternative=alternative,
    )
    value = (
        MetricSpec(name="value", type="mean")
        if direction is None
        else MetricSpec(name="value", type="mean", preferred_direction=direction)
    )
    specs = [value, MetricSpec(name="guard", type="mean", preferred_direction="decrease")]
    metrics = [synthesise_metric(spec) for spec in specs]
    compiled = compile_decision_plan(plan, metrics, path="frame")
    registration = Registration.from_plan(compiled)
    return plan, specs, compiled, registration


def _guardrail_case_frame(*, treatment_higher=True):
    control, treatment = (_LOWER, _HIGHER) if treatment_higher else (_HIGHER, _LOWER)
    return pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(8)],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": control + treatment,
            "guard": [10.0, 10.01, 9.99, 10.0, 10.0, 10.01, 9.99, 10.0],
        }
    )


def _guardrail_case_analysis(plan, specs, *, treatment_higher=True):
    from increment import Randomized

    return from_frame(
        _guardrail_case_frame(treatment_higher=treatment_higher),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=specs,
        plan=plan,
        experiment_id="exp",
    )


def _guardrail_case_result(direction="increase", *, treatment_higher=True, alternative="two-sided"):
    plan, specs, compiled, registration = _guardrail_case_inputs(direction, alternative)
    experiment, resolver = _guardrail_case_analysis(plan, specs, treatment_higher=treatment_higher)
    try:
        result = run(experiment, resolver, run_id="run-guardrail")
    finally:
        resolver.close()
    return result, registration, compiled


def _unavailable_sampling(cells, metric):
    from dataclasses import replace

    from increment.result_envelope import ComponentStatus

    return tuple(
        replace(
            cell,
            components={
                **cell.components,
                "sampling": (
                    ComponentStatus(
                        "unavailable",
                        "decision.test.unavailable",
                        "test evidence intentionally unavailable",
                    ),
                    None,
                ),
            },
        )
        if cell.identity.key.metric == metric
        else cell
        for cell in cells
    )


def _nonreject_sampling(cells, metric):
    from dataclasses import replace

    from increment.result_envelope import RetainedState

    changed = []
    for cell in cells:
        if cell.identity.key.metric != metric:
            changed.append(cell)
            continue
        status, state = cell.components["sampling"]
        row = cell.retained_row()
        assert row.lift is not None
        assert state is not None
        interval = row.lift.model_copy(
            update={"lb": row.null_lift - 100.0, "ub": row.null_lift + 100.0}
        )
        modified_row = row.model_copy(
            update={
                "lift": interval,
                "abs_alpha": row.abs_alpha if row.null_abs is not None else None,
                "abs_lb": None if row.null_abs is None else row.null_abs - 100.0,
                "abs_ub": None if row.null_abs is None else row.null_abs + 100.0,
            }
        )
        changed.append(
            replace(
                cell,
                components={
                    **cell.components,
                    "sampling": (
                        status,
                        RetainedState(
                            state.construction,
                            state.reason,
                            state.kind,
                            modified_row.model_dump(mode="json"),
                        ),
                    ),
                },
            )
        )
    return tuple(changed)


def _integrity_metadata(metadata, integrity):
    scope = metadata.scope
    source_id, source = next(iter(scope.by_source.items()))
    checks = source.integrity
    if integrity == "unknown":
        checks = ()
    else:
        from increment.declarations import IntegrityStatus

        enum_status = IntegrityStatus(integrity)
        checks = tuple(item.model_copy(update={"status": enum_status}) for item in checks)
    updated_source = source.model_copy(update={"integrity": checks})
    return metadata.model_copy(
        update={"scope": scope.model_copy(update={"by_source": {source_id: updated_source}})}
    )


def _evaluate_guardrail_program(
    result, registration, compiled, *, unavailable=None, nonreject=None, integrity=None
):
    from dataclasses import replace

    from increment.decide import decide
    from increment.store.types import pinned_run

    cells = result.run.cells
    if unavailable is not None:
        cells = _unavailable_sampling(cells, unavailable)
    if nonreject is not None:
        cells = _nonreject_sampling(cells, nonreject)
    metadata = result.run.metadata
    assert metadata is not None
    if integrity is not None:
        metadata = _integrity_metadata(metadata, integrity)
    altered = replace(result.run, cells=cells, metadata=metadata)
    return decide(pinned_run(altered), registration, compiled).program


def test_public_run_requires_primary_and_safe_guardrail_to_pass():
    result, _, _ = _guardrail_case_result()
    assert {cell.role: cell.status for cell in result.decisions.cells} == {
        "primary": "reject",
        "guardrail": "reject",
    }
    assert result.decisions.program.status == "pass"


def test_unavailable_primary_or_guardrail_is_not_evaluated():
    result, registration, compiled = _guardrail_case_result()
    for metric, reason in (
        ("value", "decision.primary.not_evaluated"),
        ("guard", "decision.guardrail.not_evaluated"),
    ):
        program = _evaluate_guardrail_program(result, registration, compiled, unavailable=metric)
        assert program.status == "not_evaluated"
        assert reason in program.reason_codes


def test_primary_not_evaluated_program_omits_guardrail_only_causes():
    from dataclasses import replace

    from increment.decide import decide
    from increment.result_envelope import ComponentStatus
    from increment.store.types import pinned_run

    result, registration, compiled = _guardrail_case_result()
    cells = _unavailable_sampling(result.run.cells, "value")
    cells = tuple(
        replace(
            cell,
            components={
                **cell.components,
                "sampling": (
                    ComponentStatus(
                        "unavailable",
                        "decision.guardrail_only.unavailable",
                        "guardrail evidence intentionally unavailable",
                    ),
                    None,
                ),
            },
        )
        if cell.identity.key.metric == "guard"
        else cell
        for cell in cells
    )
    metadata = result.run.metadata
    assert metadata is not None
    altered = replace(result.run, cells=cells, metadata=metadata)
    program = decide(pinned_run(altered), registration, compiled).program

    assert program.status == "not_evaluated"
    assert "decision.primary.not_evaluated" in program.reason_codes
    assert "decision.guardrail_only.unavailable" not in program.reason_codes


def test_primary_nonrejection_or_uncertified_guardrail_blocks_program():
    result, registration, compiled = _guardrail_case_result()
    for metric, reason in (
        ("value", "decision.primary.not_rejected"),
        ("guard", "decision.guardrail.not_certified"),
    ):
        program = _evaluate_guardrail_program(result, registration, compiled, nonreject=metric)
        assert program.status == "block"
        assert reason in program.reason_codes


def test_late_rows_do_not_decide_a_margined_guardrail():
    # The margin applies to the ITT row; a LATE row has no margin verdict, so a flat guardrail
    # certified on ITT does not block on its LATE rows tested against zero.
    from increment import ExperimentMetric
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    rows = [
        (arm, i, int(i % 2 == 0) if arm == "treatment" else int(i % 10 == 0))
        for arm in ("control", "treatment")
        for i in range(200)
    ]
    frame = pd.DataFrame(
        {
            "unit": [f"{arm}-{i}" for arm, i, _ in rows],
            "arm": [arm for arm, _, _ in rows],
            "clicked": [clicked for _, _, clicked in rows],
            "revenue": [10.0 + i % 5 + 4.0 * clicked for _, i, clicked in rows],
            "latency": [200.0 + i % 7 for _, i, _ in rows],
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(justification="uptake carries the effect"),
        ),
        uptake="clicked",
        metrics=[
            MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
            MetricSpec(name="latency", type="mean", preferred_direction="decrease"),
        ],
        plan=AnalysisPlan(
            primary="revenue", guardrails=[ExperimentMetric(metric="latency", margin=0.02)]
        ),
    )
    with reader:
        result = run(experiment, reader)
    by_hash = {cell.identity.hash(): cell.identity.key.estimand for cell in result.cells}
    guardrail = {
        by_hash[verdict.identity_hash]: verdict.status
        for verdict in result.decisions.cells
        if verdict.role == "guardrail"
    }
    assert guardrail["itt"] == "reject" and "late" in guardrail
    assert "decision.guardrail.not_certified" not in result.decisions.program.reason_codes


def test_failed_or_unknown_integrity_blocks_program():
    result, registration, compiled = _guardrail_case_result()
    for integrity in ("failed", "not_checked_missing_counts", "unknown"):
        program = _evaluate_guardrail_program(result, registration, compiled, integrity=integrity)
        assert program.status == "block"
        assert f"integrity.{integrity}" in program.reason_codes


def test_primary_rejecting_on_adverse_side_blocks_program():
    # Means 2.0 against 1.0: lift -0.5 with relative SE about 0.0023, |t| about 217.
    result, _, _ = _guardrail_case_result("increase", treatment_higher=False)

    primary = next(cell for cell in result.decisions.cells if cell.role == "primary")
    assert (primary.status, primary.direction) == ("reject", "adverse")
    assert result.decisions.program.status == "block"
    assert "decision.primary.adverse" in result.decisions.program.reason_codes


@pytest.mark.parametrize(("treatment_higher", "status"), [(False, "pass"), (True, "block")])
def test_primary_direction_orients_program_verdict(treatment_higher, status):
    result, _, _ = _guardrail_case_result("decrease", treatment_higher=treatment_higher)

    program = result.decisions.program
    assert program.status == status
    assert ("decision.primary.adverse" in program.reason_codes) == (status == "block")


@pytest.mark.parametrize(
    ("alternative", "treatment_higher", "status", "reason"),
    [
        ("two-sided", True, "not_evaluated", "decision.primary.direction_unspecified"),
        ("greater", True, "pass", None),
        ("less", False, "pass", None),
    ],
)
def test_primary_without_direction_is_not_evaluated(alternative, treatment_higher, status, reason):
    """An undirected primary has no favorable side under a two-sided plan; a one-sided
    alternative names it, so a rejection on that side passes."""
    result, _, _ = _guardrail_case_result(
        None, treatment_higher=treatment_higher, alternative=alternative
    )

    program = result.decisions.program
    assert program.status == status
    assert program.reason_codes == (() if reason is None else (reason,))


def test_one_adverse_treatment_arm_blocks_program():
    from increment import Randomized

    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(16)],
            "arm": ["control"] * 8 + ["up"] * 4 + ["down"] * 4,
            "value": _HIGHER * 2 + [3.0, 3.01, 2.99, 3.0] + _LOWER,
        }
    )
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "up": 0.25, "down": 0.25},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="value", type="mean", preferred_direction="increase")],
        plan=AnalysisPlan(primary="value"),
        experiment_id="exp",
    )
    try:
        result = run(experiment, resolver, run_id="run-arms")
    finally:
        resolver.close()

    primary = [cell for cell in result.decisions.cells if cell.role == "primary"]
    assert sorted((cell.status, cell.direction) for cell in primary) == [
        ("reject", "adverse"),
        ("reject", "favorable"),
    ]
    assert result.decisions.program.status == "block"
    assert "decision.primary.adverse" in result.decisions.program.reason_codes


@pytest.mark.parametrize(
    ("direction", "effect", "verdict", "status", "primary_code"),
    [
        ("increase", 10.0, "favorable", "block", None),
        ("increase", -10.0, "adverse", "block", "decision.primary.adverse"),
        (None, 10.0, "unspecified", "not_evaluated", "decision.primary.direction_unspecified"),
    ],
)
def test_switchback_primary_direction_orients_program(
    tmp_path, direction, effect, verdict, status, primary_code
):
    """A switchback primary's verdict reads the direction its contrast procedure binds, both
    in the live run and when the run is decided from its stored and reopened cells. Switchback
    assignment integrity is never checked, so a favorable primary blocks on that code alone."""
    from increment import from_switchback_frame
    from increment.store import ParquetResultsStore
    from tests.test_frame_switchback import _assignment, _identification

    rows = []
    for unit in range(12):
        for cycle in range(4):
            order = (
                ("control", "treatment") if (unit + cycle) % 2 == 0 else ("treatment", "control")
            )
            control_value = 10.0 + 0.3 * unit + 0.1 * cycle
            contrast = effect + (unit % 3 - 1) * 0.1 + (cycle % 2 * 2 - 1) * 0.02
            for period, group in enumerate(order):
                value = control_value + (contrast if group == "treatment" else 0.0)
                rows.extend(
                    {
                        "unit": f"u{unit}",
                        "cycle": cycle,
                        "period": period,
                        "step": step,
                        "group": group,
                        "value": 999.0 if step == 0 else value,
                    }
                    for step in range(3)
                )
    spec = (
        MetricSpec(name="value", type="mean")
        if direction is None
        else MetricSpec(name="value", type="mean", preferred_direction=direction)
    )
    experiment, resolver = from_switchback_frame(
        pd.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=[spec],
        identification=_identification(),
        assignment=_assignment(p_ct=0.5),
        plan=AnalysisPlan(primary="value"),
        experiment_id="switchback",
    )
    with resolver:
        live = run(experiment, resolver).decisions
        # With a results store, the run is decided from its reopened stored cells.
        restored = run(experiment, resolver, results_store=ParquetResultsStore(tmp_path)).decisions

    codes = {"integrity.unsupported_assignment"} | ({primary_code} if primary_code else set())
    for decisions in (live, restored):
        assert decisions.program.status == status
        assert decisions.program.reason_codes == tuple(sorted(codes))
        (primary,) = [cell for cell in decisions.cells if cell.role == "primary"]
        assert (primary.status, primary.direction) == ("reject", verdict)


def _sequential_harm_result(kind, *, direction="increase"):
    import numpy as np

    from increment import InferenceSpec, Randomized

    n = 3000
    arm = np.array(["control", "treatment"] * n)
    treated = arm == "treatment"
    if kind == "always_valid":
        # Conversion 5% -> 1%: 150 against 30 events per 3000 units.
        index = np.arange(2 * n) // 2
        values = np.where(treated, index % 100 == 0, index % 20 == 0).astype(int)
        spec = MetricSpec(name="value", type="conversion", preferred_direction=direction)
        inference = InferenceSpec(kind="always_valid", baseline_rate=0.05)
    else:
        # Mean 20 -> 18 (-10%) with unit sd 5.
        values = 20.0 + np.where(treated, -2.0, 0.0) + np.random.default_rng(3).normal(0, 5, 2 * n)
        spec = MetricSpec(name="value", type="mean", preferred_direction=direction)
        inference = InferenceSpec(kind="asymptotic_mean")
    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i}" for i in range(2 * n)],
                "arm": arm,
                "exposed": np.arange(2 * n),
                "value": values,
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[spec],
        plan=AnalysisPlan(primary="value", inference=inference),
        experiment_id="seq",
        exposure_date="exposed",
    )
    try:
        return run(experiment, resolver, run_id="run-sequential")
    finally:
        resolver.close()


@pytest.mark.parametrize("kind", ["always_valid", "asymptotic_mean"])
def test_sequential_primary_rejecting_on_adverse_side_blocks_program(kind):
    result = _sequential_harm_result(kind)

    assert result.readout()[0].preferred_direction == "increase"
    assert result.decisions.program.status == "block"
    assert "decision.primary.adverse" in result.decisions.program.reason_codes


@pytest.mark.parametrize("sequential", [False, True])
def test_row_and_procedure_direction_agree(sequential):
    result = (
        _sequential_harm_result("always_valid", direction="decrease")
        if sequential
        else _guardrail_case_result("decrease")[0]
    )

    assert result.run.decision_plan is not None
    bound = compiled_plan_from_dict(result.run.decision_plan.plan_payload)
    rows = [row for row in result.readout() if row.metric == "value"]
    assert rows and {row.preferred_direction for row in rows} == {"decrease"}
    assert cast(Any, bound.procedures["value"]).favorable_side == "less"


def test_version_1_bound_plan_reads_direction_unspecified(tmp_path):
    """A run saved before plans recorded favorable sides: the bound plan records the
    one-sided test (``alternative="less"``, the adverse side of a primary declared
    ``increase``) and no favorable side, and its rejection on that side must not pass."""
    from dataclasses import replace

    from increment import Randomized
    from increment.decide import decide
    from increment.kernel.contracts import CompiledPlanBinding
    from increment.store import ParquetResultsStore

    experiment, resolver = from_frame(
        _guardrail_case_frame(treatment_higher=False),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="value", type="mean")],
        plan=AnalysisPlan(primary="value", alternative="less"),
        experiment_id="exp",
    )
    try:
        result = run(experiment, resolver, run_id="run-v1")
    finally:
        resolver.close()
    assert result.run.decision_plan is not None
    payload = result.run.decision_plan.plan_payload
    for procedure in cast(dict[str, dict[str, object]], payload["procedures"]).values():
        procedure.pop("favorable_side", None)
    registration = Registration.from_plan(compiled_plan_from_dict(payload))
    saved = replace(
        cast(Any, result.run),
        registration_hash=registration.registration_hash,
        decision_plan=CompiledPlanBinding(registration.registration_hash, 1, payload),
    )
    store = ParquetResultsStore(tmp_path)
    store.put(saved)

    handle = store.open_run(saved.experiment_id, saved.analysis_spec_hash, saved.run_id)
    decisions = decide(handle, registration)

    primary = next(cell for cell in decisions.cells if cell.role == "primary")
    assert (primary.status, primary.direction) == ("reject", "unspecified")
    assert decisions.program.status == "not_evaluated"
    assert "decision.primary.direction_unspecified" in decisions.program.reason_codes


def test_undirected_two_sided_plan_identity_unchanged(tmp_path):
    """An experiment that declares no direction under a two-sided plan keeps the identity it
    had before plans recorded favorable sides, and its run binds a version-1 plan. Its moments
    export, whose source declaration holds the compiled plan, keeps its identity too."""
    import pyarrow.parquet as pq

    from increment import Randomized, from_moments
    from increment.workflows import export_moments

    specs = [MetricSpec(name="value", type="mean"), MetricSpec(name="guard", type="mean")]
    plan = AnalysisPlan(primary="value")
    experiment, resolver = from_frame(
        _guardrail_case_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=specs,
        plan=plan,
        experiment_id="exp",
    )
    try:
        result = run(experiment, resolver, run_id="run-identity")
        export_moments(experiment, resolver, tmp_path / "moments.parquet")
    finally:
        resolver.close()
    moments, moments_resolver = from_moments(
        pq.read_table(tmp_path / "moments.parquet").to_pylist(),
        control="control",
        metrics=specs,
        plan=plan,
    )
    moments_resolver.close()

    assert experiment.hash() == "a6dfa22c9e36df96d652849f9d87867d5129af4f6cf70d3cc992a9c7dcf221da"
    assert experiment.registration.registration_hash == (
        "02ec970306c91a8236c653b22fb8aa78f96941ffc1d96eeef2fd588ccd41817c"
    )
    assert [cell.identity.hash() for cell in result.cells] == [
        "2b602368814ada3a5e1951ff047563430e45217cff5c9644c6643f1ad550845f",
        "90edcef83f55c9a5120d6ee3fcf3bf97af54a3d0d4822eac0e3252656d6f08af",
    ]
    assert result.run.decision_plan is not None and result.run.decision_plan.version == 1
    assert moments.hash() == "dec2c8f641e8e668c8b3bd752c2e40ad51fc00a131c6bbba7ce19b928d6971f1"


def test_public_run_returns_each_disjoint_family_from_its_complete_metadata_roster():
    plan = AnalysisPlan(primary="value", secondaries=["first", "second"], q=0.1)
    metrics = [
        synthesise_metric(MetricSpec(name=name, type="mean"))
        for name in ("value", "first", "second")
    ]
    compiled = compile_decision_plan(plan, metrics, path="frame")
    registration = Registration.from_plan(compiled)
    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(8)],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 11.0],
            "first": [1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 11.0],
            "second": [1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 11.0],
        }
    )
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean", "first": "mean", "second": "mean"},
        plan=plan,
        experiment_id="family-roster",
    )
    try:
        result = run(experiment, resolver, run_id="run-family-roster")
    finally:
        resolver.close()

    metadata = result.run.metadata
    assert metadata is not None
    scope = metadata.scope
    declared = {(family.family_id, family.source_snapshot_id): family for family in scope.families}
    verdicts = {
        (family.family_id, family.source_snapshot_id): family
        for family in result.decisions.families
    }
    from dataclasses import replace

    from increment.decide import decide
    from increment.result_envelope import ComponentStatus
    from increment.store import Run
    from increment.store.types import pinned_run

    reversed_metadata = metadata.model_copy(
        update={"scope": scope.model_copy(update={"families": tuple(reversed(scope.families))})}
    )
    assert isinstance(result.run, Run)
    reordered_run = replace(result.run, metadata=reversed_metadata)
    reordered_decisions = decide(pinned_run(reordered_run), registration, compiled)
    assert [
        (family.family_id, family.source_snapshot_id) for family in reordered_decisions.families
    ] == sorted(verdicts)
    assert verdicts.keys() == declared.keys()
    assert len(verdicts) == 2
    family_members = [
        {member.identity_hash for member in family.members} for family in verdicts.values()
    ]
    assert family_members[0].isdisjoint(family_members[1])
    for identity in result.run.cells:
        expected = next(
            (
                family.family_id
                for family in scope.families
                if identity.identity.source_snapshot_id == family.source_snapshot_id
                and identity.identity.key in family.members
            ),
            None,
        )
        verdict = next(
            item
            for item in result.decisions.cells
            if item.identity_hash == identity.identity.hash()
        )
        assert (verdict.family_id, verdict.membership) == (
            (expected, "member") if expected is not None else (None, "nonmember")
        )

    hidden_cell = next(cell for cell in result.run.cells if cell.identity.key.metric == "second")
    hidden_cells = tuple(
        replace(
            cell,
            components={
                **cell.components,
                "sampling": (
                    ComponentStatus(
                        "unavailable",
                        "decision.test.hidden",
                        "registered evidence unavailable",
                    ),
                    None,
                ),
            },
        )
        if cell.identity.hash() == hidden_cell.identity.hash()
        else cell
        for cell in result.run.cells
    )
    hidden_run = replace(result.run, cells=hidden_cells)
    hidden_decisions = decide(pinned_run(hidden_run), registration, compiled)
    hidden_verdict = next(
        item for item in hidden_decisions.cells if item.identity_hash == hidden_cell.identity.hash()
    )
    assert hidden_verdict.membership == "member"
    assert hidden_verdict.status == "not_evaluated"
    hidden_family = next(
        family
        for family in hidden_decisions.families
        if hidden_verdict.family_id == family.family_id
    )
    declared_hidden_family = next(
        family
        for family in scope.families
        if family.family_id == hidden_family.family_id
        and family.source_snapshot_id == hidden_family.source_snapshot_id
    )
    assert len(hidden_family.members) == len(declared_hidden_family.members)


def test_scoped_family_permutations_keep_source_population_and_segment_identity():
    from dataclasses import replace

    from increment.decide import decide
    from increment.estimation.readout_types import FamilyScope, family_identity
    from increment.store.types import pinned_run

    result, registration, compiled = _guardrail_case_result()
    metadata = result.run.metadata
    assert metadata is not None
    template = metadata.scope.families[0]
    variants = (
        ("source-z", "assigned", "country"),
        ("source-a", "assigned", "country"),
        ("source-a", "triggered", "country"),
        ("source-a", "triggered", "device"),
    )
    families = []
    for source, population, dimension in variants:
        identity = family_identity(
            template.source_snapshot_id,
            population,
            template.view,
            dimension,
            source,
            f"{dimension}-{population}",
        )
        families.append(
            FamilyScope.model_validate(
                {
                    **template.model_dump(mode="python"),
                    "family_id": identity,
                    "analysis_population": population,
                    "dimension": dimension,
                    "source": source,
                    "name": f"{dimension}-{population}",
                }
            )
        )
    permuted = metadata.model_copy(
        update={"scope": metadata.scope.model_copy(update={"families": tuple(reversed(families))})}
    )
    decisions = decide(pinned_run(replace(result.run, metadata=permuted)), registration, compiled)

    expected = sorted(
        (family.source_snapshot_id, str(family.analysis_population), family.family_id)
        for family in families
    )
    actual = [
        (family.source_snapshot_id, family.analysis_population, family.family_id)
        for family in decisions.families
    ]
    assert actual == expected
    assert {item[2] for item in actual} == {family.family_id for family in families}


def test_selected_quantile_public_run_matches_legacy_estimate_and_verdict():
    from increment import MetricSpec
    from increment.estimation.results import LiftEstimate

    data = pd.DataFrame(
        [
            {"unit": f"{group}-{index}", "arm": group, "value": float(index + offset)}
            for group, offset in (("control", 0), ("treatment", 10))
            for index in range(30)
        ]
    )
    plan = AnalysisPlan(primary="median", q=0.1)
    metric = MetricSpec(name="median", value_column="value", type="quantile", quantile=0.5)
    experiment, resolver = from_frame(
        data,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[metric],
        plan=plan,
        experiment_id="selected-quantile",
    )
    try:
        legacy = view_readout(experiment, resolver)
        result = run(experiment, resolver, run_id="selected-quantile-run")
    finally:
        resolver.close()

    legacy_row = legacy[0]
    retained = result.cells[0].retained_row()
    assert isinstance(legacy_row, LiftEstimate)
    assert retained.method == legacy_row.method
    assert retained.alternative == legacy_row.alternative
    assert retained.lift is not None and legacy_row.lift is not None
    assert retained.lift.value == pytest.approx(legacy_row.lift.value)
    assert retained.lift.lb == pytest.approx(legacy_row.lift.lb)
    assert retained.lift.ub == pytest.approx(legacy_row.lift.ub)
    assert result.effects[0] == result.cells[0].summary
    assert result.decisions.cells[0].status == ("reject" if legacy_row.stat_sig() else "retain")
    assert result.decisions.cells[0].discovery is legacy_row.discovery


def test_observational_public_run_matches_legacy_estimate_and_decision():
    from increment import (
        AdjustmentSet,
        IdentificationGate,
        MetricSpec,
        Observational,
    )
    from increment.estimation.results import LiftEstimate

    data = pd.DataFrame(
        [
            {
                "unit": f"u{index}",
                "arm": "treatment" if index % 2 else "control",
                "x": float(index % 9),
                "revenue": float(index % 9) + (1.5 if index % 2 else 0.0),
            }
            for index in range(90)
        ]
    )
    plan = AnalysisPlan(primary="revenue")
    metric = MetricSpec(name="revenue", type="mean")
    experiment, resolver = from_frame(
        data,
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[metric],
        design=Observational(
            control_group="control",
            adjustment=AdjustmentSet(covariates=("x",)),
            gate=IdentificationGate(overlap="trim"),
        ),
        plan=plan,
        experiment_id="observational-run",
    )
    try:
        legacy = view_readout(experiment, resolver)[0]
        result = run(experiment, resolver, run_id="observational-run")
    finally:
        resolver.close()

    retained = result.cells[0].retained_row()
    assert isinstance(legacy, LiftEstimate)
    assert result.cells[0].identity.key.metric == legacy.metric
    assert result.cells[0].identity.key.method == legacy.method
    assert retained.lift is not None and legacy.lift is not None
    assert retained.lift.value == pytest.approx(legacy.lift.value)
    assert retained.stat_sig() is legacy.stat_sig()
    assert result.decisions.cells[0].status == ("reject" if legacy.stat_sig() else "retain")


def test_sequential_ebh_public_run_matches_legacy_row_verdicts():
    from increment import InferenceSpec, MetricSpec, Randomized
    from increment.estimation.results import LiftEstimate

    metrics = [MetricSpec(name=name, type="conversion") for name in ("checkout", "signup")]
    data = pd.DataFrame(
        [
            {
                "unit": f"{arm}-{index}",
                "arm": arm,
                "exposure": index,
                "checkout": float(index % 4 == 0 or arm == "treatment"),
                "signup": float(index % 3 == 0 or arm == "treatment" and index % 2 == 0),
            }
            for arm in ("control", "treatment")
            for index in range(60)
        ]
    )
    plan = AnalysisPlan(
        secondaries=("checkout", "signup"),
        q=0.1,
        inference=InferenceSpec(kind="always_valid"),
    )
    experiment, resolver = from_frame(
        data,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=metrics,
        plan=plan,
        exposure_date="exposure",
        experiment_id="sequential-ebh",
    )
    try:
        legacy = view_readout(experiment, resolver)
        result = run(experiment, resolver, run_id="sequential-ebh-run")
    finally:
        resolver.close()

    assert {family.procedure for family in result.decisions.families} == {"e_bh"}
    for row in legacy:
        assert isinstance(row, LiftEstimate)
        verdict = next(
            item
            for item in result.decisions.cells
            if item.identity_hash
            == next(
                cell.identity.hash()
                for cell in result.cells
                if cell.identity.key.metric == row.metric
                and cell.identity.key.group_id == row.group_id
            )
        )
        assert verdict.status == ("reject" if row.stat_sig() else "retain")
        assert verdict.discovery is row.discovery


def _exact_boundary_e_value(control: tuple[int, int], treatment: tuple[int, int]) -> Fraction:
    """Exact e-value of two arms' (successes, trials) against the composite equal-rate null.

    Each arm's Beta(2, 2) beta-binomial marginal is C(n, k) B(2 + k, 2 + n - k) / B(2, 2). The
    composite null gives both arms one common rate, whose likelihood is maximised at the pooled
    rate K / N, so each arm's null term is C(n, k) p**K (1 - p)**(N - K) with the same coefficients.
    """
    from math import comb, factorial

    def beta(a: int, b: int) -> Fraction:
        return Fraction(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))

    def marginal(successes: int, trials: int) -> Fraction:
        return comb(trials, successes) * beta(2 + successes, 2 + trials - successes) / beta(2, 2)

    (c_successes, c_trials), (t_successes, t_trials) = control, treatment
    successes, draws = c_successes + t_successes, c_trials + t_trials
    rate = Fraction(successes, draws)
    null = (
        comb(c_trials, c_successes)
        * comb(t_trials, t_successes)
        * rate**successes
        * (1 - rate) ** (draws - successes)
    )
    return marginal(c_successes, c_trials) * marginal(t_successes, t_trials) / null


@pytest.mark.parametrize("side", [-1, 1], ids=["just-below-boundary", "just-above-boundary"])
def test_registered_boundary_q_decides_family_membership_on_every_surface(tmp_path, side):
    import pyarrow.parquet as pq

    from increment.estimators import PredictivePrior, SequentialCell, SequentialRegistration
    from increment.frame import synthesise_metric
    from increment.semantics.design import Randomized
    from increment.semantics.models import InferenceSpec
    from increment.sequential_source import frame_observation_mapping, sequential_definition_id
    from increment.workflows import export_moments
    from tests.sequential_cases import registration as bernoulli_registration

    # 49/576 is the exact e-BH boundary: E >= 1/q exactly when q >= 49/576, so q just below
    # retains and q just above rejects. A float cannot hold the 10**-30 offset, so the exact
    # rational must reach the decision.
    boundary = 1 / _exact_boundary_e_value((0, 5), (5, 5))
    assert boundary == Fraction(49, 576)
    q = boundary + side * Fraction(1, 10**30)
    selected = side > 0

    specs = [MetricSpec(name="outcome", type="conversion")]
    prior = PredictivePrior(kind="beta", a=2, b=2)
    base = bernoulli_registration("bernoulli")
    model = base.models[0].model_copy(
        update={"metric": "outcome", "control_prior": prior, "treatment_prior": prior}
    )
    design = Randomized(control_group="control")
    reg = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "source_id": "experiment",
            "models": (model,),
            "q": q,
            "definitions_id": sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                design,
                transformations=specs,
                source_mapping=frame_observation_mapping(
                    unit="unit", group="arm", date=None, exposure_date="exposure"
                ),
            ),
            "roster": (
                SequentialCell(
                    metric="outcome", group_id="treatment", family=True, alpha=Fraction(1, 20)
                ),
            ),
        }
    )
    plan = AnalysisPlan(
        alpha=0.05,
        q=float(q),
        secondaries=["outcome"],
        inference=InferenceSpec(kind="always_valid", registration=reg),
    )
    rows = []
    for index in range(5):
        rows.append(
            {"unit": f"{index:08d}-control", "arm": "control", "outcome": 0.0, "exposure": index}
        )
        rows.append(
            {
                "unit": f"{index:08d}-treatment",
                "arm": "treatment",
                "outcome": 1.0,
                "exposure": index,
            }
        )
    experiment, resolver = from_frame(
        pd.DataFrame(rows),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )
    path = tmp_path / "boundary.parquet"
    try:
        readout = view_readout(experiment, resolver)[0]
        result = run(experiment, resolver, run_id="boundary-run")
        export_moments(experiment, resolver, path)
    finally:
        resolver.close()

    family = result.decisions.families[0]
    assert family.status == ("reject" if selected else "retain")
    assert [member.discovery for member in family.members] == [selected]
    assert result.decisions.cells[0].discovery is selected
    assert readout.discovery is selected

    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=specs, control="control"
    )
    try:
        replayed = run(replay_experiment, replay_resolver, run_id="boundary-replay")
    finally:
        replay_resolver.close()
    assert replayed.decisions.families[0].status == family.status
    assert [member.discovery for member in replayed.decisions.families[0].members] == [selected]


@pytest.mark.parametrize("side", [-1, 1], ids=["just-below-boundary", "just-above-boundary"])
def test_registered_breakout_family_decides_at_its_exact_boundary_q(side):
    import datetime as dt
    from dataclasses import replace

    from increment.estimators import PredictivePrior, SequentialCell, SequentialRegistration
    from increment.evidence import BreakoutIdentity, SequentialCaptureRequest
    from increment.frame import synthesise_metric
    from increment.semantics.design import Randomized
    from increment.semantics.models import InferenceSpec
    from increment.sequential_source import frame_observation_mapping, sequential_definition_id
    from tests.sequential_cases import registration as bernoulli_registration

    # The declared level is float(q), which rounds above the exact boundary. The registration's
    # exact q must decide: just below the boundary retains, just above rejects.
    boundary = 1 / _exact_boundary_e_value((0, 2), (3, 4))
    assert boundary == Fraction(175, 192)
    q = boundary + side * Fraction(1, 10**30)
    selected = side > 0

    specs = [MetricSpec(name="outcome", type="conversion", window_days=2)]
    prior = PredictivePrior(kind="beta", a=2, b=2)
    base = bernoulli_registration("bernoulli")
    model = base.models[0].model_copy(
        update={"metric": "outcome", "control_prior": prior, "treatment_prior": prior}
    )
    design = Randomized(control_group="control")
    reg = SequentialRegistration.model_validate(
        {
            **base.model_dump(),
            "reveal": base.reveal.model_copy(update={"longest_window_days": 2}),
            "source_id": "experiment",
            "models": (model,),
            "q": q,
            "definitions_id": sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                design,
                transformations=specs,
                source_mapping=frame_observation_mapping(
                    unit="unit", group="arm", date="day", exposure_date="exposed_on"
                ),
            ),
            "roster": (
                SequentialCell(
                    metric="outcome",
                    group_id="treatment",
                    family=True,
                    alpha=Fraction(1, 20),
                    segment=(("segment", "US"),),
                ),
            ),
        }
    )
    plan = AnalysisPlan(
        alpha=0.05,
        q=float(q),
        secondaries=["outcome"],
        inference=InferenceSpec(kind="always_valid", registration=reg),
    )
    exposed, closed = dt.date(2025, 1, 1), dt.date(2025, 1, 10)
    arms = (("control", (0.0, 0.0)), ("treatment", (1.0, 1.0, 1.0, 0.0)))
    rows = [
        {
            "unit": f"{arm}-{index:02d}",
            "arm": arm,
            "day": dt.date(2025, 1, 2),
            "exposed_on": exposed,
            "outcome": outcome,
            "segment": "US",
        }
        for arm, outcomes in arms
        for index, outcome in enumerate(outcomes)
    ]
    experiment, resolver = from_frame(
        pd.DataFrame(rows),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed_on",
        observation_end=closed,
        metrics=specs,
        experiment_id="experiment",
        plan=plan,
        control="control",
        breakouts=("segment",),
    )
    breakout = replace(
        experiment,
        views=(View(view="breakout", grain="total", segment=(BreakoutIdentity("segment", None),)),),
    )
    try:
        result = run(
            breakout,
            resolver,
            run_id="breakout-boundary-run",
            capture=SequentialCaptureRequest(finalized=True, as_of=closed),
        )
    finally:
        resolver.close()

    family = result.decisions.families[0]
    assert [member.discovery for member in family.members] == [selected]


@pytest.mark.integration
def test_trigger_declared_public_run_matches_legacy_population_results(tmp_path):
    import datetime as dt

    import ibis
    import pyarrow as pa

    from increment.artifacts import SourceSnapshotEvidence
    from increment.estimation.results import LiftEstimate

    definitions = tmp_path / "trigger.yml"
    definitions.write_text(
        """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: revenue
        column: value
      - name: enrolled
        column: null
      - name: saw_surface
        column: null
exposures:
  - name: assignment
    fact: enrolled
  - name: saw_surface
    fact: saw_surface
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: revenue
    aggregation: sum
    window_days: 7
experiments:
  - name: exp
    exposure: assignment
    trigger: saw_surface
    unit: user_id
    start: 2024-01-01T00:00:00
    control_group: C
    plan:
      primary: revenue
"""
    )
    rows: list[dict[str, object]] = []
    enrolled_at = dt.datetime(2024, 1, 2)
    observed_at = dt.datetime(2024, 1, 8)
    for arm in ("C", "T"):
        for index in range(100):
            user = f"{arm}{index}"
            rows.append(
                {
                    "user_id": user,
                    "group_id": arm,
                    "ts": enrolled_at,
                    "event": "enrolled",
                    "value": 0.0,
                    "experiment_id": "exp",
                }
            )
            if index < 50:
                rows.append(
                    {
                        "user_id": user,
                        "group_id": arm,
                        "ts": enrolled_at,
                        "event": "saw_surface",
                        "value": 0.0,
                        "experiment_id": "exp",
                    }
                )
            rows.append(
                {
                    "user_id": user,
                    "group_id": arm,
                    "ts": observed_at,
                    "event": "revenue",
                    "value": float(index % 4 + (1 if arm == "T" and index < 50 else 0)),
                    "experiment_id": "exp",
                }
            )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(rows))
    snapshot_at = dt.datetime(2024, 1, 31, tzinfo=dt.UTC)
    experiment, resolver = from_definitions(
        definitions,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(snapshot_at, {"events": snapshot_at}),
    )
    assigned = View(view="run", grain="total")
    triggered = View(view="run", grain="total", population="triggered")
    try:
        legacy = [
            *view_readout(experiment, resolver, assigned),
            *view_readout(experiment, resolver, triggered),
        ]
        result = run(experiment.with_views(triggered), resolver, run_id="triggered-run")
    finally:
        cast(Any, resolver).close()
        con.disconnect()

    assert {row.analysis_population for row in legacy} == {"assigned", "triggered"}
    assert {cell.identity.key.analysis_population for cell in result.cells} == {
        "assigned",
        "triggered",
    }
    for row in legacy:
        assert isinstance(row, LiftEstimate)
        cell = next(
            candidate
            for candidate in result.cells
            if candidate.identity.key.metric == row.metric
            and candidate.identity.key.analysis_population == row.analysis_population
        )
        cell_identity_hash = cell.identity.hash()
        verdict = next(
            candidate
            for candidate in result.decisions.cells
            if candidate.identity_hash == cell_identity_hash
        )
        family = next(
            candidate
            for candidate in result.decisions.families
            if any(member.identity_hash == cell_identity_hash for member in candidate.members)
        )
        assert verdict.status == ("reject" if row.stat_sig() else "retain")
        assert verdict.family_id == family.family_id
        assert family.analysis_population == row.analysis_population


def test_breakout_declared_analysis_run_matches_legacy_whole_window_results():
    from increment.estimation.results import LiftEstimate

    data = pd.DataFrame(
        [
            {"unit": f"{segment}-{arm}-{index}", "arm": arm, "segment": segment, "value": value}
            for segment, values in (
                ("north", {"control": (1.0, 2.0, 3.0), "treatment": (2.0, 3.0, 4.0)}),
                ("south", {"control": (4.0, 5.0, 6.0), "treatment": (5.0, 6.0, 7.0)}),
            )
            for arm, observations in values.items()
            for index, value in enumerate(observations)
        ]
    )
    plan = AnalysisPlan(primary="value")
    experiment, resolver = from_frame(
        data,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
        breakouts=("segment",),
        plan=plan,
        experiment_id="breakout-run",
    )
    try:
        legacy = view_readout(experiment, resolver)
        breakout_rows = view_readout(experiment, resolver, View(view="breakout", grain="total"))
        result = run(experiment, resolver, run_id="breakout-run")
    finally:
        resolver.close()

    assert len(breakout_rows) == 2
    assert {row.dimension_value for row in breakout_rows} == {"north", "south"}
    assert len(result.cells) == len(legacy) == 1
    legacy_row = legacy[0]
    assert isinstance(legacy_row, LiftEstimate)
    assert result.cells[0].identity.key.analysis_population == legacy_row.analysis_population
    assert result.cells[0].identity.key.metric == legacy_row.metric
    assert result.cells[0].identity.key.dimension is None
    assert result.cells[0].identity.key.dimension_value is None
    assert result.cells[0].retained_row().stat_sig() is legacy_row.stat_sig()
    breakout = breakout_rows[0]
    assert breakout.construction_cause() is None
    assert breakout.decision_available(verdict=breakout.stat_sig()) is True


@pytest.mark.integration
def test_run_result_preserves_set_only_projection_through_store_codecs_and_rendering(tmp_path):
    import json

    from increment import MetricSpec, Randomized
    from increment.result_envelope import AnalysisEnvelope, render
    from increment.store import ParquetResultsStore

    data = pd.DataFrame(
        [
            {"unit": f"{group}-{index}", "arm": group, "value": float(success)}
            for group, outcomes in (("control", [0] * 40), ("treatment", [0] * 20 + [1] * 20))
            for index, success in enumerate(outcomes)
        ]
    )
    plan = AnalysisPlan(primary="value")
    metric = MetricSpec(name="value", type="conversion")
    experiment, resolver = from_frame(
        data,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[metric],
        plan=plan,
        experiment_id="set-only",
    )
    store = ParquetResultsStore(tmp_path / "runs")
    try:
        result = run(experiment, resolver, run_id="set-only-run", results_store=store)
    finally:
        resolver.close()

    envelope = result.envelope
    restored = (
        AnalysisEnvelope.from_payload(json.loads(json.dumps(envelope.to_payload()))),
        AnalysisEnvelope.from_arrow(envelope.to_arrow()),
        store.open_run("set-only", result.run.analysis_spec_hash, "set-only-run").envelope(),
    )
    effect = result.effects[0]
    assert effect is not None and effect.point is None
    assert effect.lower is not None and effect.upper is None
    assert result.decisions.cells[0].status == "reject"
    for candidate in restored:
        output = render(candidate, "full")
        assert candidate.cells[0].summary == effect
        assert f"set=[{effect.lower * 100:.6g}%, ∞)" in output


def test_public_run_preserves_live_percentile_winsorized_result(tmp_path):
    import pickle

    from increment import MetricSpec, Randomized
    from increment.errors import WireFormatError
    from increment.estimation.readout_types import ReadoutResults
    from increment.estimation.results import LiftEstimate
    from increment.result_envelope import render
    from increment.store import DecisionLog, ParquetResultsStore
    from tests.test_kernel_review_regressions import _frame_read_calls

    data = pd.DataFrame(
        [
            {"unit": f"{group}-{index}", "arm": group, "value": float(index + offset)}
            for group, offset in (("control", 0), ("treatment", 8))
            for index in range(24)
        ]
    )
    metric = MetricSpec(
        name="value",
        type="mean",
        winsorization={"upper_percentile": 0.9},
    )
    experiment, resolver = from_frame(
        data,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[metric],
        plan=AnalysisPlan(primary="value"),
        experiment_id="winsor-live",
    )
    result = run(experiment, resolver)
    live = result.live_rows[0]
    assert isinstance(live, LiftEstimate)
    assert live.lift is not None
    assert live.confidence_set is not None
    assert result.effects[0] is not None
    assert result.effects[0].point == pytest.approx(live.lift.value)
    assert result.effects[0].lower == pytest.approx(live.confidence_set.relative.lower.value)
    assert result.effects[0].upper == pytest.approx(live.confidence_set.relative.upper.value)
    output = render(result, "full")
    assert "confidence set" in output
    brief = render(result)
    assert f"{live.lift.value * 100:.6g}%" in brief
    assert "status=unavailable" in brief
    assert result.cells[0].summary is None
    restored = ReadoutResults.model_validate_json(result.readout().model_dump_json())
    assert restored[0].confidence_set == live.confidence_set
    with pytest.raises(WireFormatError) as pickled:
        pickle.dumps(result)
    assert pickled.value.code == "wire.result.raw_outcomes_unavailable"

    logged = run(experiment, resolver, decision_log=DecisionLog())
    assert logged.decisions.cells[0].status == "not_evaluated"

    with _frame_read_calls() as reads, pytest.raises(WireFormatError) as error:
        run(experiment, resolver, results_store=ParquetResultsStore(tmp_path / "runs"))
    assert error.value.code == "wire.result.raw_outcomes_unavailable"
    assert reads == []
    assert not tuple((tmp_path / "runs").rglob("*.parquet"))


def _daily_panel_run(tmp_path, scopes):
    from dataclasses import replace
    from datetime import date

    from increment import Randomized
    from increment.store import ParquetResultsStore

    days = (date(2025, 1, 1), date(2025, 1, 2))
    frame = pd.DataFrame(
        {
            "unit": [f"u{index}" for index in range(40)],
            "arm": ["control", "treatment"] * 20,
            "day": [days[index // 20] for index in range(40)],
            "exposed_on": [days[0]] * 40,
            "value": [float(index % 7) for index in range(40)],
            "region": ["north", "north", "south", "south"] * 10,
        }
    )
    experiment, resolver = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics={"value": "mean"},
        exposure_date="exposed_on",
        breakouts=["region"],
        plan=AnalysisPlan(primary="value"),
    )
    experiment = replace(experiment, views=scopes)
    store = ParquetResultsStore(tmp_path / "runs")
    result = run(experiment, resolver, results_store=store)
    restored = RunResult.from_handle(
        store.open_run(result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id),
        registration=experiment.registration,
    )
    return result, restored, days


def test_run_result_returns_each_scope_collection_and_refuses_ambiguous_selection(tmp_path):
    from increment.breakout.estimates import DailyMetricValues, LiftEstimates
    from increment.errors import CodedError

    whole = View(view="run", grain="total")
    values = View(view="daily", grain="daily", values=True)
    result, restored, days = _daily_panel_run(tmp_path, (whole, values))

    whole_rows = result.readout(whole)
    value_rows = result.readout(values)
    assert isinstance(whole_rows, LiftEstimates) and isinstance(value_rows, DailyMetricValues)
    assert [row.metric for row in whole_rows] == ["value"]
    assert {(row.group_id, row.ds) for row in value_rows} == {
        (arm, day) for arm in ("control", "treatment") for day in days
    }
    run_id = result.run.run_id
    lift = View(view="daily", grain="daily")
    for select, code, context in (
        (
            result.readout,
            "results.readout.scope_required",
            {"run_id": run_id, "scope_hashes": (whole.hash(), values.hash())},
        ),
        (
            lambda: result.readout(lift),
            "results.readout.scope_unknown",
            {"run_id": run_id, "scope_hash": lift.hash()},
        ),
        (lambda: restored.readout(values), "results.readout.not_retained", {"run_id": run_id}),
    ):
        with pytest.raises(CodedError) as raised:
            select()
        assert raised.value.code == code
        assert raised.value.context == context
        with pytest.raises(TypeError):
            raised.value.context["run_id"] = "another-run"  # ty: ignore[invalid-assignment]


def test_run_frame_keys_each_row_to_its_view_through_store_and_pickle(tmp_path):
    import pickle

    import narwhals as nw

    views = (
        View(view="run", grain="total"),
        View(view="breakout", grain="total"),
        View(view="daily", grain="daily"),
        View(view="daily", grain="daily", values=True),
        View(view="asof", grain="asof"),
        View(view="asof", grain="asof", values=True),
        View(view="asof", grain="asof", completion_policy=True),
    )
    result, restored, _ = _daily_panel_run(tmp_path, views)
    daily_lift, asof_lift = result.readout(views[2]), result.readout(views[4])
    assert {(row.metric, row.ds) for row in daily_lift} == {
        (row.metric, row.ds) for row in asof_lift
    }

    # No view declares a day, segment or population, so each row's key is its view's hash.
    identity = ("scope_view", "scope_values", "scope_key")
    fields = ("metric", "group_id", "dimension_value", "ds", "lift", "value")
    expected = sorted(
        (
            (scope.view, scope.values, scope.hash(), *(row.get(name) for name in fields))
            for scope in views
            for row in nw.from_native(
                result.readout(scope).to_frame(backend="polars"), eager_only=True
            ).rows(named=True)
        ),
        key=repr,
    )
    for projected in (result, restored, pickle.loads(pickle.dumps(result))):
        frame = nw.from_native(projected.to_frame(backend="polars"), eager_only=True)
        assert frame.columns[:3] == list(identity)
        assert sorted(frame.select(*identity, *fields).rows(), key=repr) == expected
    selected = nw.from_native(result.to_frame(columns=["lift"]), eager_only=True)
    assert selected.columns == [*identity, "lift", "view_partial"]


def _two_metric_run(*, skip_sessions=False):
    import numpy as np

    from increment import Randomized

    rng = np.random.default_rng(2)
    n = 400
    arm = np.array(["control"] * n + ["treatment"] * n)
    frame = pd.DataFrame(
        {
            "u": [f"u{i}" for i in range(2 * n)],
            "arm": arm,
            "revenue": 10 + (arm == "treatment") * 0.5 + rng.normal(0, 2, 2 * n),
            "sessions": 4 + rng.normal(0, 1, 2 * n),
        }
    )
    if skip_sessions:
        frame.loc[::10, "sessions"] = None
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="u",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(name="revenue"),
            MetricSpec(name="sessions", missing="skip" if skip_sessions else "error"),
        ],
        plan=AnalysisPlan(primary="revenue", secondaries=["sessions"]),
    )
    with reader:
        return run(experiment, reader)


def _sequential_panel_run():
    import datetime as dt
    from dataclasses import replace

    from increment import InferenceSpec, Randomized
    from increment.evidence import SequentialCaptureRequest

    exposed, closed = dt.date(2025, 1, 1), dt.date(2025, 1, 10)
    frame = pd.DataFrame(
        [
            {
                "unit": f"u{index}",
                "arm": "control" if index % 2 else "treatment",
                "day": day,
                "exposed_on": exposed,
                "value": value,
            }
            for index in range(80)
            for day, value in ((exposed, 0.0), (dt.date(2025, 1, 2), float(index % 7 + index % 2)))
        ]
    )
    experiment, reader = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed_on",
        observation_end=closed,
        metrics=[MetricSpec(name="value", type="mean", window_days=2)],
        design=Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5}),
        plan=AnalysisPlan(primary="value", inference=InferenceSpec(kind="asymptotic_mean")),
    )
    views = (View(view="run", grain="total"), View(view="asof", grain="asof"))
    with reader:
        result = run(
            replace(experiment, views=views),
            reader,
            capture=SequentialCaptureRequest(finalized=True, as_of=closed),
        )
    return result, views


def _zero_control_conversion_run():
    """A conversion with no control events: an exact set and no relative point."""
    from random import Random

    rng = Random(13)
    arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(200)]
    experiment, reader = from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i:03d}" for i in range(200)],
                "arm": arms,
                "converted": [int(arm == "treatment" and i % 5 < 2) for i, arm in enumerate(arms)],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"converted": "conversion"},
    )
    with reader:
        return run(experiment, reader)


def _full_set_sequential_run():
    """A one-sided asymptotic sequential set that covers every ratio."""
    from fractions import Fraction

    from increment.estimators import SequentialCell
    from tests.test_asymptotic_public_sources import _analysis, _frame, _plan

    specs = [MetricSpec(name="outcome", type="mean")]
    cell = SequentialCell(
        metric="outcome", group_id="treatment", alpha=Fraction(1, 20), alternative="less"
    )
    plan = _plan(specs, cells=(cell,)).model_copy(update={"alternative": "less"})
    experiment, reader = _analysis(_frame([-2, 1, 2] * 40, [10, 12] * 40), specs, plan)
    with reader:
        return run(experiment, reader)


def _missing_arm_asof_run():
    """An as-of asymptotic sequential cell whose control arm has no units."""
    from dataclasses import replace
    from datetime import date, timedelta

    from increment import Randomized
    from increment.workflows import capture_sequential
    from tests.test_asymptotic_public_sources import _frame, _plan

    specs = [MetricSpec(name="outcome", type="mean", window_days=2)]
    start = date(2025, 1, 1)
    experiment, reader = from_frame(
        _frame([], [10, 12] * 40).assign(exposed=start, day=start),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        design=Randomized(control_group="control"),
        metrics=specs,
        experiment_id="experiment",
        plan=_plan(specs, panel=True),
        observation_end=start + timedelta(days=20),
    )
    asof = View(view="asof", grain="asof", completion_policy=True)
    with reader:
        capture_sequential(experiment, reader, finalized=True, as_of=start + timedelta(days=14))
        return run(replace(experiment, views=(asof,)), reader)


def _undefined_rank_winsor_run():
    """A rank winsor contrast whose control mean is identically zero."""
    from increment import Randomized
    from increment.winsor import WinsorInferenceSpec, WinsorSupport

    winsorization = {
        "upper_percentile": 0.99,
        "support": WinsorSupport(lower=0, upper=0, provenance="Declared outcome support"),
        "inference": WinsorInferenceSpec(method="joint-rank-projection-v1"),
    }
    experiment, reader = from_frame(
        pd.DataFrame(
            [
                {"unit": f"{arm}-{i}", "arm": arm, "value": 0.0}
                for arm in ("control", "treatment")
                for i in range(2)
            ]
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="value", type="mean", winsorization=winsorization)],
        plan=AnalysisPlan(primary="value"),
    )
    with reader:
        return run(experiment, reader)


def _printed_line(result, metric):
    (line,) = (line for line in repr(result).splitlines() if line.startswith(metric))
    return line


def test_run_result_repr_is_a_compact_readout(tmp_path):
    from tests.analysis_factory import lift_rows

    result = _two_metric_run()
    text = repr(result)

    assert len(text.splitlines()) <= 25
    assert "sha256" not in text
    assert result.run.run_id in text
    for row in lift_rows(result.readout()):
        assert row.metric in text
        assert f"{row.require_lift().value * 100:.6g}%" in text

    # A daily row with an estimate prints as available.
    daily = View(view="daily", grain="daily")
    daily_run, _, _ = _daily_panel_run(tmp_path, (daily,))
    daily_lines = [line for line in repr(daily_run).splitlines() if "date=" in line]
    estimated = [row for row in cast(Any, daily_run.readout(daily)) if row.lift is not None]
    assert estimated and len(daily_lines) == len(daily_run.cells)
    for row in estimated:
        (line,) = (line for line in daily_lines if f"date={row.ds}" in line)
        assert "status=available" in line

    # A conversion with no control events keeps its exact set without a point.
    conversion = _zero_control_conversion_run()
    (row,) = lift_rows(conversion.readout())
    assert row.lift is None and row.binomial_set is not None
    line = _printed_line(conversion, "converted")
    assert f"{row.binomial_set.lower * 100:.6g}" in line
    assert row.binomial_set.geometry in line
    assert "status=available" in line

    # A one-sided sequential set retains the full bounds in the readout.
    sequential = _full_set_sequential_run()
    (row,) = lift_rows(sequential.readout())
    assert row.require_asymptotic_sequential_result().bounds.status == "full"

    # A sequential cell with a missing arm keeps neither a point nor a set.
    missing = _missing_arm_asof_run()
    (row,) = cast(Any, missing.readout())
    bounds = row.sequential_result.bounds
    assert row.lift is None and bounds.status == "unavailable"
    line = _printed_line(missing, "outcome")
    assert "status=unavailable" in line and bounds.reason in line

    # A rank winsor set with undefined endpoints names each, never as an infinite bound.
    winsorized = _undefined_rank_winsor_run()
    (row,) = (row for row in winsorized.live_rows if row is not None)
    endpoints = (row.confidence_set.relative.lower, row.confidence_set.relative.upper)
    assert {endpoint.status for endpoint in endpoints} == {"undefined"}
    line = _printed_line(winsorized, "value")
    assert "set=" in line and "∞" not in line
    assert all(endpoint.reason in line.split("set=", 1)[1] for endpoint in endpoints)


def test_run_result_repr_qualifies_absolute_fallback():
    from increment import Randomized

    # Every arm mean is negative, so the relative lift is undefined and the run shows
    # the additive difference of the arm means: -1.5 - (-2.5) = 1.
    values = {"control": (-3.0, -2.0, -1.0, -4.0), "treatment": (-2.0, -1.0, 0.0, -3.0)}
    experiment, reader = from_frame(
        pd.DataFrame(
            [
                {"unit": f"{arm}-{index}", "arm": arm, "value": value}
                for arm, arm_values in values.items()
                for index, value in enumerate(arm_values)
            ]
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="value", type="mean")],
        plan=AnalysisPlan(primary="value"),
    )
    with reader:
        result = run(experiment, reader)

    line = _printed_line(result, "value")
    assert "scale=absolute" in line
    assert "nonpositive_arm_mean" in line
    assert "%" not in line


def test_run_result_summary_frame_matches_view_summaries(tmp_path):
    import narwhals as nw

    from tests.analysis_factory import lift_rows

    identity = ["scope_view", "scope_values", "scope_key"]
    result = _two_metric_run(skip_sessions=True)
    summary = nw.from_native(result.to_frame(backend="polars", columns="summary"), eager_only=True)
    view = nw.from_native(
        result.readout().to_frame(backend="polars", columns="summary"), eager_only=True
    )
    assert summary.columns == [*identity, *view.columns]
    assert summary.select(view.columns).rows() == view.rows()
    # Only the skipped metric's row carries its observed-population label.
    labels = dict(summary.select("metric", "population").rows())
    (skipped,) = (row for row in lift_rows(result.readout()) if row.metric == "sessions")
    assert labels == {"revenue": None, "sessions": skipped.population}
    assert skipped.population is not None

    scopes = (View(view="run", grain="total"), View(view="daily", grain="daily"))
    both, _, _ = _daily_panel_run(tmp_path, scopes)
    frame = nw.from_native(both.to_frame(backend="polars", columns="summary"), eager_only=True)
    views = {
        scope.view: nw.from_native(
            both.readout(scope).to_frame(backend="polars", columns="summary"), eager_only=True
        )
        for scope in scopes
    }
    assert frame.columns[:3] == identity
    assert set(frame.columns) == {*identity, *(name for v in views.values() for name in v.columns)}
    for name, view_frame in views.items():
        rows = frame.filter(nw.col("scope_view") == name).select(view_frame.columns)
        assert rows.rows() == view_frame.rows()


def test_run_result_frame_refuses_a_bare_column_string():
    from increment.errors import CodedError

    result = _two_metric_run()
    with pytest.raises(CodedError) as raised:
        result.to_frame(columns="lift")
    assert raised.value.code == "results.frame.columns_string"
    assert set(raised.value.context) == {"columns", "route"}
    assert raised.value.context["columns"] == "lift"


def test_run_result_summary_covers_every_view_kind(tmp_path):
    import narwhals as nw

    # A sequential plan governs every view of its run and refuses daily slices and
    # unregistered breakouts, so its whole-window and as-of cells come from a second run.
    fixed_views = (
        View(view="run", grain="total"),
        View(view="breakout", grain="total"),
        View(view="daily", grain="daily"),
    )
    fixed, _, _ = _daily_panel_run(tmp_path, fixed_views)
    sequential, sequential_views = _sequential_panel_run()
    assert {cell.identity.key.inference for cell in sequential.cells} == {"asymptotic_mean"}
    for result, views in ((fixed, fixed_views), (sequential, sequential_views)):
        text = repr(result)
        assert len(text.splitlines()) <= 25
        for cell, effect in zip(result.cells, result.effects, strict=True):
            key = cell.identity.key
            for coordinate in (key.metric, key.dimension_value, key.ds):
                if coordinate is not None:
                    assert str(coordinate) in text
            if effect is not None and effect.point is not None:
                factor = 100 if effect.value_scale == "relative" else 1
                assert f"{effect.point * factor:.6g}" in text
        frame = nw.from_native(
            result.to_frame(backend="polars", columns="summary"), eager_only=True
        )
        expected = {"scope_view", "scope_values", "scope_key"}
        for scope in views:
            expected.update(
                nw.from_native(
                    result.readout(scope).to_frame(backend="polars", columns="summary"),
                    eager_only=True,
                ).columns
            )
        assert set(frame.columns) == expected


def test_live_winsor_effect_preserves_unbounded_and_undefined_endpoints():
    from increment import MetricSpec, Randomized
    from increment.estimation.results import LiftEstimate
    from increment.winsor import WinsorInferenceSpec, WinsorSupport

    for upper, expected_status, control_values, treatment_values in (
        (None, "unbounded", (1, 2, 3, 9), (1, 2, 3, 5)),
        (0, "undefined", (0, 0), (0, 0)),
    ):
        plan = AnalysisPlan(primary="value")
        metric = MetricSpec(
            name="value",
            type="mean",
            winsorization={
                "upper_percentile": 0.99,
                "support": WinsorSupport(
                    lower=0, upper=upper, provenance="Declared outcome support"
                ),
                "inference": WinsorInferenceSpec(method="joint-rank-projection-v1"),
            },
        )
        experiment, resolver = from_frame(
            pd.DataFrame(
                [
                    {"unit": f"{group}-{index}", "arm": group, "value": float(value)}
                    for group, values in (
                        ("control", control_values),
                        ("treatment", treatment_values),
                    )
                    for index, value in enumerate(values)
                ]
            ),
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
                allocation_scheme="independent",
            ),
            metrics=[metric],
            plan=plan,
            experiment_id=f"rank-{expected_status}",
        )
        try:
            row = view_readout(experiment, resolver)[0]
            assert isinstance(row, LiftEstimate)
            result = run(experiment, resolver, run_id=f"rank-{expected_status}")
            effect = result.effects[0]
            assert effect is not None
            assert row.confidence_set is not None
            assert row.confidence_set.relative.upper.status == expected_status
            assert effect.upper is None
            assert effect.alpha == row.confidence_set.alpha
            assert effect.qualification == row.confidence_set.qualification
            assert effect.reason is not None
        finally:
            resolver.close()


def test_public_run_refuses_an_empty_run_id_before_reads():
    from increment.errors import CodedError
    from tests.test_kernel_review_regressions import _frame_read_calls

    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": ["c1", "c2", "t1", "t2"],
                "arm": ["control", "control", "treatment", "treatment"],
                "value": [1.0, 2.0, 2.0, 3.0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
    )
    with _frame_read_calls() as reads, pytest.raises(CodedError) as error:
        run(experiment, resolver, run_id="")

    assert (error.value.code, error.value.context["field"]) == (
        "store.run.identity_incomplete",
        "run_id",
    )
    assert reads == []


def _arm_experiment_registered_elsewhere():
    analysis_plan = AnalysisPlan(primary="value", alpha=0.05)
    registered_plan = AnalysisPlan(primary="value", alpha=0.01)
    metric = synthesise_metric(MetricSpec(name="value", type="mean"))
    compiled = compile_decision_plan(registered_plan, [metric], path="frame")
    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
                "arm": ["control"] * 4 + ["treatment"] * 4,
                "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
        plan=analysis_plan,
    )
    return experiment, resolver, Registration.from_plan(compiled)


def _switchback_experiment_registered_elsewhere():
    from increment import from_switchback_frame
    from tests.test_frame_switchback import _assignment, _identification, _rows

    def build(alpha: float):
        return from_switchback_frame(
            pd.DataFrame(_rows()),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"mean": "mean"},
            identification=_identification(),
            assignment=_assignment(),
            plan=AnalysisPlan(primary="mean", alpha=alpha),
        )

    registered, other = build(0.01)
    other.close()
    experiment, resolver = build(0.05)
    return experiment, resolver, registered.registration


@pytest.mark.parametrize(
    "build", [_arm_experiment_registered_elsewhere, _switchback_experiment_registered_elsewhere]
)
def test_public_run_rejects_registration_that_differs_from_analysis_plan(tmp_path, build):
    from dataclasses import replace

    from increment.errors import CodedError
    from increment.store import DecisionLog, ParquetResultsStore
    from tests.test_kernel_review_regressions import _frame_read_calls

    experiment, resolver, registration = build()
    log_path = tmp_path / "decisions.jsonl"
    with resolver, _frame_read_calls() as reads, pytest.raises(CodedError) as error:
        run(
            replace(experiment, registration=registration),
            resolver,
            results_store=ParquetResultsStore(tmp_path / "runs"),
            decision_log=DecisionLog(path=log_path),
        )

    assert error.value.code == "store.decision.reference_invalid"
    assert reads == []
    assert not tuple((tmp_path / "runs").rglob("*.parquet"))
    assert not log_path.exists()


def test_optional_store_and_event_log_replay_same_decisions(tmp_path):
    from dataclasses import replace

    from increment.errors import CodedError
    from increment.store import DecisionLog, HistorySelector, ParquetResultsStore
    from tests.test_kernel_review_regressions import _frame_read_calls

    plan = AnalysisPlan(primary="value", secondaries=["secondary"], q=0.1)
    metrics = [
        synthesise_metric(MetricSpec(name="value", type="mean")),
        synthesise_metric(MetricSpec(name="secondary", type="mean")),
    ]
    compiled = compile_decision_plan(plan, metrics, path="frame")
    registration = Registration.from_plan(compiled)
    frame = pd.DataFrame(
        {
            "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
            "secondary": [4.0, 3.0, 2.0, 1.0, 5.0, 4.0, 3.0, 2.0],
        }
    )
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean", "secondary": "mean"},
        plan=plan,
        experiment_id="exp",
    )
    store = ParquetResultsStore(tmp_path / "runs")
    log_path = tmp_path / "decisions.jsonl"
    decision_log = DecisionLog(path=log_path)

    with _frame_read_calls() as reads, pytest.raises(CodedError) as omitted:
        run(
            experiment,
            resolver,
            run_id="run-incomplete-roster",
            results_store=store,
            decision_log=decision_log,
            metrics=["value"],
        )
    assert omitted.value.code == "store.decision.reference_invalid"
    assert reads == []
    assert not tuple((tmp_path / "runs").rglob("*.parquet"))
    assert not log_path.exists()

    result = run(
        experiment, resolver, run_id="run-1", results_store=store, decision_log=decision_log
    )

    def open_run(experiment_id, run_id):
        return store.open_run(experiment_id, result.run.analysis_spec_hash, run_id)

    restored_log = DecisionLog(path=log_path)
    replayed = restored_log.replay(open_run, registration)

    assert result.run.run_id == "run-1"
    assert result.run.decision_plan is not None

    identity = result.run.cells[0].identity
    assert identity.metric_hash
    assert identity.estimator_id
    assert identity.method_config_hash
    assert identity.method_instance_id
    assert identity.scope is not None
    history = store.history(
        "exp",
        HistorySelector(
            metric_hash=identity.metric_hash,
            estimator_id=identity.estimator_id,
            method_config_hash=identity.method_config_hash,
            method_instance_id=identity.method_instance_id,
            scope_hash=identity.scope.hash(),
        ),
    )
    assert history.num_rows == 1
    assert restored_log.events
    assert replayed[0] == result.decisions
    assert result.decisions.cells[0].membership == "member"
    assert result.decisions.cells[1].membership == "member"

    reopened = RunResult.from_handle(open_run("exp", "run-1"), registration=registration)
    assert reopened.cells == result.cells
    assert reopened.effects == result.effects
    assert reopened.decisions == result.decisions
    assert reopened.live_rows == (None,) * len(result.cells)
    other_plan = AnalysisPlan(primary="value", secondaries=["secondary"], q=0.05)
    wrong_registration = Registration.from_plan(
        compile_decision_plan(other_plan, metrics, path="frame")
    )
    with pytest.raises(CodedError) as wrong:
        RunResult.from_handle(open_run("exp", "run-1"), registration=wrong_registration)
    assert wrong.value.code == "store.decision.reference_invalid"

    altered = DecisionLog()
    altered.append(replace(restored_log.events[0], evidence_digest="sha256:" + "0" * 64))
    with pytest.raises(CodedError) as error:
        altered.replay(open_run, registration)
    assert error.value.code == "store.decision.reference_invalid"
    changed_reference = replace(
        restored_log.events[0].references[0],
        identity=result.run.cells[0].identity,
    )
    altered_roster = DecisionLog()
    altered_roster.append(
        replace(
            restored_log.events[0],
            references=(changed_reference,),
        )
    )
    with pytest.raises(CodedError) as roster_error:
        altered_roster.replay(open_run, registration)
    assert roster_error.value.code == "store.decision.reference_invalid"


@pytest.mark.parametrize("selection", ["orphan", "unknown", "definition", "exploratory", "margin"])
def test_selective_breakout_refuses_invalid_persistence_before_reads(tmp_path, selection):
    from increment import Encouragement, ExclusionRestriction, UptakeSpec
    from increment.errors import CodedError
    from increment.evidence import BreakoutIdentity
    from increment.store import DecisionLog, ParquetResultsStore
    from tests.test_kernel_review_regressions import _frame_read_calls

    plan, specs, _, _ = _guardrail_case_inputs()
    design = (
        Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(justification="uptake carries the effect"),
        )
        if selection == "margin"
        else None
    )
    experiment, reader = from_frame(
        _guardrail_case_frame().assign(segment=["north", "south"] * 4, clicked=[0, 1] * 4),
        shape="summary",
        unit="unit",
        group="arm",
        control="control" if design is None else None,
        design=design,
        uptake="clicked" if design is not None else None,
        metrics=specs,
        plan=plan,
        breakouts=("segment",),
    )
    metric = synthesise_metric(specs[1] if selection == "margin" else specs[0])
    if selection == "unknown":
        metric = metric.model_copy(update={"name": "unregistered"})
    elif selection == "definition":
        metric = metric.model_copy(update={"preferred_direction": "decrease"})
    breakout = View.breakout((BreakoutIdentity("segment", None),), metrics=(metric,))
    experiment = experiment.with_views(breakout)
    options = {"views": (breakout,)} if selection == "orphan" else {}
    if selection == "exploratory":
        options["exploratory_metrics"] = ("unregistered",)
    expected = {
        "orphan": ("store.decision.reference_invalid", {}),
        "unknown": (
            "facade.analysis_config.unknown_metric_declared",
            {
                "caller": "breakout",
                "unknown_names": ("unregistered",),
                "declared_names": ("guard", "value"),
            },
        ),
        "definition": (
            "facade.analysis_config.metric_definition_mismatch",
            {"caller": "breakout", "mismatched_names": ("value",)},
        ),
        "exploratory": (
            "store.decision.reference_invalid",
            {"options": ("exploratory_metrics",)},
        ),
        "margin": ("readout.margin.breakout", {"names": ("guard",)}),
    }[selection]
    log_path = tmp_path / "decisions.jsonl"
    with reader, _frame_read_calls() as reads, pytest.raises(CodedError) as error:
        run(
            experiment,
            reader,
            results_store=ParquetResultsStore(tmp_path / "runs"),
            decision_log=DecisionLog(path=log_path),
            **options,
        )
    assert (error.value.code, dict(error.value.context)) == expected
    assert reads == []
    assert not tuple((tmp_path / "runs").rglob("*.parquet"))
    assert not log_path.exists()
    outcome = {
        "unknown": "unregistered",
        "definition": "modified_definition",
        "exploratory": "dynamic_exploration",
        "margin": "encouragement_margin",
    }.get(selection, selection)
    assert_refusal("selective_breakout_persistence", outcome, error.value, stage="read")


def _selective_breakout_analysis(alpha: float = 0.05):
    from increment import ExperimentMetric, MultiplicitySpec, Randomized
    from increment.evidence import BreakoutIdentity

    frame = pd.DataFrame(
        [
            {
                "unit": f"{segment}-{arm}-{index}",
                "arm": arm,
                "segment": segment,
                "value": 20.0 + index % 2 * 0.01 + (shift if arm == "treatment" else 0.0),
                "guard": 10.0 + index % 2 * 0.01,
            }
            for segment, shift, count in (("north", 10.0, 20), ("south", -10.0, 20), ("tiny", 0, 1))
            for arm in ("control", "treatment")
            for index in range(count)
        ]
    )
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(name="value", type="mean", preferred_direction="increase"),
            MetricSpec(name="guard", type="mean", preferred_direction="decrease"),
        ],
        breakouts=("segment",),
        plan=AnalysisPlan(
            primary="value",
            guardrails=[ExperimentMetric(metric="guard", margin_abs=0.5)],
            view_multiplicity=MultiplicitySpec(correction="bonferroni"),
            alpha=alpha,
        ),
        experiment_id="exp",
    )
    selected_metric = synthesise_metric(
        MetricSpec(name="value", type="mean", preferred_direction="increase")
    )
    breakout = View.breakout((BreakoutIdentity("segment", None),), metrics=(selected_metric,))
    experiment = experiment.with_views(breakout)
    return experiment, resolver, breakout


@pytest.mark.parametrize("alpha", [0.02, 0.05, 0.20])
def test_breakout_bonferroni_event_records_planned_alpha(tmp_path, alpha):
    """A breakout Bonferroni family spends the plan's alpha, not a fixed 0.05."""
    import warnings

    from increment.errors import IncrementWarning
    from increment.store import DecisionLog, ParquetResultsStore

    experiment, resolver, _ = _selective_breakout_analysis(alpha)
    log_path = tmp_path / "decisions.jsonl"
    with resolver:
        store = ParquetResultsStore(tmp_path / "runs")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always", IncrementWarning)
            run(experiment, resolver, results_store=store, decision_log=DecisionLog(path=log_path))

    (event,) = DecisionLog(path=log_path).events
    assert event.rule == "bonferroni"
    assert event.threshold == pytest.approx(alpha)
    assert event.alpha_spent == pytest.approx(alpha)


def test_replay_refuses_recorded_budget_that_differs_from_the_bound_plan(tmp_path):
    """A recorded spend that disagrees with the bound plan is refused, and never rewritten."""
    import json
    import warnings

    from increment.errors import CodedError, IncrementWarning
    from increment.store import DecisionLog, ParquetResultsStore

    experiment, resolver, _ = _selective_breakout_analysis(0.20)
    log_path = tmp_path / "decisions.jsonl"
    with resolver:
        store = ParquetResultsStore(tmp_path / "runs")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always", IncrementWarning)
            result = run(
                experiment, resolver, results_store=store, decision_log=DecisionLog(path=log_path)
            )

        def open_run(experiment_id, run_id):
            return store.open_run(experiment_id, result.run.analysis_spec_hash, run_id)

        DecisionLog(path=log_path).replay(open_run, experiment.registration)

        record = json.loads(log_path.read_text())
        record["threshold"] = 0.05
        record["alpha_spent"] = 0.05
        stale_path = tmp_path / "stale.jsonl"
        stale_bytes = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
        stale_path.write_bytes(stale_bytes)

        with pytest.raises(CodedError) as error:
            DecisionLog(path=stale_path).replay(open_run, experiment.registration)

    assert error.value.code == "store.decision.reference_invalid"
    assert stale_path.read_bytes() == stale_bytes


@pytest.mark.parametrize(
    "warehouse",
    [False, pytest.param(True, marks=pytest.mark.integration)],
    ids=["parquet", "warehouse"],
)
def test_event_log_replays_bonferroni_breakout_families(tmp_path, warehouse):
    """A rejecting segment must not replace the complete saved headline decision."""
    import warnings
    from contextlib import ExitStack

    import narwhals as nw

    from increment import render
    from increment.breakout.estimates import BreakoutEstimates
    from increment.decide import decide
    from increment.errors import IncrementWarning
    from increment.store import DecisionLog, ParquetResultsStore, WarehouseResultsStore

    experiment, resolver, breakout = _selective_breakout_analysis()
    log_path = tmp_path / "decisions.jsonl"
    with ExitStack() as stack:
        stack.enter_context(resolver)
        if warehouse:
            import ibis

            backend = ibis.duckdb.connect()
            stack.callback(backend.disconnect)
            store = WarehouseResultsStore(backend, schema="results")
        else:
            store = ParquetResultsStore(tmp_path / "runs")
        headline = run(experiment, resolver, views=(View.overall(),))
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", IncrementWarning)
            result = run(
                experiment, resolver, results_store=store, decision_log=DecisionLog(path=log_path)
            )
        handle = store.open_run("exp", result.run.analysis_spec_hash, result.run.run_id)
        reopened = RunResult.from_handle(handle, registration=experiment.registration)
        restored_decisions = decide(handle, experiment.registration)
        restored_log = DecisionLog(path=log_path)
        replayed = restored_log.replay(
            lambda experiment_id, run_id: store.open_run(
                experiment_id, result.run.analysis_spec_hash, run_id
            ),
            experiment.registration,
        )
    assert any(
        getattr(notice.message, "code", None) == "breakout.estimates.row_few_units"
        for notice in notices
    )

    assert reopened.cells == result.cells
    assert reopened.run.expected_roster == tuple(cell.identity for cell in result.cells)
    assert reopened.run.metadata == result.run.metadata
    assert reopened.metadata is not None and len(reopened.metadata.captures) == 1
    assert {cell.identity.source_snapshot_id for cell in reopened.cells} == set(
        reopened.metadata.scope.by_source
    )
    assert all(
        cell.identity.source_content_digest
        for cell in reopened.cells
        if cell.identity.scope == View.overall()
    )
    assert all(
        cell.identity.source_content_digest == cell.provenance.source_content_digest
        for cell in reopened.cells
    )
    assert {cell.identity.experiment_id for cell in reopened.cells} == {"exp"}
    assert {cell.provenance.run_id for cell in reopened.cells} == {result.run.run_id}
    assert {cell.provenance.execution_identity_hash for cell in reopened.cells} == {
        result.run.execution_identity_hash
    }
    assert reopened.decisions == restored_decisions == result.decisions
    assert reopened.decisions.program == headline.decisions.program
    assert reopened.decisions.program.status == "block"
    assert "decision.primary.not_rejected" in reopened.decisions.program.reason_codes
    segmented = [cell for cell in reopened.cells if cell.identity.scope == breakout]
    assert len(segmented) == 3
    assert {cell.identity.key.metric for cell in segmented} == {"value"}
    assert {
        cell.identity.key.metric for cell in reopened.cells if cell.identity.scope == View.overall()
    } == {"value", "guard"}
    assert {
        (cell.identity.key.dimension_value, cell.components["sampling"][0].code)
        for cell in segmented
    } == {("north", None), ("south", None), ("tiny", "breakout.few_units")}
    segment_rows = result.readout(breakout)
    assert isinstance(segment_rows, BreakoutEstimates)
    assert any(row.stat_sig() for row in segment_rows if row.dimension_value == "north")
    monitoring_hashes = {cell.identity.hash() for cell in segmented}
    assert all(
        "decision.not_evaluated.monitoring_view" in verdict.reason_codes
        for verdict in reopened.decisions.cells
        if verdict.identity_hash in monitoring_hashes
    )
    assert (
        nw.from_native(reopened.to_frame(backend="pandas"))
        .group_by("scope_view")
        .agg(nw.len())
        .sort("scope_view")
        .to_dict(as_series=False)
    ) == {"scope_view": ["breakout", "run"], "len": [3, 2]}
    assert render(reopened, "brief") == render(result, "brief")
    assert [event.rule for event in restored_log.events] == ["bonferroni"]
    assert {
        None if reference.identity.scope is None else reference.identity.scope.view
        for event in restored_log.events
        for reference in event.references
    } == {"breakout"}
    assert replayed == (reopened.decisions,)
    assert_support(
        "selective_breakout_persistence",
        "combined_warehouse" if warehouse else "combined_parquet",
        reopened,
    )


def test_public_run_binds_design_level_encouragement_compliance_identity():
    from increment import Encouragement, ExclusionRestriction, UptakeSpec

    plan = AnalysisPlan(primary="value")
    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i}" for i in range(8)],
                "arm": ["control"] * 4 + ["treatment"] * 4,
                "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "clicked": [0, 0, 0, 0, 0, 1, 1, 1],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(
                justification="Test-only encouragement identity"
            ),
            one_sided=True,
        ),
        uptake="clicked",
        metrics={"value": "mean"},
        plan=plan,
        experiment_id="encouragement",
    )
    try:
        result = run(experiment, resolver, run_id="run-encouragement")
    finally:
        resolver.close()

    compliance = next(cell for cell in result.cells if cell.identity.key.metric == "uptake")
    assert compliance.identity.metric_hash
    assert compliance.identity.estimator_id == "randomized.unadjusted"
    assert compliance.identity.method_config_hash
    assert compliance.identity.method_instance_id == "uptake:decision:unadjusted"


def _late_witness(treatment_values=(5.9375, 3.0625)):
    """Four units, two per arm, one-sided full uptake; a decrease is the favorable direction."""
    from increment import Encouragement, ExclusionRestriction, UptakeSpec
    from increment.frame import MetricSpec

    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": ["c1", "c2", "t1", "t2"],
                "arm": ["control", "control", "treatment", "treatment"],
                "uptake": [0, 0, 1, 1],
                "value": [8.125, 7.875, *treatment_values],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[MetricSpec(name="value", type="mean", preferred_direction="decrease")],
        design=Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="uptake", window_days=1),
            exclusion_restriction=ExclusionRestriction(
                justification="Assignment affects the outcome only through uptake"
            ),
            one_sided=True,
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        uptake="uptake",
        plan=AnalysisPlan(primary="value"),
        experiment_id="encouragement-late",
    )
    try:
        result = run(experiment, resolver, run_id="run-late", estimands=("late",))
    finally:
        resolver.close()
    return experiment, result


def test_encouragement_program_gates_on_canonical_additive_late():
    """The program verdict gates on additive LATE; the relative presentation is auxiliary."""
    experiment, result = _late_witness()

    effects = {effect.value_scale: effect for effect in result.effects}
    # Control mean is 8, so the relative LATE is the additive LATE divided by 8.
    assert effects["absolute"].point == pytest.approx(-3.5)
    assert effects["relative"].point == pytest.approx(-3.5 / 8)

    assert result.decisions.program.status == "pass"
    restored = _decide_restored(experiment, result)
    assert restored.program.status == "pass"
    assert restored.program == result.decisions.program


def test_encouragement_program_still_blocks_a_non_rejected_additive_late():
    # Treatment mean 6 against control mean 8; treatment SE 1.4375 gives additive p about 0.166.
    experiment, result = _late_witness(treatment_values=(7.4375, 4.5625))

    assert result.decisions.program.status == "block"
    assert "decision.primary.not_rejected" in result.decisions.program.reason_codes
    restored = _decide_restored(experiment, result)
    assert restored.program == result.decisions.program


def test_encouragement_program_keeps_failed_integrity_blocking():
    from dataclasses import replace

    from increment.decide import decide
    from increment.store.types import pinned_run

    experiment, result = _late_witness()
    metadata = _integrity_metadata(result.run.metadata, "failed")
    decided = decide(pinned_run(replace(result.run, metadata=metadata)), experiment.registration)

    assert decided.program.status == "block"
    assert any(code.startswith("integrity.") for code in decided.program.reason_codes)


def test_unicode_daily_metadata_order_roundtrips_after_run():
    from dataclasses import replace

    from increment.result_envelope import AnalysisEnvelope

    rows = []
    for day in ("2025-01-01", "2025-01-02"):
        for arm, shift in (("control", 0.0), ("z", 1.0), ("é", 2.0)):
            for unit in range(8):
                rows.append(
                    {
                        "unit": f"{arm}-{day}-{unit}",
                        "arm": arm,
                        "day": day,
                        "exposed_on": "2025-01-01",
                        "value": float(unit) + shift,
                    }
                )
    experiment, resolver = from_frame(
        pd.DataFrame(rows),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        control="control",
        metrics={"value": "mean"},
        exposure_date="exposed_on",
    )
    scope = View(view="daily", grain="daily")
    requested = replace(
        experiment,
        views=(scope,),
        operations={scope.hash(): "run_daily"},
    )

    result = run(requested, resolver)
    restored = AnalysisEnvelope.from_payload(result.envelope.to_payload())

    assert {cell.identity.key.group_id for cell in restored.cells} == {"control", "z", "é"}


def _guarded_breakout_run():
    """A healthy segment A beside a one-unit segment T, a control with a negative mean (N), a
    segment with no variance in either arm (Z) and a null segment W, read as a BH breakout."""
    import warnings

    from increment.errors import IncrementWarning

    arms = {
        "A": {"control": (8.0, 12.0) * 50, "treatment": (9.0, 13.0) * 50},
        "T": {"control": (10.0,), "treatment": (12.0,)},
        "N": {"control": (-3.0, 1.0) * 50, "treatment": (-1.0, 3.0) * 50},
        "Z": {"control": (5.0,) * 4, "treatment": (5.0,) * 4},
        "W": {"control": (8.0, 12.0) * 50, "treatment": (8.0, 12.0) * 50},
    }
    frame = pd.DataFrame(
        [
            {"unit": f"{segment}-{arm}-{index}", "arm": arm, "segment": segment, "value": value}
            for segment, by_arm in arms.items()
            for arm, values in by_arm.items()
            for index, value in enumerate(values)
        ]
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
        breakouts=("segment",),
        plan=AnalysisPlan(primary="value"),
    )
    view = View(view="breakout", grain="total")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IncrementWarning)
            result = run(experiment.with_views(view), reader)
    finally:
        reader.close()
    return experiment, result, view


def _decide_restored(experiment, result, cells=None):
    """Decide *result*'s run again from its cells after a portable payload round trip."""
    from dataclasses import replace

    from increment.decide import decide
    from increment.result_envelope import AnalysisEnvelope
    from increment.store.types import pinned_run

    envelope = AnalysisEnvelope(result.cells if cells is None else cells, result.run.metadata)
    restored = AnalysisEnvelope.from_payload(envelope.to_payload())
    return decide(
        pinned_run(replace(result.run, cells=restored.cells, metadata=restored.metadata)),
        experiment.registration,
    )


def _bh_family(decisions):
    (family,) = [family for family in decisions.families if family.procedure == "bh"]
    return family


def test_restored_decisions_match_live_breakout_family():
    from dataclasses import replace

    experiment, result, view = _guarded_breakout_run()
    live = {row.dimension_value: row for row in result.readout(view)}
    segment_of = {cell.identity.hash(): cell.identity.key.dimension_value for cell in result.cells}

    family = _bh_family(result.decisions)
    members = {segment_of[member.identity_hash]: member for member in family.members}

    assert set(members) == {"A", "N", "W", "Z"}
    # BH over m = 4: A's p of about 4e-4 is below 0.10/4; N and Z enter as p = 1, W has p = 1.
    discoveries = [True, False, False, False]
    assert [members[segment].discovery for segment in ("A", "N", "W", "Z")] == discoveries
    assert all(member.discovery == live[segment].discovery for segment, member in members.items())
    assert "breakout.nonpositive_mean" in members["N"].reason_codes
    assert "estimation.engine.lift_guard" in members["Z"].reason_codes
    assert family.reason_codes == (
        "breakout.nonpositive_mean",
        "decision.not_evaluated.monitoring_view",
        "estimation.engine.lift_guard",
    )
    assert _bh_family(_decide_restored(experiment, result)) == family

    # A segment row whose relative interval has zero variance and no additive margin (a
    # clustered shape a dataframe breakout cannot read) has no p-value; the live family takes
    # it as p = 1, and so must the stored one.
    cells = []
    for cell in result.cells:
        if cell.identity.key.dimension_value == "W":
            payload = cast("dict[str, Any]", cell.row_payload)
            interval = ("lb", "ub", "level", "alpha", "open_side", "log_mean", "log_se")
            lift = {**payload["data"]["lift"], **dict.fromkeys(interval)}
            data = {
                **payload["data"],
                "lift": lift,
                "relative_unavailable_reason": "zero_relative_variance",
            }
            cell = replace(cell, row_payload={**payload, "data": data})
        cells.append(cell)
    zero = _bh_family(_decide_restored(experiment, result, tuple(cells)))
    zero_members = {segment_of[member.identity_hash]: member for member in zero.members}
    assert [zero_members[segment].discovery for segment in ("A", "N", "W", "Z")] == discoveries
    assert "evidence.p_value.unavailable" in zero_members["W"].reason_codes


def test_restored_family_with_genuinely_missing_evidence_is_not_evaluated():
    from dataclasses import replace

    from increment.decide import decide
    from increment.store.types import pinned_run

    experiment, result, _ = _guarded_breakout_run()
    code = "estimation.binomial.finite_sample_arm_ceiling_exceeded"
    cells = []
    for cell in result.cells:
        if cell.identity.key.dimension_value == "Z":
            payload = cast("dict[str, Any]", cell.row_payload)
            data = {
                **payload["data"],
                "excluded": "estimation_failed",
                "failure_code": code,
                "sampling_reason_code": code,
            }
            cell = replace(cell, row_payload={**payload, "data": data})
        cells.append(cell)

    live = decide(pinned_run(replace(result.run, cells=tuple(cells))), experiment.registration)
    restored = _decide_restored(experiment, result, tuple(cells))

    for family in (_bh_family(live), _bh_family(restored)):
        assert family.status == "not_evaluated"
        assert all(member.discovery is None for member in family.members)
        assert {"results.operation.unsupported", code} <= set(family.reason_codes)
    assert _bh_family(restored) == _bh_family(live)


def _primary_cell(result):
    return next(cell for cell in result.decisions.cells if cell.role == "primary")


def _disconnected_rays_result():
    import numpy as np

    from increment import InferenceSpec, Randomized

    # Control alternates -9 and 11 (sign unresolved) and treatment 29 and 31, 32 units per arm:
    # the rejection set is two disconnected rays, one on each side of ratio 1.
    units = 32
    arm = np.array(["control", "treatment"] * units)
    pair = np.arange(2 * units) // 2
    low = np.where(pair % 2 == 0, -9.0, 11.0)
    high = np.where(pair % 2 == 0, 29.0, 31.0)
    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i}" for i in range(2 * units)],
                "arm": arm,
                "exposed": np.arange(2 * units),
                "value": np.where(arm == "treatment", high, low),
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="value", type="mean", preferred_direction="increase")],
        plan=AnalysisPlan(
            primary="value",
            alternative="greater",
            inference=InferenceSpec(kind="asymptotic_mean"),
        ),
        experiment_id="seq",
        exposure_date="exposed",
    )
    try:
        return run(experiment, resolver, run_id="run-disconnected")
    finally:
        resolver.close()


def test_disconnected_rays_counterexample_is_favorable_through_the_public_run():
    result = _disconnected_rays_result()

    primary = _primary_cell(result)
    assert primary.status == "reject"
    assert primary.direction == "favorable"
    assert result.decisions.program.status == "pass"


def _disconnected_rays_guardrail_result():
    import numpy as np

    from increment import ExperimentMetric, InferenceSpec, Randomized

    # The primary moves cleanly; the guardrail's rejection set is the disconnected-rays pair of
    # the counterexample above, so its direction is not established.
    units = 32
    arm = np.array(["control", "treatment"] * units)
    pair = np.arange(2 * units) // 2
    rays = np.where(
        arm == "treatment",
        np.where(pair % 2 == 0, 29.0, 31.0),
        np.where(pair % 2 == 0, -9.0, 11.0),
    )
    primary = np.where(arm == "treatment", 2.0, 1.0) + np.random.default_rng(0).normal(
        0.0, 0.1, 2 * units
    )
    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i}" for i in range(2 * units)],
                "arm": arm,
                "exposed": np.arange(2 * units),
                "value": primary,
                "guard": rays,
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(name="value", type="mean", preferred_direction="increase"),
            MetricSpec(name="guard", type="mean", preferred_direction="increase"),
        ],
        plan=AnalysisPlan(
            primary="value",
            guardrails=[ExperimentMetric(metric="guard", margin=0.10)],
            alternative="greater",
            inference=InferenceSpec(kind="asymptotic_mean"),
        ),
        experiment_id="seq-guard",
        exposure_date="exposed",
    )
    try:
        return run(experiment, resolver, run_id="run-disconnected-guardrail")
    finally:
        resolver.close()


def test_disconnected_rays_guardrail_certifies_a_margin_shown_through_the_public_run():
    result = _disconnected_rays_guardrail_result()

    guardrail = next(cell for cell in result.decisions.cells if cell.role == "guardrail")
    assert guardrail.status == "reject"
    assert guardrail.direction == "favorable"
    assert result.decisions.program.status == "pass"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_adverse_negative_control_guardrail_does_not_certify_the_program():
    from increment import ExperimentMetric, Randomized

    # Control near -10 and treatment near -12: the ratio rises 20%, but the metric falls, so
    # the clustered guardrail rejects its margin on the adverse side.
    rows = [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "store": f"{arm}-s{i}",
            "value": (2.0 if arm == "treatment" else 1.0) + (i % 5) * 0.01,
            "guard": guard[i % 2],
        }
        for arm, guard in (("control", (-10.1, -9.9)), ("treatment", (-12.1, -11.9)))
        for i in range(40)
    ]
    experiment, reader = from_frame(
        pd.DataFrame(rows),
        shape="summary",
        unit="unit",
        group="arm",
        cluster="store",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(name="value", type="mean", preferred_direction="increase"),
            MetricSpec(name="guard", type="mean", preferred_direction="increase"),
        ],
        plan=AnalysisPlan(
            primary="value",
            guardrails=[ExperimentMetric(metric="guard", margin=0.05)],
            alternative="greater",
        ),
    )
    with reader:
        result = run(experiment, reader)

    guardrail = next(cell for cell in result.decisions.cells if cell.role == "guardrail")
    assert guardrail.status == "reject"
    assert guardrail.direction == "adverse"
    assert result.decisions.program.status == "block"
    assert "decision.guardrail.not_certified" in result.decisions.program.reason_codes


def _relative_guardrail_decisions(
    guard_control, guard_treatment, *, value_control=_LOWER, value_treatment=_HIGHER
):
    from increment import ExperimentMetric, Randomized

    plan = AnalysisPlan(
        primary="value",
        guardrails=[ExperimentMetric(metric="guard", margin=0.125)],
    )
    specs = [
        MetricSpec(name="value", type="mean", preferred_direction="increase"),
        MetricSpec(name="guard", type="mean", preferred_direction="increase"),
    ]
    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(8)],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": value_control + value_treatment,
            "guard": guard_control + guard_treatment,
        }
    )
    return run(
        *from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
                allocation_scheme="independent",
            ),
            metrics=specs,
            plan=plan,
            experiment_id="exp",
        )
    ).decisions


def test_relative_guardrail_with_a_nonpositive_control_mean_is_not_evaluated():
    decisions = _relative_guardrail_decisions([-1.0, 1.0, -1.0, 1.0], [-1.0, 1.0, -1.0, 1.0])
    guard = next(cell for cell in decisions.cells if cell.role == "guardrail")
    assert guard.status == "not_evaluated"
    assert "nonpositive_arm_mean" in guard.reason_codes
    assert decisions.program.status == "not_evaluated"
    assert "decision.guardrail.not_evaluated" in decisions.program.reason_codes


def test_relative_guardrail_with_a_positive_control_mean_keeps_its_decision():
    decisions = _relative_guardrail_decisions([7.0, 9.0, 7.0, 9.0], [6.0, 8.0, 6.0, 8.0])
    guard = next(cell for cell in decisions.cells if cell.role == "guardrail")
    assert guard.status == "retain"
    assert "decision.evidence.unavailable" not in guard.reason_codes
    assert decisions.program.status == "block"
