"""Typed warehouse declarations and binding for switchback experiments."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from increment.errors import CodedError, IncrementWarning
from increment.semantics.assignment import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.models import RelationLocator, SwitchbackDeclaration
from tests._switchback_lift_agreement import assert_lift_agrees
from tests.parity_harness.matrix_cases import (
    _CALENDAR,
    _THREE_ARM_SCHEDULES,
    _THREE_ARM_STORES,
    _switchback,
    _three_arm_calendar_declaration,
    _three_arm_declaration,
    _three_arm_rows,
)

pytestmark = pytest.mark.integration


def _assignment() -> SwitchbackAssignment:
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


def _definitions(
    *,
    switchback: dict[str, object] | None = None,
    metrics: list[dict[str, object]] | None = None,
    primary: str | Sequence[str | dict[str, Any]] | dict[str, Any] | None = None,
    allocation: dict[str, float] | None = None,
    fact_column: str | None = None,
) -> dict[str, object]:
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM absent_outcomes",
                "timestamp_column": "event_at",
                "entities": ["store_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {
                        "name": "purchase",
                        "column": "purchase" if fact_column is None else fact_column,
                    },
                    {"name": "session", "column": "session"},
                    {"name": "returns", "column": "returns"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": (
            metrics
            if metrics is not None
            else [
                {
                    "type": "mean",
                    "name": "orders",
                    "entity": "store_id",
                    "fact": "purchase",
                    "aggregation": "sum",
                }
            ]
        ),
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "store_id",
                "start": "2026-01-01",
                "end": "2026-01-07",
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5}
                if allocation is None
                else allocation,
                "plan": {"primary": primary or "orders"},
                "design": switchback or _switchback(),
            }
        ],
    }


def _load(path, con):
    from increment.builders import from_definitions

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncrementWarning)
        return from_definitions(path, con, experiment_name="exp")


def _bind(
    tmp_path,
    con,
    declaration: dict[str, object],
    *,
    metrics: list[dict[str, Any]] | None = None,
    primary: str | Sequence[str | dict[str, Any]] | dict[str, Any] | None = None,
    allocation: dict[str, float] | None = None,
    fact_column: str | None = None,
    omit_allocation: bool = False,
):
    import yaml

    definitions: dict[str, Any] = _definitions(
        switchback=declaration,
        metrics=metrics,
        primary=primary,
        allocation=allocation,
        fact_column=fact_column,
    )
    if omit_allocation:
        del definitions["experiments"][0]["allocation"]
    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    return _load(path, con)


def test_switchback_declaration_rejects_nonpositive_horizon():
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration(
            assignment=_assignment(),
            cycles=0,
            roster="warehouse.analytics.roster",
            schedule="warehouse.analytics.assignments",
            observations="warehouse.analytics.observations",
        )
    assert raised.value.code == "source.frame.switchback.observation_design"
    assert raised.value.context["field"] == "cycles"
    assert raised.value.context == {
        "field": "cycles",
        "reason": "supply a positive integer",
    }


def test_switchback_columns_reject_conflicting_role_aliases():
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(
            _switchback(
                columns={
                    "unit": "id",
                    "cycle": "cycle",
                    "period": "period",
                    "step": "step",
                    "group": "id",
                }
            )
        )
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "overlapping_roles"


def test_switchback_relation_locator_accepts_namespaced_string_and_mapping():
    declaration = SwitchbackDeclaration(
        assignment=_assignment(),
        cycles=2,
        roster="warehouse.analytics.roster",
        schedule={"schema": "analytics", "name": "assignments"},
        observations=RelationLocator(catalog="warehouse", schema="analytics", name="observations"),
    )
    assert declaration.roster == RelationLocator(
        catalog="warehouse", schema="analytics", name="roster"
    )
    assert declaration.schedule == RelationLocator(schema="analytics", name="assignments")
    assert "columns" not in declaration.model_dump()
    assert "complete_event_metrics" not in declaration.model_dump()


def test_shared_relation_resolver_handles_two_and_three_part_locators():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.two_part (value INTEGER)")
    con.raw_sql("INSERT INTO analytics.two_part VALUES (2)")
    con.raw_sql("ATTACH ':memory:' AS catalog")
    con.raw_sql("CREATE SCHEMA catalog.analytics")
    con.raw_sql("CREATE TABLE catalog.analytics.three_part (value INTEGER)")
    con.raw_sql("INSERT INTO catalog.analytics.three_part VALUES (3)")

    from increment.query._relation_resolver import resolve_relation_table

    two_part = resolve_relation_table(con, RelationLocator(schema="analytics", name="two_part"))
    three_part = resolve_relation_table(
        con,
        RelationLocator(catalog="catalog", schema="analytics", name="three_part"),
    )
    assert two_part.execute()["value"].to_list() == [2]
    assert three_part.execute()["value"].to_list() == [3]
    con.disconnect()


def test_invalid_schedule_roles_refuse_before_outcome_read(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = _switchback(
        columns={"unit": "id", "cycle": "cycle", "period": "period", "step": "step", "group": "id"}
    )
    with pytest.raises(CodedError) as raised:
        _bind(tmp_path, con, declaration)
    assert raised.value.code == "source.frame.switchback.columns"
    con.disconnect()


def test_complete_event_assertion_requires_declared_metric_before_outcome_read(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = _switchback(complete_event_metrics=["z_missing", "a_missing"])
    with pytest.raises(CodedError) as raised:
        _bind(tmp_path, con, declaration)
    assert raised.value.code == "source.frame.switchback.event_coverage"
    assert raised.value.context == {"metric": "a_missing", "reason": "zero_policy_not_declared"}
    con.disconnect()


def test_switchback_duplicate_complete_event_metrics_use_observation_design_code():
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration(
            assignment=_assignment(),
            cycles=2,
            roster="warehouse.analytics.roster",
            schedule="warehouse.analytics.assignments",
            observations="warehouse.analytics.observations",
            complete_event_metrics=("orders", "orders"),
        )
    assert raised.value.code == "source.frame.switchback.observation_design"
    assert raised.value.context["field"] == "complete_event_metrics"


def test_plan_decision_method_refuses_with_plan_code_before_outcome_read(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    definitions["experiments"][0]["plan"]["primary"] = {
        "metric": "orders",
        "decision_method": {"name": "unadjusted"},
    }
    path = tmp_path / "definitions.yaml"
    import yaml

    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    with pytest.raises(CodedError) as raised:
        _load(path, con)
    assert raised.value.code == "source.frame.switchback.plan"
    assert raised.value.context["reason"] == "unsupported_plan_override"
    assert raised.value.context["metric"] == "orders"
    assert raised.value.context["fields"] == ("decision_method",)
    con.disconnect()


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("trigger", "assignment", "source.frame.switchback.plan"),
        ("factors", [{"property": "region"}], "source.frame.switchback.plan"),
    ],
    ids=("trigger", "factors"),
)
def test_unsupported_switchback_options_refuse_on_load_before_outcome_read(
    tmp_path, field, value, code
):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    definitions["experiments"][0][field] = value
    path = tmp_path / "definitions.yaml"
    import yaml

    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")

    with pytest.raises(CodedError) as raised:
        _load(path, con)
    assert raised.value.code == code
    con.disconnect()


def test_pre_period_cuped_still_refuses_on_warehouse_switchback(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    _experiment_of(definitions)["n_pre_periods"] = 1
    path = tmp_path / "definitions.yaml"
    import yaml

    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    with pytest.raises(CodedError) as raised:
        _load(path, con)
    assert raised.value.code == "source.frame.switchback.plan"
    assert raised.value.context["reason"] == "unsupported_design_options"
    con.disconnect()


def _experiment_of(definitions: dict[str, Any]) -> dict[str, Any]:
    return definitions["experiments"][0]


def _contrast_reference(kind: str) -> Any:
    return lambda d: _experiment_of(d)["design"].update(
        contrast_references={"orders": {"kind": kind}}
    )


def _several_arm_fixed_count(kind: str) -> Any:
    def mutate(d: dict[str, Any]) -> None:
        experiment = _experiment_of(d)
        experiment["allocation"] = {"control": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        design = experiment["design"]
        design["assignment"]["sequence"] = {
            "scheme": "fixed_count",
            "treated_periods": {"B": 1, "C": 1},
            "independence_unit": "unit_cycle",
        }
        design["assignment"]["periods_per_cycle"] = 3
        design["contrast_references"] = {"orders": {"kind": kind}}

    return mutate


# One warehouse declaration per refusing interaction recorded in the parity matrix.
_INTERACTION_REQUESTS: dict[str, Any] = {
    "cuped_without_forecasts": lambda d: _experiment_of(d)["plan"].update(primary=_cuped_primary()),
    "clustering": lambda d: _experiment_of(d).update(cluster="randomization_id"),
    "sequential": lambda d: _experiment_of(d)["plan"].update(inference={"kind": "always_valid"}),
    "winsorization": lambda d: d["metrics"][0].update(winsorization={"upper_value": 10}),
    "breakouts": lambda d: _experiment_of(d).update(breakouts=[{"property": "region"}]),
    "multiplicity_policy": lambda d: _experiment_of(d)["plan"].update(q=0.05),
    "contrast_references": _contrast_reference("unit_cycle_residual_variance_v1"),
    "several_arms_one_treatment_order": lambda d: _experiment_of(d).update(
        allocation={"control": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    ),
    "several_arms_t_reference": _several_arm_fixed_count("unit_t_approximation"),
    "several_arms_variance_envelope": _several_arm_fixed_count("unit_cycle_residual_variance_v1"),
}


@pytest.mark.grid("each recorded refusal under integer and calendar placement")
@pytest.mark.parametrize("calendar", [False, True])
@pytest.mark.parametrize("interaction", sorted(_INTERACTION_REQUESTS))
def test_warehouse_switchback_method_interactions_refuse(tmp_path, interaction, calendar):
    import yaml

    from tests.parity_harness.matrix import WAREHOUSE_SWITCHBACK_INTERACTIONS

    refusing = {
        name
        for name, recorded in WAREHOUSE_SWITCHBACK_INTERACTIONS.items()
        if recorded.warehouse.code is not None
    }
    assert set(_INTERACTION_REQUESTS) == refusing
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions(switchback=_calendar_switchback() if calendar else None)
    _INTERACTION_REQUESTS[interaction](definitions)
    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    with pytest.raises(CodedError) as raised:
        _load(path, con)
    assert raised.value.code == WAREHOUSE_SWITCHBACK_INTERACTIONS[interaction].warehouse.code
    if raised.value.code == "source.switchback.contrast_reference":
        expected = {"metrics": ("orders",)}
        if interaction.startswith("several_arms"):
            expected["reason"] = "several_arms"
        assert raised.value.context == expected
    con.disconnect()


@pytest.mark.parametrize(
    ("requested", "context"),
    [
        (None, {"metrics": (), "field": "contrast_references"}),
        (["revenue", "orders", "revenue"], {"metrics": ("orders", "revenue")}),
    ],
)
def test_switchback_contrast_references_refusal_names_what_was_requested(requested, context):
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(_switchback(contrast_references=requested))
    assert raised.value.code == "source.switchback.contrast_reference"
    assert raised.value.context == context


def test_window_law_contrast_references_refuse_without_named_metrics():
    assignment = {
        "sequence": {"scheme": "bernoulli_window"},
        "window": {"washout_steps": 0, "observation_steps": 1},
    }
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(
            _switchback(assignment=assignment, contrast_references=None)
        )
    assert raised.value.code == "source.switchback.contrast_reference"
    assert raised.value.context == {"metrics": (), "reason": "window_law_reference"}


@pytest.mark.parametrize("kind", ["unit_t_approximation", "unit_cycle_residual_variance_v1"])
@pytest.mark.parametrize("arm_count", [1, 2, 3, 4])
def test_warehouse_references_refuse_every_arm_count(arm_count, kind):
    treated = {f"T{index}": 1 for index in range(arm_count)}
    assignment = {
        "sequence": {
            "scheme": "fixed_count",
            "treated_periods": treated,
            "independence_unit": "unit_cycle",
        },
        "window": {"washout_steps": 0, "observation_steps": 1},
        "periods_per_cycle": arm_count + 1,
    }
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(
            _switchback(
                assignment=assignment,
                contrast_references={"orders": {"kind": kind}},
            )
        )
    assert raised.value.code == "source.switchback.contrast_reference"
    reason = "several_arms" if arm_count > 1 else "order_without_envelope"
    assert raised.value.context == {"metrics": ("orders",), "reason": reason}


def test_shared_schedule_references_are_not_sent_to_the_frame_route():
    # The frame route admits an envelope only on an independent coin-flip order, so a shared
    # schedule must not be told to take the reference there.
    assignment = {
        "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
        "window": {"washout_steps": 0, "observation_steps": 1},
    }
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(
            _switchback(
                assignment=assignment,
                contrast_references={"orders": {"kind": "unit_cycle_residual_variance_v1"}},
            )
        )
    assert raised.value.code == "source.switchback.contrast_reference"
    assert raised.value.context == {"metrics": ("orders",), "reason": "order_without_envelope"}


def test_saved_warehouse_switchback_with_envelope_refuses_instead_of_t_interval(tmp_path):
    import json

    ibis = pytest.importorskip("ibis")
    from increment import Experiment, run
    from increment.kernel.resolver import runnable
    from tests.estimation.test_unit_cycle_envelope import envelope

    con = ibis.duckdb.connect()
    experiment, reader = _bind(tmp_path, con, _switchback())
    reference = envelope(p=0.5, cycles=2, metric="orders").model_dump(mode="json")
    saved = json.loads(experiment.to_json())
    context = saved["analysis_context"]["context"]
    context["contrast_references"]["orders"] = reference
    context["procedures"]["orders"]["reference"] = reference
    edited = Experiment.from_json(json.dumps(saved))
    try:
        preflight = runnable(edited, "orders")["switchback.contrast"].static_refusals
        with pytest.raises(CodedError) as raised:
            run(edited, reader)
        assert raised.value.code == "source.switchback.contrast_reference"
        assert raised.value.context == {"metrics": ("orders",)}
        assert [(r.code, r.context) for r in preflight] == [
            (raised.value.code, raised.value.context)
        ]
    finally:
        reader.close()
        con.disconnect()


def test_switchback_rejects_fact_missing_policy_before_any_read(tmp_path):
    import yaml

    definitions = _definitions()
    from typing import cast

    fact_sources = cast(list[dict[str, object]], definitions["fact_sources"])
    facts = cast(list[dict[str, object]], fact_sources[0]["facts"])
    facts[1]["missing"] = "zero"
    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        with pytest.raises(CodedError) as raised:
            _load(path, con)
        assert raised.value.code == "source.frame.switchback.metric"
        context = {key: value for key, value in raised.value.context.items() if key != "message"}
        assert context == {
            "metric": "orders",
            "fact": "purchase",
            "field": "missing",
            "policy": "zero",
            "reason": "ignored_metric_option",
        }
        assert not con.list_tables()
    finally:
        con.disconnect()


def test_window_days_metric_refuses_before_outcome_read(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    definitions["metrics"][0]["window_days"] = 7
    import yaml

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")

    with pytest.raises(CodedError) as raised:
        _load(path, con)
    assert raised.value.code == "source.frame.switchback.metric"


@pytest.mark.parametrize(
    ("part", "field", "value"),
    [
        ("numerator", "aggregation", "avg_event"),
        ("denominator", "filters", [{"property": "region", "op": "equals", "values": ["west"]}]),
    ],
    ids=("unsupported-aggregation", "measure-filters"),
)
def test_unsupported_measure_semantics_refuse_before_observation_read(tmp_path, part, field, value):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    definitions["metrics"][0] = {
        "type": "ratio",
        "name": "orders",
        "entity": "store_id",
        "numerator": {"fact": "purchase", "aggregation": "sum"},
        "denominator": {"fact": "session", "aggregation": "sum"},
    }
    definitions["metrics"][0][part][field] = value
    import yaml

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    try:
        with pytest.raises(CodedError) as raised:
            _load(path, con)
        assert raised.value.code == "source.frame.switchback.metric"
        assert raised.value.context["metric"] == "orders"
        assert raised.value.context["reason"] == "unsupported_measure"
        if part == "numerator":
            assert raised.value.context["route"] == "declare aggregation: sum"
    finally:
        con.disconnect()


def test_default_mean_aggregation_refusal_suggests_sum(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    del definitions["metrics"][0]["aggregation"]
    import yaml

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    try:
        with pytest.raises(CodedError) as raised:
            _load(path, con)
        assert raised.value.code == "source.frame.switchback.metric"
        assert raised.value.context["route"] == "declare aggregation: sum"
    finally:
        con.disconnect()


def test_switchback_design_records_cycles_and_complete_event_metrics(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = _switchback(complete_event_metrics=["orders"])
    experiment, reader = _bind(tmp_path, con, declaration)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other, other_reader = _bind(
        other_dir, con, _switchback(observations="analytics.other_outcomes")
    )
    try:
        payload = experiment.to_json()
        assert '"cycles":2' in payload
        assert '"complete_event_metrics":["orders"]' in payload
        assert "observation_design" in payload
        assert payload != other.to_json()
        assert experiment.source_refs[0].expected_digest != other.source_refs[0].expected_digest
    finally:
        other_reader.close()
        reader.close()
        con.disconnect()


def test_definitions_switchback_binds_contrast_source_without_parallel_source(
    tmp_path, monkeypatch
):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()

    import increment.query.native_source

    def fail_parallel_source(*args, **kwargs):
        raise AssertionError("parallel-arm source must not be constructed")

    monkeypatch.setattr(
        increment.query.native_source, "DefinitionsMomentSource", fail_parallel_source
    )
    experiment, reader = _bind(tmp_path, con, _switchback())
    try:
        assert experiment.source_refs[0].capabilities.kind == "switchback"
        assert experiment.source_refs[0].capabilities.operations == frozenset()
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.parametrize("several_arms", [False, True], ids=["two_arms", "several_arms"])
def test_warehouse_planning_baseline_refuses_without_reading(tmp_path, several_arms):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = (
        _multi_arm_warehouse_declaration(len(_THREE_ARM_PATTERN), _THREE_ARM_TREATED, 4)
        if several_arms
        else _switchback()
    )
    allocation = (
        {"control": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        if several_arms
        else {"control": 0.5, "treatment": 0.5}
    )
    experiment, reader = _bind(tmp_path, con, declaration, allocation=allocation)
    before = set(con.list_tables())
    try:
        from increment import workflows

        with pytest.raises(CodedError) as raised:
            workflows.planning_baseline(experiment, reader, "orders")
        assert raised.value.code == "evidence.operation_unavailable"
        assert "from_switchback_frame" in str(raised.value.context["route"])
        assert set(con.list_tables()) == before
    finally:
        reader.close()
        con.disconnect()


def test_unit_day_artifact_publish_refuses_switchback_with_route_to_from_definitions():
    from increment.query.artifact_publish import artifact_context
    from increment.semantics.models import Definitions

    definitions = Definitions.model_validate(_definitions())
    experiment = definitions.experiment("exp")
    assert experiment is not None
    with pytest.raises(CodedError) as raised:
        artifact_context(definitions, experiment, "error")
    assert raised.value.code == "source.frame.switchback.plan"
    assert raised.value.context["reason"] == "unit_day_artifact"
    assert raised.value.context["route"] == "from_definitions"


def test_run_refuses_switchback_missing_schedule_columns_after_capture(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    assignment = {
        "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
        "window": {"washout_steps": 0, "observation_steps": 1},
    }
    experiment, reader = _bind(tmp_path, con, _switchback(assignment=assignment))
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a')")
    con.raw_sql("CREATE TABLE analytics.assignments (unit VARCHAR, arm VARCHAR)")
    con.raw_sql("INSERT INTO analytics.assignments VALUES ('a', 'control')")
    con.raw_sql("CREATE TABLE analytics.absent_outcomes (unit VARCHAR, value BIGINT)")
    con.raw_sql("INSERT INTO analytics.absent_outcomes VALUES ('a', 1)")
    try:
        from increment import run
        from increment.workflows import assignment_diagnostic

        before_tables = set(con.list_tables())
        with pytest.raises(CodedError) as diagnostic_refusal:
            assignment_diagnostic(experiment, reader)
        assert diagnostic_refusal.value.code == "source.frame.switchback.columns"
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert raised.value.code == "source.frame.switchback.columns"
        assert {key: raised.value.context[key] for key in ("field", "missing", "reason")} == {
            "field": "schedule",
            "missing": ("cycle", "period", "group"),
            "reason": "missing_columns",
        }
        assert set(con.list_tables()) == before_tables
    finally:
        reader.close()
        con.disconnect()


def test_assignment_diagnostic_reads_schedule_before_any_contrast(tmp_path, monkeypatch):
    ibis = pytest.importorskip("ibis")
    from increment._evidence_types import AssignmentRequest
    from increment.readouts._evidence import load_assignment
    from increment.workflows import assignment_diagnostic

    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path,
        con,
        _switchback(
            columns={
                "unit": "unit",
                "cycle": "cycle",
                "period": "period",
                "step": "step",
                "group": "arm",
            }
        ),
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('a', 0, 0, 'control'), ('a', 0, 1, 'treatment'), "
        "('a', 1, 0, 'treatment'), ('a', 1, 1, 'control'), "
        "('b', 0, 0, 'control'), ('b', 0, 1, 'treatment'), "
        "('b', 1, 0, 'treatment'), ('b', 1, 1, 'control')"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    try:
        original_pin_sources = reader._source._session.pin_sources
        pin_calls = []

        def inspect_diagnostic_capture(queries, **kwargs):
            pin_calls.append(True)
            relations = kwargs["extra_relations"]
            assert set(relations) == {"switchback:roster", "switchback:schedule"}
            assert relations["switchback:roster"].columns == ("unit",)
            assert relations["switchback:schedule"].columns == (
                "unit",
                "cycle",
                "period",
                "arm",
            )
            return original_pin_sources(queries, **kwargs)

        monkeypatch.setattr(reader._source._session, "pin_sources", inspect_diagnostic_capture)
        before_tables = set(con.list_tables())
        with pytest.raises(CodedError) as refusal:
            load_assignment(
                reader._source,
                AssignmentRequest(experiment="exp", population="triggered"),
            )
        assert refusal.value.code == "evidence.assignment.selection_unavailable"
        assert pin_calls == []
        assert set(con.list_tables()) == before_tables
        assignment_evidence = load_assignment(
            reader._source, AssignmentRequest(experiment="exp", all_periods=True)
        )
        assert assignment_evidence.experiment == "exp"
        assert assignment_evidence.arm_counts
        initial = assignment_diagnostic(experiment, reader)
        assert initial.schedule_complete
        assert initial.n_units == 2
        assert initial.n_cycles == 4
        con.raw_sql(
            "UPDATE analytics.assignments SET arm = "
            "CASE WHEN period = 0 THEN 'control' ELSE 'treatment' END "
            "WHERE cycle = 1"
        )
        refreshed = assignment_diagnostic(experiment, reader)
        initial_ct_cycles = initial.ct_cycles
        assert initial_ct_cycles is not None
        assert refreshed.ct_cycles == initial_ct_cycles + 2
    finally:
        reader.close()
        con.disconnect()


def test_switchback_capture_pins_all_relations_across_connections(tmp_path):
    ibis = pytest.importorskip("ibis")
    from increment._evidence_scopes import _switchback_scope_source
    from increment._evidence_types import EvidenceScope

    database = str(tmp_path / "switchback.duckdb")
    spill_directory = str(tmp_path / "duckdb-spill")
    con = ibis.duckdb.connect(
        database, temp_directory=spill_directory, threads=1, memory_limit="1GB"
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql("CREATE TABLE analytics.assignments (unit VARCHAR, arm VARCHAR)")
    con.raw_sql("INSERT INTO analytics.assignments VALUES ('a', 'control'), ('b', 'treatment')")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes (unit VARCHAR, metric_a BIGINT, metric_b BIGINT)"
    )
    con.raw_sql("INSERT INTO analytics.absent_outcomes VALUES ('a', 10, 100), ('b', 20, 200)")
    experiment, reader = _bind(tmp_path, con, _switchback())
    source = reader._source
    other = ibis.duckdb.connect(
        database, temp_directory=spill_directory, threads=1, memory_limit="1GB"
    )
    scope = EvidenceScope(grain="total", snapshot=True)
    try:
        before_tables = set(con.list_tables())
        with _switchback_scope_source(source, scope) as captured:
            assert set(con.list_tables()) != before_tables
            relations = captured.resolve_relations()
            roster, schedule, observations = (
                relations.roster,
                relations.schedule,
                relations.observations,
            )
            assert con.to_pyarrow(roster).to_pylist() == [{"unit": "a"}, {"unit": "b"}]
            assert con.to_pyarrow(schedule).num_rows == 2
            before = con.to_pyarrow(observations).to_pylist()
            assert [row["metric_a"] for row in before] == [10, 20]
            assert [row["metric_b"] for row in before] == [100, 200]
            other.raw_sql(
                "UPDATE analytics.absent_outcomes "
                "SET metric_a = metric_a + 1, metric_b = metric_b + 10"
            )
            during = con.to_pyarrow(captured.resolve_relations().observations).to_pylist()
            assert [row["metric_a"] for row in during] == [10, 20]
            assert [row["metric_b"] for row in during] == [100, 200]
        after_normal_exit = set(con.list_tables())
        assert after_normal_exit == before_tables

        with pytest.raises(CodedError) as refusal:
            with _switchback_scope_source(source, scope) as captured:
                updated = con.to_pyarrow(captured.resolve_relations().observations).to_pylist()
                assert [row["metric_a"] for row in updated] == [11, 21]
                assert [row["metric_b"] for row in updated] == [110, 210]
                raise CodedError(
                    "invalid schedule",
                    code="source.frame.switchback.schedule",
                    context={"reason": "test"},
                )
        assert refusal.value.code == "source.frame.switchback.schedule"
        assert set(con.list_tables()) == after_normal_exit
    finally:
        other.disconnect()


def test_switchback_capture_projects_role_and_required_fact_columns(tmp_path):
    ibis = pytest.importorskip("ibis")
    from increment._evidence_scopes import _switchback_scope_source
    from increment._evidence_types import EvidenceScope

    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path,
        con,
        _switchback(
            columns={
                "unit": "unit",
                "cycle": "cycle",
                "period": "period",
                "step": "step",
                "group": "arm",
            }
        ),
        fact_column="purchase_amount",
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR, unrelated BIGINT)")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR, extra BIGINT)"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase_amount BIGINT, extra BIGINT)"
    )
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a', 9)")
    con.raw_sql("INSERT INTO analytics.assignments VALUES ('a', 0, 0, 'control', 9)")
    con.raw_sql("INSERT INTO analytics.absent_outcomes VALUES ('a', 0, 0, 0, 3, 9)")
    scope = EvidenceScope(
        grain="total", snapshot=True, metrics=tuple(reader._source.context.metrics)
    )
    try:
        with _switchback_scope_source(reader._source, scope) as captured:
            relations = captured.resolve_relations()
            roster, schedule, observations = (
                relations.roster,
                relations.schedule,
                relations.observations,
            )
            assert set(roster.columns) == {"unit"}
            assert set(schedule.columns) == {"unit", "cycle", "period", "arm"}
            assert set(observations.columns) == {
                "unit",
                "cycle",
                "period",
                "step",
                "purchase_amount",
            }
    finally:
        reader.close()
        con.disconnect()


def test_switchback_capture_refuses_missing_metric_fact_column(tmp_path):
    ibis = pytest.importorskip("ibis")
    from increment._evidence_scopes import _switchback_scope_source
    from increment._evidence_types import EvidenceScope

    con = ibis.duckdb.connect()
    _, reader = _bind(
        tmp_path,
        con,
        _switchback(
            columns={
                "unit": "unit",
                "cycle": "cycle",
                "period": "period",
                "step": "step",
                "group": "arm",
            }
        ),
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR)")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, extra BIGINT)"
    )
    scope = EvidenceScope(
        grain="total", snapshot=True, metrics=tuple(reader._source.context.metrics)
    )
    try:
        with pytest.raises(CodedError) as raised:
            with _switchback_scope_source(reader._source, scope):
                pytest.fail("capture should reject a missing metric fact")
        assert raised.value.code == "source.frame.switchback.columns"
        assert raised.value.context["field"] == "observations"
        assert raised.value.context["missing"] == ("purchase",)
        assert raised.value.context["reason"] == "missing_columns"
    finally:
        reader.close()
        con.disconnect()


def test_live_switchback_refuses_before_capture_with_preflight_context(tmp_path, monkeypatch):
    from dataclasses import replace

    ibis = pytest.importorskip("ibis")
    from increment import run
    from increment.kernel.resolver import runnable
    from increment.query.session import _raise as refuse_session

    assignment = {
        "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
        "window": {"washout_steps": 0, "observation_steps": 1},
    }
    con = ibis.duckdb.connect()
    experiment, reader = _bind(tmp_path, con, _switchback(assignment=assignment))
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a')")
    con.raw_sql("CREATE TABLE analytics.assignments (unit VARCHAR, arm VARCHAR)")
    con.raw_sql("INSERT INTO analytics.assignments VALUES ('a', 'control')")
    con.raw_sql("CREATE TABLE analytics.absent_outcomes (unit VARCHAR, value BIGINT)")
    con.raw_sql("INSERT INTO analytics.absent_outcomes VALUES ('a', 1)")
    source = reader._source
    temp_check = []

    def deny_temp_privilege():
        temp_check.append(True)
        refuse_session("query.session.snapshot.materialization_failed")

    monkeypatch.setattr(source._session, "_require_snapshot_temp_privilege", deny_temp_privilege)
    before_tables = set(con.list_tables())
    live_experiment = replace(
        experiment, request_options={**experiment.request_options, "coherence": "live"}
    )
    try:
        expected = runnable(live_experiment, "orders")["switchback.contrast"].static_refusals[0]
        with pytest.raises(CodedError) as raised:
            run(experiment, reader, coherence="live")
        assert raised.value.code == expected.code == "source.switchback.capture_required"
        assert raised.value.context == expected.context
        from increment._evidence_scopes import switchback_scope_provider
        from increment._evidence_types import EvidenceScope
        from increment.kernel.context import EvidenceExecutionContext

        live_snapshot = EvidenceExecutionContext(
            provider=switchback_scope_provider(source),
            scope=EvidenceScope(
                grain="total",
                population="assigned",
                metrics=source.context.metrics,
                snapshot=True,
            ),
            run_id="live-switchback-snapshot-test",
            coherence="live",
        )
        with pytest.raises(CodedError) as open_refusal:
            with live_snapshot.evidence_scope():
                pytest.fail("live coherence should refuse while opening the scope")
        assert open_refusal.value.code == expected.code
        assert open_refusal.value.context == expected.context
        recovery = str(expected.context["recovery"])
        assert "TEMP privilege" in recovery
        assert "from_switchback_frame" in recovery
        assert "consistent extract" in recovery
        from increment._evidence_scopes import validate_switchback_requests
        from increment._evidence_types import ContrastStatsRequest

        borrowed = EvidenceExecutionContext(
            provider=switchback_scope_provider(source),
            scope=EvidenceScope(
                grain="total",
                population="assigned",
                metrics=source.context.metrics,
                snapshot=False,
            ),
            run_id="live-switchback-test",
            coherence="live",
        )
        with pytest.raises(CodedError) as borrowed_refusal:
            validate_switchback_requests(
                source, (ContrastStatsRequest(source.context.metrics[0]),), borrowed
            )
        assert borrowed_refusal.value.code == expected.code
        assert borrowed_refusal.value.context == expected.context
        assert temp_check == []
        assert set(con.list_tables()) == before_tables
    finally:
        reader.close()
        con.disconnect()


def test_default_switchback_capture_reports_missing_temp_privilege(tmp_path, monkeypatch):
    ibis = pytest.importorskip("ibis")
    from increment import run
    from increment.query.session import _raise as refuse_session

    assignment = {
        "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
        "window": {"washout_steps": 0, "observation_steps": 1},
    }
    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path,
        con,
        _switchback(
            assignment=assignment,
            columns={
                "unit": "unit",
                "cycle": "cycle",
                "period": "period",
                "step": "step",
                "group": "arm",
            },
        ),
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (unit VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql("INSERT INTO analytics.assignments VALUES ('a', 0, 0, 'control')")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(unit VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    con.raw_sql("INSERT INTO analytics.absent_outcomes VALUES ('a', 0, 0, 0, 1)")
    source = reader._source

    def deny_temp_privilege():
        refuse_session("query.session.snapshot.materialization_failed")

    monkeypatch.setattr(source._session, "_require_snapshot_temp_privilege", deny_temp_privilege)
    before_tables = set(con.list_tables())
    try:
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert raised.value.code == "source.switchback.capture_required"
        assert raised.value.context["recovery"] == (
            "obtain TEMP privilege or use from_switchback_frame on a consistent extract"
        )
        assert set(con.list_tables()) == before_tables
        assert con.to_pyarrow(
            con.sql("SELECT purchase FROM analytics.absent_outcomes")
        ).to_pylist() == [{"purchase": 1}]
    finally:
        reader.close()
        con.disconnect()


def test_warehouse_switchback_run_uses_one_snapshot_for_all_metrics(  # noqa: PLR0915
    tmp_path, monkeypatch
):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, from_switchback_frame, run
    from increment.query.switchback_source import SwitchbackWarehouseSource
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    database = tmp_path / "switchback.duckdb"
    spill_directory = str(tmp_path / "duckdb-spill")
    con = ibis.duckdb.connect(
        str(database), temp_directory=spill_directory, threads=1, memory_limit="1GB"
    )
    writer = ibis.duckdb.connect(
        str(database), temp_directory=spill_directory, threads=1, memory_limit="1GB"
    )
    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    metrics = [
        {
            "type": "mean",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        {
            "type": "mean",
            "name": "sessions",
            "entity": "store_id",
            "fact": "session",
            "aggregation": "sum",
        },
    ]
    experiment, reader = _bind(
        tmp_path, con, declaration, metrics=metrics, primary=["orders", "sessions"]
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('a', 0, 0, 'control'), ('a', 0, 1, 'treatment'), "
        "('a', 1, 0, 'treatment'), ('a', 1, 1, 'control'), "
        "('b', 0, 0, 'control'), ('b', 0, 1, 'treatment'), "
        "('b', 1, 0, 'treatment'), ('b', 1, 1, 'control')"
    )
    records = [
        (store, cycle, period, 0, purchase, session)
        for store, cycle, period, purchase, session in (
            ("a", 0, 0, 1, 10),
            ("a", 0, 1, 5, 50),
            ("a", 1, 0, 9, 90),
            ("a", 1, 1, 2, 20),
            ("b", 0, 0, 3, 30),
            ("b", 0, 1, 7, 70),
            ("b", 1, 0, 8, 80),
            ("b", 1, 1, 4, 40),
        )
    ]
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT, session BIGINT)"
    )
    values = ", ".join(str(row) for row in records)
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {values}")

    def frame_run(rows):
        frame_experiment, frame_reader = from_switchback_frame(
            pl.DataFrame(
                [
                    {
                        "store": store,
                        "cycle": cycle,
                        "period": period,
                        "step": step,
                        "arm": ("control", "treatment")[period]
                        if cycle == 0
                        else ("treatment", "control")[period],
                        "purchase": purchase,
                        "session": session,
                    }
                    for store, cycle, period, step, purchase, session in rows
                ]
            ),
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(
                MetricSpec(name="orders", type="mean", value_column="purchase"),
                MetricSpec(name="sessions", type="mean", value_column="session"),
            ),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=SharedScheduleOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
        )

        return run(frame_experiment, frame_reader)

    def summary_points(result):
        summaries = [cell.summary for cell in result.cells]
        assert all(summary is not None for summary in summaries)
        return [summary.point for summary in summaries if summary is not None]

    try:
        expected_pre = frame_run(records)
        original = SwitchbackWarehouseSource.contrast_stats_for_relations
        original_prepare = SwitchbackWarehouseSource.prepare_schedule_for_relations
        original_validate = SwitchbackWarehouseSource.validate_observations_for_relations
        writes = 0
        validations = 0
        observation_validations = 0

        def count_schedule_validation(source, relations):
            nonlocal validations
            validations += 1
            return original_prepare(source, relations)

        def count_observation_validation(source, relations, prepared_schedule):
            nonlocal observation_validations
            observation_validations += 1
            return original_validate(source, relations, prepared_schedule)

        def update_after_first_metric(source, metric, prepared):
            nonlocal writes
            evidence = original(source, metric, prepared)
            writes += 1
            if writes == 1:
                writer.raw_sql("BEGIN TRANSACTION")
                writer.raw_sql(
                    "UPDATE analytics.absent_outcomes "
                    "SET purchase = purchase * 10, session = session * 10"
                )
                writer.raw_sql("COMMIT")
            return evidence

        monkeypatch.setattr(
            SwitchbackWarehouseSource,
            "prepare_schedule_for_relations",
            count_schedule_validation,
        )
        monkeypatch.setattr(
            SwitchbackWarehouseSource,
            "validate_observations_for_relations",
            count_observation_validation,
        )
        monkeypatch.setattr(
            SwitchbackWarehouseSource, "contrast_stats_for_relations", update_after_first_metric
        )
        result = run(experiment, reader)
        assert writes == 2
        assert validations == 1
        assert observation_validations == 1
        assert summary_points(result) == pytest.approx(summary_points(expected_pre))

        post_records = [
            (store, cycle, period, step, purchase * 10, session * 10)
            for store, cycle, period, step, purchase, session in records
        ]
        monkeypatch.setattr(SwitchbackWarehouseSource, "contrast_stats_for_relations", original)
        later_run = run(experiment, reader)
        expected_post = frame_run(post_records)
        assert observation_validations == 2
        assert summary_points(later_run) == pytest.approx(summary_points(expected_post))
    finally:
        reader.close()
        writer.disconnect()
        con.disconnect()


def test_empty_observations_are_zero_events_or_unavailable_by_completeness(tmp_path, monkeypatch):
    ibis = pytest.importorskip("ibis")
    from increment import run

    con = ibis.duckdb.connect()
    declaration = _switchback(
        complete_event_metrics=["orders"],
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    metrics = [
        {
            "type": "mean",
            "name": name,
            "entity": "store_id",
            "fact": fact,
            "aggregation": "sum",
        }
        for name, fact in (("orders", "purchase"), ("sessions", "session"))
    ]
    experiment, reader = _bind(
        tmp_path, con, declaration, metrics=metrics, primary=["orders", "sessions"]
    )
    schedule_rows = [
        (
            store,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for store in ("a", "b")
        for cycle in range(2)
        for period in range(2)
    ]
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        + ", ".join(
            f"('{store}', {cycle}, {period}, '{arm}')"
            for store, cycle, period, arm in schedule_rows
        )
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT, session BIGINT)"
    )
    original_execute = con.execute

    def materialize_empty_sum_as_nan(expression, /, **kwargs):
        result = original_execute(expression, **kwargs)
        sql = con.compile(expression).upper()
        if "SUM(" in sql and all(
            column in result.columns
            for column in ("__cycle_nulls__", "__period_nulls__", "__step_nulls__")
        ):
            for column in ("__cycle_nulls__", "__period_nulls__", "__step_nulls__"):
                result.loc[0, column] = float("nan")
        return result

    monkeypatch.setattr(con, "execute", materialize_empty_sum_as_nan)
    try:
        result = run(experiment, reader)
        cells = {cell.identity.key.metric: cell for cell in result.cells}
        complete_event = cells["orders"]
        assert complete_event.summary is not None
        assert complete_event.summary.point == 0
        unobserved = cells["sessions"]
        assert unobserved.summary is not None
        assert unobserved.summary.point is None
        assert unobserved.summary.reason == "unobserved_response"
        status, _ = unobserved.components["sampling"]
        assert status.code == "source.frame.switchback.response_unobserved"
    finally:
        reader.close()
        con.disconnect()


def test_warehouse_switchback_borrowed_captured_scope_stays_captured_on_live_request(tmp_path):
    ibis = pytest.importorskip("ibis")

    from increment import run
    from increment._evidence_scopes import switchback_scope_provider
    from increment._evidence_types import EvidenceScope
    from increment.kernel.context import EvidenceExecutionContext

    con = ibis.duckdb.connect(str(tmp_path / "borrowed-switchback.duckdb"))
    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    experiment, reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('a', 0, 0, 'control'), ('a', 0, 1, 'treatment'), "
        "('a', 1, 0, 'treatment'), ('a', 1, 1, 'control'), "
        "('b', 0, 0, 'control'), ('b', 0, 1, 'treatment'), "
        "('b', 1, 0, 'treatment'), ('b', 1, 1, 'control')"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES "
        "('a', 0, 0, 0, 1), ('a', 0, 1, 0, 5), "
        "('a', 1, 0, 0, 9), ('a', 1, 1, 0, 2), "
        "('b', 0, 0, 0, 3), ('b', 0, 1, 0, 7), "
        "('b', 1, 0, 0, 8), ('b', 1, 1, 0, 4)"
    )
    context = EvidenceExecutionContext(
        provider=switchback_scope_provider(reader._source),
        scope=EvidenceScope(
            grain="total",
            population="assigned",
            metrics=reader._source.context.metrics,
            snapshot=True,
        ),
        run_id="warehouse-captured-borrowed",
        coherence="captured",
        shared_capture=True,
    )
    try:
        with context.evidence_scope():
            result = run(experiment, reader, execution_context=context, coherence="live")
        assert result.metadata is not None
        assert result.metadata.coherence == "captured"
        assert result.metadata.captures
        assert all(capture.coherence == "captured" for capture in result.metadata.captures)
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.parametrize("discard", ["washout", "carryover"])
def test_warehouse_switchback_validates_and_excludes_discarded_steps(tmp_path, discard):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    washout, observation, carryover = (1, 2, 0) if discard == "washout" else (0, 3, 1)
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(
            washout_steps=washout,
            observation_steps=observation,
            carryover_order=carryover,
        ),
    )
    assignments = [
        (
            unit,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for unit in ("a", "b")
        for cycle in range(2)
        for period in range(2)
    ]
    records = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": step,
            "arm": arm,
            "purchase": 1000 + unit_index + cycle + 200 * (arm == "treatment") + period
            if step == 0
            else 10 + unit_index + cycle + 20 * (arm == "treatment"),
        }
        for unit_index, unit in enumerate(("a", "b"))
        for cycle in range(2)
        for period in range(2)
        for step in range(3)
        for _, _, _, arm in (next(row for row in assignments if row[:3] == (unit, cycle, period)),)
    ]
    missing_assignments = [row for row in assignments if row[:3] != ("a", 0, 0)]

    def frame_run(observations, schedule_rows):
        frame_experiment, frame_reader = from_switchback_frame(
            pl.DataFrame(observations),
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", type="mean", value_column="purchase"),),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=assignment,
            schedule=SwitchbackObservationSchedule(
                assignments=pl.DataFrame(
                    [
                        {"store": unit, "cycle": cycle, "period": period, "arm": arm}
                        for unit, cycle, period, arm in schedule_rows
                    ]
                ),
                units=("a", "b"),
                cycles=2,
            ),
        )
        try:
            return run(frame_experiment, frame_reader)
        finally:
            frame_reader.close()

    database = tmp_path / f"discard-{discard}.duckdb"
    con = ibis.duckdb.connect(str(database))
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {
                "washout_steps": washout,
                "observation_steps": observation,
                "carryover_order": carryover,
            },
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    experiment, reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(str(row) for row in assignments)
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    outcome_values = ", ".join(
        str((row["store"], row["cycle"], row["period"], row["step"], row["purchase"]))
        for row in records
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {outcome_values}")

    def points(result):
        summary = result.cells[0].summary
        assert summary is not None
        return summary.point

    try:
        expected_pre = frame_run(records, assignments)
        warehouse_pre = run(experiment, reader)
        post_records = [
            {
                **row,
                "purchase": int(row["purchase"]) + 10_000
                if row["step"] == 0 and row["arm"] == "treatment"
                else row["purchase"],
            }
            for row in records
        ]
        expected_post = frame_run(post_records, assignments)
        con.raw_sql("BEGIN TRANSACTION")
        con.raw_sql(
            "UPDATE analytics.absent_outcomes "
            "SET purchase = purchase + 10000 "
            "WHERE step = 0 AND ((cycle = 0 AND period = 1) OR (cycle = 1 AND period = 0))"
        )
        con.raw_sql("COMMIT")
        warehouse_post = run(experiment, reader)
        assert points(warehouse_pre) == pytest.approx(points(expected_pre))
        assert points(warehouse_post) == pytest.approx(points(expected_post))
        assert points(warehouse_post) == pytest.approx(points(warehouse_pre))

        with pytest.raises(CodedError) as frame_refusal:
            frame_run(records, missing_assignments)
        con.raw_sql(
            "DELETE FROM analytics.assignments WHERE store = 'a' AND cycle = 0 AND period = 0"
        )
        with pytest.raises(CodedError) as warehouse_refusal:
            run(experiment, reader)
        assert frame_refusal.value.code == "source.frame.switchback.assignment_unrecorded"
        assert warehouse_refusal.value.code == frame_refusal.value.code
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    "case", ["integer_precision", "bigint_wide_sum", "float_overflow", "hugeint_sum_overflow"]
)
def test_warehouse_switchback_preserves_integer_precision_and_refuses_overflow(  # noqa: PLR0915
    tmp_path, case, monkeypatch
):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, from_switchback_frame, run
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    assignments = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "arm": ("control", "treatment")[period]
            if cycle == 0
            else ("treatment", "control")[period],
        }
        for unit in ("a", "b")
        for cycle in range(2)
        for period in range(2)
    ]
    records = []
    for assignment in assignments:
        for step in range(2):
            if case == "integer_precision":
                value = 2**53 if step == 0 else (1 if assignment["arm"] == "control" else 2)
            elif case == "bigint_wide_sum":
                value = 2**62
            elif case == "hugeint_sum_overflow":
                value = 2**126
            else:
                value = 1e308
            records.append({**assignment, "step": step, "purchase": value})
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=2),
    )

    def frame_run():
        frame_experiment, frame_reader = from_switchback_frame(
            pl.DataFrame(records),
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", type="mean", value_column="purchase"),),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=assignment,
        )
        try:
            return run(frame_experiment, frame_reader)
        finally:
            frame_reader.close()

    con = ibis.duckdb.connect(str(tmp_path / f"{case}.duckdb"))
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 2},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    experiment, reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        str((row["store"], row["cycle"], row["period"], row["arm"])) for row in assignments
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    value_type = (
        "DOUBLE"
        if case == "float_overflow"
        else "HUGEINT"
        if case == "hugeint_sum_overflow"
        else "BIGINT"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        f"(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase {value_type})"
    )
    outcome_values = ", ".join(
        str((row["store"], row["cycle"], row["period"], row["step"], row["purchase"]))
        for row in records
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {outcome_values}")

    def close_readers():
        reader.close()
        con.disconnect()

    try:
        if case == "bigint_wide_sum":
            actual_type, actual_total = con.raw_sql(
                "SELECT typeof(sum(purchase)), sum(purchase) "
                "FROM analytics.absent_outcomes "
                "WHERE store = 'a' AND cycle = 0 AND period = 0"
            ).fetchone()
            assert actual_type == "HUGEINT"
            assert actual_total == 2**63

        if case == "float_overflow":
            from increment.query.session import WarehouseSession

            pin_calls = 0
            original_pin = WarehouseSession.pin_sources

            def count_pins(session, *args, **kwargs):
                nonlocal pin_calls
                pin_calls += 1
                return original_pin(session, *args, **kwargs)

            monkeypatch.setattr(WarehouseSession, "pin_sources", count_pins)
            with pytest.raises(CodedError) as frame_refusal:
                frame_run()
            with pytest.raises(CodedError) as warehouse_refusal:
                run(experiment, reader)
            assert pin_calls == 0
            assert frame_refusal.value.code == "source.frame.switchback.numeric"
            assert frame_refusal.value.context["reason"] == "aggregated_outcome_overflow"
            assert warehouse_refusal.value.code == "source.switchback.float_fact"
            assert warehouse_refusal.value.context == {"fact": "purchase", "dtype": "float64"}
        elif case == "hugeint_sum_overflow":
            with pytest.raises(CodedError) as warehouse_refusal:
                run(experiment, reader)
            assert warehouse_refusal.value.code == "source.frame.switchback.numeric"
            assert warehouse_refusal.value.context["reason"] == "aggregated_outcome_overflow"
            assert (
                warehouse_refusal.value.context["unit"],
                warehouse_refusal.value.context["cycle"],
                warehouse_refusal.value.context["period"],
            ) == ("a", 0, 0)
        else:
            frame_result = frame_run()
            warehouse_result = run(experiment, reader)
            frame_summary = frame_result.cells[0].summary
            warehouse_summary = warehouse_result.cells[0].summary
            assert frame_summary is not None and warehouse_summary is not None
            assert warehouse_summary.point == pytest.approx(frame_summary.point)
            if case == "integer_precision":
                assert warehouse_summary.point == 1.0
    finally:
        close_readers()


@pytest.mark.parametrize(
    "sequence_name",
    ["independent", "shared"],
)
def test_frame_large_finite_float_totals_preserve_schedule_results(sequence_name):
    import polars as pl

    from increment import MetricSpec, from_switchback_frame, run
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    sequence = (
        IndependentBernoulliOrder(probability_ct=0.5)
        if sequence_name == "independent"
        else SharedScheduleOrder(probability_ct=0.5)
    )
    records = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": step,
            "arm": ("control", "treatment")[period]
            if cycle == 0
            else ("treatment", "control")[period],
            "purchase": 1e39 * (1 + period + cycle + (unit == "b") + (unit == "c")),
        }
        for unit in ("a", "b", "c")
        for cycle in range(2)
        for period in range(2)
        for step in range(1)
    ]
    experiment, reader = from_switchback_frame(
        pl.DataFrame(records),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=sequence,
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    )
    try:
        summary = run(experiment, reader).cells[0].summary
        assert summary is not None
        # Twelve cells at <=4e39 plus final rounding: 13 * eps * 4e39 < 1.2e25.
        assert summary.point == pytest.approx(0.0, abs=1.2e25)
    finally:
        reader.close()


def test_warehouse_switchback_runs_from_pinned_period_observations(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    experiment, reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('a', 0, 0, 'control'), ('a', 0, 1, 'treatment'), "
        "('a', 1, 0, 'treatment'), ('a', 1, 1, 'control'), "
        "('b', 0, 0, 'control'), ('b', 0, 1, 'treatment'), "
        "('b', 1, 0, 'treatment'), ('b', 1, 1, 'control')"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes (store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES "
        "('a', 0, 0, 0, 0), ('a', 0, 1, 0, 4), ('a', 1, 0, 0, 10), ('a', 1, 1, 0, 2), "
        "('b', 0, 0, 0, 0), ('b', 0, 1, 0, 6), ('b', 1, 0, 0, 8), ('b', 1, 1, 0, 0)"
    )
    try:
        import polars as pl

        from increment import run
        from increment.kernel.resolver import runnable

        assert not runnable(experiment, "orders")["switchback.contrast"].static_refusals
        result = run(experiment, reader)

        from increment import MetricSpec, from_switchback_frame
        from increment.semantics.assignment import (
            SharedScheduleOrder,
            SwitchbackAssignment,
            SwitchbackWindow,
        )
        from increment.semantics.design import Randomized

        frame_rows = [
            {
                "store": store,
                "cycle": cycle,
                "period": period,
                "step": 0,
                "arm": ("control", "treatment")[period]
                if cycle == 0
                else ("treatment", "control")[period],
                "purchase": (
                    ((4 if store == "a" else 6) if cycle == 0 else (10 if store == "a" else 8))
                    if (
                        ("control", "treatment")[period]
                        if cycle == 0
                        else ("treatment", "control")[period]
                    )
                    == "treatment"
                    else ((2 if store == "a" else 0) if cycle == 1 else 0)
                ),
            }
            for store in ("a", "b")
            for cycle in range(2)
            for period in range(2)
        ]
        frame_experiment, frame_reader = from_switchback_frame(
            pl.DataFrame(frame_rows),
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", type="mean", value_column="purchase"),),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=SharedScheduleOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
        )
        frame_result = run(frame_experiment, frame_reader)
        frame_cell = frame_result.cells[0]
        warehouse_cell = result.cells[0]
        frame_summary = frame_cell.summary
        result_summary = warehouse_cell.summary
        assert frame_summary is not None and result_summary is not None
        assert result_summary.point == pytest.approx(frame_summary.point)
        assert result_summary.lower == pytest.approx(frame_summary.lower)
        assert result_summary.upper == pytest.approx(frame_summary.upper)
        frame_stats = frame_result.readout()[0]
        warehouse_stats = result.readout()[0]
        for attribute in (
            "estimate",
            "standard_error",
            "alternative",
            "preferred_direction",
            "residual_side",
            "inference",
            "n_units",
            "n_cycles",
            "n_blocks",
            "ct_cycles",
            "tc_cycles",
        ):
            assert getattr(warehouse_stats, attribute) == getattr(frame_stats, attribute)
        assert result_summary.point == pytest.approx(6.5)
    finally:
        reader.close()
        con.disconnect()


_PARITY_DECLARED_SEQUENCE = {
    "independent": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
    "shared": {"scheme": "shared_schedule", "probability_ct": 0.5},
    "fixed_count": {
        "scheme": "fixed_count",
        "treated_periods": 1,
        "independence_unit": "shared_block",
    },
    "fixed_count_unit_cycle": {
        "scheme": "fixed_count",
        "treated_periods": 1,
        "independence_unit": "unit_cycle",
    },
    "fixed_count_decimal": {
        "scheme": "fixed_count",
        "treated_periods": 1,
        "independence_unit": "shared_block",
    },
}


def _parity_treated_period(scheme: str, unit_index: int, cycle: int) -> int | None:
    if scheme == "fixed_count_unit_cycle":
        return (cycle + unit_index) % 3
    if scheme == "shared":
        return (1, 0, 1)[cycle]
    if scheme in {"fixed_count", "fixed_count_decimal"}:
        return cycle
    return None


@pytest.mark.parametrize(
    "scheme",
    ("independent", "shared", "fixed_count", "fixed_count_unit_cycle", "fixed_count_decimal"),
)
def test_warehouse_switchback_parity_for_independent_and_fixed_count(  # noqa: PLR0915
    tmp_path, scheme
):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, from_switchback_frame, run
    from increment.estimation.contrast_results import ContrastResult
    from increment.semantics.assignment import (
        FixedCountOrder,
        IndependentBernoulliOrder,
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    units = ("a", "b", "c")
    cycles = range(3)
    if scheme == "fixed_count_unit_cycle":
        units = ("a", "b", "c", "d")
    if scheme == "independent":
        periods = range(2)
        orders = {
            "a": ("CT", "TC", "CT"),
            "b": ("TC", "CT", "TC"),
            "c": ("CT", "CT", "TC"),
        }
        assignment = SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        )
        periods_per_cycle = 2
        allocation = {"control": 0.5, "treatment": 0.5}
    elif scheme == "shared":
        periods = range(2)
        orders = {}
        assignment = SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        )
        periods_per_cycle = 2
        allocation = {"control": 0.5, "treatment": 0.5}
    else:
        periods = range(3)
        orders = {}
        assignment = SwitchbackAssignment(
            periods_per_cycle=3,
            sequence=FixedCountOrder(
                treated_periods=1,
                independence_unit=(
                    "unit_cycle" if scheme == "fixed_count_unit_cycle" else "shared_block"
                ),
            ),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        )
        periods_per_cycle = 3
        allocation = {"control": 2 / 3, "treatment": 1 / 3}
    assignments = []
    rows: list[dict[str, object]] = []
    for unit_index, unit in enumerate(units):
        for cycle in cycles:
            treated_period = _parity_treated_period(scheme, unit_index, cycle)
            if scheme == "independent":
                treated_period = orders[unit][cycle].index("T")
            for period in periods:
                arm = "treatment" if period == treated_period else "control"
                assignments.append({"store": unit, "cycle": cycle, "period": period, "arm": arm})
                rows.append(
                    {
                        "store": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "arm": arm,
                        "purchase": (
                            10
                            + (len(assignments) - 1) * 4
                            + cycle * 3
                            + period
                            + (2 + len(assignments) - 1) * (arm == "treatment")
                            if scheme == "fixed_count_unit_cycle"
                            else 10
                            + unit_index * 4
                            + cycle
                            + (2 + unit_index + cycle) * (arm == "treatment")
                        ),
                    }
                )
    if scheme == "fixed_count_decimal":
        from decimal import Decimal

        for row in rows:
            row["purchase"] = Decimal(str(row["purchase"]))
    declaration = _switchback(
        cycles=3,
        assignment={
            "periods_per_cycle": periods_per_cycle,
            "sequence": _PARITY_DECLARED_SEQUENCE[scheme],
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    con = ibis.duckdb.connect()
    experiment, reader = _bind(tmp_path, con, declaration, allocation=allocation)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES " + ", ".join(f"('{unit}')" for unit in units))
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, '{row['arm']}')"
        for row in assignments
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    observations = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, 0, {row['purchase']})" for row in rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observations}")
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", type="mean", value_column="purchase"),),
        identification=Randomized(control_group="control", allocation=allocation),
        assignment=assignment,
        contrast_references=(
            {"orders": UnitCycleTApproximation()} if scheme == "independent" else None
        ),
    )
    try:
        warehouse_result = run(experiment, reader)
        frame_result = run(frame_experiment, frame_reader)
        warehouse_cell, frame_cell = warehouse_result.cells[0], frame_result.cells[0]
        assert warehouse_cell.summary is not None and frame_cell.summary is not None
        for attribute in ("point", "lower", "upper"):
            assert getattr(warehouse_cell.summary, attribute) == pytest.approx(
                getattr(frame_cell.summary, attribute)
            )
        warehouse_stats = warehouse_result.readout()[0]
        frame_stats = frame_result.readout()[0]
        assert isinstance(warehouse_stats, ContrastResult)
        assert isinstance(frame_stats, ContrastResult)
        for attribute in (
            "estimate",
            "standard_error",
            "alternative",
            "preferred_direction",
            "residual_side",
            "inference",
            "n_units",
            "n_cycles",
            "n_blocks",
            "ct_cycles",
            "tc_cycles",
        ):
            assert getattr(warehouse_stats, attribute) == getattr(frame_stats, attribute)
        assert warehouse_stats.mean_control == frame_stats.mean_control
        assert warehouse_stats.lift is not None and frame_stats.lift is not None
        assert_lift_agrees(warehouse_stats, frame_stats)
        assert warehouse_stats.n_units == len(units)
        if scheme == "independent":
            assert warehouse_stats.n_cycles == 9
            assert warehouse_stats.n_blocks is None
        elif scheme == "fixed_count_unit_cycle":
            assert warehouse_stats.n_cycles == 12
            assert warehouse_stats.n_blocks is None
            assert warehouse_cell.summary.point == pytest.approx(19.5)
        else:
            assert warehouse_stats.n_blocks == 3
    finally:
        frame_reader.close()
        reader.close()
        con.disconnect()


def test_missing_response_is_metric_local_against_frame_route(  # noqa: PLR0915
    tmp_path,
):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import (
        MetricSpec,
        SwitchbackObservationSchedule,
        from_switchback_frame,
        run,
    )
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    metric_definitions = [
        {
            "type": "mean",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        {
            "type": "mean",
            "name": "sessions",
            "entity": "store_id",
            "fact": "session",
            "aggregation": "sum",
        },
        {
            "type": "mean",
            "name": "returns",
            "entity": "store_id",
            "fact": "returns",
            "aggregation": "sum",
        },
        {
            "type": "ratio",
            "name": "ratio_orders",
            "entity": "store_id",
            "numerator": {"fact": "purchase", "aggregation": "sum"},
            "denominator": {"fact": "session", "aggregation": "sum"},
        },
    ]
    rows = [
        {
            "store": store,
            "cycle": cycle,
            "period": period,
            "step": step,
            "arm": ("control", "treatment")[period]
            if cycle == 0
            else ("treatment", "control")[period],
            "purchase": (None if (store, cycle, period) == ("a", 0, 1) else 1 + period + cycle),
            "session": 5 + period + cycle,
            "returns": None,
        }
        for store in ("a", "b")
        for cycle in range(2)
        for period in range(2)
        for step in range(2)
    ]
    observed_rows = [
        row for row in rows if (row["store"], row["cycle"], row["period"]) != ("a", 0, 0)
    ]
    duplicate_null = next(
        row
        for row in observed_rows
        if (row["store"], row["cycle"], row["period"], row["step"]) == ("a", 0, 1, 0)
    )
    warehouse_rows = [*observed_rows, {**duplicate_null, "session": 0}]
    declaration = _switchback(
        complete_event_metrics=["sessions"],
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 2},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=metric_definitions,
        primary=["orders", "sessions", "returns", "ratio_orders"],
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_rows = {(row["store"], row["cycle"], row["period"], row["arm"]) for row in rows}
    assignment_values = ", ".join(
        f"('{store}', {cycle}, {period}, '{arm}')" for store, cycle, period, arm in assignment_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT, session BIGINT, returns BIGINT)"
    )
    observation_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, {row['step']}, "
        f"{'NULL' if row['purchase'] is None else row['purchase']}, "
        f"{row['session']}, NULL)"
        for row in warehouse_rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    con.raw_sql(
        "CREATE TABLE analytics.null_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT, session BIGINT, returns BIGINT)"
    )
    null_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, {row['step']}, "
        f"{'NULL' if row['purchase'] is None else row['purchase']}, {row['session']}, NULL)"
        for row in rows
    )
    con.raw_sql(f"INSERT INTO analytics.null_outcomes VALUES {null_values}")
    null_dir = tmp_path / "null"
    null_dir.mkdir()
    null_declaration = {
        **declaration,
        "observations": "analytics.null_outcomes",
        "complete_event_metrics": ["returns"],
    }
    null_experiment, null_reader = _bind(
        null_dir,
        con,
        null_declaration,
        metrics=metric_definitions,
        primary=["orders", "sessions", "returns"],
    )
    schedule = SwitchbackObservationSchedule(
        assignments=pl.DataFrame(rows).unique(subset=["store", "cycle", "period"]),
        units=("a", "b"),
        cycles=2,
        complete_event_metrics=("sessions",),
    )
    frame_metrics = (
        MetricSpec(name="orders", value_column="purchase"),
        MetricSpec(name="sessions", value_column="session", missing="zero"),
        MetricSpec(name="returns", value_column="returns"),
        MetricSpec(
            name="ratio_orders",
            type="ratio",
            numerator="purchase",
            denominator="session",
        ),
    )
    frame_assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=2),
    )
    identification = Randomized(
        control_group="control", allocation={"control": 0.5, "treatment": 0.5}
    )

    def build_frame(values):
        return from_switchback_frame(
            pl.DataFrame(values).to_arrow(),
            schedule=schedule,
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=frame_metrics,
            identification=identification,
            assignment=frame_assignment,
        )

    frame_experiment, frame_reader = build_frame(observed_rows)
    zero_rows = [
        {**row, "session": 0} if (row["store"], row["cycle"], row["period"]) == ("a", 0, 0) else row
        for row in rows
    ]
    frame_zero_experiment, frame_zero_reader = build_frame(zero_rows)
    try:
        warehouse_result = run(experiment, reader)
        frame_result = run(frame_experiment, frame_reader)
        frame_zero_result = run(frame_zero_experiment, frame_zero_reader)
        warehouse_cells = {cell.identity.key.metric: cell for cell in warehouse_result.cells}
        frame_cells = {cell.identity.key.metric: cell for cell in frame_result.cells}
        warehouse_status, _ = warehouse_cells["orders"].components["sampling"]
        frame_status, _ = frame_cells["orders"].components["sampling"]
        assert warehouse_status.code == frame_status.code
        assert warehouse_status.code == "source.frame.switchback.response_unobserved"
        assert (
            warehouse_status.context["first_missing_key"]
            == frame_status.context["first_missing_key"]
        )
        assert warehouse_status.context["missing_count"] == frame_status.context["missing_count"]
        assert warehouse_status.context["missing_count"] == 4
        warehouse_ratio_status, _ = warehouse_cells["ratio_orders"].components["sampling"]
        frame_ratio_status, _ = frame_cells["ratio_orders"].components["sampling"]
        assert warehouse_ratio_status.code == frame_ratio_status.code
        assert warehouse_ratio_status.context == frame_ratio_status.context
        assert warehouse_ratio_status.context["missing_count"] == 4
        warehouse_summary = warehouse_cells["sessions"].summary
        frame_summary = frame_cells["sessions"].summary
        assert warehouse_summary is not None and frame_summary is not None
        assert warehouse_summary.point == pytest.approx(frame_summary.point)
        null_result = run(null_experiment, null_reader)
        null_cells = {cell.identity.key.metric: cell for cell in null_result.cells}
        frame_zero_cells = {cell.identity.key.metric: cell for cell in frame_zero_result.cells}
        warehouse_null_status, _ = null_cells["returns"].components["sampling"]
        frame_null_status, _ = frame_zero_cells["returns"].components["sampling"]
        assert warehouse_null_status.code == frame_null_status.code
        assert warehouse_null_status.code == "source.frame.switchback.response_unobserved"
        assert (
            warehouse_null_status.context["first_missing_key"]
            == frame_null_status.context["first_missing_key"]
        )
        assert (
            warehouse_null_status.context["missing_count"]
            == frame_null_status.context["missing_count"]
        )
        assert warehouse_status.context["missing_count"] == 4
        zero_summary = frame_zero_cells["sessions"].summary
        assert zero_summary is not None
        assert warehouse_summary.point == pytest.approx(zero_summary.point)
        frame_reader.close()
    finally:
        frame_zero_reader.close()
        null_reader.close()
        frame_reader.close()
        reader.close()
        con.disconnect()
        null_reader.close()


@pytest.mark.parametrize(
    ("missing_key", "unavailable"),
    [(None, False), (("a", 0, 0), True)],
    ids=("observed-ratio", "missing-denominator"),
)
def test_warehouse_ratio_matches_frame_fact_columns_and_missingness(
    tmp_path, missing_key, unavailable
):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import (
        MetricSpec,
        SwitchbackObservationSchedule,
        from_switchback_frame,
        run,
    )
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    assignments = [
        {
            "store": store,
            "cycle": cycle,
            "period": period,
            "arm": ("control", "treatment")[period]
            if cycle == 0
            else ("treatment", "control")[period],
        }
        for store in ("a", "b")
        for cycle in range(2)
        for period in range(2)
    ]
    rows = []
    for assigned in assignments:
        key = (assigned["store"], assigned["cycle"], assigned["period"])
        if key == missing_key:
            continue
        treatment = assigned["arm"] == "treatment"
        store = assigned["store"]
        rows.append(
            {
                "store": key[0],
                "cycle": key[1],
                "period": key[2],
                "step": 0,
                "arm": assigned["arm"],
                "purchase": (
                    (8 if store == "a" else 12) if treatment else (4 if store == "a" else 6)
                ),
                "session": 2 if store == "a" else 3,
            }
        )

    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        complete_event_metrics=["orders"],
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    ratio_metric = {
        "type": "ratio",
        "name": "orders",
        "entity": "store_id",
        "numerator": {"fact": "purchase", "aggregation": "sum"},
        "denominator": {"fact": "session", "aggregation": "sum"},
    }
    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path, con, declaration, metrics=[ratio_metric], fact_column="purchase_amount"
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_sql = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, '{row['arm']}')"
        for row in assignments
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_sql}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase_amount BIGINT, session BIGINT)"
    )
    observation_sql = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, {row['step']}, "
        f"{row['purchase']}, {row['session']})"
        for row in rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_sql}")

    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(rows),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(assignments),
            units=("a", "b"),
            cycles=2,
            complete_event_metrics=("orders",),
        ),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(
            MetricSpec(
                name="orders",
                type="ratio",
                numerator="purchase",
                denominator="session",
                missing="zero",
            ),
        ),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    )
    try:
        warehouse_result = run(experiment, reader)
        frame_result = run(frame_experiment, frame_reader)
        warehouse_cell = warehouse_result.cells[0]
        frame_cell = frame_result.cells[0]
        if unavailable:
            warehouse_status, _ = warehouse_cell.components["sampling"]
            frame_status, _ = frame_cell.components["sampling"]
            assert warehouse_status.code == frame_status.code
            assert warehouse_status.context == frame_status.context
            assert warehouse_status.context == {
                "metric": "orders",
                "reason": "unobserved_response",
                "missing_count": 1,
                "first_missing_key": ("a", 0, 0, 0),
                "arm": "control",
            }
        else:
            assert warehouse_cell.summary is not None and frame_cell.summary is not None
            assert warehouse_cell.summary.point == pytest.approx(frame_cell.summary.point)
            assert warehouse_cell.summary.lower == pytest.approx(frame_cell.summary.lower)
            assert warehouse_cell.summary.upper == pytest.approx(frame_cell.summary.upper)
    finally:
        frame_reader.close()
        reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    "overflow_case", ["period", "step", "decimal", "hugeint_near_max", "decimal_scale0"]
)
def test_warehouse_ratio_period_sum_overflow_refuses_codedly(tmp_path, overflow_case):
    ibis = pytest.importorskip("ibis")
    from increment import run

    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 2},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    ratio_metric = {
        "type": "ratio",
        "name": "orders",
        "entity": "store_id",
        "numerator": {"fact": "purchase", "aggregation": "sum"},
        "denominator": {"fact": "session", "aggregation": "sum"},
    }
    con = ibis.duckdb.connect()
    experiment, reader = _bind(tmp_path, con, declaration, metrics=[ratio_metric])
    schedule_rows = [
        (
            unit,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for unit in ("a", "b")
        for cycle in range(2)
        for period in range(2)
    ]
    overflow = [(0, 2**126), (1, 2**126)]
    small = [(0, 1), (1, 1)]
    crossing = [(0, 6 * 10**35), (1, 6 * 10**35)]
    # (column type, default step values, per-period overrides, first period in schedule order)
    column_type, default, overrides, location = {
        "period": ("HUGEINT", overflow, {}, ("a", 0, 0)),
        "step": (
            "HUGEINT",
            [(0, 2**126), (0, 2**126), (0, -(2**126)), (0, -(2**126))],
            {},
            None,
        ),
        "decimal": ("DECIMAL(38, 2)", [(0, 9 * 10**35), (1, 9 * 10**35)], {}, ("a", 0, 0)),
        # 2**127 - 1 is the largest HUGEINT: it sums without overflow but exceeds the
        # transferable total, as does the overflowing period that sorts after it.
        "hugeint_near_max": (
            "HUGEINT",
            small,
            {("a", 1, 0): [(0, 2**126), (1, 2**126 - 1)], ("b", 0, 1): overflow},
            ("a", 1, 0),
        ),
        "decimal_scale0": (
            "DECIMAL(38, 0)",
            small,
            {("b", 0, 0): crossing, ("a", 1, 1): crossing},
            ("a", 1, 1),
        ),
    }[overflow_case]
    observations = [
        (unit, cycle, period, step, value, 1)
        for unit, cycle, period, _arm in schedule_rows
        for step, value in overrides.get((unit, cycle, period), default)
    ]
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        + ", ".join(
            f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
        )
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        f"(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase "
        f"{column_type}, session BIGINT)"
    )
    # Later periods are inserted first, so row order cannot stand in for schedule order.
    inserted = sorted(observations, key=lambda row: row[:3], reverse=True)
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES " + ", ".join(str(row) for row in inserted)
    )
    try:
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert raised.value.code == "source.frame.switchback.numeric"
        assert raised.value.context["reason"] == "aggregated_outcome_overflow"
        if location is None:
            assert not {"unit", "cycle", "period"} & raised.value.context.keys()
        else:
            assert (
                raised.value.context["unit"],
                raised.value.context["cycle"],
                raised.value.context["period"],
            ) == location
    finally:
        reader.close()
        con.disconnect()


def test_missing_final_assignment_cycle_refuses_before_empty_observations(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 1, "observation_steps": 2},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    experiment, reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('a', 0, 0, 'control'), ('a', 0, 1, 'treatment'), "
        "('b', 0, 0, 'control'), ('b', 0, 1, 'treatment')"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    try:
        from increment import run

        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert raised.value.code == "source.frame.switchback.assignment_unrecorded"
        assert raised.value.context == {
            "unit": "a",
            "cycle": 1,
            "period": 0,
            "missing_cells": 4,
        }
    finally:
        reader.close()
        con.disconnect()


def test_independent_order_rejects_unit_cycle_without_one_treated_period(tmp_path):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import IndependentBernoulliOrder, SwitchbackAssignment
    from increment.semantics.design import Randomized

    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    units = ("a", "b", "c", "d")
    schedule_rows = [
        (
            unit,
            cycle,
            period,
            "treatment"
            if (unit == "a" and cycle == 1 and period == 0)
            or (unit != "a" and cycle == 0 and period == 0)
            or (unit != "a" and cycle == 1 and period == 1)
            else "control",
        )
        for unit in units
        for cycle in range(2)
        for period in range(2)
    ]
    observations = [
        {
            "store": unit,
            "cycle": cycle,
            "position": period,
            "step": 0,
            "arm": arm,
            "purchase": 1,
        }
        for unit, cycle, period, arm in schedule_rows
    ]
    with pytest.raises(CodedError) as frame_refusal:
        from_switchback_frame(
            pl.DataFrame(observations),
            unit="store",
            cycle="cycle",
            period="position",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", value_column="purchase"),),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=assignment,
            schedule=SwitchbackObservationSchedule(
                assignments=pl.DataFrame(
                    [
                        {"store": unit, "cycle": cycle, "position": period, "arm": arm}
                        for unit, cycle, period, arm in schedule_rows
                    ]
                ),
                units=units,
                cycles=2,
            ),
        )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "position",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES " + ", ".join(f"('{unit}')" for unit in units))
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, position INTEGER, arm VARCHAR)"
    )
    values = ", ".join(
        f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, position INTEGER, step INTEGER, purchase BIGINT)"
    )
    observation_values = ", ".join(
        f"('{unit}', {cycle}, {period}, 0, 1)" for unit, cycle, period, _ in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    try:
        with pytest.raises(CodedError) as warehouse_refusal:
            run(warehouse_experiment, warehouse_reader)
        assert warehouse_refusal.value.code == frame_refusal.value.code
        assert warehouse_refusal.value.context == frame_refusal.value.context
        assert warehouse_refusal.value.context["reason"] == "invalid_period_assignment"
        assert warehouse_refusal.value.context["period"] == "position"
    finally:
        warehouse_reader.close()
        con.disconnect()


def test_complete_event_missingness_counts_only_recorded_null_steps(tmp_path):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import (
        MetricSpec,
        SwitchbackObservationSchedule,
        from_switchback_frame,
        run,
    )
    from increment.semantics.assignment import SharedScheduleOrder
    from increment.semantics.design import Randomized

    units = ("a", "b")
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=2),
    )
    schedule_rows = [
        (
            unit,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for unit in units
        for cycle in range(2)
        for period in range(2)
    ]
    observations = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": step,
            "arm": arm,
            "purchase": (
                None
                if (unit, cycle, period, step) == ("a", 0, 0, 1)
                else 10 + cycle + period + step + (unit == "b")
            ),
        }
        for unit, cycle, period, arm in schedule_rows
        for step in range(2)
        if (unit, cycle, period, step) != ("a", 0, 0, 0)
    ]
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observations),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase", missing="zero"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": unit, "cycle": cycle, "period": period, "arm": arm}
                    for unit, cycle, period, arm in schedule_rows
                ]
            ),
            units=units,
            cycles=2,
            complete_event_metrics=("orders",),
        ),
    )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=2,
        complete_event_metrics=["orders"],
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 2},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=[
            {
                "type": "mean",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
                "aggregation": "sum",
            }
        ],
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    warehouse_observations = list(observations)
    null_step = next(row for row in observations if row["purchase"] is None)
    warehouse_observations.extend([dict(null_step), dict(null_step)])
    observation_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, {row['step']}, "
        f"{'NULL' if row['purchase'] is None else row['purchase']})"
        for row in warehouse_observations
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    try:
        frame_result = run(frame_experiment, frame_reader)
        warehouse_result = run(warehouse_experiment, warehouse_reader)
        frame_status, _ = frame_result.cells[0].components["sampling"]
        warehouse_status, _ = warehouse_result.cells[0].components["sampling"]
        assert warehouse_status.code == frame_status.code
        assert (
            warehouse_status.context["missing_count"] == frame_status.context["missing_count"] == 1
        )
        assert (
            warehouse_status.context["first_missing_key"]
            == frame_status.context["first_missing_key"]
            == ("a", 0, 0, 1)
        )
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()


def test_fixed_count_missing_response_matches_frame_route(tmp_path):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import FixedCountOrder
    from increment.semantics.design import Randomized

    units = ("a", "b")
    assignment = SwitchbackAssignment(
        sequence=FixedCountOrder(treated_periods=1, independence_unit="shared_block"),
        periods_per_cycle=3,
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    schedule_rows = [
        (unit, cycle, period, "treatment" if period == cycle else "control")
        for unit in units
        for cycle in range(3)
        for period in range(3)
    ]
    observations = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "arm": arm,
            "purchase": 10 + cycle + period + (unit == "b"),
        }
        for unit, cycle, period, arm in schedule_rows
        if (unit, cycle, period) != ("a", 0, 0)
    ]
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observations),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase"),),
        identification=Randomized(
            control_group="control", allocation={"control": 2 / 3, "treatment": 1 / 3}
        ),
        assignment=assignment,
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": unit, "cycle": cycle, "period": period, "arm": arm}
                    for unit, cycle, period, arm in schedule_rows
                ]
            ),
            units=units,
            cycles=3,
        ),
    )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=3,
        assignment={
            "periods_per_cycle": 3,
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": 1,
                "independence_unit": "shared_block",
            },
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path, con, declaration, allocation={"control": 2 / 3, "treatment": 1 / 3}
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    observation_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, 0, {row['purchase']})"
        for row in observations
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    try:
        frame_result = run(frame_experiment, frame_reader)
        warehouse_result = run(warehouse_experiment, warehouse_reader)
        frame_status, _ = frame_result.cells[0].components["sampling"]
        warehouse_status, _ = warehouse_result.cells[0].components["sampling"]
        assert warehouse_status.code == frame_status.code
        assert warehouse_status.context == frame_status.context
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    ("column_type", "values"), [("BIGINT", (0, 1)), ("BOOLEAN", (False, True))]
)
def test_warehouse_conversion_facts_match_frame(column_type, values, tmp_path):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import SharedScheduleOrder
    from increment.semantics.design import Randomized

    units = ("a", "b")
    schedule_rows = [
        (
            unit,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for unit in units
        for cycle in range(2)
        for period in range(2)
    ]
    observations = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "arm": arm,
            "purchase": values[1] if arm == "treatment" else values[0],
        }
        for unit in units
        for cycle in range(2)
        for period in range(2)
        for _, _, _, arm in (
            next(row for row in schedule_rows if row[:3] == (unit, cycle, period)),
        )
    ]
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observations),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", type="conversion", value_column="purchase"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": unit, "cycle": cycle, "period": period, "arm": arm}
                    for unit, cycle, period, arm in schedule_rows
                ]
            ),
            units=units,
            cycles=2,
        ),
    )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=[
            {
                "type": "conversion",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
            }
        ],
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        f"(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase {column_type})"
    )
    observation_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, 0, "
        f"{str(row['purchase']).lower() if isinstance(row['purchase'], bool) else row['purchase']})"
        for row in observations
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    try:
        frame_result = run(frame_experiment, frame_reader)
        warehouse_result = run(warehouse_experiment, warehouse_reader)
        frame_summary = frame_result.cells[0].summary
        warehouse_summary = warehouse_result.cells[0].summary
        assert frame_summary is not None and warehouse_summary is not None
        assert frame_summary.point == pytest.approx(1.0)
        assert warehouse_summary.point == pytest.approx(1.0)
        assert warehouse_summary.point == pytest.approx(frame_summary.point)
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    ("fact_type", "floating"),
    [("DOUBLE", True), ("DECIMAL(12, 2)", False)],
    ids=("double-refuses", "decimal-matches-frame"),
)
def test_warehouse_switchback_fact_numeric_support(fact_type, floating, tmp_path):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import SharedScheduleOrder
    from increment.semantics.design import Randomized

    units = ("a", "b")
    schedule_rows = [
        (
            unit,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for unit in units
        for cycle in range(2)
        for period in range(2)
    ]
    observations = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "arm": arm,
            "purchase": 10 + unit_index * 3 + cycle + period,
            "session": 5 + unit_index + cycle + period,
        }
        for unit_index, unit in enumerate(units)
        for cycle in range(2)
        for period in range(2)
        for _, _, _, arm in (
            next(row for row in schedule_rows if row[:3] == (unit, cycle, period)),
        )
    ]
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observations),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": unit, "cycle": cycle, "period": period, "arm": arm}
                    for unit, cycle, period, arm in schedule_rows
                ]
            ),
            units=units,
            cycles=2,
        ),
    )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=[
            {
                "type": "mean",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
                "aggregation": "sum",
            },
            {
                "type": "mean",
                "name": "sessions",
                "entity": "store_id",
                "fact": "session",
                "aggregation": "sum",
            },
        ],
        primary=["orders", "sessions"],
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
    )
    if floating:
        assignment_values += f", {schedule_rows[0]!r}"
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        f"(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase {fact_type}, "
        "session DOUBLE)"
    )
    observation_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, 0, {row['purchase']}, "
        f"{row['session']})"
        for row in observations
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    try:
        frame_result = run(frame_experiment, frame_reader)
        frame_summary = frame_result.cells[0].summary
        assert frame_summary is not None
        if floating:
            with pytest.raises(CodedError) as raised:
                run(warehouse_experiment, warehouse_reader, metrics=["orders"])
            assert raised.value.code == "source.switchback.float_fact"
            assert raised.value.context == {"fact": "purchase", "dtype": "float64"}
        else:
            warehouse_result = run(warehouse_experiment, warehouse_reader, metrics=["orders"])
            warehouse_summary = warehouse_result.cells[0].summary
            assert warehouse_summary is not None
            assert warehouse_summary.point == pytest.approx(frame_summary.point)
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    ("decimal_type", "large_value", "unknown_precision"),
    [
        ("DECIMAL(38, 0)", 10**37, False),
        ("DECIMAL(38, 2)", 10**35, False),
        ("DECIMAL(38, 2)", 10**3, True),
    ],
)
def test_switchback_decimal_period_overflow_is_warehouse_limited(
    tmp_path, decimal_type, large_value, unknown_precision, monkeypatch
):
    from decimal import Decimal

    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    units = ("a", "b")
    cycles = range(2)
    periods = range(2)
    schedule_rows = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "arm": ("control", "treatment")[period]
            if cycle == 0
            else ("treatment", "control")[period],
        }
        for unit in units
        for cycle in cycles
        for period in periods
    ]
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=10),
    )
    observations = [
        {
            **{key: row[key] for key in ("store", "cycle", "period")},
            "step": step,
            "arm": row["arm"],
            "purchase": Decimal(large_value)
            if (row["store"], row["cycle"], row["period"]) == ("a", 0, 0)
            else Decimal(1),
        }
        for row in schedule_rows
        for step in range(10)
    ]
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observations),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", type="mean", value_column="purchase"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(schedule_rows), units=units, cycles=2
        ),
    )
    try:
        frame_summary = run(frame_experiment, frame_reader).cells[0].summary
        assert frame_summary is not None
        frame_point = frame_summary.point
        assert frame_point == pytest.approx((5 - 5 * large_value) / 2)
    finally:
        frame_reader.close()
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 10},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignments = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, '{row['arm']}')"
        for row in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignments}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        f"(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase {decimal_type})"
    )
    values = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, {row['step']}, {row['purchase']})"
        for row in observations
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {values}")
    try:
        if unknown_precision:
            from ibis.expr import datatypes as dt
            from ibis.expr.types.generic import Value

            original_type = Value.type

            def unbounded_decimal_type(expression):
                dtype = original_type(expression)
                return dt.Decimal(None, None) if dtype.is_decimal() else dtype

            monkeypatch.setattr(Value, "type", unbounded_decimal_type)
        if unknown_precision:
            warehouse_result = run(warehouse_experiment, warehouse_reader)
            warehouse_summary = warehouse_result.cells[0].summary
            assert warehouse_summary is not None
            assert warehouse_summary.point == pytest.approx(frame_point)
        else:
            with pytest.raises(CodedError) as warehouse_error:
                run(warehouse_experiment, warehouse_reader)
            assert warehouse_error.value.code == "source.frame.switchback.numeric"
            assert warehouse_error.value.context["reason"] == "aggregated_outcome_overflow"
            assert (
                warehouse_error.value.context["unit"],
                warehouse_error.value.context["cycle"],
                warehouse_error.value.context["period"],
            ) == ("a", 0, 0)
    finally:
        warehouse_reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    "bad_observation",
    [
        "unknown_key",
        "outside_step_range",
        "fractional_step",
        "double_zero_step",
        "huge_double_step",
        "decimal_zero_step",
        "null_period",
    ],
)
def test_warehouse_switchback_refuses_off_schedule_observations(bad_observation, tmp_path):
    from decimal import Decimal

    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import SharedScheduleOrder
    from increment.semantics.design import Randomized

    units = ("a", "b")
    schedule_rows = [
        (
            unit,
            cycle,
            period,
            ("control", "treatment")[period] if cycle == 0 else ("treatment", "control")[period],
        )
        for unit in units
        for cycle in range(2)
        for period in range(2)
    ]
    observations: list[dict[str, object]] = [
        {
            "store": unit,
            "cycle": cycle,
            "period": period,
            "step": Decimal(0) if bad_observation == "decimal_zero_step" else 0,
            "arm": arm,
            "purchase": 10 + cycle + period + (unit == "b"),
        }
        for unit, cycle, period, arm in schedule_rows
    ]
    observations.append(
        {
            "store": "z" if bad_observation == "unknown_key" else "a",
            "cycle": 0,
            "period": None if bad_observation == "null_period" else 0,
            "step": (
                0
                if bad_observation == "unknown_key"
                else 0.5
                if bad_observation == "fractional_step"
                else 0.0
                if bad_observation == "double_zero_step"
                else 1e20
                if bad_observation == "huge_double_step"
                else Decimal(0)
                if bad_observation == "decimal_zero_step"
                else 1
            ),
            "arm": "control",
            "purchase": 99,
        }
    )
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    with pytest.raises(CodedError) as frame_refusal:
        from_switchback_frame(
            pl.DataFrame(observations),
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", value_column="purchase"),),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=assignment,
            schedule=SwitchbackObservationSchedule(
                assignments=pl.DataFrame(
                    [
                        {"store": unit, "cycle": cycle, "period": period, "arm": arm}
                        for unit, cycle, period, arm in schedule_rows
                    ]
                ),
                units=units,
                cycles=2,
            ),
        )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=2,
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(tmp_path, con, declaration)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        f"('{unit}', {cycle}, {period}, '{arm}')" for unit, cycle, period, arm in schedule_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        f"(store VARCHAR, cycle INTEGER, period INTEGER, step "
        f"{'DECIMAL(10, 0)' if bad_observation == 'decimal_zero_step' else 'DOUBLE' if bad_observation in ('fractional_step', 'double_zero_step', 'huge_double_step') else 'INTEGER'}, "
        "purchase BIGINT)"
    )
    observation_values = ", ".join(
        f"('{row['store']}', {row['cycle']}, "
        f"{'NULL' if bad_observation == 'null_period' and row['purchase'] == 99 else row['period']}, "
        f"{row['step']}, {row['purchase']})"
        for row in observations
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observation_values}")
    try:
        with pytest.raises(CodedError) as warehouse_refusal:
            run(warehouse_experiment, warehouse_reader)
        assert warehouse_refusal.value.code == frame_refusal.value.code
        if bad_observation == "null_period":
            assert warehouse_refusal.value.context["reason"] == "non_integral_domain"
            assert warehouse_refusal.value.context["field"] == "period"
            assert warehouse_refusal.value.context["values"] == (None,)
        elif bad_observation in (
            "fractional_step",
            "double_zero_step",
            "huge_double_step",
            "decimal_zero_step",
        ):
            assert warehouse_refusal.value.context["reason"] == "non_integral_domain"
            assert warehouse_refusal.value.context["field"] == "step"
            assert warehouse_refusal.value.context["values"] == ()
            assert warehouse_refusal.value.context["dtype"] == (
                "decimal(10, 0)" if bad_observation == "decimal_zero_step" else "float64"
            )
        else:
            assert warehouse_refusal.value.context == frame_refusal.value.context
            assert warehouse_refusal.value.context["reason"] == "off_schedule_observation"
    finally:
        warehouse_reader.close()
        con.disconnect()


def test_direct_warehouse_contrast_refusal_points_to_supported_run_route(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    _, reader = _bind(tmp_path, con, _switchback())
    try:
        metric = reader._source.context.metrics[0]
        with pytest.raises(CodedError) as raised:
            reader._source.contrast_stats(metric)
        assert raised.value.code == "evidence.operation_unavailable"
        assert raised.value.context["route"] == "run(experiment, reader)"
    finally:
        reader.close()
        con.disconnect()


_FORECASTS = "analytics.forecasts"
_CONTINUOUS_FORECAST: dict[str, object] = {
    "name": "forecast",
    "kind": "continuous",
    "missing": "refuse",
}
_RATIO_RATE: dict[str, object] = {
    "type": "ratio",
    "name": "rate",
    "entity": "store_id",
    "numerator": {"fact": "purchase", "aggregation": "sum"},
    "denominator": {"fact": "session", "aggregation": "sum"},
}


def _cuped_primary(
    metric: str = "orders", covariate: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "metric": metric,
        "decision_method": {
            "name": "cuped",
            "variance_reduction": "cuped",
            "covariates": [covariate or _CONTINUOUS_FORECAST],
        },
    }


def _load_error(tmp_path, definitions: dict[str, object]) -> CodedError:
    import yaml

    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    try:
        with pytest.raises(CodedError) as raised:
            _load(path, con)
        temp_tables = con.raw_sql(
            "SELECT table_name FROM duckdb_tables() WHERE temporary"
        ).fetchall()
        assert temp_tables == []
        return raised.value
    finally:
        con.disconnect()


@pytest.mark.parametrize(
    ("case", "primary", "forecasts", "reason", "field"),
    [
        (
            "cuped_without_relation",
            _cuped_primary(),
            None,
            "pre_assignment_forecasts_required",
            "design.forecasts",
        ),
        ("relation_without_cuped", "orders", _FORECASTS, "unused_forecasts", "design.forecasts"),
        (
            "property_bound_covariate",
            _cuped_primary(
                covariate={
                    "name": "forecast",
                    "kind": "continuous",
                    "missing": "refuse",
                    "property": "region",
                }
            ),
            _FORECASTS,
            "invalid_forecast_declaration",
            "decision_method.covariates",
        ),
        (
            "impute_missing",
            _cuped_primary(
                covariate={"name": "forecast", "kind": "continuous", "missing": "impute"}
            ),
            _FORECASTS,
            "invalid_forecast_declaration",
            "decision_method.covariates",
        ),
        (
            "ratio_metric",
            _cuped_primary(metric="rate"),
            _FORECASTS,
            "cuped_requires_mean",
            "decision_method",
        ),
    ],
)
def test_warehouse_forecast_refusals_name_declaration_keys(
    tmp_path, case, primary, forecasts, reason, field
):
    metrics: list[dict[str, object]] = [
        {
            "type": "mean",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        _RATIO_RATE,
    ]
    definitions = _definitions(
        switchback=_switchback(forecasts=forecasts) if forecasts else _switchback(),
        metrics=metrics,
        primary=primary,
    )
    error = _load_error(tmp_path, definitions)
    assert error.code == "source.frame.switchback.metric", case
    assert error.context["reason"] == reason
    assert error.context["field"] == field


def test_categorical_cuped_covariate_refuses_at_parse(tmp_path):
    covariate = {"name": "tier", "kind": "categorical", "missing": "refuse"}
    definitions = _definitions(
        switchback=_switchback(forecasts=_FORECASTS),
        primary=_cuped_primary(covariate=covariate),
    )
    error = _load_error(tmp_path, definitions)
    assert error.code == "definition.method.covariates"


def test_source_bound_covariate_refuses_at_parse(tmp_path):
    covariate = {
        "name": "forecast",
        "kind": "continuous",
        "missing": "refuse",
        "source": "other.forecasts",
    }
    definitions = _definitions(
        switchback=_switchback(forecasts=_FORECASTS),
        primary=_cuped_primary(covariate=covariate),
    )
    error = _load_error(tmp_path, definitions)
    assert error.code == "definition.experiment.covariate_binding_exactly_one"


def test_multicovariate_cuped_still_refuses(tmp_path):
    covariates = [
        {"name": "forecast", "kind": "continuous", "missing": "refuse"},
        {"name": "prior", "kind": "continuous", "missing": "refuse"},
    ]
    primary = {
        "metric": "orders",
        "decision_method": {
            "name": "linear",
            "variance_reduction": "cuped_multicovariate",
            "covariates": covariates,
        },
    }
    definitions = _definitions(switchback=_switchback(forecasts=_FORECASTS), primary=primary)
    error = _load_error(tmp_path, definitions)
    assert error.context["reason"] == "cuped_linear_construction_unsupported"


def test_cuped_metric_gets_no_default_unit_cycle_reference(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    _, reader = _bind(
        tmp_path,
        con,
        _switchback(forecasts=_FORECASTS),
        metrics=[
            {
                "type": "mean",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
                "aggregation": "sum",
            }
        ],
        primary=_cuped_primary(),
    )
    try:
        procedure = reader._source.context.procedures["orders"]
        assert procedure.forecast_column == "forecast"
        assert procedure.reference is None
    finally:
        reader.close()
        con.disconnect()


def test_forecasts_omitted_keeps_declaration_json_unchanged():
    dumped = SwitchbackDeclaration.model_validate(_switchback()).model_dump(mode="json")
    assert "forecasts" not in dumped
    declared = SwitchbackDeclaration.model_validate(_switchback(forecasts=_FORECASTS))
    assert declared.forecasts == RelationLocator(schema="analytics", name="forecasts")


_FORECAST_COLUMNS = (
    "store_id VARCHAR, cycle INTEGER, period INTEGER, "
    "forecast_at DATE, assigned_at DATE, forecast DOUBLE"
)
_FORECAST_COLUMNS_WITHOUT_FORECAST = (
    "store_id VARCHAR, cycle INTEGER, period INTEGER, forecast_at DATE, assigned_at DATE"
)


def _forecast_row(
    store: str,
    cycle: int,
    period: int,
    *,
    forecast_at: str = "DATE '2025-12-31'",
    assigned_at: str = "DATE '2026-01-01'",
    forecast: str = "1.5",
    tail: str = "",
) -> str:
    values = f"'{store}', {cycle}, {period}, {forecast_at}, {assigned_at}, {forecast}"
    return f"({values}, {tail})" if tail else f"({values})"


def _all_forecast_rows(
    *,
    forecast_at: str = "DATE '2025-12-31'",
    assigned_at: str = "DATE '2026-01-01'",
    tail: str = "",
) -> list[str]:
    return [
        _forecast_row(
            store, cycle, period, forecast_at=forecast_at, assigned_at=assigned_at, tail=tail
        )
        for store in ("a", "b")
        for cycle in range(2)
        for period in range(2)
    ]


def _forecast_rows_for(case: str) -> list[str]:
    rows = _all_forecast_rows()
    match case:
        case "empty_forecasts":
            return []
        case "tie_forecast_at_equals_first_assigned_at":
            return _all_forecast_rows(forecast_at="DATE '2026-01-01'")
        case "one_null_forecast_at":
            return [_forecast_row("a", 0, 0, forecast_at="NULL"), *rows[1:]]
        case "one_null_assigned_at":
            return [_forecast_row("a", 0, 0, assigned_at="NULL"), *rows[1:]]
        case "extra_row_for_unknown_store":
            return [*rows, _forecast_row("c", 0, 0)]
        case "duplicate_key":
            return [*rows, _forecast_row("a", 0, 0)]
        case "missing_key":
            return rows[:-1]
        case "period_outside_range":
            return [_forecast_row("a", 0, 2), *rows[1:]]
        case "infinite_float_forecast":
            return [_forecast_row("a", 0, 0, forecast="'Infinity'::DOUBLE"), *rows[1:]]
    raise AssertionError(case)


def _cuped_warehouse(
    tmp_path,
    con,
    *,
    columns: str,
    rows: list[str],
    metrics=None,
    primary: Any = None,
    forecasts: str | None = _FORECASTS,
):
    declaration = _switchback(
        columns={
            "unit": "store_id",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    if forecasts is not None:
        declaration["forecasts"] = forecasts
    experiment, reader = _bind(
        tmp_path, con, declaration, metrics=metrics, primary=primary or _cuped_primary()
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store_id VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('a', 0, 0, 'control'), ('a', 0, 1, 'treatment'), "
        "('a', 1, 0, 'treatment'), ('a', 1, 1, 'control'), "
        "('b', 0, 0, 'control'), ('b', 0, 1, 'treatment'), "
        "('b', 1, 0, 'treatment'), ('b', 1, 1, 'control')"
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes (store_id VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES "
        "('a', 0, 0, 0, 0), ('a', 0, 1, 0, 4), ('a', 1, 0, 0, 10), ('a', 1, 1, 0, 2), "
        "('b', 0, 0, 0, 0), ('b', 0, 1, 0, 6), ('b', 1, 0, 0, 8), ('b', 1, 1, 0, 0)"
    )
    con.raw_sql(f"CREATE TABLE analytics.forecasts ({columns})")
    if rows:
        con.raw_sql("INSERT INTO analytics.forecasts VALUES " + ", ".join(rows))
    return experiment, reader


def _run_cuped_error(
    tmp_path,
    *,
    columns: str,
    rows: list[str],
    covariate: dict[str, Any] | None = None,
    extra_outcome_rows: str | None = None,
) -> tuple[CodedError, list, list[str]]:
    """Run the CUPED warehouse switchback; return the refusal, the temp tables left behind,
    and the SQL of each temporary snapshot the run created."""
    from increment import run

    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    experiment, reader = _cuped_warehouse(
        tmp_path, con, columns=columns, rows=rows, primary=_cuped_primary(covariate=covariate)
    )
    if extra_outcome_rows is not None:
        con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {extra_outcome_rows}")
    snapshots: list[str] = []
    create_table = con.create_table

    def record_snapshot(name, obj=None, **kwargs):
        if kwargs.get("temp") and obj is not None:
            snapshots.append(str(con.compile(obj)))
        return create_table(name, obj, **kwargs)

    con.create_table = record_snapshot
    try:
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        temp_tables = con.raw_sql(
            "SELECT table_name FROM duckdb_tables() WHERE temporary"
        ).fetchall()
        return raised.value, temp_tables, snapshots
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    ("columns", "reason"),
    [
        pytest.param(_FORECAST_COLUMNS_WITHOUT_FORECAST, "forecast_columns", id="drop_forecast"),
        pytest.param(
            _FORECAST_COLUMNS.replace("forecast DOUBLE", "forecast_value DOUBLE"),
            "forecast_columns",
            id="renamed_forecast",
        ),
        pytest.param(
            _FORECAST_COLUMNS.replace("assigned_at DATE", "assigned_at TIMESTAMPTZ"),
            "forecast_clock_dtype",
            id="mixed_clock_types",
        ),
        pytest.param(
            _FORECAST_COLUMNS.replace("forecast DOUBLE", "forecast VARCHAR"),
            "nonnumeric_forecast",
            id="varchar_forecast",
        ),
        pytest.param(
            _FORECAST_COLUMNS.replace("forecast DOUBLE", "forecast BOOLEAN"),
            "nonnumeric_forecast",
            id="boolean_forecast",
        ),
        pytest.param(
            _FORECAST_COLUMNS.replace("period INTEGER", "period DOUBLE"),
            "forecast_keys",
            id="double_period",
        ),
        pytest.param(
            _FORECAST_COLUMNS.replace("cycle INTEGER", "cycle VARCHAR"),
            "forecast_keys",
            id="varchar_cycle",
        ),
        pytest.param(
            _FORECAST_COLUMNS.replace("store_id VARCHAR", "store_id INTEGER"),
            "forecast_keys",
            id="integer_unit",
        ),
    ],
)
def test_forecast_schema_refusals_precede_capture(tmp_path, columns, reason):
    err, temp_tables, snapshots = _run_cuped_error(tmp_path, columns=columns, rows=[])
    assert (err.code, err.context["reason"]) == ("source.frame.switchback.metric", reason)
    assert temp_tables == []
    assert not any("forecasts" in sql for sql in snapshots)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("empty_forecasts", "forecast_not_pre_assignment"),
        ("tie_forecast_at_equals_first_assigned_at", "forecast_not_pre_assignment"),
        ("one_null_forecast_at", "forecast_not_pre_assignment"),
        ("one_null_assigned_at", "forecast_not_pre_assignment"),
        ("extra_row_for_unknown_store", "forecast_keys"),
        ("duplicate_key", "forecast_keys"),
        ("missing_key", "forecast_keys"),
        ("period_outside_range", "forecast_keys"),
        ("infinite_float_forecast", "nonfinite_forecast"),
    ],
)
def test_forecast_row_refusals_precede_outcome_reads(tmp_path, case, reason):
    # The seeded outcome row is off-schedule. Its own refusal appears only if observation
    # keys are checked before forecast rows, so the forecast reason proves the ordering.
    err, _, _ = _run_cuped_error(
        tmp_path,
        columns=_FORECAST_COLUMNS,
        rows=_forecast_rows_for(case),
        extra_outcome_rows="('ghost', 0, 0, 0, 1)",
    )
    assert (err.code, err.context["reason"]) == ("source.frame.switchback.metric", reason)


def test_capture_projects_only_role_clock_and_requested_forecast_columns(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    columns = f"{_FORECAST_COLUMNS}, unused_col DOUBLE"
    _, reader = _cuped_warehouse(
        tmp_path, con, columns=columns, rows=_all_forecast_rows(tail="7.0")
    )
    try:
        source = reader._source
        pinned, relations = source.pin_sources(tuple(source.context.metrics))
        try:
            assert tuple(relations.forecasts.columns) == (
                "store_id",
                "cycle",
                "period",
                "forecast_at",
                "assigned_at",
                "forecast",
            )
        finally:
            pinned.drop_materialized()
    finally:
        reader.close()
        con.disconnect()


def test_scoped_forecast_capture_ignores_forecast_columns_of_other_metrics(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    metrics = [
        {
            "type": "mean",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        {
            "type": "mean",
            "name": "revenue",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
    ]
    primary = [
        _cuped_primary("orders"),
        _cuped_primary(
            "revenue",
            covariate={"name": "forecast_rev", "kind": "continuous", "missing": "refuse"},
        ),
    ]
    columns = f"{_FORECAST_COLUMNS}, forecast_rev VARCHAR"
    _, reader = _cuped_warehouse(
        tmp_path,
        con,
        columns=columns,
        rows=_all_forecast_rows(tail="'x'"),
        metrics=metrics,
        primary=primary,
    )
    try:
        source = reader._source
        orders = next(metric for metric in source.context.metrics if metric.name == "orders")
        pinned, relations = source.pin_sources((orders,))
        try:
            prepared = source.prepare_relations(relations, (orders,))
            assert tuple(relations.forecasts.columns)[-1:] == ("forecast",)
            assert "forecast_rev" not in relations.forecasts.columns
            assert set(prepared.forecasts) == {"forecast"}
        finally:
            pinned.drop_materialized()
    finally:
        reader.close()
        con.disconnect()


def test_prepare_relations_without_forecasts_maps_to_no_columns(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    _, reader = _cuped_warehouse(
        tmp_path, con, columns=_FORECAST_COLUMNS, rows=[], primary="orders", forecasts=None
    )
    try:
        source = reader._source
        orders = next(metric for metric in source.context.metrics if metric.name == "orders")
        pinned, relations = source.pin_sources((orders,))
        try:
            assert source.prepare_relations(relations, (orders,)).forecasts == {}
        finally:
            pinned.drop_materialized()
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    ("replacements", "key"),
    [
        pytest.param([("z", 0, 0), ("c", 0, 0)], ("c", 0, 0), id="outside"),
        pytest.param([("b", 0, 1), ("a", 0, 0)], ("a", 0, 0), id="repeated"),
        pytest.param([], ("b", 1, 0), id="missing"),
    ],
)
def test_forecast_key_refusal_names_least_offending_key(tmp_path, replacements, key):
    from datetime import date

    import polars as pl

    from increment import MetricSpec, from_switchback_frame
    from increment.declarations import Method
    from increment.semantics.design import Randomized

    scheduled = [(unit, cycle, period) for unit in "ab" for cycle in (0, 1) for period in (0, 1)]
    forecast_keys = [*scheduled[:-2], *replacements]
    err, _, _ = _run_cuped_error(
        tmp_path,
        columns=_FORECAST_COLUMNS,
        rows=[_forecast_row(*forecast_key) for forecast_key in forecast_keys],
    )
    assert (err.code, err.context["reason"]) == ("source.frame.switchback.metric", "forecast_keys")
    assert tuple(err.context[field] for field in ("unit", "cycle", "period")) == key

    with pytest.raises(CodedError) as frame_refusal:
        from_switchback_frame(
            pl.DataFrame(
                [
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "arm": "treatment" if (cycle + period) % 2 else "control",
                        "purchase": 1,
                    }
                    for unit, cycle, period in scheduled
                ]
            ),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(
                MetricSpec(
                    name="orders",
                    value_column="purchase",
                    decision_method=Method.cuped(covariates="forecast"),
                ),
            ),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=_assignment(),
            pre_assignment_forecasts=pl.DataFrame(
                [
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": period,
                        "forecast_at": date(2025, 12, 31),
                        "assigned_at": date(2026, 1, 1),
                        "forecast": 1.5,
                    }
                    for unit, cycle, period in forecast_keys
                ]
            ),
        )
    frame_err = frame_refusal.value
    assert (frame_err.code, frame_err.context["reason"]) == (err.code, err.context["reason"])
    # The dataframe route refuses a short table by its row count, before it can name a key.
    if replacements:
        assert set(frame_err.context) == set(err.context)


@pytest.mark.parametrize("name", ["store_id", "cycle", "period", "forecast_at", "assigned_at"])
def test_forecast_column_named_like_a_role_or_clock_column_is_refused(tmp_path, name):
    covariate = {"name": name, "kind": "continuous", "missing": "refuse"}
    err, temp_tables, snapshots = _run_cuped_error(
        tmp_path, columns=_FORECAST_COLUMNS, rows=[], covariate=covariate
    )
    assert (err.code, err.context["reason"]) == (
        "source.frame.switchback.metric",
        "forecast_columns",
    )
    assert temp_tables == []
    assert not any("forecasts" in sql for sql in snapshots)


_CUPED_UNITS = tuple("abcdefghijkl")
_CUPED_CYCLES = 3


def _cuped_law(law: str) -> dict[str, Any]:
    """One randomization law, spelled for the warehouse declaration and the dataframe route."""
    from increment.semantics.assignment import (
        FixedCountOrder,
        IndependentBernoulliOrder,
        SharedScheduleOrder,
    )

    if law == "fixed_count":
        return {
            "periods": 3,
            "declared": {
                "scheme": "fixed_count",
                "treated_periods": 1,
                "independence_unit": "shared_block",
            },
            "frame": FixedCountOrder(treated_periods=1, independence_unit="shared_block"),
            "allocation": {"control": 2 / 3, "treatment": 1 / 3},
            "treated": lambda unit, cycle, period: period == cycle % 3,
        }
    if law == "shared_schedule":
        return {
            "periods": 2,
            "declared": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "frame": SharedScheduleOrder(probability_ct=0.5),
            "allocation": {"control": 0.5, "treatment": 0.5},
            "treated": lambda unit, cycle, period: (cycle + period) % 2 == 1,
        }
    return {
        "periods": 2,
        "declared": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
        "frame": IndependentBernoulliOrder(probability_ct=0.5),
        "allocation": {"control": 0.5, "treatment": 0.5},
        "treated": lambda unit, cycle, period: (unit + cycle + period) % 2 == 1,
    }


def _cuped_forecast(unit: int, cycle: int, period: int, forecast_type: str):
    level = 10 + (unit * 37 + cycle * 17 + period * 11) % 23
    if forecast_type == "BIGINT":
        return level
    if forecast_type == "DECIMAL(12,2)":
        return Decimal(f"{level}.{period}5")
    return float(f"{level}.{period + 1}")


def _sql_literal(value: object) -> str:
    import math

    if value is None:
        return "NULL"
    if isinstance(value, float) and math.isnan(value):
        return "'NaN'::DOUBLE"
    return str(value)


def _cuped_outcome(unit: int, cycle: int, period: int, treated: int) -> tuple[int, int]:
    """Purchase and session counts; the ``unit * cycle`` terms are non-additive so spread is real."""
    purchase = 20 + 2 * unit + cycle + period + 5 * treated + 3 * ((unit * cycle + period) % 4)
    session = 7 + unit + 2 * period + 3 * treated + (unit * cycle) % 3
    return purchase, session


def _cuped_routes(
    tmp_path,
    *,
    law: str,
    forecast_type: str,
    forecast_missing: tuple[tuple[str, int, int], str] | None = None,
    response_missing: tuple[tuple[str, int, int], str] | None = None,
    complete_event_metrics: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one CUPED design through the warehouse and dataframe routes.

    ``forecast_missing`` is ``(key, "null" | "nan")``; ``response_missing`` is ``(key, "absent" |
    "null")``: the key's outcome row is either absent from both routes' data or recorded with a
    NULL purchase. ``complete_event_metrics`` names the metrics whose feed covers every step on
    both routes. Returns each route's readout keyed by metric.
    """
    from datetime import date

    import polars as pl

    from increment import (
        MetricSpec,
        SwitchbackObservationSchedule,
        from_switchback_frame,
        run,
    )
    from increment.declarations import Method
    from increment.semantics.assignment import SwitchbackAssignment, SwitchbackWindow
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan

    ibis = pytest.importorskip("ibis")
    design = _cuped_law(law)
    schedule_rows: list[dict[str, object]] = []
    observations: list[dict[str, object]] = []
    forecasts: list[dict[str, object]] = []
    for unit, cycle in ((u, c) for u in range(len(_CUPED_UNITS)) for c in range(_CUPED_CYCLES)):
        for period in range(design["periods"]):
            store = _CUPED_UNITS[unit]
            key = (store, cycle, period)
            treated = int(design["treated"](unit, cycle, period))
            arm = "treatment" if treated else "control"
            schedule_rows.append({"store_id": store, "cycle": cycle, "period": period, "arm": arm})
            response = None
            if response_missing is not None and response_missing[0] == key:
                response = response_missing[1]
            if response != "absent":
                purchase, session = _cuped_outcome(unit, cycle, period, treated)
                observations.append(
                    {
                        "store_id": store,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "arm": arm,
                        "purchase": None if response == "null" else purchase,
                        "session": session,
                    }
                )
            forecast: object = _cuped_forecast(unit, cycle, period, forecast_type)
            if forecast_missing is not None and forecast_missing[0] == key:
                forecast = None if forecast_missing[1] == "null" else float("nan")
            forecasts.append(
                {
                    "store_id": store,
                    "cycle": cycle,
                    "period": period,
                    "forecast_at": date(2025, 12, 31),
                    "assigned_at": date(2026, 1, 1),
                    "forecast": forecast,
                }
            )

    con = ibis.duckdb.connect()
    declaration = _switchback(
        cycles=_CUPED_CYCLES,
        assignment={
            "periods_per_cycle": design["periods"],
            "sequence": design["declared"],
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store_id",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
        forecasts=_FORECASTS,
        complete_event_metrics=list(complete_event_metrics),
    )
    metrics = [
        {"type": "mean", "name": name, "entity": "store_id", "fact": fact, "aggregation": "sum"}
        for name, fact in (
            ("orders", "purchase"),
            ("orders_adj", "purchase"),
            ("sessions_adj", "session"),
        )
    ]
    experiment, reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=metrics,
        primary=[
            "orders",
            _cuped_primary("orders_adj"),
            _cuped_primary("sessions_adj"),
        ],
        allocation=design["allocation"],
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store_id VARCHAR)")
    con.raw_sql(
        "INSERT INTO analytics.roster VALUES " + ", ".join(f"('{u}')" for u in _CUPED_UNITS)
    )
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        + ", ".join(
            f"('{r['store_id']}', {r['cycle']}, {r['period']}, '{r['arm']}')" for r in schedule_rows
        )
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes (store_id VARCHAR, cycle INTEGER, "
        "period INTEGER, step INTEGER, purchase BIGINT, session BIGINT)"
    )
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES "
        + ", ".join(
            f"('{r['store_id']}', {r['cycle']}, {r['period']}, 0, "
            f"{_sql_literal(r['purchase'])}, {r['session']})"
            for r in observations
        )
    )
    con.raw_sql(
        "CREATE TABLE analytics.forecasts (store_id VARCHAR, cycle INTEGER, period INTEGER, "
        f"forecast_at DATE, assigned_at DATE, forecast {forecast_type})"
    )
    con.raw_sql(
        "INSERT INTO analytics.forecasts VALUES "
        + ", ".join(
            f"('{r['store_id']}', {r['cycle']}, {r['period']}, DATE '2025-12-31', "
            f"DATE '2026-01-01', {_sql_literal(r['forecast'])})"
            for r in forecasts
        )
    )

    cuped = Method.cuped(covariates="forecast")
    frame_assignment = SwitchbackAssignment(
        periods_per_cycle=design["periods"],
        sequence=design["frame"],
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observations),
        unit="store_id",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(
            MetricSpec(name="orders", value_column="purchase"),
            MetricSpec(
                name="orders_adj",
                value_column="purchase",
                decision_method=cuped,
                missing="zero" if "orders_adj" in complete_event_metrics else "error",
            ),
            MetricSpec(name="sessions_adj", value_column="session", decision_method=cuped),
        ),
        identification=Randomized(control_group="control", allocation=design["allocation"]),
        assignment=frame_assignment,
        plan=AnalysisPlan(primary=("orders", "orders_adj", "sessions_adj")),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(schedule_rows),
            units=_CUPED_UNITS,
            cycles=_CUPED_CYCLES,
            complete_event_metrics=complete_event_metrics,
        ),
        pre_assignment_forecasts=pl.DataFrame(forecasts),
    )
    try:
        warehouse = {item.metric: item for item in run(experiment, reader).readout()}
        frame = {item.metric: item for item in run(frame_experiment, frame_reader).readout()}
        return warehouse, frame
    finally:
        frame_reader.close()
        reader.close()
        con.disconnect()


def _cuped_both_routes(tmp_path, *, law: str, forecast_type: str):
    warehouse, frame = _cuped_routes(tmp_path, law=law, forecast_type=forecast_type)
    return warehouse["orders_adj"], frame["orders_adj"]


def _run_with_missing_forecast(tmp_path, missing: str, *, key: tuple[str, int, int]):
    return _cuped_routes(
        tmp_path,
        law="fixed_count",
        forecast_type="DOUBLE",
        forecast_missing=(key, missing),
    )


def _run_with_missing_response(tmp_path, missing: str):
    # A recorded NULL reaches the recorded-NULL branch only for a complete-event metric.
    return _cuped_routes(
        tmp_path,
        law="fixed_count",
        forecast_type="BIGINT",
        response_missing=(("a", 0, 1), missing),
        complete_event_metrics=("orders_adj",) if missing == "null" else (),
    )


@pytest.mark.parametrize("law", ["independent_bernoulli_order", "shared_schedule", "fixed_count"])
@pytest.mark.parametrize("forecast_type", ["BIGINT", "DECIMAL(12,2)", "DOUBLE"])
def test_warehouse_forecast_adjusted_mean_matches_frame_route(tmp_path, law, forecast_type):
    warehouse, frame = _cuped_both_routes(tmp_path, law=law, forecast_type=forecast_type)
    assert warehouse.estimate.value == frame.estimate.value
    assert warehouse.standard_error == pytest.approx(frame.standard_error, rel=1e-12)
    assert warehouse.dof == frame.dof
    assert warehouse.failure_code == frame.failure_code
    assert warehouse.standard_error is not None and warehouse.standard_error > 0
    assert (warehouse.estimate.lb, warehouse.estimate.ub) == pytest.approx(
        (frame.estimate.lb, frame.estimate.ub), rel=1e-12
    )
    assert warehouse.method == frame.method == "switchback_cuped_jackknife_t"


@pytest.mark.parametrize("missing", ["null", "nan"])
def test_missing_forecast_makes_only_cuped_metrics_unavailable(tmp_path, missing):
    warehouse, frame = _run_with_missing_forecast(tmp_path, missing, key=("b", 1, 0))
    for rows in (warehouse, frame):
        for name in ("orders_adj", "sessions_adj"):
            assert rows[name].failure_code == "source.frame.switchback.metric"
            assert rows[name].failure_context["reason"] == "missing_forecast"
            assert rows[name].failure_context["first_missing_key"] == ("b", 1, 0)
            assert rows[name].failure_context["missing_count"] == 1
        assert rows["orders"].estimate is not None and rows["orders"].failure_code is None


@pytest.mark.parametrize("missing", ["absent", "null"])
def test_cuped_metric_with_missing_response_has_same_unavailable_row_on_both_routes(
    tmp_path, missing
):
    warehouse, frame = _run_with_missing_response(tmp_path, missing)
    for field in ("failure_code", "failure_context", "forecast_column"):
        assert getattr(warehouse["orders_adj"], field) == getattr(frame["orders_adj"], field)
    row = warehouse["orders_adj"]
    assert row.failure_code == "source.frame.switchback.response_unobserved"
    assert dict(row.failure_context)["missing_count"] == 1
    assert row.forecast_column == "forecast"
    assert row.estimate is None


_WINDOW_SEQUENCE = {
    "scheme": "bernoulli_window",
    "probability_treated": 0.5,
    "independence_unit": "unit_cycle",
}


def _window_switchback(
    *,
    washout_steps: int = 0,
    observation_steps: int = 1,
    carryover_order: int = 0,
    burnout_steps: int = 0,
    **changes: object,
) -> dict[str, object]:
    return _switchback(
        assignment={
            "sequence": _WINDOW_SEQUENCE,
            "window": {
                "washout_steps": washout_steps,
                "observation_steps": observation_steps,
                "carryover_order": carryover_order,
                "burnout_steps": burnout_steps,
            },
        },
        **changes,
    )


def test_null_period_refuses_for_other_laws():
    with pytest.raises(CodedError) as caught:
        SwitchbackDeclaration.model_validate(_switchback(columns={"period": None}))
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.columns",
        "period_required",
    )
    assert caught.value.context["field"] == "period"
    assert caught.value.context["scheme"] == "independent_bernoulli_order"


@pytest.mark.parametrize(
    ("washout_steps", "observation_steps", "carryover_order"),
    [(0, 2, 0), (1, 1, 0), (0, 2, 1)],
)
def test_null_step_refuses_unless_each_window_has_one_step(
    washout_steps, observation_steps, carryover_order
):
    with pytest.raises(CodedError) as caught:
        SwitchbackDeclaration.model_validate(
            _window_switchback(
                washout_steps=washout_steps,
                observation_steps=observation_steps,
                carryover_order=carryover_order,
                columns={"step": None},
            )
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.columns",
        "step_required",
    )
    assert caught.value.context["field"] == "step"
    assert caught.value.context["scheme"] == "bernoulli_window"


def test_null_step_refuses_when_burnout_is_one():
    with pytest.raises(CodedError) as caught:
        SwitchbackDeclaration.model_validate(
            _window_switchback(burnout_steps=1, columns={"step": None})
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.columns",
        "step_required",
    )
    assert caught.value.context["scheme"] == "bernoulli_window"


def test_null_period_and_step_are_accepted_for_one_step_window_law():
    declaration = SwitchbackDeclaration.model_validate(
        _window_switchback(columns={"period": None, "step": None})
    )
    assert (declaration.period_column, declaration.step_column) == (None, None)


def test_omitted_roles_keep_the_default_column_names():
    declared = SwitchbackDeclaration.model_validate(
        _switchback(columns={"unit": "store_id", "cycle": "window", "group": "arm"})
    )
    assert (declared.period_column, declared.step_column) == ("period", "step")
    bare = SwitchbackDeclaration.model_validate(_switchback())
    assert (bare.period_column, bare.step_column) == ("period", "step")


def test_null_roles_dump_as_written_and_omitted_roles_dump_unchanged():
    nulled = SwitchbackDeclaration.model_validate(
        _window_switchback(columns={"period": None, "step": None})
    ).model_dump(mode="json")
    assert nulled["columns"]["period"] is None
    assert nulled["columns"]["step"] is None
    omitted = SwitchbackDeclaration.model_validate(
        _switchback(columns={"unit": "store_id", "cycle": "window", "group": "arm"})
    ).model_dump(mode="json")
    assert omitted["columns"] == {
        "unit": "store_id",
        "cycle": "window",
        "period": "period",
        "step": "step",
        "group": "arm",
    }
    assert "columns" not in SwitchbackDeclaration.model_validate(_switchback()).model_dump(
        mode="json"
    )


_GUIDE_DELIVERY_FEE_DESIGN = {
    "mechanism": "switchback",
    "assignment": {
        "sequence": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
        "window": {"washout_steps": 0, "observation_steps": 1},
    },
    "cycles": 4,
    "roster": "analytics.stores",
    "schedule": "analytics.switchback_log",
    "observations": "analytics.order_steps",
    "columns": {"unit": "store_id", "group": "arm"},
    "complete_event_metrics": ["orders"],
}
_BASE_DELIVERY_FEE_DUMP = {
    "mechanism": "switchback",
    "assignment": {
        "kind": "switchback",
        "periods_per_cycle": 2,
        "sequence": {
            "scheme": "independent_bernoulli_order",
            "probability_ct": 0.5,
            "independence_unit": "unit_cycle",
        },
        "window": {"washout_steps": 0, "observation_steps": 1, "carryover_order": 0},
    },
    "cycles": 4,
    "roster": {"catalog": None, "schema": "analytics", "name": "stores"},
    "schedule": {"catalog": None, "schema": "analytics", "name": "switchback_log"},
    "observations": {"catalog": None, "schema": "analytics", "name": "order_steps"},
    "columns": {
        "unit": "store_id",
        "cycle": "cycle",
        "period": "period",
        "step": "step",
        "group": "arm",
    },
    "complete_event_metrics": ["orders"],
}


def test_existing_switchback_declaration_dump_is_unchanged():
    declaration = SwitchbackDeclaration.model_validate(_GUIDE_DELIVERY_FEE_DESIGN)
    assert declaration.model_dump(mode="json") == _BASE_DELIVERY_FEE_DUMP


_CALENDAR_COLUMNS = {"unit": "store_id", "group": "arm", "timestamp": "ordered_at"}
_CALENDAR_RELATIONS = {"roster": "main.stores", "schedule": "main.log"}
_OCCURRENCE_COUNT = [
    {
        "type": "mean",
        "name": "orders",
        "entity": "store_id",
        "fact": "exposure",
        "aggregation": "count",
    }
]


def _calendar_switchback(*, calendar=_CALENDAR, columns=None, **changes):
    return _switchback(
        assignment={
            "sequence": {"scheme": "independent_bernoulli_order"},
            "window": {"washout_steps": 0, "observation_steps": 1},
            "calendar": calendar,
        },
        columns=_CALENDAR_COLUMNS if columns is None else columns,
        **changes,
    )


def _create_calendar_schedule(con) -> None:
    con.raw_sql("CREATE TABLE main.stores (store_id VARCHAR)")
    con.raw_sql("INSERT INTO main.stores VALUES ('a')")
    con.raw_sql(
        "CREATE TABLE main.log (store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql("INSERT INTO main.log VALUES ('a', 1, 1, 'control'), ('a', 2, 1, 'treatment')")


def test_timestamp_role_is_omitted_from_json_when_unset():
    declaration = SwitchbackDeclaration.model_validate(
        _switchback(columns={"unit": "store_id", "cycle": "window", "group": "arm"})
    )
    assert "timestamp" not in declaration.model_dump(mode="json")["columns"]


@pytest.mark.parametrize(
    ("design", "reason"),
    [
        (_switchback(columns=_CALENDAR_COLUMNS), "timestamp_without_calendar"),
        (
            _calendar_switchback(columns={**_CALENDAR_COLUMNS, "step": "step"}),
            "step_with_calendar",
        ),
    ],
    ids=("timestamp-without-calendar", "explicit-step-with-calendar"),
)
def test_calendar_roles_refuse_on_load(design, reason):
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(design)
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.columns",
        reason,
    )


def test_calendar_declaration_accepts_an_omitted_or_null_step_role():
    SwitchbackDeclaration.model_validate(_calendar_switchback())
    SwitchbackDeclaration.model_validate(
        _calendar_switchback(columns={**_CALENDAR_COLUMNS, "step": None})
    )


def test_calendar_omitted_step_dumps_and_revalidates_as_null():
    omitted = SwitchbackDeclaration.model_validate(_calendar_switchback())
    null = SwitchbackDeclaration.model_validate(
        _calendar_switchback(columns={**_CALENDAR_COLUMNS, "step": None})
    )
    dumped = omitted.model_dump(mode="json", by_alias=True)
    assert dumped == null.model_dump(mode="json", by_alias=True)
    revalidated = SwitchbackDeclaration.model_validate(dumped)
    assert revalidated.model_dump(mode="json", by_alias=True) == dumped


def test_calendar_group_on_the_effective_timestamp_column_refuses_overlap():
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration.model_validate(
            _calendar_switchback(columns={"unit": "store_id", "group": "timestamp"})
        )
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "overlapping_roles"


def test_calendar_does_not_count_the_unused_step_role():
    SwitchbackDeclaration.model_validate(
        _calendar_switchback(columns={"unit": "store_id", "group": "step"})
    )


_COUNT_ON_VALUED_FACT = [
    {
        "type": "mean",
        "name": "orders",
        "entity": "store_id",
        "fact": "purchase",
        "aggregation": "count",
    }
]
_MAX_ON_OCCURRENCE_FACT = [
    {
        "type": "mean",
        "name": "orders",
        "entity": "store_id",
        "fact": "exposure",
        "aggregation": "max",
    }
]

_SUM_ON_OCCURRENCE_FACT = [
    {
        "type": "mean",
        "name": "orders",
        "entity": "store_id",
        "fact": "exposure",
        "aggregation": "sum",
    }
]


@pytest.mark.parametrize(
    "metrics",
    [_COUNT_ON_VALUED_FACT, _MAX_ON_OCCURRENCE_FACT, _SUM_ON_OCCURRENCE_FACT],
    ids=("count_on_valued_fact", "max_on_occurrence_fact", "sum_on_occurrence_fact"),
)
def test_calendar_admits_only_occurrence_counts(tmp_path, metrics):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        with pytest.raises(CodedError) as raised:
            _bind(tmp_path, con, _calendar_switchback(), metrics=metrics)
        assert raised.value.code == "source.frame.switchback.metric"
        assert raised.value.context["reason"] == "unsupported_measure"
    finally:
        con.disconnect()


def test_calendar_horizon_past_the_last_instant_refuses_on_load(tmp_path):
    design = _calendar_switchback(
        cycles=100, calendar={"start": "9999-12-01T00:00:00Z", "step": "P1D"}
    )
    error = _load_error(tmp_path, _definitions(switchback=design))
    assert error.code == "source.frame.switchback.observation_design"
    assert error.context["field"] == "cycles"


@pytest.mark.parametrize("calendar", [True, False])
def test_occurrence_count_is_admitted_only_with_a_calendar(tmp_path, calendar):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        if not calendar:
            with pytest.raises(CodedError) as raised:
                _bind(
                    tmp_path,
                    con,
                    _switchback(columns={"unit": "store_id", "group": "arm"}),
                    metrics=_OCCURRENCE_COUNT,
                )
            assert raised.value.code == "source.frame.switchback.metric"
            assert raised.value.context["reason"] == "unsupported_measure"
            return
        _, reader = _bind(tmp_path, con, _calendar_switchback(), metrics=_OCCURRENCE_COUNT)
        reader.close()
    finally:
        con.disconnect()


@pytest.mark.parametrize(
    ("timestamp_type", "timestamp_value"),
    [("DATE", "2026-03-02"), ("VARCHAR", "2026-03-02T08:00:00Z")],
    ids=("date", "text"),
)
def test_non_timestamp_event_column_refuses_before_capture(
    tmp_path, timestamp_type, timestamp_value
):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    _create_calendar_schedule(con)
    con.raw_sql(
        f"CREATE TABLE main.orders (store_id VARCHAR, ordered_at {timestamp_type}, purchase BIGINT)"
    )
    con.raw_sql(f"INSERT INTO main.orders VALUES ('a', '{timestamp_value}', 1)")
    experiment, reader = _bind(
        tmp_path,
        con,
        _calendar_switchback(observations="main.orders", **_CALENDAR_RELATIONS),
    )
    try:
        from increment import run

        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert (raised.value.code, raised.value.context["reason"]) == (
            "source.frame.switchback.calendar",
            "not_a_timestamp",
        )
        assert (
            con.raw_sql("SELECT table_name FROM duckdb_tables() WHERE temporary").fetchall() == []
        )
    finally:
        reader.close()
        con.disconnect()


def test_missing_event_time_column_refuses_before_capture(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    _create_calendar_schedule(con)
    con.raw_sql("CREATE TABLE main.orders (store_id VARCHAR, purchase BIGINT)")
    experiment, reader = _bind(
        tmp_path,
        con,
        _calendar_switchback(observations="main.orders", **_CALENDAR_RELATIONS),
    )
    try:
        from increment import run

        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert (
            raised.value.code,
            raised.value.context["reason"],
            raised.value.context["field"],
            raised.value.context["missing"],
        ) == (
            "source.frame.switchback.columns",
            "missing_columns",
            "observations",
            ("ordered_at",),
        )
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.parametrize(
    "columns",
    [_CALENDAR_COLUMNS, {**_CALENDAR_COLUMNS, "step": None}],
    ids=("step-omitted", "step-null"),
)
def test_warehouse_calendar_places_events_then_refuses_an_unscheduled_cell(tmp_path, columns):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    _create_calendar_schedule(con)
    con.raw_sql(
        "CREATE TABLE main.orders (store_id VARCHAR, ordered_at TIMESTAMPTZ, purchase BIGINT)"
    )
    con.raw_sql("INSERT INTO main.orders VALUES ('a', '2026-03-02T08:00:00Z', 1)")
    experiment, reader = _bind(
        tmp_path,
        con,
        _calendar_switchback(observations="main.orders", columns=columns, **_CALENDAR_RELATIONS),
    )
    try:
        from increment import run

        # The event at the start lands in cycle 0, period 0; the schedule has no such cell.
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert (raised.value.code, raised.value.context["reason"]) == (
            "source.frame.switchback.schedule",
            "off_schedule_assignment",
        )
    finally:
        reader.close()
        con.disconnect()


# Warehouse events placed on the calendar match the dataframe route.

_START = datetime(2026, 3, 2, 8, tzinfo=UTC)
_CALENDAR_PARITY = {"start": "2026-03-02T08:00:00Z", "step": "PT1H"}
_LAW_SEQUENCES = {
    "independent_bernoulli_order": {"scheme": "independent_bernoulli_order"},
    "shared_schedule": {"scheme": "shared_schedule", "probability_ct": 0.5},
    "fixed_count": {
        "scheme": "fixed_count",
        "treated_periods": 1,
        "independence_unit": "unit_cycle",
    },
    "bernoulli_window": {
        "scheme": "bernoulli_window",
        "probability_treated": 0.5,
        "independence_unit": "unit_cycle",
    },
}
_LAWS = tuple(_LAW_SEQUENCES)


def _periods(law: str) -> int:
    if law == "fixed_count":
        return 3
    return 1 if law == "bernoulli_window" else 2


def _allocation(law: str) -> dict[str, float]:
    if law == "fixed_count":
        return {"control": 2 / 3, "treatment": 1 / 3}
    return {"control": 0.5, "treatment": 0.5}


def _cycles(law: str) -> int:
    """A bernoulli_window unit needs four windows for two treated and two control."""
    return 4 if law == "bernoulli_window" else 2


def _horizon_end(law: str) -> datetime:
    return _START + timedelta(hours=_cycles(law) * 3 * _periods(law))


def _frame_assignment(law: str) -> Any:
    from increment.semantics.assignment import (
        BernoulliWindowOrder,
        FixedCountOrder,
        IndependentBernoulliOrder,
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackCalendar,
        SwitchbackWindow,
    )

    sequence = {
        "independent_bernoulli_order": IndependentBernoulliOrder(),
        "shared_schedule": SharedScheduleOrder(probability_ct=0.5),
        "fixed_count": FixedCountOrder(treated_periods=1, independence_unit="unit_cycle"),
        "bernoulli_window": BernoulliWindowOrder(
            probability_treated=0.5, independence_unit="unit_cycle"
        ),
    }[law]
    return SwitchbackAssignment(
        sequence=sequence,
        window=SwitchbackWindow(washout_steps=1, observation_steps=2),
        periods_per_cycle=_periods(law),
        calendar=SwitchbackCalendar(start=_START, step=timedelta(hours=1)),
    )


def _arm(law: str, store: str, cycle: int, period: int) -> str:
    if law == "fixed_count":
        treated = (cycle + int(store == "b")) % _periods(law)
        return "treatment" if period == treated else "control"
    first, second = (
        ("control", "treatment") if (cycle + period) % 2 == 0 else ("treatment", "control")
    )
    return first if law == "shared_schedule" or store == "a" else second


def _schedule_rows(law: str, stores: Sequence[str] = ("a", "b")) -> list[dict[str, object]]:
    return [
        {"store": store, "cycle": cycle, "period": period, "arm": _arm(law, store, cycle, period)}
        for store in stores
        for cycle in range(_cycles(law))
        for period in range(_periods(law))
    ]


def _rows(events: Sequence[tuple[Any, ...]]) -> list[tuple[str, datetime | None, int]]:
    """Normalize ``(store, instant)`` and ``(store, instant, value)`` rows to triples."""
    return [(event[0], event[1], event[2] if len(event) == 3 else 1) for event in events]


def _dense_events(
    law: str = "independent_bernoulli_order",
    *,
    drop: tuple[str, int, int, int] | None = None,
    values: dict[tuple[str, int, int, int], int] | None = None,
    counts: dict[tuple[str, int, int, int], int] | None = None,
    silent: tuple[str, int, int] | None = None,
) -> list[tuple[str, datetime, int]]:
    """One event per retained step of every period; step 0 is washout and gets none.

    The event for ``(store, cycle, period, step)`` falls at hour
    ``3 * periods * cycle + 3 * period + step``, five minutes into that hour.
    """
    periods = _periods(law)
    values = values or {}
    counts = counts or {}
    events = []
    for store in ("a", "b"):
        for cycle in range(_cycles(law)):
            for period in range(periods):
                for step in (1, 2):
                    key = (store, cycle, period, step)
                    if key == drop or key[:3] == silent:
                        continue
                    index = 3 * periods * cycle + 3 * period + step
                    for k in range(counts.get(key, 1)):
                        at = _START + timedelta(hours=index, minutes=10 * k + 5)
                        events.append((store, at, values.get(key, 1)))
    return events


def _boundary_events(law: str = "independent_bernoulli_order") -> list[tuple[str, datetime]]:
    """Microsecond-precision events at the horizon edges and at the 3-hour period boundary.

    One event before the horizon, five inside (the start, one microsecond before and at the
    period boundary, 7.5 hours in, and one microsecond before the end), and one at the end.
    """
    end = _horizon_end(law)
    micro = timedelta(microseconds=1)
    return [
        ("a", _START),
        ("a", _START + timedelta(hours=3) - micro),
        ("a", _START + timedelta(hours=3)),
        ("b", _START + timedelta(hours=7, minutes=30)),
        ("b", end - micro),
        ("a", _START - micro),
        ("b", end),
    ]


def _sql_instant(at: datetime, column_type: str) -> str:
    if column_type == "TIMESTAMP":
        return f"TIMESTAMP '{at.replace(tzinfo=None).isoformat(sep=' ')}'"
    return f"TIMESTAMPTZ '{at.isoformat()}'"


def _calendar_forecast_rows(
    law: str, forecast_type: str, stores: Sequence[str]
) -> list[dict[str, object]]:
    """Pre-assignment forecasts for every store, cycle and period of ``law``, keyed by ``store``."""
    from datetime import date

    return [
        {
            "store": store,
            "cycle": cycle,
            "period": period,
            "forecast_at": date(2025, 12, 31),
            "assigned_at": date(2026, 1, 1),
            "forecast": _cuped_forecast(index, cycle, period, forecast_type),
        }
        for index, store in enumerate(stores)
        for cycle in range(_cycles(law))
        for period in range(_periods(law))
    ]


def _warehouse_setup(
    tmp_path,
    *,
    law: str,
    events: Sequence[tuple[Any, ...]],
    column_type: str = "TIMESTAMPTZ",
    complete: bool = True,
    metrics: Sequence[str] = ("orders",),
    occurrence: bool = False,
    extra_columns: Sequence[str] = (),
    forecast_type: str | None = None,
    stores: Sequence[str] = ("a", "b"),
    omit_allocation: bool = False,
    value_column: str = "order_count",
) -> tuple[Any, Any]:
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    con.raw_sql("CREATE TABLE main.stores (store_id VARCHAR)")
    con.raw_sql("INSERT INTO main.stores VALUES " + ", ".join(f"('{s}')" for s in stores))
    con.raw_sql(
        "CREATE TABLE main.log (store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    for row in _schedule_rows(law, stores):
        con.raw_sql(
            f"INSERT INTO main.log VALUES ('{row['store']}', {row['cycle']}, "
            f"{row['period']}, '{row['arm']}')"
        )
    extra_ddl = "".join(f", {name} BIGINT" for name in extra_columns)
    con.raw_sql(
        "CREATE TABLE main.orders "
        f"(store_id VARCHAR, ordered_at {column_type}, {value_column} BIGINT{extra_ddl})"
    )
    names = ["store_id", "ordered_at", value_column, *extra_columns]
    for store, at, value in _rows(events):
        stamp = "NULL" if at is None else _sql_instant(at, column_type)
        cells = [f"'{store}'", stamp, str(value), *("0" for _ in extra_columns)]
        con.raw_sql(f"INSERT INTO main.orders ({', '.join(names)}) VALUES ({', '.join(cells)})")
    catalogue = {
        "orders": {
            "type": "mean",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        "ordered": {
            "type": "conversion",
            "name": "ordered",
            "entity": "store_id",
            "fact": "purchase",
        },
        "events": {**_OCCURRENCE_COUNT[0], "name": "events"},
    }
    definitions = _OCCURRENCE_COUNT if occurrence else [catalogue[name] for name in metrics]
    changes = {"complete_event_metrics": [d["name"] for d in definitions]} if complete else {}
    if forecast_type is not None:
        con.raw_sql(
            "CREATE TABLE main.forecasts (store_id VARCHAR, cycle INTEGER, period INTEGER, "
            f"forecast_at DATE, assigned_at DATE, forecast {forecast_type})"
        )
        for row in _calendar_forecast_rows(law, forecast_type, stores):
            con.raw_sql(
                f"INSERT INTO main.forecasts VALUES ('{row['store']}', {row['cycle']}, "
                f"{row['period']}, DATE '2025-12-31', DATE '2026-01-01', "
                f"{_sql_literal(row['forecast'])})"
            )
        changes["forecasts"] = "main.forecasts"
    declaration = _switchback(
        assignment={
            "sequence": _LAW_SEQUENCES[law],
            "window": {"washout_steps": 1, "observation_steps": 2},
            "periods_per_cycle": _periods(law),
            "calendar": _CALENDAR_PARITY,
        },
        columns=_CALENDAR_COLUMNS,
        cycles=_cycles(law),
        roster="main.stores",
        schedule="main.log",
        observations="main.orders",
        **changes,
    )
    return _bind(
        tmp_path,
        con,
        declaration,
        metrics=definitions,
        fact_column=value_column,
        primary=(
            [_cuped_primary("orders")]
            if forecast_type is not None
            else [d["name"] for d in definitions]
        ),
        allocation=_allocation(law),
        omit_allocation=omit_allocation,
    )


def _frame_events(
    events: Sequence[tuple[Any, ...]],
    *,
    column_type: str,
    occurrence: bool = False,
    extra_columns: Sequence[str] = (),
) -> Any:
    import polars as pl

    rows = _rows(events)
    if column_type == "TIMESTAMP":
        stamps = [None if at is None else at.replace(tzinfo=None) for _, at, _ in rows]
        dtype = pl.Datetime("us")
    else:
        stamps = [at for _, at, _ in rows]
        dtype = pl.Datetime("us", "UTC")
    columns: dict[str, Any] = {
        "store": [store for store, _, _ in rows],
        "at": pl.Series("at", stamps, dtype=dtype),
    }
    if occurrence:
        columns["orders"] = [1] * len(rows)
    else:
        columns["order_count"] = [value for _, _, value in rows]
    for name in extra_columns:
        columns[name] = [0] * len(rows)
    return pl.DataFrame(columns)


def _frame_setup(
    *,
    law: str,
    events: Sequence[tuple[Any, ...]],
    column_type: str = "TIMESTAMPTZ",
    complete: bool = True,
    metrics: Sequence[str] = ("orders",),
    occurrence: bool = False,
    extra_columns: Sequence[str] = (),
    forecast_type: str | None = None,
    stores: Sequence[str] = ("a", "b"),
) -> tuple[Any, Any]:
    import polars as pl

    from increment import SwitchbackObservationSchedule, from_switchback_frame
    from increment.declarations import Method
    from increment.frame import MetricSpec
    from increment.semantics.design import Randomized

    frame = _frame_events(
        events, column_type=column_type, occurrence=occurrence, extra_columns=extra_columns
    )
    missing = "zero" if complete else "error"
    if occurrence:
        specs = [MetricSpec(name="orders", type="mean", value_column="orders", missing=missing)]
    else:
        method = Method.cuped(covariates="forecast") if forecast_type is not None else None
        specs = [
            MetricSpec(
                name=name,
                type="conversion" if name == "ordered" else "mean",
                value_column="order_count",
                missing=missing,
                decision_method=method,
            )
            for name in metrics
        ]
    schedule = SwitchbackObservationSchedule(
        assignments=pl.DataFrame(_schedule_rows(law, stores)),
        units=tuple(stores),
        cycles=_cycles(law),
        complete_event_metrics=tuple(spec.name for spec in specs) if complete else (),
    )
    return from_switchback_frame(
        frame,
        unit="store",
        cycle="cycle",
        period="period",
        group="arm",
        timestamp="at",
        metrics=tuple(specs),
        identification=Randomized(control_group="control", allocation=_allocation(law)),
        assignment=_frame_assignment(law),
        schedule=schedule,
        pre_assignment_forecasts=(
            None
            if forecast_type is None
            else pl.DataFrame(_calendar_forecast_rows(law, forecast_type, stores))
        ),
    )


def _readout(experiment: Any, reader: Any) -> dict[str, Any]:
    from tests.analysis_factory import view_readout

    # Parity compares point estimates; these fixtures are below the 40-window
    # reliability threshold by design, so the interval warning is expected.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IncrementWarning)
            return {row.metric: row for row in view_readout(experiment, reader)}
    finally:
        reader.close()


def _error_of(call: Any) -> CodedError:
    with pytest.raises(CodedError) as raised:
        call()
    return raised.value


def _instant_text(value: object) -> object:
    return value.isoformat().replace("+00:00", "Z") if isinstance(value, datetime) else value


@pytest.mark.parametrize("column_type", ["TIMESTAMPTZ", "TIMESTAMP"])
@pytest.mark.parametrize("law", _LAWS)
def test_calendar_placement_matches_frame_route(tmp_path, law, column_type):
    events = _dense_events(law) + _boundary_events(law)
    warehouse = _readout(
        *_warehouse_setup(tmp_path, law=law, events=events, column_type=column_type)
    )
    frame = _readout(*_frame_setup(law=law, events=events, column_type=column_type))
    warehouse_orders, frame_orders = warehouse["orders"], frame["orders"]
    assert warehouse_orders.estimate.value == pytest.approx(frame_orders.estimate.value)
    assert warehouse_orders.standard_error == pytest.approx(frame_orders.standard_error, rel=1e-12)
    assert warehouse_orders.dof == frame_orders.dof


@pytest.mark.parametrize("forecast_type", ["BIGINT", "DOUBLE"])
def test_warehouse_calendar_forecast_adjusted_mean_matches_frame_route(tmp_path, forecast_type):
    law = "independent_bernoulli_order"
    stores = tuple("abcdefghijkl")
    events = [
        (store, at, 1 + (index + at.hour) % 5)
        for index, store in enumerate(stores)
        for s, at, _ in _dense_events(law)
        if s == "a"
    ]
    warehouse = _readout(
        *_warehouse_setup(
            tmp_path, law=law, events=events, forecast_type=forecast_type, stores=stores
        )
    )
    frame = _readout(
        *_frame_setup(law=law, events=events, forecast_type=forecast_type, stores=stores)
    )
    warehouse_orders, frame_orders = warehouse["orders"], frame["orders"]
    assert warehouse_orders.method == frame_orders.method == "switchback_cuped_jackknife_t"
    assert warehouse_orders.estimate.value == pytest.approx(frame_orders.estimate.value)
    assert warehouse_orders.standard_error == pytest.approx(frame_orders.standard_error, rel=1e-12)
    assert warehouse_orders.dof == frame_orders.dof


def _warehouse_horizon(tmp_path, monkeypatch, events):
    from increment.query.switchback_source import SwitchbackWarehouseSource

    seen = []
    original = SwitchbackWarehouseSource._check_horizon

    def record(self, pinned):
        horizon = original(self, pinned)
        seen.append(horizon)
        return horizon

    monkeypatch.setattr(SwitchbackWarehouseSource, "_check_horizon", record)
    _readout(*_warehouse_setup(tmp_path, law="independent_bernoulli_order", events=events))
    return seen[-1]


def _frame_horizon(events):
    import narwhals as nw

    from increment._frame_switchback_calendar import place_events

    frame = _frame_events(events, column_type="TIMESTAMPTZ")
    _, horizon = place_events(
        nw.from_native(frame),
        timestamp="at",
        assignment=_frame_assignment("independent_bernoulli_order"),
        cycles=2,
        cycle="cycle",
        period="period",
        step="step",
    )
    return horizon


def test_warehouse_horizon_counts_match_frame_route(tmp_path, monkeypatch):
    from increment._frame_switchback_calendar import EventHorizon

    events = _dense_events() + _boundary_events()
    expected = EventHorizon(before_start=1, inside=len(_dense_events()) + 5, after_end=1)
    assert _warehouse_horizon(tmp_path, monkeypatch, events) == expected
    assert _frame_horizon(events) == expected


def test_missing_step_has_the_same_first_key_on_both_routes(tmp_path):
    events = _dense_events(drop=("b", 1, 0, 1))
    warehouse = _readout(
        *_warehouse_setup(
            tmp_path, law="independent_bernoulli_order", events=events, complete=False
        )
    )
    frame = _readout(
        *_frame_setup(law="independent_bernoulli_order", events=events, complete=False)
    )
    assert (
        warehouse["orders"].failure_context["first_missing_key"]
        == frame["orders"].failure_context["first_missing_key"]
        == ("b", 1, 0, 1)
    )


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        (_dense_events() + [("a", None, 1)], "null_timestamp"),
        ([("a", _START - timedelta(hours=1), 1)], "no_events_in_horizon"),
    ],
    ids=("null_timestamp", "no_events_in_horizon"),
)
def test_unplaceable_warehouse_events_refuse_before_outcome_reads(
    tmp_path, monkeypatch, events, reason
):
    from increment.query.switchback_source import SwitchbackWarehouseSource

    reads: list[int] = []
    original = SwitchbackWarehouseSource.contrast_stats_for_relations

    def count(self, *args, **kwargs):
        reads.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SwitchbackWarehouseSource, "contrast_stats_for_relations", count)
    warehouse = _error_of(
        lambda: _readout(
            *_warehouse_setup(tmp_path, law="independent_bernoulli_order", events=events)
        )
    )
    frame = _error_of(
        lambda: _readout(*_frame_setup(law="independent_bernoulli_order", events=events))
    )
    assert warehouse.code == frame.code
    # Each route names its own timestamp column; every other refusal field must match.
    warehouse_context = {k: v for k, v in warehouse.context.items() if k != "column"}
    frame_context = {k: v for k, v in frame.context.items() if k != "column"}
    assert warehouse_context == frame_context
    assert warehouse.context["reason"] == reason
    assert reads == []


def _capture(tmp_path, monkeypatch, *, events, assignment_only=False, extra_columns=()):
    """Run one readout and record each capture's relation columns and pinned rows."""
    from increment.workflows import assignment_diagnostic

    experiment, reader = _warehouse_setup(
        tmp_path, law="independent_bernoulli_order", events=events, extra_columns=extra_columns
    )
    session = reader._source._session
    original = session.pin_sources
    columns: dict[str, tuple[str, ...]] = {}
    rows: dict[str, list[dict[str, Any]]] = {}

    def record(queries, **kwargs):
        pinned = original(queries, **kwargs)
        for name, relation in (kwargs.get("extra_relations") or {}).items():
            columns[name] = tuple(relation.columns)
            rows[name] = pinned.source_sql(name).to_pyarrow().to_pylist()
        return pinned

    monkeypatch.setattr(session, "pin_sources", record)
    if assignment_only:
        try:
            assignment_diagnostic(experiment, reader)
        finally:
            reader.close()
    else:
        _readout(experiment, reader)
    return columns, rows


def test_calendar_capture_projects_unit_time_and_requested_facts(tmp_path, monkeypatch):
    columns, _ = _capture(
        tmp_path,
        monkeypatch,
        events=_dense_events() + _boundary_events(),
        extra_columns=("unused",),
    )
    assert columns["switchback:observations"] == ("store_id", "ordered_at", "order_count")


def test_capture_holds_only_the_horizon(tmp_path, monkeypatch):
    dense = _dense_events()
    _, rows = _capture(tmp_path, monkeypatch, events=dense + _boundary_events())
    times = [row["ordered_at"] for row in rows["switchback:observations"]]
    assert len(times) == len(dense) + 5
    assert all(_START <= at < _horizon_end("independent_bernoulli_order") for at in times)
    assert rows["switchback:event_horizon"] == [
        {
            "null_events": 0,
            "events_before_start": 1,
            "events_inside": len(dense) + 5,
            "events_after_end": 1,
        }
    ]


def test_assignment_only_read_captures_counts_and_no_event_rows(tmp_path, monkeypatch):
    columns, rows = _capture(
        tmp_path,
        monkeypatch,
        events=_dense_events() + _boundary_events(),
        assignment_only=True,
    )
    assert "switchback:observations" not in columns
    assert "switchback:event_horizon" in columns
    assert len(rows["switchback:event_horizon"]) == 1


def test_all_events_outside_the_horizon_refuse_alike_on_both_routes(tmp_path):
    from increment.workflows import assignment_diagnostic

    end = _horizon_end("independent_bernoulli_order")
    events = [("a", _START - timedelta(hours=1), 1), ("b", end + timedelta(hours=1), 1)]
    warehouse = _error_of(
        lambda: assignment_diagnostic(
            *_warehouse_setup(tmp_path, law="independent_bernoulli_order", events=events)
        )
    )
    frame = _error_of(
        lambda: assignment_diagnostic(
            *_frame_setup(law="independent_bernoulli_order", events=events)
        )
    )
    assert warehouse.code == frame.code
    assert dict(warehouse.context) == dict(frame.context)
    assert warehouse.context["reason"] == "no_events_in_horizon"
    for route in (warehouse, frame):
        assert route.context["events_before_start"] == 1
        assert route.context["events_after_end"] == 1
        assert _instant_text(route.context["horizon_start"]) == "2026-03-02T08:00:00Z"
        assert _instant_text(route.context["horizon_end"]) == "2026-03-02T20:00:00Z"


def test_conversion_and_count_on_one_column_match_across_routes(tmp_path):
    events = _dense_events(values={("a", 0, 1, 2): 2}, silent=("b", 1, 0))
    metrics = ("orders", "ordered")
    warehouse = _readout(
        *_warehouse_setup(
            tmp_path, law="independent_bernoulli_order", events=events, metrics=metrics
        )
    )
    frame = _readout(
        *_frame_setup(law="independent_bernoulli_order", events=events, metrics=metrics)
    )
    for name in metrics:
        assert warehouse[name].failure_code is None
        assert frame[name].failure_code is None
        assert warehouse[name].estimate.value == pytest.approx(frame[name].estimate.value)
        assert warehouse[name].standard_error == pytest.approx(
            frame[name].standard_error, rel=1e-12
        )
        assert warehouse[name].dof == frame[name].dof
    assert warehouse["ordered"].standard_error > 0


def test_occurrence_count_matches_a_constant_frame_column(tmp_path):
    events = _dense_events(counts={("b", 1, 1, 2): 3})
    warehouse = _readout(
        *_warehouse_setup(
            tmp_path, law="independent_bernoulli_order", events=events, occurrence=True
        )
    )
    frame = _readout(
        *_frame_setup(law="independent_bernoulli_order", events=events, occurrence=True)
    )
    warehouse_orders, frame_orders = warehouse["orders"], frame["orders"]
    assert warehouse_orders.estimate.value == pytest.approx(frame_orders.estimate.value)
    assert warehouse_orders.standard_error == pytest.approx(frame_orders.standard_error, rel=1e-12)
    assert warehouse_orders.dof == frame_orders.dof


def test_value_column_named_like_the_event_count_keeps_its_own_sum(tmp_path):
    # Store b's treated period of cycle 1 totals 1 + 5 = 6 against 2 in control; the other three
    # cycles tie. Its delta of 4 over four cycles gives 1; every period has two events, giving 0.
    rows = _readout(
        *_warehouse_setup(
            tmp_path,
            law="independent_bernoulli_order",
            events=_dense_events(values={("b", 1, 1, 2): 5}),
            metrics=("orders", "events"),
            value_column="__events",
        )
    )
    assert rows["orders"].estimate.value == pytest.approx(1.0)
    assert rows["events"].estimate.value == pytest.approx(0.0)


def test_warehouse_burnout_rows_match_frame_route(tmp_path):
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, SwitchbackObservationSchedule, from_switchback_frame, run
    from increment.semantics.assignment import (
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    # Steps: 0 washout, 1 retained, 2 burn-out. Burn-out purchases would move the estimate if kept.
    rows = [
        {
            "store": store,
            "cycle": cycle,
            "period": period,
            "step": step,
            "arm": ("control", "treatment")[period]
            if cycle == 0
            else ("treatment", "control")[period],
            "purchase": 1 + period + cycle + (1000 if step == 2 else 0),
        }
        for store in ("a", "b")
        for cycle in range(2)
        for period in range(2)
        for step in range(3)
    ]
    assignment_rows = sorted({(r["store"], r["cycle"], r["period"], r["arm"]) for r in rows})
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=1, observation_steps=1, burnout_steps=1),
    )
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": store, "cycle": cycle, "period": period, "arm": arm}
                    for store, cycle, period, arm in assignment_rows
                ]
            ),
            units=("a", "b"),
            cycles=2,
        ),
    )
    con = ibis.duckdb.connect()
    declaration = _switchback(
        assignment={
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
            "window": {"washout_steps": 1, "observation_steps": 1, "burnout_steps": 1},
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=[
            {
                "type": "mean",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
                "aggregation": "sum",
            }
        ],
        primary=["orders"],
    )
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('a'), ('b')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignment_values = ", ".join(
        f"('{store}', {cycle}, {period}, '{arm}')" for store, cycle, period, arm in assignment_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignment_values}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    outcome_values = ", ".join(
        f"('{r['store']}', {r['cycle']}, {r['period']}, {r['step']}, {r['purchase']})" for r in rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {outcome_values}")
    try:
        frame_summary = run(frame_experiment, frame_reader).cells[0].summary
        warehouse_summary = run(warehouse_experiment, warehouse_reader).cells[0].summary
        assert frame_summary is not None
        assert warehouse_summary is not None
        frame_point = frame_summary.point
        warehouse_point = warehouse_summary.point
        assert frame_point is not None
        assert warehouse_point == frame_point
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()


_MEAN_ORDERS = {
    "type": "mean",
    "name": "orders",
    "entity": "store_id",
    "fact": "purchase",
    "aggregation": "sum",
}
_CONVERSION_ORDERS = {
    "type": "conversion",
    "name": "orders",
    "entity": "store_id",
    "fact": "purchase",
}
_RATIO_ORDERS: dict[str, object] = {
    "type": "ratio",
    "name": "orders",
    "entity": "store_id",
    "numerator": {"fact": "purchase", "aggregation": "sum"},
    "denominator": {"fact": "session", "aggregation": "sum"},
}
_THREE_ARM_CYCLES = 56
_THREE_ARM_ALLOCATION = {"control": 1 / 3, "B": 1 / 3, "C": 1 / 3}


def _create_schedule_tables(con, rows):
    assignment_rows = sorted({(r["store"], r["cycle"], r["period"], r["arm"]) for r in rows})
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    roster_values = ", ".join(f"('{s}')" for s in _THREE_ARM_STORES)
    con.raw_sql(f"INSERT INTO analytics.roster VALUES {roster_values}")
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    schedule_values = ", ".join(
        f"('{store}', {cycle}, {period}, '{arm}')" for store, cycle, period, arm in assignment_rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {schedule_values}")


def _create_outcome_table(con, rows):
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT)"
    )
    if not rows:
        return
    outcome_values = ", ".join(
        f"('{r['store']}', {r['cycle']}, {r['period']}, {r['step']}, {r['purchase']})" for r in rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {outcome_values}")


def _three_arm_frame(rows, schedule, independence_unit, cycles, allocation, observed=None):
    import polars as pl

    from increment import SwitchbackObservationSchedule, from_switchback_frame
    from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
    from increment.frame import MetricSpec
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan

    periods, treated, _pattern = _THREE_ARM_SCHEDULES[schedule]
    assignment_rows = sorted({(r["store"], r["cycle"], r["period"], r["arm"]) for r in rows})
    return from_switchback_frame(
        pl.DataFrame(rows if observed is None else observed),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase"),),
        plan=AnalysisPlan(primary=("orders",)),
        identification=Randomized(control_group="control", allocation=allocation),
        assignment=SwitchbackAssignment(
            sequence=FixedCountOrder(treated_periods=treated, independence_unit=independence_unit),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            periods_per_cycle=periods,
        ),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": store, "cycle": cycle, "period": period, "arm": arm}
                    for store, cycle, period, arm in assignment_rows
                ]
            ),
            units=_THREE_ARM_STORES,
            cycles=cycles,
        ),
    )


@pytest.mark.parametrize("independence_unit", ["unit_cycle", "shared_block"])
@pytest.mark.parametrize("schedule", ["A1", "A2"])
def test_warehouse_three_arm_matches_frame_route(tmp_path, independence_unit, schedule):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import contrast_rows, view_readout

    rows = _three_arm_rows(schedule, independence_unit, _THREE_ARM_CYCLES)
    frame_experiment, frame_reader = _three_arm_frame(
        rows, schedule, independence_unit, _THREE_ARM_CYCLES, _THREE_ARM_ALLOCATION
    )
    con = ibis.duckdb.connect()
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        _three_arm_declaration(schedule, independence_unit, _THREE_ARM_CYCLES),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation=_THREE_ARM_ALLOCATION,
    )
    _create_schedule_tables(con, rows)
    _create_outcome_table(con, rows)
    try:
        frame_rows = contrast_rows(view_readout(frame_experiment, frame_reader))
        warehouse_rows = contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()
    assert [row.treatment_group for row in warehouse_rows] == ["B", "C"]
    assert len(frame_rows) == len(warehouse_rows) == 2
    for frame_row, warehouse_row in zip(frame_rows, warehouse_rows, strict=True):
        assert warehouse_row.treatment_group == frame_row.treatment_group
        assert warehouse_row.estimate is not None and frame_row.estimate is not None
        assert warehouse_row.estimate.value == pytest.approx(frame_row.estimate.value, rel=1e-12)
        assert warehouse_row.standard_error == pytest.approx(frame_row.standard_error, rel=1e-12)
        assert warehouse_row.dof == pytest.approx(frame_row.dof, rel=1e-12)
        assert warehouse_row.alpha == frame_row.alpha
        assert warehouse_row.alpha == 0.025
        assert warehouse_row.probability_ct == frame_row.probability_ct
        assert warehouse_row.periods_per_cycle == frame_row.periods_per_cycle
        assert warehouse_row.treated_periods == frame_row.treated_periods
        assert warehouse_row.treatment_probability == frame_row.treatment_probability == 0.5


def test_warehouse_calendar_three_arm_matches_integer_route(tmp_path):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import contrast_rows, view_readout

    # The calendar's step is one day, so a row at cycle c and period p sits at day
    # c * periods + p and reports the same pair estimates as the integer-column route.
    periods = _THREE_ARM_SCHEDULES["A1"][0]
    start = datetime(2026, 3, 2)

    def stamp(row):
        return start + timedelta(days=row["cycle"] * periods + row["period"])

    rows = _three_arm_rows("A1", "unit_cycle", _THREE_ARM_CYCLES)
    frame_experiment, frame_reader = _three_arm_frame(
        rows, "A1", "unit_cycle", _THREE_ARM_CYCLES, _THREE_ARM_ALLOCATION
    )
    con = ibis.duckdb.connect()
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        _three_arm_calendar_declaration(_THREE_ARM_CYCLES),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation=_THREE_ARM_ALLOCATION,
    )
    _create_schedule_tables(con, rows)
    outcome_values = ", ".join(
        f"('{r['store']}', TIMESTAMP '{stamp(r)}', {r['purchase']})" for r in rows
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, ordered_at TIMESTAMP, purchase BIGINT)"
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {outcome_values}")
    try:
        frame_rows = contrast_rows(view_readout(frame_experiment, frame_reader))
        warehouse_rows = contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()
    assert [row.treatment_group for row in warehouse_rows] == ["B", "C"]
    assert len(frame_rows) == len(warehouse_rows) == 2
    for frame_row, warehouse_row in zip(frame_rows, warehouse_rows, strict=True):
        assert warehouse_row.treatment_group == frame_row.treatment_group
        assert warehouse_row.estimate is not None and frame_row.estimate is not None
        assert warehouse_row.estimate.value == pytest.approx(frame_row.estimate.value, rel=1e-12)
        assert warehouse_row.standard_error == pytest.approx(frame_row.standard_error, rel=1e-12)
        assert warehouse_row.dof == pytest.approx(frame_row.dof, rel=1e-12)
        assert warehouse_row.alpha == frame_row.alpha
        assert warehouse_row.alpha == 0.025
        assert warehouse_row.probability_ct == frame_row.probability_ct
        assert warehouse_row.periods_per_cycle == frame_row.periods_per_cycle
        assert warehouse_row.treated_periods == frame_row.treated_periods
        assert warehouse_row.treatment_probability == frame_row.treatment_probability == 0.5


def test_warehouse_omitted_allocation_one_position_per_arm_runs(tmp_path):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import contrast_rows, view_readout

    rows = _three_arm_rows("A1", "unit_cycle", _THREE_ARM_CYCLES)
    frame_experiment, frame_reader = _three_arm_frame(
        rows, "A1", "unit_cycle", _THREE_ARM_CYCLES, allocation=None
    )
    con = ibis.duckdb.connect()
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        _three_arm_declaration("A1", "unit_cycle", _THREE_ARM_CYCLES),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        omit_allocation=True,
    )
    _create_schedule_tables(con, rows)
    _create_outcome_table(con, rows)
    try:
        frame_rows = contrast_rows(view_readout(frame_experiment, frame_reader))
        warehouse_rows = contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()
    assert len(warehouse_rows) == 2
    for frame_row, warehouse_row in zip(frame_rows, warehouse_rows, strict=True):
        assert warehouse_row.estimate is not None and frame_row.estimate is not None
        assert warehouse_row.estimate.value == pytest.approx(frame_row.estimate.value, rel=1e-12)
        assert warehouse_row.treatment_probability == 0.5


def test_warehouse_omitted_and_written_allocation_give_identical_experiment_json(tmp_path):
    ibis = pytest.importorskip("ibis")

    declaration = _three_arm_declaration("A1", "unit_cycle", _THREE_ARM_CYCLES)
    con = ibis.duckdb.connect()
    omitted, omitted_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        omit_allocation=True,
    )
    written, written_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation=_THREE_ARM_ALLOCATION,
    )
    try:
        assert omitted.to_json() == written.to_json()
    finally:
        omitted_reader.close()
        written_reader.close()
        con.disconnect()


def test_single_key_per_arm_mapping_refuses_in_builders(tmp_path):
    ibis = pytest.importorskip("ibis")
    declaration = _switchback(
        assignment={
            "periods_per_cycle": 3,
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": {"B": 1},
                "independence_unit": "unit_cycle",
            },
            "window": {"washout_steps": 0, "observation_steps": 1},
        }
    )
    con = ibis.duckdb.connect()
    with pytest.raises(CodedError) as caught:
        _bind(tmp_path, con, declaration, allocation={"control": 2 / 3, "B": 1 / 3})
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def test_three_arm_allocation_on_single_count_refuses_at_envelope(tmp_path):
    ibis = pytest.importorskip("ibis")
    declaration = _switchback(
        assignment={
            "periods_per_cycle": 4,
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": 2,
                "independence_unit": "unit_cycle",
            },
            "window": {"washout_steps": 0, "observation_steps": 1},
        }
    )
    con = ibis.duckdb.connect()
    with pytest.raises(CodedError) as caught:
        _bind(tmp_path, con, declaration, allocation={"control": 0.5, "B": 0.25, "C": 0.25})
    assert caught.value.code == "facade.study.switchback_study.identification_exactly_one"


def test_plan_refusal_precedes_allocation_defect_on_a_per_arm_design(tmp_path):
    import yaml

    ibis = pytest.importorskip("ibis")
    declaration = _switchback(
        assignment={
            "periods_per_cycle": 3,
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": {"B": 1, "C": 1},
                "independence_unit": "unit_cycle",
            },
            "window": {"washout_steps": 0, "observation_steps": 1},
        }
    )
    # The schedule exposes control and each arm for one period of three; this allocation does not.
    definitions = _definitions(
        switchback=declaration, allocation={"control": 0.5, "B": 0.25, "C": 0.25}
    )
    _experiment_of(definitions)["plan"]["q"] = 0.05
    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    con = ibis.duckdb.connect()
    with pytest.raises(CodedError) as caught:
        _load(path, con)
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.plan",
        "multiplicity_q",
    )


def test_two_arm_design_without_allocation_refuses_at_envelope(tmp_path):
    with pytest.raises(CodedError) as caught:
        _warehouse_setup(tmp_path, law="fixed_count", events=(), omit_allocation=True)
    assert caught.value.code == "facade.study.switchback_study.identification_allocation_exactly"


def test_two_arm_warehouse_experiment_json_unchanged(tmp_path):
    fixture = "switchback_warehouse_two_arm_experiment_prechange.json"
    expected = (Path(__file__).parent / "fixtures" / fixture).read_text(encoding="utf-8")
    experiment, _reader = _warehouse_setup(
        tmp_path, law="independent_bernoulli_order", events=_boundary_events()
    )
    # The fixture ends with the newline the end-of-file hook requires; to_json() does not.
    assert experiment.to_json() == expected.removesuffix("\n")


def test_warehouse_missing_response_in_one_arm_matches_frame_route(tmp_path):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import contrast_rows, view_readout

    rows = _three_arm_rows("A1", "unit_cycle", _THREE_ARM_CYCLES)
    # Store a's cycle-0 period-2 position is arm C; dropping its response leaves only C unobserved.
    missing_key = ("a", 0, 2)
    assert (
        next(r["arm"] for r in rows if (r["store"], r["cycle"], r["period"]) == missing_key) == "C"
    )
    observed = [r for r in rows if (r["store"], r["cycle"], r["period"]) != missing_key]
    frame_experiment, frame_reader = _three_arm_frame(
        rows,
        "A1",
        "unit_cycle",
        _THREE_ARM_CYCLES,
        _THREE_ARM_ALLOCATION,
        observed=observed,
    )
    con = ibis.duckdb.connect()
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        _three_arm_declaration("A1", "unit_cycle", _THREE_ARM_CYCLES),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation=_THREE_ARM_ALLOCATION,
    )
    _create_schedule_tables(con, rows)
    _create_outcome_table(con, observed)
    try:
        frame_rows = {
            row.treatment_group: row
            for row in contrast_rows(view_readout(frame_experiment, frame_reader))
        }
        warehouse_rows = {
            row.treatment_group: row
            for row in contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
        }
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()
    assert set(frame_rows) == set(warehouse_rows) == {"B", "C"}
    # A-versus-B reads no arm-C position, so it stays estimable and equals the frame route.
    frame_ab, warehouse_ab = frame_rows["B"], warehouse_rows["B"]
    assert frame_ab.sampling_available and warehouse_ab.sampling_available
    assert frame_ab.estimate is not None and warehouse_ab.estimate is not None
    assert warehouse_ab.estimate.value == pytest.approx(frame_ab.estimate.value, rel=1e-12)
    assert warehouse_ab.standard_error == pytest.approx(frame_ab.standard_error, rel=1e-12)
    frame_c, warehouse_c = frame_rows["C"], warehouse_rows["C"]
    for row in (frame_c, warehouse_c):
        assert not row.sampling_available
        assert row.sampling_reason_code == "source.frame.switchback.response_unobserved"
    assert warehouse_c.sampling_reason_context is not None
    assert warehouse_c.sampling_reason_context["arm"] == "C"
    assert warehouse_c.sampling_reason_context == frame_c.sampling_reason_context


def test_warehouse_missing_response_in_control_makes_every_pair_unavailable(tmp_path):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import contrast_rows, view_readout

    rows = _three_arm_rows("A1", "unit_cycle", _THREE_ARM_CYCLES)
    # Store a's cycle-0 period-0 position is the control arm; its missing response unobserves it.
    missing_key = ("a", 0, 0)
    missing_arm = next(
        r["arm"] for r in rows if (r["store"], r["cycle"], r["period"]) == missing_key
    )
    assert missing_arm == "control"
    observed = [r for r in rows if (r["store"], r["cycle"], r["period"]) != missing_key]
    frame_experiment, frame_reader = _three_arm_frame(
        rows,
        "A1",
        "unit_cycle",
        _THREE_ARM_CYCLES,
        _THREE_ARM_ALLOCATION,
        observed=observed,
    )
    con = ibis.duckdb.connect()
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        _three_arm_declaration("A1", "unit_cycle", _THREE_ARM_CYCLES),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation=_THREE_ARM_ALLOCATION,
    )
    _create_schedule_tables(con, rows)
    _create_outcome_table(con, observed)
    try:
        frame_rows = {
            row.treatment_group: row
            for row in contrast_rows(view_readout(frame_experiment, frame_reader))
        }
        warehouse_rows = {
            row.treatment_group: row
            for row in contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
        }
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()
    assert set(frame_rows) == set(warehouse_rows) == {"B", "C"}
    # Every pair includes the unobserved control, so no pair keeps an estimate on either route.
    for treatment in ("B", "C"):
        frame_row, warehouse_row = frame_rows[treatment], warehouse_rows[treatment]
        for row in (frame_row, warehouse_row):
            assert not row.sampling_available
            assert row.sampling_reason_code == "source.frame.switchback.response_unobserved"
        assert warehouse_row.sampling_reason_context is not None
        assert warehouse_row.sampling_reason_context["arm"] == "control"
        assert warehouse_row.sampling_reason_context == frame_row.sampling_reason_context


def test_warehouse_per_arm_quota_violation_refuses_before_observation_reads(tmp_path):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import view_readout

    rows = _three_arm_rows("A1", "unit_cycle", _THREE_ARM_CYCLES)
    # Relabelling store a's cycle-0 period-2 position from C to B gives that unit-cycle two B periods.
    schedule = [
        dict(r, arm="B") if (r["store"], r["cycle"], r["period"]) == ("a", 0, 2) else r
        for r in rows
    ]
    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path,
        con,
        _three_arm_declaration("A1", "unit_cycle", _THREE_ARM_CYCLES),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation=_THREE_ARM_ALLOCATION,
    )
    _create_schedule_tables(con, schedule)
    # The outcome table exists but is empty, so the refusal must come from the schedule alone.
    _create_outcome_table(con, [])
    try:
        with pytest.raises(CodedError) as caught:
            view_readout(experiment, reader)
    finally:
        reader.close()
        con.disconnect()
    assert caught.value.code == "source.frame.switchback.schedule"
    assert caught.value.context["reason"] == "invalid_period_assignment"
    assert caught.value.context["unit"] == "a"
    assert caught.value.context["cycle"] == 0
    assert caught.value.context["observed_arms"] == ("control", "B", "B")


def _multi_arm_warehouse_rows(pattern, cycles, *, grain="unit_cycle", conversion=False):
    periods = len(pattern)
    effect = {"control": 0, "B": 5, "C": 9, "D": 13, "E": 7}
    rows = []
    for index, store in enumerate(_THREE_ARM_STORES):
        for cycle in range(cycles):
            offset = cycle if grain == "shared_block" else cycle + index
            for period in range(periods):
                arm = pattern[(period + offset) % periods]
                purchase = (
                    10
                    + (index + 1) * (1 + cycle)
                    + (period + 1) ** 2
                    + effect[arm] * (1 + (index % 2))
                )
                rows.append(
                    {
                        "store": store,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "arm": arm,
                        # Modulo 11 keeps every arm's shift nonzero, so no pair is degenerate.
                        "purchase": int(purchase % 11 < 4) if conversion else purchase,
                    }
                )
    return rows


def _multi_arm_warehouse_declaration(periods, treated, cycles, *, grain="unit_cycle", **changes):
    return _switchback(
        cycles=cycles,
        assignment={
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": treated,
                "independence_unit": grain,
            },
            "window": {"washout_steps": 0, "observation_steps": 1},
            "periods_per_cycle": periods,
        },
        columns={
            "unit": "store",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
        **changes,
    )


@pytest.mark.parametrize(
    ("pattern", "treated", "cycles", "grain"),
    [
        pytest.param(
            ("control", "B", "C", "D"),
            {"B": 1, "C": 1, "D": 1},
            14,
            "unit_cycle",
            id="K4_A1_B1_C1_D1",
        ),
        pytest.param(
            ("control", "control", "B", "C", "D"),
            {"B": 1, "C": 1, "D": 1},
            28,
            "unit_cycle",
            id="K5_A2_B1_C1_D1",
        ),
        pytest.param(
            ("control", "control", "B", "B", "C", "C", "D", "D"),
            {"B": 2, "C": 2, "D": 2},
            14,
            "shared_block",
            id="K8_A2_B2_C2_D2_shared_block",
        ),
        pytest.param(
            ("control", "B", "C", "D", "E"),
            {"B": 1, "C": 1, "D": 1, "E": 1},
            14,
            "unit_cycle",
            id="K5_A1_B1_C1_D1_E1",
        ),
    ],
)
@pytest.mark.parametrize("metric", ("mean", "conversion"))
def test_warehouse_multi_arm_matches_frame_route(tmp_path, pattern, treated, cycles, grain, metric):
    import polars as pl

    ibis = pytest.importorskip("ibis")

    from increment import SwitchbackObservationSchedule, from_switchback_frame
    from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
    from increment.frame import MetricSpec
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan
    from tests.analysis_factory import contrast_rows, view_readout

    periods = len(pattern)
    control_count = periods - sum(treated.values())
    allocation = {
        "control": control_count / periods,
        **{arm: count / periods for arm, count in treated.items()},
    }
    conversion = metric == "conversion"
    rows = _multi_arm_warehouse_rows(pattern, cycles, grain=grain, conversion=conversion)
    assignment_rows = sorted({(r["store"], r["cycle"], r["period"], r["arm"]) for r in rows})
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", value_column="purchase", type=metric),),
        plan=AnalysisPlan(primary=("orders",)),
        identification=Randomized(control_group="control", allocation=allocation),
        assignment=SwitchbackAssignment(
            sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            periods_per_cycle=periods,
        ),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": store, "cycle": cycle, "period": period, "arm": arm}
                    for store, cycle, period, arm in assignment_rows
                ]
            ),
            units=_THREE_ARM_STORES,
            cycles=cycles,
        ),
    )
    con = ibis.duckdb.connect()
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        _multi_arm_warehouse_declaration(periods, treated, cycles, grain=grain),
        metrics=[_CONVERSION_ORDERS if conversion else _MEAN_ORDERS],
        primary=["orders"],
        allocation=allocation,
    )
    _create_schedule_tables(con, rows)
    _create_outcome_table(con, rows)
    try:
        frame_rows = contrast_rows(view_readout(frame_experiment, frame_reader))
        warehouse_rows = contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()

    from increment.estimation.results import contrast_p_value

    expected_arms = sorted(treated)
    assert [row.treatment_group for row in warehouse_rows] == expected_arms
    assert len(frame_rows) == len(warehouse_rows) == len(expected_arms)
    for frame_row, warehouse_row in zip(frame_rows, warehouse_rows, strict=True):
        assert warehouse_row.treatment_group == frame_row.treatment_group
        assert warehouse_row.estimate is not None and frame_row.estimate is not None
        assert warehouse_row.estimand == frame_row.estimand
        assert warehouse_row.estimand.endswith("conversion_difference") == conversion
        assert warehouse_row.estimate.value == pytest.approx(frame_row.estimate.value, rel=1e-12)
        assert warehouse_row.standard_error == pytest.approx(frame_row.standard_error, rel=1e-12)
        assert warehouse_row.dof == pytest.approx(frame_row.dof, rel=1e-12)
        assert contrast_p_value(warehouse_row) == pytest.approx(
            contrast_p_value(frame_row), rel=1e-12
        )
        assert warehouse_row.alpha == frame_row.alpha
        assert warehouse_row.periods_per_cycle == frame_row.periods_per_cycle
        assert warehouse_row.treated_periods == frame_row.treated_periods
        assert warehouse_row.treatment_probability == frame_row.treatment_probability


_THREE_ARM_PATTERN = ("control", "B", "C")
_THREE_ARM_TREATED = {"B": 1, "C": 1}


def _create_session_outcome_table(con, rows):
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes (store VARCHAR, cycle INTEGER, period INTEGER, "
        "step INTEGER, purchase BIGINT, session BIGINT)"
    )
    outcome_values = ", ".join(
        f"('{r['store']}', {r['cycle']}, {r['period']}, {r['step']}, {r['purchase']}, "
        f"{r['session']})"
        for r in rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {outcome_values}")


def _create_forecast_table(con, rows):
    con.raw_sql(
        "CREATE TABLE analytics.forecasts (store VARCHAR, cycle INTEGER, period INTEGER, "
        "forecast_at DATE, assigned_at DATE, forecast DOUBLE)"
    )
    forecast_values = ", ".join(
        f"('{r['store']}', {r['cycle']}, {r['period']}, DATE '2025-12-31', "
        f"DATE '2026-01-01', {r['forecast']})"
        for r in rows
    )
    con.raw_sql(f"INSERT INTO analytics.forecasts VALUES {forecast_values}")


def _three_arm_parity_routes(tmp_path, metric, *, missing_arm=None):
    """Frame and warehouse readouts for one K3 cell; metric is "mean", "ratio" or "cuped".

    ``missing_arm`` drops the first outcome row of that arm from both routes. The schedule stays
    complete.
    """
    from datetime import date

    import polars as pl

    from increment import SwitchbackObservationSchedule, from_switchback_frame
    from increment.declarations import Method
    from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
    from increment.frame import MetricSpec
    from increment.semantics.design import Randomized
    from increment.semantics.models import AnalysisPlan
    from tests.analysis_factory import contrast_rows, view_readout

    ibis = pytest.importorskip("ibis")
    periods = len(_THREE_ARM_PATTERN)
    cycles = _THREE_ARM_CYCLES
    rows = [
        {**row, "session": 2 + row["period"] + row["cycle"]}
        for row in _multi_arm_warehouse_rows(_THREE_ARM_PATTERN, cycles)
    ]
    store_index = {store: index for index, store in enumerate(_THREE_ARM_STORES)}
    forecasts = [
        {
            "store": r["store"],
            "cycle": r["cycle"],
            "period": r["period"],
            "forecast": 4.0
            + ((7 * store_index[r["store"]] + 3 * r["cycle"] + 5 * r["period"]) % 11) * 0.37,
        }
        for r in rows
    ]
    if metric == "ratio":
        frame_metric = MetricSpec(
            name="orders", type="ratio", numerator="purchase", denominator="session"
        )
        warehouse_metrics, primary = [_RATIO_ORDERS], ["orders"]
    elif metric == "cuped":
        cuped = Method.cuped(covariates="forecast")
        frame_metric = MetricSpec(name="orders", value_column="purchase", decision_method=cuped)
        warehouse_metrics, primary = [_MEAN_ORDERS], [_cuped_primary("orders")]
    else:
        frame_metric = MetricSpec(name="orders", value_column="purchase")
        warehouse_metrics, primary = [_MEAN_ORDERS], ["orders"]

    observed = rows
    if missing_arm is not None:
        dropped = next(r for r in rows if r["arm"] == missing_arm)
        observed = [r for r in rows if r is not dropped]

    pre_assignment_forecasts = None
    if metric == "cuped":
        pre_assignment_forecasts = pl.DataFrame(
            [
                {**f, "forecast_at": date(2025, 12, 31), "assigned_at": date(2026, 1, 1)}
                for f in forecasts
            ]
        )
    assignment_rows = sorted({(r["store"], r["cycle"], r["period"], r["arm"]) for r in rows})
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(observed),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(frame_metric,),
        plan=AnalysisPlan(primary=("orders",)),
        identification=Randomized(control_group="control", allocation=_THREE_ARM_ALLOCATION),
        assignment=SwitchbackAssignment(
            sequence=FixedCountOrder(
                treated_periods=_THREE_ARM_TREATED, independence_unit="unit_cycle"
            ),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            periods_per_cycle=periods,
        ),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(
                [
                    {"store": store, "cycle": cycle, "period": period, "arm": arm}
                    for store, cycle, period, arm in assignment_rows
                ]
            ),
            units=_THREE_ARM_STORES,
            cycles=cycles,
        ),
        pre_assignment_forecasts=pre_assignment_forecasts,
    )
    con = ibis.duckdb.connect()
    declaration = _multi_arm_warehouse_declaration(
        periods,
        _THREE_ARM_TREATED,
        cycles,
        **({"forecasts": _FORECASTS} if metric == "cuped" else {}),
    )
    warehouse_experiment, warehouse_reader = _bind(
        tmp_path,
        con,
        declaration,
        metrics=warehouse_metrics,
        primary=primary,
        allocation=_THREE_ARM_ALLOCATION,
    )
    _create_schedule_tables(con, rows)
    _create_session_outcome_table(con, observed)
    if metric == "cuped":
        _create_forecast_table(con, forecasts)
    try:
        frame_rows = contrast_rows(view_readout(frame_experiment, frame_reader))
        warehouse_rows = contrast_rows(view_readout(warehouse_experiment, warehouse_reader))
    finally:
        frame_reader.close()
        warehouse_reader.close()
        con.disconnect()
    return frame_rows, warehouse_rows


def _assert_three_arm_routes_match(frame_rows, warehouse_rows):
    from increment.estimation.results import contrast_p_value

    expected_arms = sorted(_THREE_ARM_TREATED)
    assert [row.treatment_group for row in frame_rows] == expected_arms
    assert [row.treatment_group for row in warehouse_rows] == expected_arms
    for frame_row, warehouse_row in zip(frame_rows, warehouse_rows, strict=True):
        assert warehouse_row.estimate is not None and frame_row.estimate is not None
        assert warehouse_row.standard_error is not None and frame_row.standard_error is not None
        assert warehouse_row.estimate.value == pytest.approx(frame_row.estimate.value, rel=1e-9)
        assert warehouse_row.standard_error == pytest.approx(frame_row.standard_error, rel=1e-9)
        assert warehouse_row.dof == pytest.approx(frame_row.dof, rel=1e-9)
        assert contrast_p_value(warehouse_row) == pytest.approx(
            contrast_p_value(frame_row), rel=1e-9
        )
        assert warehouse_row.alpha == frame_row.alpha


def test_warehouse_multi_arm_ratio_matches_frame_route(tmp_path):
    frame_rows, warehouse_rows = _three_arm_parity_routes(tmp_path, "ratio")
    _assert_three_arm_routes_match(frame_rows, warehouse_rows)


def test_warehouse_multi_arm_ratio_missing_response_leaves_only_its_pairs_unavailable(tmp_path):
    frame_rows, warehouse_rows = _three_arm_parity_routes(tmp_path, "ratio", missing_arm="C")
    frame_by_arm = {row.treatment_group: row for row in frame_rows}
    warehouse_by_arm = {row.treatment_group: row for row in warehouse_rows}
    assert set(frame_by_arm) == set(warehouse_by_arm) == {"B", "C"}
    for by_arm in (frame_by_arm, warehouse_by_arm):
        assert by_arm["B"].sampling_available
        assert not by_arm["C"].sampling_available
        assert by_arm["C"].sampling_reason_code == "source.frame.switchback.response_unobserved"
        assert by_arm["C"].sampling_reason_context["arm"] == "C"
    # B-versus-control reads no arm-C position, so it matches the frame route.
    frame_b, warehouse_b = frame_by_arm["B"], warehouse_by_arm["B"]
    assert warehouse_b.estimate.value == pytest.approx(frame_b.estimate.value, rel=1e-9)
    assert warehouse_b.standard_error == pytest.approx(frame_b.standard_error, rel=1e-9)
    assert (
        warehouse_by_arm["C"].sampling_reason_context == frame_by_arm["C"].sampling_reason_context
    )


def test_warehouse_multi_arm_forecast_adjusted_matches_frame_route(tmp_path):
    frame_rows, warehouse_rows = _three_arm_parity_routes(tmp_path, "cuped")
    _assert_three_arm_routes_match(frame_rows, warehouse_rows)


def test_warehouse_multi_arm_percent_lift_matches_frame_route(tmp_path):
    frame_rows, warehouse_rows = _three_arm_parity_routes(tmp_path, "mean")
    _assert_three_arm_routes_match(frame_rows, warehouse_rows)
    for frame_row, warehouse_row in zip(frame_rows, warehouse_rows, strict=True):
        assert frame_row.relative_unavailable_reason is None
        assert warehouse_row.relative_unavailable_reason is None
        assert frame_row.lift is not None and warehouse_row.lift is not None
        assert warehouse_row.lift.value == pytest.approx(frame_row.lift.value, rel=1e-9)


def test_warehouse_per_arm_quota_violation_flags_deviant_third_arm(tmp_path):
    ibis = pytest.importorskip("ibis")

    from tests.analysis_factory import view_readout

    pattern = ("control", "B", "C", "D")
    treated = {"B": 1, "C": 1, "D": 1}
    cycles = 14
    rows = _multi_arm_warehouse_rows(pattern, cycles)
    schedule = [
        dict(r, arm="control") if r["store"] == "a" and r["cycle"] == 0 and r["arm"] == "D" else r
        for r in rows
    ]
    con = ibis.duckdb.connect()
    experiment, reader = _bind(
        tmp_path,
        con,
        _multi_arm_warehouse_declaration(len(pattern), treated, cycles),
        metrics=[_MEAN_ORDERS],
        primary=["orders"],
        allocation={"control": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
    )
    _create_schedule_tables(con, schedule)
    _create_outcome_table(con, [])
    try:
        with pytest.raises(CodedError) as caught:
            view_readout(experiment, reader)
    finally:
        reader.close()
        con.disconnect()
    assert caught.value.code == "source.frame.switchback.schedule"
    assert caught.value.context["reason"] == "invalid_period_assignment"
    assert caught.value.context["unit"] == "a"
    assert caught.value.context["cycle"] == 0
    assert caught.value.context["observed_arms"] == ("control", "B", "C", "control")
