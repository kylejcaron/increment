"""Typed warehouse declarations and binding for switchback experiments."""

from __future__ import annotations

from typing import Any

import pytest

from increment.errors import CodedError
from increment.semantics.assignment import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.models import RelationLocator, SwitchbackColumns, SwitchbackDeclaration

pytestmark = pytest.mark.integration


def _assignment() -> SwitchbackAssignment:
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


def _switchback(**changes: object) -> dict[str, object]:
    declaration: dict[str, object] = {
        "mechanism": "switchback",
        "assignment": {
            "sequence": {"scheme": "independent_bernoulli_order"},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        "cycles": 2,
        "roster": "analytics.roster",
        "schedule": "analytics.assignments",
        "observations": "analytics.absent_outcomes",
    }
    declaration.update(changes)
    return declaration


def _definitions(*, switchback: dict[str, object] | None = None) -> dict[str, object]:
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
                    {"name": "purchase", "column": "count"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "mean",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": 7,
            }
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "store_id",
                "start": "2026-01-01",
                "end": "2026-01-07",
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": {"primary": "orders"},
                "design": switchback or _switchback(),
            }
        ],
    }


def _bind(tmp_path, con, declaration: dict[str, object]):
    import yaml

    from increment.builders import from_definitions

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(_definitions(switchback=declaration)), encoding="utf-8")
    assert "absent_outcomes" not in con.list_tables()
    return from_definitions(path, con, experiment_name="exp")


def test_switchback_declaration_rejects_nonpositive_horizon():
    with pytest.raises(CodedError) as raised:
        SwitchbackDeclaration(
            assignment=_assignment(),
            cycles=0,
            roster="warehouse.analytics.roster",
            schedule="warehouse.analytics.assignments",
            observations="warehouse.analytics.observations",
        )
    assert raised.value.code == "source.frame.switchback.assignment"


def test_switchback_columns_reject_conflicting_role_aliases():
    with pytest.raises(CodedError) as raised:
        SwitchbackColumns(unit="id", cycle="cycle", period="period", step="step", group="id")
    assert raised.value.code == "source.frame.switchback.columns"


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
    declaration = _switchback(complete_event_metrics=["not_a_metric"])
    with pytest.raises(CodedError) as raised:
        _bind(tmp_path, con, declaration)
    assert raised.value.code == "source.frame.switchback.missingness"
    con.disconnect()


def test_switchback_plan_refuses_before_outcome_read(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    definitions: Any = _definitions()
    definitions["experiments"][0]["plan"]["q"] = 0.05
    path = tmp_path / "definitions.yaml"
    import yaml

    path.write_text(yaml.safe_dump(definitions), encoding="utf-8")
    assert "absent_outcomes" not in con.list_tables()
    from increment.builders import from_definitions

    with pytest.raises(CodedError) as raised:
        from_definitions(path, con, experiment_name="exp")
    assert raised.value.code == "source.frame.switchback.plan"
    con.disconnect()


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("trigger", "assignment", "source.frame.switchback.plan"),
        ("cluster", "randomization_id", "source.frame.switchback.assignment"),
        ("n_pre_periods", 1, "source.frame.switchback.plan"),
        ("breakouts", [{"property": "region"}], "source.frame.switchback.plan"),
        ("factors", [{"property": "region"}], "source.frame.switchback.plan"),
    ],
    ids=("trigger", "cluster", "pre-periods", "breakouts", "factors"),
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
    assert "absent_outcomes" not in con.list_tables()
    from increment.builders import from_definitions

    with pytest.raises(CodedError) as raised:
        from_definitions(path, con, experiment_name="exp")
    assert raised.value.code == code
    assert "absent_outcomes" not in con.list_tables()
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


def test_warehouse_contrast_refuses_without_reading_outcomes():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    declaration = SwitchbackDeclaration.model_validate(_switchback())
    assert "absent_outcomes" not in con.list_tables()
    from increment.query.switchback_source import SwitchbackWarehouseSource

    source = SwitchbackWarehouseSource(session=object(), declaration=declaration, context=object())
    metric = type("Metric", (), {"name": "orders"})()
    with pytest.raises(CodedError) as raised:
        source.contrast_stats(metric)
    assert raised.value.code == "evidence.operation_unavailable"
    assert "absent_outcomes" not in con.list_tables()
    con.disconnect()


def test_run_refuses_unavailable_switchback_contrast_before_read(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    assignment = {
        "sequence": {"scheme": "shared_schedule", "probability_ct": 0.5},
        "window": {"washout_steps": 0, "observation_steps": 1},
    }
    experiment, reader = _bind(tmp_path, con, _switchback(assignment=assignment))
    try:
        from increment import run

        assert "absent_outcomes" not in con.list_tables()
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert raised.value.code == "evidence.operation_unavailable"
        assert "absent_outcomes" not in con.list_tables()
    finally:
        reader.close()
        con.disconnect()
