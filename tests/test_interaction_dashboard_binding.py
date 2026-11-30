"""The dashboard accepts interaction evidence only for its pinned focal generation."""

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from hashlib import file_digest, sha256
from math import inf, nextafter
from typing import Any

import ibis
import pyarrow as pa
import pytest
from pydantic import TypeAdapter

from increment import from_definitions, load_definitions
from increment.dashboard import DashboardConfig, dashboard_html, prepare_dashboard, readout_csv
from increment.digest import canonical_json_bytes
from increment.errors import CodedError
from increment.overlap import (
    ExperimentIdentity,
    FocalStudy,
    InteractionDuckDBSource,
    InteractionHistory,
    InteractionInventory,
    InteractionTable,
    InventoryEntry,
    ObservedInventory,
    OverlapMetric,
    SourceGenerationManifest,
    bind_interaction_scan,
    capture_interaction_scan,
    freeze_interaction_scan,
    interaction_duckdb_fact,
    interaction_metric_sha256,
    prepare_interactions,
)
from increment.query.session import SourceSnapshotEvidence
from increment.semantics.interaction_scan import ScanCandidate
from increment.semantics.overlap import CELL_IDS, OverlapDeliveryCount, OverlapEvidence
from tests._unit_boundary import backend_fixture
from tests.capability_consumers_auxiliary import assert_expected, assert_refusal
from tests.test_dashboard_capture import (
    EXPERIMENTS,
    FACT_SOURCES,
    _event_rows,
    _page_payload,
    _write_definitions,
)
from tests.warehouse_io import expected_bin_rows, fetched_bin_rows, observe_fetched_rows

_DELIVERY_KEYS = tuple(
    (cell, factor) for cell in (*CELL_IDS, "outside_target") for factor in ("A", "B")
)


pytestmark = pytest.mark.integration

_DELIVERY_KEYS = tuple(
    (cell, factor) for cell in (*CELL_IDS, "outside_target") for factor in ("A", "B")
)


def _legacy_cell(**payload: Any) -> Any:
    annotation = OverlapEvidence.model_fields["cells"].annotation
    assert annotation is not None
    return TypeAdapter[Any](annotation).validate_python((payload,))[0]


_START = datetime(2025, 1, 15, tzinfo=UTC)
_ENTRY = _START - timedelta(days=1)
_END = datetime(2025, 2, 15, tzinfo=UTC)
_CUTOFF = datetime(2025, 5, 2, tzinfo=UTC)
_CONFIG = DashboardConfig(expected_allocation={"control": 0.5, "treatment": 0.5})
_GENERATION = "storefront-2025-05-02"
_PAIR_FEEDS = ("roster", "decisions", "deliveries", "outcomes")
_ASSIGNMENT_LEDGER = """
    assignment_ledger:
      sql: SELECT * FROM analytics.assignments
      roles:
        unit: subject
        experiment: experiment_key
        arm: arm_name
        version: revision
        period: period
        allocated_at: assigned_at
        exposed_at: exposure_at
        triggered_at: trigger_at
"""

_NATIVE_EXPOSURE = """
exposures:
  - name: first_page_view
    sql: SELECT * FROM analytics.enrollment
"""


@contextmanager
def _reader(path, definitions, *, watermark=_CUTOFF, read_only=True):
    con = ibis.duckdb.connect(path, read_only=read_only)
    try:
        experiment, reader = from_definitions(
            definitions,
            con,
            experiment_name="storefront_refresh",
            source_snapshot_evidence=SourceSnapshotEvidence(
                _CUTOFF, {"event_log": _CUTOFF, "purchases": watermark}
            ),
        )
        with reader:
            yield experiment, reader, con
    finally:
        con.disconnect()


def _empty_capture(definitions, names=("checkout_conversion",), *, reverse_direction=False):
    metrics = {item.name: item for item in load_definitions(definitions).metrics}
    entry = InventoryEntry(
        identity=ExperimentIdentity(
            target="storefront", experiment_id="storefront_refresh", revision="v1"
        ),
        archive_sha256="a" * 64,
        unit_namespace="user_id",
        active_from=_ENTRY,
        active_until=_END,
        arms=("control", "treatment"),
        display_name="Storefront refresh",
    )
    roster = {
        "universe_id": "storefront",
        "source_id": "synthetic-catalog",
        "version": "v1",
        "digest": "b" * 64,
        "covered_from": _ENTRY,
        "complete_through": _END,
        "coverage": "complete",
        "entries": (entry,),
    }
    plan = freeze_interaction_scan(
        inventory=InteractionInventory(frozen_at=_ENTRY - timedelta(days=1), **roster),
        focal=FocalStudy(
            entry=entry,
            target="jointly_eligible",
            population_id="eligible",
            eligibility_rule_sha256="c" * 64,
            enrollment_rule_sha256="d" * 64,
        ),
        metrics=tuple(
            OverlapMetric(
                name=name,
                unit="rate",
                definition_sha256=interaction_metric_sha256(metrics[name]),
                kind="binary_mean" if name == "checkout_conversion" else "mean",
                role="primary" if name == "checkout_conversion" else "secondary",
                better=(
                    "lower"
                    if (
                        not reverse_direction
                        and metrics[name].declared_preferred_direction == "decrease"
                    )
                    else "higher"
                ),
            )
            for name in names
        ),
        entry_open=_ENTRY,
        start=_START,
        end=_END,
        cutoff=_CUTOFF,
        alpha=0.05,
    )
    return capture_interaction_scan(
        plan,
        observed_inventory=ObservedInventory.model_validate({**roster, "cutoff": _CUTOFF}),
        evidence_by_study={},
    )


def _publish(path, *, generation=_GENERATION, split=False):
    con = ibis.duckdb.connect(path)
    try:
        con.raw_sql("CREATE SCHEMA analytics")
        con.create_table("event_log", pa.Table.from_pylist(_event_rows(100)), database="analytics")
        if split:
            con.raw_sql("CREATE TABLE analytics.purchases AS SELECT * FROM analytics.event_log")
            con.raw_sql(
                "UPDATE analytics.purchases SET event_at = '2024-12-20' WHERE revenue IS NULL"
            )
        con.raw_sql(
            "CREATE TABLE main.increment_interaction_generation (version INTEGER, generation_id VARCHAR)"
        )
        con.con.execute(
            "INSERT INTO main.increment_interaction_generation VALUES (1, ?)", [generation]
        )
        con.raw_sql("CHECKPOINT")
    finally:
        con.disconnect()


def _manifest(path, con, experiment, capture, *, generation=_GENERATION, split=False):
    [(catalog,)] = con.con.execute("SELECT current_database()").fetchall()
    event_log = interaction_duckdb_fact(con.table("event_log", database=(catalog, "analytics")))
    outcomes = (
        interaction_duckdb_fact(con.table("purchases", database=(catalog, "analytics")))
        if split
        else event_log
    )
    with path.open("rb") as stream:
        dataset = file_digest(stream, "sha256").hexdigest()
    observed = capture.observed_inventory
    return SourceGenerationManifest(
        source_id=capture.plan.scope.source_id,
        generation_id=generation,
        dataset_sha256=dataset,
        cutoff=capture.plan.scope.cutoff,
        scan_plan_id=capture.plan.plan_id,
        definition_sha256=experiment.hash(),
        focal_assignments=event_log,
        focal_outcomes=tuple(
            (metric.name, outcomes if metric.name == "checkout_conversion" else event_log)
            for metric in capture.plan.metrics
        ),
        pair_feeds=(),
        observed_inventory_sha256=observed.roster_sha256 if observed is not None else None,
    )


def test_binding_rejects_an_observed_experiment_removed_from_the_published_roster(tmp_path):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    empty = _empty_capture(definitions)
    observed = empty.observed_inventory
    assert observed is not None
    (focal,) = observed.entries
    concurrent = focal.model_copy(
        update={
            "identity": ExperimentIdentity(target="offers", experiment_id="offers", revision="v1")
        }
    )
    real = capture_interaction_scan(
        empty.plan,
        observed_inventory=observed.model_copy(update={"entries": (focal, concurrent)}),
        evidence_by_study={},
    )
    with _reader(path, definitions) as (experiment, reader, con):
        manifest = _manifest(path, con, experiment, real)
        source = InteractionDuckDBSource(experiment, reader, manifest)
        assert not bind_interaction_scan(real, source=source).value.scan.no_candidates
        with pytest.raises(CodedError) as error:
            bind_interaction_scan(empty, source=source)
        legacy = replace(
            source, manifest=manifest.model_copy(update={"observed_inventory_sha256": None})
        )
        with pytest.raises(CodedError) as legacy_error:
            bind_interaction_scan(real, source=legacy)
        assert legacy_error.value.context["reason"] == "observed_inventory_not_verified"
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "observed_inventory_not_verified"


@pytest.mark.parametrize(
    ("scheme", "reverse_direction", "sequential", "reason"),
    [
        ("adaptive", False, False, "incompatible_focal_allocation"),
        ("independent", True, False, "focal_direction_mismatch"),
        ("independent", False, True, "incompatible_fixed_window"),
    ],
)
def test_binding_refuses_a_scan_inconsistent_with_the_saved_definition(
    tmp_path, scheme, reverse_direction, sequential, reason
):
    experiments = EXPERIMENTS.replace(
        "allocation_scheme: independent", f"allocation_scheme: {scheme}", 1
    )
    if sequential:
        experiments = experiments.replace(
            "    plan:\n",
            "    allocation:\n      control: 0.5\n      treatment: 0.5\n"
            "    plan:\n      inference:\n        kind: asymptotic_mean\n",
            1,
        )
    definitions = _write_definitions(tmp_path / "definitions", experiments=experiments)
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _empty_capture(
        definitions, ("checkout_conversion", "session_seconds"), reverse_direction=reverse_direction
    )
    with _reader(path, definitions) as (experiment, reader, con):
        manifest = _manifest(path, con, experiment, capture)
        source = InteractionDuckDBSource(experiment, reader, manifest)
        with pytest.raises(CodedError) as error:
            bind_interaction_scan(capture, source=source)
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == reason


@pytest.mark.slow
@pytest.mark.parametrize(
    "record", ["missing", "same_time_conflict", "earlier_conflict", "exposure_conflict_with_ledger"]
)
def test_binding_reconciles_comparable_focal_arms_in_a_sealed_generation(
    tmp_path, monkeypatch, record
):
    from examples import interaction_discovery as demo

    archive = ""
    if record == "exposure_conflict_with_ledger":
        original = demo._definitions

        def definitions(path, *, triggered):
            original(path, triggered=triggered)
            extra = _ASSIGNMENT_LEDGER.replace("analytics.assignments", "analytics.focal_ledger")
            path.write_text(path.read_text() + extra)

        monkeypatch.setattr(demo, "_definitions", definitions)
        archive = """
            CREATE TABLE analytics.focal_ledger AS
            SELECT account_id AS subject, experiment_id AS experiment_key, group_id AS arm_name,
                   1 AS revision, 0 AS period, event_at AS assigned_at, event_at AS exposure_at,
                   NULL::TIMESTAMPTZ AS trigger_at
            FROM analytics.event_log WHERE event = 'assignment';
        """

    # Change the source data before sealing: omit one cohort's entire exposure
    # log, or contradict its recorded assignment. The pair archive is untouched.
    if record == "missing":
        mutation = """
            DELETE FROM analytics.event_log
            WHERE event = 'assignment' AND starts_with(account_id, 'quick_filters:');
        """
    else:
        mutation = """
            UPDATE analytics.event_log
            SET group_id = CASE group_id WHEN 'off' THEN 'on' ELSE 'off' END
            WHERE event = 'assignment';
        """
        if record == "earlier_conflict":
            mutation += """
                UPDATE analytics.event_log SET event_at = event_at - INTERVAL '1 hour'
                WHERE event = 'assignment';
            """
    monkeypatch.setattr(demo, "_WAREHOUSE", demo._WAREHOUSE + archive + mutation)
    with demo.open_registered_example(tmp_path) as example:
        manifest = example.source.manifest
        capture = capture_interaction_scan(
            example.plan,
            observed_inventory=example.observed_inventory,
            evidence_by_study=example.evidence_by_study,
        )
        if record == "missing":
            attachment = bind_interaction_scan(capture, source=example.source)
            assert attachment.value.scan.details
            return
        if not archive:
            with pytest.raises(CodedError) as error:
                bind_interaction_scan(capture, source=example.source)
        else:
            # A separate test-owned reader below supplies the matching ledger.
            error = None

    if error is None:
        con = ibis.duckdb.connect(tmp_path / "search.duckdb", read_only=True)
        try:
            catalog = manifest.focal_assignments.coordinate[0]
            assignments = interaction_duckdb_fact(
                con.table("focal_ledger", database=(catalog, "analytics"))
            )
            experiment, reader = from_definitions(
                tmp_path / "search.yaml",
                con,
                source_snapshot_evidence=SourceSnapshotEvidence(
                    manifest.cutoff, {"event_log": capture.plan.scope.end}
                ),
            )
            source = InteractionDuckDBSource(
                experiment,
                reader,
                manifest.model_copy(
                    update={
                        "focal_assignments": assignments,
                        "focal_exposures": manifest.focal_assignments,
                    }
                ),
            )
            with reader, pytest.raises(CodedError) as error:
                bind_interaction_scan(capture, source=source)
        finally:
            con.disconnect()
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "focal_pair_assignment_mismatch"


def test_snapshot_rejects_same_count_data_from_another_sealed_generation(tmp_path):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _empty_capture(definitions)
    with _reader(path, definitions) as (experiment, reader, con):
        manifest = _manifest(path, con, experiment, capture)
        attachment = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
        snapshot = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=attachment)
        headline = readout_csv(prepare_dashboard(experiment, reader, config=_CONFIG))
        wrong_exposure = manifest.focal_assignments.model_copy(update={"content_sha256": "a" * 64})
        mismatched = manifest.model_copy(update={"focal_exposures": wrong_exposure})
        with pytest.raises(CodedError) as unknown_exposure:
            bind_interaction_scan(
                capture, source=InteractionDuckDBSource(experiment, reader, mismatched)
            )
        assert unknown_exposure.value.context["reason"] == "focal_exposures_not_verified"
    assert snapshot.interactions is not None and snapshot.interactions.no_candidates
    assert readout_csv(snapshot) == headline

    with _reader(path, definitions) as (experiment, reader, _):
        restored = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
    assert restored.value.focal_receipt == attachment.value.focal_receipt

    con = ibis.duckdb.connect(path)
    try:
        con.raw_sql(
            "UPDATE analytics.event_log SET revenue = revenue + 1 WHERE revenue IS NOT NULL"
        )
    finally:
        con.disconnect()
    with _reader(path, definitions) as (experiment, reader, _):
        with pytest.raises(CodedError) as error:
            prepare_dashboard(experiment, reader, config=_CONFIG, interactions=attachment)
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "different_source_generation"
    assert readout_csv(snapshot) == headline


def test_binding_refuses_an_exact_generation_opened_for_writing(tmp_path):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _empty_capture(definitions)
    with _reader(path, definitions) as (experiment, _, con):
        manifest = _manifest(path, con, experiment, capture)
    with (
        _reader(path, definitions, read_only=False) as (experiment, reader, _),
        pytest.raises(CodedError) as error,
    ):
        assert experiment.hash() == manifest.definition_sha256
        bind_interaction_scan(capture, source=InteractionDuckDBSource(experiment, reader, manifest))
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "focal_facts_not_verified"


def test_split_outcomes_keep_historical_rows_and_refuse_a_shorter_headline(tmp_path):
    facts = (
        FACT_SOURCES.replace(
            "      - name: purchase\n        column: revenue\n        description: A purchase with revenue\n",
            "",
        )
        + """
  - name: purchases
    sql: SELECT * FROM analytics.purchases
    timestamp_column: event_at
    entities: [user_id]
    facts:
      - {name: purchase, column: revenue}
    properties:
      - {name: country, column: country_code, dtype: string, as_of: static}
"""
    )
    definitions = _write_definitions(tmp_path / "definitions", facts=facts)
    path = tmp_path / "facts.duckdb"
    _publish(path, split=True)
    capture = _empty_capture(definitions, ("checkout_conversion", "session_seconds"))
    with _reader(path, definitions) as (experiment, reader, con):
        manifest = _manifest(path, con, experiment, capture, split=True)
        attachment = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
        dashboard = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=attachment)
        assert dashboard.interactions is not None
    with _reader(path, definitions, watermark=_END - timedelta(days=5)) as (experiment, reader, _):
        with pytest.raises(CodedError) as error:
            prepare_dashboard(experiment, reader, config=_CONFIG, interactions=attachment)
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "focal_outcome_window_incomplete"


def test_manifest_cannot_identify_a_replaced_file_on_an_old_reader(tmp_path):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    newer = tmp_path / "new"
    newer.mkdir()
    replacement = newer / path.name
    _publish(path)
    _publish(replacement, generation="new-publication")
    capture = _empty_capture(definitions)
    with _reader(replacement, definitions) as (experiment, _, con):
        manifest = _manifest(replacement, con, experiment, capture, generation="new-publication")
    with _reader(path, definitions) as (experiment, reader, _):
        replacement.replace(path)
        with pytest.raises(CodedError) as error:
            bind_interaction_scan(
                capture, source=InteractionDuckDBSource(experiment, reader, manifest)
            )
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "different_source_generation"


def test_native_assignment_ledger_does_not_substitute_for_headline_exposures(tmp_path):
    specs = EXPERIMENTS.replace(
        "    allocation_scheme: independent",
        "    allocation_scheme: independent\n" + _ASSIGNMENT_LEDGER,
        1,
    )
    path = tmp_path / "facts.duckdb"
    _publish(path)
    con = ibis.duckdb.connect(path)
    try:
        con.raw_sql(
            """CREATE TABLE analytics.enrollment AS
            SELECT user_id AS unit_id, event_at AS ts, group_id, experiment_id
            FROM analytics.event_log WHERE event = 'page_view' AND group_id IS NOT NULL"""
        )
        con.raw_sql(
            """CREATE TABLE analytics.assignments AS
            SELECT unit_id AS subject, experiment_id AS experiment_key, group_id AS arm_name,
            3 AS revision, 'global' AS period, ts AS assigned_at, ts AS exposure_at,
            NULL::TIMESTAMP AS trigger_at FROM analytics.enrollment"""
        )
        con.raw_sql("CREATE VIEW analytics.live_enrollment AS SELECT * FROM analytics.enrollment")
        con.raw_sql("CHECKPOINT")
    finally:
        con.disconnect()

    native = _write_definitions(tmp_path / "native", experiments=specs)
    (native / "exposures.yaml").write_text(_NATIVE_EXPOSURE)
    capture = _empty_capture(native)
    with _reader(path, native) as (experiment, reader, con):
        manifest = _manifest(path, con, experiment, capture)
        [(catalog,)] = con.con.execute("SELECT current_database()").fetchall()
        manifest = manifest.model_copy(
            update={
                "focal_assignments": interaction_duckdb_fact(
                    con.table("assignments", database=(catalog, "analytics"))
                ),
                "focal_exposures": interaction_duckdb_fact(
                    con.table("enrollment", database=(catalog, "analytics"))
                ),
            }
        )
        attachment = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
        dashboard = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=attachment)
        assert dashboard.interactions is not None

    live = _write_definitions(tmp_path / "live", experiments=specs)
    (live / "exposures.yaml").write_text(_NATIVE_EXPOSURE.replace("enrollment", "live_enrollment"))
    with _reader(path, live) as (experiment, reader, _):
        exact = manifest.model_copy(update={"definition_sha256": experiment.hash()})
        with pytest.raises(CodedError) as error:
            bind_interaction_scan(
                capture, source=InteractionDuckDBSource(experiment, reader, exact)
            )
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "focal_facts_not_verified"


def test_binding_rejects_even_a_full_table_sample(tmp_path):
    definitions = _write_definitions(
        tmp_path / "definitions",
        facts=FACT_SOURCES.replace(
            "FROM analytics.event_log", "FROM analytics.event_log TABLESAMPLE SYSTEM (100 PERCENT)"
        ),
    )
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _empty_capture(definitions)
    with _reader(path, definitions) as (experiment, reader, con):
        manifest = _manifest(path, con, experiment, capture)
        with pytest.raises(CodedError) as error:
            bind_interaction_scan(
                capture, source=InteractionDuckDBSource(experiment, reader, manifest)
            )
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "focal_facts_not_verified"


def test_manifest_fingerprint_survives_reader_timezone_change(tmp_path):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    con = ibis.duckdb.connect(path)
    try:
        con.raw_sql("ALTER TABLE analytics.event_log ADD COLUMN archived_at TIMESTAMPTZ")
        con.raw_sql("UPDATE analytics.event_log SET archived_at = '2025-05-02 00:00:00+00'")
        con.raw_sql("CHECKPOINT")
    finally:
        con.disconnect()
    capture = _empty_capture(definitions)
    with _reader(path, definitions) as (experiment, reader, con):
        con.con.execute("SET TimeZone = 'UTC'")
        manifest = _manifest(path, con, experiment, capture)
        con.con.execute("SET TimeZone = 'America/Los_Angeles'")
        bound = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
        dashboard = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=bound)
        assert dashboard.interactions is not None
        assert con.con.execute("SELECT current_setting('TimeZone')").fetchone() == (
            "America/Los_Angeles",
        )


def _joint_capture(definitions, names=("checkout_conversion",)):
    from increment.overlap import CombinationRegistration, InteractionCombination

    original = _empty_capture(definitions, names)
    scope = original.plan.scope
    focal = scope.focal.entry
    others = tuple(
        focal.model_copy(
            update={
                "identity": ExperimentIdentity(target=name, experiment_id=name, revision="v1"),
                "display_name": name,
            }
        )
        for name in ("Cards", "Filters")
    )
    combination = InteractionCombination(
        candidates=tuple(entry.identity for entry in others),
        joint_assignment="independent_unit_bernoulli",
    )
    registration = CombinationRegistration(
        registered_at=_ENTRY - timedelta(days=1),
        scope=scope,
        metrics=original.plan.metrics,
        combinations=(combination,),
    )
    inventory = original.plan.inventory.model_copy(update={"entries": (focal, *others)})
    plan = original.plan.model_copy(
        update={
            "inventory": inventory,
            "combination_registration": registration,
        }
    )
    assert original.observed_inventory is not None
    observed = original.observed_inventory.model_copy(
        update={
            "entries": inventory.entries,
            "combination_registration_sha256": registration.registration_id,
        }
    )
    return capture_interaction_scan(plan, observed_inventory=observed, evidence_by_study={})


def _archive_joint_pairs(con):
    con.con.execute(
        """
        CREATE TABLE analytics.roster AS
        SELECT study_id, unit_id, ?::TIMESTAMPTZ AS entry_at, true AS eligible_a, true AS eligible_b,
               entry_at AS eligibility_at_a, entry_at AS eligibility_at_b,
               true AS gate_a, true AS gate_b,
               entry_at + INTERVAL '1 hour' AS gate_at_a,
               entry_at + INTERVAL '1 hour' AS gate_at_b
        FROM analytics.joint_roster CROSS JOIN (VALUES ('Cards'), ('Filters')) AS candidates(study_id)
        """,
        [_ENTRY],
    )
    con.con.execute(
        """
        CREATE TABLE analytics.decisions AS
        SELECT study_id, unit_id, target, ?::TIMESTAMPTZ AS decided_at, 'v1' AS revision,
               repeat('a', 64) AS archive_sha256, target AS selected_experiment, 'assigned' AS status,
               CASE WHEN substr(assignment, pos, 1) = '1' THEN 'treatment' ELSE 'control' END AS arm,
               1::BIGINT AS assigned_weight
        FROM analytics.roster JOIN analytics.joint_roster USING (unit_id),
             LATERAL (VALUES ('storefront', 1),
                             (study_id, CASE WHEN study_id = 'Cards' THEN 2 ELSE 3 END)) AS f(target, pos)
        """,
        [_START],
    )
    con.raw_sql("""
        UPDATE analytics.decisions SET selected_experiment = 'storefront_refresh'
        WHERE target = 'storefront';
        CREATE TABLE analytics.deliveries AS
        SELECT study_id, concat_ws(':', unit_id, target) AS event_id, unit_id, target,
               selected_experiment AS experiment, revision, arm AS delivered_arm,
               decided_at AS delivered_at
        FROM analytics.decisions WHERE false;
        """)
    con.con.execute(
        """
        CREATE TABLE analytics.outcomes AS
        SELECT study_id, unit_id, metric, definition_sha256, value, finalized_at,
               ?::TIMESTAMPTZ AS window_start, ?::TIMESTAMPTZ AS window_end
        FROM analytics.roster JOIN analytics.joint_outcomes USING (unit_id)
        """,
        [_START, _END],
    )


def _joint_pair_captures(con, catalog, capture):
    from increment.overlap import (
        OverlapCapture,
        OverlapClaim,
        OverlapFactor,
        OverlapFeed,
        OverlapLaw,
        OverlapPlan,
    )
    from increment.query.overlap import bind_overlap_warehouse

    scope = capture.plan.scope
    focal = scope.focal
    a = OverlapFactor(
        target="storefront",
        experiment="storefront_refresh",
        revision="v1",
        off="control",
        on="treatment",
        off_weight=1,
        on_weight=1,
        arm_draw_id="storefront",
        layer=None,
    )
    tables = {role: con.table(role, database=(catalog, "analytics")) for role in _PAIR_FEEDS}
    captures = {}
    for candidate in capture.plan.candidates:
        name = candidate.entry.identity.experiment_id
        b = a.model_copy(update={"target": name, "experiment": name, "arm_draw_id": name})
        plan = OverlapPlan(
            study_id=name,
            a=a,
            b=b,
            unit_namespace="user_id",
            population_id=focal.population_id,
            eligibility_rule_sha256=focal.eligibility_rule_sha256,
            enrollment_rule_sha256=focal.enrollment_rule_sha256,
            registered_at=_ENTRY - timedelta(days=1),
            entry_open=_ENTRY,
            start=_START,
            end=_END,
            target=focal.target,
            metrics=capture.plan.metrics,
            alpha=scope.alpha,
            claims=(
                OverlapClaim(
                    metric=capture.plan.metrics[0].name,
                    contrast="interaction",
                    alternative="difference",
                ),
            ),
            law=OverlapLaw(
                scheme="independent_unit_bernoulli",
                origin="external",
                archive_sha256=("a" * 64,) * 2,
                gate_basis="preassigned_roster",
                admission="both_guaranteed",
                rule_source_id="test",
                rule_version="v1",
                serving_barrier_id="test",
            ),
        )
        declaration = OverlapCapture(
            generation_id="test",
            origin=plan.law.origin,
            law_sha256=plan.law_sha256,
            archive_sha256=plan.law.archive_sha256,
            cutoff=_CUTOFF,
            feeds=tuple(
                OverlapFeed(
                    role=role,
                    source_id=role,
                    version="v1",
                    recipe_sha256="c" * 64,
                    covered_from=_START if role == "outcomes" else _ENTRY,
                    complete_through=_END,
                )
                for role in _PAIR_FEEDS
            ),
        )
        bound = bind_overlap_warehouse(plan, capture=declaration, **tables)
        captures[name] = (plan, bound)
    return captures


def _read_joint_pairs(con, catalog, capture):
    from increment.overlap import capture_overlap_warehouse

    tables = {role: con.table(role, database=(catalog, "analytics")) for role in _PAIR_FEEDS}
    return {
        name: capture_overlap_warehouse(plan, capture=bound, **tables)
        for name, (plan, bound) in _joint_pair_captures(con, catalog, capture).items()
    }


def _archive_continuous_joint(con, capture, values):
    con.con.execute(
        """
        CREATE TABLE analytics.joint_roster AS
        SELECT concat(bits, ':', i::VARCHAR) AS unit_id, bits AS assignment
        FROM (VALUES ('000'),('001'),('010'),('011'),('100'),('101'),('110'),('111')) AS a(bits)
        CROSS JOIN range(?) AS r(i)
        """,
        [len(values["000"])],
    )
    con.raw_sql("""
        CREATE TABLE analytics.joint_outcomes(
            unit_id VARCHAR, metric VARCHAR, definition_sha256 VARCHAR,
            value DOUBLE, finalized_at TIMESTAMPTZ)
        """)
    con.con.executemany(
        "INSERT INTO analytics.joint_outcomes VALUES (?, ?, ?, ?, ?)",
        [
            (
                f"{bits}:{i}",
                metric.name,
                metric.definition_sha256,
                float(i % 2) if metric.kind == "binary_mean" else value,
                _CUTOFF,
            )
            for bits, samples in values.items()
            for i, value in enumerate(samples)
            for metric in capture.plan.metrics
        ],
    )
    _archive_joint_pairs(con)
    con.raw_sql("CHECKPOINT")


def _joint_manifest(path, con, experiment, capture, evidence):
    from increment.overlap import CombinationFeed, SourceFact, StudyFeedFact

    manifest = _manifest(path, con, experiment, capture)
    catalog = manifest.focal_assignments.coordinate[0]
    feed = CombinationFeed(
        candidates=capture.plan.combinations[0].candidates,
        roster=interaction_duckdb_fact(con.table("joint_roster", database=(catalog, "analytics"))),
        outcomes=interaction_duckdb_fact(
            con.table("joint_outcomes", database=(catalog, "analytics"))
        ),
    )
    return manifest.model_copy(
        update={
            "combination_feeds": (feed,),
            "pair_feeds": tuple(
                StudyFeedFact(
                    study_id=name,
                    role=record.role,
                    fact=SourceFact(
                        coordinate=(catalog, "analytics", record.role),
                        content_sha256=record.version.removeprefix("duckdb-rows-v1:"),
                    ),
                )
                for name, pair in evidence.items()
                for record in pair.capture.feeds
            ),
        }
    )


def _with_joint_pairs(path, con, experiment, capture):
    [(catalog,)] = con.con.execute("SELECT current_database()").fetchall()
    evidence = _read_joint_pairs(con, catalog, capture)
    return (
        capture_interaction_scan(
            capture.plan, observed_inventory=capture.observed_inventory, evidence_by_study=evidence
        ),
        _joint_manifest(path, con, experiment, capture, evidence),
    )


def test_standalone_scan_preserves_registered_joint_rows_without_source_data(tmp_path):
    from increment.overlap import analyze_interaction_scan

    capture = _joint_capture(_write_definitions(tmp_path / "definitions"))
    result = analyze_interaction_scan(capture)
    (combined,) = result.combinations
    assert len(combined.rows) == 7
    assert all(
        row.estimate is None and row.reasons[0].code == "joint_feed_missing"
        for row in combined.rows
    )
    assert combined.format == 2
    assert result.model_dump(mode="json")["combinations"][0]["format"] == 2


@pytest.mark.parametrize("irreproducible", [False, True], ids=["original", "changed-moment"])
def test_restored_v1_pairs_bind_the_original_numeric_receipts(tmp_path, irreproducible):

    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _joint_capture(definitions, ("checkout_conversion", "session_seconds"))
    values = dict.fromkeys(capture.plan.combinations[0].assignments, (0.0, 1.0, 1e16, 2.0))
    con = ibis.duckdb.connect(path)
    archived = {}
    try:
        _archive_continuous_joint(con, capture, values)
        [(catalog,)] = con.con.execute("SELECT current_database()").fetchall()
        for name, (plan, declaration) in _joint_pair_captures(con, catalog, capture).items():
            legacy = OverlapEvidence(
                format=1,
                plan=plan,
                capture=declaration,
                ingress="warehouse",
                eligibility_counts=(0, 0, 0, 32),
                gate_counts=(32, *((0,) * 24)),
                delivery_counts=tuple(
                    OverlapDeliveryCount(
                        cell=cell,
                        factor=factor,
                        n_without_delivery=0 if cell == "outside_target" else 8,
                        n_matching=0,
                        n_inconsistent=0,
                    )
                    for cell, factor in _DELIVERY_KEYS
                ),
                cells=tuple(
                    {
                        "metric": metric.name,
                        "cell": bits,
                        "n_assigned": 8,
                        "n_observed": 8,
                        "n_missing": 0,
                        "n_pending": 0,
                        "n_success": 4 if metric.kind == "binary_mean" else None,
                        "anchor": 0.0,
                        "mean_delta": 0.5 if metric.kind == "binary_mean" else 2500000000000001.0,
                        "m2": 2.0 if metric.kind == "binary_mean" else 1.4999999999999998e32,
                    }
                    for metric in plan.metrics
                    for bits in CELL_IDS
                ),
            )
            archived[name] = (legacy.to_json(), legacy.evidence_sha256)
    finally:
        con.disconnect()
    evidence = {
        name: OverlapEvidence.from_json(wire, expected_sha256=digest)
        for name, (wire, digest) in archived.items()
    }
    for name, item in evidence.items():
        assert item.to_json() == archived[name][0]
        cell = next(cell for cell in item.cells if cell.metric == "session_seconds")
        assert cell.mean_fraction() == Fraction(2500000000000001)
    if irreproducible:
        item = evidence["Cards"]
        cells = list(item.cells)
        position = next(i for i, cell in enumerate(cells) if cell.metric == "session_seconds")
        m2 = cells[position].m2
        assert m2 is not None
        cells[position] = cells[position].model_copy(update={"m2": nextafter(m2, inf)})
        damaged = item.model_copy(update={"cells": tuple(cells)})
        evidence["Cards"] = OverlapEvidence.from_json(
            damaged.to_json(), expected_sha256=damaged.evidence_sha256
        )
    restored = capture_interaction_scan(
        capture.plan, observed_inventory=capture.observed_inventory, evidence_by_study=evidence
    )
    with _reader(path, definitions) as (experiment, reader, con):
        manifest = _joint_manifest(path, con, experiment, restored, evidence)
        source = InteractionDuckDBSource(experiment, reader, manifest)
        if irreproducible:
            with pytest.raises(CodedError) as error:
                bind_interaction_scan(restored, source=source)
            assert error.value.code == "overlap.scan.invalid"
            assert error.value.context["field"] == "pair_sources"
            assert error.value.context["reason"] == "pair_evidence_mismatch"
            return
        attachment = bind_interaction_scan(restored, source=source)
        snapshot = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=attachment)
        assert snapshot.interactions is not None
        for detail in snapshot.interactions.details:
            assert detail.evidence is not None
            assert detail.evidence.evidence_sha256 in {digest for _, digest in archived.values()}
            cell = next(cell for cell in detail.cells if cell.metric == "session_seconds")
            assert cell.mean_fraction() == Fraction(2500000000000001)


@pytest.mark.parametrize(
    ("samples", "last"),
    [
        ((-1e16, 1e16, 1.0, 0.0), (-1e16, 1e16, 2.0, 0.0)),
        ((1e16, 1e16), (1e16, 1e16 + 2)),
    ],
    ids=["signed-cancellation", "rounded-equal-means"],
)
def test_joint_native_moments_keep_exact_contrasts_and_bounded_egress(tmp_path, samples, last):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _joint_capture(definitions, ("checkout_conversion", "session_seconds"))
    assignments = capture.plan.combinations[0].assignments
    values = dict.fromkeys(assignments, samples)
    values["111"] = last
    con = ibis.duckdb.connect(path)
    try:
        _archive_continuous_joint(con, capture, values)
    finally:
        con.disconnect()
    with _reader(path, definitions) as (experiment, reader, con):
        capture, manifest = _with_joint_pairs(path, con, experiment, capture)
        with observe_fetched_rows(con) as fetched:
            bound = bind_interaction_scan(
                capture, source=InteractionDuckDBSource(experiment, reader, manifest)
            )
            snapshot = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=bound)
        assert snapshot.interactions is not None
        results = snapshot.interactions.combinations
        result = next(result for result in results if result.metric.name == "session_seconds")
        means = {}
        for cell in result.cells:
            observed = tuple(Fraction(value) for value in values[cell.cell])
            mean = sum(observed) / len(observed)
            means[cell.cell] = mean
            assert cell.mean_fraction() == mean
            assert cell.m2 == float(sum((value - mean) ** 2 for value in observed))
        oracle = sum(
            weight * means[bits]
            for bits, weight in zip(assignments, (-1, 1, 1, -1, 1, -1, -1, 1), strict=True)
        )
        assert result.rows[-1].estimate == float(oracle)
        assert result.format == 2
        registration = capture.plan.combination_registration
        assert registration is not None
        payload = {
            "format": 2,
            "capture_id": snapshot.interactions.capture_id,
            "dataset_sha256": manifest.dataset_sha256,
            "registration_id": registration.registration_id,
            "registration_verified": False,
            "feeds": [feed.model_dump(mode="json") for feed in manifest.combination_feeds],
            "combinations": [
                {
                    "declaration": item.declaration.model_dump(mode="json"),
                    "metric": item.metric.model_dump(mode="json"),
                    "cells": [cell.model_dump(mode="json") for cell in item.cells],
                }
                for item in results
            ],
        }
        assert (
            snapshot.interactions.combination_evidence_sha256
            == sha256(
                b"increment.interaction.combinations.v2\0" + canonical_json_bytes(payload)
            ).hexdigest()
        )
    aggregate_rows = []
    for columns, rows, _ in fetched:
        records = [dict(zip(columns, row, strict=True)) for row in rows]
        if any(row.get("cell") in assignments for row in records):
            aggregate_rows.extend(records)
    assert aggregate_rows
    assert len(aggregate_rows) <= 1 + 8 * 2 + 2046 * 8
    assert all("unit_id" not in row and "event_id" not in row for row in aggregate_rows)
    bins = [row for row in aggregate_rows if row.get("signed_sum") is not None]
    assert bins
    assert all(
        isinstance(row[name], str)
        for row in bins
        for name in ("signed_sum", "square_low", "square_cross", "square_high")
    )
    expected = expected_bin_rows(
        {("session_seconds", cell): observations for cell, observations in values.items()}
    )
    observed = []
    for columns, rows, _ in fetched:
        query_bins = tuple(row for row in fetched_bin_rows(columns, rows) if row[1] in assignments)
        if query_bins:
            observed.append(query_bins)
    assert observed and all(rows == expected for rows in observed)
    assert all(type(row["exponent"]) is int for row in bins)
    serialized = json.dumps(snapshot.interactions.model_dump(mode="json"))
    assert "unit_id" not in serialized and "event_id" not in serialized
    assert sum(len(item["cells"]) for item in payload["combinations"]) == 16


def test_joint_roster_keeps_pending_missing_and_zero_outcomes_distinct(tmp_path):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _joint_capture(definitions)
    con = ibis.duckdb.connect(path)
    try:
        con.raw_sql("""
            CREATE TABLE analytics.joint_roster AS
            SELECT * FROM (VALUES ('off','000'),('on','100'),('late','001'),('lost','101'))
                AS t(unit_id, assignment)
            """)
        con.raw_sql("""
            CREATE TABLE analytics.joint_outcomes(
                unit_id VARCHAR, metric VARCHAR, definition_sha256 VARCHAR,
                value DOUBLE, finalized_at TIMESTAMPTZ)
            """)
        metric = capture.plan.metrics[0]
        con.con.executemany(
            "INSERT INTO analytics.joint_outcomes VALUES (?, ?, ?, ?, ?)",
            [
                (unit, metric.name, metric.definition_sha256, value, when)
                for unit, value, when in (
                    ("off", 0.0, _CUTOFF),
                    ("on", 1.0, _CUTOFF),
                    ("late", None, None),
                )
            ],
        )
        _archive_joint_pairs(con)
        con.raw_sql("CHECKPOINT")
    finally:
        con.disconnect()

    with _reader(path, definitions) as (experiment, reader, con):
        capture, manifest = _with_joint_pairs(path, con, experiment, capture)
        bound = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
        snapshot = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=bound)
        assert snapshot.interactions is not None
        (result,) = snapshot.interactions.combinations
        cells = {cell.cell: cell for cell in result.cells}
        assert (cells["000"].n_observed, cells["000"].n_success) == (1, 0)
        assert (cells["001"].n_pending, cells["101"].n_missing) == (1, 1)
        assert result.rows[0].estimate == 1.0
        assert result.rows[1].estimate is None
        assert {(reason.code, reason.cell) for reason in result.rows[1].reasons} == {
            ("pending_outcomes", "001"),
            ("missing_outcomes", "101"),
        }
        payload = _page_payload(dashboard_html(experiment, snapshot=snapshot))
        packet = payload["interactions"]["metrics"][metric.name]
        combination_view = packet["combinations"][0]
        assert 'aria-label="Cards off"' in combination_view["effects"]
        assert 'aria-label="Filters on"' in combination_view["effects"]
        assert "inc-assignment-dot" not in combination_view["change"]
        assert combination_view["effects"].count("<svg ") == 2  # one point and its shared axis
        (feed,) = manifest.combination_feeds
        wrong_order = feed.model_copy(update={"candidates": feed.candidates[::-1]})
        with pytest.raises(CodedError) as mismatch:
            bind_interaction_scan(
                capture,
                source=InteractionDuckDBSource(
                    experiment,
                    reader,
                    manifest.model_copy(update={"combination_feeds": (wrong_order,)}),
                ),
            )
        assert mismatch.value.code == "overlap.scan.invalid"
        assert mismatch.value.context["reason"] == "unknown_combination"


@pytest.mark.parametrize(
    "receipt", ["matching", "wrong_hash", "wrong_timestamp", "flipped", "disjoint"]
)
def test_only_matching_native_registration_enables_adjusted_joint_intervals(tmp_path, receipt):
    definitions = _write_definitions(tmp_path / "definitions")
    path = tmp_path / "facts.duckdb"
    _publish(path)
    capture = _joint_capture(definitions)
    registration = capture.plan.combination_registration
    assert registration is not None
    metric = capture.plan.metrics[0]
    con = ibis.duckdb.connect(path)
    try:
        con.con.execute("""
            CREATE TABLE analytics.joint_roster AS
            SELECT concat(assignment, '-', sample) AS unit_id, assignment
            FROM unnest(['000', '001', '010', '011', '100', '101', '110', '111'])
                AS cells(assignment)
            CROSS JOIN range(80) AS units(sample)
            """)
        con.con.execute(
            """
            CREATE TABLE analytics.joint_outcomes AS
            SELECT unit_id, ? AS metric, ? AS definition_sha256, ?::TIMESTAMPTZ AS finalized_at,
                   (CAST(split_part(unit_id, '-', 2) AS BIGINT) <
                        CASE WHEN starts_with(assignment, '1') THEN 60 ELSE 20 END)::DOUBLE AS value
            FROM analytics.joint_roster
            """,
            [metric.name, metric.definition_sha256, _CUTOFF],
        )
        _archive_joint_pairs(con)
        if receipt == "flipped":
            con.raw_sql("""
                UPDATE analytics.joint_roster SET assignment =
                    (CASE WHEN starts_with(assignment, '1') THEN '0' ELSE '1' END) || substr(assignment, 2)
                """)
        elif receipt == "disjoint":
            con.raw_sql("""
                UPDATE analytics.joint_roster SET unit_id = 'unrelated:' || unit_id;
                UPDATE analytics.joint_outcomes SET unit_id = 'unrelated:' || unit_id
                """)
        con.con.execute("""
            CREATE TABLE main.increment_interaction_combination_registration (
                registration_sha256 VARCHAR, registered_at TIMESTAMPTZ
            )
            """)
        con.con.execute(
            "INSERT INTO main.increment_interaction_combination_registration VALUES (?, ?)",
            [
                "0" * 64 if receipt == "wrong_hash" else registration.registration_id,
                _ENTRY if receipt == "wrong_timestamp" else registration.registered_at,
            ],
        )
        con.raw_sql("CHECKPOINT")
    finally:
        con.disconnect()

    with _reader(path, definitions) as (experiment, reader, con):
        capture, manifest = _with_joint_pairs(path, con, experiment, capture)
        if receipt in ("flipped", "disjoint"):
            with pytest.raises(CodedError) as mismatch:
                bind_interaction_scan(
                    capture, source=InteractionDuckDBSource(experiment, reader, manifest)
                )
            assert mismatch.value.context["reason"] == "joint_pair_assignment_mismatch"
            return
        bound = bind_interaction_scan(
            capture, source=InteractionDuckDBSource(experiment, reader, manifest)
        )
        if receipt == "matching":
            withdrawn = bind_interaction_scan(
                capture,
                source=InteractionDuckDBSource(
                    experiment, reader, manifest.model_copy(update={"combination_feeds": ()})
                ),
            )
            assert bound.value.focal_receipt == withdrawn.value.focal_receipt
            assert bound.value.scan.combination_evidence_sha256 != (
                withdrawn.value.scan.combination_evidence_sha256
            )
        snapshot = prepare_dashboard(experiment, reader, config=_CONFIG, interactions=bound)
    assert snapshot.interactions is not None
    (result,) = snapshot.interactions.combinations
    first = result.rows[0]
    assert first.estimate is not None and first.estimate == pytest.approx(0.5)
    if receipt == "matching":
        assert first.lower is not None and first.upper is not None
        assert 0 < first.lower < first.estimate < first.upper
        assert first.decision == "detected"
    else:
        assert first.lower is first.upper is first.decision is None
        assert [reason.code for reason in first.reasons] == ["joint_registration_unverified"]


@pytest.mark.slow
def test_missing_complete_pair_outcomes_stay_scoped_after_source_closes(tmp_path, monkeypatch):
    from examples import interaction_discovery as demo

    monkeypatch.setattr(
        demo,
        "_CANDIDATES",
        tuple(
            (
                name,
                label,
                weight,
                tuple((n // 100, k // 100) if n >= 10_000 else (n, k) for n, k in counts),
            )
            for name, label, weight, counts in demo._CANDIDATES
        ),
    )
    monkeypatch.setattr(
        demo,
        "_WAREHOUSE",
        demo._WAREHOUSE
        + """
        DELETE FROM analytics.outcomes
        WHERE unit_id = (
            SELECT unit_id FROM analytics.outcomes
            WHERE study_id = 'quick_filters' AND starts_with(unit_id, 'quick_filters:3:')
            ORDER BY unit_id LIMIT 1
        );
        """,
    )
    with demo.open_registered_example(tmp_path) as example:
        experiment = example.source.experiment
        snapshot = example.prepare()
        baseline = prepare_dashboard(experiment, example.source.reader, config=snapshot.config)
        for actual, expected in zip(snapshot.readout_rows, baseline.readout_rows, strict=True):
            assert actual.keys() == expected.keys()
            for field, value in expected.items():
                if isinstance(value, float):
                    assert actual[field] == pytest.approx(value, rel=1e-12, abs=1e-14)
                else:
                    assert actual[field] == value
        scan = snapshot.interactions
        assert scan is not None
        (candidate,) = (
            item
            for item in scan.plan.candidates
            if isinstance(item, ScanCandidate)
            and item.entry.identity.experiment_id == "quick_filters"
        )
        off, _, _ = (
            row
            for row in scan.rows
            if row.key.pair == candidate.key and row.key.metric == "save_rate"
        )
        assert off.estimate == pytest.approx(0.01)
        assert off.lower is not None and off.upper is not None

    retained = type(scan).model_validate_json(scan.model_dump_json())
    page = dashboard_html(experiment, snapshot=replace(snapshot, interactions=retained))
    issues = [
        issue
        for issue in _page_payload(page)["interactions"]["health"]
        if issue["code"] == "missing_outcomes"
    ]
    assert [(issue["pair"], issue["metric"]) for issue in issues] == [
        (candidate.key.pair_id, "save_rate")
    ]


@backend_fixture()
def automatic_source(tmp_path):
    from tests.query.test_interaction_history import (
        _COVERED as covered,
    )
    from tests.query.test_interaction_history import (
        _CUTOFF as cutoff,
    )
    from tests.query.test_interaction_history import (
        _write_shared_history,
    )

    path, definitions, _ = _write_shared_history(tmp_path / "automatic")
    history = InteractionHistory(
        "shared-assignments",
        "account",
        **{
            role: InteractionTable((path.stem, "main", role), covered)
            for role in ("eligibility", "decisions", "deliveries", "archives")
        },
    )
    marks = {
        f"interaction:shared-assignments:{role}": cutoff
        for role in ("eligibility", "decisions", "deliveries", "archives")
    }
    marks.update(spend_feed=cutoff, purchase_feed=cutoff)

    @contextmanager
    def open_reader(focal="A", *, as_of=cutoff):
        backend = ibis.duckdb.connect(path, read_only=True)
        try:
            experiment, reader = from_definitions(
                definitions,
                backend,
                experiment_name=focal,
                store="none",
                source_snapshot_evidence=SourceSnapshotEvidence(as_of, marks),
            )
            try:
                yield experiment, reader, backend
            finally:
                reader.close()
        finally:
            backend.disconnect()

    return open_reader, path, history, cutoff


@pytest.mark.slow
def test_prepare_interactions_uses_one_configured_family_for_all_focal_dashboards(automatic_source):
    open_reader, _, history, cutoff = automatic_source
    family_ids = set()
    config = DashboardConfig(expected_allocation={"off": 0.5, "on": 0.5})
    for focal in "ABCD":
        with open_reader(focal) as (experiment, reader, backend):
            attachment = prepare_interactions(
                experiment,
                reader,
                history=history,
                cutoff=cutoff,
                combinations=((focal, *(name for name in "ABCD" if name != focal)),),
            )
            snapshot = prepare_dashboard(experiment, reader, config=config, interactions=attachment)
            scan = snapshot.interactions
            assert scan is not None
            family_ids.add(scan.plan.adjustment_family_id)
            assert scan.plan.adjustment_size == 72
            assert scan.plan.family_size == len(scan.rows) == 18
            assert scan.plan.scope.alpha == 0.025
            assert scan.coverage == "complete"
            assert len(scan.combinations) == 2
            assert all(result.family_size == 22 for result in scan.combinations)
            assert "increment_interaction_generation" not in backend.list_tables()
            if focal == "A":
                pair = next(
                    detail.candidate.key
                    for detail in scan.details
                    if isinstance(detail.candidate.key.candidate, ExperimentIdentity)
                    and detail.candidate.key.candidate.experiment_id == "B"
                )
                assert tuple(
                    row.estimate
                    for row in scan.rows
                    if row.key.pair == pair and row.key.metric == "spend"
                ) == pytest.approx((4.0, -1.0, -5.0))
                joint = next(
                    result for result in scan.combinations if result.metric.name == "spend"
                )
                assert tuple(row.estimate for row in joint.rows if row.kind == "effect") == (
                    4.0,
                    4.0,
                    4.0,
                    4.0,
                    -1.0,
                    -1.0,
                    -1.0,
                    -1.0,
                )
        page = _page_payload(dashboard_html(experiment, snapshot=snapshot))
        assert len(page["interactions"]["metrics"]["spend"]["combinations"]) == 1
    assert len(family_ids) == 1
    assert_expected(
        "automatic-interaction-preparation", "definitions", kind="supported", stage="prepare"
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("focal", "different_focal_experiment"),
        ("cutoff", "cutoff_mismatch"),
        ("source", "different_source_generation"),
    ],
)
def test_automatic_attachment_cannot_cross_its_source_binding(automatic_source, change, reason):
    open_reader, path, history, cutoff = automatic_source
    with open_reader() as (experiment, reader, _):
        attachment = prepare_interactions(experiment, reader, history=history, cutoff=cutoff)
    if change == "source":
        writer = ibis.duckdb.connect(path)
        try:
            writer.con.execute("UPDATE main.events SET amount=amount+1 WHERE amount IS NOT NULL")
            writer.raw_sql("CHECKPOINT")
        finally:
            writer.disconnect()
    with open_reader(
        "B" if change == "focal" else "A",
        as_of=cutoff + timedelta(days=1) if change == "cutoff" else cutoff,
    ) as (experiment, reader, _):
        with pytest.raises(CodedError) as caught:
            prepare_dashboard(
                experiment,
                reader,
                config=DashboardConfig(expected_allocation={"off": 0.5, "on": 0.5}),
                interactions=attachment,
            )
        assert caught.value.code == "overlap.scan.invalid"
        assert caught.value.context["reason"] == reason


@pytest.mark.parametrize("ingress", ["summary", "panel", "switchback", "moments", "artifact"])
def test_prepare_interactions_refuses_sources_without_original_history(tmp_path, ingress):
    from tests.source_conformance import unit_day_artifact_analysis
    from tests.test_triggered_auxiliary_ingress_contracts import _analysis_for

    experiment, reader = (
        unit_day_artifact_analysis(tmp_path)
        if ingress == "artifact"
        else _analysis_for(ingress, tmp_path)
    )
    try:
        history = InteractionHistory(
            "unavailable-history",
            "unit",
            **{
                role: InteractionTable(("nonexistent", "main", role), _ENTRY)
                for role in ("eligibility", "decisions", "deliveries", "archives")
            },
        )
        with pytest.raises(CodedError) as caught:
            prepare_interactions(experiment, reader, history=history, cutoff=_CUTOFF)
        assert caught.value.code == "evidence.operation_unavailable"
        assert caught.value.context["requested"] == "interaction_history"
        assert_refusal("automatic-interaction-preparation", ingress, caught.value, stage="prepare")
    finally:
        reader.close()
