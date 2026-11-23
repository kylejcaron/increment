"""The dashboard accepts interaction evidence only for its pinned focal generation."""

from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import file_digest

import ibis
import pyarrow as pa
import pytest

from increment import from_definitions, load_definitions
from increment.dashboard import DashboardConfig, dashboard_html, prepare_dashboard, readout_csv
from increment.errors import CodedError
from increment.overlap import (
    ExperimentIdentity,
    FocalStudy,
    InteractionDuckDBSource,
    InteractionInventory,
    InventoryEntry,
    ObservedInventory,
    OverlapMetric,
    SourceGenerationManifest,
    bind_interaction_scan,
    capture_interaction_scan,
    freeze_interaction_scan,
    interaction_duckdb_fact,
    interaction_metric_sha256,
)
from increment.query.session import SourceSnapshotEvidence
from tests.test_dashboard_capture import (
    EXPERIMENTS,
    FACT_SOURCES,
    _event_rows,
    _page_payload,
    _write_definitions,
)

pytestmark = pytest.mark.integration

_START = datetime(2025, 1, 15, tzinfo=UTC)
_ENTRY = _START - timedelta(days=1)
_END = datetime(2025, 2, 15, tzinfo=UTC)
_CUTOFF = datetime(2025, 5, 2, tzinfo=UTC)
_CONFIG = DashboardConfig(expected_allocation={"control": 0.5, "treatment": 0.5})
_GENERATION = "storefront-2025-05-02"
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
        observed_inventory=ObservedInventory(cutoff=_CUTOFF, **roster),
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
    ("scheme", "reverse_direction", "reason"),
    [
        ("adaptive", False, "incompatible_focal_allocation"),
        ("independent", True, "focal_direction_mismatch"),
    ],
)
def test_binding_refuses_a_scan_inconsistent_with_the_saved_definition(
    tmp_path, scheme, reverse_direction, reason
):
    definitions = _write_definitions(
        tmp_path / "definitions",
        experiments=EXPERIMENTS.replace(
            "allocation_scheme: independent", f"allocation_scheme: {scheme}", 1
        ),
    )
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
    with demo.open_example(tmp_path) as example:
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
    with demo.open_example(tmp_path) as example:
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
            if item.entry.identity.experiment_id == "quick_filters"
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
