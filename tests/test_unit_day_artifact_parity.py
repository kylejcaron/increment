"""Definitions/adopted unit-day artifact parity and trust-boundary tests."""

from __future__ import annotations

import math
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import ibis
import pytest

from increment import View, from_definitions, from_moments, from_unit_day_artifact
from increment._dashboard_capture import dashboard_group_data
from increment.artifacts import SourceSnapshotEvidence, publish_unit_day_artifact
from increment.errors import CapabilityError, IncrementWarning, InvalidRequestError
from increment.estimators import sitewide
from increment.query import panel_sql, summary_sql
from increment.query.artifact_contract import (
    ArtifactContractError,
    ArtifactStore,
)
from increment.query.artifact_reader import ARTIFACT_OPERATIONS
from increment.query.schemas import (
    ARTIFACT_RELATION_PRIMARY_KEYS,
    ARTIFACT_RELATION_SCHEMAS,
    UNIT_DAY_ARTIFACT_RELATION_SCHEMAS,
)
from increment.query.source import open_artifact
from increment.semantics.models import Breakout
from increment.workflows import (
    breakout_summaries,
    experiment_definition,
    export_moments,
    factor_summaries,
    materialize,
    metrics,
)
from tests._evidence_requests import (
    _assignment_counts,
    _moments,
    _unit_counts,
)
from tests.analysis_factory import bound_source, lift_rows, view_readout
from tests.query.test_builders import (
    _arm_value,
    _null_revenue_definitions,
    _null_revenue_events,
)
from tests.test_unit_day_artifact_facade import (
    _definitions,
    _expected_context,
    _extensions,
    _native,
    _published,
)
from tests.test_unit_day_artifact_facade import (
    _shared_publications as _shared_publications,
)
from tests.test_unit_day_artifact_facade import (
    readonly_publications as readonly_publications,
)

_EXPECTED_ARTIFACT_SCHEMAS = {
    "breakout_dimension": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("value_is_missing", "BOOLEAN", False),
        ("dimension_value", "STRING", False),
    ),
    "factor_dimension": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("value_is_missing", "BOOLEAN", False),
        ("factor_value", "STRING", False),
    ),
    "cluster_identity": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("cluster_id", "STRING", False),
    ),
    "cuped_preperiod": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("x", "FLOAT64", False),
    ),
    "cuped_measure_covariate": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("value", "FLOAT64", True),
        ("has_preperiod_events", "BOOLEAN", False),
    ),
    "assignment_counts": (
        ("experiment_id", "STRING", False),
        ("population", "STRING", False),
        ("group_id", "STRING", False),
        ("n_units", "INT64", False),
        ("n_randomization_units", "INT64", False),
    ),
    "trigger_population": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("first_trigger_ts", "TIMESTAMP_UTC_US", False),
    ),
    "trigger_measure_stats": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("ds", "DATE", False),
        ("measure_key", "STRING", False),
        ("n_events", "INT64", False),
        ("sum_value", "FLOAT64", False),
        ("min_value", "FLOAT64", False),
        ("max_value", "FLOAT64", False),
    ),
    "encouragement_uptake": (
        ("experiment_id", "STRING", False),
        ("unit_id", "STRING", False),
        ("uptake", "BOOLEAN", False),
        ("first_uptake_ts", "TIMESTAMP_UTC_US", True),
    ),
    "site_volume": (
        ("experiment_id", "STRING", False),
        ("ds", "DATE", False),
        ("measure_key", "STRING", False),
        ("n_events", "INT64", False),
        ("sum_value", "FLOAT64", False),
        ("min_value", "FLOAT64", False),
        ("max_value", "FLOAT64", False),
    ),
}

_EXPECTED_ARTIFACT_PRIMARY_KEYS = {
    "breakout_dimension": ("experiment_id", "unit_id"),
    "factor_dimension": ("experiment_id", "unit_id"),
    "cluster_identity": ("experiment_id", "unit_id"),
    "cuped_preperiod": ("experiment_id", "unit_id"),
    "cuped_measure_covariate": ("experiment_id", "unit_id"),
    "assignment_counts": ("experiment_id", "population", "group_id"),
    "trigger_population": ("experiment_id", "unit_id"),
    "trigger_measure_stats": ("experiment_id", "unit_id", "ds", "measure_key"),
    "encouragement_uptake": ("experiment_id", "unit_id"),
    "site_volume": ("experiment_id", "ds", "measure_key"),
}


def _assert_rows_equal(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    extra_keys: tuple[str, ...] = (),
    ignored_fields: frozenset[str] = frozenset(),
) -> None:
    key_fields = ("ds", "experiment_id", "metric", "group_id", *extra_keys)

    def keyed(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
        return {tuple(row.get(field) for field in key_fields): row for row in rows}

    left_by_key = keyed(left)
    right_by_key = keyed(right)
    assert set(left_by_key) == set(right_by_key)
    for key, expected in left_by_key.items():
        actual = right_by_key[key]
        assert set(actual) == set(expected), key
        for field, expected_value in expected.items():
            if field in ignored_fields:
                continue
            actual_value = actual[field]
            if isinstance(expected_value, float) and isinstance(actual_value, float):
                assert math.isclose(actual_value, expected_value, rel_tol=1e-9, abs_tol=1e-10), (
                    key,
                    field,
                    expected_value,
                    actual_value,
                )
            else:
                assert actual_value == expected_value, (key, field)


def _flatten_readout_row(row: Any) -> dict[str, Any]:
    """Flatten row models for identity-aware, tolerance-based comparisons."""
    flattened: dict[str, Any] = {}

    def add(path: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                add(f"{path}.{key}" if path else key, nested)
        else:
            flattened[path] = value

    for key, value in row.model_dump(exclude={"source_snapshot_id", "family_id"}).items():
        add(key, value)
    return flattened


# The whole-experiment readout and the daily and as-of value series.
_READOUT_VIEWS: tuple[View | None, ...] = (
    None,
    View(view="daily", grain="daily", values=True),
    View(view="asof", grain="asof", values=True),
)


def _metric(source: Any, name: str = "purchase_rate") -> Any:
    return next(metric for metric in source.context.metrics if metric.name == name)


def _artifact_source(store: Any, reference: Any, context: Any) -> Any:
    """Open the public artifact source an adopted binding reads through."""
    return open_artifact(store, reference, expected_context=context)


def _triggered_definitions(
    tmp_path: Path,
    *,
    window_days: int | None,
    observation_end: str | None = None,
    trigger_fact: str = "page_view",
) -> Path:
    import yaml

    definitions = _definitions(tmp_path, trigger="session_start", observation_end=observation_end)
    payload = yaml.safe_load(definitions.read_text())
    for exposure in payload["exposures"]:
        if exposure["name"] == "session_start":
            exposure["fact"] = trigger_fact
    metric = next(item for item in payload["metrics"] if item["name"] == "purchase_rate")
    metric["window_days"] = window_days
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    return definitions


def _insert_purchase_for_first_trigger_user(connection: Any, event_at: datetime) -> str:
    event_log = connection.table("event_log", database="analytics")
    first = connection.to_pyarrow(
        event_log.filter(
            (event_log.experiment_id == "new_onboarding_v2") & (event_log.event == "page_view")
        )
        .order_by(event_log.event_at)
        .limit(1)
    ).to_pylist()[0]
    user_id = str(first["user_id"])
    timestamp = event_at.astimezone(UTC).replace(tzinfo=None).isoformat(sep=" ")
    connection.raw_sql(
        f"""
        INSERT INTO analytics.event_log
        SELECT TIMESTAMP '{timestamp}', user_id, session_id || '_trigger_regression',
               'purchase', 100.0, NULL, country_code, device_type, plan, NULL, NULL
        FROM analytics.event_log
        WHERE user_id = '{user_id}' AND experiment_id = 'new_onboarding_v2'
          AND event = 'page_view'
        ORDER BY event_at
        LIMIT 1
        """
    )
    return user_id


def _artifact_relation_table(role: str, rows: list[dict[str, Any]]) -> Any:
    type_names = {
        "STRING": "string",
        "INT64": "int64",
        "FLOAT64": "float64",
        "DATE": "date",
        "TIMESTAMP_UTC_US": "timestamp('UTC')",
        "BOOLEAN": "boolean",
    }
    return ibis.memtable(
        rows,
        schema={
            field: type_names[type_tag]
            for field, type_tag, _nullable in UNIT_DAY_ARTIFACT_RELATION_SCHEMAS[role]
        },
    )


def _replace_artifact_relation(
    connection: Any, relation: Any, role: str, rows: list[dict[str, Any]]
) -> None:
    connection.drop_table(
        relation.relation.name, database=relation.relation.schema_name, force=True
    )
    connection.create_table(
        relation.relation.name,
        _artifact_relation_table(role, rows),
        database=relation.relation.schema_name,
        overwrite=False,
    )


# Tests that never write to the store share one publication; each opens its
# own adopted artifact binding from it. One worker owns the group so it is built once.
_shared_publication = pytest.mark.xdist_group("unit_day_artifact_parity")


@pytest.fixture
def publication(readonly_publications):
    return readonly_publications()


@pytest.fixture
def fresh_publication():
    connection, native, context, store, reference = _published()
    try:
        yield connection, native, context, store, reference
    finally:
        native[1].close()
        connection.disconnect()


@pytest.fixture
def fresh_published_pair(fresh_publication):
    _connection, native, context, store, reference = fresh_publication
    adopted = from_unit_day_artifact(store, reference, expected_context=context)
    try:
        yield native, adopted, context, store, reference
    finally:
        adopted[1].close()


@pytest.fixture
def published_pair(publication):
    _connection, native, context, store, reference = publication
    adopted = from_unit_day_artifact(store, reference, expected_context=context)
    try:
        yield native, adopted, context, store, reference
    finally:
        adopted[1].close()


@pytest.mark.slow
@pytest.mark.parametrize("ingress", ["definitions", "artifact"])
@pytest.mark.parametrize(
    ("field", "value"), [("n", 0), ("n", -1), ("successes", -1), ("successes", "above_n")]
)
def test_fixed_export_refuses_invalid_backend_counts(
    fresh_publication, ingress, field, value, monkeypatch, tmp_path
):
    import pyarrow as pa

    from increment.errors import WireFormatError

    connection, native, context, store, reference = fresh_publication
    adopted = from_unit_day_artifact(store, reference, expected_context=context)
    to_pyarrow = connection.to_pyarrow

    def corrupted_counts(*args, **kwargs):
        table = to_pyarrow(*args, **kwargs)
        if (
            isinstance(table, pa.Table)
            and table.num_rows
            and {"n", "successes"} <= set(table.column_names)
        ):
            values = table.column(field).to_pylist()
            values[0] = table.column("n")[0].as_py() + 1 if value == "above_n" else value
            index = table.schema.get_field_index(field)
            table = table.set_column(
                index, field, pa.array(values, type=table.schema.field(field).type)
            )
        return table

    monkeypatch.setattr(connection, "to_pyarrow", corrupted_counts)
    path = tmp_path / "invalid.parquet"
    try:
        experiment, resolver = native if ingress == "definitions" else adopted
        with pytest.raises(WireFormatError) as exc:
            export_moments(experiment, resolver, path)
        assert exc.value.code == "moments.count_out_of_range"
        assert exc.value.context["field"] == field
        assert not path.exists()
    finally:
        adopted[1].close()


@pytest.mark.slow
def test_nonbinary_native_and_artifact_exports_keep_nullable_integer_counts(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    definitions = _definitions(tmp_path)
    payload = yaml.safe_load(definitions.read_text())
    experiment = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment["plan"] = {"secondaries": ["avg_session_duration"]}
    definitions.write_text(yaml.safe_dump(payload))
    _connection, native, context, store = _native(definitions=definitions)
    native_experiment, native_resolver = native
    adopted = None
    try:
        reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        for name, (route_experiment, route_resolver) in (
            ("definitions", native),
            ("artifact", adopted),
        ):
            path = tmp_path / f"{name}.parquet"
            export_moments(route_experiment, route_resolver, path)
            table = pq.read_table(path)
            assert table.schema.field("successes").type == pa.int64(), name
            assert table.column("successes").to_pylist() == [None, None], name
    finally:
        if adopted is not None:
            adopted[1].close()
        native_resolver.close()


# One CUPED metric with breakout and factor evidence, published once for the
# read-only covariate parity checks below.
_shared_covariate_publication = pytest.mark.xdist_group("unit_day_artifact_covariate_parity")


@pytest.fixture(scope="module")
def covariate_definitions(tmp_path_factory: pytest.TempPathFactory):
    return _definitions(
        tmp_path_factory.mktemp("covariate"),
        site_volume_only=True,
        cuped_metrics=("purchase_rate",),
    )


@pytest.fixture
def covariate_pair(covariate_definitions, readonly_publications):
    context = _expected_context(covariate_definitions)
    requests = _extensions(context, "breakout_dimension", "factor_dimension", "cuped_preperiod")
    _connection, native, context, store, reference = readonly_publications(
        definitions=covariate_definitions, with_pre_period=True, extensions=requests
    )
    adopted = from_unit_day_artifact(store, reference, expected_context=context)
    try:
        yield native, adopted
    finally:
        adopted[1].close()


@pytest.fixture
def sitewide_publication(tmp_path, readonly_publications):
    definitions = _definitions(tmp_path, site_volume_only=True, cuped_metrics=("purchase_rate",))
    context = _expected_context(definitions)
    requests = _extensions(
        context, "breakout_dimension", "factor_dimension", "cuped_preperiod", "site_volume"
    )
    return readonly_publications(definitions=definitions, with_pre_period=True, extensions=requests)


@pytest.mark.slow
def test_adopted_reduction_does_no_upstream_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from increment.estimation.engine import Method
    from increment.query import session as session_module

    _connection, (native_experiment, native_resolver), context, store = _native()
    reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
    baseline = (
        lift_rows(
            view_readout(
                native_experiment,
                native_resolver,
                metrics=["purchase_rate"],
                decision_method=Method(name="unadjusted"),
            )
        )[0]
        .require_lift()
        .value
    )

    def upstream_work(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("adopted reduction attempted upstream work")

    # Native fact tables are built through this module seam, so any callback
    # here after publication means adoption fell back to upstream work.
    monkeypatch.setattr(session_module, "_dim_joined_fact_table", upstream_work)
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_rows = lift_rows(
        view_readout(adopted_experiment, adopted_resolver, metrics=["purchase_rate"])
    )
    assert adopted_rows[0].require_lift().value == pytest.approx(baseline)
    adopted_resolver.close()
    native_resolver.close()


@pytest.mark.slow
@_shared_publication
@pytest.mark.parametrize("grain", ["total", "daily", "asof"])
def test_definitions_and_adopted_reducers_match_staggered_denominators(
    published_pair: tuple[Any, ...], grain: str
) -> None:
    (_experiment, native_resolver), _adopted, context, store, reference = published_pair
    native_source = bound_source(native_resolver)
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        if grain == "total":
            native_moments = native_source.moments_source(
                metrics=(native_metric,), narrow_cuped=True
            )
            adopted_moments = adopted_source
        else:
            native_moments = native_source.day_source(metrics=(native_metric,))
            adopted_moments = adopted_source.day_source(metrics=(adopted_metric,))
        native_rows = _moments(native_moments, native_metric, grain=cast(Any, grain))
        adopted_rows = _moments(adopted_moments, adopted_metric, grain=cast(Any, grain))
    finally:
        adopted_source.close()
    _assert_rows_equal(native_rows, adopted_rows)
    if grain in {"daily", "asof"}:
        denominators = {(row["ds"], row["group_id"]): row["n"] for row in native_rows}
        assert len({day for day, _group in denominators}) > 1
        assert all(value > 0 for value in denominators.values())


@pytest.mark.slow
def test_calendar_day_boundary_is_preserved_across_adoption(tmp_path: Path) -> None:
    definitions_path = _definitions(tmp_path)
    payload = __import__("yaml").safe_load(definitions_path.read_text())
    experiment = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment["day_boundary"] = "UTC-05:00"
    definitions_path.write_text(__import__("yaml").safe_dump(payload, sort_keys=False))
    _connection, (native_experiment, native_resolver), context, store = _native(
        definitions=definitions_path
    )
    reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        native_rows = _moments(
            native_source.day_source(metrics=(native_metric,)), native_metric, grain="daily"
        )
        adopted_rows = _moments(
            adopted_source.day_source(metrics=(adopted_metric,)), adopted_metric, grain="daily"
        )
        _assert_rows_equal(native_rows, adopted_rows)
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


@pytest.mark.parametrize("missing", ["error", "skip", "zero"])
def test_fact_null_policy_matches_between_native_and_restored_artifact(
    tmp_path: Path, missing: str
) -> None:
    """An artifact cannot be published past the default NULL refusal. Under a declared rule
    the restored artifact reads the warehouse's order mean and revenue per order: control
    29.0 when the NULL order is dropped, 14.5 when it reads as 0."""
    from increment.query.session import WarehouseArtifactStore

    connection = ibis.duckdb.connect()
    connection.create_table("events", _null_revenue_events())
    definitions = _null_revenue_definitions(tmp_path, None if missing == "error" else missing)
    native_experiment, native_resolver = from_definitions(
        definitions, connection, experiment_name="x"
    )
    store = WarehouseArtifactStore(connection, schema_name="artifacts")
    try:
        if missing == "error":
            with pytest.raises(InvalidRequestError) as refused:
                publish_unit_day_artifact(native_experiment, native_resolver, store)
            assert refused.value.code == "source.native.fact_null_values"
            assert refused.value.context["null_rows"] == 40
            assert not store.visible_manifests
            return
        reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted_source = _artifact_source(store, reference, _expected_context(definitions, "x"))
        try:
            values = {
                (route, name): {
                    row["group_id"]: _arm_value(row)
                    for row in _moments(source, _metric(source, name))
                }
                for route, source in (
                    ("native", bound_source(native_resolver)),
                    ("artifact", adopted_source),
                )
                for name in ("avg_order", "aov")
            }
        finally:
            adopted_source.close()
    finally:
        native_resolver.close()
    expected = 29.0 if missing == "skip" else 14.5
    for name in ("avg_order", "aov"):
        assert values["artifact", name] == pytest.approx(values["native", name], abs=1e-12)
        assert values["native", name]["control"] == pytest.approx(expected, abs=1e-12), name


# Missing source capabilities must refuse rather than fabricate native evidence.
@_shared_publication
def test_adopted_native_only_operations_refuse_with_exact_codes(
    published_pair: tuple[Any, ...],
) -> None:
    _native_pair, (experiment, resolver), _context, _store, _reference = published_pair
    binding = resolver._binding
    for call, code in (
        (lambda: materialize(experiment, resolver), "evidence.operation_unavailable"),
        (lambda: panel_sql(experiment, resolver), "evidence.operation_unavailable"),
        (lambda: summary_sql(experiment, resolver), "evidence.operation_unavailable"),
        (
            lambda: dashboard_group_data(binding, metrics=binding.metrics),
            "evidence.operation_unavailable",
        ),
    ):
        with pytest.raises(CapabilityError) as raised:
            call()
        assert raised.value.code == code
        assert raised.value.context


@pytest.mark.slow
def test_extension_operation_declarations_follow_selected_manifest_extensions(
    tmp_path: Path,
) -> None:
    definitions = _definitions(tmp_path, site_volume_only=True)
    _connection, (native_experiment, native_resolver), context, store = _native(
        definitions=definitions
    )
    requested = _extensions(
        context,
        "breakout_dimension",
        "factor_dimension",
        "assignment_counts",
        "site_volume",
    )
    reference = publish_unit_day_artifact(
        native_experiment, native_resolver, store, extensions=requested
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        assert adopted_source.operations == ARTIFACT_OPERATIONS | {
            "artifact_experiment",
            "breakout_source",
            "breakout_sources",
            "breakout_summaries",
            "factor_summaries",
            "sitewide_evidence",
        }
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


@pytest.mark.parametrize("kind", sorted(_EXPECTED_ARTIFACT_SCHEMAS))
def test_every_extension_schema_and_primary_key_is_exact(kind: str) -> None:
    assert ARTIFACT_RELATION_SCHEMAS[kind] == _EXPECTED_ARTIFACT_SCHEMAS[kind]
    assert ARTIFACT_RELATION_PRIMARY_KEYS[kind] == _EXPECTED_ARTIFACT_PRIMARY_KEYS[kind]


# Guards every approved operation with either native/adopted value parity or an exact refusal.
@pytest.mark.slow
@_shared_covariate_publication
def test_task5_approved_operations_have_values_or_coded_refusals(
    tmp_path: Path, sitewide_publication
) -> None:
    _connection, (native_experiment, native_resolver), context, store, reference = (
        sitewide_publication
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        breakout = Breakout(property="country", source="event_log")

        native_moments = native_source.moments_source(metrics=(native_metric,))
        adopted_moments = adopted_source.moments_source(metrics=(adopted_metric,))
        _assert_rows_equal(
            _moments(native_moments, native_metric),
            _moments(adopted_moments, adopted_metric),
        )

        native_days = native_source.day_source(metrics=(native_metric,))
        adopted_days = adopted_source.day_source(metrics=(adopted_metric,))
        _assert_rows_equal(
            _moments(native_days, native_metric, grain="daily"),
            _moments(adopted_days, adopted_metric, grain="daily"),
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )

        native_breakout = native_source.breakout_source(breakout, metrics=(native_metric,))
        adopted_breakout = adopted_source.breakout_source(breakout, metrics=(adopted_metric,))
        _assert_rows_equal(
            _moments(native_breakout, native_metric, by=["country"]),
            _moments(adopted_breakout, adopted_metric, by=["country"]),
            extra_keys=("country",),
        )
        native_sources = native_source.breakout_sources((breakout,), metrics=(native_metric,))
        adopted_sources = adopted_source.breakout_sources((breakout,), metrics=(adopted_metric,))
        assert len(native_sources) == len(adopted_sources) == 1
        _assert_rows_equal(
            _moments(native_sources[0], native_metric, by=["country"]),
            _moments(adopted_sources[0], adopted_metric, by=["country"]),
            extra_keys=("country",),
        )

        native_breakout_views = breakout_summaries(
            native_experiment, native_resolver, metrics=[native_metric]
        )
        adopted_breakout_views = breakout_summaries(
            adopted_experiment, adopted_resolver, metrics=[adopted_metric]
        )
        assert set(native_breakout_views) == set(adopted_breakout_views)
        for key in native_breakout_views:
            _assert_rows_equal(
                native_breakout_views[key]["group_summary"].to_pylist(),
                adopted_breakout_views[key]["group_summary"].to_pylist(),
                extra_keys=("country",),
            )
        native_factor_views = factor_summaries(native_experiment, native_resolver)
        adopted_factor_views = factor_summaries(adopted_experiment, adopted_resolver)
        assert set(native_factor_views) == set(adopted_factor_views)
        for key in native_factor_views:
            _assert_rows_equal(
                native_factor_views[key].to_pylist(),
                adopted_factor_views[key].to_pylist(),
                extra_keys=("country",),
            )

        native_site = native_source.sitewide_evidence(native_metric)
        adopted_site = adopted_source.sitewide_evidence(adopted_metric)
        assert adopted_site.site_total == pytest.approx(native_site.site_total)
        assert adopted_site.site_total_denominator == native_site.site_total_denominator
        # Native materialize succeeds; the adopted artifact refuses with the
        # exact coded contract.
        materialize(native_experiment, native_resolver)
        for call, code in (
            (
                lambda: materialize(adopted_experiment, adopted_resolver),
                "evidence.operation_unavailable",
            ),
            (
                lambda: panel_sql(adopted_experiment, adopted_resolver),
                "evidence.operation_unavailable",
            ),
            (
                lambda: summary_sql(adopted_experiment, adopted_resolver),
                "evidence.operation_unavailable",
            ),
        ):
            with pytest.raises(Exception) as raised:
                call()
            assert raised.value.code == code  # ty: ignore[unresolved-attribute]
            assert raised.value.context  # ty: ignore[unresolved-attribute]
        with pytest.raises(Exception) as raised:
            materialize(adopted_experiment, adopted_resolver)
        assert raised.value.code == "evidence.operation_unavailable"  # ty: ignore[unresolved-attribute]
        assert panel_sql(native_experiment, native_resolver)[native_metric.name]
        assert summary_sql(native_experiment, native_resolver)[native_metric.name]

        import pyarrow.parquet as pq

        native_path = tmp_path / "operations-native.parquet"
        adopted_path = tmp_path / "operations-adopted.parquet"
        native_source.export_moments(native_path)
        adopted_source.export_moments(adopted_path)
        native_rows = pq.read_table(native_path).to_pylist()
        adopted_rows = pq.read_table(adopted_path).to_pylist()
        exported_fields = ("experiment_id", "metric", "group_id", "n", "ref_y", "cy1", "cy2")
        _assert_rows_equal(
            [{field: row[field] for field in exported_fields} for row in native_rows],
            [{field: row[field] for field in exported_fields} for row in adopted_rows],
        )
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


# Guards clustered publication/adoption by comparing cluster-identity evidence values.
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:sitewide under a declared cluster")
def test_cluster_identity_extension_matches_native_sitewide_evidence(tmp_path: Path) -> None:
    from increment.query.artifact_publish import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from increment.semantics.loader import load
    from tests.test_analysis_trigger import _clustered_trigger_events, _defs_yaml_clustered

    connection = ibis.duckdb.connect()
    connection.create_table(
        "cluster_trigger_events",
        obj=_clustered_trigger_events(n_stores_per_arm=40, units_per_store=2),
    )
    definitions = tmp_path / "clustered.yml"
    definitions.write_text(
        _defs_yaml_clustered(trigger=None).replace(
            "start: 2024-01-01T00:00:00",
            "start: 2024-01-01T00:00:00\n    end: 2024-01-09T00:00:00",
        )
    )
    loaded = load(definitions)
    native_experiment, native_resolver = from_definitions(
        definitions,
        connection,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=datetime(2024, 1, 10, tzinfo=UTC),
            complete_through_by_feed={"events": datetime(2024, 1, 10, tzinfo=UTC)},
        ),
    )
    context = artifact_context(loaded, loaded.experiments[0], "error")
    store = WarehouseArtifactStore(connection, schema_name="artifacts")
    requests = _extensions(context, "cluster_identity", "site_volume")
    reference = publish_unit_day_artifact(
        native_experiment, native_resolver, store, extensions=requests
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        native_metric = _metric(native_source, "revenue")
        adopted_metric = _metric(adopted_source, "revenue")
        native_site = native_source.sitewide_evidence(native_metric)
        adopted_site = adopted_source.sitewide_evidence(adopted_metric)
        assert adopted_site.site_total == pytest.approx(native_site.site_total)
        assert adopted_site.cluster == native_site.cluster == "store_id"
        assert adopted_site.cluster_counts == native_site.cluster_counts
        assert adopted_site.unit_counts == native_site.unit_counts
    finally:
        adopted_source.close()
        adopted_resolver.close()
        cast(Any, native_resolver).close()


def _cluster_switchback_events() -> Any:
    """A late unexposed event extends fact freshness, not the adopted unit-day rows."""
    import numpy as np
    import pyarrow as pa

    rows: dict[str, list[Any]] = {
        "user_id": [],
        "group_id": [],
        "store_id": [],
        "ts": [],
        "event": [],
        "value": [],
        "experiment_id": [],
    }

    def add(uid: str, arm: str, ts: Any, event: str) -> None:
        rows["user_id"].append(uid)
        rows["group_id"].append(arm)
        rows["store_id"].append(uid)
        rows["ts"].append(ts)
        rows["event"].append(event)
        rows["value"].append(0.0)
        rows["experiment_id"].append("exp")

    def day(n: int) -> Any:
        return np.datetime64(f"2025-01-{n:02d}T00:00:00")

    for i in range(60):
        add(f"c{i}", "control", day(1), "enrolled")
        add(f"c{i}", "control", day(2), "converted")
    for i in range(30):
        add(f"t{i}", "treatment", day(1), "enrolled")
        add(f"t{i}", "treatment", day(2), "converted")
    for i in range(30, 60):
        add(f"t{i}", "treatment", day(9), "enrolled")
    add("unexposed", "control", day(20), "converted")
    return pa.table(rows)


def _defs_yaml_cluster_switchback() -> str:
    return """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM switchback_cluster_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: converted
        column: null
      - name: enrolled
        column: null
exposures:
  - name: assignment
    fact: enrolled
metrics:
  - name: conv
    type: conversion
    entity: user_id
    fact: converted
    window_days: 3
experiments:
  - name: exp
    exposure: assignment
    unit: user_id
    cluster: store_id
    start: 2025-01-01T00:00:00
    end: 2025-01-09T00:00:00
    observation_end: 2025-01-20T00:00:00
    control_group: control
    plan:
      primary: [conv]
"""


@pytest.mark.slow
def test_cluster_extension_spine_parity_matches_native_for_late_enrolled_treatment(
    tmp_path: Path,
) -> None:
    """The extended observation window retains the late treatment cohort.

    An unexposed unit's later event advances freshness beyond the artifact's last row.
    """
    from increment.plan import compile_decision_plan
    from increment.query.artifact_publish import artifact_context
    from increment.query.native_source import DefinitionsMomentSource
    from increment.query.session import WarehouseArtifactStore, WarehouseSession
    from increment.query.source import open_artifact
    from increment.semantics.design import Randomized
    from increment.semantics.loader import load

    connection = ibis.duckdb.connect()
    connection.create_table("switchback_cluster_events", obj=_cluster_switchback_events())
    definitions_path = tmp_path / "switchback.yml"
    definitions_path.write_text(_defs_yaml_cluster_switchback())
    definitions = load(definitions_path)
    experiment = definitions.experiments[0]
    design = Randomized(control_group="control")
    native = DefinitionsMomentSource(
        WarehouseSession(connection, definitions),
        experiment,
        definitions.metrics,
        store="none",
        on_mixed_assignment="error",
        design=design,
        plan=compile_decision_plan(
            experiment.plan, definitions.metrics, path="warehouse", design=design
        ),
    )
    context = artifact_context(definitions, experiment, "error")
    store = WarehouseArtifactStore(connection, schema_name="switchback_artifacts")
    requests = _extensions(context, "cluster_identity")
    reference = native.publish_unit_day_artifact(store, extensions=requests)
    adopted = open_artifact(store, reference, expected_context=context)
    try:
        native_metric = _metric(native, "conv")
        adopted_metric = _metric(adopted, "conv")
        native_rows = {
            row["group_id"]: row for row in _moments(native, native_metric, grain="total")
        }
        adopted_rows = {
            row["group_id"]: row for row in _moments(adopted, adopted_metric, grain="total")
        }
        assert set(native_rows) == set(adopted_rows) == {"control", "treatment"}
        assert native_rows["control"]["n"] == 60, "native control count regressed"
        assert native_rows["treatment"]["n"] == 60, "native treatment count regressed"
        assert adopted_rows["control"]["n"] == native_rows["control"]["n"] == 60
        assert adopted_rows["treatment"]["n"] == native_rows["treatment"]["n"] == 60, (
            "the late-enrolled treatment cohort must not vanish through the "
            "cluster-extension artifact"
        )
        native_lift = native_rows["treatment"]["ref_y"] / native_rows["control"]["ref_y"] - 1.0
        adopted_lift = adopted_rows["treatment"]["ref_y"] / adopted_rows["control"]["ref_y"] - 1.0
        assert native_lift == pytest.approx(-0.5)
        assert adopted_lift == pytest.approx(native_lift)
    finally:
        adopted.close()
        native.close()
        connection.disconnect()


@pytest.mark.slow
@_shared_covariate_publication
def test_breakout_factor_and_sitewide_operations_match_adopted_values(sitewide_publication) -> None:
    _connection, (native_experiment, native_resolver), context, store, reference = (
        sitewide_publication
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        breakout = Breakout(property="country", source="event_log")
        native_breakout = native_source.breakout_source(breakout, metrics=(native_metric,))
        adopted_breakout = adopted_source.breakout_source(breakout, metrics=(adopted_metric,))
        _assert_rows_equal(
            _moments(native_breakout, native_metric, by=["country"]),
            _moments(adopted_breakout, adopted_metric, by=["country"]),
            extra_keys=("country",),
        )
        native_factor = native_source.factor_summaries(metrics=(native_metric,))
        adopted_factor = adopted_source.factor_summaries(metrics=(adopted_metric,))
        assert set(native_factor) == set(adopted_factor)
        for key in native_factor:
            _assert_rows_equal(
                native_factor[key].to_pylist(),
                adopted_factor[key].to_pylist(),
                extra_keys=("country",),
            )
        native_site = native_source.sitewide_evidence(native_metric)
        adopted_site = adopted_source.sitewide_evidence(adopted_metric)
        assert adopted_site.site_total == pytest.approx(native_site.site_total)
        assert adopted_site.site_total_denominator == native_site.site_total_denominator
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


_COVARIATE_FIELDS = frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"})


# Guards artifact Boolean dimension labels against drifting from the native spelling.
@pytest.mark.slow
def test_boolean_dimension_labels_match_native_and_string_case_is_preserved(
    tmp_path: Path,
) -> None:
    import yaml

    from examples._seed import seed_event_log
    from increment.query.session import WarehouseArtifactStore
    from tests.test_unit_day_artifact_facade import _expected_context

    path = _definitions(tmp_path, breakouts=[{"property": "country"}], site_volume_only=True)
    payload = yaml.safe_load(path.read_text())
    source = next(item for item in payload["fact_sources"] if item["name"] == "event_log")
    source["properties"].append(
        {"name": "is_vip", "column": "is_vip", "dtype": "bool", "as_of": "static"}
    )
    experiment = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment["breakouts"] = [{"property": "is_vip"}, {"property": "country"}]
    experiment["factors"] = [{"property": "is_vip"}]
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    con = ibis.duckdb.connect()
    seed_event_log(con)
    con.raw_sql("ALTER TABLE analytics.event_log ADD COLUMN is_vip BOOLEAN")
    con.raw_sql(
        "UPDATE analytics.event_log SET is_vip = CASE hash(user_id) % 3 "
        "WHEN 0 THEN TRUE WHEN 1 THEN FALSE ELSE NULL END"
    )
    native_experiment, native_resolver = from_definitions(
        path, con, experiment_name="new_onboarding_v2"
    )
    context = _expected_context(path)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    requests = _extensions(context, "breakout_dimension", "factor_dimension")
    reference = publish_unit_day_artifact(
        native_experiment, native_resolver, store, extensions=requests
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    try:
        native_views = breakout_summaries(native_experiment, native_resolver)
        adopted_views = breakout_summaries(adopted_experiment, adopted_resolver)
        assert set(native_views) == set(adopted_views)
        labels: dict[str, set[Any]] = {}
        for key, native_view in native_views.items():
            native_rows = native_view["group_summary"].to_pylist()
            adopted_rows = adopted_views[key]["group_summary"].to_pylist()
            dimension = next(name for name in ("is_vip", "country") if name in native_rows[0])
            _assert_rows_equal(
                native_rows, adopted_rows, extra_keys=(dimension,), ignored_fields=_COVARIATE_FIELDS
            )
            labels[dimension] = {row[dimension] for row in adopted_rows}
        assert labels["is_vip"] == {"true", "false", "__null__"}
        assert "US" in labels["country"]

        native_factor = factor_summaries(native_experiment, native_resolver)
        adopted_factor = factor_summaries(adopted_experiment, adopted_resolver)
        assert set(native_factor) == set(adopted_factor)
        for key in native_factor:
            adopted_rows = adopted_factor[key].to_pylist()
            _assert_rows_equal(
                native_factor[key].to_pylist(),
                adopted_rows,
                extra_keys=("is_vip",),
                ignored_fields=_COVARIATE_FIELDS,
            )
            assert {row["is_vip"] for row in adopted_rows} <= {"true", "false", "__null__"}
    finally:
        adopted_resolver.close()
        cast(Any, native_resolver).close()


# Guards adopted factor summaries against dropping the CUPED covariate moments.
@pytest.mark.slow
@_shared_covariate_publication
def test_adopted_factor_summaries_carry_the_native_covariate_moments(
    covariate_pair: tuple[Any, ...],
) -> None:
    (native_experiment, native_resolver), (adopted_experiment, adopted_resolver) = covariate_pair
    key = "purchase_rate:country:event_log"
    native_factor = factor_summaries(native_experiment, native_resolver)
    adopted_factor = factor_summaries(adopted_experiment, adopted_resolver)
    assert set(native_factor) == set(adopted_factor) == {key}
    native_rows = native_factor[key].to_pylist()
    assert any(abs(float(row["ref_x"])) > 0 for row in native_rows)
    _assert_rows_equal(native_rows, adopted_factor[key].to_pylist(), extra_keys=("country",))


# Guards the adopted daily breakout table against being reduced at the wrong grain.
@_shared_covariate_publication
@pytest.mark.slow
def test_adopted_daily_breakout_summaries_match_the_native_day_axis(
    covariate_pair: tuple[Any, ...],
) -> None:
    (native_experiment, native_resolver), (adopted_experiment, adopted_resolver) = covariate_pair
    key = "purchase_rate:country:event_log"
    native_views = breakout_summaries(native_experiment, native_resolver)
    adopted_views = breakout_summaries(adopted_experiment, adopted_resolver)
    native_daily = native_views[key]["daily_group_summary"].to_pylist()
    adopted_daily = adopted_views[key]["daily_group_summary"].to_pylist()
    assert len({row.get("ds") for row in adopted_daily}) > 1
    _assert_rows_equal(
        native_daily,
        adopted_daily,
        extra_keys=("country",),
        ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
    )


@pytest.mark.slow
def test_triggered_operations_match_and_preserve_zero_arm_counts(tmp_path: Path) -> None:
    definitions = _definitions(tmp_path, trigger="session_start")
    evidence = SourceSnapshotEvidence(
        datetime(2030, 1, 1, tzinfo=UTC), {"event_log": datetime(2030, 1, 1, tzinfo=UTC)}
    )
    _connection, (native_experiment, native_resolver), context, store = _native(
        definitions=definitions, source_snapshot_evidence=evidence
    )
    requests = _extensions(
        context, "assignment_counts", "trigger_population", "trigger_measure_stats"
    )
    reference = publish_unit_day_artifact(
        native_experiment, native_resolver, store, extensions=requests
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        assert "triggered_counts" in adopted_source.operations
        assert "triggered_source" in adopted_source.operations
        assert adopted_source.triggered_counts() == native_source.triggered_counts()
        assert _assignment_counts(adopted_source, population="triggered") == (
            _assignment_counts(native_source, population="triggered")
        )
        assert adopted_source.trigger_rates() == pytest.approx(native_source.trigger_rates())
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        native_rows = _moments(native_source.triggered_source(), native_metric)
        adopted_rows = _moments(adopted_source.triggered_source(), adopted_metric)
        _assert_rows_equal(
            native_rows,
            adopted_rows,
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_triggered_window_past_observation_end_matches_after_publish_reopen(
    tmp_path: Path,
) -> None:
    definitions = _triggered_definitions(tmp_path, window_days=30, observation_end="2025-02-20")
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": cutoff}),
    )
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(context, "trigger_population", "trigger_measure_stats"),
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(resolver)
        native_triggered = native_source.triggered_source()
        adopted_triggered = adopted_source.triggered_source()
        metric = _metric(native_source)
        with pytest.warns(IncrementWarning):
            native_rows = _moments(native_triggered, metric)
        adopted_rows = _moments(adopted_triggered, _metric(adopted_source))
        triggered_count = sum(_unit_counts(native_triggered).values())
        eligible_count = sum(int(row["n"]) for row in native_rows)
        assert 0 < eligible_count < triggered_count
        _assert_rows_equal(
            native_rows,
            adopted_rows,
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
    finally:
        adopted_source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_triggered_unwindowed_outcome_after_watermark_matches_native(tmp_path: Path) -> None:
    definitions = _triggered_definitions(tmp_path, window_days=None)
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    watermark = datetime(2025, 1, 16, tzinfo=UTC)
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": watermark}),
    )
    user_id = _insert_purchase_for_first_trigger_user(
        connection, datetime(2025, 1, 16, 12, tzinfo=UTC)
    )
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(context, "trigger_population", "trigger_measure_stats"),
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(resolver)
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        native_day = native_source.day_source(metrics=(native_metric,), population="triggered")
        adopted_day = adopted_source.day_source(metrics=(adopted_metric,), population="triggered")
        assert native_day.triggered_observation_edges(native_metric) == (
            date(2025, 1, 15),
            date(2025, 1, 15),
        )
        assert adopted_day.triggered_observation_edges(adopted_metric) == (
            date(2025, 1, 15),
            date(2025, 1, 15),
        )
        extension = next(
            item
            for item in adopted_source.manifest.extensions
            if item.kind == "trigger_measure_stats" and item.metric_names == (adopted_metric.name,)
        )
        stats_rows = connection.to_pyarrow(
            connection.table(
                extension.relation.relation.name,
                database=extension.relation.relation.schema_name,
            )
        ).to_pylist()
        assert any(
            row["unit_id"] == user_id and row["ds"] == date(2025, 1, 16) for row in stats_rows
        )
        with pytest.warns(IncrementWarning):
            native_rows = _moments(native_source.triggered_source(), native_metric)
        adopted_rows = _moments(adopted_source.triggered_source(), adopted_metric)
        _assert_rows_equal(
            native_rows,
            adopted_rows,
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
    finally:
        adopted_source.close()
        resolver.close()


@pytest.mark.slow
def test_v3_trigger_population_count_mismatch_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    definitions = _definitions(tmp_path, trigger="session_start")
    _connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(datetime(2030, 1, 1, tzinfo=UTC)),
    )
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(context, "assignment_counts", "trigger_population"),
    )
    original_open_snapshot = store.open_snapshot

    class TamperedAssignmentSnapshot:
        def __init__(self, snapshot: Any) -> None:
            self.snapshot = snapshot

        def __getattr__(self, name: str) -> Any:
            return getattr(self.snapshot, name)

        def verify_relation(self, relation: Any, *, expected_role: str) -> Any:
            table = self.snapshot.verify_relation(relation, expected_role=expected_role)
            if expected_role == "assignment_counts":
                return table.mutate(
                    n_units=ibis.ifelse(
                        table.population == "assigned", table.n_units + 1, table.n_units
                    )
                )
            return table

    @contextmanager
    def open_snapshot_with_tampering(reference: Any):
        with original_open_snapshot(reference) as snapshot:
            yield TamperedAssignmentSnapshot(snapshot)

    monkeypatch.setattr(store, "open_snapshot", open_snapshot_with_tampering)
    source = _artifact_source(store, reference, context)
    triggered = source.triggered_source()
    try:
        with pytest.raises(ArtifactContractError) as raised:
            triggered.triggered_counts()
        assert raised.value.code == "artifact.extension.invalid"
    finally:
        triggered.close()
        source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:metric .* has window_days=None")
@pytest.mark.slow
def test_triggered_site_volume_semantic_validation_runs_on_verified_relation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    definitions = _definitions(
        tmp_path, trigger="session_start", site_volume_only=True, sitewide_count=True
    )
    _connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(
            datetime(2030, 1, 1, tzinfo=UTC), {"event_log": datetime(2030, 1, 1, tzinfo=UTC)}
        ),
    )
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(
            context,
            "site_volume",
            "trigger_population",
            "trigger_measure_stats",
            "assignment_counts",
        ),
    )
    original_open_snapshot = store.open_snapshot

    verified_roles: list[str] = []

    class OutOfRangeSiteVolumeSnapshot:
        def __init__(self, snapshot: Any) -> None:
            self.snapshot = snapshot

        def __getattr__(self, name: str) -> Any:
            return getattr(self.snapshot, name)

        def verify_relation(self, relation: Any, *, expected_role: str) -> Any:
            verified_roles.append(expected_role)
            verified = self.snapshot.verify_relation(relation, expected_role=expected_role)
            if expected_role == "site_volume":
                return verified.mutate(ds=verified.ds + ibis.interval(days=1000))
            return verified

    @contextmanager
    def open_snapshot_with_tampering(ref: Any):
        with original_open_snapshot(ref) as snapshot:
            yield OutOfRangeSiteVolumeSnapshot(snapshot)

    monkeypatch.setattr(store, "open_snapshot", open_snapshot_with_tampering)
    source = _artifact_source(store, reference, context)
    triggered = source.triggered_source()
    metric = next(
        metric for metric in metrics(experiment, resolver) if metric.name == "purchase_count"
    )
    try:
        with pytest.raises(ArtifactContractError) as raised:
            triggered.sitewide_evidence(metric, population="triggered")
        assert raised.value.code == "artifact.extension.invalid"
        assert "site_volume" in verified_roles
    finally:
        triggered.close()
        source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_trigger_measure_cutoff_day_publishes_and_reopens(tmp_path: Path) -> None:
    cutoff = datetime(2025, 1, 20, 12, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=None)
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": cutoff}),
    )
    user_id = _insert_purchase_for_first_trigger_user(
        connection, datetime(2025, 1, 20, 10, tzinfo=UTC)
    )
    assert (
        _insert_purchase_for_first_trigger_user(connection, datetime(2025, 1, 20, 13, tzinfo=UTC))
        == user_id
    )
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(context, "trigger_population", "trigger_measure_stats"),
    )
    source = _artifact_source(store, reference, context)
    try:
        triggered = source.triggered_source()
        metric = _metric(triggered)
        extension = next(
            item
            for item in source.manifest.extensions
            if item.kind == "trigger_measure_stats" and item.metric_names == (metric.name,)
        )
        rows = connection.to_pyarrow(
            connection.table(
                extension.relation.relation.name,
                database=extension.relation.relation.schema_name,
            )
        ).to_pylist()
        cutoff_day_rows = [
            row for row in rows if row["unit_id"] == user_id and row["ds"] == date(2025, 1, 20)
        ]
        assert len(cutoff_day_rows) == 1
        assert cutoff_day_rows[0]["n_events"] == 1
        native_source = bound_source(resolver)
        with pytest.warns(IncrementWarning):
            native_rows = _moments(native_source.triggered_source(), _metric(native_source))
        adopted_rows = _moments(triggered, metric)
        _assert_rows_equal(
            native_rows,
            adopted_rows,
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
    finally:
        source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
def test_native_snapshot_asof_spine_excludes_partial_and_post_cutoff_days(
    tmp_path: Path,
) -> None:
    cutoff = datetime(2025, 1, 19, 23, 59, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5)
    connection, (_experiment, resolver), _context, _store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": cutoff}),
    )
    user_id = _insert_purchase_for_first_trigger_user(
        connection, datetime(2025, 1, 19, 12, tzinfo=UTC)
    )
    assert (
        _insert_purchase_for_first_trigger_user(connection, datetime(2025, 1, 20, 12, tzinfo=UTC))
        == user_id
    )
    try:
        source = bound_source(resolver)
        metric = _metric(source)

        def latest_spine_day(population: Literal["assigned", "triggered"]) -> date | None:
            exposures = (
                source._get_exposures()
                if population == "assigned"
                else source._get_trigger_population(operation="triggered_outcomes")
            )
            _, spine, *_ = source._build_panel_for_metric(
                exposures,
                metric,
                population=population,
                use_cache=False,
            )
            result = connection.to_pyarrow(spine.aggregate(edge=spine.ds.max())).to_pylist()[0]
            return result["edge"]

        assert latest_spine_day("assigned") == date(2025, 1, 18)
        assert latest_spine_day("triggered") == date(2025, 1, 18)
    finally:
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_assigned_snapshot_spine_matches_artifact_with_lagging_watermark(
    tmp_path: Path,
) -> None:
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    watermark = datetime(2025, 2, 15, 23, 59, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5, observation_end="2031-01-01")
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": watermark}),
    )
    user_id = _insert_purchase_for_first_trigger_user(
        connection, datetime(2025, 2, 15, 12, tzinfo=UTC)
    )
    assert (
        _insert_purchase_for_first_trigger_user(connection, datetime(2025, 2, 16, 12, tzinfo=UTC))
        == user_id
    )
    reference = publish_unit_day_artifact(experiment, resolver, store)
    artifact_source = _artifact_source(store, reference, context)
    try:
        from increment.query.builders import (
            asof_group_summary,
            daily_group_summary,
            unit_day_panel,
            window_bound_stats,
        )

        native_source = bound_source(resolver)
        native_metric = _metric(native_source)
        artifact_metric = _metric(artifact_source)
        assert artifact_source._declared_observation_end() == date(2031, 1, 1)
        artifact_measure = artifact_source._manifest.measures[0]
        assert artifact_measure.certified_edge == date(2025, 2, 14)
        assert artifact_measure.event_horizon <= artifact_measure.certified_edge
        _assert_rows_equal(
            _moments(native_source, native_metric, grain="total"),
            _moments(artifact_source, artifact_metric, grain="total"),
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
        exposures = native_source._get_exposures()
        native_panel, native_spine, _, _, den_events, _, _, _ = (
            native_source._build_panel_for_metric(
                exposures, native_metric, population="assigned", use_cache=False
            )
        )
        den_panel = (
            unit_day_panel(
                exposures,
                den_events,
                experiment_definition(experiment, resolver),
                metric_name=native_metric.name,
                end_date=native_spine.ds.max(),
            )
            if den_events is not None
            else None
        )
        for grain, native_query in (
            (
                "daily",
                daily_group_summary(
                    window_bound_stats(native_panel, native_metric),
                    metric=native_metric,
                    den_panel=(
                        window_bound_stats(den_panel, native_metric)
                        if den_panel is not None
                        else None
                    ),
                ),
            ),
            ("asof", asof_group_summary(native_panel, native_metric, den_panel=den_panel)),
        ):
            native_rows = connection.to_pyarrow(native_query).to_pylist()
            artifact_rows = _moments(artifact_source, artifact_metric, grain=grain)
            _assert_rows_equal(
                native_rows,
                artifact_rows,
                ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
            )
    finally:
        artifact_source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_assigned_snapshot_unknown_completeness_uses_observed_capped_edge(
    tmp_path: Path,
) -> None:
    cutoff = datetime(2025, 2, 15, 12, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5, observation_end="2031-01-01")
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff),
    )
    _insert_purchase_for_first_trigger_user(connection, datetime(2025, 2, 10, 10, tzinfo=UTC))
    _insert_purchase_for_first_trigger_user(connection, datetime(2025, 2, 20, 10, tzinfo=UTC))
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(context, "trigger_population", "trigger_measure_stats"),
    )
    artifact_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(resolver)
        native_metric = _metric(native_source)
        artifact_metric = _metric(artifact_source)
        native_day = native_source.day_source(metrics=(native_metric,), population="triggered")
        artifact_day = artifact_source.day_source(
            metrics=(artifact_metric,), population="triggered"
        )
        expected_edges = (date(2025, 2, 15), None)
        assert native_day.triggered_observation_edges(native_metric) == expected_edges
        assert artifact_day.triggered_observation_edges(artifact_metric) == expected_edges
        exposures = native_source._get_exposures()
        _, native_spine, _, _, _, _, _, _ = native_source._build_panel_for_metric(
            exposures, native_metric, population="assigned", use_cache=False
        )
        native_edge = connection.to_pyarrow(
            native_spine.aggregate(edge=native_spine.ds.max())
        ).to_pylist()[0]["edge"]
        assert native_edge == date(2025, 2, 15)
        assert "certified_edge" not in artifact_source._manifest.measures[0].model_fields_set
        assert artifact_source._manifest.measures[0].observed_edge == date(2025, 2, 15)
        from increment.query.builders import unit_totals

        _, _, stats, _, _, _, _, data_as_of = native_source._build_panel_for_metric(
            exposures, native_metric, population="assigned", use_cache=False
        )
        native_totals = unit_totals(
            native_spine,
            stats,
            native_metric,
            experiment_definition(experiment, resolver),
            den_stats=None,
            data_as_of=data_as_of,
            warn_on_censoring=False,
        )
        exposed = connection.to_pyarrow(
            exposures.select("unit_id", "first_exposure_ts")
        ).to_pylist()
        expected_mature = {
            row["unit_id"]
            for row in exposed
            if row["first_exposure_ts"].date() + timedelta(days=5) <= cutoff.date()
        }
        actual_mature = {
            row["unit_id"]
            for row in connection.to_pyarrow(native_totals.select("unit_id")).to_pylist()
        }
        assert actual_mature == expected_mature
        _assert_rows_equal(
            _moments(native_source, native_metric, grain="total"),
            _moments(artifact_source, artifact_metric, grain="total"),
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
        from increment.query.builders import (
            asof_group_summary,
            daily_group_summary,
            unit_day_panel,
            window_bound_stats,
        )

        native_panel, _, _, _, den_events, _, _, _ = native_source._build_panel_for_metric(
            exposures, native_metric, population="assigned", use_cache=False
        )
        den_panel = (
            unit_day_panel(
                exposures,
                den_events,
                experiment_definition(experiment, resolver),
                metric_name=native_metric.name,
                end_date=native_edge,
            )
            if den_events is not None
            else None
        )
        native_queries = (
            daily_group_summary(
                window_bound_stats(native_panel, native_metric),
                metric=native_metric,
                den_panel=(
                    window_bound_stats(den_panel, native_metric) if den_panel is not None else None
                ),
            ),
            asof_group_summary(native_panel, native_metric, den_panel=den_panel),
        )
        for grain, native_query in zip(("daily", "asof"), native_queries, strict=True):
            native_rows = connection.to_pyarrow(native_query).to_pylist()
            artifact_rows = _moments(artifact_source, artifact_metric, grain=grain)
            _assert_rows_equal(
                native_rows,
                artifact_rows,
                ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
            )
    finally:
        artifact_source.close()
        resolver.close()


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
def test_ratio_snapshot_spine_uses_only_its_minimum_measure_edge(tmp_path: Path) -> None:
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    watermark = datetime(2025, 2, 15, 23, 59, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5)
    import yaml

    payload = yaml.safe_load(definitions.read_text())
    experiment_def = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment_def["plan"]["secondaries"].append("revenue_per_session")
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    connection, (native_experiment, native_resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": watermark}),
    )
    reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
    source = _artifact_source(store, reference, context)
    try:
        from increment.semantics.models import AnalysisPlan, Experiment

        ratio = _metric(source, "revenue_per_session")
        ratio_binding = next(
            binding
            for binding in source._manifest.metric_measures
            if binding.metric_name == ratio.name
        )
        unrelated_binding = next(
            binding
            for binding in source._manifest.metric_measures
            if binding.metric_name == "d7_retention"
        )
        edges = {
            ratio_binding.numerator_measure_key: date(2025, 1, 3),
            ratio_binding.denominator_measure_key: date(2025, 1, 5),
            unrelated_binding.measure_key: date(2025, 1, 20),
        }
        source._manifest = source._manifest.model_copy(
            update={
                "measures": tuple(
                    measure.model_copy(
                        update={"certified_edge": edges.get(measure.measure_key, date(2025, 1, 20))}
                    )
                    for measure in source._manifest.measures
                )
            }
        )
        experiment = Experiment(
            name=source.context.study_id,
            exposure="adopted",
            unit="unit_id",
            start=datetime.combine(source._manifest.first_ds, datetime.min.time()),
            control_group="control",
            day_boundary=source._manifest.day_boundary,
            plan=AnalysisPlan(),
        )
        edge, maturity_edge = source._observation_spine_edge(
            frozenset(
                {
                    ratio_binding.numerator_measure_key,
                    ratio_binding.denominator_measure_key,
                }
            ),
            source._ensure("measure_stats"),
            exposures=source._ensure("exposures"),
            experiment=experiment,
        )
        assert edge == date(2025, 1, 3)
        assert maturity_edge == date(2025, 1, 3)
    finally:
        source.close()
        native_resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_partial_watermark_ratio_native_matches_artifact_spine(tmp_path: Path) -> None:
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    watermark = datetime(2025, 1, 16, 0, 0, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5)
    import yaml

    payload = yaml.safe_load(definitions.read_text())
    experiment_def = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment_def["plan"]["secondaries"].append("revenue_per_session")
    experiment_def["breakouts"][0]["source"] = "event_log"
    experiment_def["factors"][0]["source"] = "event_log"
    ratio_def = next(item for item in payload["metrics"] if item["name"] == "revenue_per_session")
    ratio_def["denominator"]["fact"] = "session_end_unwatermarked"
    event_log_source = next(item for item in payload["fact_sources"] if item["name"] == "event_log")
    payload["fact_sources"].append(
        {
            "name": "unwatermarked_sessions",
            "sql": event_log_source["sql"],
            "timestamp_column": "event_at",
            "entities": ["user_id", "session_id"],
            "properties": event_log_source["properties"],
            "facts": [
                {
                    "name": "session_end_unwatermarked",
                    "column": "duration_s",
                    "description": "Session ended with duration in seconds",
                }
            ],
        }
    )
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    _, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": watermark}),
    )
    reference = publish_unit_day_artifact(
        experiment,
        resolver,
        store,
        extensions=_extensions(
            context, "trigger_population", "trigger_measure_stats", "breakout_dimension"
        ),
    )
    source = _artifact_source(store, reference, context)
    try:
        ratio = _metric(source, "revenue_per_session")
        native_root = bound_source(resolver)
        native_day = native_root.day_source(metrics=(ratio,), population="triggered")
        artifact_day = source.day_source(metrics=(ratio,), population="triggered")
        assert native_day.triggered_observation_edges(ratio) == (date(2025, 1, 15), None)
        assert artifact_day.triggered_observation_edges(ratio) == (date(2025, 1, 15), None)
        native_day_summary = native_root.day_source(metrics=(ratio,))
        _assert_rows_equal(
            _moments(native_day_summary, ratio, grain="daily"),
            _moments(source, ratio, grain="daily"),
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
        with pytest.warns(IncrementWarning):
            native_views = native_root.breakout_summaries(metrics=(ratio,), population="triggered")
        artifact_views = source.breakout_summaries(metrics=(ratio,), population="triggered")
        assert len(native_views) == len(artifact_views) == 1
        native_view = next(iter(native_views.values()))
        artifact_view = next(iter(artifact_views.values()))
        for family in ("group_summary", "daily_group_summary"):
            _assert_rows_equal(
                native_view[family].to_pylist(),
                artifact_view[family].to_pylist(),
                extra_keys=("country",),
                ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
            )
    finally:
        source.close()
        resolver.close()


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:metric .* has window_days=None")
def test_triggered_sitewide_ratio_requires_certified_watermark_for_each_component(
    tmp_path: Path,
) -> None:
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    watermark = datetime(2025, 2, 16, 0, 0, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=None)
    import yaml

    payload = yaml.safe_load(definitions.read_text())
    experiment_def = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment_def["plan"]["primary"] = "revenue_per_session"
    experiment_def["plan"]["secondaries"] = [
        name for name in experiment_def["plan"]["secondaries"] if name != "revenue_per_session"
    ]
    ratio_def = next(item for item in payload["metrics"] if item["name"] == "revenue_per_session")
    ratio_def["denominator"]["aggregation"] = "sum"
    ratio_def["numerator"].pop("window_days", None)
    ratio_def["denominator"].pop("window_days", None)
    ratio_def["denominator"]["fact"] = "session_end_unwatermarked"
    experiment_def["breakouts"][0]["source"] = "event_log"
    experiment_def["factors"][0]["source"] = "event_log"
    event_log_source = next(item for item in payload["fact_sources"] if item["name"] == "event_log")
    payload["fact_sources"].append(
        {
            "name": "unwatermarked_sessions",
            "sql": event_log_source["sql"],
            "timestamp_column": "event_at",
            "entities": ["user_id", "session_id"],
            "properties": event_log_source["properties"],
            "facts": [
                {
                    "name": "session_end_unwatermarked",
                    "column": "duration_s",
                    "description": "Session ended with duration in seconds",
                }
            ],
        }
    )
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    _, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"event_log": watermark}),
    )
    try:
        with pytest.raises(CapabilityError) as native_refused:
            sitewide(experiment, resolver, "revenue_per_session", population="triggered")
        reference = publish_unit_day_artifact(
            experiment,
            resolver,
            store,
            extensions=_extensions(context, "trigger_population", "assignment_counts"),
        )
        source = _artifact_source(store, reference, context)
        try:
            from types import SimpleNamespace

            artifact_metric = _metric(source, "revenue_per_session")
            with pytest.raises(CapabilityError) as artifact_refused:
                source._triggered_sitewide_preflight(
                    artifact_metric,
                    SimpleNamespace(
                        first_ds=source._artifact_experiment.start_day,
                        last_ds=source._artifact_experiment.end_day,
                    ),
                )
            assert artifact_refused.value.code == native_refused.value.code
        finally:
            source.close()
    finally:
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
def test_unknown_completeness_caps_maturity_at_cutoff(tmp_path: Path) -> None:
    cutoff = datetime(2025, 2, 15, 12, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5, observation_end="2031-01-01")
    from examples._seed import seed_event_log

    connection = ibis.duckdb.connect()
    seed_event_log(connection)
    event_log = connection.table("event_log", database="analytics")
    latest = connection.to_pyarrow(
        event_log.filter(
            (event_log.experiment_id == "new_onboarding_v2") & (event_log.event == "page_view")
        )
        .order_by(event_log.event_at.desc())
        .limit(1)
    ).to_pylist()[0]
    connection.raw_sql(
        "UPDATE analytics.event_log "
        "SET event_at = TIMESTAMP '2025-02-12 10:00:00' "
        f"WHERE user_id = '{latest['user_id']}' AND event = 'page_view'"
    )
    _insert_purchase_for_first_trigger_user(connection, datetime(2025, 2, 20, 10, tzinfo=UTC))
    experiment, resolver = from_definitions(
        definitions,
        connection,
        experiment_name="new_onboarding_v2",
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff),
    )
    try:
        from increment.query.builders import unit_totals

        source = bound_source(resolver)
        metric = _metric(source)
        exposures = source._get_exposures()
        _, spine, stats, _, _, _, _, data_as_of = source._build_panel_for_metric(
            exposures, metric, population="assigned", use_cache=False
        )
        totals = unit_totals(
            spine,
            stats,
            metric,
            experiment_definition(experiment, resolver),
            data_as_of=data_as_of,
            warn_on_censoring=False,
        )
        loaded_through = connection.to_pyarrow(
            ibis.memtable({"_": [0]}).mutate(_as_of=data_as_of)
        ).to_pylist()[0]["_as_of"]
        assert loaded_through <= cutoff.date()
        exposed = connection.to_pyarrow(
            exposures.select("unit_id", "first_exposure_ts")
        ).to_pylist()
        assert any(row["first_exposure_ts"].date() == date(2025, 2, 12) for row in exposed)
        expected_mature = {
            row["unit_id"]
            for row in exposed
            if row["first_exposure_ts"].date() + timedelta(days=5) <= cutoff.date()
        }
        actual_mature = {
            row["unit_id"] for row in connection.to_pyarrow(totals.select("unit_id")).to_pylist()
        }
        assert actual_mature == expected_mature
    finally:
        cast(Any, resolver).close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
def test_cutoff_only_publication_bounds_eventless_measure(tmp_path: Path) -> None:
    from increment._window import NO_DATA_SIGNAL

    cutoff = datetime(2025, 2, 15, 12, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=5, observation_end="2031-01-01")
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff),
    )
    connection.raw_sql("DELETE FROM analytics.event_log WHERE event = 'purchase'")
    reference = publish_unit_day_artifact(experiment, resolver, store)
    source = _artifact_source(store, reference, context)
    try:
        binding = next(
            item for item in source._manifest.metric_measures if item.metric_name == "purchase_rate"
        )
        measure = next(
            item for item in source._manifest.measures if item.measure_key == binding.measure_key
        )
        assert measure.event_horizon == NO_DATA_SIGNAL
        assert measure.observed_edge == date(2025, 2, 15)
    finally:
        source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.parametrize(
    ("evidence", "retained_cutoff"),
    [
        (
            SourceSnapshotEvidence(datetime(2025, 2, 15, 12, tzinfo=UTC)),
            datetime(2025, 2, 15, 12, tzinfo=UTC),
        ),
        (None, None),
    ],
)
def test_publication_retains_observation_cutoff_only_when_evidence_supplies_it(
    tmp_path: Path, evidence: SourceSnapshotEvidence | None, retained_cutoff: datetime | None
) -> None:
    """A manifest carries the snapshot cutoff it was published under, and none without evidence."""
    definitions = _triggered_definitions(tmp_path, window_days=5, observation_end="2031-01-01")
    _connection, (experiment, resolver), context, store = _native(
        definitions=definitions, source_snapshot_evidence=evidence
    )
    reference = publish_unit_day_artifact(experiment, resolver, store)
    source = _artifact_source(store, reference, context)
    try:
        assert source.manifest.observation_cutoff_ts == retained_cutoff
    finally:
        source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
def test_triggered_read_of_cutoff_artifact_matches_native(tmp_path: Path) -> None:
    """A triggered read of an artifact published under a snapshot cutoff matches the native read."""
    definitions = _triggered_definitions(
        tmp_path, window_days=None, observation_end="2031-01-01", trigger_fact="session_start"
    )
    cutoff = datetime(2025, 1, 23, 9, tzinfo=UTC)
    evidence = SourceSnapshotEvidence(cutoff)
    connection, (native_experiment, native_resolver), context, store = _native(
        definitions=definitions, source_snapshot_evidence=evidence
    )
    event_log = connection.table("event_log", database="analytics")
    first_seen = (
        event_log.filter(
            (event_log.experiment_id == "new_onboarding_v2") & (event_log.event == "page_view")
        )
        .group_by("user_id")
        .agg(first_ts=event_log.event_at.min())
    )
    # A unit enrolled before the cutoff is first triggered after it, so only the trigger anchor
    # excludes its post-cutoff outcomes. Exposure anchoring alone would keep them.
    triggers = (
        event_log.filter(event_log.event == "session_start")
        .group_by("user_id")
        .agg(first_trigger=event_log.event_at.min())
    )
    joined = first_seen.join(triggers, "user_id")
    straddling = joined.filter(
        (joined.first_ts <= cutoff.replace(tzinfo=None))
        & (joined.first_trigger > cutoff.replace(tzinfo=None))
    )
    assert connection.to_pyarrow(straddling).to_pylist()
    requests = _extensions(
        context, "assignment_counts", "trigger_population", "trigger_measure_stats"
    )
    reference = publish_unit_day_artifact(
        native_experiment, native_resolver, store, extensions=requests
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        assert _assignment_counts(adopted_source, population="assigned") == _assignment_counts(
            native_source, population="assigned"
        )
        native_rows = _moments(native_source.triggered_source(), _metric(native_source))
        adopted_rows = _moments(adopted_source.triggered_source(), _metric(adopted_source))
        _assert_rows_equal(
            native_rows,
            adopted_rows,
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
    finally:
        adopted_source.close()
        native_resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_cutoff_only_avg_calendar_day_parity_keeps_zero_days_to_cutoff(
    tmp_path: Path,
) -> None:
    import yaml

    cutoff = datetime(2025, 2, 15, 12, tzinfo=UTC)
    definitions = _triggered_definitions(tmp_path, window_days=None, observation_end="2031-01-01")
    payload = yaml.safe_load(definitions.read_text())
    metric_def = next(item for item in payload["metrics"] if item["name"] == "purchase_rate")
    metric_def["type"] = "mean"
    metric_def["aggregation"] = "avg_calendar_day"
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    connection, (experiment, resolver), context, store = _native(
        definitions=definitions,
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff),
    )
    _insert_purchase_for_first_trigger_user(connection, datetime(2025, 2, 10, 10, tzinfo=UTC))
    _insert_purchase_for_first_trigger_user(connection, datetime(2025, 2, 20, 10, tzinfo=UTC))
    reference = publish_unit_day_artifact(experiment, resolver, store)
    artifact_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(resolver)
        native_metric = _metric(native_source)
        artifact_metric = _metric(artifact_source)
        assert native_metric.aggregation == "avg_calendar_day"
        _, spine, *_ = native_source._build_panel_for_metric(
            native_source._get_exposures(),
            native_metric,
            population="assigned",
            use_cache=False,
        )
        native_edge = connection.to_pyarrow(spine.aggregate(edge=spine.ds.max())).to_pylist()[0][
            "edge"
        ]
        assert native_edge == date(2025, 2, 15)
        assert artifact_source._manifest.measures[0].observed_edge == date(2025, 2, 15)
        for grain in ("total", "daily", "asof"):
            _assert_rows_equal(
                _moments(native_source, native_metric, grain=grain),
                _moments(artifact_source, artifact_metric, grain=grain),
                ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
            )
    finally:
        artifact_source.close()
        resolver.close()


@pytest.mark.filterwarnings("ignore:fetch_arrow_table\\(\\) is deprecated:DeprecationWarning")
@pytest.mark.slow
def test_unpinned_avg_calendar_day_asof_uses_declared_horizon(tmp_path: Path) -> None:
    import yaml

    horizon = date(2025, 3, 1)
    definitions = _triggered_definitions(
        tmp_path, window_days=None, observation_end=horizon.isoformat()
    )
    payload = yaml.safe_load(definitions.read_text())
    metric_def = next(item for item in payload["metrics"] if item["name"] == "purchase_rate")
    metric_def["type"] = "mean"
    metric_def["aggregation"] = "avg_calendar_day"
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    connection, (experiment, resolver), context, store = _native(definitions=definitions)
    reference = publish_unit_day_artifact(experiment, resolver, store)
    artifact_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(resolver)
        native_metric = _metric(native_source)
        artifact_metric = _metric(artifact_source)
        native_rows = _moments(native_source, native_metric, grain="asof")
        artifact_rows = _moments(artifact_source, artifact_metric, grain="asof")
        _assert_rows_equal(
            native_rows,
            artifact_rows,
            ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
        )
        panel, *_ = native_source._build_asof_panels(
            native_source._get_exposures(), native_metric, horizon_metrics=(native_metric,)
        )
        unit_values: dict[tuple[str, str], list[float]] = {}
        for row in connection.to_pyarrow(panel.filter(panel.ds <= horizon)).to_pylist():
            key = (row["group_id"], row["unit_id"])
            state = unit_values.setdefault(key, [0.0, 0.0])
            state[0] += row["sum_value"]
            state[1] += 1.0
        expected_by_group: dict[str, list[float]] = {}
        for (group_id, _unit_id), (sum_value, day_count) in unit_values.items():
            expected_by_group.setdefault(group_id, []).append(sum_value / day_count)
        horizon_rows = [row for row in native_rows if row["ds"] == horizon]
        assert horizon_rows
        for row in horizon_rows:
            group_values = expected_by_group[row["group_id"]]
            expected_ref_y = sum(group_values) / len(group_values)
            assert row["ref_y"] == pytest.approx(expected_ref_y)
    finally:
        artifact_source.close()
        resolver.close()


@_shared_publication
def test_absent_extension_is_identical_coded_refusal(published_pair: tuple[Any, ...]) -> None:
    _native_pair, _adopted, context, store, reference = published_pair
    adopted_source = _artifact_source(store, reference, context)
    try:
        metric = _metric(adopted_source)
        with pytest.raises(ArtifactContractError) as raised:
            _moments(adopted_source, metric, by=["country"])
        assert raised.value.code == "artifact.extension.missing"
    finally:
        adopted_source.close()


def test_fixed_trusted_ref_tamper_is_rejected(fresh_publication: tuple[Any, ...]) -> None:
    _connection, _native_pair, context, store, reference = fresh_publication
    tampered = reference.model_copy(update={"manifest_sha256": "0" * 64})
    with pytest.raises(ArtifactContractError) as raised:
        from_unit_day_artifact(store, tampered, expected_context=context)
    assert raised.value.code == "artifact.refresh.invalid_ref"


# Guards both base-role manifest bindings against identity, role, and primary-key drift.
@pytest.mark.parametrize("role", ["exposures", "measure_stats"])
@pytest.mark.parametrize("mutation", ["artifact_id", "role", "primary_key"])
def test_manifest_base_relation_mutations_refuse_exactly(
    fresh_published_pair: tuple[Any, ...], role: str, mutation: str
) -> None:
    _native_pair, _adopted, context, store, reference = fresh_published_pair
    source = _artifact_source(store, reference, context)
    relation = getattr(source.manifest.base, role)
    if mutation == "artifact_id":
        updates = {"artifact_id": uuid4()}
    elif mutation == "role":
        updates = {"role": "measure_stats" if role == "exposures" else "exposures"}
    else:
        updates = {
            "primary_key": (
                ("unit_id", "experiment_id")
                if role == "exposures"
                else ("experiment_id", "ds", "unit_id", "measure_key")
            )
        }
    bad_relation = relation.model_copy(update=updates)
    source._manifest = source.manifest.model_copy(
        update={"base": source.manifest.base.model_copy(update={role: bad_relation})}
    )
    try:
        with pytest.raises(ArtifactContractError) as raised:
            _moments(source, _metric(source))
        assert raised.value.code == "artifact.snapshot.mixed"
    finally:
        source.close()


# Replacing both artifact and caller ref together remains outside this race guard.


# Guards a verify-then-rebind race by mutating the physical relation after verification.
@pytest.mark.slow
def test_verify_then_rebind_keeps_the_original_snapshot() -> None:
    connection, (native_experiment, native_resolver), context, store = _native()
    reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
    state: dict[str, Any] = {"rebound": False, "rebound_rows": [], "warehouse_rows": []}

    class RacingSnapshot:
        def __init__(self, snapshot: Any, owner: Any) -> None:
            self._snapshot = snapshot
            self._owner = owner
            self.artifact_id = snapshot.artifact_id
            self.generation_id = snapshot.generation_id

        def read_manifest(self, locator: Any, *, expected_sha256: str) -> Any:
            return self._snapshot.read_manifest(locator, expected_sha256=expected_sha256)

        def verify_relation(self, relation: Any, *, expected_role: str) -> Any:
            result = self._snapshot.verify_relation(relation, expected_role=expected_role)
            if expected_role == "measure_stats":
                relation_name = relation.relation.name
                relation_schema = relation.relation.schema_name
                self._owner.connection.raw_sql(
                    f'UPDATE "{relation_schema}"."{relation_name}" '
                    "SET sum_value = 999999.0, min_value = 999999.0, max_value = 999999.0"
                )
                state["warehouse_rows"] = self._owner.connection.to_pyarrow(
                    self._owner.connection.table(relation_name, database=relation_schema)
                ).to_pylist()
            self._owner.rebound_rows = [
                {
                    "experiment_id": "rebound",
                    "unit_id": "replacement",
                    "group_id": "replacement",
                }
            ]
            state["rebound"] = True
            state["rebound_rows"] = self._owner.rebound_rows
            return result

        def execute(self, expression: Any) -> Any:
            return self._snapshot.execute(expression)

    class RacingStore:
        rebound_rows: list[dict[str, str]] = []

        def __init__(self) -> None:
            self.connection = connection

        def validate_locator(self, locator: Any, **kwargs: Any) -> None:
            store.validate_locator(locator, **kwargs)

        @contextmanager
        def open_snapshot(self, fixed_ref: Any):
            with store.open_snapshot(fixed_ref) as snapshot:
                yield RacingSnapshot(snapshot, self)

    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        cast(ArtifactStore, RacingStore()), reference, expected_context=context
    )
    from increment.estimation.engine import Method

    unadjusted = Method(name="unadjusted")
    try:
        rows = lift_rows(
            view_readout(adopted_experiment, adopted_resolver, metrics=["purchase_rate"])
        )
        assert state["rebound"]
        assert state["rebound_rows"][0]["unit_id"] == "replacement"
        assert state["warehouse_rows"]
        assert state["warehouse_rows"][0]["sum_value"] == 999999.0
        assert rows[0].require_lift().value == pytest.approx(
            lift_rows(
                view_readout(
                    native_experiment,
                    native_resolver,
                    metrics=["purchase_rate"],
                    decision_method=unadjusted,
                )
            )[0]
            .require_lift()
            .value
        )
        assert rows[0].require_lift().value != 999999.0
    finally:
        adopted_resolver.close()
        native_resolver.close()


@pytest.mark.slow
@_shared_covariate_publication
def test_export_and_fused_breakout_summaries_match_the_definitions_source(
    tmp_path: Path, sitewide_publication
) -> None:
    _connection, (native_experiment, native_resolver), context, store, reference = (
        sitewide_publication
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        native_views = native_source.breakout_summaries(metrics=(native_metric,))
        adopted_views = adopted_source.breakout_summaries(metrics=(adopted_metric,))
        assert set(native_views) == set(adopted_views)
        for key in native_views:
            _assert_rows_equal(
                native_views[key]["group_summary"].to_pylist(),
                adopted_views[key]["group_summary"].to_pylist(),
                extra_keys=("country",),
            )
            _assert_rows_equal(
                native_views[key]["daily_group_summary"].to_pylist(),
                adopted_views[key]["daily_group_summary"].to_pylist(),
                extra_keys=("country",),
                ignored_fields=frozenset({"ref_x", "cx1", "cx2", "cxy", "cxd", "x_role"}),
            )

        import pyarrow.parquet as pq

        native_path = tmp_path / "native.parquet"
        adopted_path = tmp_path / "adopted.parquet"
        native_source.export_moments(native_path)
        adopted_source.export_moments(adopted_path)
        native_rows = [
            row
            for row in pq.read_table(native_path).to_pylist()
            if row["metric"] == "purchase_rate"
        ]
        adopted_rows = [
            row
            for row in pq.read_table(adopted_path).to_pylist()
            if row["metric"] == "purchase_rate"
        ]
        exported_fields = (
            "experiment_id",
            "metric",
            "group_id",
            "n",
            "ref_y",
            "cy1",
            "cy2",
            "successes",
        )
        _assert_rows_equal(
            [{field: row[field] for field in exported_fields} for row in native_rows],
            [{field: row[field] for field in exported_fields} for row in adopted_rows],
        )
        assert all(type(row["successes"]) is int for row in adopted_rows)
        assert {row["moments_format"] for row in adopted_rows} == {12}
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


# Guards caller-pinned context and generation values before any store access.
def test_caller_trusted_context_and_generation_are_not_replaceable(
    fresh_publication: tuple[Any, ...], example_definitions: Path
) -> None:
    connection, _native_pair, context, store, reference = fresh_publication
    from increment.query.artifact_publish import artifact_context
    from increment.semantics.loader import load

    other_definitions = load(example_definitions)
    other_experiment = next(
        item for item in other_definitions.experiments if item.name == "pricing_tier_test"
    )
    _other, other_resolver = from_definitions(
        example_definitions, connection, experiment_name="pricing_tier_test"
    )
    other_context = artifact_context(other_definitions, other_experiment, "error")
    try:
        with pytest.raises(ArtifactContractError) as context_error:
            from_unit_day_artifact(store, reference, expected_context=other_context)
        assert context_error.value.code == "artifact.refresh.context_mismatch"
        bad_generation = reference.model_copy(update={"generation_id": uuid4()})
        with pytest.raises(ArtifactContractError) as generation_error:
            from_unit_day_artifact(store, bad_generation, expected_context=context)
        assert generation_error.value.code == "artifact.refresh.invalid_ref"

        class NoStoreAccess:
            def validate_locator(self, *_args: Any, **_kwargs: Any) -> None:
                raise AssertionError("context validation reached the store")

            def open_snapshot(self, *_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("context validation reached the store")

        unsupported_context = context.model_copy(update={"context_format": 1})
        with pytest.raises(ArtifactContractError) as format_error:
            from_unit_day_artifact(
                cast(ArtifactStore, NoStoreAccess()),
                reference,
                expected_context=unsupported_context,
            )
        assert format_error.value.code == "artifact.format.unsupported"
    finally:
        cast(Any, other_resolver).close()


def test_base_relation_generation_binding_is_coded(fresh_published_pair: tuple[Any, ...]) -> None:
    _native_pair, _adopted, context, store, reference = fresh_published_pair
    source = _artifact_source(store, reference, context)
    base = source.manifest.base
    bad_exposures = base.exposures.model_copy(update={"generation_id": uuid4()})
    source._manifest = source.manifest.model_copy(
        update={"base": base.model_copy(update={"exposures": bad_exposures})}
    )
    try:
        with pytest.raises(ArtifactContractError) as raised:
            _moments(source, _metric(source))
        assert raised.value.code == "artifact.snapshot.mixed"
    finally:
        source.close()


# Guards adopted base rows against key, domain, duplicate, impossible, and non-finite mutations.
# One mutation per refusal code stays in the fast tier; the rest publish a fresh artifact each.
@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("exposure_key", "artifact.snapshot.mixed"),
        pytest.param("exposure_date", "artifact.snapshot.mixed", marks=pytest.mark.slow),
        pytest.param("undeclared_measure", "artifact.snapshot.mixed", marks=pytest.mark.slow),
        pytest.param("out_of_domain_day", "artifact.snapshot.mixed", marks=pytest.mark.slow),
        ("duplicate_key", "artifact.digest.primary_key"),
        pytest.param("impossible_stats", "artifact.snapshot.mixed", marks=pytest.mark.slow),
        ("nonfinite_stats", "artifact.digest.nullable"),
    ],
)
def test_adopted_row_mutations_refuse_with_exact_codes(mutation: str, expected_code: str) -> None:
    connection, (experiment, resolver), context, store = _native()
    reference = publish_unit_day_artifact(experiment, resolver, store)
    source = _artifact_source(store, reference, context)
    try:
        role = "exposures" if mutation.startswith("exposure") else "measure_stats"
        relation = getattr(source.manifest.base, role)
        rows = connection.to_pyarrow(
            connection.table(relation.relation.name, database=relation.relation.schema_name)
        ).to_pylist()
        assert rows
        if mutation == "exposure_key":
            rows[0]["experiment_id"] = "tampered_experiment"
        elif mutation == "exposure_date":
            rows[0]["first_exposure_date"] = rows[0]["first_exposure_date"] + timedelta(days=1)
        elif mutation == "undeclared_measure":
            rows[0]["measure_key"] = "undeclared_measure"
        elif mutation == "out_of_domain_day":
            rows[0]["ds"] = date(1900, 1, 1)
        elif mutation == "duplicate_key":
            rows.append(dict(rows[0]))
        elif mutation == "impossible_stats":
            rows[0]["n_events"] = 0
        else:
            rows[0]["sum_value"] = float("nan")
        _replace_artifact_relation(connection, relation, role, [dict(row) for row in rows])
        with pytest.raises(Exception) as raised:
            _moments(source, _metric(source))
        assert raised.value.code == expected_code  # ty: ignore[unresolved-attribute]
    finally:
        source.close()
        resolver.close()


# Guards publication from exposing a manifest after impossible sufficient statistics.
@pytest.mark.parametrize("mutation", ["invalid_n_events", "inconsistent_extrema"])
def test_publication_impossible_aggregate_refuses_and_leaves_no_manifest(
    mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection, (experiment, resolver), _context, store = _native()
    from increment.query import artifact_publish as artifact_publish_module

    original = artifact_publish_module.post_exposure_stats

    def invalid_stats(*args: Any, **kwargs: Any) -> Any:
        stats = original(*args, **kwargs)
        rows = connection.to_pyarrow(stats).to_pylist()
        if rows:
            if mutation == "invalid_n_events":
                rows[0]["n_events"] = 0
            else:
                rows[0]["sum_value"] = float(rows[0]["min_value"]) - 1.0
        return ibis.memtable(rows)

    monkeypatch.setattr(artifact_publish_module, "post_exposure_stats", invalid_stats)
    try:
        with pytest.raises(Exception) as raised:
            publish_unit_day_artifact(experiment, resolver, store)
        assert raised.value.code == "artifact.aggregate.impossible"  # ty: ignore[unresolved-attribute]
        assert store.visible_manifests == ()
    finally:
        resolver.close()


# Guards one frozen artifact.extension.missing refusal for every absent extension family.
@_shared_publication
@pytest.mark.parametrize(
    ("kind", "request_payload"),
    [
        (
            "breakout_dimension",
            {"kind": "breakout_dimension", "property_name": "country", "source_name": "event_log"},
        ),
        (
            "factor_dimension",
            {"kind": "factor_dimension", "property_name": "country", "source_name": "event_log"},
        ),
        ("cluster_identity", {"kind": "cluster_identity", "cluster_name": "account"}),
        ("cuped_preperiod", {"kind": "cuped_preperiod", "metric_name": "purchase_rate"}),
        ("assignment_counts", {"kind": "assignment_counts", "populations": ("assigned",)}),
        ("trigger_population", {"kind": "trigger_population", "trigger_name": "clicked"}),
        ("encouragement_uptake", {"kind": "encouragement_uptake", "uptake_name": "clicked"}),
        ("site_volume", {"kind": "site_volume", "metric_names": ("purchase_rate",)}),
    ],
)
def test_every_absent_extension_family_has_the_same_coded_refusal(
    published_pair: tuple[Any, ...], kind: str, request_payload: dict[str, Any]
) -> None:
    _native_pair, _adopted, context, store, reference = published_pair
    assert request_payload["kind"] == kind
    adopted_source = _artifact_source(store, reference, context)
    try:
        with pytest.raises(ArtifactContractError) as adopted_error:
            adopted_source._extension(request_payload)
        assert adopted_error.value.code == "artifact.extension.missing"
    finally:
        adopted_source.close()
    from increment.query.artifact_extensions import read_extension

    with store.open_snapshot(reference) as snapshot:
        with pytest.raises(ArtifactContractError) as native_error:
            read_extension(
                snapshot,
                None,
                request=request_payload,
                context=context,
                experiment_id=reference.artifact_id.hex,
            )
    assert native_error.value.code == "artifact.extension.missing"


@pytest.mark.slow
def test_site_volume_zero_relation_and_incomplete_coverage_are_distinct(
    tmp_path: Path,
) -> None:
    from increment.query.artifact_extensions import read_site_volume_extension

    connection, (native_experiment, native_resolver), context, store = _native(
        definitions=_definitions(tmp_path, site_volume_only=True),
        source_snapshot_evidence=SourceSnapshotEvidence(
            datetime(2030, 1, 1, tzinfo=UTC), {"event_log": datetime(2030, 1, 1, tzinfo=UTC)}
        ),
    )
    connection.raw_sql("DELETE FROM analytics.event_log WHERE event = 'purchase'")
    request = _extensions(context, "site_volume")[0]
    reference = publish_unit_day_artifact(
        native_experiment, native_resolver, store, extensions=(request,)
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    adopted_source = _artifact_source(store, reference, context)
    try:
        metric = _metric(adopted_source)
        extension = next(
            item for item in adopted_source.manifest.extensions if item.kind == "site_volume"
        )
        with store.open_snapshot(reference) as snapshot:
            rows = read_site_volume_extension(
                snapshot,
                extension,
                request=request,
                context=context,
                experiment_id=reference.artifact_id.hex,
            )
        assert rows
        assert all(row["n_events"] == 0 and row["sum_value"] == 0.0 for row in rows)
        assert adopted_source.sitewide_evidence(metric).site_total == 0.0
        incomplete = extension.model_copy(
            update={
                "last_ds": extension.last_ds + timedelta(days=1),
                "freshness": extension.freshness.model_copy(update={"declared_complete": False}),
            }
        )
        with store.open_snapshot(reference) as snapshot:
            with pytest.raises(ArtifactContractError) as raised:
                read_site_volume_extension(
                    snapshot,
                    incomplete,
                    request=request,
                    context=context,
                    experiment_id=reference.artifact_id.hex,
                )
        assert raised.value.code == "artifact.extension.invalid"
    finally:
        adopted_source.close()
        adopted_resolver.close()
        native_resolver.close()


def _publication_context() -> Any:
    import hashlib

    from increment.query.artifact_contract import ARTIFACT_DOMAIN_ROOT
    from increment.semantics.artifact import ArtifactContext

    payload = (
        '{"context_format":2,"experiment_name":"demo",'
        '"window_days":{"end":null,"observation_horizon":null,"start":"2025-01-01"}}'
    )
    return ArtifactContext(
        canonical_json=payload,
        sha256=hashlib.sha256(ARTIFACT_DOMAIN_ROOT + b"context\x00" + payload.encode()).hexdigest(),
    )


def _publish_and_open_exposures(
    directory: Path, rows: int, *, memory_limit: str | None = None
) -> dict[str, Any]:
    """Publish a `rows`-row exposures relation on a fresh file-backed DuckDB,
    then open the artifact and verify that relation. Reports the relation ref
    and the Python-heap peak (MiB) and wall time of each step."""
    import time
    import tracemalloc
    from datetime import UTC, datetime

    from increment.query.artifact_digest import manifest_sha256
    from increment.query.session import WarehouseArtifactStore
    from increment.semantics.artifact import (
        BaseRelations,
        MeasureManifest,
        UnitDayArtifactManifest,
    )

    def traced(step: Any) -> tuple[Any, float, float]:
        tracemalloc.start()
        started = time.perf_counter()
        try:
            result = step()
            peak = tracemalloc.get_traced_memory()[1] / 1024**2
            return result, peak, time.perf_counter() - started
        finally:
            tracemalloc.stop()

    con = ibis.duckdb.connect(str(directory / "warehouse.duckdb"), threads=1)
    try:
        if memory_limit is not None:
            con.raw_sql(f"SET memory_limit='{memory_limit}'")
            con.raw_sql(f"SET temp_directory='{directory / 'spill'}'")
        con.raw_sql(
            f"""create table exposures_source as select 'exp1' as experiment_id,
            'unit_' || i as unit_id,
            CASE WHEN i % 2 = 0 THEN 'control' ELSE 'treatment' END as group_id,
            (TIMESTAMPTZ '2024-01-01 00:00:00+00' + to_microseconds(i)) as first_exposure_ts,
            DATE '2024-01-01' as first_exposure_date
            from range({rows}) t(i)"""
        )
        table = con.table("exposures_source")
        stats = ibis.memtable(
            [
                {
                    "experiment_id": "exp1",
                    "unit_id": "unit_0",
                    "ds": date(2024, 1, 1),
                    "measure_key": "measure_a",
                    "n_events": 1,
                    "sum_value": 2.0,
                    "min_value": 2.0,
                    "max_value": 2.0,
                }
            ]
        )
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        context = _publication_context()
        with store.begin_publication(expected_context=context) as warm:
            warm.write_relation("exposures", table.limit(10))

        def publish() -> Any:
            with store.begin_publication(expected_context=context) as publication:
                exposures = publication.write_relation("exposures", table)
                body: dict[str, Any] = {
                    "artifact_format": 1,
                    "artifact_id": publication.artifact_id,
                    "generation_id": publication.generation_id,
                    "experiment_id": "exp1",
                    "created_at": datetime(2024, 1, 1, tzinfo=UTC),
                    "day_boundary": "UTC",
                    "first_ds": date(2024, 1, 1),
                    "last_ds": date(2024, 1, 1),
                    "base": BaseRelations(
                        exposures=exposures,
                        measure_stats=publication.write_relation("measure_stats", stats),
                    ),
                    "measures": (
                        MeasureManifest(
                            measure_key="measure_a",
                            source_provenance_sha256="0" * 64,
                            freshness={
                                "loaded_through": date(2024, 1, 1),
                                "declared_complete": True,
                            },
                        ),
                    ),
                    "metric_measures": (),
                    "context": context,
                }
                prototype = UnitDayArtifactManifest.model_construct(**body, manifest_sha256="")
                body["manifest_sha256"] = manifest_sha256(prototype)
                return publication.publish_manifest(UnitDayArtifactManifest(**body)), exposures

        (ref, exposures), publish_peak, publish_seconds = traced(publish)

        def open_and_verify() -> int:
            with store.open_snapshot(ref) as snapshot:
                verified = snapshot.verify_relation(exposures, expected_role="exposures")
                return int(con.to_pyarrow(verified.count()).as_py())

        verified_rows, open_peak, open_seconds = traced(open_and_verify)
        return {
            "exposures": exposures,
            "verified_rows": verified_rows,
            "publish_peak_mib": publish_peak,
            "open_peak_mib": open_peak,
            "publish_seconds": publish_seconds,
            "open_seconds": open_seconds,
        }
    finally:
        con.disconnect()


# Both scale tests read the same unconstrained 1M-row run: publishing it once
# per module halves their cost, and the group keeps them on one worker so the
# module fixture is not rebuilt per xdist process.
@pytest.fixture(scope="module")
def unconstrained_million_row_publication(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    return _publish_and_open_exposures(tmp_path_factory.mktemp("million-rows"), 1_000_000)


# Neither publishing nor opening may pull warehouse-scale data into the Python
# heap: the content digest runs in the warehouse and returns at most 4,096
# bucket rows, so the heap peak must not track relation size.
@pytest.mark.slow
@pytest.mark.xdist_group("artifact_scale")
def test_publish_and_open_python_heap_does_not_grow_with_relation_size(
    tmp_path: Path, unconstrained_million_row_publication: dict[str, Any]
) -> None:
    small = _publish_and_open_exposures(tmp_path, 5_000)
    large = unconstrained_million_row_publication
    assert (small["verified_rows"], large["verified_rows"]) == (5_000, 1_000_000)
    for step in ("publish_peak_mib", "open_peak_mib"):
        assert small[step] < 6.0, (step, small, large)
        assert large[step] < small[step] + 2.0, (step, small, large)


# The warehouse-side share is governed by the warehouse's own memory manager:
# under a 64 MB DuckDB limit with a spill directory, publishing and verifying a
# 1M-row relation still succeed, with the digest an unconstrained run computes.
@pytest.mark.slow
@pytest.mark.xdist_group("artifact_scale")
def test_publish_and_open_complete_under_a_tight_duckdb_memory_limit(
    tmp_path: Path, unconstrained_million_row_publication: dict[str, Any]
) -> None:
    free = unconstrained_million_row_publication
    limited = _publish_and_open_exposures(tmp_path, 1_000_000, memory_limit="64MB")
    assert limited["verified_rows"] == 1_000_000
    assert limited["exposures"].digest_format == 4
    assert limited["exposures"].content_sha256 == free["exposures"].content_sha256


@pytest.mark.slow
def test_publication_validates_statistics_with_bounded_sql_reduction(monkeypatch):
    from increment.query import artifact_publish as module
    from increment.query.artifact_digest import digest_relation_sql_v2

    con, (experiment, resolver), _context, store = _native(
        definitions=Path(__file__).resolve().parents[1] / "examples" / "definitions"
    )
    arrow = con.to_pyarrow
    validated_columns = []

    def guarded(expression, **kwargs):
        columns = getattr(expression, "columns", ())
        assert "unit_id" not in columns, "unit statistics fetched in full"
        assert "measure_key" not in columns, "unit statistics fetched in full"
        return arrow(expression, **kwargs)

    original = module.ArtifactPublisher._validate_stats_relation

    def checked(self, stats):
        validated_columns.append(tuple(stats.schema().names))
        return original(self, stats)

    monkeypatch.setattr(con, "to_pyarrow", guarded)
    monkeypatch.setattr(module.ArtifactPublisher, "_validate_stats_relation", checked)
    try:
        ref = publish_unit_day_artifact(experiment, resolver, store)
        with store.open_snapshot(ref) as snapshot:
            manifest = snapshot.read_manifest(ref.manifest, expected_sha256=ref.manifest_sha256)
        measure = manifest.base.measure_stats
        assert validated_columns
        monkeypatch.setattr(con, "to_pyarrow", arrow)
        assert all("unit_id" in columns for columns in validated_columns)
        stored = con.table(measure.relation.name, database="artifacts")
        rows = arrow(stored).to_pylist()
        recomputed = digest_relation_sql_v2(
            con,
            stored,
            "measure_stats",
            ARTIFACT_RELATION_SCHEMAS["measure_stats"],
            primary_key=ARTIFACT_RELATION_PRIMARY_KEYS["measure_stats"],
        )
        assert measure.digest_format == 4
        assert recomputed.content_sha256 == measure.content_sha256
        assert manifest.last_ds == max(row["ds"] for row in rows)
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize("single_metric", [True, False])
def test_publication_keeps_validated_stats_when_source_changes(
    monkeypatch, tmp_path, single_metric
):
    from examples._seed import seed_event_log
    from increment.query.artifact_publish import ArtifactPublisher

    con, (experiment, resolver), context, store = _native(
        definitions=_definitions(tmp_path, open_ended=True, site_volume_only=single_metric)
    )
    seed_event_log(con, n_units=200)
    baseline_ref = publish_unit_day_artifact(experiment, resolver, store)
    with store.open_snapshot(baseline_ref) as snapshot:
        baseline_manifest = snapshot.read_manifest(
            baseline_ref.manifest, expected_sha256=baseline_ref.manifest_sha256
        )
        baseline_stats = snapshot.verify_relation(
            baseline_manifest.base.measure_stats, expected_role="measure_stats"
        )
        baseline_rows = con.to_pyarrow(baseline_stats).to_pylist()
    baseline_experiment, baseline_resolver = from_unit_day_artifact(
        store, baseline_ref, expected_context=context
    )
    validate = ArtifactPublisher._validate_stats_relation
    validated_rows = []
    columns = ["unit_id", "ds", "n_events", "sum_value", "min_value", "max_value"]

    def validate_then_change(self, stats):
        last_ds = validate(self, stats)
        validated_rows.extend(con.to_pyarrow(stats.select(columns)).to_pylist())
        con.raw_sql(
            "UPDATE analytics.event_log SET event_at = event_at + INTERVAL 365 DAY, "
            "revenue = revenue + 1000 WHERE event = 'purchase'"
        )
        return last_ds

    monkeypatch.setattr(ArtifactPublisher, "_validate_stats_relation", validate_then_change)
    adopted = None
    try:
        ref = publish_unit_day_artifact(experiment, resolver, store)
        assert validated_rows
        with store.open_snapshot(ref) as snapshot:
            manifest = snapshot.read_manifest(ref.manifest, expected_sha256=ref.manifest_sha256)
            stats = snapshot.verify_relation(
                manifest.base.measure_stats, expected_role="measure_stats"
            )
            published_rows = con.to_pyarrow(stats).to_pylist()
            rows = [{column: row[column] for column in columns} for row in published_rows]

        def ordered(rows):
            return sorted(rows, key=lambda row: tuple(row[column] for column in columns))

        assert ordered(rows) == ordered(validated_rows)
        assert ordered(published_rows) == ordered(baseline_rows)
        assert max(row["ds"] for row in rows) <= manifest.last_ds
        assert manifest.first_ds == baseline_manifest.first_ds
        assert manifest.last_ds == baseline_manifest.last_ds
        assert manifest.measures == baseline_manifest.measures
        adopted = from_unit_day_artifact(store, ref, expected_context=context)
        adopted_experiment, adopted_resolver = adopted
        for metric in metrics(adopted_experiment, adopted_resolver):
            for scope in _READOUT_VIEWS:
                expected = view_readout(
                    baseline_experiment, baseline_resolver, scope, metrics=[metric.name]
                )
                actual = view_readout(
                    adopted_experiment, adopted_resolver, scope, metrics=[metric.name]
                )
                _assert_rows_equal(
                    [_flatten_readout_row(row) for row in expected],
                    [_flatten_readout_row(row) for row in actual],
                )
    finally:
        if adopted is not None:
            adopted[1].close()
        baseline_resolver.close()
        resolver.close()
        con.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize("failure", [None, "validation", "publication"])
def test_publication_cleans_materialized_inputs_and_stats(monkeypatch, tmp_path, failure):
    from increment.query.artifact_publish import ArtifactPublisher

    con, (experiment, resolver), _context, store = _native(
        definitions=_definitions(tmp_path, site_volume_only=True)
    )
    create = con.create_table
    materialized = []

    def tracked(name, obj=None, **kwargs):
        table = create(name, obj, **kwargs)
        if kwargs.get("temp"):
            materialized.append(table)
        return table

    def broken(*args, **kwargs):
        raise RuntimeError("publication failed")

    monkeypatch.setattr(con, "create_table", tracked)
    if failure == "validation":
        monkeypatch.setattr(ArtifactPublisher, "_validate_stats_relation", broken)
    elif failure == "publication":
        monkeypatch.setattr(store, "_write_relation", broken)
    try:
        if failure is None:
            publish_unit_day_artifact(experiment, resolver, store)
        else:
            with pytest.raises(RuntimeError):
                publish_unit_day_artifact(experiment, resolver, store)
            assert store.visible_manifests == ()
        assert all(table.op().name not in con.list_tables() for table in materialized)
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.slow
def test_publication_pins_ratio_streams_before_inter_stream_mutation(monkeypatch, tmp_path):
    import yaml

    from examples._seed import seed_event_log

    definitions = _definitions(tmp_path)
    payload = yaml.safe_load(definitions.read_text())
    experiment = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment["plan"] = {"secondaries": ["aov"]}
    experiment["n_pre_periods"] = 0
    definitions.write_text(yaml.safe_dump(payload))
    con, (native_experiment, native_resolver), _context, store = _native(definitions=definitions)
    seed_event_log(con, n_units=200)

    def published():
        ref = publish_unit_day_artifact(native_experiment, native_resolver, store)
        with store.open_snapshot(ref) as snapshot:
            manifest = snapshot.read_manifest(ref.manifest, expected_sha256=ref.manifest_sha256)
            stats = snapshot.verify_relation(
                manifest.base.measure_stats, expected_role="measure_stats"
            )
            rows = con.to_pyarrow(stats.order_by(["measure_key", "unit_id", "ds"])).to_pylist()
        return manifest, rows

    create = con.create_table
    captures = []

    def capture_then_mutate(name, obj=None, **kwargs):
        table = create(name, obj, **kwargs)
        if kwargs.get("temp") and "_stream" in table.columns:
            captures.append(table)
            if len(captures) == 1:
                # Both ratio parts read purchase; delete it after the first CTAS.
                con.raw_sql("DELETE FROM analytics.event_log WHERE event = 'purchase'")
        return table

    try:
        baseline_manifest, baseline_rows = published()
        assert baseline_rows
        assert len({row["measure_key"] for row in baseline_rows}) == 2
        monkeypatch.setattr(con, "create_table", capture_then_mutate)
        manifest, rows = published()
        assert captures, "mutation hook never ran"
        remaining = con.sql(
            "SELECT count(*) AS n FROM analytics.event_log WHERE event = 'purchase'"
        )
        assert con.to_pyarrow(remaining).to_pylist() == [{"n": 0}]
        assert rows == baseline_rows
        assert manifest.measures == baseline_manifest.measures
    finally:
        native_resolver.close()
        con.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize("open_ended", [False, True])
def test_adoption_known_total_horizon_preserves_unit_population(tmp_path, open_ended):
    import warnings

    from examples._seed import seed_event_log

    con, native, context, store = _native(definitions=_definitions(tmp_path, open_ended=open_ended))
    native_experiment, native_resolver = native
    seed_event_log(con, n_units=200)
    adopted = adopted_again = None
    try:
        ref = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted = from_unit_day_artifact(store, ref, expected_context=context)
        adopted_experiment, adopted_resolver = adopted
        second_ref = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted_again = from_unit_day_artifact(store, second_ref, expected_context=context)
        again_experiment, again_resolver = adopted_again
        asof_lift = View(view="asof", grain="asof")
        first_ids = {
            row.source_snapshot_id
            for row in view_readout(adopted_experiment, adopted_resolver, asof_lift)
        }
        second_ids = {
            row.source_snapshot_id
            for row in view_readout(again_experiment, again_resolver, asof_lift)
        }
        assert first_ids and second_ids and first_ids.isdisjoint(second_ids)

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", UserWarning)
            for metric in metrics(adopted_experiment, adopted_resolver):
                for scope in _READOUT_VIEWS:
                    expected = view_readout(
                        native_experiment, native_resolver, scope, metrics=[metric.name]
                    )
                    actual = view_readout(
                        adopted_experiment, adopted_resolver, scope, metrics=[metric.name]
                    )
                    _assert_rows_equal(
                        [_flatten_readout_row(row) for row in expected],
                        [_flatten_readout_row(row) for row in actual],
                    )
            source: Any = bound_source(adopted_resolver)
            for source_metric in source.context.metrics:
                assert source._reduce(source_metric, "total", population_units=frozenset()) == []
        artifact_moments_path = tmp_path / "artifact-moments.parquet"
        export_moments(adopted_experiment, adopted_resolver, artifact_moments_path)
        second_artifact_moments_path = tmp_path / "artifact-moments-again.parquet"
        export_moments(again_experiment, again_resolver, second_artifact_moments_path)
        import pyarrow.parquet as pq

        replay_experiment, replay_resolver = from_moments(
            pq.read_table(artifact_moments_path).to_pylist(),
            metrics={"purchase_rate": "conversion"},
            control="control",
        )
        replay_again = None
        try:
            replay_again = from_moments(
                pq.read_table(second_artifact_moments_path).to_pylist(),
                metrics={"purchase_rate": "conversion"},
                control="control",
            )
            replay_again_experiment, replay_again_resolver = replay_again
            first_replay_ids = {
                row.source_snapshot_id for row in view_readout(replay_experiment, replay_resolver)
            }
            second_replay_ids = {
                row.source_snapshot_id
                for row in view_readout(replay_again_experiment, replay_again_resolver)
            }
            assert first_replay_ids and second_replay_ids
            assert first_replay_ids.isdisjoint(second_replay_ids)
        finally:
            if replay_again is not None:
                replay_again[1].close()
            replay_resolver.close()
        assert any(issubclass(item.category, UserWarning) for item in recorded)
    finally:
        if adopted_again is not None:
            adopted_again[1].close()
        if adopted is not None:
            adopted[1].close()
        native_resolver.close()
        con.disconnect()


def _windowed_definitions(
    tmp_path: Path, *, start: str, end: str, observation_end: str, day_boundary: str, name: str
) -> Path:
    import yaml

    path = _definitions(tmp_path)
    payload = yaml.safe_load(path.read_text())
    experiment = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment.update(
        start=start, end=end, observation_end=observation_end, day_boundary=day_boundary
    )
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _route_evidence(native: Any, adopted: Any, store: Any, reference: Any, context: Any) -> dict:
    """Daily rows and the lift estimate each route reports for one publication."""
    native_experiment, native_resolver = native
    adopted_experiment, adopted_resolver = adopted
    adopted_source = _artifact_source(store, reference, context)
    try:
        native_source = bound_source(native_resolver)
        native_metric = _metric(native_source)
        adopted_metric = _metric(adopted_source)
        from increment.estimation.engine import Method

        unadjusted = Method(name="unadjusted")
        return {
            "native_rows": _moments(
                native_source.day_source(metrics=(native_metric,)), native_metric, grain="daily"
            ),
            "adopted_rows": _moments(
                adopted_source.day_source(metrics=(adopted_metric,)), adopted_metric, grain="daily"
            ),
            "native_lift": lift_rows(
                view_readout(
                    native_experiment,
                    native_resolver,
                    metrics=["purchase_rate"],
                    decision_method=unadjusted,
                )
            )[0]
            .require_lift()
            .value,
            "adopted_lift": lift_rows(
                view_readout(
                    adopted_experiment,
                    adopted_resolver,
                    metrics=["purchase_rate"],
                    decision_method=unadjusted,
                )
            )[0]
            .require_lift()
            .value,
        }
    finally:
        adopted_source.close()


@pytest.mark.parametrize("day_boundary", ["UTC", "UTC-05:00"])
@pytest.mark.slow
def test_aware_spellings_of_one_instant_agree_on_both_routes(
    tmp_path: Path, day_boundary: str
) -> None:
    """One declared instant is one window: rows, spine and estimates match across
    both warehouse routes and both spellings."""
    spellings = {
        "zulu": ("2025-01-16T00:00:00Z", "2025-02-10T00:00:00Z", "2025-03-15T00:00:00Z"),
        "offset": (
            "2025-01-15T19:00:00-05:00",
            "2025-02-09T19:00:00-05:00",
            "2025-03-14T19:00:00-05:00",
        ),
    }
    evidence = {}
    for label, (start, end, horizon) in spellings.items():
        definitions = _windowed_definitions(
            tmp_path,
            start=start,
            end=end,
            observation_end=horizon,
            day_boundary=day_boundary,
            name=label,
        )
        _connection, native, context, store = _native(definitions=definitions)
        native_experiment, native_resolver = native
        reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        try:
            evidence[label] = _route_evidence(native, adopted, store, reference, context)
        finally:
            adopted[1].close()
            native_resolver.close()
    for label, routes in evidence.items():
        _assert_rows_equal(routes["native_rows"], routes["adopted_rows"])
        assert routes["adopted_lift"] == pytest.approx(routes["native_lift"], rel=1e-9), label
    _assert_rows_equal(evidence["zulu"]["native_rows"], evidence["offset"]["native_rows"])
    assert evidence["zulu"]["native_lift"] == pytest.approx(
        evidence["offset"]["native_lift"], rel=1e-9
    )


@pytest.mark.slow
def test_a_naive_utc_minus_five_experiment_publishes_and_adopts_like_from_definitions(
    tmp_path: Path,
) -> None:
    """Public compilation binds the declared local days, and an adopted analysis reads them back."""
    import json
    from datetime import date

    from increment.query.artifact_contract import artifact_source_mapping
    from increment.semantics.loader import load
    from increment.semantics.models import window_days
    from increment.sequential_source import native_observation_mapping

    definitions = _windowed_definitions(
        tmp_path,
        start="2025-01-15",
        end="2025-01-20",
        observation_end="2025-03-15",
        day_boundary="UTC-05:00",
        name="naive",
    )
    _connection, native, context, store = _native(definitions=definitions)
    native_experiment, native_resolver = native
    reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
    adopted = from_unit_day_artifact(store, reference, expected_context=context)
    adopted_experiment, adopted_resolver = adopted
    try:
        evidence = _route_evidence(native, adopted, store, reference, context)
        _assert_rows_equal(evidence["native_rows"], evidence["adopted_rows"])
        assert evidence["adopted_lift"] == pytest.approx(evidence["native_lift"], rel=1e-9)
        assert json.loads(context.canonical_json)["window_days"] == {
            "start": date(2025, 1, 15).isoformat(),
            "end": date(2025, 1, 20).isoformat(),
            "observation_horizon": date(2025, 3, 15).isoformat(),
        }
        stored = json.loads(context.canonical_json)["window_days"]
        adopted_days = window_days(experiment_definition(adopted_experiment, adopted_resolver))
        assert {edge: day and day.isoformat() for edge, day in adopted_days.items()} == stored
        defs = load(definitions)
        experiment = defs.experiment("new_onboarding_v2")
        assert experiment is not None
        assert artifact_source_mapping(context) == native_observation_mapping(defs, experiment)
    finally:
        adopted_resolver.close()
        native_resolver.close()


def _insert_window_boundary_events(connection: Any, window_ns: int) -> list[dict[str, Any]]:
    end_units = connection.to_pyarrow(
        connection.sql(
            f"""
            WITH exposure AS (
                SELECT user_id, min(epoch_ns(event_at)) AS exposure_ns
                FROM analytics.event_log
                WHERE experiment_id = 'new_onboarding_v2'
                  AND event = 'page_view' AND group_id = 'treatment'
                GROUP BY user_id
            )
            SELECT exposure.user_id, exposure.exposure_ns
            FROM exposure
            WHERE NOT EXISTS (
                SELECT 1 FROM analytics.event_log AS purchase
                WHERE purchase.user_id = exposure.user_id
                  AND purchase.event = 'purchase'
                  AND epoch_ns(purchase.event_at) >= (exposure.exposure_ns // 1000) * 1000
                  AND epoch_ns(purchase.event_at)
                      < (exposure.exposure_ns // 1000) * 1000 + {window_ns}
            )
            ORDER BY exposure.user_id
            LIMIT 3
            """
        )
    ).to_pylist()
    assert len(end_units) == 3
    deltas = (window_ns - 1000, window_ns - 999, window_ns - 998)
    values = ", ".join(
        f"('{unit['user_id']}', {unit['exposure_ns']}, {delta})"
        for unit, delta in zip(end_units, deltas, strict=True)
    )
    connection.raw_sql(
        f"""
        INSERT INTO analytics.event_log
        SELECT make_timestamp_ns(window_rows.exposure_ns + window_rows.delta_ns),
               window_rows.user_id, 'window_end_' || window_rows.user_id,
               'purchase', 1.0, NULL, 'US', 'desktop', 'free', NULL, NULL
        FROM (VALUES {values}) AS window_rows(user_id, exposure_ns, delta_ns)
        """
    )
    return end_units


def _published_boundary_artifact_rows(
    connection: Any, store: Any, reference: Any
) -> tuple[
    list[dict[str, Any]],
    dict[str, int],
    Any,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    raw_exposures = connection.to_pyarrow(
        connection.sql(
            """
            SELECT user_id, group_id, min(epoch_ns(event_at)) AS first_exposure_ns
            FROM analytics.event_log
            WHERE experiment_id = 'new_onboarding_v2' AND event = 'page_view'
            GROUP BY user_id, group_id
            ORDER BY first_exposure_ns, user_id
            """
        )
    ).to_pylist()
    expected_wire = {
        row["user_id"]: (row["first_exposure_ns"] + 999) // 1000 * 1000 for row in raw_exposures
    }
    with store.open_snapshot(reference) as snapshot:
        manifest = snapshot.read_manifest(
            reference.manifest, expected_sha256=reference.manifest_sha256
        )
        exposures = snapshot.verify_relation(manifest.base.exposures, expected_role="exposures")
        stored = connection.to_pyarrow(exposures).to_pylist()
        stats = snapshot.verify_relation(manifest.base.measure_stats, expected_role="measure_stats")
        stats_rows = connection.to_pyarrow(stats).to_pylist()
        uptake_ref = next(
            item for item in manifest.extensions if item.kind == "encouragement_uptake"
        )
        uptake_relation = snapshot.verify_relation(
            uptake_ref.relation, expected_role="encouragement_uptake"
        )
        uptake_rows = connection.to_pyarrow(uptake_relation).to_pylist()
    return raw_exposures, expected_wire, manifest, stored, stats_rows, uptake_rows


@pytest.mark.integration
@pytest.mark.slow
def test_publish_preserves_nanosecond_exposure_window_boundaries(tmp_path: Path) -> None:
    import yaml

    definitions = _definitions(tmp_path)
    payload = yaml.safe_load(definitions.read_text())
    experiment = next(
        item for item in payload["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment["plan"] = {"secondaries": ["purchase_rate"]}
    experiment["design"] = {
        "mechanism": "encouragement",
        "one_sided": False,
        "uptake": {"fact": "purchase", "window_days": 14},
        "exclusion_restriction": {"justification": "synthetic test data"},
    }
    definitions.write_text(yaml.safe_dump(payload, sort_keys=False))
    connection, (native_experiment, native_resolver), context, store = _native(
        definitions=definitions
    )
    connection.raw_sql(
        """
        CREATE OR REPLACE TABLE analytics.event_log AS
        SELECT make_timestamp_ns(epoch_us(event_at) * 1000 + 999) AS event_at,
               * EXCLUDE (event_at)
        FROM analytics.event_log
        """
    )
    connection.raw_sql(
        """
        INSERT INTO analytics.event_log
        WITH anchor AS (
            SELECT user_id, session_id, epoch_ns(event_at) AS exposure_ns
            FROM analytics.event_log
            WHERE experiment_id = 'new_onboarding_v2'
              AND event = 'page_view' AND group_id = 'treatment'
            ORDER BY event_at, user_id LIMIT 1
        ),
        offsets(delta_ns) AS (
            VALUES (-1), (0), (1), (500), (999)
        )
        SELECT make_timestamp_ns(anchor.exposure_ns + offsets.delta_ns),
               anchor.user_id, anchor.session_id || '_boundary_' || offsets.delta_ns,
               'purchase', 1.0, NULL, 'US', 'desktop', 'free', NULL, NULL
        FROM anchor CROSS JOIN offsets
        """
    )
    elapsed_window_ns = 14 * 24 * 60 * 60 * 1_000_000_000
    end_units = _insert_window_boundary_events(connection, elapsed_window_ns)
    reference = publish_unit_day_artifact(
        native_experiment,
        native_resolver,
        store,
        extensions=_extensions(context, "encouragement_uptake"),
    )
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    from increment import Method

    unadjusted = Method(name="unadjusted")
    try:
        expected = view_readout(
            native_experiment,
            native_resolver,
            estimands=["itt", "compliance"],
            decision_method=unadjusted,
        )
        actual = view_readout(
            adopted_experiment,
            adopted_resolver,
            estimands=["itt", "compliance"],
            decision_method=unadjusted,
        )
        assert len(actual) == len(expected)
        for expected_row, actual_row in zip(expected, actual, strict=True):
            expected_fields = _flatten_readout_row(expected_row)
            actual_fields = _flatten_readout_row(actual_row)
            assert actual_fields.keys() == expected_fields.keys()
            for field, expected_value in expected_fields.items():
                actual_value = actual_fields[field]
                if isinstance(expected_value, float):
                    assert actual_value == pytest.approx(expected_value, rel=1e-12, abs=1e-12), (
                        expected_fields,
                        actual_fields,
                        field,
                    )
                else:
                    assert actual_value == expected_value
        (
            raw_exposures,
            expected_wire,
            manifest,
            stored,
            stats_rows,
            uptake_rows,
        ) = _published_boundary_artifact_rows(connection, store, reference)
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        assert stored
        for row in stored:
            delta = row["first_exposure_ts"] - epoch
            stored_ns = (
                (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
            ) * 1000
            assert stored_ns == expected_wire[row["unit_id"]]
        binding = next(
            item for item in manifest.metric_measures if item.metric_name == "purchase_rate"
        )
        target_unit = next(
            row["user_id"]
            for row in raw_exposures
            if row["group_id"] == "treatment" and row["first_exposure_ns"] % 1000 == 999
        )
        target_uptake = next(row for row in uptake_rows if row["unit_id"] == target_unit)
        assert target_uptake["uptake"] is True
        assert target_uptake["first_uptake_ts"] == next(
            row["first_exposure_ts"] for row in stored if row["unit_id"] == target_unit
        )
        uptake_by_unit = {row["unit_id"]: row for row in uptake_rows}
        for unit, should_uptake in zip(end_units, (True, False, False), strict=True):
            uptake = uptake_by_unit[unit["user_id"]]
            assert uptake["uptake"] is should_uptake, (unit, uptake)
            if should_uptake:
                end_us = unit["exposure_ns"] // 1000 * 1000 + elapsed_window_ns
                expected_last_inside = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
                    microseconds=end_us // 1000
                )
                assert uptake["first_uptake_ts"] == expected_last_inside
            else:
                assert uptake["first_uptake_ts"] is None
        lower = next(
            row["first_exposure_ns"] for row in raw_exposures if row["user_id"] == target_unit
        )
        upper = lower + 14 * 24 * 60 * 60 * 1_000_000_000
        strict_count = connection.to_pyarrow(
            connection.sql(
                f"""
                SELECT count(*) AS n
                FROM analytics.event_log
                WHERE user_id = '{target_unit}' AND event = 'purchase'
                  AND epoch_ns(event_at) > {lower} AND epoch_ns(event_at) < {upper}
                """
            )
        ).to_pylist()[0]["n"]
        weak_count = connection.to_pyarrow(
            connection.sql(
                f"""
                SELECT count(*) AS n
                FROM analytics.event_log
                WHERE user_id = '{target_unit}' AND event = 'purchase'
                  AND epoch_ns(event_at) >= {lower} AND epoch_ns(event_at) < {upper}
                """
            )
        ).to_pylist()[0]["n"]
        assert weak_count == strict_count + 1
        stored_count = sum(
            row["n_events"]
            for row in stats_rows
            if row["unit_id"] == target_unit and row["measure_key"] == binding.measure_key
        )
        assert stored_count == strict_count
    finally:
        adopted_resolver.close()
        native_resolver.close()


@pytest.mark.slow
def test_local_start_day_spellings_agree_on_both_routes(tmp_path: Path) -> None:
    """At UTC+12, date-only and late-clock starts on one local day publish identically.

    Jan 16 23:30 at UTC+12 denotes local day Jan 16, so it must bind the same
    calendar window as Jan 16 00:00. Native and adopted daily rows and lifts must agree
    across both spellings.
    """
    evidence = {}
    for label, start in {"date": "2025-01-16", "late_clock": "2025-01-16T23:30:00"}.items():
        definitions = _windowed_definitions(
            tmp_path,
            start=start,
            end="2025-02-10T00:00:00",
            observation_end="2025-03-15T00:00:00",
            day_boundary="UTC+12:00",
            name=label,
        )
        _connection, native, context, store = _native(definitions=definitions)
        native_experiment, native_resolver = native
        reference = publish_unit_day_artifact(native_experiment, native_resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        try:
            evidence[label] = _route_evidence(native, adopted, store, reference, context)
        finally:
            adopted[1].close()
            native_resolver.close()
    for label, routes in evidence.items():
        _assert_rows_equal(routes["native_rows"], routes["adopted_rows"])
        assert routes["adopted_lift"] == pytest.approx(routes["native_lift"], rel=1e-9), label
    _assert_rows_equal(evidence["date"]["native_rows"], evidence["late_clock"]["native_rows"])
    assert evidence["late_clock"]["native_lift"] == pytest.approx(
        evidence["date"]["native_lift"], rel=1e-9
    )


@pytest.mark.slow
def test_artifact_completed_scalar_censors_each_metric_on_its_own_feed(example_definitions):
    import pyarrow as pa

    from increment.artifacts import artifact_context
    from increment.query.session import WarehouseArtifactStore
    from tests.test_native_view_operations import (
        _SCALAR_DAY0,
        _assert_scalar_arms,
        _completed_scalar_rows,
        _scalar_arms,
        _with_scalar_metrics,
    )

    _with_scalar_metrics(example_definitions)
    con = ibis.duckdb.connect()
    con.raw_sql("CREATE SCHEMA IF NOT EXISTS analytics")
    con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
    con.create_table(
        "event_log", obj=pa.Table.from_pylist(_completed_scalar_rows()), database="analytics"
    )
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="pricing_tier_test"
    )
    context = artifact_context(experiment, resolver)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    reference = publish_unit_day_artifact(experiment, resolver, store)
    cast(Any, resolver).close()
    adopted_experiment, adopted_resolver = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    try:
        by_name = {m.name: m for m in metrics(adopted_experiment, adopted_resolver)}
        purchase, sibling = by_name["purchase_3d"], by_name["session_3d"]
        day6 = (_SCALAR_DAY0 + timedelta(days=6)).date()
        source = bound_source(adopted_resolver)

        batch = source.day_source(metrics=(purchase, sibling))
        batched_completed = _scalar_arms(
            _moments(batch, purchase, grain="asof", completed_windows_only=True), day6
        )
        batched_partial = _scalar_arms(_moments(batch, purchase, grain="asof"), day6)
        batched_sibling = _scalar_arms(
            _moments(batch, sibling, grain="asof", completed_windows_only=True), day6
        )
        solo = source.day_source(metrics=(purchase,))
        solo_partial = _scalar_arms(_moments(solo, purchase, grain="asof"), day6)
        solo_completed = _scalar_arms(
            _moments(solo, purchase, grain="asof", completed_windows_only=True), day6
        )

        completed = {"control": (6, 2 / 6), "treatment": (6, 4 / 6)}
        partial = {"control": (12, 3 / 12), "treatment": (12, 9 / 12)}
        _assert_scalar_arms(batched_completed, completed)
        _assert_scalar_arms(solo_completed, completed)
        _assert_scalar_arms(batched_partial, partial)
        _assert_scalar_arms(solo_partial, partial)
        _assert_scalar_arms(batched_sibling, {"control": (12, 1.0), "treatment": (12, 1.0)})
    finally:
        adopted_resolver.close()


pytestmark = pytest.mark.integration
