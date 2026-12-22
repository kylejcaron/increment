import json
import sys
import traceback
from pathlib import Path

import pytest
import yaml

from increment_metrics import Catalog, CatalogError, imported_files, load

pytestmark = pytest.mark.integration

METRICS = "shop.metrics.yaml"
OSSIE = "shop.ossie.yaml"
MODEL = """\
version: 0.3.0.dev0
name: shop
datasets:
- name: orders
  source: shop_db.main.orders
  primary_key: [order_id]
  fields:
  - name: order_id
    expression: {sql: order_id}
  - name: amount
    expression: {sql: net_amount}
    datatype: Decimal
  - name: customer
    expression: {sql: customer_id}
  - name: placed_at
    expression: {sql: placed_at}
    dimension: {is_time: true}
  - name: region
    expression: {sql: region_code}
    datatype: String
  - name: margin
    expression: {sql: net_amount - cost}
  - name: ordered_on
    expression: {sql: '"Order Date"'}
  - name: tax
    expression: {nonportable_dialects: [{dialect: ANSI_SQL, expression: tax_amount}]}
  metrics:
  - name: gross
    expression: {sql: SUM(source.amount)}
  - name: order_rows
    expression: {sql: COUNT(*)}
  nonportable_extensions: [{vendor_name: DBT, data: {defaults: {agg_time_dimension: placed_at}}}]
- name: customers
  source: '"customers"'
  primary_key: [customer]
  fields:
  - name: customer
    expression: {sql: customer_id}
metrics:
- name: revenue
  expression: {sql: METRIC_SQL}
  nonportable_extensions: [{vendor_name: DBT, data: {agg_time_dimension: PLACED_AT}}]
- name: refunds
  expression: {sql: "not ( sql"}
"""
KEY = "  primary_key: [order_id]\n"
SUM = "SUM(orders.amount)"


def write(
    tmp_path: Path,
    metric_sql: str = SUM,
    *,
    model: tuple[str, str] = ("", ""),
    block: dict[str, object] | None = None,
    native: dict[str, object] | None = None,
    **orders: object,
) -> Catalog:
    """Load `metric_sql` as `revenue`; keywords edit the model, import block and orders settings."""
    text = MODEL.replace(*model, 1).replace("METRIC_SQL", json.dumps(metric_sql))
    (tmp_path / OSSIE).write_text(text)
    imported = {"ossie": OSSIE, "use": ["revenue"], "datasets": {"orders": orders}} | (block or {})
    declared = {"version": 1, "import": imported} | (native or {})
    # Leaf collections stay on their own line, so a fragment identifies one line.
    (tmp_path / METRICS).write_text(
        yaml.safe_dump(declared, sort_keys=False, default_flow_style=None)
    )
    return load(tmp_path / METRICS)


@pytest.mark.parametrize(
    ("sql", "measure", "source"),
    [
        (SUM, {"sum": "net_amount"}, "shop_db.main.orders"),
        (SUM, {"sum": "net_amount"}, """'"shop_db"."main"."orders"'"""),
        (SUM, {"sum": "net_amount"}, "{kind: table, identifier: [shop_db, main, orders]}"),
        ("sum(ORDERS.Amount)", {"sum": "net_amount"}, "shop_db.main.orders"),
        ("COALESCE(SUM(orders.amount), 0)", {"sum": "net_amount"}, "shop_db.main.orders"),
        ("COUNT(orders.order_id)", {"count_rows": True}, "shop_db.main.orders"),
        ("COUNT(DISTINCT orders.order_id)", {"count_rows": True}, "shop_db.main.orders"),
        (
            "SUM(CASE WHEN orders.order_id IS NOT NULL THEN 1 ELSE 0 END)",
            {"count_rows": True},
            "shop_db.main.orders",
        ),
    ],
)
def test_single_aggregate_becomes_a_measure(tmp_path, sql, measure, source):
    catalog = write(tmp_path, sql, model=("source: shop_db.main.orders", f"source: {source}"))
    assert catalog.measures["revenue"].model_dump(exclude_none=True) == {
        "source": "orders",
        **measure,
    }
    assert catalog.sources["orders"].table == "shop_db.main.orders"
    assert catalog.metrics == {}


def test_dataset_metric_reads_its_source_column(tmp_path):
    catalog = write(tmp_path, block={"use": ["orders.gross", "orders.order_rows"]})
    assert catalog.measures["gross"].sum == "amount"
    assert catalog.measures["order_rows"].count_rows is True


def test_row_key_fills_in_a_missing_primary_key(tmp_path):
    catalog = write(tmp_path, "COUNT(orders.order_id)", model=(KEY, ""), row_key="order_id")
    assert catalog.sources["orders"].row_key == "order_id"
    assert catalog.measures["revenue"].count_rows is True


def test_population_attaches_to_an_imported_measure(tmp_path):
    entities = {"customer": "customer"}
    catalog = write(
        tmp_path,
        block={
            "use": ["revenue", "orders.order_rows"],
            "datasets": {
                "orders": {"entities": entities, "time": "placed_at"},
                "customers": {"entities": dict(entities)},
            },
        },
        native={
            "populations": {"eligible": {"source": "customers", "entity": "customer"}},
            "metrics": {
                "mean": {"per_unit_mean": {"measure": "revenue", "population": "eligible"}},
                "bought": {"conversion": {"event_count": "order_rows", "population": "eligible"}},
            },
        },
    )
    assert set(catalog.metrics) == {"mean", "bought"}
    orders = catalog.sources["orders"]
    assert orders.entities == {"customer": "customer_id"}
    assert orders.time == "placed_at"
    assert orders.row_key == "order_id"
    assert catalog.sources["customers"].table == "customers"


def test_only_used_metrics_and_needed_fields_are_read(tmp_path):
    # The model also holds a metric that is not SQL, a computed field and an unnameable column.
    assert write(tmp_path).sources["orders"].dimensions == {}
    region = write(tmp_path, dimensions={"region": "string"}).sources["orders"].dimensions
    assert {name: d.model_dump() for name, d in region.items()} == {
        "region": {"column": "region_code", "type": "string"}
    }


def test_use_map_renames_and_native_measures_share_an_imported_source(tmp_path):
    catalog = write(
        tmp_path,
        block={"use": {"sales": "revenue", "gross_sales": "orders.gross"}},
        native={"measures": {"tax": {"source": "orders", "sum": "tax_amount"}}},
    )
    assert {name: m.sum for name, m in catalog.measures.items()} == {
        "sales": "net_amount",
        "gross_sales": "amount",
        "tax": "tax_amount",
    }


# Each level holds the previous one twice, so following every path would never finish.
NESTED = "[&a0 [x]" + "".join(f", &a{i} [*a{i - 1}, *a{i - 1}]" for i in range(1, 60)) + "]"


@pytest.mark.parametrize(
    "shared",
    ["  primary_key: &key [order_id]\n  unique_keys: [*key]\n", f"{KEY}  ai_context: {NESTED}\n"],
)
def test_ossie_file_may_use_yaml_anchors(tmp_path, shared):
    assert write(tmp_path, model=(KEY, shared)).sources["orders"].row_key == "order_id"


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("name: shop", "ossie_invalid_document"),
        ("version: 0.3.0.dev0", "ossie_invalid_document"),
        ("agg_time_dimension: PLACED_AT", "ossie_time_conflict"),
    ],
)
def test_refused_nested_anchors_can_be_printed(tmp_path, value, code):
    key = value.partition(":")[0]
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, model=(value, f"{key}: {NESTED}"), time="placed_at")
    assert exc.value.code == code
    assert exc.value.detail in "".join(traceback.format_exception(exc.value))


def test_metric_date_takes_precedence_over_the_dataset_default(tmp_path):
    change = ("agg_time_dimension: PLACED_AT", "agg_time_dimension: region")
    assert write(tmp_path, model=change, time="region").sources["orders"].time == "region_code"


def test_imported_files_are_resolved_without_reading_them(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlglot", None)
    path = tmp_path / METRICS
    path.write_text("version: 1\nimport: {ossie: models/../absent.yaml, use: [revenue]}\n")
    assert imported_files(path) == (tmp_path.resolve() / "absent.yaml",)
    path.write_text("version: 1\nsources: {}\nmeasures: {}\nmetrics: {}\n")
    assert imported_files(path) == ()


def test_missing_parser_names_the_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlglot", None)
    with pytest.raises(CatalogError, match=r"increment-metrics\[ossie\]") as exc:
        write(tmp_path)
    assert exc.value.code == "ossie_extra_missing"
    assert exc.value.path == tmp_path / METRICS


VERSION = "version: 0.3.0.dev0"
REVENUE = "- name: revenue\n"
SOURCE = "source: shop_db.main.orders"


@pytest.mark.parametrize(
    ("change", "code", "file", "fragment"),
    [
        ({"model": (VERSION, "version: 0.1.1")}, "ossie_unsupported_version", OSSIE, "version:"),
        ({"model": (VERSION, "version: 0.4.0")}, "ossie_unsupported_version", OSSIE, "version:"),
        (
            {"model": (KEY, KEY + "  colour: red\n")},
            "ossie_invalid_document",
            OSSIE,
            "colour: red",
        ),
        ({"block": {"ossie": "absent.yaml"}}, "ossie_invalid_document", METRICS, "ossie:"),
        ({"block": {"ossie": "."}}, "ossie_invalid_document", METRICS, "ossie:"),
        ({"block": {"ossie": "a\0b"}}, "ossie_invalid_document", METRICS, "ossie:"),
        ({"model": ("vendor_name:", "vendor:")}, "ossie_invalid_document", OSSIE, "vendor:"),
        ({"model": (KEY, "  primary_key: []\n")}, "ossie_invalid_document", OSSIE, "key: []"),
        ({"time": "region"}, "ossie_time_conflict", OSSIE, "agg_time_dimension: PLACED_AT"),
        ({"metric_sql": "COUNT()"}, "ossie_unsupported_metric", OSSIE, "COUNT()"),
        ({"model": (VERSION, "version: [")}, "ossie_invalid_document", OSSIE, "datasets:"),
        ({"block": {"colour": "red"}}, "invalid_definition", METRICS, "colour: red"),
        ({"metric_sql": 'SUM(orders."amount")'}, "ossie_unknown_name", OSSIE, "SUM(orders."),
        ({"metric_sql": "AVG(orders.amount)"}, "ossie_unsupported_metric", OSSIE, "AVG("),
        (
            {"metric_sql": "COUNT(orders.amount)"},
            "ossie_unsupported_metric",
            OSSIE,
            "COUNT(orders",
        ),
        (
            {"metric_sql": "COUNT(DISTINCT orders.customer)"},
            "ossie_unsupported_metric",
            OSSIE,
            "DISTINCT",
        ),
        (
            {"metric_sql": "COALESCE(SUM(orders.amount), 1)"},
            "ossie_unsupported_metric",
            OSSIE,
            "COALESCE",
        ),
        (
            {"metric_sql": "SUM(DISTINCT orders.amount)"},
            "ossie_unsupported_metric",
            OSSIE,
            "DISTINCT",
        ),
        (
            {"metric_sql": "SUM(orders.amount); SELECT 1"},
            "ossie_unsupported_metric",
            OSSIE,
            "SELECT 1",
        ),
        ({"metric_sql": "SUM(orders.margin)"}, "ossie_unsupported_source", OSSIE, "- cost"),
        ({"metric_sql": "SUM(orders.ordered_on)"}, "ossie_unsupported_source", OSSIE, "Order Date"),
        ({"metric_sql": "SUM(orders.tax)"}, "ossie_dialect_required", OSSIE, "ANSI_SQL"),
        (
            {"model": (SOURCE, "source: SELECT * FROM orders")},
            "ossie_unsupported_source",
            OSSIE,
            "SELECT *",
        ),
        (
            {"model": (SOURCE, """source: '"main.orders"'""")},
            "ossie_unsupported_source",
            OSSIE,
            "main.orders",
        ),
        ({"model": (KEY, "")}, "ossie_row_key_required", OSSIE, "- name: orders"),
        (
            {"model": (KEY, "  primary_key: [order_id, region]\n"), "row_key": "order_id"},
            "ossie_unsupported_source",
            OSSIE,
            "primary_key: [order_id, region]",
        ),
        ({"row_key": "customer"}, "invalid_definition", METRICS, "row_key:"),
        ({"dimensions": {"region": "integer"}}, "ossie_type_required", METRICS, "region:"),
        (
            {"model": ("datatype: String", "datatype: Time"), "dimensions": {"region": "string"}},
            "ossie_unsupported_source",
            METRICS,
            "region:",
        ),
        (
            {"native": {"measures": {"revenue": {"source": "orders", "sum": "tax"}}}},
            "ossie_name_conflict",
            METRICS,
            "revenue: {",
        ),
        (
            {"native": {"sources": {"orders": {"table": "orders", "row_key": "id"}}}},
            "ossie_name_conflict",
            METRICS,
            "table: orders",
        ),
        (
            {"model": ("- name: refunds", "- name: REVENUE")},
            "ossie_name_conflict",
            OSSIE,
            "- name: REVENUE",
        ),
        (
            {"model": (REVENUE, "- name: yield\n"), "block": {"use": ["yield"]}},
            "ossie_name_conflict",
            OSSIE,
            "- name: yield",
        ),
        ({"row_counts": ["revenue"]}, "ossie_unsupported_metric", METRICS, "row_counts:"),
        (
            {"block": {"dialect": "ANSI_SQL"}},
            "ossie_unsupported_metric",
            METRICS,
            "dialect:",
        ),
    ],
)
def test_import_refusals_name_the_code_and_line(tmp_path, change, code, file, fragment):
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, **change)
    assert (exc.value.code, exc.value.path) == (code, tmp_path / file)
    assert fragment in exc.value.path.read_text().splitlines()[exc.value.line - 1]


@pytest.mark.parametrize(
    ("block", "code", "file", "fragment", "named"),
    [
        ({"use": ["revenu"]}, "ossie_unknown_name", METRICS, "use:", ["'revenu'", "'revenue'"]),
        (
            {"use": ["revenu", "refunds"]},
            "ossie_unknown_name",
            METRICS,
            "use:",
            ["'revenu'", "'refunds'"],
        ),
        (
            {"use": ["revenu", "refunds"], "datasets": {"order": {}}},
            "ossie_unknown_name",
            METRICS,
            "order:",
            ["'order'", "'orders'", "'revenu'", "'refunds'"],
        ),
        ({"use": "revenue"}, "invalid_definition", METRICS, "use:", ["use"]),
        (
            {
                "use": ["orders.gross", "orders.order_rows"],
                "datasets": {"orders": {"time": "region"}},
            },
            "ossie_time_conflict",
            OSSIE,
            "defaults: {agg_time_dimension: placed_at",
            ["'orders.gross'", "'orders.order_rows'"],
        ),
    ],
)
def test_import_errors_name_everything_to_correct(tmp_path, block, code, file, fragment, named):
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, block=block)
    assert (exc.value.code, exc.value.path) == (code, tmp_path / file)
    assert fragment in exc.value.path.read_text().splitlines()[exc.value.line - 1]
    assert all(name in exc.value.detail for name in named)


def test_misspelled_dataset_hides_errors_that_its_settings_would_prevent(tmp_path):
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, model=(KEY, ""), block={"datasets": {"order": {"row_key": "order_id"}}})
    assert exc.value.code == "ossie_unknown_name"
    assert len(exc.value.detail.splitlines()) == 1
