import importlib
import json
import pickle
import sys
import traceback
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from increment_metrics import (
    Binary,
    Catalog,
    CatalogError,
    Formula,
    FormulaMetric,
    Literal,
    MeanMetric,
    Negation,
    Reference,
    imported_files,
    load,
)
from increment_metrics.ossie import OssieExportError, export_ossie

SHOP = Path(__file__).resolve().parents[1] / "examples" / "shop"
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
  - name: channel
    expression: {sql: channel_code}
  - name: is_food
    expression: {sql: is_food}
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
  - name: shipped
    expression: {sql: SUM(amount)}
    nonportable_extensions: [{vendor_name: DBT, data: {agg_time_dimension: region}}]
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
WEB_SUM = "SUM(CASE WHEN orders.channel = 'web' THEN orders.amount END)"
ROWS_PER_WEB = "COUNT(*) FILTER (WHERE orders.channel = 'web')"
METRIC = '{sql: "'  # Begins the expression of `revenue`.
UNUSED = """- name: refunds
  expression: {sql: "not ( sql"}"""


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
    assert model[0] in MODEL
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


def measures(catalog: Catalog) -> dict[str, dict[str, object]]:
    """Return each measure with its filter's conditions in place of the filter's name."""
    found = {}
    for name, measure in catalog.measures.items():
        found[name] = measure.model_dump(exclude_none=True)
        if measure.filter is not None:
            filt = catalog.filters[measure.filter].model_dump()
            assert filt["source"] == measure.source
            found[name]["filter"] = list(filt["conditions"])
    return found


def formula(catalog: Catalog, name: str) -> Formula:
    metric = catalog.metrics[name]
    assert isinstance(metric, FormulaMetric)
    return metric.formula


def arithmetic(catalog: Catalog, name: str) -> object:
    """Return a metric with each operand replaced by its table, column and conditions."""

    def expand(node: Formula) -> object:
        match node:
            case Reference(ref):
                return arithmetic(catalog, ref)
            case Literal(value):
                return value
            case Negation(operand):
                return ("-", expand(operand))
            case Binary(operator, left, right):
                return (operator, expand(left), expand(right))

    if (measure := catalog.measures.get(name)) is not None:
        source = catalog.sources[measure.source]
        conditions = catalog.filters[measure.filter].conditions if measure.filter else ()
        return (
            source.table,
            measure.sum or f"rows by {source.row_key}",
            [(source.dimensions[c.dimension], c.op, c.value) for c in conditions],
        )
    metric = catalog.metrics[name]
    if isinstance(metric, FormulaMetric):
        return expand(metric.formula)
    if isinstance(metric, MeanMetric):
        operand, population = metric.per_unit_mean.measure, metric.per_unit_mean.population
    else:
        operand, population = metric.conversion.event_count, metric.conversion.population
    roster = catalog.populations[population]
    fact = catalog.sources[catalog.measures[operand].source]
    return (
        type(metric),
        arithmetic(catalog, operand),
        (fact.entities[roster.entity], fact.time),
        catalog.sources[roster.source],
    )


def test_shop_import_matches_the_handwritten_shop():
    imported, written = load(SHOP / "imported.metrics.yaml"), load(SHOP / "metrics.yaml")
    assert {name: arithmetic(imported, name) for name in written.metrics} == {
        name: arithmetic(written, name) for name in written.metrics
    }


WEB = {"dimension": "channel", "op": "eq", "value": "web"}


@pytest.mark.parametrize(
    ("sql", "aggregation"),
    [
        ("SUM(orders.amount) FILTER (WHERE orders.channel = 'web')", {"sum": "net_amount"}),
        (WEB_SUM, {"sum": "net_amount"}),
        (
            "SUM(CASE WHEN (orders.channel = 'web') THEN orders.amount ELSE 0 END)",
            {"sum": "net_amount"},
        ),
        (
            "SUM(CASE WHEN orders.channel = 'web' THEN orders.amount ELSE NULL END)",
            {"sum": "net_amount"},
        ),
        ("COUNT(CASE WHEN orders.channel = 'web' THEN 1 END)", {"count_rows": True}),
        ("COUNT(CASE WHEN orders.channel = 'web' THEN 1 ELSE NULL END)", {"count_rows": True}),
        ("COUNT(orders.order_id) FILTER (WHERE 'web' = orders.channel)", {"count_rows": True}),
        (
            "SUM(CASE WHEN orders.channel = 'web' THEN"
            " CASE WHEN orders.order_id IS NOT NULL THEN 1 ELSE 0 END END)",
            {"count_rows": True},
        ),
    ],
)
def test_equivalent_conditions_become_one_filter(tmp_path, sql, aggregation):
    catalog = write(tmp_path, sql)
    assert measures(catalog) == {"revenue": {"source": "orders", **aggregation, "filter": [WEB]}}
    assert set(catalog.filters) == {"revenue_filter"}
    assert catalog.sources["orders"].dimensions["channel"].model_dump() == {
        "column": "channel_code",
        "type": "string",
    }


def test_ratio_keeps_each_filter_on_its_own_operand(tmp_path):
    catalog = write(
        tmp_path, f"({WEB_SUM}) / NULLIF({SUM}, 0)", block={"use": {"share": "revenue"}}
    )
    assert measures(catalog) == {
        "share_numerator": {"source": "orders", "sum": "net_amount", "filter": [WEB]},
        "share_denominator": {"source": "orders", "sum": "net_amount"},
    }
    assert set(catalog.metrics) == {"share"}
    assert formula(catalog, "share") == Binary(
        "/", Reference("share_numerator"), Reference("share_denominator")
    )


def test_other_formulas_number_distinct_operands(tmp_path):
    catalog = write(
        tmp_path,
        "-(SUM(orders.amount) - .5 * COUNT(orders.order_id)) + SUM(ORDERS.Amount)",
        block={"use": {"margin": "revenue"}},
    )
    assert measures(catalog) == {
        "margin_1": {"source": "orders", "sum": "net_amount"},
        "margin_2": {"source": "orders", "count_rows": True},
    }
    total, count = Reference("margin_1"), Reference("margin_2")
    assert formula(catalog, "margin") == Binary(
        "+", Negation(Binary("-", total, Binary("*", Literal(0.5), count))), total
    )


@pytest.mark.parametrize(
    ("sql", "inline"),
    [
        ("AGG(orders.gross)", SUM),
        (
            "AGG(orders.gross) / NULLIF(AGG(orders.order_rows), 0)",
            f"{SUM} / NULLIF(COUNT(orders.order_id), 0)",
        ),
        ("2 * AGG(orders.net)", f"2 * ({SUM} - SUM(orders.is_food))"),
    ],
)
def test_dataset_metric_reference_expands(tmp_path, sql, inline):
    model = (
        "SUM(source.amount)}\n",
        "SUM(amount)}\n  - name: net\n    expression: {sql: SUM(amount) - SUM(is_food)}\n",
    )
    assert write(tmp_path, sql, model=model) == write(tmp_path, inline)


@pytest.mark.parametrize(
    ("sql", "count"),
    [
        (f"({SUM}) / NULLIF(SUM(1), 0)", {}),
        (f"({SUM}) / NULLIF({ROWS_PER_WEB}, 0)", {"filter": [WEB]}),
    ],
)
def test_row_counts_name_the_table_for_a_ratio(tmp_path, sql, count):
    catalog = write(tmp_path, sql, row_counts=["Revenue"])
    assert measures(catalog) == {
        "revenue_numerator": {"source": "orders", "sum": "net_amount"},
        "revenue_denominator": {"source": "orders", "count_rows": True, **count},
    }


@pytest.mark.parametrize(
    ("test", "change", "conditions", "types"),
    [
        ("orders.is_food", {}, [("is_food", "eq", True)], {"is_food": "boolean"}),
        ("orders.is_food = true", {}, [("is_food", "eq", True)], {"is_food": "boolean"}),
        ("orders.channel <> 'web'", {}, [("channel", "ne", "web")], {"channel": "string"}),
        (
            "orders.channel IN ('web', 'app') AND (orders.is_food AND orders.region > 'e')",
            {},
            [("channel", "in", ("web", "app")), ("is_food", "eq", True), ("region", "gt", "e")],
            {"channel": "string", "is_food": "boolean", "region": "string"},
        ),
        ("orders.amount >= 20", {}, [("amount", "ge", 20)], {"amount": "number"}),
        ("-1.5 < orders.amount", {}, [("amount", "gt", -1.5)], {"amount": "number"}),
        (
            "orders.amount >= 20",
            {"model": ("Decimal", "Float")},
            [("amount", "ge", 20)],
            {"amount": "number"},
        ),
        (
            "orders.channel >= 20",
            {"dimensions": {"channel": "integer"}},
            [("channel", "ge", 20)],
            {"channel": "integer"},
        ),
        (
            "orders.region >= DATE '2026-01-01'",
            {"model": ("String", "Date")},
            [("region", "ge", "2026-01-01")],
            {"region": "date"},
        ),
        (
            "orders.region >= '2026-01-01'",
            {"model": ("String", "Date")},
            [("region", "ge", "2026-01-01")],
            {"region": "date"},
        ),
        (
            "orders.channel IN ('2026-01-01', '2026-02-01')",
            {"dimensions": {"channel": "date"}},
            [("channel", "in", ("2026-01-01", "2026-02-01"))],
            {"channel": "date"},
        ),
        (
            "orders.channel = '2026-01-01'",
            {},
            [("channel", "eq", "2026-01-01")],
            {"channel": "string"},
        ),
    ],
)
def test_conditions_keep_their_values_and_types(tmp_path, test, change, conditions, types):
    # The ELSE 0 form of a true/false test also counts rows.
    catalog = write(tmp_path, f"SUM(CASE WHEN {test} THEN 1 ELSE 0 END)", **change)
    assert measures(catalog) == {
        "revenue": {
            "source": "orders",
            "count_rows": True,
            "filter": [{"dimension": d, "op": op, "value": v} for d, op, v in conditions],
        }
    }
    dimensions = catalog.sources["orders"].dimensions
    assert {name: dimension.type for name, dimension in dimensions.items()} == types


ANSI = "nonportable_dialects: [{dialect: ANSI_SQL, expression: "


def test_ansi_expressions_need_the_opt_in(tmp_path):
    only_ansi = ("{sql: METRIC_SQL}", f"{{{ANSI}METRIC_SQL}}]}}")
    both = ("{sql: METRIC_SQL}", f"{{sql: METRIC_SQL, {ANSI}SUM(orders.tax)}}]}}")
    ratio = f"{WEB_SUM} / {SUM}"
    opt_in: dict[str, object] = {"dialect": "ANSI_SQL"}
    portable = write(tmp_path, ratio)
    assert write(tmp_path, ratio, model=only_ansi, block=opt_in) == portable
    assert write(tmp_path, ratio, model=both, block=opt_in) == portable
    assert write(tmp_path, "SUM(orders.tax)", block=opt_in).measures["revenue"].sum == "tax_amount"
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, ratio, model=only_ansi)
    assert exc.value.code == "ossie_dialect_required"


def test_dataset_metric_reads_its_source_column(tmp_path):
    catalog = write(tmp_path, block={"use": ["orders.gross", "orders.order_rows"]})
    assert catalog.measures["gross"].sum == "amount"
    assert catalog.measures["order_rows"].count_rows is True


@pytest.mark.parametrize(
    ("used", "model"),
    [
        ("revenue", ("sql: net_amount", """sql: '"user"'""")),
        ("orders.gross", ("SUM(source.amount)", "SUM(source.user)")),
    ],
)
def test_function_name_can_be_written_as_a_column(tmp_path, used, model):
    catalog = write(tmp_path, model=model, block={"use": [used]})
    assert [measure.sum for measure in catalog.measures.values()] == ["user"]


@pytest.mark.parametrize("column", ["comment", "grant"])
def test_field_column_may_begin_an_sql_statement(tmp_path, column):
    catalog = write(tmp_path, model=("sql: net_amount", f"sql: {column}"))
    assert catalog.measures["revenue"].sum == column


def test_source_column_is_not_offered_when_a_field_is_named_source(tmp_path):
    fields = "  - name: source\n    expression: {sql: region_code}\n  metrics:\n  - name: gross\n"
    model = (
        "  metrics:\n  - name: gross\n    expression: {sql: SUM(source.amount)}",
        f"{fields}    expression: {{sql: SUM(user)}}",
    )
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, model=model, block={"use": ["orders.gross"]})
    assert exc.value.code == "ossie_unsupported_metric"
    assert "source.user" not in exc.value.detail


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


@pytest.mark.parametrize(
    ("used", "change"),
    [
        ("revenue", ("agg_time_dimension: PLACED_AT", "agg_time_dimension: region")),
        ("refunds", (UNUSED, "- name: refunds\n  expression: {sql: AGG(orders.shipped)}")),
    ],
)
def test_metric_date_takes_precedence_over_the_dataset_default(tmp_path, used, change):
    catalog = write(tmp_path, model=change, block={"use": [used]}, time="region")
    assert catalog.sources["orders"].time == "region_code"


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
        *(
            ({"metric_sql": sql}, "ossie_unsupported_metric", OSSIE, METRIC)
            for sql in (
                f"{SUM} FILTER (WHERE orders.channel = 'web' OR orders.is_food)",
                f"{SUM} FILTER (WHERE NOT orders.is_food)",
                f"{SUM} FILTER (WHERE orders.channel IN ())",
                f"{SUM} FILTER (WHERE orders.channel IN ('web', orders.region))",
                f"{SUM} FILTER (WHERE orders.channel = orders.region)",
                f"{SUM} FILTER (WHERE orders.is_food > false)",
                f"{SUM} FILTER (WHERE customers.customer = 'a')",
                f"{SUM} FILTER (WHERE channel = 'web')",
                f"{SUM} FILTER (WHERE orders.amount = 0.12345678901234567891)",
                f"{SUM} FILTER (WHERE orders.region = DATE '2026-02-30')",
                "COUNT(CASE WHEN orders.channel = 'web' THEN 1 ELSE 0 END)",
                "SUM(CASE WHEN orders.is_food THEN orders.amount ELSE 1 END)",
                "SUM(CASE WHEN orders.is_food THEN 1 WHEN orders.is_food THEN 1 END)",
                "SUM(CASE orders.is_food WHEN orders.is_food THEN 1 END)",
                "SUM(CASE WHEN orders.is_food THEN 1 END) FILTER (WHERE customers.customer = 'a')",
                f"ROUND({SUM})",
                f"{SUM} - NULLIF(SUM(orders.gross), 0)",
                f"{SUM} / -NULLIF({SUM}, 0)",
                f"COALESCE({SUM} / NULLIF({SUM}, 0), 0)",
                f"{SUM} % 2",
                f"{SUM} * 0.12345678901234567891",
                f"{SUM} * 1e99999999999999999999999",
                f"{SUM} FILTER (WHERE orders.amount > 1e-99999999999999999999999)",
                # sqlglot repairs each of these.
                f"{SUM} FILTER (WHERE orders.channel IN ('web',, 'app'))",
                f"{SUM} FILTER (WHERE orders.channel IN (, 'app'))",
                f"{SUM} FILTER (WHERE orders.channel IN ('web', ))",
                f"{SUM} FILTER (WHERE orders.channel IN ('web', +, 'app'))",
                f"COALESCE({SUM},, 0)",
                f"{SUM} / NULLIF({SUM},, 0)",
                f"{SUM} / . 2",
                f"{SUM} FILTER (WHERE orders.amount >= . 20)",
                "SUM(CASE WHEN orders.is_food orders.amount END)",
                f"{SUM} FILTER (orders.is_food)",
                "SUM(CASE WHEN orders.order_id NOT NULL THEN 1 END)",
                f"{SUM} AS",
                f"{SUM} OVER ()",
                "1 / 2",
                " + ".join([SUM] * 300),
                "AGG(orders.gross) FILTER (WHERE orders.is_food)",
                "AGG(orders.gross, orders.order_rows)",
                "orders.gross",
                "grant",
            )
        ),
        *(
            (
                {
                    "metric_sql": f"{SUM} FILTER (WHERE orders.region = '1')",
                    "model": ("String", kind),
                },
                "ossie_unsupported_metric",
                OSSIE,
                METRIC,
            )
            for kind in ("DateTime", "Time", "Opaque")
        ),
        (
            {
                "block": {"use": ["orders.gross"]},
                "model": ("SUM(source.amount)", "SUM(amount) FILTER (WHERE source.region = 'e')"),
            },
            "ossie_unsupported_metric",
            OSSIE,
            "source.region",
        ),
        (
            {
                "block": {"use": ["orders.gross"]},
                "model": ("SUM(source.amount)", "AGG(source.amount)"),
            },
            "ossie_unsupported_metric",
            OSSIE,
            "AGG(source",
        ),
        ({"metric_sql": "AGG(orders.net)"}, "ossie_unknown_name", OSSIE, METRIC),
        *(
            (
                {"metric_sql": f"{SUM} FILTER (WHERE {test})", **change},
                "ossie_type_required",
                OSSIE,
                METRIC,
            )
            for test, change in (
                ("orders.channel = DATE '2026-01-01'", {}),
                ("orders.channel >= '2026-01-01'", {}),
                ("orders.channel = 'web' AND orders.channel", {}),
                ("orders.amount = '20'", {}),
                ("orders.region = 20", {}),
                ("orders.region = '2026-1-1'", {"model": ("String", "Date")}),
                ("orders.region IN ('2026-01-01', '2026-02-30')", {"model": ("String", "Date")}),
                ("orders.region >= 20.5", {"model": ("String", "Integer")}),
            )
        ),
        (
            {
                "metric_sql": f"{SUM} FILTER (WHERE orders.amount >= 20)",
                "dimensions": {"amount": "integer"},
            },
            "ossie_type_required",
            METRICS,
            "amount:",
        ),
        (
            {"metric_sql": f"{SUM} FILTER (WHERE orders.margin >= 20)"},
            "ossie_unsupported_source",
            OSSIE,
            "- cost",
        ),
        ({"metric_sql": ROWS_PER_WEB}, "ossie_row_count_table", OSSIE, METRIC),
        (
            {"metric_sql": "(SUM(1)) / NULLIF(SUM(1), 0)", "row_counts": ["revenue"]},
            "ossie_row_count_table",
            OSSIE,
            METRIC,
        ),
        (
            {
                "metric_sql": "SUM(1)",
                "block": {
                    "datasets": {
                        "orders": {"row_counts": ["revenue"]},
                        "customers": {"row_counts": ["REVENUE"]},
                    }
                },
            },
            "ossie_row_count_table",
            METRICS,
            "row_counts: [REVENUE]",
        ),
        ({"row_counts": ["revenue"]}, "ossie_row_count_table", METRICS, "row_counts:"),
        (
            {"metric_sql": "AGG(orders.order_rows)", "row_counts": ["revenue"]},
            "ossie_row_count_table",
            METRICS,
            "row_counts:",
        ),
        ({"row_counts": ["refunds"]}, "ossie_row_count_table", METRICS, "row_counts:"),
        ({"row_counts": ["revenues"]}, "ossie_unknown_name", METRICS, "row_counts:"),
        (
            {
                "metric_sql": f"-{SUM}",
                "model": (UNUSED, "- name: revenue_1\n  expression: {sql: SUM(orders.is_food)}"),
                "block": {"use": ["revenue", "revenue_1"]},
            },
            "ossie_name_conflict",
            OSSIE,
            "- name: revenue_1",
        ),
        (
            {
                "metric_sql": f"{SUM} / {SUM}",
                "block": {"use": {"share_numerator": "orders.gross", "share": "revenue"}},
            },
            "ossie_name_conflict",
            METRICS,
            "share: revenue",
        ),
        (
            {
                "metric_sql": f"{SUM} / {SUM}",
                "native": {"metrics": {"revenue_numerator": {"formula": "2"}}},
            },
            "ossie_name_conflict",
            METRICS,
            "revenue_numerator:",
        ),
        (
            {
                "metric_sql": WEB_SUM,
                "native": {"filters": {"revenue_filter": {"source": "orders", "conditions": []}}},
            },
            "ossie_name_conflict",
            METRICS,
            "source: orders",
        ),
        (
            {
                "metric_sql": f"""{SUM} FILTER (WHERE orders."region" = 'e' AND orders.region = 'e')""",
                "model": ("name: is_food", """name: '"region"'"""),
            },
            "ossie_name_conflict",
            OSSIE,
            "- name: region",
        ),
        (
            {"metric_sql": f"COUNT(customers.customer) / NULLIF({SUM}, 0)", "time": "region"},
            "ossie_time_conflict",
            OSSIE,
            "agg_time_dimension: PLACED_AT",
        ),
        (
            {
                "metric_sql": f"{SUM} / AGG(orders.shipped)",
                "time": "placed_at",
            },
            "ossie_time_conflict",
            OSSIE,
            "agg_time_dimension: region",
        ),
        (
            {"metric_sql": "AGG(orders.shipped)", "time": "region"},
            "ossie_time_conflict",
            OSSIE,
            "agg_time_dimension: PLACED_AT",
        ),
        (
            {
                "metric_sql": "AGG(orders.gross)",
                "time": "placed_at",
                "model": ("time_dimension: placed_at", "time_dimension: region"),
            },
            "ossie_time_conflict",
            OSSIE,
            "defaults: {agg_time_dimension: region",
        ),
    ],
)
def test_import_refusals_name_the_code_and_line(tmp_path, change, code, file, fragment):
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, **change)
    assert (exc.value.code, exc.value.path) == (code, tmp_path / file)
    assert fragment in exc.value.path.read_text().splitlines()[exc.value.line - 1]


@pytest.mark.parametrize(
    ("change", "code", "file", "fragment", "named"),
    [
        (
            {"block": {"use": ["revenu"]}},
            "ossie_unknown_name",
            METRICS,
            "use:",
            ["'revenu'", "'revenue'"],
        ),
        (
            {"block": {"use": ["revenu", "refunds"]}},
            "ossie_unknown_name",
            METRICS,
            "use:",
            ["'revenu'", "'refunds'"],
        ),
        (
            {"block": {"use": ["revenu", "refunds"], "datasets": {"order": {}}}},
            "ossie_unknown_name",
            METRICS,
            "order:",
            ["'order'", "'orders'", "'revenu'", "'refunds'"],
        ),
        (
            {"model": (KEY, ""), "block": {"datasets": {"order": {}, "orders": {}}}},
            "ossie_unknown_name",
            METRICS,
            "order:",
            ["'order'", "'revenue'", "row_key"],
        ),
        (
            {
                "metric_sql": f"{SUM} FILTER (WHERE orders.amount = '20')",
                "block": {"datasets": {"order": {}}},
            },
            "ossie_unknown_name",
            METRICS,
            "order:",
            ["'order'", "'revenue'", "'amount'"],
        ),
        (
            {
                "metric_sql": f"{SUM} FILTER (WHERE orders.region = '1 May')",
                "model": ("String", "Date"),
            },
            "ossie_type_required",
            OSSIE,
            METRIC,
            ["'region'", "DATE '2026-01-01'"],
        ),
        # Databases disagree on whether an unquoted `user` is a column or the session's user.
        (
            {"model": ("sql: net_amount", "sql: user")},
            "ossie_unsupported_source",
            OSSIE,
            "sql: user",
            ["double quotes", "view"],
        ),
        (
            {
                "model": (
                    "  metrics:\n  - name: gross\n    expression: {sql: SUM(source.amount)}",
                    "  - name: user\n    expression: {sql: region_code}\n"
                    "  metrics:\n  - name: gross\n    expression: {sql: SUM(user)}",
                ),
                "block": {"use": ["orders.gross"]},
            },
            "ossie_unsupported_metric",
            OSSIE,
            "SUM(user)",
            ["source.user", "Rename the field"],
        ),
        ({"block": {"use": "revenue"}}, "invalid_definition", METRICS, "use:", ["use"]),
        (
            {"time": "region", "block": {"use": ["orders.gross", "orders.order_rows"]}},
            "ossie_time_conflict",
            OSSIE,
            "defaults: {agg_time_dimension: placed_at",
            ["'orders.gross'", "'orders.order_rows'"],
        ),
        # The setting to add belongs in the metrics file, not where the error is.
        ({"metric_sql": "SUM(1)"}, "ossie_row_count_table", OSSIE, METRIC, ["row_counts", METRICS]),
        (
            {"metric_sql": f"{SUM} FILTER (WHERE orders.channel >= 20)"},
            "ossie_type_required",
            OSSIE,
            METRIC,
            ["dimensions", METRICS],
        ),
        ({"model": (KEY, "")}, "ossie_row_key_required", OSSIE, "- name: orders", [METRICS]),
        (
            {"model": ("- name: revenue", "- name: a.b"), "block": {"use": ["a.b"]}},
            "ossie_unknown_name",
            METRICS,
            "use: [a.b]",
            ["dot", "Rename"],
        ),
        (
            {
                "model": ("- name: region", """- name: '"re.gion"'"""),
                "dimensions": {"re.gion": "string"},
            },
            "ossie_unknown_name",
            METRICS,
            "re.gion:",
            ["""'"re.gion"'"""],
        ),
        (
            {
                "model": ("- name: customers", """- name: '"customers"'"""),
                "block": {"datasets": {"customers": {}}},
            },
            "ossie_unknown_name",
            METRICS,
            "customers:",
            ["""'"customers"'"""],
        ),
        (
            {
                "metric_sql": f"{SUM} FILTER (WHERE orders.channel = 'web')",
                "dimensions": {"channel": "integer"},
            },
            "ossie_type_required",
            OSSIE,
            METRIC,
            ["'channel'", METRICS],
        ),
        (
            {
                "native": {
                    "populations": {"eligible": {"source": "customers", "entity": "customer"}}
                }
            },
            "unknown_reference",
            METRICS,
            "eligible:",
            ["'customers'", "import.datasets"],
        ),
        # Ossie's dbt converter does not record the dates of a formula that combines several.
        *(
            (
                {
                    "model": (UNUSED, f"- name: refunds\n  expression: {{sql: {sql}}}"),
                    "block": {"use": ["refunds"]},
                    "time": "region",
                },
                "ossie_time_conflict",
                OSSIE,
                "defaults: {agg_time_dimension: placed_at",
                ["'refunds'", "AGG_TIME_DIMENSION_LOSS"],
            )
            for sql in (f"{SUM} - {SUM}", "AGG(orders.gross) - AGG(orders.gross)")
        ),
    ],
)
def test_import_errors_name_everything_to_correct(tmp_path, change, code, file, fragment, named):
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, **change)
    assert (exc.value.code, exc.value.path) == (code, tmp_path / file)
    assert fragment in exc.value.path.read_text().splitlines()[exc.value.line - 1]
    assert all(name in exc.value.detail for name in named)


@pytest.mark.parametrize(
    ("sql", "model"),
    [
        (SUM, (KEY, "")),
        ("SUM(1)", ("", "")),
        (f"{SUM} FILTER (WHERE orders.channel >= 20)", ("", "")),
    ],
)
def test_misspelled_dataset_hides_errors_that_its_settings_would_prevent(tmp_path, sql, model):
    with pytest.raises(CatalogError) as exc:
        write(tmp_path, sql, model=model, block={"datasets": {"order": {}}})
    assert exc.value.code == "ossie_unknown_name"
    assert len(exc.value.detail.splitlines()) == 1


def shop(changes: dict[str, object]) -> Catalog:
    """Load the handwritten shop after setting the declarations at dotted paths."""
    declared = yaml.safe_load((SHOP / "metrics.yaml").read_text())
    for path, value in changes.items():
        *parents, name = path.split(".")
        section = declared
        for parent in parents:
            section = section[parent]
        section[name] = value
    return Catalog.model_validate(declared)


def with_formula(formula: str, **changes: object) -> dict[str, object]:
    return {"metrics.tested": {"formula": formula}, **changes}


def filtered(
    field: str, dtype: str, op: str, value: object, column: str = "c"
) -> dict[str, object]:
    """Declare `tested`, whose measure has a condition on a dimension of the given type."""
    condition = {"dimension": field, "op": op, "value": value}
    return {
        f"sources.orders.dimensions.{field}": {"column": column, "type": dtype},
        "filters.tested_filter": {"source": "orders", "conditions": [condition]},
        "measures.kept": {"source": "orders", "sum": "gross_amount", "filter": "tested_filter"},
        "metrics.tested": {"formula": "kept / order_count"},
    }


FORMULAS = [
    "average_order_value",
    "net_revenue",
    "scaled_net_revenue",
    "web_revenue_per_order",
    "revenue_less_store_refunds",
]


@pytest.mark.parametrize(
    ("changes", "metrics", "dimensions"),
    [
        ({}, FORMULAS, {"channel": "string"}),
        (filtered("weight", "number", "in", [-1.5, 1e-7, 1e23]), ["tested"], {}),
        (filtered("day", "date", "ge", "2026-01-01"), ["tested"], {}),
        (
            filtered("clerk", "string", "eq", "O'Brien")
            | {
                "filters.tested_filter.conditions": [
                    {"dimension": "clerk", "op": "eq", "value": "O'Brien"},
                    {"dimension": "channel", "op": "ne", "value": "web"},
                ]
            },
            ["tested"],
            {},
        ),
        (filtered("is_food", "boolean", "ne", True), ["tested"], {}),
        # The filtered dimension is also the row key.
        (filtered("order_id", "integer", "gt", 3, column="order_id"), ["tested"], {}),
        # The summed column shares its name with a dimension on another column.
        (filtered("gross_amount", "string", "eq", "on"), ["tested"], {}),
        (with_formula("revenue - (net_revenue - -(-refunds))"), ["tested"], {}),
        (with_formula("-net_revenue * (1 - net_revenue) / (0.1 / net_revenue)"), ["tested"], {}),
        (with_formula("1e-7 * revenue + 1e23"), ["tested"], {}),
        # Only the table's schema can clash with the model's name, which is shop.
        (
            with_formula(
                "web_orders / visits",
                **{
                    "sources.orders.table": "shop.main.orders",
                    "sources.visits": {"table": "visits", "row_key": "id"},
                    "measures.web_orders": {
                        "source": "orders",
                        "count_rows": True,
                        "filter": "web_only",
                    },
                    "measures.visits": {"source": "visits", "count_rows": True},
                },
            ),
            ["tested"],
            {},
        ),
    ],
)
def test_export_round_trips_the_shop_arithmetic(tmp_path, changes, metrics, dimensions):
    catalog = shop(changes)
    (tmp_path / OSSIE).write_text(export_ossie(catalog, name="shop", metrics=metrics))
    orders = {
        "time": "placed_at",
        "entities": {"customer": "customer_id"},
        "dimensions": dimensions,
    }
    imported = {"ossie": OSSIE, "use": metrics, "datasets": {"orders": orders}}
    (tmp_path / METRICS).write_text(yaml.safe_dump({"version": 1, "import": imported}))
    again = load(tmp_path / METRICS)
    assert {name: arithmetic(again, name) for name in metrics} == {
        name: arithmetic(catalog, name) for name in metrics
    }
    source, original = again.sources["orders"], catalog.sources["orders"]
    assert (source.entities, source.time) == (original.entities, original.time)


def test_exported_document_keeps_its_shape():
    catalog = shop(
        {
            "sources.orders.table": "shop_db.main.orders",
            "sources.orders.dimensions.placed_at": {"column": "placed_at", "type": "timestamp"},
            "sources.orders.dimensions.weight": {"column": "kg", "type": "number"},
            **filtered("day", "date", "ge", "2026-01-01"),
            "metrics.tested": {"formula": "-(net_revenue - 1e-7) / kept"},
        }
    )
    text = export_ossie(catalog, name="shop", metrics=["tested", "web_revenue_per_order"])
    assert yaml.safe_load(text) == yaml.safe_load("""\
version: 0.3.0.dev0
name: shop
datasets:
- name: orders
  source: shop_db.main.orders
  primary_key: [order_id]
  fields:
  - {name: order_id, expression: {sql: order_id}}
  - {name: customer_id, expression: {sql: customer_id}}
  - {name: placed_at, expression: {sql: placed_at}, dimension: {is_time: true}}
  - {name: channel, expression: {sql: channel}, datatype: String, dimension: {}}
  - {name: weight, expression: {sql: kg}, datatype: Decimal, dimension: {}}
  - {name: day, expression: {sql: c}, datatype: Date, dimension: {is_time: true}}
  metrics:
  - {name: revenue, expression: {sql: "COALESCE(SUM(source.gross_amount), 0)"}}
  - {name: refunds, expression: {sql: "COALESCE(SUM(source.refunded_amount), 0)"}}
  - {name: order_count, expression: {sql: COUNT(order_id)}}
  - name: web_revenue
    expression:
      sql: COALESCE(SUM(source.gross_amount) FILTER (WHERE channel = 'web'), 0)
  - name: kept
    expression:
      sql: COALESCE(SUM(source.gross_amount) FILTER (WHERE day >= DATE '2026-01-01'), 0)
metrics:
- name: tested
  expression:
    sql: (-((AGG(orders.revenue) - AGG(orders.refunds)) - 0.0000001)) / NULLIF(AGG(orders.kept), 0)
- name: web_revenue_per_order
  expression: {sql: "AGG(orders.web_revenue) / NULLIF(AGG(orders.order_count), 0)"}
""")


def test_exported_strings_stay_strings_in_other_yaml_versions():
    catalog = shop(
        {
            "sources.orders.table": "null",
            "sources.orders.dimensions.on": {"column": "y", "type": "string"},
        }
    )
    text = export_ossie(catalog, name="1e3", metrics=["average_order_value"])
    assert {"name: '1e3'", "source: 'null'", "- name: 'on'", "sql: 'y'"} <= {
        line.strip() for line in text.splitlines()
    }


def test_export_needs_no_parser(monkeypatch):
    expected = export_ossie(shop({}), name="shop", metrics=FORMULAS)
    for name in list(sys.modules):
        if name.partition(".")[0] == "increment_metrics":
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "sqlglot", None)
    ossie = importlib.import_module("increment_metrics.ossie")
    catalog = importlib.import_module("increment_metrics").load(SHOP / "metrics.yaml")
    assert ossie.export_ossie(catalog, name="shop", metrics=FORMULAS) == expected


MEAN = {"measure": "revenue", "population": "eligible_customers"}
CONVERSION = {"event_count": "order_count", "population": "eligible_customers"}
DIMENSION = {"column": "c", "type": "string"}
UNSUPPORTED, COLLISION = "ossie.unsupported_metric", "ossie.name_collision"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"metrics.tested": {"per_unit_mean": MEAN}}, UNSUPPORTED),
        ({"metrics.tested": {"conversion": CONVERSION}}, UNSUPPORTED),
        (with_formula("2 * revenue_per_customer"), UNSUPPORTED),
        (with_formula("2 / 3"), UNSUPPORTED),
        (with_formula("two + 1", **{"metrics.two": {"formula": "2"}}), UNSUPPORTED),
        (filtered("stamp", "timestamp", "ge", "2026-01-01T00:00:00"), UNSUPPORTED),
        (
            with_formula(
                "web_revenue",
                **{
                    "filters.web_only.conditions": [
                        {
                            "dimension": "channel_details.marketing_group",
                            "op": "eq",
                            "value": "digital",
                        }
                    ]
                },
            ),
            UNSUPPORTED,
        ),
        (with_formula("revenue", **{"sources.orders.dimensions.source": DIMENSION}), COLLISION),
        (with_formula("revenue", **{"sources.orders.dimensions.Revenue": DIMENSION}), COLLISION),
        (with_formula("revenue", **{"sources.orders.dimensions.case": DIMENSION}), COLLISION),
        (
            with_formula("revenue", **{"sources.orders.dimensions.customer_id": DIMENSION}),
            COLLISION,
        ),
        (with_formula("revenue", **{"measures.refunds.sum": "order"}), COLLISION),
        (
            with_formula("revenue", **{"sources.orders.dimensions.current_user": DIMENSION}),
            COLLISION,
        ),
        (
            with_formula(
                "revenue",
                **{"sources.orders.dimensions.d": {"column": "Current_User", "type": "string"}},
            ),
            COLLISION,
        ),
        (with_formula("revenue", **{"sources.orders.table": "SHOP.orders"}), COLLISION),
        (with_formula("revenue", **{"sources.orders.table": "db.shop.orders"}), COLLISION),
        (with_formula("revenue", **{"measures.refunds.sum": "GROSS_AMOUNT"}), COLLISION),
        (
            with_formula(
                "revenue + Revenue",
                **{"measures.Revenue": {"source": "orders", "count_rows": True}},
            ),
            COLLISION,
        ),
        (
            with_formula(
                "revenue / visits",
                **{
                    "sources.Orders": {"table": "visits", "row_key": "id"},
                    "measures.visits": {"source": "Orders", "count_rows": True},
                },
            ),
            COLLISION,
        ),
        (with_formula("revenue", **{"metrics.Tested": {"formula": "refunds"}}), COLLISION),
    ],
)
def test_export_refuses_what_ossie_cannot_carry(change, code):
    metrics = ["net_revenue", "tested", *(["Tested"] if "metrics.Tested" in change else [])]
    with pytest.raises(OssieExportError) as exc:
        export_ossie(shop(change), name="shop", metrics=metrics)
    error = exc.value
    assert (error.code, error.context["target"]) == (code, "ossie")
    if code == UNSUPPORTED:
        assert error.context["metric"] == "tested"
    assert repr(error.context["metric"]) in str(error)
    for copied in (pickle.loads(pickle.dumps(error)), deepcopy(error)):
        assert type(copied) is OssieExportError
        assert (copied.code, copied.context, str(copied)) == (code, error.context, str(error))


@pytest.mark.parametrize(
    ("name", "metrics", "code"),
    [
        ("shop", [], "ossie.invalid_selection"),
        ("shop", "net_revenue", "ossie.invalid_selection"),
        ("", ["net_revenue"], "ossie.invalid_selection"),
        ("shop", ["net_revenue", "revenue"], "ossie.unknown_metric"),
    ],
)
def test_export_refuses_an_unusable_selection(name, metrics, code):
    with pytest.raises(OssieExportError) as exc:
        export_ossie(shop({}), name=name, metrics=metrics)
    assert exc.value.code == code
