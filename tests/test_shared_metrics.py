"""Metrics that a definitions file takes from a file of `increment-metrics`, with its own shop example.

They give the example's hand-made numbers, and what the same metrics written under `metrics:` give;
a table that breaks what the shared file says of it gives none.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import increment_metrics
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import increment as incr
from increment.errors import IncrementError

from .warehouse_support import POSTGRES, connect

SHOP = Path(__file__).parents[1] / "packages/metric-definitions/examples/shop"
METRICS = (SHOP / "metrics.yaml").read_text()
TAKEN = {  # a shared metric -> the same one under `metrics:`
    "average_order_value": "type: ratio, numerator: {fact: ordered, aggregation: sum, window_days: 1}, "
    "denominator: {fact: ordered, aggregation: count, window_days: 1}",
    "web_revenue_per_order": "type: ratio, numerator: {fact: ordered, aggregation: sum, window_days: 1, "
    "filters: [{property: channel, op: equals, values: [web]}]}, "
    "denominator: {fact: ordered, aggregation: count, window_days: 1}",
    "revenue_per_customer": "type: mean, fact: ordered, aggregation: sum, window_days: 1",
    "purchase_conversion": "type: conversion, fact: ordered, window_days: 1",
}
ENTRY = "entity: customer, window_days: 1, preferred_direction: increase"


def experiment(name: str, own: str = "") -> str:
    """One of the two experiments: over the shared metrics, or over the native ones."""
    return f"""
  - name: {name}
    exposure: log
    unit: customer_id
    start: 2026-01-01
    end: 2026-01-01
    observation_end: 2026-01-02
    control_group: a
    plan:
      primary: {own}average_order_value
      secondaries: [{own}web_revenue_per_order, {own}purchase_conversion]
      guardrails: [{{metric: {own}revenue_per_customer, margin: 0.05}}]"""


OWN = "\n".join(
    f"  - {{name: own_{name}, entity: customer_id, preferred_direction: increase, {given}}}"
    for name, given in TAKEN.items()
)
NATIVE = f"""
fact_sources:
  - name: orders
    sql: SELECT *, 'ordered' AS event FROM orders
    timestamp_column: placed_at
    entities: [customer_id]
    facts: [{{name: ordered, column: gross_amount}}]
    properties: [{{name: channel, column: channel, dtype: string}}]
exposures:
  - {{name: log, sql: 'SELECT customer_id AS unit_id, "at" AS ts, arm AS group_id FROM assignments'}}
  - {{name: visit, sql: 'SELECT customer_id AS unit_id, "at" AS ts, arm AS group_id FROM assignments'}}
metrics:
{OWN}
experiments:{experiment("own", "own_")}
"""
FILES = f"""{NATIVE.rstrip()}{experiment("shop")}
metric_definitions:
  file: shop.metrics.yaml
  use: [{", ".join(TAKEN)}]
  sources: {{orders: orders}}
  measures: {{revenue: ordered, web_revenue: ordered, order_count: ordered}}
  metrics:
    average_order_value: {{{ENTRY}}}
    web_revenue_per_order: {{{ENTRY}}}
    revenue_per_customer: {{{ENTRY}, margin: 0.1, rollout_cost: 0.01, description: per head}}
    purchase_conversion: {{{ENTRY}}}
"""
SEEN = "2026-01-01"  # the last whole day of orders


def written(folder: Path, text: str = FILES, shared: str = METRICS) -> Path:
    (folder / "shop.metrics.yaml").write_text(shared)
    (folder / "native.yaml").write_text(text)
    return folder


def tables() -> dict[str, pl.DataFrame]:
    """The shop with 90 customers, of whom some buy nothing and "b" pays more."""
    noon, who = datetime(2026, 1, 1, 12), range(90)
    arms = pl.DataFrame({"customer_id": [f"c{i}" for i in who], "arm": ["ab"[i % 2] for i in who]})
    orders = [
        (f"c{i}", noon + timedelta(minutes=1 + i + n), ("web", "store")[(i + n) % 3 == 0], paid)
        for i in who
        for n in range(i % 5 if i % 7 else 0)
        if (paid := 20 + 7 * i % 31 + 4 * n + 3 * (i % 2))
    ]
    names = ["customer_id", "placed_at", "channel", "gross_amount"]
    found = pl.DataFrame(orders, schema=names, orient="row").with_row_index("order_id")
    return {
        "customers": arms.select("customer_id"),
        "orders": found.with_columns(pl.col("order_id").cast(pl.Int64)),
        "assignments": arms.with_columns(at=pl.lit(noon)),
    }


@pytest.fixture(scope="module")
def con():
    con = connect()
    for name, table in tables().items():
        con.create_table(name, table.to_arrow())
    return con


def analyzed(definitions, name: str = "shop") -> incr.Result:
    data = definitions.exposures(name, observed_through=SEEN)
    return incr.analyze(data, definitions.spec(name))


@pytest.mark.integration
def test_the_example_of_the_format_gives_its_hand_made_numbers(tmp_path):
    con = connect()
    cursor = con.raw_sql((SHOP / "data.sql").read_text())
    if POSTGRES:
        cursor.close()
    arms = pl.DataFrame({"customer_id": ["A", "B", "C"], "arm": ["a", "b", "a"]})
    arms = arms.with_columns(at=pl.lit(datetime(2026, 1, 1, 12)))
    con.create_table("assignments", arms.to_arrow())
    path = written(tmp_path) / "native.yaml"  # one file; the other tests load the folder
    held = incr.warehouse.load(path, con).exposures("shop", observed_through=SEEN)
    found = held.units().to_polars()
    expected = json.loads((SHOP / "expected.json").read_text())["totals"]
    for name in ("average_order_value", "web_revenue_per_order"):
        top, bottom = (found[f"{name}_{side}"].sum() for side in ("numerator", "denominator"))
        assert top / bottom == pytest.approx(expected[name], rel=1e-12)
    for name in ("revenue_per_customer", "purchase_conversion"):
        assert found[name].mean() == pytest.approx(expected[name], rel=1e-12)


def test_a_shared_metric_is_the_same_as_one_written_natively(tmp_path, con):
    definitions = incr.warehouse.load(written(tmp_path), con)
    mine, theirs = (analyzed(definitions, name).to_frame("full") for name in ("shop", "own"))
    assert mine.height == len(TAKEN)
    assert mine["lift"].is_not_null().all()
    assert mine["metric"].to_list() == [name.removeprefix("own_") for name in theirs["metric"]]
    assert_frame_equal(mine.drop("metric"), theirs.drop("metric"), rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("name", "read"), [("shop", ["<a query>", "customers"]), ("own", ["<a query>"])]
)
def test_the_tables_read_are_named_with_the_population(name, read, tmp_path, con):
    definitions = incr.warehouse.load(written(tmp_path), con)
    data, spec = definitions.exposures(name, observed_through=SEEN), definitions.spec(name)
    for call in (incr.analyze, lambda *given: incr.analyze(incr.summarize(*given), spec)):
        assert call(data, spec).provenance["source"] == ", ".join(read)


def swap(old: str, new: str) -> dict[str, str]:
    """The definitions with one text in place of another, which is in just one of the two files."""
    assert (old in FILES) != (old in METRICS)
    key, text = ("text", FILES) if old in FILES else ("shared", METRICS)
    return {key: text.replace(old, new, 1)}


ORDERS = "sources: {orders: orders}"
WEB = "{dimension: channel, op: eq, value: web}"
REFUSED = {  # what is changed, the code, and a word of the place or the reason
    "a formula that is no ratio": (swap("use: [", "use: [net_revenue, "), "unsupported", "ratio"),
    "a ratio of metrics": (
        swap("revenue / order_count}", "net_revenue / order_count}"),
        "unsupported",
        "ratio",
    ),
    "a filter through a join": (
        swap(WEB, "{dimension: channel_details.marketing_group, op: eq, value: digital}"),
        "unsupported",
        "join",
    ),
    "a filter on a day": (
        swap(WEB, "{dimension: day, op: eq, value: 2026-01-01}")
        | {
            "shared": METRICS.replace(WEB, "{dimension: day, op: eq, value: 2026-01-01}").replace(
                "channel: {column: channel, type: string}",
                "channel: {column: channel, type: string}\n      day: {column: day, type: date}",
            )
        },
        "unsupported",
        "date",
    ),
    "a filter without a property": (
        swap("dtype: string", "dtype: int"),
        "invalid_definition",
        "web_only",
    ),
    "a metric twice": (
        swap("use: [", "use: [purchase_conversion, "),
        "invalid_definition",
        "twice",
    ),
    "a metric nobody declares": (swap("use: [", "use: [profit, "), "invalid_definition", "profit"),
    "a metric without its options": (
        swap("    purchase_conversion: {entity", "    buyer_conversion: {entity"),
        "invalid_definition",
        "window_days",
    ),
    "an option that is none": (
        swap("margin: 0.1, rollout", "margins: 0.1, rollout"),
        "invalid_definition",
        "revenue_per_customer.margins",
    ),
    "a window left out": (
        swap("{entity: customer, window_days: 1,", "{entity: customer,"),
        "invalid_definition",
        "average_order_value.window_days",
    ),
    "a source without a counterpart": (
        swap(ORDERS, "sources: {}"),
        "invalid_definition",
        "sources",
    ),
    "a measure without a fact": (
        swap("web_revenue: ordered", "web_revenue: order"),
        "invalid_definition",
        "web_revenue",
    ),
    "a sum of another column": (
        swap("column: gross_amount", "column: refunded_amount"),
        "invalid_definition",
        "gross_amount",
    ),
    "a count that skips rows": (
        swap("column: gross_amount", "column: gross_amount, missing: skip"),
        "invalid_definition",
        "skip",
    ),
    "a unit of another name": (
        swap("entity: customer, window", "entity: visitor, window"),
        "invalid_definition",
        "average_order_value.entity",
    ),
    "another time": (swap("time: placed_at", "time: paid_at"), "invalid_definition", "paid_at"),
    "a metric that is there already": (
        swap("name: own_purchase_conversion", "name: purchase_conversion"),
        "invalid_definition",
        "another entry",
    ),
    "a file outside": (
        swap("file: shop.metrics.yaml", "file: ../shop.metrics.yaml"),
        "invalid_definition",
        "outside",
    ),
    "the file itself": (
        swap("file: shop.metrics.yaml", "file: native.yaml"),
        "invalid_definition",
        "itself",
    ),
    "a file that is not there": (
        swap("file: shop.metrics.yaml", "file: shop.yaml"),
        "invalid_definition",
        "metric_definitions.file",
    ),
    "a mistake in the shared file": (
        swap("version: 1", "version: 2"),
        "invalid_definition",
        "line 1",
    ),
    "a shared file with a block": (
        {"shared": f"{METRICS}\nmetric_definitions: {{file: native.yaml, use: [a]}}\n"},
        "invalid_definition",
        "another file",
    ),
}


@pytest.mark.parametrize(("change", "code", "word"), REFUSED.values(), ids=REFUSED)
def test_what_cannot_be_taken_is_refused_when_the_files_are_read(change, code, word, tmp_path):
    with pytest.raises(IncrementError) as caught:
        incr.warehouse.load(written(tmp_path, **change))
    assert caught.value.code == code
    assert word in str(caught.value)


def without(name: str, column: str, row: int = 0) -> pl.DataFrame:
    """A table with one row whose cell is empty."""
    table = tables()[name].with_row_index("at_")
    empty = pl.when(pl.col("at_") == row).then(None).otherwise(pl.col(column)).alias(column)
    return table.with_columns(empty).drop("at_")


def more(name: str, **changed: object) -> pl.DataFrame:
    """A table with its last row once more, changed."""
    table = tables()[name]
    last = table.tail(1).with_columns(**{key: pl.lit(one) for key, one in changed.items()})
    return pl.concat([table, last])


BROKEN = {  # the table that takes the place of its namesake, the code and the field
    "a key twice": ("orders", more("orders"), "duplicate_units", "row_key"),
    "a key twice for a stranger": (
        "orders",
        more("orders", customer_id="nobody"),
        "duplicate_units",
        "row_key",
    ),
    "an event without a key": (
        "orders",
        without("orders", "order_id"),
        "missing_values",
        "row_key",
    ),
    "an event without a user": (
        "orders",
        without("orders", "customer_id"),
        "missing_values",
        "row_key",
    ),
    "an event without a time": (
        "orders",
        without("orders", "placed_at"),
        "missing_values",
        "row_key",
    ),
    "a user more on the roster": (
        "customers",
        more("customers", customer_id="nobody"),
        "unmatched_rows",
        "population",
    ),
    "a user less on the roster": (
        "customers",
        tables()["customers"][1:],
        "unmatched_rows",
        "population",
    ),
    "a user twice on the roster": (
        "customers",
        more("customers"),
        "duplicate_units",
        "population",
    ),
    "a row of the roster without a user": (
        "customers",
        more("customers", customer_id=None),
        "missing_values",
        "population",
    ),
}


@pytest.mark.parametrize(("name", "table", "code", "field"), BROKEN.values(), ids=BROKEN)
def test_no_number_comes_from_tables_that_are_not_what_the_shared_file_says(
    name, table, code, field, tmp_path, con
):
    con.create_table(f"broken_{name}", table.to_arrow(), overwrite=True)
    text = FILES.replace("event FROM orders", f"event FROM broken_{name}")
    shared = METRICS.replace("table: customers", "table: broken_customers")
    given = {"text": text} if name == "orders" else {"shared": shared}
    definitions = incr.warehouse.load(written(tmp_path, **given), con)
    data, spec = definitions.exposures("shop", observed_through=SEEN), definitions.spec("shop")
    for call in (lambda: incr.analyze(data, spec), lambda: incr.summarize(data, spec), data.units):
        with pytest.raises(IncrementError) as caught:
            call()
        assert (caught.value.code, caught.value.field) == (code, field)
    # A metric that says nothing of the broken table is read as ever.
    assert analyzed(definitions, "own").rows
    if name == "customers":
        ratios = [one for one in spec.metrics if one.kind == "ratio"]
        assert incr.analyze(data, spec.replace(metrics=ratios)).rows


@pytest.mark.parametrize(
    ("change", "code", "word"),
    [
        (swap("table: customers", "table: buyers"), "invalid_definition", "buyers"),
        (swap("row_key: order_id", "row_key: number"), "invalid_definition", "number"),
        (swap("- name: shop", "- name: shop\n    trigger: visit"), "unsupported", "trigger"),
        (swap("table: customers", "table: numbers"), "invalid_option", "population"),
    ],
    ids=["no such table", "no such key", "a trigger", "units of another type"],
)
def test_what_only_the_warehouse_knows_is_refused_before_a_number(
    change, code, word, tmp_path, con
):
    numbers = pl.DataFrame({"customer_id": range(90)})
    con.create_table("numbers", numbers.to_arrow(), overwrite=True)
    definitions = incr.warehouse.load(written(tmp_path, **change), con)
    with pytest.raises(IncrementError) as caught:
        analyzed(definitions)
    assert caught.value.code == code
    assert word in str(caught.value)


@pytest.mark.parametrize("inside", [True, False])
def test_what_a_shared_file_imports_is_no_definition_and_lies_in_the_folder(
    inside, tmp_path, monkeypatch
):
    """As the releases that import report it; the present one imports nothing."""
    folder = tmp_path / "definitions"
    folder.mkdir()
    model = (folder if inside else tmp_path) / "model.yaml"
    model.write_text("version: 0.3.0\nname: shop\ndatasets: []\n")
    monkeypatch.setattr(increment_metrics, "imported_files", lambda _: (model.resolve(),), False)
    if inside:
        assert "revenue_per_customer" in incr.warehouse.load(written(folder)).metrics
        return
    with pytest.raises(IncrementError, match="outside") as caught:
        incr.warehouse.load(written(folder))
    assert caught.value.code == "invalid_definition"


def test_only_a_file_with_the_block_needs_the_package_of_the_format(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "increment_metrics", None)
    with pytest.raises(IncrementError, match=r"increment\[metric-definitions\]") as caught:
        incr.warehouse.load(written(tmp_path))
    assert caught.value.code == "unsupported"
    (tmp_path / "native.yaml").write_text(NATIVE)
    (tmp_path / "shop.metrics.yaml").unlink()
    assert incr.warehouse.load(tmp_path).metrics == tuple(f"own_{name}" for name in TAKEN)
