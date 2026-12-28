"""Check each consumer, and Ossie's own engine, against the same shop answers."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from increment_metrics import Catalog, FormulaMetric, load
from increment_metrics.malloy import export_malloy
from increment_metrics.ossie import export_ossie

CONFORMANCE = Path(__file__).resolve().parent
CORE = CONFORMANCE.parent
SHOP = CORE / "examples" / "shop"
MALLOY = CONFORMANCE / "malloy"
# Ossie's validator needs jsonschema, which is not in the lock of the engine. These are all its packages.
VALIDATOR_PACKAGES = (
    "jsonschema==4.26.0,attrs==26.1.0,jsonschema-specifications==2025.9.1,referencing==0.37.0,"
    "rpds-py==2026.9.1,typing-extensions==4.16.0"
)
TOTALS = {
    "fact_totals": (
        "revenue",
        "refunds",
        "order_count",
        "average_order_value",
        "net_revenue",
        "scaled_net_revenue",
        "web_revenue_per_order",
        "revenue_less_store_refunds",
    ),
    "eligible_totals": ("revenue_per_customer", "purchase_conversion", "order_count"),
    "buyer_totals": ("revenue_per_buyer", "buyer_conversion"),
}
pytestmark = pytest.mark.integration


def _run(command, *, input=None):
    result = subprocess.run(command, input=input, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)


def _native(consumer, database, scenario, shop=SHOP):
    python = os.environ[f"{consumer.upper()}_PYTHON"]
    return _run(
        [
            python,
            "-I",
            str(CONFORMANCE / f"_{consumer}_shop.py"),
            str(shop),
            str(database),
            scenario,
        ]
    )


def _malloy(tmp_path, db, shop=SHOP):
    catalog = load(shop / "metrics.yaml")
    names = list(catalog.metrics)
    (tmp_path / "generated.malloy").write_text(export_malloy(catalog, metrics=names))
    report = tmp_path / "report.malloy"
    report.write_bytes((shop / "report.malloy").read_bytes())
    request = {
        "database": str(db),
        "model": str(report),
        "queries": [*TOTALS, "by_channel", "by_customer", "only_c"],
        "keys": sorted({(source.table, source.row_key) for source in catalog.sources.values()}),
    }
    return _run([os.environ["MALLOY_NODE"], str(MALLOY / "run.mjs")], input=json.dumps(request))


def _imported_shop(directory):
    """Write the shop with imported metrics, which have no joined dimension to group the report by."""
    directory.mkdir()
    for name in ("data.sql", "expected.json", "shop.ossie.yaml"):
        shutil.copyfile(SHOP / name, directory / name)
    shutil.copyfile(SHOP / "imported.metrics.yaml", directory / "metrics.yaml")
    report = (SHOP / "report.malloy").read_text()
    joined = "marketing_group is channel_details.marketing_group\n  aggregate: average_order_value"
    assert joined in report
    (directory / "report.malloy").write_text(
        report.replace(joined, "channel\n  aggregate: revenue")
    )
    return directory


def _ossie_command(*args):
    """Return a command that runs in the locked environment of Ossie's engine."""
    project = Path(os.environ["OSSIE_CHECKOUT"]) / "ost"
    return ["uv", "run", "--project", str(project), "--locked", *args]


def _ossie(model, metrics, extra_sql=""):
    script = CONFORMANCE / "_ossie_shop.py"
    arguments = [str(model), str(SHOP / "data.sql"), extra_sql, *metrics]
    return _run(_ossie_command("python", "-I", str(script), *arguments))


def _ratio(parts):
    return sum(numerator for numerator, _ in parts) / sum(count for _, count in parts)


@pytest.fixture(scope="module")
def expected():
    return json.loads((SHOP / "expected.json").read_text())


def _parts(units, metric):
    return {
        unit: [row[f"{metric}_numerator"], row[f"{metric}_denominator"]]
        for unit, row in units.items()
    }


def _check_increment(units, expected):
    totals = expected["totals"]
    assert _parts(units, "average_order_value") == {
        unit: [row["revenue"], row["order_count"]] for unit, row in expected["per_customer"].items()
    }
    for metric in ("average_order_value", "web_revenue_per_order"):
        assert _ratio(_parts(units, metric).values()) == pytest.approx(totals[metric])
    for metric in ("revenue_per_customer", "purchase_conversion"):
        mean = sum(row[metric] for row in units.values()) / len(units)
        assert mean == pytest.approx(totals[metric])


def _check_terrine(temporal, expected):
    per_customer, totals = expected["per_customer"], expected["totals"]
    eligible = expected["scope"]["eligible_customers"]
    assert set(temporal) == set(eligible)
    assert {unit: row["net_revenue"] for unit, row in temporal.items()} == {
        unit: row["net_revenue"] for unit, row in per_customer.items()
    }
    assert all(
        row["net_revenue__complete"] and row["net_revenue__reason"] is None
        for row in temporal.values()
    )
    for unit, row in per_customer.items():
        assert temporal[unit]["captured_refunds"] == row["refunds"]
        if row["order_count"]:
            assert temporal[unit]["average_order_value"] == row["revenue"] / row["order_count"]
            assert temporal[unit]["average_order_value__complete"]
            assert temporal[unit]["average_order_value__reason"] is None
    assert temporal["C"]["average_order_value"] is None
    assert temporal["C"]["average_order_value__complete"]
    assert temporal["C"]["average_order_value__reason"] == "zero_denominator"
    assert sum(row["purchase_conversion"] for row in temporal.values()) / len(
        eligible
    ) == pytest.approx(totals["purchase_conversion"])
    assert _ratio(
        [(row["captured_web_revenue"], row["captured_order_count"]) for row in temporal.values()]
    ) == pytest.approx(totals["web_revenue_per_order"])


def _check_malloy(descriptive, expected):
    per_customer, totals = expected["per_customer"], expected["totals"]
    assert {
        row["customer"]: {key: value for key, value in row.items() if key != "customer"}
        for row in descriptive["by_customer"]
    } == per_customer
    for query, names in TOTALS.items():
        [row] = descriptive[query]
        assert row == pytest.approx({name: totals[name] for name in names})
    assert descriptive["only_c"] == [
        {"customer": "C", "order_count": 0, "average_order_value": None}
    ]


def test_shared_shop_matches_each_known_answer_before_comparing(tmp_path, expected):
    database = tmp_path / "matched.duckdb"
    experiment = _native("increment", database, "matched")
    temporal = _native("terrine", database, "matched")
    descriptive = _malloy(tmp_path, database)
    _check_increment(experiment, expected)
    _check_terrine(temporal, expected)
    _check_malloy(descriptive, expected)

    [fact_totals] = descriptive["fact_totals"]
    terrine_parts = {
        unit: [row["revenue_per_customer"], row["captured_order_count"]]
        for unit, row in temporal.items()
    }
    malloy_parts = {
        row["customer"]: [row["revenue"], row["order_count"]] for row in descriptive["by_customer"]
    }
    assert terrine_parts == malloy_parts == _parts(experiment, "average_order_value")
    assert _ratio(terrine_parts.values()) == fact_totals["average_order_value"]


def test_noon_anchor_is_intentionally_not_a_matched_boundary(tmp_path, expected):
    database = tmp_path / "anchor.duckdb"
    experiment = _native("increment", database, "anchor")
    temporal = _native("terrine", database, "anchor")
    oracle = expected["scenarios"]["at_anchor"]
    orders = experiment["A"]["average_order_value_denominator"]
    assert orders == oracle["increment_order_count_for_a"]
    assert temporal["A"]["captured_order_count"] == oracle["terrine_order_count_for_a"]


def test_incomplete_orders_retain_the_eligible_rows_with_nulls(tmp_path, expected):
    database = tmp_path / "incomplete.duckdb"
    _native("increment", database, "matched")
    temporal = _native("terrine", database, "incomplete")
    assert set(temporal) == set(expected["scope"]["eligible_customers"])
    for row in temporal.values():
        assert row["net_revenue"] is None
        assert not row["net_revenue__complete"]
        assert row["net_revenue__reason"] == "incomplete_coverage"


def test_imported_shop_gives_the_known_answers(tmp_path, expected):
    shop = _imported_shop(tmp_path / "shop")
    database = tmp_path / "imported.duckdb"
    _check_increment(_native("increment", database, "matched", shop), expected)
    _check_terrine(_native("terrine", database, "matched", shop), expected)
    descriptive = _malloy(tmp_path, database, shop)
    _check_malloy(descriptive, expected)
    assert {row["channel"]: row["revenue"] for row in descriptive["by_channel"]} == {
        "web": 80,
        "store": 40,
    }


def test_exported_shop_gives_the_known_answers_in_ossie(tmp_path, expected):
    catalog = load(SHOP / "metrics.yaml")
    formulas = [name for name, m in catalog.metrics.items() if isinstance(m, FormulaMetric)]
    model = tmp_path / "shop.ossie.yaml"
    model.write_text(export_ossie(catalog, name="shop", metrics=formulas))
    totals = _ossie(model, formulas)
    assert totals == pytest.approx({name: expected["totals"][name] for name in formulas})
    no_orders = _ossie(model, ["average_order_value", "net_revenue"], "DELETE FROM orders")
    assert no_orders == {"average_order_value": None, "net_revenue": 0}

    declared = yaml.safe_load((SHOP / "metrics.yaml").read_text())
    declared["filters"]["store_only"]["conditions"][0]["value"] = ["phone"]
    phone = tmp_path / "phone.ossie.yaml"
    metric = "revenue_less_store_refunds"
    phone.write_text(export_ossie(Catalog.model_validate(declared), name="shop", metrics=[metric]))
    assert _ossie(phone, [metric]) == {metric: expected["totals"]["revenue"]}

    validator = Path(os.environ["OSSIE_CHECKOUT"]) / "validation" / "validate.py"
    checked = subprocess.run(
        _ossie_command("--with", VALIDATOR_PACKAGES, "python", str(validator), str(model)),
        text=True,
        capture_output=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
