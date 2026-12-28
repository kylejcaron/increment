"""Subprocess for the Increment side of the shop comparison."""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import ibis
import increment as incr
import yaml

from increment_metrics import imported_files

_METRICS = (
    "average_order_value",
    "web_revenue_per_order",
    "revenue_per_customer",
    "purchase_conversion",
)
# The last four are the parts of the two ratios when they are imported from Ossie.
_MEASURES = (
    "revenue",
    "web_revenue",
    "order_count",
    "average_order_value_numerator",
    "average_order_value_denominator",
    "web_revenue_per_order_numerator",
    "web_revenue_per_order_denominator",
)


def _definitions(day):
    """What Increment adds to the shared metrics: the events, the arms and the experiment."""
    return {
        "metric_definitions": {
            "file": "shop.metrics.yaml",
            "use": list(_METRICS),
            "sources": {"orders": "orders"},
            "measures": dict.fromkeys(_MEASURES, "ordered"),
            "metrics": {
                name: {"entity": "customer", "window_days": 1, "preferred_direction": "increase"}
                for name in _METRICS
            },
        },
        "fact_sources": [
            {
                "name": "orders",
                "sql": "SELECT *, 'ordered' AS event FROM orders",
                "timestamp_column": "placed_at",
                "entities": ["customer_id"],
                "facts": [{"name": "ordered", "column": "gross_amount"}],
                "properties": [{"name": "channel", "column": "channel", "dtype": "string"}],
            }
        ],
        "exposures": [
            {"name": "assignment", "sql": "SELECT unit_id, ts, group_id FROM assignments"}
        ],
        "experiments": [
            {
                "name": "shop",
                "exposure": "assignment",
                "unit": "customer_id",
                "start": day,
                "end": day,
                "observation_end": day,
                "control_group": "control",
                "plan": {"primary": _METRICS[0], "secondaries": list(_METRICS[1:])},
            }
        ],
    }


def run(fixture, database, scenario):
    """Load the shop into the database and return each customer's value of each metric."""
    expected = json.loads((fixture / "expected.json").read_text())
    start = datetime.fromisoformat(expected["scope"]["start"])
    con = ibis.duckdb.connect(str(database))
    try:
        con.raw_sql((fixture / "data.sql").read_text())
        if scenario == "anchor":
            con.raw_sql(expected["scenarios"]["at_anchor"]["sql"])
        con.raw_sql(
            f"""CREATE TABLE assignments AS SELECT customer_id AS unit_id,
            CASE customer_id WHEN 'B' THEN 'treatment' ELSE 'control' END AS group_id,
            TIMESTAMP '{start}' AS ts FROM customers"""
        )
        with TemporaryDirectory() as folder:
            metrics = fixture / "metrics.yaml"
            shutil.copyfile(metrics, Path(folder, "shop.metrics.yaml"))
            for imported in imported_files(metrics):
                shutil.copyfile(imported, Path(folder, imported.name))
            day = start.date().isoformat()
            Path(folder, "experiment.yaml").write_text(yaml.safe_dump(_definitions(day)))
            data = incr.warehouse.load(folder, con).exposures("shop", observed_through=day)
            units = data.units().to_pyarrow().to_pylist()
        return {
            row["customer_id"]: {name: row[name] for name in row if name.startswith(_METRICS)}
            for row in units
        }
    finally:
        con.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("scenario", choices=("matched", "anchor"))
    args = parser.parse_args()
    print(json.dumps(run(args.fixture, args.database, args.scenario)))
