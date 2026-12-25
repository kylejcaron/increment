"""Calendar metric trends over the example definitions, no experiment."""

import datetime as dt
import runpy
from pathlib import Path

import ibis

from increment.estimators import MetricTrends

EXAMPLES = Path(__file__).resolve().parents[4] / "examples"

con = ibis.duckdb.connect()
runpy.run_path(str(EXAMPLES / "_seed.py"))["seed_event_log"](con, with_pre_period=True)
trends = MetricTrends.from_definitions(str(EXAMPLES / "definitions") + "/", con)
for name in ("purchase_rate", "revenue_per_session", "avg_session_duration"):
    trend = trends.metric(name, grain="week", start=dt.date(2024, 1, 1), end=dt.date(2024, 3, 1))
    print(name, trend.to_frame().shape)
