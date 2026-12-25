"""Capped means: a fixed cap and a pooled percentile cap."""

import numpy as np
import polars as pl

import increment

rng = np.random.default_rng(11)
n = 3000
variant = np.where(np.arange(n) % 2 == 0, "control", "treatment")
revenue = rng.lognormal(2.0, 1.2, n) * np.where(variant == "treatment", 1.05, 1.0)
df = pl.DataFrame({"user_id": [f"u{i}" for i in range(n)], "variant": variant, "revenue": revenue})
for cap in ({"upper_value": 60.0}, {"upper_percentile": 0.99}):
    try:
        experiment, reader = increment.from_frame(
            df,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=[increment.MetricSpec(name="revenue", type="mean", winsorization=cap)],
        )
        print(increment.render(increment.run(experiment, reader), "brief"))
    except Exception as exc:
        print("cap failed:", cap, type(exc).__name__, str(exc)[:300])
