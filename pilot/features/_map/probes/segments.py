"""One breakdown by segment through the public calls."""

import numpy as np
import polars as pl

import increment

rng = np.random.default_rng(21)
n = 4000
variant = np.where(rng.random(n) < 0.5, "treatment", "control")
segment = rng.choice(["us", "eu", "apac"], size=n)
revenue = 20.0 + 1.0 * (variant == "treatment") + rng.normal(0, 6, n)
df = pl.DataFrame(
    {
        "user_id": [f"u{i}" for i in range(n)],
        "variant": variant,
        "segment": segment,
        "revenue": revenue,
    }
)
experiment, reader = increment.from_frame(
    df,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics=[increment.MetricSpec(name="revenue", type="mean")],
    breakouts=["segment"],
)
view = increment.View.breakout(())
rows = increment.run(experiment.with_views(view), reader, views=(view,)).readout(view)
print(len(list(rows)))
