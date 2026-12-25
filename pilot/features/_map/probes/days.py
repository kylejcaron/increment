"""Unit-panel frame: daily values, daily lift and as-of lift."""

import numpy as np
import pandas as pd

import increment

rng = np.random.default_rng(5)
units, days = 600, 10
frames = []
for d in range(days):
    frames.append(
        pd.DataFrame(
            {
                "user_id": [f"u{i}" for i in range(units)],
                "variant": np.where(np.arange(units) % 2 == 0, "control", "treatment"),
                "day": str(pd.Timestamp("2026-02-01") + pd.Timedelta(days=d))[:10],
                "revenue": rng.gamma(2.0, 5.0, units),
            }
        )
    )
panel = pd.concat(frames, ignore_index=True).assign(exposure_date="2026-02-01")
experiment, reader = increment.from_frame(
    panel,
    shape="panel",
    unit="user_id",
    group="variant",
    date="day",
    control="control",
    metrics={"revenue": "mean"},
    exposure_date="exposure_date",
)
for view in (increment.View.daily(values=True), increment.View.daily(), increment.View.asof()):
    try:
        out = increment.run(experiment.with_views(view), reader, views=(view,)).readout(view)
        print(type(out).__name__, len(list(out)))
    except Exception as exc:
        print("view failed:", type(exc).__name__, str(exc)[:200])
