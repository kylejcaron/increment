"""Small-count conversion through the public calls: analysis and planning."""

import numpy as np
import polars as pl

import increment
from increment.estimators import Baseline
from increment.power import ArmPlanningProcedure, achieved_power

rng = np.random.default_rng(3)
n = 400
variant = np.where(np.arange(n) % 2 == 0, "control", "treatment")
converted = (rng.random(n) < np.where(variant == "treatment", 0.10, 0.06)).astype(float)
df = pl.DataFrame(
    {"user_id": [f"u{i}" for i in range(n)], "variant": variant, "converted": converted}
)
experiment, reader = increment.from_frame(
    df,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics=[increment.MetricSpec(name="converted", type="conversion")],
)
print(increment.render(increment.run(experiment, reader), "brief"))
power = achieved_power(
    300, 0.5, Baseline.from_proportion(0.10), procedure=ArmPlanningProcedure.standard("conversion")
)
print(power.power)
