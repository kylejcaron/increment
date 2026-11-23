# Adjust a quantile with frozen predictions

Use `estimate_adjusted_quantile` when you have a randomized trial, complete outcomes, and predictions made before assignment. It estimates a **difference in quantiles**: treatment p90 minus control p90, for example. It does not estimate the p90 of individual treatment effects or adjust a mean.

Register the outcome thresholds, target quantile, and assignment probabilities before looking at outcomes. Supply each unit's probability of being assigned to treatment if it varies by unit. For each unit, the model must predict the probability of an outcome at or below every threshold, separately under control and treatment. Train the model on independent units. The trial outcomes correct the frozen predictions using the assignment probabilities; the predictions need not be right for that correction to work.

## Example: an outcome with two possible values

Set `complete_support=True` only when the thresholds enumerate every possible outcome, not just every observed outcome. A binary outcome has complete support on `(0, 1)`.

```python
from datetime import UTC, datetime, timedelta

from increment.estimators import (
    ArmCDFPrediction,
    FrozenPrediction,
    PredictionProvenance,
    QuantileAdjustmentPlan,
    QuantileUnit,
    estimate_adjusted_quantile,
)

assigned = datetime(2026, 1, 5, tzinfo=UTC)
before = assigned - timedelta(days=1)
model = PredictionProvenance("cdf-v1", "pilot-v1", frozenset({"pilot-1"}), before, before)
plan = QuantileAdjustmentPlan((0.0, 1.0), 0.5, quantile=0.5, complete_support=True)
units = []
for i in range(800):
    treated = i >= 400
    outcome = float(treated)
    unit_id = f"trial-{i}"
    scores = ArmCDFPrediction((0.8, 1.0), (0.2, 1.0))
    prediction = FrozenPrediction(unit_id, model.bundle_id, before, before, before, scores)
    units.append(QuantileUnit(unit_id, assigned, treated, outcome, prediction))

result = estimate_adjusted_quantile(units, model=model, plan=plan)
print(result.effect)
```

<!-- output -->
```text
1.0
```

For a continuous outcome, leave `complete_support=False`. The thresholds can bracket the quantile but cannot tell you exactly where it lies between them. The point estimate is `None`; an interval endpoint is also `None` if the grid does not bound it. The result reports why a point or interval is missing. A wider or denser grid is useful when chosen in advance, not after seeing trial results.

The confidence bracket uses simultaneous finite-sample bounds at the registered thresholds. It assumes independent randomized units, known assignment probabilities bounded away from zero and one, and the stated prediction timing and training independence. The bracket can be wide, especially with few units or rare assignments. This is a standalone fixed-horizon estimator; it does not support repeated looks, missing outcomes, clustered assignment, or the `run()` readout.
