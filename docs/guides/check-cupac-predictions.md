# Check external predictions before CUPED

CUPAC uses a prediction as the input to [CUPED](cuped.md). Use a model trained on separate units, not on outcomes from the experiment you want to analyze. Increment checks your recorded inputs and attaches each prediction to its assigned unit. It does not train the model or verify facts that were not recorded.

## Attach predictions to the analysis frame

Keep the model, preprocessing and missing-feature rules fixed in one versioned bundle before assignment. Record the training units, the feature measurement and availability times, and when each score was computed. Measurement time alone is not enough: a feature published after assignment cannot be used. You may compute scores later if the historical features were already available and cannot have changed, and you use the same frozen bundle.

```python
from datetime import UTC, datetime, timedelta

import polars as pl
from increment import Method, MetricSpec, from_frame, run
from increment.estimators import FrozenPrediction, PredictionProvenance, admit_predictions

assigned = datetime(2025, 1, 10, tzinfo=UTC)
prior_day = assigned - timedelta(days=1)
units = [f"u{i}" for i in range(8)]
frame = pl.DataFrame(
    {
        "user": units,
        "assigned_at": [assigned] * 8,
        "arm": ["control"] * 4 + ["treatment"] * 4,
        "revenue": [12.0, 17.0, 25.0, 30.0, 18.0, 25.0, 37.0, 40.0],
    }
)
model = PredictionProvenance(
    bundle_id="revenue-model-v1",
    training_data_id="december-training-v1",
    training_unit_ids=frozenset({"historical-1", "historical-2"}),
    trained_through=assigned - timedelta(days=3),
    frozen_at=assigned - timedelta(days=2),
)
# Example scores from the external bundle, not fitted on these outcomes.
scores = [2.0, 5.0, 6.0, 8.0, 3.0, 4.0, 7.0, 10.0]
predictions = [
    FrozenPrediction(unit, model.bundle_id, prior_day, prior_day, prior_day, score)
    for unit, score in zip(units, scores, strict=True)
]
checked = admit_predictions(frame, predictions, model=model, unit="user", assigned_at="assigned_at")
experiment, reader = from_frame(
    checked,
    shape="summary",
    unit="user",
    group="arm",
    control="control",
    metrics=[
        MetricSpec(
            name="revenue",
            type="mean",
            decision_method=Method.cuped(covariates="predicted_outcome"),
        )
    ],
)
with reader:
    result = run(experiment, reader).readout()[0]
print(result.abs_diff)
```

Use the returned frame directly. You do not need a second join. The score is available to native CUPED, but adding the column alone does not select CUPED. Keep unit IDs consistent with training and scoring records; use nonempty strings and timezone-aware times. A missing prediction, overlapping training unit or late feature is an error, not a reason to drop or fill outcomes.

This workflow covers fixed-horizon mean and ratio analysis on a unit-summary frame where native CUPED supports the declared design. It does not make CUPED available to sequential or clustered analysis, or add a warehouse scoring adapter. A valid score can help precision, but only the observed interval shows what happened in a particular experiment.
