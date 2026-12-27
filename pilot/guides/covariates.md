# Covariates: a sharper answer from what you knew before

A covariate is a column fixed before the experiment that predicts the metric. Taking out what it predicts leaves less noise. It never costs users, and a poor one hardly hurts. `df` is the table of [the API page](../API.md).

```python
incr.analyze(
    df,
    arm="variant",
    control="control",
    metrics=[
        incr.mean("revenue", covariate="pre_revenue"),
        incr.mean("revenue", covariate=["pre_revenue", "country"], name="revenue_2"),
    ],
)
```
```text
metric     arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding  reason
revenue    treatment  16.2405  17.1514    0.0648  0.0392        0.0910        lift   0.95        4.11e-07  higher   null
revenue_2  treatment  16.2405  17.1514    0.0648  0.0393        0.0910        lift   0.95        4.03e-07  higher   null
```

A text column is a category; a number or true/false is a number. Cast a store number to text to make it a category. A model's prediction of the metric is a covariate like any other, if the model saw only data from before.

**Before you rely on it**

- **Known before exposure.** A column the treatment can change takes part of the effect with it. A note warns when a covariate differs between the arms by more than chance explains; the usual cause is this one.
- **Decide first.** Declare one row as the primary. Picking the better of two rows afterwards is a second chance at a false alarm.
- **A category means these levels.** With `covariate="store_id"` the answer is about the stores in the table, not stores in general, and every level needs two users in each arm. Merge rare ones into `"other"`; the reason `rare_category` tells you when.
- **One extreme value** can carry the whole adjustment. With several covariates such a metric has no answer and the reason `high_leverage`; its note names the covariate. Correct the value, or limit the column yourself: any rule is fine that looks at the column alone.
- **An empty covariate** refuses the call until you say what a gap means. A category takes `"indicator"` only:

| `covariate_missing=` | The user stays, and |
|---|---|
| `"mean"` | gets the average of the others |
| `"zero"` | gets 0: right when no row means no spend |
| `"indicator"` | gets the average, and "was missing" becomes a covariate of its own: safest when gaps are common |

`"indicator"` is safe with few gaps, too. If only one or two users have a gap, or one user of a small arm, "was missing" would be about that user alone. They then keep the average, or the most common level of a category, and a note says so.

In a warehouse one number as covariate needs only totals. Several, a category or `"indicator"` [fetch a row per user](warehouse.md).

Whole clusters, `trend=`, percentiles, and `method="exact"` take no covariate.
