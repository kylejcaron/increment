# Covariates: a sharper answer from what you knew before

A covariate is a column fixed before the experiment that predicts the metric. Adjusting by one is known as CUPED. Taking out what it predicts leaves less noise. It never costs users, and a poor one hardly hurts. `df` is the table of [the API page](../api.md).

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
metric     arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue    treatment  16.2405  17.1514    0.0648  0.0392        0.0910        4.11e-07  higher
revenue_2  treatment  16.2405  17.1514    0.0648  0.0393        0.0910        4.03e-07  higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

A text column is a category; a number or true/false is a number. Cast a store number to text to make it a category. A model's prediction of the metric is a covariate like any other, if the model saw only data from before exposure. A [surrogate index](long-term.md) is not one: it is made of what users did after exposure, and adjusting for it would take the effect out. `incr.long_term` refuses a short-term column of its index as `covariate=`; `incr.mean` cannot know where a column came from.

**Before you rely on it**

- **Known before exposure.** A column the treatment can change takes part of the effect with it. A note warns when a covariate differs between the arms by more than chance explains; the usual cause is this one.
- **Decide first.** Declare one row as the primary. Picking the better of two rows afterwards is a second chance at a false alarm.
- **A category means these levels.** With `covariate="store_id"` the answer is about the stores in the table, not stores in general, and every level needs two users in each arm. Merge rare ones into `"other"`; the reason `rare_category` tells you when.
- **One extreme value** can carry the whole adjustment. With several covariates such a metric has no answer and the reason `high_leverage`; its note names the covariate. Correct the value, or limit the column yourself: any rule is fine that looks at the column alone.
- **An empty covariate** refuses the call until you say what a gap means. A category takes `"indicator"` only:

| `covariate_missing=` | The user stays, and |
|---|---|
| `"indicator"` | gets the average, and "was missing" becomes a covariate of its own: the safest |
| `"mean"` | gets the average of the others: only when gaps are as common in every arm |
| `"zero"` | gets 0: only when no row means no spend, in every arm |

**Gaps in one arm** turn a filled-in number into a false effect. In 200 simulated experiments with a true effect of 1, only treated users had gaps, big spenders most often. `"mean"` found 4.2 on average and `"zero"` 8, and no interval held the truth; `"indicator"` found 1.0, and 93% did. When one arm has more gaps than chance explains, the note `covariate_gaps_differ_by_arm` says so. A summary holds no row per user, so it takes `"mean"` or `"zero"` only.

`"indicator"` is safe with few gaps, too. If only one or two users have a gap, or one user of a small arm, "was missing" would be about that user alone. They then keep the average, or the most common level of a category, and a note says so.

In a warehouse one number as covariate needs only totals. Several, a category or `"indicator"` [fetch a row per user](warehouse.md).

`trend=`, percentiles and `method="exact"` take no covariate.

With whole clusters, each cluster's mean per user of a covariate adjusts the estimate, and the error counts how much each cluster pulls the fit. Each arm needs 3 clusters, and the two arms together need the covariate's columns plus 4. A covariate is a number. `"mean"` suits gaps that fall about equally often in every arm; the note `covariate_gaps_differ_by_arm` says when they do not. `"zero"` only when no value means zero in every arm. A store's own number goes on each of its customers' rows, and a store without a value gets the average of all users. The note cannot fire for an arm of fewer than 7 stores, even when every treated store lacks the covariate (at 6 the exact chance is 0.0022, above 0.001); with `"zero"` and 3 stores, nothing warns of a false +136%. From a warehouse it reads one row per cluster, not per user; a summary keeps those rows and gives the same numbers. At a million households a call took 2.66 s and a saved summary 86 MB. With clusters the adjustment is experimental: no coverage table is published for it yet.

```python
import polars as pl

import increment as incr

shops = pl.DataFrame(
    {
        "variant": ["control"] * 12 + ["new"] * 12,
        "store": [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 7],
        "spend": [12.0, 11.6, 8.1, 8.9, 10.2, 9.5, 8.6, 14.0, 11.2, 9.5, 10.0, 10.8]
        + [10.3, 7.9, 10.4, 13.8, 14.8, 9.5, 10.2, 9.7, 13.6, 11.6, 11.7, 9.3],
        "spend_before": [5.4, 4.6, 4.0, 4.4, 5.0, 4.9, 5.5, 7.2, 4.7, 3.3, 4.2, 5.2]
        + [3.8, 2.1, 4.8, 6.1, 5.5, 3.3, 4.4, 4.2, 7.1, 5.3, 4.1, 3.6],
    }
)
result = incr.analyze(
    shops,
    metrics=[incr.mean("spend", covariate="spend_before")],
    arm="variant",
    control="control",
    design=incr.Randomized(cluster="store"),
)
print(result)
```

```text
metric  arm  control  treatment  effect  effect_lower  effect_upper  p_value  finding
spend   new  10.3667  11.0667    0.1124  -0.0156       0.2587        0.0731   inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
note: spend new: with 8 clusters in both arms, intervals can be too narrow
```

The lift runs from -1.6% to 25.9% on 4.1 degrees of freedom, as R's `clubSandwich` gives for these stores. The table's control and treatment are plain averages: 10.37 to 11.07 is +6.8%, beside an adjusted effect of +11.2%.
