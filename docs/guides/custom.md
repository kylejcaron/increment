# A statistic of your own

Increment picks the users and applies `missing=` and `days=` or `band=`. Your function gets the values of two arms and returns what it knows.

```python
from scipy.stats import mannwhitneyu


def more_orders(treatment, control):
    """The chance that a treated user orders more than one in control."""
    if min(len(treatment), len(control)) < 2:
        return {"reason": "fewer than two users in an arm"}
    u, p = mannwhitneyu(treatment, control)
    return {"estimate": u / (len(treatment) * len(control)), "p_value": p}


incr.analyze(
    df,
    arm="variant",
    control="control",
    metrics=[
        incr.mean("orders"),
        incr.custom("orders", more_orders, name="more_orders"),
    ],
)
```
```text
metric       arm        control  treatment  effect  effect_lower  effect_upper  scale  p_value   finding   reason
orders       treatment  1.2023   1.2551     0.0440  0.0183        0.0703        lift   0.000719  higher    null
more_orders  treatment  null     null       0.5127  null          null          own    0.00116   reported  not_stated
95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
not_stated: your statistic gives no interval, or no estimate
```

Return any of `estimate`, `p_value`, `lower` and `upper` with their `confidence`, `control` and `treatment` (your statistic in each arm; empty when you leave them out), or a `reason` why there is none. With `takes="units"` the function is called once as `fn(units, control)`, with the arrays `"unit"`, `"arm"` and `"value"` of everyone, and returns such a dict for each treatment arm.

The row reads `reported`: shown as you gave it. It has no role and decides nothing, and its p-value is corrected for nothing. Your function chooses its own test: `alpha=` and `alternative=` hold for the other metrics of the call and do not reach it. Users must be independent: there is no version for whole clusters.

For the share of users above a limit you need no function: `incr.conversion` on a true/false column, such as `df.with_columns(big=pl.col("revenue") > 100)`, has a test, a role and a size.

A result that holds a function cannot be saved. Save the numbers with `result.to_frame()`, or make the call without that metric.
