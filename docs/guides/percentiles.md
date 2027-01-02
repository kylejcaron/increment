# Percentiles

`incr.quantile` compares a quantile of the arms, such as the slowest 10% of page loads.

```python
loads = df.select(
    "variant", latency_ms=pl.Series(rng.lognormal(5.5, 0.6, n)) * (1 - 0.06 * treated)
)
incr.analyze(
    loads,
    arm="variant",
    control="control",
    metrics=[incr.quantile("latency_ms", 0.9, better="lower")],
)
```
```text
metric      arm        control   treatment  effect   effect_lower  effect_upper  p_value   finding
latency_ms  treatment  525.4805  497.1171   -0.0540  -0.0789       -0.0284       3.68e-05  better
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

`control` and `treatment` are the arms' own quantiles. The row is one value per user: reduce several page loads of a user to one number first, or the interval is too narrow.

**What to know**

- **It needs enough users in the tail.** At `alpha=0.05` the 0.9 quantile needs 36 per arm, and 29 as a guardrail. With fewer the row reads `too_few_for_quantile`, and `least_units` in full detail says how many would do.
- **Values that many users share make the interval wider,** as with counts: the median of rounds played, where hundreds of players share each number. The percentile can then only jump from one number to the next. The note `tied_values` says how many times as wide as usual the interval is; for one mobile game it was 2.5 times, and a median 6% lower was no finding. Compare the mean, or a share such as `incr.conversion("over_50_rounds")`, as well.
- **With arms of very different size, read a change as one two-sided test, not as two one-sided ones.** At the 0.95 quantile and arms of 500 and 4,500, false alarms came to 5.1% in all, but 3.6% on one side and 1.6% on the other (20,000 simulated experiments).
- **From a warehouse it fetches a row per user** ([how much that is](warehouse.md)).
- It has no covariate, no `by=`, no `trend=` and no looks: read it once, at the end.

To plan one, read a baseline from past users: `incr.Baseline.from_data(loads, incr.quantile("latency_ms", 0.9))`.

## As a guardrail

The slowest 5% of page loads must not get more than 5% slower:

```python
p95 = incr.quantile("latency_ms", 0.95, role="guardrail", better="lower", margin_lift=0.05)
incr.analyze(loads, arm="variant", control="control", metrics=[p95])
```
```text
metric      arm        control   treatment  effect   effect_lower  effect_upper  p_value   finding
latency_ms  treatment  644.0090  607.9778   -0.0559  -0.0843       -0.0267       1.16e-09  no_worse
effects are lifts, relative to control; 90% intervals
decision: not_evaluated (allocation_not_declared; primary_unavailable)
allocation_not_declared: the design does not say which shares were planned
primary_unavailable: no primary is declared, or a primary's row has no test
```

It reads `no_worse` when the whole interval lies below +5%, `worse` when it lies above, and `inconclusive` otherwise. The interval is at 90%, so that each end is a test at `alpha=0.05`. The margin is a share of the percentile: "at most 30 ms slower" at a p95 of 644 ms is `margin_lift=30 / 644`. A percentile that must not fall takes `better="higher"`. To size it so that it passes when nothing changes, give `incr.sample_size` a baseline from past users and `incr.Spec(metrics=[p95])`.

**Values that many users share, such as whole milliseconds, can mislead the plan.** Below a few thousand users an arm it can ask for too few, so take more than it says. For very many users on each number it asks for more than needed, or refuses to size a guard that would pass with enough users.

Where the truth is exactly at the margin, a verdict should be wrong in 5% of experiments. In 10,000 simulated experiments each, a guard with 2,500 users an arm passed in 4.5%; with 49,500 in control and 500 treated it passed in 6.3%; with 500 in control and 4,500 treated it read `worse` in 6.1%. For `better="higher"` the last two turn round. Where few users are treated and slower is worse, or at looks, which a percentile does not take, guard the share of users over a limit fixed beforehand with `incr.conversion`.
