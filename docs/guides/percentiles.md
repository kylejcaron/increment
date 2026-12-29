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

- **It needs enough users in the tail.** At `alpha=0.05` the 0.9 quantile needs 36 per arm. With fewer the row reads `too_few_for_quantile`, and `least_units` in full detail says how many would do.
- **Values that many users share make the interval wider,** as with counts: the median of rounds played, where hundreds of players share each number. The percentile can then only jump from one number to the next. The note `tied_values` says how many times as wide as usual the interval is; for one mobile game it was 2.5 times, and a median 6% lower was no finding. Compare the mean, or a share such as `incr.conversion("over_50_rounds")`, as well.
- **With arms of very different size, read it as one two-sided test, not as two one-sided ones.** At the 0.95 quantile and arms of 500 and 4,500, false alarms came to 5.1% in all, but 3.6% on one side and 1.6% on the other (20,000 simulated experiments).
- **It cannot be a guardrail.** Count the users over a limit instead: `incr.conversion("too_slow", role="guardrail", better="lower", margin_diff=0.01)`.
- **From a warehouse it fetches a row per user** ([how much that is](warehouse.md)).
- It has no covariate, no `by=`, no `trend=` and no looks: read it once, at the end.

To plan one, read a baseline from past users: `incr.Baseline.from_data(loads, incr.quantile("latency_ms", 0.9))`.
