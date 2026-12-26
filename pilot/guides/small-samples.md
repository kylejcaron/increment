# Small samples: how far to trust the numbers

The intervals rest on averages being close to normal. That is safe with thousands of users. These are the places where it was measured to be less so; coverage is the share of 95% intervals that hold the truth.

| Case | Measured | Do |
|---|---|---|
| A skewed mean, 300 users against 60 | coverage 92% | equal arms; a [cap](caps.md); more users |
| The same skew by segment, ten segments of 900 against 100 users | some segment is reported in 34 to 41% of experiments without an effect, not 10% | equal arms; a cap; see [segments](segments.md) |
| A ratio whose denominator is zero for 30% of users, 400 per arm | 93 to 94% | read an interval that barely clears zero as inconclusive |
| The same with half zeros, 60 per arm | 76% | compare the numerator with `incr.mean` instead |
| A switchback in four stores | 87% | more stores, or [a coin per window](switchbacks.md) |
| A guardrail with `margin_diff` on few conversions | lets a bad change pass 5.4 to 5.8% of the time instead of 5% | a wider safety margin, or more users |
| Few conversions otherwise | at least 95% | nothing: small counts are tested exactly |

A note under the result names the ratio's and the clusters' cases when they occur.

**The exact test is careful, and that costs power.** It is used below about 2,100 conversions per arm (more for a stricter `alpha`), and its p-values are larger than those of common tests: 300 against 336 conversions of 2,500 each read 0.165, where the large-sample test of `incr.mean` on the same column reads 0.127. With few conversions the gap is wider: 3 against 12 of 400 read 0.183, and Fisher's exact test, which fixes the total of conversions, gives 0.034. It finds a rise from 10% to 14% in 69% of experiments of 1,000 per arm; common tests find it in 76 to 78%. [Sizing](planning.md) takes this into account.

**Nobody in control converts,** as with a button that only the treatment has. Then there is no lift. The row shows the difference without an interval, because its p-value comes from the exact test of the lift, and an interval of the difference comes from another test that can disagree with it. With `margin_diff=` the difference itself is tested, and has both.

**Clusters.** When whole stores or teams were assigned, the store is what is independent, not its customers:

```python
shops = df.with_columns(
    shop=pl.col("user_id") % 30,
    variant=pl.when(pl.col("user_id") % 30 < 15)
    .then(pl.lit("control"))
    .otherwise(pl.lit("treatment")),
)
incr.analyze(
    shops,
    arm="variant",
    control="control",
    metrics=[incr.mean("revenue")],
    design=incr.Randomized(cluster="shop"),
)
```
```text
metric   arm        control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value  finding       reason
revenue  treatment  16.8324  16.5517    -0.0167  -0.0508       0.0180        lift   0.95        0.318    inconclusive  null
note: revenue treatment: with 30 clusters in both arms, intervals can be too narrow
```

With fewer than 40 clusters a note says that intervals can be too narrow. A stricter level needs more of them: with two treatment arms, two primaries and 25 unequal clusters in each arm, some primary was found in 6.1% of experiments without an effect, not 5%, and no note says so. Without `cluster=`, a thousand customers of ten stores count as a thousand answers, and chance differences between stores look like effects.
