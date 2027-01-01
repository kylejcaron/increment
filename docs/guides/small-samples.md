# Small samples: how far to trust the numbers

The intervals rest on averages being close to normal. That is safe with thousands of users. These are the places where it was measured to be less so; coverage is the share of 95% intervals that hold the truth.

| Case | Measured | Do |
|---|---|---|
| A skewed mean, 300 users against 60 | coverage 92% | equal arms; a [cap](caps.md); more users |
| The same skew by segment, ten segments of 900 against 100 users | some segment is reported in 34 to 41% of experiments without an effect, not 10% | equal arms; a cap; see [segments](segments.md) |
| A ratio whose denominator is zero for 30% of users, 400 per arm | 93 to 94% | read an interval that barely clears zero as inconclusive |
| The same with half zeros and far more skewed values, 60 per arm | about half the rows show no interval (`weak_denominator`); those that show one hold the truth less often than promised | more users; the row shows no interval where the denominator is too close to zero |
| A funnel step at a strict level or by segment | an interval that held is withheld: now and then at a strict level with fewer than 20 users an arm, and in most steps once those are split into five segments | more users, or fewer segments |
| A switchback in four stores of one cycle | no interval: too few schedules | the row's note says [how many cycles](switchbacks.md) |
| Few conversions, tested both ways | at least 95% | nothing: small counts are tested exactly |
| Few conversions, a guardrail or a primary tested one way | at least 90%, which is what its `confidence` reads | nothing: the row shows both ends, each of which fails in at most 5%; a row on the lift shows one end at 95% when nobody in control converts, and one end at the level it was selected at when it was selected among several |

A note under the result names the clusters, and the ratio when its denominator is known too roughly. At 30% zeros and 400 users an arm no note need appear.

**The exact test keeps its promise at every rate and size.** It is used below about 2,100 conversions per arm (more for a stricter `alpha`), for a lift, a difference and a margin alike. A true null is rejected in at most 5% of experiments, and a bad change passes the margin in at most 5%, however few convert. The interval of a primary or a guardrail holds the truth at least as often as its `confidence` reads: 95% for a test both ways, 90% for a guardrail or a test of one side. It costs little: 300 against 336 conversions of 2,500 each read 0.127, as with the large-sample test of `incr.mean` on the same column; 3 against 12 of 400 read 0.019, where Fisher's exact test gives 0.034. A rise from 10% to 14% is found in 79% of experiments of 1,000 per arm. For the same power, ordinary experiments need 4 to 7% fewer users than with Fisher's test, and 10 to 36% fewer than with the exact test of 0.1. [Sizing](planning.md) uses the same test.

Four things about the exact test can surprise:

- **Another `alpha` can take a finding away, also a looser one.** 12 against 22 of 60 is a finding at 0.05 and none at 0.06, because each level has its own best interval. Choose `alpha` before you look, and keep it.
- **A `p_value` that equals `alpha`, with `inconclusive`:** 13 against 22 of 40 reads 0.050. The p-value by itself would be 0.048, but the interval of the lift still holds zero. A finding needs both, so the larger number is shown.
- **A `p_value` of 2e-09 or less says "at most".** The exact test itself tells none below 2e-09, or 1e-09 for one side. The test allows a chance of one in a billion that the true rates lie outside those it tried. Where several results are judged together (arms, primaries, segments), large counts are tested exactly as well, so a p-value of 1e-107 then shows as 2e-09. With some hundred thousand conversions a smaller limit is shown, such as 8e-20, from which on the test for large counts is known to hold. A line under the result says so. It is the same finding.
- **The lift can leave out zero where the difference just holds it,** at the one count where the two begin to differ, and only at some sizes. At 30 users an arm, 0 against 4 reads at least +9.0%, `higher`, while its difference in `to_frame(detail="full")` reads -0.2 to 30.8 points. The row is decided on the scale it names.

**Nobody in control converts,** as with a button that only the treatment has. Then there is no estimate of the lift, only a lower end. The row is tested on the lift, the scale it shows: 0 against 9 of 200 reads at least +182% (lower end), p = 0.002, `higher`. Its difference, 2.0 to 8.4 points, is in `to_frame(detail="full")`.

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
metric   arm        control  treatment  effect   effect_lower  effect_upper  p_value  finding
revenue  treatment  16.8324  16.5517    -0.0167  -0.0508       0.0180        0.318    inconclusive
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
note: revenue treatment: with 30 clusters in both arms, intervals can be too narrow
```

With fewer than 40 clusters a note says that intervals can be too narrow. At a stricter level 25 clusters in each arm, 50 in each comparison and so above the note's limit, came close: with two treatment arms, two primaries and clusters of unequal size, some primary was found in 5.2% of experiments without an effect, where 5% is allowed, and no note says so. Without `cluster=`, a thousand customers of ten stores count as a thousand answers, and chance differences between stores look like effects. No note can tell: the data does not show how users were assigned. In a mailing experiment on whole households the p-value went from 8e-127 to 5e-230 without it.
