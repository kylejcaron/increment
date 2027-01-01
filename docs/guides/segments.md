# Segments: does the effect differ, and where does it pay?

One segment significant and another not is no difference between them. Ask for the difference.

<details>
<summary>The example: <code>visits</code>. The effect is +10% in the us, +2% in the eu, -1% in apac</summary>

```python
rng = np.random.default_rng(21)
visits = pl.DataFrame(
    {
        "variant": np.where(rng.random(4000) < 0.5, "treatment", "control"),
        "country": rng.choice(["us", "eu", "apac"], 4000),
    }
)
lift = visits["country"].replace_strict({"us": 0.10, "eu": 0.02, "apac": -0.01}) * (
    visits["variant"] == "treatment"
)
visits = visits.with_columns(revenue=20 * (1 + lift) + rng.normal(0, 6, 4000))
```

</details>

```python
by_country = incr.analyze(
    visits,
    arm="variant",
    control="control",
    by="country",
    metrics=[incr.mean("revenue", better="higher")],
)
incr.heterogeneity.test(by_country)
```
```text
revenue, treatment: the effect differs between segments (p = 2.25e-06 on lift and 1.37e-06 on diff)

metric   arm        scale  segments  finding  p_value   spread  pooled  pooled_lower  pooled_upper
revenue  treatment  lift   3         differs  2.25e-06  0.0566  0.0375  -0.1021       0.1989
revenue  treatment  diff   3         differs  1.37e-06  1.1685  0.7654  -2.2501       3.7810

metric   arm        segment  scale  effect   effect_lower  effect_upper  confidence  shrunk   shrunk_lower  shrunk_upper
revenue  treatment  apac     lift   -0.0087  -0.0425       0.0264        0.95        -0.0059  -0.0397       0.0290
revenue  treatment  eu       lift   0.0162   -0.0149       0.0483        0.95        0.0173   -0.0134       0.0489
revenue  treatment  us       lift   0.1075   0.0718        0.1444        0.9667      0.1041   0.0709        0.1383
revenue  treatment  apac     diff   -0.1716  -0.8559       0.5128        0.95        -0.1204  -0.8017       0.5610
revenue  treatment  eu       diff   0.3231   -0.3016       0.9477        0.95        0.3437   -0.2727       0.9601
revenue  treatment  us       diff   2.1342   1.4478        2.8207        0.9667      2.0694   1.4299        2.7089

note: the intervals of effect hold at `confidence`, as analysed, and those of shrunk at 0.95: do not compare their widths
```

The first line is the answer. `shrunk` draws noisy segments toward the others, because the largest of many estimates is large partly by luck.

```python
incr.heterogeneity.contrast(by_country, "us", "eu")  # two segments chosen beforehand
incr.heterogeneity.rollout(by_country, cost_diff=0.60)  # it costs 60 cents a user
```
```text
revenue, treatment: the effect is higher in us than in eu, lift 0.0898 (0.0436 to 0.138, confidence 0.95)
revenue, treatment, cost 0.6 per unit (3.02% of control): gains in us (chance 99%)

metric   arm        scale  verdict  cost    segments  chosen  value   value_uncorrected  selection_bias
revenue  treatment  diff   gains    0.6000  3         1       1.4231  1.5342             0.1112

metric   arm        segment  scale  effect   chosen  chance
revenue  treatment  apac     diff   -0.1716  False   0.0189
revenue  treatment  eu       diff   0.3231   False   0.2076
revenue  treatment  us       diff   2.1342   True    1.0000
```

**What to know**

- **Act on `gains`, not on `expected_gain`.** `gains` means that a segment gains more than it costs with a chance of at least 95%; with no effect anywhere it was still the verdict in 4 to 9 of 100 experiments. `expected_gain` is no evidence: in such experiments it is the verdict about half of the time.
- **Few segments hide a real difference.** Not found is not absent; `incr.heterogeneity.test_power([0.017, 0.016, 0.017], spread=0.05)` gives the chance of finding a spread, from the errors (`log_lift_se`) you expect. It takes errors as known, so below about 50 units an arm it promises too much: with five segments it promises 80%, and the test finds 77% at 20 units an arm and 65% at 5.
- **Small or skewed segments raise false alarms.** With ten segments of 180 against 20 users and revenue less skewed than in the table below, `test` claimed a difference in 14% of experiments that had none, on the lift (6% on the difference). With values close to normal, `test` claims a difference that is not there in about 5% of experiments, even at 5 users an arm: it allows for errors measured on few units, as `contrast` does.
- **A shrunk interval is slightly narrow:** 93% held the truth with twelve segments, not 95%.
- **Shrinking assumes that effects typically vary by 30% of control's average.** `prior_spread=` changes that share; where the average is near zero, as for a profit, give it in the metric's units: `prior_spread={"diff": 5.0}`.
- Estimates from elsewhere work too: pass a table with `segment`, `lift` and `log_lift_se`, or `diff` and `diff_se`. `log_lift_se` is the error of `log(1 + lift)`; from the error of the lift itself it is `se / (1 + lift)`. With a column `experiment` in place of `segment`, the rows are experiments and `test` says so. Give each segment's degrees of freedom as `diff_df` and `log_lift_df` where you have them. Without them the errors are taken as known, which finds differences too often in segments of few units. `min(n_control, n_treatment) - 1` is a safe value when nothing better is known.

To plan for a difference of 10% between two segments, size a pair: `incr.sample_size(incr.heterogeneity.Pair(incr.Baseline.mean(20, 6), shares={"us": 0.4, "eu": 0.3}), lift=0.10)`.

## Rows by segment

What to know of `incr.analyze(..., by=)` itself:

- **Split by what was known before the experiment.** If treatment can move users between segments, as it does when it raises buying and `by=` is "buyer or not", a segment's arms hold unlike users. In 300 experiments where revenue had no effect at all, at least one of the two segments was reported in 95%. A note says so when the arms' shares differ between the segments by more than chance explains (p below 0.001).
- **Give it a column of a few groups.** Each value is a segment of its own, so last year's spending in cents makes thousands of segments that hold one user each and have no numbers. Cut such a column into ranges first: `spent=pl.when(pl.col("pre_revenue") > 50).then(pl.lit("over 50")).otherwise(pl.lit("up to 50"))`. The note `many_segments` comes when there are over 100 and most have no numbers.
- **Metrics with a `role=` and metrics without one are selected apart.** With one of each, some segment is reported in 16% of experiments without any effect; with two of one kind, in 9%.
- **Whole clusters may span segments.** A cluster then counts in each segment where it has units. Such segments are not independent, so `incr.heterogeneity` compares them only when no cluster is in two, and on differences. A segment with fewer than two clusters in an arm has no estimate; a note names those with fewer than 40 in both arms.
- **Skewed values break the 10%, most of all in arms of unequal size.** The table shows ten segments without any effect: how often at least one is reported, which should be 10% of the time.

| Users per segment, control and treatment | Close to normal | Skewed, like revenue | Zero for 90% |
|---|---|---|---|
| 100 and 100 | 9% | 19% | 4% |
| 2,000 and 2,000 | 10% | 11% | 14% |
| 180 and 20 | 10% | 50% | 79% |
| 900 and 100 | 10% | 34% | 41% |
| 4,500 and 500 | 10% | 22% | 16% |

A note names the metric when skewed values meet unequal arms. It does not come for equal arms, nor for a mean from a saved summary or a warehouse, which hold only sums. What helps: equal arms, more users, and a [cap](caps.md) taken from earlier data, which brings the 34% down to 21%.
