# Priors: how likely is it that treatment is better?

A p-value does not answer that. A prior does: say, before the data, which effects are likely, and read what to believe after it.

```python
prior = incr.bayes.Normal(0, 0.05)  # nearly all changes stay within 10%, two in three within 5%
result = incr.analyze(
    df,
    arm="variant",
    control="control",
    metrics=[
        incr.mean("revenue", better="higher", prior=prior),
    ],
)
row = result.row(metric="revenue")
print(f"lift {row.lift:.3f}, believed {row.posterior:.3f}, chance better {row.chance_better:.4f}")
incr.bayes.posterior(result, metric="revenue")
incr.bayes.posterior(result, metric="revenue").above(0.02)  # the chance of more than +2%
```
```text
lift 0.056, believed 0.051, chance better 0.9998
Posterior(lift: median 0.05138, 95% between 0.02301 and 0.07976, chance better 1.000)
0.9849063966347232
```

The test, its interval and the decision do not change. The prior pulls the estimate toward what is usual, more so when the data are thin.

| Column, in full detail | Means |
|---|---|
| `posterior`, `posterior_lower`, `posterior_upper` | the median effect after the data, and the interval around it |
| `chance_higher` | the chance that the effect is above zero |
| `chance_better`, `expected_loss` | the chance that it is on the good side; what shipping costs on average, counting a gain as 0. Both need `better=` |
| `posterior_reason` | why one of them is missing |

| Prior | For |
|---|---|
| `incr.bayes.Normal(0, 0.05)` | ordinary changes |
| `incr.bayes.StudentT(df=4, scale=0.05)` | mostly ordinary, now and then a large one |
| `incr.bayes.Mixture([0.8, 0.2], [0, 0], [0.01, 0.10])` | many small ones, a few large ones |

A prior is on the lift. `on="diff"` puts it in the metric's units, which also serves a metric whose average can be zero or below.

**Where the 0.05 comes from: your past experiments.**

- From memory: `sd` is half of the distance that nearly all true effects stay within. "Hardly ever more than 2% either way" is `Normal(0, 0.01)`, not 0.02.
- From a table of past results on this metric: their lifts vary more than the true effects do, because each also holds its own noise. Take the noise out: `sd = (past["lift"].var() - (past["log_lift_se"] ** 2).mean()) ** 0.5`, both columns from `to_frame(detail="full")`. If the difference is not above zero, noise explains all you saw; then use half of the smallest lift you believe in. Count the experiments nobody wrote up, too, or the prior is too wide.

**It is only as good as the prior.** One made to fit the result proves nothing. And it takes the noise as known, so with few users it is too sure of itself: where nothing had changed, and the prior said next to nothing, a 95% interval missed 12.5% of the time with 3 users per arm, 6.6% with 10 and 5.4% with 30. Below 30 a note says so.
