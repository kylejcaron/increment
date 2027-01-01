# Summaries: when you have totals, not users

If someone else computed the averages, pass them. A mean needs `n`, `mean` and `sd` (of the users, not of the average); a conversion needs `n` and `successes`.

```python
stats = pl.DataFrame(
    {
        "metric": ["revenue", "revenue", "purchased", "purchased"],
        "arm": ["control", "treatment"] * 2,
        "n": [10_084, 9_916] * 2,
        "mean": [16.24, 17.15, None, None],
        "sd": [16.8, 17.1, None, None],
        "successes": [None, None, 7051, 7082],
    }
)
summary = incr.Summary.from_stats(
    stats,
    metrics=[incr.mean("revenue"), incr.conversion("purchased")],
    enrolled={"control": 10_084, "treatment": 9_916},
)
incr.analyze(summary, control="control")
```
```text
metric     arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue    treatment  16.2400  17.1500    0.0560  0.0267        0.0862        0.000148  higher
purchased  treatment  0.6992   0.7142     0.0214  0.0033        0.0398        0.0201    higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

`enrolled` is how many users each arm was given, also those without a value: without it the arm sizes cannot be checked, and nothing can `pass`.

**A thin total costs its own row only.** An arm of nobody gives a row without numbers and the reason `no_values`; leave its `mean` and `sd` empty. A mean of one user gives `too_few_units`; leave its `sd` empty. A conversion of one user is tested. An arm of more users with an empty `sd` gives `unknown_spread`; a table of such rows alone is refused. What cannot be is refused: an `sd` below zero, more `successes` than `n`, a count that is not whole.

**Reduce once, read often.** `incr.summarize` keeps only totals, so the users can go. The one exception: with `covariate=` over clusters it keeps a row of totals for each cluster, without the cluster's name; a cluster of one user then has that user's values. It serves the overall reading and each split you name. It does not need `control=`; a summary saved without one asks for it when `incr.analyze` reads it:

```python
spec = incr.Spec(arm="variant", control="control", metrics=[incr.mean("revenue")])
summary = incr.summarize(df, spec, by=["country"])
summary.save("checkout.summary")  # no user's id is in it
incr.analyze(incr.load("checkout.summary"), spec.replace(by="country"))
```
```text
metric   segment  arm        control  effect  effect_lower  effect_upper  p_value  finding
revenue  apac     treatment  16.1243  0.0711  0.0067        0.1397        0.03     higher
revenue  eu       treatment  16.0687  0.0544  0.0009        0.1107        0.0464   higher
revenue  us       treatment  16.3869  0.0513  0.0105        0.0936        0.0132   higher
effects are lifts, relative to control; 95% intervals
```

The file keeps sums, not the plan. To hand a decision on, send the spec as well: without it a colleague reads the same rows, and `not_evaluated` in place of a verdict.

Summaries of different users add up: `monday + tuesday`. A percentile, a statistic of your own and looks need every user, and a summary refuses them. So do several covariates, except with whole clusters.

The rows of clusters make a summary large: its size grows as clusters × covariate metrics × (1 + splits). One covariate metric over a million households saved 86 MB.
