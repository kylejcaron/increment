# Not randomized: people chose for themselves

Then a difference may be the treatment, or the kind of people who choose it. Increment can take out the differences you name. It cannot know of the others.

<details>
<summary>The example: <code>members</code>. Long-standing users opt in more often, and spend more anyway; opting in adds 5%</summary>

```python
rng = np.random.default_rng(7)
tenure_days = rng.gamma(4, 90, 4000)
plan = rng.integers(0, 3, 4000)
opted_in = rng.random(4000) < 1 / (1 + np.exp(1.2 - 0.004 * (tenure_days - 360) - 0.5 * (plan - 1)))
members = pl.DataFrame(
    {
        "user_id": np.arange(4000),
        "variant": np.where(opted_in, "opted_in", "control"),
        "tenure_days": tenure_days,
        "plan": np.array(["free", "pro", "team"])[plan],
        "revenue": (20 + 0.02 * tenure_days + 4 * plan) * np.where(opted_in, 1.05, 1)
        + rng.normal(0, 4, 4000),
        "renewed": rng.random(4000) < 0.2 + 0.1 * opted_in + 0.05 * plan,
    }
)
```

</details>

```python
result = incr.analyze(
    members,
    arm="variant",
    control="control",
    unit="user_id",
    metrics=[incr.mean("revenue"), incr.conversion("renewed")],
    design=incr.Observational(adjust=["tenure_days", "plan"]),
)
result
```
```text
metric   arm       control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue  opted_in  31.0931  32.8688    0.0571  0.0453        0.0689        1.32e-21  higher
renewed  opted_in  0.2381   0.3444     0.4465  0.2771        0.6287        5.43e-08  higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated, as no metric has a role; role='primary' and role='guardrail' with a margin give a verdict
note: this is not an experiment: units chose their arm, and a difference is the arm's effect only if 'tenure_days', 'plan' explain every reason for the choice that also moves the outcome
note: opted_in: its weights are worth 689 of its 993 units: some count for many, and intervals can be too narrow
```

`control` and `treatment` are the averages after the adjustment, close to the true 5% apart. The plain ones, `unadjusted_control` and `unadjusted_treatment` in full detail, lie 19% apart. Name every column that explains both the choice and the outcome, all known before the choice. No such result ever reads `pass`.

**What if there is a cause nobody measured?**

```python
incr.observational.sensitivity(result)
```
```text
metric   arm       lift    strength  nearest  strength_nearest
renewed  opted_in  0.4465  1.6964    0.2771   1.5135
renewed, opted_in: behind the lift of 44.6% there could be no effect, if a cause nobody measured made both choosing 'opted_in' and the outcome 1.70 times as likely; a weaker cause is not enough. From 1.51 times on, the interval could hold no effect
revenue: no conversion, so no bound; analyze again without the strongest column of adjust=, and see how far its lift moves
```

A cause like that need not exist: the answer says how strong it would have to be. It is given for conversions only.

**And for an average, such as revenue?** Leave the strongest column out, and see how far the effect moves:

```python
fewer = incr.analyze(
    members,
    arm="variant",
    control="control",
    unit="user_id",
    metrics=[incr.mean("revenue")],
    design=incr.Observational(adjust=["plan"]),
)
print(
    f"{fewer.row().lift:.1%} without tenure_days, {result.row(metric='revenue').lift:.1%} with it"
)
```
```text
14.8% without tenure_days, 5.7% with it
```

Tenure alone accounts for 9 points. So a cause nobody measured could explain all of the 5.7% if it mattered as much as tenure, beyond the columns you have. If every cause you can think of is far weaker, the effect stands better. This is a yardstick, not a bound.

**How far to trust the interval.** Where the choice depends clearly on the columns, the default method's intervals are a little too narrow below a few thousand people: they hold 92% of the time at 200 people and 93% at 1,000, instead of 95%. `method="aipw"` holds 95% at 200. Notes say when the weights are worth few people, when the models learned from few, and when there are few clusters.

| Option | Values | Default |
|---|---|---|
| `adjust` | the columns; text is a category | required, except with `"unadjusted"` |
| `method` | `"iptw"` weights people by how likely their choice was; `"aipw"` also models the outcome, and is right if either model is; `"dml"` answers mostly for the undecided; `"unadjusted"` shows the raw difference | `"iptw"` |
| `min_overlap`, `trim` | the smallest chance of either choice; below it the call is refused, or with `trim=True` those people are left out and the answer is about the rest | `0.01`, `False` |
| `max_imbalance` | refuse if a column still differs by more, in standard deviations | noted above 0.1 |
| `missing` | an empty column: `"refuse"`, `"indicator"`, `"pattern"`, `"skip"`, `"model"` | `"refuse"` |
| `propensity`, `outcome`, `folds` | your own models, with `fit` and `predict`; the parts used to keep them honest | logistic, linear, 5 |
| `cluster` | the column of people who are not independent | |
