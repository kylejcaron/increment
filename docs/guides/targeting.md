# Targeting: whom should we treat?

When the effect differs between users, treat those who gain. A rule chosen and judged on the same users always looks good, so Increment fits it on one half, measures it on the other, and says whether to act on it.

<details>
<summary>The example: <code>members</code>. The treatment helps frequent visitors and annoys the rest</summary>

```python
rng = np.random.default_rng(5)
new = rng.random(8000) < 0.5
visits = rng.poisson(4, 8000)
members = pl.DataFrame(
    {
        "user_id": np.arange(8000),
        "variant": np.where(new, "treatment", "control"),
        "visits": visits,
        "plan": rng.choice(["free", "pro"], 8000),
        "revenue": 20 + 2 * visits + 1.2 * (visits - 4) * new + rng.normal(0, 8, 8000),
    }
)
spec = incr.Spec(arm="variant", control="control", unit="user_id", metrics=[incr.mean("revenue")])
```

</details>

```python
rule = incr.targeting.rule(members, spec, vary_by=["visits", "plan"], fraction=0.4)
rule
rule.predict(members.head(3))  # true: treat this user
```
```text
treat at most 40% of units: those with the highest predicted effect of 'treatment' on 'revenue'
target: those it treats gain
fitted on 4000 units, measured on 4000 others
confirmed: units ranked higher do gain more (p = 0.0002, tested at 0.05)
group      n     share   predicted  effect   effect_lower  effect_upper
treated    1460  0.3650  2.6012     3.0723   2.2085        3.9361
others     2540  0.6350  -1.9820    -1.8451  -2.4951       -1.1951
everybody  4000  1.0000  -0.3091    0.0329   -0.5538       0.6196
95% intervals
it treats 36.5% and not 40%: the next ones all have the same prediction
the treatment harms the others
a confirmed ranking looks better than it is: in a small experiment the treated can seem to gain two or three times as much above the average as they do. A new experiment on them settles it
array([ True,  True, False])
```

On average the treatment does nothing here. For the users the rule treats it is worth about 3 each, and it harms the others. They are 36.5% and not 40% because visits come in whole numbers: equal users are treated alike, and never more than the share you gave. `vary_by=` takes columns known before the experiment. `rule.save(path)` keeps the rule for new users, and `incr.load(path)` opens it.

`rule.finding` says what to do, and `predict` follows it:

| `finding` | Meaning | `rule.predict(users)` |
|---|---|---|
| `target` | the ranking holds, and those it treats are shown to gain more than `cost=` | true for those |
| `treat_nobody` | the ranking holds, and even those ranked highest lose, or gain less than the cost; or no share in your list was worth it | false for all |
| `treat_alike` | it is not shown that ranking users helps: decide by the row `everybody` | refused |
| `inconclusive` | the ranking holds, but not that those it treats gain | refused |
| `unavailable` | something is wrong with the comparison; the print says what | refused |

`rule.predict(users, unconfirmed=True)` applies the cut whatever was found.

For a running bandit, which has no finished experiment to rank, `incr.assignment.bandit_weights(..., vary_by=[...])` is the call: it cuts the units by the values of each column and gives each cut its own weights, as in [assignment](assignment.md). The rule fits one regression of the effect; the bandit cuts values.

| Question | Call |
|---|---|
| How does the effect vary? | `incr.targeting.fit(members, spec, vary_by=["visits"])`, then `.effect({"visits": 8})` for one kind of user |
| Does the ranking hold on users it never saw? | `incr.targeting.validate(members, spec, vary_by=["visits"])`: the effect in five groups, by predicted effect |
| Which share is best? | `incr.targeting.rule(members, spec, vary_by=["visits"], fraction=[0.2, 0.4, 0.6], cost=1.0)`: chosen on one half, for the gain less the cost of treating, with nobody as one more choice, and judged once on the other |

**What to know**

- **Settle a single `fraction` before you see a result.** Trying several and keeping the best is what the list is for.
- **Read the line about the others.** If they gain too, treating everybody gains more than the rule. If you can treat only some, the rule picks the right ones.
- **A confirmed ranking looks better than it is.** In a small experiment the treated can seem to gain two or three times as much above the average as they do, and a small p-value does not protect you. The intervals hold about as often as they say. A new experiment on the treated settles it.
- **Take covariates from before the experiment.** What the treatment changes, such as visits during the test, makes a ranking hold although nothing varies. A note and `unavailable` say so when the arms differ in a covariate.
- **New categories.** `predict` counts a category that nobody in the experiment had as the commonest one, and warns how many users that concerns. Many of them usually mean that a column is spelled another way. `fit(...).effect({...})` refuses such a category.
- **With few clusters the check seldom confirms.** Where the effect rises by 0.6 per standard deviation of a covariate and the noise is 2, it confirmed 6 of 10 experiments with 20 or 40 shops and 1,000 users, and 9 of 10 with 80 shops and 2,000. Where whole shops were assigned a rule picks whole shops, by their mean prediction.
- **Skewed values and unequal arms,** such as spending with a tenth held out: the check stays right, but the intervals of five groups can hold together only 50 to 80% of the time. A note says so.
