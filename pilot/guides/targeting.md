# Targeting: whom should we treat?

When the effect differs between users, treat those who gain. A rule chosen and judged on the same users always looks good, so `incr` fits it on one half and measures it on the other.

<details>
<summary>The example: <code>members</code>. The treatment helps frequent visitors and annoys the rest</summary>

```python
rng = np.random.default_rng(5)
new = rng.random(8000) < 0.5
visits = rng.poisson(4, 8000)
members = pl.DataFrame({
    "user_id": np.arange(8000), "variant": np.where(new, "treatment", "control"),
    "visits": visits, "plan": rng.choice(["free", "pro"], 8000),
    "revenue": 20 + 2 * visits + 1.2 * (visits - 4) * new + rng.normal(0, 8, 8000),
})
spec = incr.Spec(arm="variant", control="control", unit="user_id", metrics=[incr.mean("revenue")])
```

</details>

```python
rule = incr.targeting.rule(members, spec, vary_by=["visits", "plan"], fraction=0.4)
rule
rule.predict(members.head(3))                 # true: treat this user
```
```text
treat the 40% of units with the highest predicted effect of 'treatment' on 'revenue'
fitted on 3998 units, measured on 4002 others
confirmed: units ranked higher do gain more (p = 6.95e-11, tested at 0.05)
effect among the 47.13% of them it treats: 2.241, which is 2.534 more than the average effect
points without an interval: the same units confirmed the ranking, so both run high when p is close to 0.05
array([ True,  True, False])
```

On average the treatment does nothing here; for those the rule treats, it is worth more than 2 per user. They are 47% and not 40% because visits come in whole numbers, and equal users are treated alike. `vary_by=` takes columns known before the experiment. `rule.save(path)` keeps the rule for new users, and `incr.load(path)` opens it.

| Question | Call |
|---|---|
| How does the effect vary? | `incr.targeting.fit(members, spec, vary_by=["visits"])`, then `.effect({"visits": 8})` for one kind of user |
| Does the ranking hold on users it never saw? | `incr.targeting.validate(members, spec, vary_by=["visits"])`: the effect in five groups, by predicted effect |
| Which share is best? | `incr.targeting.rule(members, spec, vary_by=["visits"], fraction=[0.2, 0.4, 0.6], cost=1.0, seed=1)`: chosen on one half, for the gain less the cost of treating, and judged once on the other |

**What to know**

- **Settle a single `fraction` before you see a result.** Trying several and keeping the best is what the list is for.
- **An unconfirmed rule does not predict** unless you insist with `rule.predict(new_users, unconfirmed=True)`. "Not confirmed" is what a small effect or a small experiment looks like, too.
- **The gain of a barely confirmed ranking can read double.** The same half confirmed it and measured it: where the true gain was about 0.3, the one shown was 0.13 to 0.35 too high. With a strong ranking it was at most 0.09 too high, of 1.1. A new experiment on the targeted users settles it.
- **With few clusters the check seldom confirms:** 6 times in 10 with 20 shops, for a ranking that 80 shops almost always confirm. The test in `fit` that the effect varies at all errs the other way: with 20 to 40 shops it raised a false alarm 8 to 9% of the time, not 5%.
