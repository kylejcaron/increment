# Looks: stop when you know

The plan is written once, before the first outcome is read. Then every look is one call, and you may stop at any of them.

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
plan = incr.Spec(
    arm="variant",
    control="control",
    unit="user_id",
    exposed="enrolled_on",
    design=half,
    metrics=[
        incr.conversion("purchased", role="primary", better="higher"),
        incr.conversion("refunded"),
    ],
    sequential=incr.Sequential(method="exact"),
)
through = lambda day: df.filter(pl.col("enrolled_on") <= day)  # everyone so far
look = incr.analyze(through(pl.date(2025, 3, 10)), plan)
look.save("checkout-2025-03-10.look")  # a file for each look
look = incr.analyze(df, previous=incr.load("checkout-2025-03-10.look"))
look
```
```text
metric     arm        effect   effect_lower  effect_upper  finding
purchased  treatment  0.0214   -0.0231       0.0680        inconclusive
refunded   treatment  -0.0275  -0.3589       0.4731        inconclusive
effects are lifts, relative to control; 95% intervals
decision: block (primary_inconclusive: purchased)
arm sizes: consistent with each unit drawn on its own at these shares
primary_inconclusive: a primary is not shown to differ, or to stay within its margin
```

| `method=` | For | Holds |
|---|---|---|
| `"exact"` | conversions | at every look, however few the users; it needs [far more of them](planning.md) to find the same lift |
| `"asymptotic"` | means, ratios, conversions, covariates, [long-term rows](long-term.md#read-it-at-weekly-looks); one treatment arm | from 20 users in each arm at `alpha=0.05`, 40 at 0.005 and so on; before that there is no verdict |

**`"asymptotic"` is quickest with equal arms when values are skewed.** From 20 users in each arm it raised a false alarm in at most 5% of simulated experiments at `alpha=0.05`, whatever the split; where the arms lie otherwise than planned, as they may in a segment, in at most 5.5%. With skewed values in unequal arms it gets there by leaving part of the larger arm out, spread evenly over its arrival; the row counts the users compared, and the note `skewed_for_looks` says how many and why. So the verdict comes later. Half the experiments had seen an exponential metric halve by user 510 in a 10% canary, and by user 1,030 in a 5% one; a revenue that is zero for 90% of users, halved in a 5% canary, was seen within 5,000 users in 7 of 100 runs. For "did it break", add `incr.conversion("purchased", method="exact")`: it compares everyone.

**A metric that dies** in one arm, zero for everybody, shows no spread there. The other arm's stands in for it, with the note `no_spread`: revenue gone from a 10% canary was seen in half the experiments by user 300 for exponential values, and by user 3,500 where 90% are zero anyway. An arm where everyone has one *other* value, such as a fixed credit, gets no verdict until the other arm's values are nearly symmetric: before that such arms were called different in up to 38% of simulated experiments without a difference.

**A guardrail on a metric that can be zero or below**, such as a balance, takes `margin_diff=`, in the metric's units: no lift can be given there.

**Keep the share of each arm fixed within one plan.** Say it goes from 2% to 25% treated while the metric moves, with a season or a growing product. Then the treated users are mostly late ones and the control users early ones. In 1,000 simulated rollouts of a metric that grew by half, without any effect, every one was called different. So the arm sizes are checked at the end of every day so far, and a share that was clearly off the plan for two days or more blocks for good, at every later look too, also when the total fits by now (`allocation_mismatch`, and the note `arms_off_plan` says when). The last day of a look counts as it stands: look only when its data are complete, or one arm may be there alone and block; then continue from the look before (`previous=`). A change late in a long run moves the counts little and is mostly missed: 10% for 3,000 users, then 2% and 18% for 500 each, was seen in at most 1 of 100 runs. So is a small one: 8% then 12% was seen in 6 of 100 runs of 5,000 users. `incr.health.by_day` lists how many users each arm got on each day.

**A job that writes one arm later than the other** may put it on the next date, in UTC or in your own column. One arm is then a day short at every look, and the looks block: a day on one side alone can look like an effect. Cut the table at the end of the job's own day, with a job in Tokyo `df.filter(pl.col("enrolled_at").dt.convert_time_zone("Asia/Tokyo").dt.date() <= day)`, or give the `Exposures` its `utc_offset=9`. With plain dates, move the late arm's date back by the day. **Use the day a user entered, not the day the row was written.** The check allows for one day of delay and no more: a job that rests at the weekend and dates one arm's Saturday and Sunday on Monday blocks a sound experiment for good, in 97 of 100 with two equal arms. After a look that blocked so, begin again with the same plan, without `previous=`.

- **Raise how many users enter, not the split.** 2% treated beside 2% in control, then 10% beside 10%, with `allocation=` half and half all along. That is one plan and one series of looks, and equal arms are the quickest. Whoever is in neither arm is not in the experiment. With [our assignment](assignment.md) it is `enrollment_bps`.
- **The share has to change, or already did.** Take a plan for each share, with its own `allocation=`, of the users who came under it alone: `df.filter(pl.col("enrolled_on") >= raised_on)`. Decide by the last one, at your `alpha`; if any of them may decide, divide `alpha` by their number.

A change too small for the counts goes unseen: 8% and then 12% treated, in more than 9 of 10 experiments with 5,000 users. That misleads only for a metric that hardly varies but for its movement in time.

**Each look passes everyone so far, complete days only,** with outcomes that no longer change. If an earlier user is gone or has another value, or someone came between them, the look is refused:

```python
incr.analyze(df.with_columns(purchased=pl.lit(True)), previous=look)
```
```text
InvalidData: data='a changed table': of units 1 to 1000 of the look before, by arrival, who entered on 2025-03-01, one has changed or gone or another came between, as when the day of that look was not over
  first_unit: 1
  last_unit:  1000
  first_day:  2025-03-01
  last_day:   2025-03-01
  try:        previous=<an earlier look, to continue from there>, or data=<the table with what the look before read, uncorrected, and the new units after>, or, if the change has nothing to do with the results, the same plan without previous= (see incr.explain('changed_look'))
  code:       changed_look
```

**An order was corrected, or a user arrived late.** Take the first of these that you can:

1. Continue from the look saved before the change: `incr.analyze(corrected, previous=incr.load("checkout-2025-03-09.look"))`. This is why every look has a file. It is also the way when a look was taken before its day was over.
2. There is no such look, because the change reaches back to the first morning: `incr.analyze(corrected, look.spec)`, the same plan without `previous=`. Every look reads the whole table, so this is the interval you would have had with the right values from the start, at the same 5%. That holds if the correction has nothing to do with the results and follows one rule for both arms. You lose the check that nothing else changed, and what was frozen: write down what you changed, and why.
3. You cannot say that of the correction: keep the uncorrected values until the end, and report the correction beside the result.

Starting again because of what a look showed is another matter: it voids the 5%, and nothing can notice that for you.

**Freeze a metric** whose users are complete while the others go on: `incr.analyze(df, previous=look, freeze=["refunded"])`. It keeps the users of the look before, for good.

**A metric with a window that ends** is read on the users whose window is over by that look, and every metric of a call waits for the longest window in it: beside a week-4 metric, a week-1 metric has fewer users. Keep the metrics that decide together in one call: a week-1 primary alone can pass where a week-4 guardrail beside it would block. Only a metric without a role can have a call of its own, with looks of its own.

With `by=`, name the segments beforehand: `incr.Sequential(method="exact", segments={"country": ["us", "eu", "apac"]})`.
