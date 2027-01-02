# Long-term effects

An experiment runs two weeks; revenue after 180 days is known six months later. A surrogate index predicts it from what each user did early on, learned from past users. Increment reads an experiment through the index and can check it on past experiments that waited. The answer rests on [four conditions](#the-four-conditions) that no data can prove.

## A first index

In a made-up shop, 1 user in 5 buys in the first 14 days, and buyers come back and spend more. `revenue_180d` is what a user has spent by day 180.

<details>
<summary>The example: <code>shop</code>, one row per user. Run this first to follow along.</summary>

```python
import numpy as np
import polars as pl
import increment as incr

rng = np.random.default_rng(7)


def shop(n, *, more_buyers=0.0, bigger=0.0):
    """Made-up users. In treatment, `more_buyers` more of them buy and buyers spend `bigger` more."""
    treated = rng.random(n) < 0.5
    bought = rng.random(n) < 0.2 + more_buyers * treated
    spend = bought * rng.gamma(2.0, 25.0, n) * (1 + bigger * treated)
    before = rng.gamma(2.0, 10.0, n)  # spend before the experiment
    repeat = bought * (60 + 12 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
    return pl.DataFrame(
        {
            "user": np.arange(n),
            "arm": np.where(treated, "treatment", "control"),
            "country": rng.choice(["us", "eu"], n),
            "revenue_14d": spend,
            "bought_14d": bought.astype(int),
            "pre_revenue": before,
            "revenue_180d": spend + repeat + 2 * before + rng.gamma(2.0, 5.0, n),
        }
    )


# The newest 4,000 past users have not reached day 180, so their outcome is empty.
past = shop(20_000).with_columns(revenue_180d=pl.when(pl.col("user") < 16_000).then("revenue_180d"))
this_test = shop(8000, more_buyers=0.03).drop("revenue_180d")  # two weeks old
```

</details>

Fit on past users. `short_term` names what users did in the first 14 days, `covariate` a column from before the experiment, and `missing="skip"` leaves out users whose 180 days are not over.

```python
index = incr.surrogate.fit(
    past,
    outcome="revenue_180d",
    short_term=["revenue_14d", "bought_14d"],
    covariate=["pre_revenue"],
    missing="skip",
)
index
```
```text
surrogate index of 'revenue_180d' from 'revenue_14d', 'bought_14d', and from before exposure 'pre_revenue'
fitted on 16000 past users; 4000 left out for an empty value
column       weight   se      mean     spread
(constant)   9.4627   0.3461  null     null
revenue_14d  1.7544   0.0413  9.7669   25.2445
bought_14d   99.6540  2.0841  0.1957   0.3967
pre_revenue  2.0291   0.0171  19.9800  14.0633
past users in tenths by each column: mean outcome beside mean index
...
bought_14d   12869  0.0000   49.9282   49.9282
bought_14d   3131   1.0000   237.5328  237.5328
...
```

- **The weights.** `weight` is what one unit of a column adds to the prediction, `se` its standard error, `mean` and `spread` the past users' average and standard deviation.
- **The tenths.** Each column splits the past users into groups, with mean outcome beside mean index. The two should stay close. If they drift apart the same way over several groups, by as much as the effect you look for, a straight line fits that column badly: add a column that follows the bend, such as a 0/1 "bought" beside an amount, or a transformed one, and fit again.

Read the experiment through the index:

```python
spec = incr.Spec(arm="arm", control="control")  # how every table here is read
incr.analyze(this_test, spec, metrics=[incr.long_term(index)])
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  86.9728  91.0302    0.0467  0.0033        0.0919        0.0347   reported
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; no past experiment has shown whether that held
```

`control` and `treatment` are each arm's mean index, and the interval of `effect` also carries the error of the weights. Without `role=` the finding is `reported`: the row concludes nothing. [What should decide](#what-should-decide) gives it a role.

`incr.long_term(index, covariate="pre_revenue")` also adjusts the comparison, which usually narrows the interval. The index itself is no covariate: it is made after exposure.

## The four conditions

The row's interval holds the true long-term effect if all four hold.

1. **The change reaches the outcome only through the index's columns.** A change that stays switched on can matter later by another road.
2. **The weights are what moving a column does.** A user with more 14-day revenue has as much more later, whether your change or their own habits caused it.
3. **The outcome is a straight line in the columns.**
4. **The experiment's users are like the past users**, with the columns named, measured and windowed alike.

Past experiments can stand in for the first three: see [calibrated on past experiments](#calibrated-on-past-experiments).

## Check the index on past experiments

Only experiments that ran until the 180 days were over can check an index. Give every one like those you mean to read (same product, same kind of change, recent), launched or not: experiments kept because they won teach a slope nearer to 1 than the truth. Give none the index was fitted on.

No 180-day outcome yet? Try the method on a nearer one: `incr.surrogate.fit` with `outcome="revenue_28d"` and `short_term=["revenue_7d", "bought_7d"]`, then `incr.surrogate.check` on experiments that ran 28 days. It shows how the method does at day 28, not 180.

Each is a table with one row per user, or an `incr.Exposures`:

```python
experiments = {
    "coupon": shop(20_000, more_buyers=0.04),
    "paywall": shop(20_000, more_buyers=-0.03),
    "bundles": shop(20_000, bigger=0.25),
    "onboarding": shop(20_000, more_buyers=0.06),
}
check = incr.surrogate.check(index, experiments, spec=spec, better="higher")
check
```
```text
checked on 4 past experiments, 4 treatment arms

experiment  users  lift gap  0.95 interval   diff gap  0.95 interval    level  shift
coupon      20000  +0.1%     -0.9% to +1.2%  +0.185    -0.791 to +1.16  +0.7%  0.00
paywall     20000  +0.5%     -0.5% to +1.5%  +0.375    -0.479 to +1.23  +0.1%  0.00
bundles     20000  +0.3%     -0.8% to +1.3%  +0.262    -0.693 to +1.22  +0.2%  0.00
onboarding  20000  +1.1%     +0.0% to +2.1%  +1.06     +0.109 to +2.01  +0.1%  0.01
...
in 4 past experiments the outcome's treatment-to-control ratio was on average 0.5% higher than the index's (from 0.2% lower to 1.1% higher), and the experiments' gaps differ by no more than chance can explain (p = 0.62)
...
in 1 of 4 past experiments the gap differs between tenths of users by the index beyond chance; by chance about 5% of experiments would
the lift gap's 0.95 interval leaves out zero in 1 of 4 arms that have one; by chance about 5% of arms would
across 4 past experiments the outcome's lift was 1.04 times the index's (0.90 to 1.18), and one experiment's true effect may lie from about 2.5% below to 2.6% above that line; it holds for changes like the checked ones, in size and kind, and only if the experiments were not kept for their results

outcome's call \ index's  higher  lower  inconclusive
higher                    3       0      0
lower                     0       1      0
inconclusive              0       0      0
they agree on 100% of arms; by chance they would on 62%
of the call to launch ('higher'): precision 100%, recall 100%
...
```

- **The gap**: how much larger the outcome's lift was than the index's; `diff gap` the same for differences. Several treatment arms get a row each; the experiment's row, average, spread and allowance add them up, so two arms' opposite gaps cancel: read each arm's row and the share beyond its error.
- **The level**: control's mean outcome over its mean index, less one.
- **The shift**: how far the experiment's control users lie from the past users, all the index's columns together, in their standard deviations, less what chance alone gives; 0 where chance gives it all.
- **The tenths** (`check.to_frame(of="tenths")`): users grouped by the index they ended at, 0 the lowest and 9 the highest, and compared where each arm has 50 users or more, so read “among users who ended at a low index”, not “for users who were low”. Gaps that cancel on average show here. A bent line does not, as both arms share it; it shows in the tenths `print(index)` lists.
- **The slope**: the outcome's lift against the index's over the past experiments, as `check.slope()` gives it, with its 0.95 interval and how far one experiment may lie from that line. It is learned from four experiments on, and not when one experiment alone carries it. Checking only the winners makes the index look better than it is.
- **The calls**: each arm's own two-sided test of the outcome against the row's. Read agreement beside chance; a right index often falls short of 100%. With `better=`, precision is the share of the index's launches that the outcome shares, recall the share of the outcome's that the index finds. A wrong weight shows only in arms where the index moved.

**With a slope**, the row already allows for how far off a new experiment may be and for a gap that grows with the effect. Two things are left to you:

- **Whether the gap depends on the index.** The sentence under a verdict says so when it is more than chance; where the row has no finding, `print(check)` does. Then do not act on a change that moves some users far more than others: add a column that tells them apart (see `check.to_frame(of="tenths")`) and fit again.
- **Whether this change is like the checked ones.**

**Without a slope**, look at five things:

1. Whether a new experiment may be off by enough to flip the finding, as the sentence under a [verdict](#what-should-decide) says. If so, the past experiments do not secure it.
2. The spread. Where experiments differ beyond chance, a new one can be off that much either way.
3. The share of arms beyond their error. Far above 5% of many arms, the index is wrong for some changes.
4. Whether the gap depends on the index. If tenths differ in clearly more experiments than chance gives, the average and the allowance hold only for users spread over the index as they were there. Add a column that tells them apart and fit again, or do not read such a change through the index.
5. Whether the slope's interval leaves out 1. Then the gap grows with the size of the effect, and the allowance holds only for effects about as large as the checked ones.

Without a role, compare the two yourself:

```python
full = incr.analyze(this_test, spec, metrics=[incr.long_term(index)]).to_frame(detail="full")
gap, allowed = full["tipping_gap"][0], check.new_gap()
assert allowed  # None below four experiments
None if gap is None else round(gap, 4), [round(end, 4) for end in allowed]
```
```text
(-0.0033, [-0.0133, 0.0235])
```

The interval stays above zero unless the outcome's ratio is over 0.33% below the index's, and four experiments cannot rule out 1.3% below. `tipping_gap` is empty where the interval already holds zero. “No more than chance can explain” is a test; the allowance is wider, as few experiments cannot rule a spread out. It is not a 95% interval: in a simulation it held a new experiment's gap in about 98 of 100 runs or more with four past experiments, and in 92 of 100 with thirty that differ by half their own error.

One in four beyond chance proves little. If the check fails for one kind of change, do not read that kind through this index. Averages and spread start at three experiments, the allowance at four.

To a manager, where a slope calibrates the row: "In past experiments the outcome rose about as much as we predicted. On that basis we expect about 5% more 180-day revenue, between 0.2% and 10%, if this change is like those in kind and size." For an index without past experiments: "If the change works through what we measured in two weeks, we predict this much more 180-day revenue." Do not say that the index was validated.

## Save it and add to the check

Put the check on the index. Every row's note then says what it rests on, and where it learned a slope the row is [calibrated](#calibrated-on-past-experiments) by it.

```python
index = index.with_check(check)
result = incr.analyze(this_test, spec, metrics=[incr.long_term(index)])
result
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  86.9728  91.1975    0.0486  -6.12e-07     0.0995        0.05     reported
...
note: revenue_180d (predicted): calibrated on 4 past experiments, in which the outcome's lift was 1.04 times the index's (0.90 to 1.18); it holds only if this change is like theirs in kind and size, they were not picked for their results, and these users are like the past ones
```

`index.save(path)` writes the index, `incr.load` reads it back, and a saved result keeps it. When another experiment has its 180 days, add it; `with_check` alone would replace the earlier check, which a loaded index holds in `index.check`.

```python
later = incr.surrogate.check(
    index, {"checkout": shop(20_000, more_buyers=0.02)}, spec=spec, better="higher"
)
index = index.with_check(check + later)
index.save("revenue_180d.index")
incr.load("revenue_180d.index").check.finding()
```
```text
"in 5 past experiments the outcome's treatment-to-control ratio was on average 0.5% higher than the index's (0.0% to 0.9% higher), and the experiments' gaps differ by no more than chance can explain"
```

## Calibrated on past experiments

A check changes the row once it has learned a slope, which takes at least four past experiments that moved the index. The estimate is then the index's own lift times the slope, worked out on the log scale: a slope of 0.8 turns 5% into 4.0%. The interval also allows for how well the slope is known and for how far single experiments lay from it.

A calibrated row does not need the first three of the [four conditions](#the-four-conditions). It needs these:

- **The change is like the checked ones**, in kind and in size.
- **The checked experiments were not picked for their results.** Check every experiment that waited long enough, launched or not.
- **The users are like the past ones**, as before.

You gain an interval that holds when the index is wrong, and you find fewer effects. In a simulation with 16,000 users in each experiment, counted where the past experiments taught a slope, as twelve mostly do and four seldom:

| Index | New change | Past experiments | Interval held the truth | Interval held the truth, by the index alone | Found an effect | Found an effect, by the index alone |
|---|---|---|---|---|---|---|
| Right | usual size | 4 | 99% | 96% | 10% | 39% |
| Right | usual size | 12 | 97% | 95% | 26% | 37% |
| Wrong | usual size | 12 | 98% | 62% | 64% | 76% |
| Wrong | 2.5 times as large | 12 | 90% | 31% | 84% | 90% |
| Wrong | 2.5 times as large | 30 | 85% | 31% | 88% | 90% |

**It falls short for changes much larger than the checked ones.** The last two rows should read 95%. The wrong index here gives one column too much weight, so a large change is off by more than the past ones were. More past experiments do not help: the interval only gets narrower. Under a verdict, a sentence names this limit. The note `beyond_checked` says when the change moved the index further than any checked one did, by more than its own error explains. For such a change, check the index on experiments of that size, or wait for the outcome.

**It cannot help with a new kind of change.** In one simulation the change cut repeat revenue, which no checked change had touched: there the calibrated interval held the truth about as seldom as the index alone ([method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/surrogate.md#the-calibrated-row), with the other worlds).

Full detail keeps the row without the past experiments in `uncalibrated`, `uncalibrated_lower` and `uncalibrated_upper`. These columns show how far the past experiments moved the row. They are no second answer: the index alone held the truth less often in every world we tried. Adding one experiment to a check can teach a first slope, and so change the next row.

## Check it on other users

Are newer users still like those the index was fitted on? Fit on older ones and check on newer, with 180 days between them, as far apart as in real use; a split in the middle of a short history tests less. Here `user` follows arrival, and the 4,000 left out stand for the 180 days.

```python
older = past.filter(pl.col("user") < 8_000)
newer = past.filter(pl.col("user").is_between(12_000, 15_999))
older_index = incr.surrogate.fit(
    older, outcome=index.outcome, short_term=index.short_term, covariate=index.covariate
)
incr.surrogate.check_users(older_index, newer)
```
```text
checked on 4000 users of 'revenue_180d'
whether these users are like the ones the index was fitted on; whether it predicts effects is what check asks
level, mean outcome over mean index less one: +1.1%, 0.95 interval -0.3% to +2.6%

weights fitted again on these users beside the index's
column       weight    again    change   0.95 interval
(constant)   9.5984    9.6610   0.0626   -1.65 to +1.77
revenue_14d  1.7387    1.8869   0.1482   -0.0614 to +0.358
bought_14d   100.7113  97.1875  -3.5237  -14 to +6.97
pre_revenue  2.0210    2.0281   0.0072   -0.0774 to +0.0917
the change's 0.95 interval leaves out zero in 0 of 4 numbers, the constant included; by chance about 5% of them would

users in tenths of the index: mean outcome beside mean index
...
```

The weights' numbers move together, so two of four beyond chance is no proof of a change: with nothing changed, two or more of the four, the constant included, were in 7 of 100 simulated checks. `older_index` is checked here, a stand-in for yours.

The weight of a column with a long tail is flagged a little more often than chance says: lognormal spend was in 7 of 100.

## Which users a row counts

A row needs every column of the index, over the same window as the past users had.

- **One row per user.** Keep only users whose 14 days are over. An empty value refuses the call, `missing="skip"` leaves the user out, and `missing="zero"` counts it as 0, for where empty means nothing happened. A check takes no `"zero"`.
- **A warehouse.** Give an `incr.Exposures` with a measure for each column, named as in the index. Users whose window is not over are left out. To fit, fetch rows first: `exposures.units().to_pyarrow()`.
- **A table by user and day.** Pass `days=`, the window of the columns: `incr.long_term(index, days=14)`. Each column is added up over the user's first `days`, so a yes/no column must be 1 on one day at most. A transformed column is added up wrongly, and an index with a covariate cannot be read this way.

In full detail `furthest_input` names the column furthest from the past users', and `furthest_input_shift` says by how many standard deviations: cents for dollars shows as dozens, half a window perhaps as 0.3. `inputs_shift` is the shift of a [check](#check-the-index-on-past-experiments), for this experiment; users like the past ones read near 0, and with 14 columns and 1,000 users in control, 95 of 100 simulated runs read below about 0.1. Full detail also holds `users_diff_se` and `users_log_lift_se`, the part of a row's error from this experiment's own users, and `weights_df`, the degrees of freedom of the rest, from the index's weights and any past experiments; `incr.heterogeneity` on that table answers as on the result.

## What should decide

With a role the long-term row decides like any metric:

```python
half = incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
incr.analyze(
    this_test,
    spec,
    design=half,
    metrics=[
        incr.long_term(index, role="primary", better="higher"),
        incr.conversion("bought_14d", role="guardrail", better="higher", margin_lift=0.05),
    ],
)
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  confidence  p_value   finding
revenue_180d (predicted)  treatment  86.9728  91.2106    0.0487  0.0020        0.0976        0.95        0.0407    better
bought_14d                treatment  0.1939   0.2235     0.1529  0.0728        0.2392        0.9         4.53e-06  no_worse
effects are lifts, relative to control
decision: pass
The verdict rests on a prediction of a long-term outcome, so it holds only under the conditions that the note on that metric's row states. Predicted: revenue_180d (predicted).
revenue_180d (predicted) stays better unless the outcome's treatment-to-control ratio is more than 0.2% lower than the predicted one; the interval allows for how far past experiments were from the prediction, for a change of about their usual size; a larger one can be off by more, and so can this one if the gap depends on the index, as it did in 2 of 5 of them.
arm sizes: consistent with each unit drawn on its own at these shares
...
```

`allocation` gives the planned shares; without it nothing can pass. A guardrail needs a margin: `margin_lift=0.05` passes only when the metric is shown to lose less than 5%. Too few users to tell is no pass. A second row from the same index, such as a predicted guardrail, needs `name=`. `bought_14d` only shows the form: guard something the index does not read, such as refunds.

The sentence under the verdict is part of the answer: pass it on with the verdict. On a row without a slope it says whether the past experiments secure the finding; where they do not, treat it as a lead, or wait. A prediction can be right about the columns and wrong about the outcome. Simulations in [limitations](../limitations.md#surrogate-indexes) show how often such a verdict was wrong.

If you have no past experiments to check it on, let a short-term metric be the primary and put `incr.long_term(index)`, with no role, beside it.

## Read it at weekly looks

The row can be read at every [look](looks.md), with `method="asymptotic"`. The plan needs `unit=` and `exposed=`, and each look takes every user so far whose 14 days are over:

```python
plan = incr.Spec(
    arm="arm",
    control="control",
    unit="user",
    exposed="exposed",
    design=half,
    sequential=incr.Sequential(method="asymptotic", expected_units=8000),
)
# Say the users of this_test entered over 14 days, from March 1.
day = pl.date(2025, 3, 1) + pl.duration(days=pl.col("user") % 14)
arrived = this_test.with_columns(exposed=day)
# By the end of March 20, those who entered by March 7 have had 14 days.
march_20 = arrived.filter(pl.col("exposed") <= pl.date(2025, 3, 7))
march_27 = arrived  # by the end of March 27, everybody has
look = incr.analyze(march_20, plan, metrics=[incr.long_term(index)])
look = incr.analyze(march_27, previous=look)
look
```
```text
metric                    arm        effect  effect_lower  effect_upper  finding
revenue_180d (predicted)  treatment  0.0487  -0.0229       0.1252        reported
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
arm sizes: consistent with each unit drawn on its own at these shares
...
```

- **It starts late.** With 14-day columns in a test that takes users for 14 days, the first user is complete at the end of day 14 and the last at the end of day 27. Its looks run from day 14 to day 27.
- **A plan waits for its longest window.** A user counts once every metric of the plan is complete. Beside a 7-day primary, give the long-term row a call of its own with the same `sequential=`: the primary then reads from day 7, and each call holds its own error rate. If the two must decide together, they go in one call.
- **A table with one row per user is read as given.** Half a total counts as a whole one, so filter to complete users first. A table by day with `days=` (for an index without a covariate) or an `incr.Exposures` leaves the others out itself.
- **The interval is wider.** At `alpha=0.05` it is about 1.55 times as wide as one readout at the planned number of users, and more at any other number. It is the one to quote if you stop early.

Each look takes the table of every user complete so far, those of earlier looks unchanged, with `previous=`. It takes no `metrics=` and no spec. Put the check on the index before the first look: the plan keeps that index, and a check you add later does not show in the looks. To use a refitted index, make one readout at the end. `missing="skip"` is not allowed at a look; `"zero"` is. Read from a warehouse log, a later look can be refused though no user changed: see the [limits](../limitations.md#looks-while-it-runs).

You may stop at any look: the interval holds at every one. Without `role=` the row says `reported` and gives no verdict. With a role the look prints one that you may act on, with the same sentence about the prediction. Read the reason beside a `block`. `primary_inconclusive` or `guardrail_inconclusive` means not yet shown: go on, unless the note `slope_cannot_settle` is there: no later look of this plan will show it, so read once at the end or wait for the outcome. `primary_worse` or `guardrail_worse` means a loss is shown, for the long-term row a predicted one. `allocation_mismatch` means the arm sizes are off: find out why first.

**With a slope, every look is calibrated**, by the slope that the check had learned before the first look. A slope known poorly can leave every look, or even one readout, without a finding for a change no larger than the checked ones; the note `slope_cannot_settle` then says what may still settle it.

**A look shows the lift.** If this experiment's users spend a fixed amount more or less than the past ones for reasons the columns do not see, the lift is off even where the difference is right. Nothing in this experiment can show that. The `level` of a [check](#check-the-index-on-past-experiments) shows whether it happened in past experiments. If it did, make one readout without `sequential=` at the end and read `diff` in full detail.

In a simulation the true lift was outside the interval at any of 5 or 15 looks in at most 0.016 of runs, where 0.05 is promised ([method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/surrogate.md#at-every-look)). A calibrated row kept its promise at looks for changes of the usual size, and falls short for much larger ones there too ([method note](https://github.com/kylejcaron/increment/blob/main/docs/development/methods/surrogate.md#the-calibrated-row)).

## Segments and targeting

A long-term metric takes `by=` like any other:

```python
by_country = incr.analyze(this_test, spec, by="country", metrics=[incr.long_term(index)])
by_country
```
```text
metric                    segment  arm        control  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  eu       treatment  86.3233  0.0349  -0.0287       0.1027        0.289    reported
revenue_180d (predicted)  us       treatment  87.6234  0.0627  -0.0025       0.1322        0.0599   reported
effects are lifts, relative to control; 95% intervals
...
```

`incr.heterogeneity.test(by_country)` asks whether the effect differs. Its comparisons leave out the error of the weights, which all rows share ([when that matters](../limitations.md)); its pooled effect and the chances of a roll-out hold it. At weekly looks, `by=` needs its segments in the plan, and takes no `"fdr"` correction. Under Bonferroni, the default, each segment takes a share of the level, and from the third metric on, at the default rates, each further metric widens every row's interval too.

To decide whom to treat, add the prediction with `index.score(table)` and give `revenue_180d_index` to [targeting](targeting.md) as an ordinary column.

For your own model of the outcome, use `incr.long_term(incr.surrogate.scored("predicted_ltv", outcome="revenue_180d"))`.

## Where the row is refused

The row compares users who were assigned at random, one by one. Not read yet:

- **Leave the metric out** with whole clusters, an encouragement, units that chose their arm, a switchback, `incr.overlap` or `incr.sitewide`.
- **Leave the option out:** `trend=`, `cap=`, `prior=`.
- **At looks**, use `method="asymptotic"` and one treatment arm.
- **To size an experiment**, plan on a short-term metric.

| Also refused | What to do |
|---|---|
| A table by day without `days=` | Pass `days=`. |
| A column of the index that the data lacks | Add it, under the name the index uses. |
| `covariate=` that is a short-term column of the index | Use a column from before exposure. Any later column takes the effect out, though only the index's own are refused. |

## How well it does

For a row that no slope calibrates: in a simulation where the true effect is known, the 95% interval of the lift at one readout held it this often (`±` one standard error).

| World | Past users | Users per experiment | Lift covered |
|---|---|---|---|
| Valid index, Normal inputs | 5,000 | 16,000 | 0.956 ±0.005 |
| Valid index, skewed spend | 500 | 200,000 | 0.882 ±0.016 |
| Valid index, skewed spend | 5,000 | 200,000 | 0.915 ±0.014 |
| Weights confounded by users' habits | 200,000 | 16,000 | 0.703 ±0.010 |
| The change also acts outside the columns | 200,000 | 16,000 | 0.473 ±0.011 |
| A line through spend alone, where revenue is no line | 200,000 | 100,000 | 0.015 ±0.006 |
| Users 30% above the past users' level | 200,000 | 16,000 | 0.725 ±0.022 |

With Normal inputs the interval was about three quarters as wide as waiting's. Skew asks for more past users. A failed condition's error stays as users are added while the interval shrinks, so a larger experiment holds the truth less often. With no effect, the interval left out zero in about 0.05 of runs, as it should.

In six worlds with a wrong index, with 16,000 users in each past experiment, twelve experiments showed the fault, in the average gap or the spread, in 79% of checks or more; three in 37% to 74%. For scale, one of the faults added 0.10 on average to an outcome with a mean of 8. Smaller faults, noisier outcomes or smaller experiments are seen less often.

A valid index can fail a check, its fitted weights being off. It checked clean from 5,000 past users with experiments of 20,000, and from 50,000 with experiments of 200,000. With 50,000 past users and experiments of 20,000, tenths differed beyond chance in 5 of 100 experiments, as chance would have it.

## Limits and cost

What a check cannot see, and where the method stops, is in [limitations](../limitations.md#surrogate-indexes).

Keep the index's columns few: the work grows with the square of their number. At one readout, 1,000,000 users take 0.4 s from a polars table with 3 columns and 4.0 s with 14; from DuckDB 0.07 s and 2.2 s. A look reads a row for every user, from a warehouse too.
