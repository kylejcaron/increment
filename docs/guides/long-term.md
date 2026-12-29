# Long-term effects

An experiment runs for two weeks, and the number you care about, such as revenue after 180 days, is known six months later. A surrogate index is a prediction of that number from what each user did early on, fitted on past users whose 180 days are over. Increment reads an experiment through it, and can check it against past experiments that waited. The answer rests on [four conditions](#the-four-conditions) that no data can prove.

## A first index

The example is a made-up shop. In it 1 user in 5 buys in the first 14 days, buyers come back and spend more, and `revenue_180d` is what each user has spent by day 180.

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

Fit the index on past users, with data from before the experiment: its own users play no part. The short-term columns (`short_term`) are what users did in the first 14 days: the outcome itself (`revenue_14d`) and a 0/1 column for "bought". `covariate` is a column from before the experiment. `missing="skip"` leaves out the users whose 180 days are not over; without it, an empty value refuses the call.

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
column       users  mean     outcome   index
revenue_14d  12869  0.0000   49.9282   49.9282
revenue_14d  1531   23.0212  188.3083  190.1150
revenue_14d  1600   75.6409  284.6345  282.9057
bought_14d   12869  0.0000   49.9282   49.9282
bought_14d   3131   1.0000   237.5328  237.5328
pre_revenue  1600   3.4996   49.5665   49.7167
pre_revenue  1600   6.8889   61.3608   60.4579
pre_revenue  1600   9.6453   64.2991   65.3151
pre_revenue  1600   12.3196  71.7930   73.1397
pre_revenue  1600   15.2564  77.2988   77.8179
pre_revenue  1600   18.4217  80.6514   80.5363
pre_revenue  1600   22.1518  94.5525   92.4551
pre_revenue  1600   27.0109  100.3341  99.7066
pre_revenue  1600   33.9231  118.0094  117.8397
pre_revenue  1600   50.6827  148.5357  149.4161
```

Read the print in two parts.

- **The weights.** `weight` is what one unit of a column adds to the predicted revenue, `(constant)` is where it starts, and `se` is the weight's standard error. `mean` and `spread` are the past users' average and standard deviation of the column (`spread` here is not the spread between experiments, below).
- **The tenths.** Past users are split into tenths by each column, with equal values kept together (most never bought, so they share one group). Each group shows its mean outcome beside its mean index. Where the two drift apart, a straight line in that column fits badly. No standard error is given: take a drift in one direction over neighbouring groups, large beside the effect you look for, for a bend, and one group out of line for noise.

Here they stay close. Without the `bought_14d` column they do not:

```python
alone = incr.surrogate.fit(past, outcome="revenue_180d", short_term=["revenue_14d"], missing="skip")
alone.to_frame(of="tenths").drop("column")
```
```text
shape: (3, 4)
┌───────┬───────────┬────────────┬────────────┐
│ users ┆ mean      ┆ outcome    ┆ index      │
│ ---   ┆ ---       ┆ ---        ┆ ---        │
│ i64   ┆ f64       ┆ f64        ┆ f64        │
╞═══════╪═══════════╪════════════╪════════════╡
│ 12869 ┆ 0.0       ┆ 49.92825   ┆ 57.399057  │
│ 1531  ┆ 23.021245 ┆ 188.308303 ┆ 126.321989 │
│ 1600  ┆ 75.640868 ┆ 284.634501 ┆ 283.859019 │
└───────┴───────────┴────────────┴────────────┘
```

The users who never bought are predicted at 57 and spent 50; the next group is predicted at 126 and spent 188. A 0/1 column beside the amount mends the step at the first purchase. It does not mend a curve among buyers. In the [simulation below](#how-well-it-does), with revenue that is no straight line, a line through spend alone gave 0.50 of the true effect of a change that makes more people buy, and 1.50 of one that makes baskets larger. With `bought` it gave 1.01 and 0.78.

A transformed column works the same way: add it to the past users and to every experiment, such as `pl.col("revenue_14d").log1p().alias("log_revenue_14d")`, and name it in `short_term`.

Read the experiment through the index. Its table has no `revenue_180d` yet.

```python
spec = incr.Spec(arm="arm", control="control")  # how every table here is read
incr.analyze(this_test, spec, metrics=[incr.long_term(index)])
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  86.9728  91.0302    0.0467  0.0033        0.0919        0.0347   reported
effects are lifts, relative to control; 95% intervals
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; no past experiment has shown whether that held
```

The row is called `revenue_180d (predicted)`. Its `control` and `treatment` are each arm's mean index, and `effect` is the lift of one over the other, with an interval that also carries the error of the weights. Its finding is always `reported`: the row shows a number and concludes nothing, checked or not. No "higher" or "lower" comes from it. The note says what it rests on.

## The four conditions

The row's interval holds the true long-term effect if all four hold. A check can show that one of them failed; it cannot prove that all hold.

| Condition | If it fails, the 95% interval held the truth |
|---|---|
| The change reaches the 180-day outcome only through the index's columns | 47 to 66 times in 100 on the lift, 46 to 65 on the difference |
| The weights are what moving a column does: a user with more 14-day revenue has as much more later, whether your change or their own habits caused it | 63 to 83 on the lift, 64 to 83 on the difference |
| The outcome is a straight line in the columns | 2 on the lift and under 1 on the difference, for a line through spend alone |
| The experiment's users are like the past users, with the columns named, measured and windowed alike | 73 on the lift and 95 on the difference, where an amount added to everyone lifts control 30% above |

Those are costs at one size: experiments of 16,000 users (100,000 for the line through spend) with the effects of the [simulation](#how-well-it-does), where the usual effect is 0.275 on a control mean of 8 and a change that acts outside the columns adds 0.10 more on average, or 0 on average, with a spread of 0.10 between experiments in both. The error a failed condition makes does not shrink with more users, but the interval does, so a larger experiment holds the truth less often.

An amount added to everyone's outcome puts the lift off and not the difference. An outcome multiplied by a factor, as by new prices or another currency, puts the difference off and not the lift.

A change that stays switched on keeps working after the short window. The index sees only what showed up inside it, so a change that matters later by another road is not seen. The interval is narrower than waiting for day 180 would give, on purpose: that is what the four conditions buy, if they hold. It does not include what a check found.

## Past users from a warehouse

`incr.surrogate.fit` reads a dataframe, not a warehouse table. From DuckDB or another warehouse, fetch the rows first: `con.table("past_users").to_pyarrow()`. If your events are not yet one row per user, `incr.Exposures(...).units()` makes it, with each user's columns added up over their window. A user whose window is not over has an empty value, which `missing="skip"` leaves out.

<details>
<summary>The example: <code>signups</code> and <code>payments</code> in DuckDB</summary>

```python
import ibis

con = ibis.duckdb.connect()
_ = con.raw_sql("""
CREATE TABLE signups AS SELECT i AS user_id, 'old' AS arm,
  TIMESTAMP '2025-01-01' + INTERVAL 1 DAY * (i % 300) AS seen_at FROM range(3000) t(i);
CREATE TABLE payments AS SELECT i % 3000 AS user_id, 5.0 + (i * 7919 % 97) AS amount,
  TIMESTAMP '2024-12-01' + INTERVAL 1 MINUTE * (i * 7919 % 475200) AS paid_at FROM range(20000) t(i);
""")
```

</details>

```python
payments = incr.measure.Events(con.table("payments"), time="paid_at")
log = incr.Exposures(
    con.table("signups"),
    unit="user_id",
    arm="arm",
    exposed="seen_at",
    start="2025-01-01",
    observed_through="2025-10-27",
    measures={
        "revenue_180d": incr.measure.total(payments, "amount", days=180),
        "revenue_14d": incr.measure.total(payments, "amount", days=14),
        "bought_14d": incr.measure.occurred(payments, days=14),
        "pre_revenue": incr.measure.total(payments, "amount", pre_days=30),
    },
)
from_log = incr.surrogate.fit(
    log.units().to_pyarrow(),
    outcome="revenue_180d",
    short_term=["revenue_14d", "bought_14d"],
    covariate=["pre_revenue"],
    missing="skip",
)
from_log.units, from_log.left_out
```
```text
(1190, 1810)
```

## Check the index on past experiments

A check reads experiments that ran until the 180 days were over, so only they can check an index. Choose experiments like the ones you mean to read: the same kind of change, on the same product, recent, and not picked by how they came out. Do not check an index on an experiment it was fitted on, or on the same people: its gap would be too small.

Each experiment is a table with one row per user, or an `incr.Exposures`, never a table by day. `missing="skip"` leaves out users with an empty value, in the outcome too. `missing="zero"` is refused, since an outcome not yet seen is no zero.

The shop has four past experiments, with larger effects than usual. One has two treatment arms:

```python
two = shop(20_000, more_buyers=0.02).filter(arm="treatment").with_columns(arm=pl.lit("b"))
experiments = {
    "coupon": shop(20_000, more_buyers=0.04),
    "paywall": shop(20_000, more_buyers=-0.03),
    "bundles": shop(20_000, bigger=0.25),
    "onboarding": pl.concat([shop(20_000, more_buyers=0.06), two]),
}
check = incr.surrogate.check(index, experiments, spec=spec, better="higher")
check
```
```text
checked on 4 past experiments, 5 treatment arms

experiment   users  lift gap  0.95 interval   diff gap  0.95 interval    level
coupon       20000  +0.5%     -0.5% to +1.5%  +0.45     -0.474 to +1.37  +0.1%
paywall      20000  +0.5%     -0.5% to +1.6%  +0.434    -0.454 to +1.32  +0.2%
bundles      20000  +0.8%     -0.2% to +1.8%  +0.708    -0.199 to +1.62  +0.1%
onboarding   30072  +0.6%     -0.4% to +1.5%  +0.554    -0.275 to +1.38  +0.3%
  b          20074  +0.4%     -0.6% to +1.5%  +0.387    -0.562 to +1.34
  treatment  20000  +0.7%     -0.4% to +1.8%  +0.722    -0.269 to +1.71
lift gap: how much larger the outcome's treatment-to-control ratio was than the index's; diff gap: the same of the differences
level: control's mean outcome over its mean index, less one

in 4 past experiments the outcome's treatment-to-control ratio was on average 0.6% higher than the index's (0.4% to 0.8% higher), and the experiments differ by no more than chance can explain (p = 0.98)
in the outcome's units the gap was +0.537 on average (+0.341 to +0.733), and the experiments differ by no more than chance can explain (p = 0.97)
the lift gap's 0.95 interval leaves out zero in 0 of 5 arms that have one; by chance about 5% of arms would

outcome's call \ index's  higher  lower  inconclusive
higher                    4       0      0
lower                     0       1      0
inconclusive              0       0      0
they agree on 100% of arms; by chance they would on 68%
of the call to launch ('higher'): precision 100%, recall 100%
a wrong weight shows only where the index's columns move; the index itself is seen to move in 5 of 5 arms
```

Read it from the top.

- **The gap**: how much larger each experiment's lift in the outcome was than the lift the index gave. Zero means they agreed. `diff gap` is the same for the differences. An experiment with several treatment arms has a row for each, under its own; `check.arms` holds them.
- **The level**: control's mean outcome over its mean index, less one. A level away from zero means these users turn columns into revenue differently from the past users.
- **The average and the spread**, from three experiments on. Below three, each stands alone.
- **The calls**: what each arm's own test of the outcome says, and what the index's row would say. Both are two-sided, whatever `alternative=` the experiments were read with. Agreement is shown beside the agreement that chance would give, since alone it misleads, and it is often below 100% even for a right index. Precision is the share of the arms the index would launch that the outcome would launch too; recall is the share of the arms the outcome would launch that the index finds.
- **Where a wrong weight can show**: wherever the index's columns move, even if the index stands still.

```python
[(one.experiment, one.arm, one.outcome_call, one.index_call) for one in check.arms]
```
```text
[('coupon', 'treatment', 'higher', 'higher'), ('paywall', 'treatment', 'lower', 'lower'), ('bundles', 'treatment', 'higher', 'higher'), ('onboarding', 'b', 'higher', 'higher'), ('onboarding', 'treatment', 'higher', 'higher')]
```

To judge a check, read three things beside the effect you want to claim:

1. The interval of the average gap. If it reaches as far as the effect, the check has not shown the index good enough for it.
2. The spread between experiments. If they differ beyond chance, a new experiment can be off by that much either way, however small the average.
3. The share of arms beyond their own error. Far above 5% over many arms, the index is wrong for some changes.

To a manager you can say: "If the change works through what we measured in two weeks, we predict about 5% more 180-day revenue. In four past experiments that waited, it came within about 2% each time, chance included." Do not say that the index was validated.

Here the calls all agree, no arm's gap leaves out zero, and the experiments do not differ. The average gap does leave out zero: 0.4% to 0.8%. That alone does not show a fault. For a right index it happens about 1 time in 20, and four gaps that happen to lie this close together make the interval narrow. In this made-up shop the index's true gap is under 0.1%. More experiments would tell; until then, a gap this small matters only to a claim about an effect as small.

A wrong index looks different. Here is the line through spend alone, on the same experiments:

```python
wrong = incr.surrogate.check(alone, experiments, spec=spec)
wrong.to_frame().select("experiment", "lift", "log_lift_se", "diff", "diff_se")
```
```text
shape: (4, 5)
┌────────────┬───────────┬─────────────┬───────────┬──────────┐
│ experiment ┆ lift      ┆ log_lift_se ┆ diff      ┆ diff_se  │
│ ---        ┆ ---       ┆ ---         ┆ ---       ┆ ---      │
│ str        ┆ f64       ┆ f64         ┆ f64       ┆ f64      │
╞════════════╪═══════════╪═════════════╪═══════════╪══════════╡
│ coupon     ┆ 0.017217  ┆ 0.007846    ┆ 1.642229  ┆ 0.719082 │
│ paywall    ┆ -0.015845 ┆ 0.008015    ┆ -1.376347 ┆ 0.688897 │
│ bundles    ┆ -0.01854  ┆ 0.007873    ┆ -1.796061 ┆ 0.714149 │
│ onboarding ┆ 0.018079  ┆ 0.00691     ┆ 1.716212  ┆ 0.625498 │
└────────────┴───────────┴─────────────┴───────────┴──────────┘
```

```python
pooled = wrong.pooled("lift")
f"mean {pooled.mean:.4f}, spread {pooled.spread:.4f}, q_p_value {pooled.q_p_value:.4f}, beyond {pooled.beyond:.2f}"
```
```text
'mean 0.0003, spread 0.0187, q_p_value 0.0001, beyond 0.80'
```

The gaps go both ways, so their average (`mean`) is near 0. The spread is not: the experiments differ by more than chance (`q_p_value`), and most arms lie beyond their own error (`beyond`). Read the spread and the share, not only the average.

Put the check on the index, and every row says what it found:

```python
index = index.with_check(check)
incr.analyze(this_test, arm="arm", control="control", metrics=[incr.long_term(index)])
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  86.9728  91.0302    0.0467  0.0033        0.0919        0.0347   reported
effects are lifts, relative to control; 95% intervals
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; in 4 past experiments the outcome's treatment-to-control ratio was on average 0.6% higher than the index's (0.4% to 0.8% higher), and the experiments differ by no more than chance can explain; the lift gap's 0.95 interval leaves out zero in 0 of 5 arms that have one; this row's interval includes none of it
```

To check an index sooner, fit and check one for an earlier outcome, such as 60 days.

## Save it, load it, add to the check

```python
index.save("revenue_180d.index")
incr.load("revenue_180d.index").check.finding()
```
```text
"in 4 past experiments the outcome's treatment-to-control ratio was on average 0.6% higher than the index's (0.4% to 0.8% higher), and the experiments differ by no more than chance can explain"
```

A saved result keeps the index it used, with its check:

```python
result = incr.analyze(this_test, arm="arm", control="control", metrics=[incr.long_term(index)])
result.save("result.json")
incr.load("result.json").spec.metrics[0].index == index
```
```text
True
```

When another experiment has its 180 days, check that one, add it to what the index holds, and save again. `with_check` alone would replace the earlier check. With a loaded index, the earlier one is `index.check`: `index.with_check(index.check + later)`.

```python
later = incr.surrogate.check(
    index, {"checkout": shop(20_000, more_buyers=0.02)}, spec=spec, better="higher"
)
index = index.with_check(check + later)
index.save("revenue_180d.index")
pooled = (check + later).pooled("lift")
f"{pooled.experiments} experiments: mean {pooled.mean:.4f}, from {pooled.lower:.4f} to {pooled.upper:.4f}"
```
```text
'5 experiments: mean 0.0057, from 0.0044 to 0.0070'
```

Two checks of one index add: same outcome and columns, and weights equal to nine digits. `pooled("lift")` is on the log scale, which for small values reads as a share.

## Which users a row counts

A row needs every column of the index for each user, over the same window as the past users had.

- **One row per user.** Keep only users whose 14 days are over; the table cannot say who is still in them. An empty value refuses the call, or with `missing="skip"` leaves the user out, or with `missing="zero"` counts as 0. Fill it that way only where empty means nothing happened.
- **A warehouse.** Give an `incr.Exposures` with a measure for each column, named as in the index. Users whose window is not over are left out.
- **A table by user and day.** Pass `days=`, the window of the columns. Each column is added up over the user's first `days`, so a yes/no column must be 1 on one day at most. An index with its own covariate cannot be read this way, since adding it up over days would change it. A log or other transformed column is added up wrongly too (the log of a sum is not the sum of logs): make one row per user, add up, then transform.

```python
short = incr.surrogate.fit(
    past, outcome="revenue_180d", short_term=["revenue_14d", "bought_14d"], missing="skip"
)
```

<details>
<summary>The example: <code>daily</code>, one row per user and day, for users who entered on 20 days</summary>

```python
users = 4000
entered = rng.integers(0, 20, users)
people = pl.DataFrame(
    {
        "user": np.arange(users),
        "arm": rng.choice(["control", "treatment"], users),
        "exposed": entered,
    }
)
paid = pl.DataFrame(
    {
        "user": np.arange(users),
        "day": entered + rng.integers(0, 14, users),
        "amount": rng.gamma(2.0, 25.0, users),
    }
).filter(pl.Series(rng.random(users) < 0.2))
daily = (
    people.join(pl.DataFrame({"after": np.arange(20)}), how="cross")
    .with_columns(day=pl.col("exposed") + pl.col("after"))
    .join(paid, on=["user", "day"], how="left")
    .select(
        "user",
        "arm",
        "exposed",
        "day",
        revenue_14d=pl.col("amount").fill_null(0.0),
        bought_14d=pl.col("amount").is_not_null().cast(pl.Int64),
    )
    .filter(pl.col("day") <= 27)  # the table ends on day 27
)
```

</details>

```python
incr.analyze(
    daily,
    arm="arm",
    control="control",
    unit="user",
    exposed="exposed",
    date="day",
    metrics=[incr.long_term(short, days=14)],
)
```
```text
metric                    arm        control  treatment  effect   effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  88.9589  88.6113    -0.0039  -0.0672       0.0637        0.907    reported
effects are lifts, relative to control; 95% intervals
note: revenue_180d (predicted): 980 of 4000 units entered too late for their window to be over, and are left out
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; no past experiment has shown whether that held
```

Full detail names the column that differs most from the past users: `furthest_input`, the one whose mean in control lies furthest from its mean among them, and `furthest_input_shift`, by how many of their standard deviations. Nothing is refused or flagged for it. A column in cents where the past users had dollars, or filled with 7 days where they had 14, shows here. For a feel of the size, cents for dollars is about 39 standard deviations:

```python
cents = this_test.with_columns(revenue_14d=pl.col("revenue_14d") * 100)
shifted = incr.analyze(cents, spec, metrics=[incr.long_term(index)])
shifted.to_frame(detail="full").select("furthest_input", "furthest_input_shift")
```
```text
shape: (1, 2)
┌────────────────┬──────────────────────┐
│ furthest_input ┆ furthest_input_shift │
│ ---            ┆ ---                  │
│ str            ┆ f64                  │
╞════════════════╪══════════════════════╡
│ revenue_14d    ┆ 38.869722            │
└────────────────┴──────────────────────┘
```

Seven days of data where the past users had 14 is only about 0.26, so a small number does not clear you:

```python
half = incr.analyze(
    daily, spec, unit="user", exposed="exposed", date="day", metrics=[incr.long_term(short, days=7)]
)
half.to_frame(detail="full").select("furthest_input", "furthest_input_shift")
```
```text
shape: (1, 2)
┌────────────────┬──────────────────────┐
│ furthest_input ┆ furthest_input_shift │
│ ---            ┆ ---                  │
│ str            ┆ f64                  │
╞════════════════╪══════════════════════╡
│ bought_14d     ┆ 0.256392             │
└────────────────┴──────────────────────┘
```

```python
result.to_frame(detail="full").select("furthest_input", "furthest_input_shift")
```
```text
shape: (1, 2)
┌────────────────┬──────────────────────┐
│ furthest_input ┆ furthest_input_shift │
│ ---            ┆ ---                  │
│ str            ┆ f64                  │
╞════════════════╪══════════════════════╡
│ pre_revenue    ┆ 0.009167             │
└────────────────┴──────────────────────┘
```

The index's own covariate, here `pre_revenue`, can also adjust the comparison, which usually narrows the interval. The index itself is no covariate: it is made of what users did after exposure.

```python
incr.analyze(
    this_test,
    arm="arm",
    control="control",
    metrics=[incr.long_term(index, covariate="pre_revenue")],
)
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  86.9728  91.0302    0.0512  0.0102        0.0938        0.0139   reported
effects are lifts, relative to control; 95% intervals
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; in 5 past experiments the outcome's treatment-to-control ratio was on average 0.6% higher than the index's (0.4% to 0.7% higher), and the experiments differ by no more than chance can explain; the lift gap's 0.95 interval leaves out zero in 0 of 6 arms that have one; this row's interval includes none of it
```

## What should decide

The long-term row concludes nothing, so let a short-term metric decide, with the long-term row beside it:

```python
incr.analyze(
    this_test,
    spec,
    metrics=[
        incr.mean("revenue_14d", role="primary", better="higher"),
        incr.long_term(index),
    ],
)
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_14d               treatment  9.9101   10.7524    0.0850  -0.0269       0.2098        0.142    inconclusive
revenue_180d (predicted)  treatment  86.9728  91.0302    0.0467  0.0033        0.0919        0.0347   reported
effects are lifts, relative to control; 95% intervals
decision: block (allocation_not_declared; primary_inconclusive: revenue_14d)
allocation_not_declared: the design does not say which shares were planned
primary_inconclusive: a primary is not shown to differ, or to stay within its margin
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; in 5 past experiments the outcome's treatment-to-control ratio was on average 0.6% higher than the index's (0.4% to 0.7% higher), and the experiments differ by no more than chance can explain; the lift gap's 0.95 interval leaves out zero in 0 of 6 arms that have one; this row's interval includes none of it
```

With weekly looks, keep the usual [sequential](looks.md) call as it is, and ask for the long-term row in a second call at the end.

Do not give a role to the scored column under `incr.mean`: it then decides, with no word of the conditions and without the weights' error.

## Segments and targeting

A long-term metric takes `by=` like any other.

```python
by_country = incr.analyze(
    this_test,
    arm="arm",
    control="control",
    by="country",
    metrics=[incr.long_term(index)],
)
by_country
```
```text
metric                    segment  arm        control  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  eu       treatment  86.3233  0.0335  -0.0267       0.0973        0.282    reported
revenue_180d (predicted)  us       treatment  87.6234  0.0600  -0.0015       0.1253        0.0559   reported
effects are lifts, relative to control; 95% intervals
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; in 5 past experiments the outcome's treatment-to-control ratio was on average 0.6% higher than the index's (0.4% to 0.7% higher), and the experiments differ by no more than chance can explain; the lift gap's 0.95 interval leaves out zero in 0 of 6 arms that have one; this row's interval includes none of it
```

`incr.heterogeneity.test(by_country)` asks whether the effect differs between segments. Its answers leave out the error of the index's weights, which the rows' own intervals hold. With few past users, under about 5,000, they are too narrow, and a note says so.

```python
incr.heterogeneity.test(by_country)
```
```text
revenue_180d (predicted), treatment: no sign that the effect differs between segments (p = 0.557 on lift and 0.537 on diff)
Few or noisy segments can hide a difference: incr.heterogeneity.test_power says how often one would be found.

metric                    arm        scale  segments  finding       p_value  spread  pooled  pooled_lower  pooled_upper  reason
revenue_180d (predicted)  treatment  lift   2         inconclusive  0.557    0.0000  0.0467  null          null          interval_needs_three_segments
revenue_180d (predicted)  treatment  diff   2         inconclusive  0.537    0.0000  4.0450  null          null          interval_needs_three_segments

metric                    arm        segment  scale  effect  effect_lower  effect_upper  confidence  shrunk  shrunk_lower  shrunk_upper
revenue_180d (predicted)  treatment  eu       lift   0.0335  -0.0267       0.0973        0.95        0.0375  -0.0188       0.0970
revenue_180d (predicted)  treatment  us       lift   0.0600  -0.0015       0.1253        0.95        0.0559  -0.0012       0.1163
revenue_180d (predicted)  treatment  eu       diff   2.8881  -2.3739       8.1501        0.95        3.2414  -1.6676       8.1503
revenue_180d (predicted)  treatment  us       diff   5.2577  -0.1309       10.6463       0.95        4.8874  -0.1207       9.8955

note: revenue_180d (predicted): the intervals that compare or pool segments leave out the error of the index's weights, which each row's own interval holds; with few past users they are too narrow
```

To decide whom to treat, score each user and use the prediction as an ordinary column. `index.score(table)` adds `revenue_180d_index`.

```python
incr.targeting.rule(
    index.score(this_test),
    incr.Spec(arm="arm", control="control", unit="user", metrics=[incr.mean("revenue_180d_index")]),
    metric="revenue_180d_index",
    vary_by=["pre_revenue"],
    fraction=0.4,
)
```
```text
treat at most 40% of units: those with the highest predicted effect of 'treatment' on 'revenue_180d_index'
treat_alike: it is not shown that ranking units helps, so treat everybody alike, by the average
fitted on 4001 units, measured on 3999 others
inconclusive: it is not shown that units ranked higher gain more (p = 0.793, tested at 0.05)
group      n     share   predicted  effect   effect_lower  effect_upper
treated    1599  0.3998  6.3576     -0.3770  -8.8544       8.1004
others     2400  0.6002  5.7909     3.4649   -3.0862       10.0159
everybody  3999  1.0000  6.0175     1.8803   -3.4778       7.2384
95% intervals
```

Two pairs of calls look alike:

- For the average gap of one index over its past experiments, call `check.pooled`. For a table of gaps made elsewhere, call `incr.heterogeneity.test`, with a column `segment` or `experiment` and one row for each.
- For a model of your own that already predicts 180-day revenue, call `incr.long_term(incr.surrogate.scored("predicted_ltv", outcome="revenue_180d"))`. Use `incr.mean` on the scored column only where a refusal sends you there: it leaves out the check's note.

```python
own = this_test.with_columns(predicted_ltv=pl.col("revenue_14d") * 4)
model = incr.surrogate.scored("predicted_ltv", outcome="revenue_180d")
incr.analyze(own, arm="arm", control="control", metrics=[incr.long_term(model)])
```
```text
metric                    arm        control  treatment  effect  effect_lower  effect_upper  p_value  finding
revenue_180d (predicted)  treatment  39.6405  43.0096    0.0850  -0.0269       0.2098        0.142    reported
effects are lifts, relative to control; 95% intervals
note: revenue_180d (predicted): the interval holds only if the change reaches 'revenue_180d' through these columns alone, the weights are what moving a column does, the outcome is a straight line in them and these users are like the history's; no past experiment has shown whether that held
note: revenue_180d (predicted): the error of the model that scored the column is not in the interval
```

## Where the row is refused

The long-term row is one look at units assigned at random, one by one. It refuses looks (`sequential=`), whole clusters, an encouragement, units that chose their arm, a switchback and `trend=`. The refusal says what to do:

```python
incr.analyze(
    this_test,
    arm="arm",
    control="control",
    design=incr.Randomized(cluster="country"),
    metrics=[incr.long_term(index)],
)
```
```text
Unsupported: cluster='country': it takes units for independent, and those of one cluster are not
  try:  data=index.score(<a table with one row per user and no gaps, each column over the user's full window alone>) and incr.mean('revenue_180d_index') in place of incr.long_term(<the index of 'revenue_180d'>, ...); it leaves out the weights' error and the check's note; or without cluster=
  code: unsupported
```

The way out is to make the index an ordinary column and analyze that:

1. Make a table with one row per user and no gaps, each column over the user's full window alone.
2. Add the prediction: `index.score(table)`.
3. Analyze it with `incr.mean("revenue_180d_index")`, in the design you wanted.

It leaves out the error of the weights and the check's note, so the interval is narrower than the long-term row's would be.

- **From a table by day**, keep the users whose window is over and add up only the days inside it, then transform any column that needs it, and score. Never score days and add the scores up: the constant would be added once a day.

  ```python
  last = daily["day"].max()
  complete = daily.filter(pl.col("exposed") + 13 <= last, pl.col("day") < pl.col("exposed") + 14)
  per_user = complete.group_by("user", "arm", maintain_order=True).agg(
      pl.col("revenue_14d", "bought_14d").sum()
  )
  incr.analyze(
      short.score(per_user),
      arm="arm",
      control="control",
      metrics=[incr.mean("revenue_180d_index")],
  )
  ```
  ```text
  metric              arm        control  treatment  effect   effect_lower  effect_upper  p_value  finding
  revenue_180d_index  treatment  88.9589  88.6113    -0.0039  -0.0672       0.0637        0.907    inconclusive
  effects are lifts, relative to control; 95% intervals
  ```

- **From a log**, fetch a row per user with `exposures.units(spec, keep=["revenue_14d", "bought_14d"]).to_pyarrow()`, with `spec` the experiment's `incr.Spec`, drop the users without a value, and score.
- **Empty values that mean 0**: fill them before scoring, such as `table.with_columns(pl.col("revenue_14d").fill_null(0.0))`. Where they mean unknown, leave those users out and say so.

A few other refusals: a table by day without `days=`; a column of the index that the data lacks; and a `covariate=` that is one of the index's short-term columns, which would take the effect out. Any other column made after exposure is accepted as a covariate and takes the effect out just the same, so give only columns from before.

## How well it does

A simulation draws worlds where the true effect is known, and counts how often each 95% interval holds it. `±` is one standard error of the simulation.

### Coverage of the long-term effect

Users per experiment: Normal inputs 16,000 (24,000 over three arms), skewed and zero-heavy spend 200,000, yes/no and revenue outcomes 100,000. In the settings below the four conditions hold. Width is the row's half-width over that of waiting (lift). Numbers in brackets are past users.

| Setting | Lift covered | Difference covered | Width over waiting's |
|---|---|---|---|
| Normal inputs [500] | 0.955 ±0.010 | 0.963 ±0.010 | 0.78 |
| Normal inputs [5,000] | 0.956 ±0.005 | 0.956 ±0.005 | 0.75 |
| Normal inputs [200,000] | 0.954 ±0.005 | 0.954 ±0.005 | 0.75 |
| Skewed spend, 30% buy [500] | 0.882 ±0.016 | 0.863 ±0.017 | 0.98 |
| Skewed spend, 30% buy [5,000] | 0.915 ±0.014 | 0.915 ±0.014 | 0.96 |
| Skewed spend, 30% buy [200,000] | 0.930 ±0.013 | 0.930 ±0.013 | 0.85 |
| Zero-heavy spend, 10% buy [500] | 0.905 ±0.015 | 0.875 ±0.017 | 0.88 |
| Zero-heavy spend, 10% buy [5,000] | 0.920 ±0.014 | 0.882 ±0.016 | 0.88 |
| Zero-heavy spend, 10% buy [200,000] | 0.940 ±0.012 | 0.943 ±0.012 | 0.87 |
| Normal, adjusted for the covariate [5,000] | 0.953 ±0.005 | 0.952 ±0.005 | 0.65 |
| Three arms, the first treatment arm [5,000] | 0.950 ±0.005 | 0.951 ±0.005 | 0.75 |
| Three arms, the second treatment arm [5,000] | 0.955 ±0.005 | 0.953 ±0.005 | 0.76 |
| Past users also in the experiment, 31% of it [5,000] | 0.953 ±0.005 | 0.955 ±0.005 | 0.75 |

With 5,000 past users or more and Normal inputs, the row holds 95 of 100, adjusted or not, with three arms, and with past users also in the experiment. With skewed or zero-heavy spend and 500 to 5,000 past users it covered 0.86 to 0.92: skew asks for more past users.

In the next table the straight line is only an approximation, or wrong. All use 200,000 past users. "Index over truth" is the index's effect divided by the true one.

| Setting | Lift covered | Difference covered | Width over waiting's | Index over truth |
|---|---|---|---|---|
| Yes/no outcome, more buyers, index on spend and bought | 0.970 ±0.009 | 0.973 ±0.008 | 0.54 | 0.991 ±0.007 |
| Yes/no outcome, larger baskets, index on spend and bought | 0.835 ±0.019 | 0.833 ±0.019 | 0.53 | 0.541 ±0.024 |
| Revenue, more buyers, index on spend | 0.015 ±0.006 | 0.005 ±0.004 | 0.43 | 0.501 ±0.006 |
| Revenue, more buyers, index on spend and bought | 0.975 ±0.008 | 0.973 ±0.008 | 0.54 | 1.013 ±0.007 |
| Revenue, larger baskets, index on spend | 0.800 ±0.020 | 0.800 ±0.020 | 0.45 | 1.498 ±0.022 |
| Revenue, larger baskets, index on spend and bought | 0.930 ±0.013 | 0.930 ±0.013 | 0.54 | 0.781 ±0.027 |

A line through spend alone misses revenue that has a step and a curve. A 0/1 column mends the change that makes more people buy, and not the one that makes baskets larger.

### False alarms with no effect

How often the 95% interval excludes zero when treatment does nothing. A right interval does so 5 times in 100.

| Index | Users | Lift interval excludes 0 | Difference interval excludes 0 |
|---|---|---|---|
| Valid, 20,000 past users | 16,000 | 0.064 ±0.005 | 0.064 ±0.005 |
| Valid, 20,000 past users | 160,000 | 0.051 ±0.005 | 0.051 ±0.005 |
| Confounded, 20,000 past users | 16,000 | 0.050 ±0.005 | 0.050 ±0.005 |
| Confounded, 20,000 past users | 160,000 | 0.051 ±0.005 | 0.051 ±0.005 |
| Bent (a line through zero-heavy revenue), 200,000 past users | 16,000 | 0.049 ±0.005 | 0.048 ±0.005 |
| Bent (a line through zero-heavy revenue), 200,000 past users | 160,000 | 0.051 ±0.005 | 0.050 ±0.005 |

The false alarms stay near 0.05 even for a confounded or a bent index: an index moves only where treatment moves its columns. The row for the valid index with 16,000 users gave 0.064; the same row with another seed and 20,000 runs gave 0.048 ±0.002.

### What a check shows

With 200,000 past users and past experiments of 16,000 users each. `New` is the coverage of the row in a new experiment of the same world. The other columns are how often the check showed something, or the shares it printed. "No spread rejected" is how often the test that all experiments have the same gap said otherwise. A valid world has it, and "Average gap excludes 0", at 0.05.

The worlds: the index is **valid**; its weights are **confounded** and past effects go one way, or both ways; a change also moves the outcome **directly** (by 0.10 on average, or by 0 on average with a spread); the weights are confounded and **70%** of experiments leave the confounded column alone; an amount added to everyone puts them at a **level** 30% above the history's (control's mean is 10.4, not 8, in those rows).

| World | Past | New: lift | New: difference | Average gap excludes 0 | No spread rejected | Arms beyond error | Calls agree | By chance |
|---|---|---|---|---|---|---|---|---|
| Valid | 3 |  |  | 0.035 ±0.009 | 0.075 ±0.013 | 0.062 ±0.007 | 0.927 ±0.008 | 0.863 ±0.010 |
| Valid | 12 | 0.956 ±0.005 | 0.956 ±0.005 | 0.045 ±0.005 | 0.051 ±0.005 | 0.050 ±0.001 | 0.917 ±0.002 | 0.822 ±0.003 |
| Confounded, one way | 3 |  |  | 0.253 ±0.022 | 0.180 ±0.019 | 0.425 ±0.014 | 0.813 ±0.011 | 0.743 ±0.012 |
| Confounded, one way | 12 | 0.703 ±0.010 | 0.695 ±0.010 | 0.985 ±0.003 | 0.373 ±0.011 | 0.424 ±0.003 | 0.843 ±0.002 | 0.739 ±0.003 |
| Confounded, both ways | 3 |  |  | 0.062 ±0.012 | 0.675 ±0.023 | 0.472 ±0.014 | 0.831 ±0.010 | 0.510 ±0.009 |
| Confounded, both ways | 12 | 0.634 ±0.011 | 0.636 ±0.011 | 0.048 ±0.005 | 0.997 ±0.001 | 0.480 ±0.003 | 0.816 ±0.002 | 0.373 ±0.001 |
| Direct, mean 0.10 | 3 |  |  | 0.145 ±0.018 | 0.600 ±0.025 | 0.552 ±0.014 | 0.923 ±0.007 | 0.892 ±0.009 |
| Direct, mean 0.10 | 12 | 0.473 ±0.011 | 0.464 ±0.011 | 0.797 ±0.009 | 0.984 ±0.003 | 0.556 ±0.003 | 0.924 ±0.002 | 0.875 ±0.002 |
| Direct, mean 0 | 3 |  |  | 0.058 ±0.012 | 0.565 ±0.025 | 0.389 ±0.014 | 0.831 ±0.011 | 0.783 ±0.011 |
| Direct, mean 0 | 12 | 0.656 ±0.011 | 0.650 ±0.011 | 0.054 ±0.005 | 0.975 ±0.004 | 0.390 ±0.003 | 0.835 ±0.002 | 0.768 ±0.003 |
| Confounded, 70% still | 3 |  |  | 0.030 ±0.009 | 0.340 ±0.024 | 0.223 ±0.012 | 0.887 ±0.009 | 0.638 ±0.009 |
| Confounded, 70% still | 12 | 0.833 ±0.019 | 0.828 ±0.019 | 0.195 ±0.020 | 0.760 ±0.021 | 0.217 ±0.006 | 0.880 ±0.005 | 0.552 ±0.004 |
| Level 30% above | 3 |  |  | 0.330 ±0.024 | 0.085 ±0.014 | 0.363 ±0.014 | 0.915 ±0.008 | 0.848 ±0.010 |
| Level 30% above | 12 | 0.725 ±0.022 | 0.950 ±0.011 | 0.993 ±0.004 | 0.170 ±0.019 | 0.380 ±0.007 | 0.923 ±0.004 | 0.826 ±0.006 |

<details>
<summary>With 30 and 100 past experiments</summary>

| World | Past | New: lift | New: difference | Average gap excludes 0 | No spread rejected | Arms beyond error | Calls agree | By chance |
|---|---|---|---|---|---|---|---|---|
| Valid | 30 |  |  | 0.050 ±0.011 | 0.040 ±0.010 | 0.050 ±0.002 | 0.923 ±0.002 | 0.822 ±0.004 |
| Valid | 100 |  |  | 0.052 ±0.011 | 0.055 ±0.011 | 0.050 ±0.001 | 0.922 ±0.001 | 0.820 ±0.002 |
| Confounded, one way | 30 |  |  | 1.000 ±0.000 | 0.642 ±0.024 | 0.424 ±0.005 | 0.838 ±0.004 | 0.735 ±0.004 |
| Confounded, one way | 100 |  |  | 1.000 ±0.000 | 0.985 ±0.006 | 0.419 ±0.002 | 0.841 ±0.002 | 0.725 ±0.002 |
| Confounded, both ways | 30 |  |  | 0.052 ±0.011 | 1.000 ±0.000 | 0.475 ±0.005 | 0.816 ±0.004 | 0.351 ±0.002 |
| Confounded, both ways | 100 |  |  | 0.050 ±0.011 | 1.000 ±0.000 | 0.478 ±0.002 | 0.813 ±0.002 | 0.338 ±0.001 |
| Direct, mean 0.10 | 30 |  |  | 0.993 ±0.004 | 1.000 ±0.000 | 0.559 ±0.005 | 0.926 ±0.002 | 0.879 ±0.003 |
| Direct, mean 0.10 | 100 |  |  | 1.000 ±0.000 | 1.000 ±0.000 | 0.555 ±0.002 | 0.924 ±0.001 | 0.874 ±0.002 |
| Direct, mean 0 | 30 |  |  | 0.043 ±0.010 | 1.000 ±0.000 | 0.393 ±0.004 | 0.837 ±0.003 | 0.767 ±0.004 |
| Direct, mean 0 | 100 |  |  | 0.045 ±0.010 | 1.000 ±0.000 | 0.395 ±0.002 | 0.837 ±0.002 | 0.766 ±0.002 |
| Confounded, 70% still | 30 |  |  | 0.637 ±0.024 | 0.965 ±0.009 | 0.220 ±0.004 | 0.879 ±0.003 | 0.539 ±0.002 |
| Confounded, 70% still | 100 |  |  | 0.998 ±0.003 | 1.000 ±0.000 | 0.218 ±0.002 | 0.880 ±0.002 | 0.533 ±0.001 |
| Level 30% above | 30 |  |  | 1.000 ±0.000 | 0.280 ±0.022 | 0.388 ±0.004 | 0.924 ±0.002 | 0.825 ±0.004 |
| Level 30% above | 100 |  |  | 1.000 ±0.000 | 0.620 ±0.024 | 0.387 ±0.002 | 0.922 ±0.001 | 0.821 ±0.002 |

</details>

- **Three experiments show little.** In the failing worlds either the average gap or the spread was seen in 37% to 74% of checks. A quiet check of three experiments is weak evidence.
- **Twelve show most failures.** Either signal was seen in 79% of checks or more.
- **Direct effects that average 0** do not move the average; the spread shows them.
- **Read the share of arms beyond their own error.** It is near 0.05 for a valid index with many past users for the size of the experiments, and far above it in the failing worlds. With 500 past users and experiments of 200,000 it was 0.22 for a valid one. With few arms, one beyond its error proves little.
- **Agreement misleads.** In the world with direct effects of 0.10, calls agree in 92% of arms and the row covers 0.47.
- **An amount added to everyone moves the lift and not the difference**: the lift is held 0.73 of the time, the difference 0.95.

### A valid index with a small history

Twelve past experiments, all with a valid index.

| Past users | Each experiment | New: lift | New: difference | Average gap excludes 0 | No spread rejected | Arms beyond error | Calls agree | By chance |
|---|---|---|---|---|---|---|---|---|
| 500 | 20,000 | 0.968 ±0.009 | 0.968 ±0.009 | 0.172 ±0.019 | 0.068 ±0.013 | 0.072 ±0.004 | 0.940 ±0.003 | 0.866 ±0.005 |
| 500 | 200,000 | 0.960 ±0.010 | 0.958 ±0.010 | 0.593 ±0.025 | 0.158 ±0.018 | 0.215 ±0.011 | 0.998 ±0.001 | 0.983 ±0.003 |
| 5,000 | 20,000 | 0.975 ±0.008 | 0.973 ±0.008 | 0.052 ±0.011 | 0.060 ±0.012 | 0.053 ±0.003 | 0.938 ±0.003 | 0.868 ±0.005 |
| 5,000 | 200,000 | 0.978 ±0.007 | 0.970 ±0.009 | 0.172 ±0.019 | 0.043 ±0.010 | 0.070 ±0.004 | 0.997 ±0.001 | 0.984 ±0.002 |
| 50,000 | 20,000 | 0.975 ±0.008 | 0.975 ±0.008 | 0.033 ±0.009 | 0.058 ±0.012 | 0.055 ±0.003 | 0.937 ±0.003 | 0.869 ±0.005 |
| 50,000 | 200,000 | 0.978 ±0.007 | 0.978 ±0.007 | 0.070 ±0.013 | 0.030 ±0.009 | 0.048 ±0.003 | 0.997 ±0.001 | 0.984 ±0.002 |

A valid index can fail a check because its fitted weights are off: the check reads that as a gap. It checks clean from 50,000 past users with experiments of 200,000, and from 5,000 with experiments of 20,000. With 500, the larger the experiments, the more often the average gap excludes 0.

## Limits and cost

What a check cannot see and where the method stops is in [limitations](../limitations.md#surrogate-indexes).

The sums of a long-term metric grow with the square of the number of columns of the index, so keep them few. Timed on a laptop, 1,000,000 rows of one per user, median of three:

| Call | polars table | DuckDB |
|---|---|---|
| Three `incr.mean` metrics | 0.28 s | 0.07 s |
| `incr.long_term` with 3 inputs | 0.39 s | 0.07 s |
| `incr.long_term` with 14 inputs | 4.0 s | 2.2 s |
