# Quickstart: from a table to a decision

Five minutes, one table, no warehouse. You will see what changed, say what has to be true to ship, and get a verdict.

```bash
pip install increment polars
```

You need Python 3.12 or newer. This page uses Polars; pandas and PyArrow tables work the same way.

## 1. One row per user

A shop showed a new checkout to half of 20,000 users. The table says which version each user saw and what they did. The data is made up, so we know the truth: the new checkout makes 10% more users buy.

```python
import numpy as np
import polars as pl

import increment as incr

rng = np.random.default_rng(1)
n = 20_000
treated = rng.random(n) < 0.5
keen = rng.gamma(2, 1, n)  # some users always spend more than others
bought = rng.random(n) < np.where(treated, 0.33, 0.30)
users = pl.DataFrame(
    {
        "user_id": np.arange(n),
        "variant": np.where(treated, "treatment", "control"),
        "spent_before": 15 * keen,  # the month before the test
        "revenue": bought * keen * rng.gamma(4, 5, n),
        "purchased": bought,
        "refunded": bought & (rng.random(n) < 0.06),
    }
)
users.head(3)
```
```text
shape: (3, 6)
┌─────────┬───────────┬──────────────┬──────────┬───────────┬──────────┐
│ user_id ┆ variant   ┆ spent_before ┆ revenue  ┆ purchased ┆ refunded │
│ ---     ┆ ---       ┆ ---          ┆ ---      ┆ ---       ┆ ---      │
│ i64     ┆ str       ┆ f64          ┆ f64      ┆ bool      ┆ bool     │
╞═════════╪═══════════╪══════════════╪══════════╪═══════════╪══════════╡
│ 0       ┆ control   ┆ 37.409709    ┆ 0.0      ┆ false     ┆ false    │
│ 1       ┆ control   ┆ 12.098299    ┆ 3.932707 ┆ true      ┆ false    │
│ 2       ┆ treatment ┆ 64.831794    ┆ 0.0      ┆ false     ┆ false    │
└─────────┴───────────┴──────────────┴──────────┴───────────┴──────────┘
```

Users who did nothing need a row too, with 0. A table of buyers alone answers another question.

## 2. What changed?

Name the column of versions, the version to compare with, and what you measure.

```python
incr.analyze(
    users,
    arm="variant",
    control="control",
    unit="user_id",
    metrics=[incr.mean("revenue"), incr.conversion("purchased")],
)
```
```text
metric     arm        control  treatment  effect  effect_lower  effect_upper  p_value   finding
revenue    treatment  11.7224  13.4890    0.1507  0.0822        0.2236        7.46e-06  higher
purchased  treatment  0.2947   0.3334     0.1312  0.0856        0.1786        4.2e-09   higher
effects are lifts, relative to control; 95% intervals
decision: not_evaluated: give role='primary' to what must improve, and role='guardrail' with a margin to what must not get worse
```

Revenue per user went from 11.72 to 13.49, a lift of 15%. The interval is the honest part: anything from 8% to 22% fits this data, the true 10% among it. `higher` means that chance alone hardly explains it; `inconclusive` would mean not settled yet, never "no effect".

## 3. Say what has to be true to ship

Do this before the first user enters. A result you pick afterwards from many looks better than it is.

- **Primary:** what the change is for. It has to get better.
- **Guardrail:** what must not break. It may get worse by no more than a margin you name.
- **Secondary:** what helps you understand. It never decides.

```python
plan = incr.Spec(
    arm="variant",
    control="control",
    unit="user_id",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    metrics=[
        incr.mean("revenue", role="primary", better="higher", covariate="spent_before"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.01),
        incr.conversion("purchased", role="secondary", better="higher"),
    ],
)
plan.save("checkout.spec")
```

`allocation` is the split you planned; it lets Increment check that both versions got their share of users. `covariate` is something you knew about each user before the test. It takes out differences that were there already, so the interval gets shorter from the same users. `margin_diff=0.01` accepts up to one percentage point more users with a refund. A limit that is a share of today's rate, such as "no more than 10% more refunds than now", is `margin_lift=0.10` instead.

## 4. The verdict

```python
result = incr.analyze(users, plan)
result
```
```text
metric     arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding
revenue    treatment  11.7224  13.4890    0.1489  0.0839        0.2177        lift   0.95        2.97e-06  better
refunded   treatment  0.0168   0.0229     0.0062  0.0029        0.0095        diff   0.9         0.0274    no_worse
purchased  treatment  0.2947   0.3334     0.1312  0.0856        0.1786        lift   0.95        5.89e-09  better
decision: pass
arm sizes: consistent with each unit drawn on its own at these shares
```

`pass`: revenue is better, and refunds stay within the margin. Read the refunds, though. They did go up, by 0.6 points. More buyers explain about 0.2 of that; the rest is chance here, as in this made-up data the new checkout does not make a buyer ask for a refund. `no_worse` says "within what you accepted", not "unchanged".

## 5. When it does not pass

Suppose you had accepted 0.8 points more refunds, not 1:

```python
strict = plan.replace(
    metrics=[
        incr.mean("revenue", role="primary", better="higher", covariate="spent_before"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.008),
    ]
)
blocked = incr.analyze(users, strict)
blocked
```
```text
metric    arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding
revenue   treatment  11.7224  13.4890    0.1489  0.0839        0.2177        lift   0.95        2.97e-06  better
refunded  treatment  0.0168   0.0229     0.0062  0.0029        0.0095        diff   0.9         0.18      inconclusive
decision: block (guardrail_inconclusive: refunded with margin_diff=0.008)
arm sizes: consistent with each unit drawn on its own at these shares
guardrail_inconclusive: a guardrail is not shown to stay within its margin
```

Refunds rose by 0.62 points, less than the 0.8 you accepted, and it blocks all the same. Any rise up to 0.95 points fits this data, and that is beyond the limit. An estimate inside a limit does not show that the limit holds: `no_worse` needs the whole interval inside it. So a script reads the verdict, and does not compare `effect` with the limit itself:

```python
blocked.decision.verdict, blocked.decision.reasons, blocked.row(metric="refunded").finding
```
```text
('block', ('guardrail_inconclusive',), 'inconclusive')
```

A primary blocks in the same way. With the first 1,500 users alone:

```python
early = incr.analyze(users.head(1_500), plan)
early
```
```text
metric     arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value  finding
revenue    treatment  13.8409  14.2523    0.0990  -0.1052       0.3499        lift   0.95        0.368    inconclusive
refunded   treatment  0.0160   0.0293     0.0132  0.000396      0.0266        diff   0.9         0.676    inconclusive
purchased  treatment  0.3115   0.3404     0.0929  -0.0563       0.2656        lift   0.95        0.236    inconclusive
decision: block (primary_inconclusive: revenue)
arm sizes: consistent with each unit drawn on its own at these shares
primary_inconclusive: a primary is not shown to differ, or to stay within its margin
```

`block` means that what you asked for is not shown. It does not mean that the change failed. Do not look again tomorrow and stop once it passes: that finds effects that are not there. Plan for [several looks](looks.md), or fix the number of users beforehand:

```python
past = users.filter(pl.col("variant") == "control")  # use last month's users
revenue = incr.mean("revenue", covariate="spent_before")
incr.sample_size(incr.Baseline.from_data(past, revenue), plan, metric="revenue", lift=0.10)
```
```text
Plan(n_total=16614, n_control=8307, n_treatment=8307, lift=0.1 (+10%), power=0.8, alpha=0.05,
     alternative='two-sided', pilot_units=9969)
```

To find a lift of 10% in four of five experiments, this shop needs 16,614 users.

## 6. Keep it, send it

```python
result.save("checkout.result")  # incr.load("checkout.result") gives it back
incr.dashboard.html(users, plan, path="checkout.html", title="New checkout")
```

The page is drawn by an extra: `pip install "increment[dashboard]"`. It opens in any browser and needs no network. Readout has the answer, Health the checks of the data, and Report a sheet to print with every number as CSV.

## Next

| You want to | Read |
|---|---|
| read the tables where they are, in a warehouse | [From a warehouse](warehouse.md) |
| know how many users you need | [Planning](planning.md) |
| see where it works, and where not | [Segments](segments.md) |
| look while the test runs | [Looks](looks.md) |
| find any other question, option or word | [the API page](../api.md) |
| know what to be careful with | [Limitations](../limitations.md) |
