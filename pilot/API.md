# What a user writes

**A proposal**, decided by the rebuild's coordinator on the owner's behalf; he can overrule any of it. `incr` stands in for the final import name. The page proposes how things are written; what is computed, and every default, is the current package's. The printed numbers come from running that package on seeded example tables. The column names are the proposed ones. Every share, rate and margin is a fraction: `0.05` is 5%. Journeys 1 to 5 use one table, `df`, with one row per user: `user_id`, `variant`, `country`, `enrolled_at`, `revenue`, `orders`, `purchased`, `refunded`, `pre_revenue`.

## The journeys

### 1. A plain A/B test
You ran a test and want to know what the treatment did to revenue per user, revenue per order and the purchase rate.
```python
import incr
result = incr.analyze(
    df, arm="variant", control="control",  # df: polars, pandas or pyarrow
    metrics=[
        incr.mean("revenue"),              # average per user
        incr.ratio("revenue", "orders"),   # total revenue over total orders
        incr.conversion("purchased"),      # share of users with True or 1
    ],
)
result.to_frame()                          # a polars frame, because df was polars
```
```text
metric          arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding       reason
revenue         treatment  16.2405  17.1514    0.0561  0.0268        0.0862        lift   0.95        0.000139  higher        null
revenue/orders  treatment  13.5079  13.6649    0.0116  -0.0161       0.0402        lift   0.95        0.416     inconclusive  null
purchased       treatment  0.6992   0.7142     0.0214  0.0033        0.0398        lift   0.95        0.0201    higher        null
```
There is one row per metric and treatment arm. `effect` is on the row's `scale`: a `lift` is relative to control (0.0561 is 5.6% higher), a `diff` is in the metric's own units. `confidence` is the confidence level of that row's interval, and `finding` says in one word what the row concluded. For a conversion, the finite-sample test is used when the counts are small for the level the row is tested at, and the usual large-sample test otherwise; here the counts are large.

To test one side only, pass `alternative="greater"` (treatment above control) or `"less"`. It applies to the whole call. A one-sided mean or ratio row then shows a two-sided interval at `1 - 2·alpha`, so `confidence` reads 0.90 at `alpha=0.05` and the bound on the tested side is the one-sided bound; a finite-sample conversion row shows an interval open on the other side. Journey 4 says what a one-sided call does to each role.

### 2. Adding a pre-experiment covariate (CUPED)
Last month's spend predicts this month's. Name it on the metric.
```python
incr.analyze(df, arm="variant", control="control", metrics=[
    incr.mean("revenue"),
    incr.mean("revenue", covariate="pre_revenue", name="revenue_cuped"),
])
```
```text
metric         arm        control  treatment  effect  effect_lower  effect_upper  scale  confidence  p_value   finding  reason
revenue        treatment  16.2405  17.1514    0.0561  0.0268        0.0862        lift   0.95        0.000139  higher   null
revenue_cuped  treatment  16.2405  17.1514    0.0648  0.0392        0.0910        lift   0.95        4.11e-07  higher   null
```
A metric with a covariate is the adjusted metric: `control` and `treatment` stay each arm's plain average, and the covariate changes the effect and its interval. To see both, declare both, as here. Decide which one you will act on before you look.

### 3. Reading it by segment
```python
incr.analyze(df, arm="variant", control="control", metrics=[incr.mean("revenue")], by="country")
```
```text
metric   segment  arm        control  effect  effect_lower  effect_upper  scale  confidence  p_value  finding  reason
revenue  apac     treatment  16.1243  0.0711  0.0067        0.1397        lift   0.95        0.0300   higher   null
revenue  eu       treatment  16.0687  0.0544  0.0009        0.1107        lift   0.95        0.0464   higher   null
revenue  us       treatment  16.3869  0.0513  0.0105        0.0936        lift   0.95        0.0132   higher   null
```
Each segment is analysed on its own. There is no overall row: that is the call without `by`. A frame never has more than twelve columns, so the extra key moves `treatment` to full detail. Segments are selected together: for a randomized design at a false discovery rate of 10% (`segment_fdr=`; `segment_correction=` picks Bonferroni or none). `finding` reads `higher` or `lower` only for a selected segment, an unselected one reads `inconclusive`, and full detail has the flag itself, `selected`. A selected segment's interval allows for the selection. A `by` call decides nothing: its `result.decision` is `not_evaluated`, reason `incomplete_scope`. The decision is made by the call without `by`.

### 4. Guardrails and several metrics deciding together
Revenue must go up, refunds must not get worse by more than one percentage point, and the purchase rate is worth knowing.
```python
result = incr.analyze(
    df, arm="variant", control="control",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}, scheme="independent"),
    metrics=[
        incr.mean("revenue", role="primary", better="higher"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.01),
        incr.conversion("purchased", role="secondary", better="higher"),
    ],
)
result.decision, result.to_frame()
```
```text
Decision(verdict='pass', reasons=())
metric     arm        control  treatment  effect   effect_lower  effect_upper  scale  confidence  p_value   finding   reason
revenue    treatment  16.2405  17.1514    0.0561   0.0268        0.0862        lift   0.95        0.000139  better    null
refunded   treatment  0.0317   0.0309     -0.0009  -0.0049       0.0032        diff   0.90        0.000007  no_worse  null
purchased  treatment  0.6992   0.7142     0.0214   0.0033        0.0398        lift   0.95        0.0236    better    null
```
Primaries share `alpha` between them, and between treatment arms when there are several. A guardrail tests that the metric did not move the wrong way by more than its margin, on the margin's scale: `margin_diff=0.01` is one percentage point, tested and shown as a `diff`; `margin_lift=0.05` would be 5% of the control arm's value, shown as a `lift`. It uses the full `alpha` on one side, so its interval is the one-sided kind described in journey 1: the upper end, 0.0032, is inside the margin. Secondaries are selected together at `fdr`. The purchase rate's p-value is 0.0236 here against 0.0201 in journey 1: a secondary's p-value is compared with the others at levels far stricter than its own, and for those its counts are small, so it is the finite-sample one. The interval is the same.

`better` never changes a test; it names the good side, so a row reads `better` or `worse` where an undirected metric reads `higher` or `lower`. A primary needs it: a two-sided primary with no `better` cannot pass, however clear its result. `alternative` is call-wide. A one-sided `alternative` must point the way every primary's `better` does, or the call is refused, and it leaves every metric with a margin alone. A secondary selected in a one-sided call shows only the bound on the tested side; the other end is null. A metric with no role and no margin is tested on the call's side; with no role a metric is reported unadjusted, whatever else the call holds.

There is one decision, however many arms. The first line that holds, in any treatment arm, gives the verdict:

1. `not_evaluated`: no primary is declared, a primary's row is unavailable, or the call has `by`.
2. `block`: a primary is inconclusive or worse, or its direction is not established.
3. `not_evaluated`: a two-sided primary has no `better`, or a guardrail's row is unavailable.
4. `block`: a guardrail is not shown to be no worse, the arm sizes do not fit the declared allocation, or they could not be checked because `allocation` and `scheme="independent"` were not both declared.
5. `pass`.

The arm-size check is a sample-ratio test that stays valid under repeated looks, run at 0.001; its numbers are in `result.sample_ratio`. `reasons` holds the codes behind the verdict, and an arm-size code is listed whatever the verdict: `primary_inconclusive`, `primary_worse`, `primary_unavailable`, `direction_unspecified`, `direction_not_established`, `guardrail_inconclusive`, `guardrail_unavailable`, `allocation_mismatch`, `allocation_not_declared`, `incomplete_scope`. A metric with no role is reported and decides nothing.

### 5. Looking during the experiment
You want to look every day and stop early without inflating false positives. Write the plan down before the first outcome is read.
```python
spec = incr.Spec(
    arm="variant", control="control", unit="user_id", exposed="enrolled_at",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}, scheme="independent"),
    metrics=[incr.conversion("purchased", role="primary", better="higher")],
    sequential=incr.Sequential(method="exact"),
)
spec.save("checkout.spec")
look = incr.analyze(users_so_far, spec)                                   # the first look
look.save("checkout.look")
look = incr.analyze(users_so_far, previous=incr.load("checkout.look"))    # every later look: the plan is read from the look
```
```text
metric     arm        effect  effect_lower  effect_upper  scale  confidence  finding       reason
purchased  treatment  0.0214  -0.0231       0.0680        lift   0.95        inconclusive  null
```
A `Spec` is the keywords of `analyze` as one value, checked without data; it is passed after the data, saved with `.save` and changed with `spec.replace(by="country")`. The interval holds at every look, so it is wider than journey 1's on the same 20,000 users, and `look.decision` is `block` with `primary_inconclusive` until it clears zero. A sequential method reports no p-value and no arm values, so the frame has neither. You choose one method for the whole plan. `"exact"` is finite-sample: every metric must be a conversion, with no covariate. `"asymptotic"` takes means, ratios and conversions, for one treatment arm, and is tuned to the users expected at the decision, all arms together: `incr.Sequential(method="asymptotic", expected_units=40_000)`.

A sequential plan makes these demands. `unit`, `exposed` and a design with `allocation` and `scheme="independent"` are declared. Each look passes every user whose outcomes are final, with all of that user's metrics together, and a value never changes once a look has read it. Users are taken in the order of `exposed`, then unit id, never row order. `previous` verifies that the plan is unchanged and that the earlier look's users, arms and values are an unchanged beginning of this table; if not it refuses, and that sequence cannot be continued. Leaving `previous` out starts a new sequence, which the package cannot detect on a dataframe. A daily check is a look, not `trend=`.

### 6. A switchback
Two stores switch between control and treatment over time. In each cycle of five periods, four are treated; both stores follow one schedule; the first step of each period is discarded as washout.
```python
law = incr.switchback.FixedCount(
    periods=5, treated={"treatment": 4},   # per cycle: 5 periods, 4 treated, 1 control
    shared=True,                           # one draw per cycle for every store; False: each store draws its own
    washout=1, observe=1,                  # steps per period: 1 discarded, then 1 kept
)
schedule = incr.switchback.draw(           # before launch: the assignment log, reproducible from the seed
    law, units=["north", "south"], cycles=48, seed=29,
    control="control", unit="store", cycle="block", period="position", arm="arm",
)
schedule.to_frame()                        # store, block, position, arm: 480 rows for your scheduler
result = incr.analyze(
    observations.join(forecasts, on=["store", "block", "position"]),   # one row per store, block, position, step
    design=schedule,                       # supplies each period's arm and names unit and control: none is repeated
    metrics=[
        incr.mean("orders", role="primary", better="higher"),
        incr.mean("orders", covariate="forecast", name="adjusted_orders", role="primary", better="higher"),
        incr.ratio("refund", "returns", name="refund_per_return", role="primary", better="lower"),
    ],
)
```
```text
metric             arm        control  effect  effect_lower  effect_upper  scale  confidence  p_value  finding       reason
orders             treatment  45.8958  1.5052  -0.1017       3.1121        diff   0.9833      0.0244   inconclusive  null
adjusted_orders    treatment  null     2.0668  1.0572        3.0763        diff   0.9833      0.00001  better        unsupported_construction
refund_per_return  treatment  null     null    null          null          diff   0.9833      null     unavailable   zero_denominator
```
A switchback is tested on `diff`: 1.5 more orders per store per kept window. Of the two arm values, the design reports `control` only. A forecast-adjusted row has no `control` value and no `lift`, and its `reason` says so; the row's effect and finding stand. For the other rows the `lift` is in full detail. Three primaries share `alpha`, which is why `confidence` is 0.9833 and 0.0244 is inconclusive. `draw` names the columns the analysed table must carry: the unit, the cycle, the period and a step column (`step=`, by default `"step"`). A forecast used as a covariate comes with two clock columns, `forecast_at` and `assigned_at`, and the call is refused unless every forecast was made before the first assignment. The other laws are `incr.switchback.Paired` (each two-period cycle is control-then-treatment or the reverse) and `incr.switchback.Coin` (a coin per window). `incr.switchback.check(observations, design=schedule)` reports what the schedule realised before you read an outcome. For timestamped events, the law takes a calendar and `draw` takes `time=` in place of the step column:
```python
law = incr.switchback.FixedCount(
    periods=4, treated={"treatment": 2}, shared=False, washout=0, observe=1,              # a period lasts washout + observe steps
    first_step=datetime(2025, 3, 1, tzinfo=UTC), step_length=timedelta(minutes=30),       # so here a period is one 30-minute step
)
schedule = incr.switchback.draw(law, units=stores, cycles=20, seed=7, control="control", unit="store", time="at")
result = incr.analyze(events, design=schedule, metrics=[incr.mean("orders", missing="zero")])   # events: store, at, orders
```
An event belongs to the period its timestamp falls in. `missing="zero"` says the feed records every order, so a step with no rows had none; without it such a step is unobserved. `cycle=`, `period=` and `arm=` then name columns of `schedule.to_frame()` only, which also has `period_start` and `period_end`.

### 7. Sizing an experiment before launch
```python
rate = incr.Baseline.conversion(0.10)                 # 10% of users purchase today
incr.sample_size(rate, lift=0.10)                     # users needed to detect +10% with 80% power
spend = incr.Baseline.mean(20.0, 20.0)                # mean 20, standard deviation 20
incr.power(spend, lift=0.02, n_control=25_000)        # the power 25,000 per arm gives against +2%
incr.mde(spend, n_control=25_000)                     # the smallest lift 25,000 per arm detects
```
```text
Plan(n_control=15597, n_treatment=15597, n_total=31194, lift=0.1, power=0.8, alpha=0.05, alternative='two-sided')
Plan(n_control=25000, n_treatment=25000, n_total=50000, lift=0.02, power=0.6087, alpha=0.05, alternative='two-sided')
Plan(n_control=25000, n_treatment=25000, n_total=50000, lift=0.0251, power=0.8, alpha=0.05, alternative='two-sided')
```
Every solver takes `power=`, `alpha=`, `alternative=` and `allocation=` and returns the same `Plan`. With no data to name the arms, the keys of `allocation` are the words `"control"` and `"treatment"`: `allocation={"control": 0.3, "treatment": 0.7}`; the default is equal shares. A conversion is sized for the test journey 1's rule will give it; sizing for the finite-sample one can take a minute. Given a spec, a solver sizes one metric for its role in the plan: `incr.sample_size(spend, spec, metric="revenue", lift=0.03)` reads its share of `alpha`, the `alternative` and a sequential plan from the spec. A baseline is numbers you know (`Baseline.mean(mean, sd, rho=0.0)`, `Baseline.conversion(rate)`, `Baseline.ratio(...)`; `rho` is the covariate's correlation with the metric) or a table of past users read with the metric you will use: `incr.Baseline.from_data(last_month, incr.mean("revenue", covariate="pre_revenue"))`. A baseline from data widens the measured variance a little, to allow for the pilot's size. On the example table it needs 14,416 users per arm for a 3% lift, against 19,159 without the covariate.

### 8. The same analysis in a warehouse
The events stay in the warehouse. You declare who was exposed and what is measured on them, as Ibis tables.
```python
purchases = incr.measure.Events(con.table("purchases"), time="purchased_at")   # an events table and its time column, once
exposures = incr.Exposures(
    con.table("exposures"), unit="user_id", arm="variant", exposed="exposed_at",
    start="2025-01-15", end="2025-02-15", observed_through="2025-03-01",
    measures={
        "revenue": incr.measure.total(purchases, "amount", days=14),
        "pre_revenue": incr.measure.total(purchases, "amount", pre_days=14),
        "orders": incr.measure.count(purchases, days=14),
        "purchased": incr.measure.occurred(purchases, days=14),
    },
)
spec = incr.Spec(control="control", metrics=[
    incr.mean("revenue", covariate="pre_revenue"), incr.ratio("revenue", "orders"), incr.conversion("purchased"),
])
result = incr.analyze(exposures, spec)                                   # one query; reads as journey 1

summary = incr.summarize(exposures, spec, by=["country", "platform"], trend="cumulative")   # experimental: one query, several readings
incr.analyze(summary, spec)                                              # overall, with the decision
incr.analyze(summary, spec.replace(by="country"))                        # by segment
incr.analyze(summary, spec.replace(trend="cumulative"))                  # day by day
```
Metrics name measures as they name columns. `arm` is not passed: the exposures already say it. `start` and `end` are days, both included. `observed_through` is required: the last day for which your events tables are complete, usually yesterday, earlier if the pipeline lags. Every unit's window is over once it reaches `end` plus the longest `days`, less one. An events table is matched on the unit column, which must have the same name there (`user_id`). Windows count calendar days from each unit's own exposure: `days=14` is the exposure day and the 13 after it, so "within 7 days" is `days=7`, and `days=8` if seven full days after exposure are meant. A unit whose window is not over by `observed_through` is left out of that metric and counted. `incr.measure` also has `distinct`, `average`, `daily_average`, `min` and `max`.

For means, ratios, conversions and one numeric covariate, only per-arm aggregates leave the warehouse. A quantile, a statistic of your own and a sequential look bring back one row per unit, so a `Summary` cannot serve them: they read `exposures`. A `Summary` holds the readings it was asked for, from one moment of the tables; a reading it lacks is refused with the call that captures it. Definitions kept in YAML load into the same values: `defs = incr.warehouse.load("definitions/", con)`, then `incr.analyze(defs.exposures("checkout"), defs.spec("checkout"))`.

### 9. Reading, saving and reopening a result
With journey 4's `result`:
```python
print(result)                        # a table for people; in a notebook it renders as HTML
result.to_frame()                    # at most 12 columns, in the library the data came in; backend="pandas" picks another
result.to_frame(detail="full")       # every column, listed below
row = result.row(metric="revenue", arm="treatment")   # the one row with these keys (also segment=, date=, estimand=)
row = result.rows[0]                 # or by position, in the frame's order
row.lift, row.lift_lower, row.lift_upper              # a row has every full-detail column as an attribute
result.decision.verdict, result.decision.reasons     # 'pass', ()
result.sample_ratio                  # SampleRatio(counts={'control': 10084, 'treatment': 9916}, expected={...}, finding='consistent')
result.notes                         # cautions, such as a skewed ratio denominator
result.save("checkout.result")
again = incr.load("checkout.result") # the same Result, with again.spec and again.provenance
```
Full detail has the default columns and `treatment`, then `control_arm`, `n_control`, `n_treatment`, `lift`, `lift_lower`, `lift_upper`, `diff`, `diff_lower`, `diff_upper`, `se`, `df`, `role`, `alternative`, `method` and `selected`; a feature that adds numbers adds its columns here. The default frame's `effect`, `effect_lower` and `effect_upper` are whichever of the `lift` or `diff` trio the row's `scale` names, so `row.lift_upper` and `row.diff_upper` are the names to use when you know the scale you want. With arms `control`, `a` and `b` there are two rows per metric: `arm` is `a` or `b`, and `treatment` is that arm's value. Rows without a role are not corrected for the number of arms. A file written by another release raises `StaleArtifact`, naming the release to pin or the call to run again.

### 10. A refusal, and the fix
```python
incr.analyze(df, arm="variant", control="ctrl", metrics=[incr.mean("revenue")])
```
```text
InvalidArgument: unknown_control: control='ctrl'; allowed: ('control', 'treatment'); control names
the arm that the others are compared with; incr.analyze(..., control=<one of ['control', 'treatment']>)
```
Every refusal is an `incr.IncrError` with five fields: `e.code` (`"unknown_control"`), `e.field` (`"control"`), `e.value` (`"ctrl"`), `e.allowed` (`None` when there is no list to give) and `e.route`, the call that works. Three null revenues raise `InvalidData` `missing_values`, and its route gives the choices: `incr.mean("revenue", missing="zero")` if no value means no purchase, `missing="skip"` if it means not measured. Passing a spec and a keyword the spec already sets raises `InvalidArgument` `conflicting_option`, not a Python error. Some combinations are refused as `Unsupported`, and the route says what to write instead:

| Refused | `e.route` |
|---|---|
| a quantile as a guardrail: `incr.quantile("latency_ms", 0.9, role="guardrail", ...)` | `incr.conversion(<a 0/1 column: latency_ms over your limit>, role="guardrail", better="lower", margin_diff=...)`, and `incr.quantile("latency_ms", 0.9)` with no role to report the quantile |
| a one-sided `alternative` in a call with a quantile | `alternative="two-sided"`, or the quantile in a call of its own |
| a covariate on a quantile | `incr.quantile("latency_ms", 0.9)`, without `covariate=` |
| a percentile cap (`upper_percentile` in loaded definitions) | `cap=<a fixed value>`, for example the 0.99 quantile of the column before the experiment; with no earlier data, a value you can defend before looking |
| `cap=` or `floor=` on a ratio | cap the numerator column before the call: `df.with_columns(pl.col("revenue").clip(upper_bound=500))` |

In every case a refusal comes before any number is computed. Data that is merely thin never raises: journey 6's ratio has no returns under treatment, so that one row is empty with `reason="zero_denominator"` and the others stand. In a default frame a null cell always has a `reason` on its row.

## Where everything else attaches

| You want | You write | Kind |
|---|---|---|
| The finite-sample conversion test always; capping extreme values | `incr.conversion("purchased", method="exact")`; `incr.mean("revenue", cap=500.0, floor=0.0)`. A percentile cap is taken from earlier data: `cap=float(last_month["revenue"].quantile(0.99))` | metric option |
| A quantile; retention; a statistic of your own | `incr.quantile("latency_ms", 0.9)`; `incr.retention("active", band=(7, 14))`; `incr.custom("orders", fn)`, where `fn(treatment, control)` returns `{"estimate": ..., "p_value": ...}` | metric kind |
| A Bayesian readout | `incr.mean("revenue", prior=incr.bayes.Normal(0.0, 0.10))`, also `incr.bayes.StudentT` and `incr.bayes.Mixture`: full detail gains `posterior`, `posterior_lower`, `posterior_upper`, `chance_better` | metric option |
| Missing values; several covariates; a category such as country; a model's prediction (CUPAC) | `missing="zero"` or `"skip"`; `covariate_missing="zero"` or `"mean"`; `covariate=["pre_revenue", "plan"]`; `covariate="country"`; a prediction column is a covariate | metric option |
| Days | `incr.analyze(daily, arm="variant", control="control", unit="user_id", date="event_day", exposed="exposed_on", trend="cumulative", metrics=[...])`: one row per `date`, each using all data up to that day; `trend="daily"` uses that day's only. Every such row's `finding` is `monitoring`: it is for watching and is no verdict. A window: `incr.mean("revenue", days=14)` | columns, keyword |
| Clusters; triggered users | `design=incr.Randomized(cluster="store_id")`; `incr.Exposures(..., trigger=incr.measure.occurred(views))` | design; data declaration |
| Health and sample-ratio checks | `incr.health.check(df, spec)`: rows of `check`, `finding`, `p_value`, `reason`. The sample-ratio check is the same always-valid test in every call, sequential or not | submodule |
| Differences across segments, pooling, rollout | `incr.heterogeneity.test(by_result)`, `.contrast(by_result, "us", "eu")`, `.rollout(by_result, cost=...)` | submodule, on a `by` result |
| Effect models and targeting | `incr.targeting.fit(df, spec, metric="revenue", vary_by=["spend"], seed=7)`, `.validate(...)`, `.rule(..., fraction=0.4).predict(new_users)` | submodule |
| An encouragement design; an observational comparison | `design=incr.Encouragement(uptake="clicked")`: rows gain the key `estimand`, with `itt` on `lift` and `uptake` and `late` on `diff`, and `treatment` moves to full detail; `design=incr.Observational(adjust=["tenure_days", "plan_tier"], seed=7)`, then `incr.observational.sensitivity(result)` | design |
| Logged-policy comparison; assignment; bandit weights | `incr.logged_policy.compare(trace, target=new_policy, reference=old_policy)`; `incr.assignment.compile(config).assign("cart", "user-42")`, which returns an `Assignment`; its `.holdout("shopping", "user-42")` says whether a unit is held out; `incr.assignment.bandit_weights(arm_stats, maximize="clean")` returns a `BanditWeights`. The configuration and its records keep whole basis points, the published format the JavaScript SDK reads | submodule |
| Sitewide impact; overlapping experiments | `incr.sitewide.impact(exposures, spec, metric="revenue_total")` reads the site's totals from the events tables behind an `Exposures`, so it needs the warehouse and a metric that is an unwindowed total or count; `incr.overlap.analyze(df, arms=["checkout", "promo"], controls=["off", "off"], metrics=[...])`; `incr.overlap.scan(history, ...)` | submodule |
| Your own aggregates; artifacts | `summary = incr.Summary.from_stats(stats, metrics=[incr.mean("revenue"), incr.conversion("purchased")])`, where `stats` has a row per metric and arm with `n`, `mean`, `sd` (for a conversion `n`, `successes`), then `incr.analyze(summary, control="control")`; `ref = incr.artifacts.publish(exposures, "s3://bucket/checkout")`, later `incr.analyze(incr.load(ref), spec)` | experimental; submodule |
| Specifications; the dashboard | `incr.Spec(...)` refuses whatever can be refused without data; `.replace(...)`, `.save(path)`, `incr.load(path)`; `incr.dashboard.show(df, spec.replace(by="country"))`, `incr.dashboard.html(df, spec, path="checkout.html")` | declaration; submodule |
| Sizing a sequential plan or a switchback; a schedule you did not draw | with `sequential=` in the spec, `incr.sample_size(base, spec, metric=..., lift=0.02)` returns the `Sequential` to declare as `plan.sequential`; `base = incr.Baseline.from_data(pilot, incr.mean("orders"), design=schedule)`, then `incr.sample_size(base, diff=2.0)`, `incr.power`, `incr.mde`; `incr.switchback.unusable_chance(law, units=48)`; `incr.switchback.Schedule(law, log, control="control", ...)` with `draw`'s column keywords | the same solvers; design |

## Keyword reference

One table per call. "none" under Default means the keyword is required whenever the last column says so. A column is given by its name.

| `incr.analyze(data, spec=None, *, ...)`; `incr.Spec(...)` takes the keywords | Values | Default | Required when |
|---|---|---|---|
| `data` | a polars, pandas or pyarrow frame, or an Ibis table, with one row per unit (per unit and day with `date=`; per unit, cycle, period and step, or per event, for a switchback); an `incr.Exposures`; a `Summary` | none | always |
| `spec` | an `incr.Spec`. A keyword it already sets is refused; one it leaves unset may be given | `None` | never |
| `metrics` | a list of metrics with distinct names | none | always, in the spec or as a keyword |
| `arm` | column | none | always, unless `data` is an `Exposures` or `design` is a switchback schedule: they declare it, and naming it again is refused |
| `control` | a value of the arm column | none | always, unless `design` is a switchback schedule, which declares it |
| `unit` | column | `None`: each row is taken as one unit | with `date=` or `sequential=`. When given, a repeated unit is refused. An `Exposures` or a schedule declares it |
| `by` | column | `None`: no split | never |
| `exposed` | column: a date, a timestamp, or a number that orders arrival | `None` | with `sequential=`, `trend=`, a metric's `days=` or `incr.retention`, on a dataframe |
| `date`, `trend` | a column of dates; `"daily"` or `"cumulative"` | `None`: one row for the whole table | `date` when rows are per unit and day. `trend` needs `date` on a dataframe; an `Exposures`, or a `Summary` taken from one, supplies the day axis, and `date` is not passed |
| `design` | `incr.Randomized(...)`, a switchback schedule, `incr.Encouragement(...)`, `incr.Observational(...)` | `incr.Randomized()` | `Randomized(allocation=..., scheme="independent")` with `sequential=`, and for a decision to `pass` |
| `alpha` | 1e-6 to 0.5 | `0.05` | never |
| `alternative` | `"two-sided"`, `"greater"`, `"less"`: treatment against control, for every metric without a margin. In the solvers it is the side of the one test being sized | `"two-sided"` | never. It has no per-metric form |
| `fdr` | a fraction: the false discovery rate secondaries are selected at | `0.10` | never |
| `segment_correction`, `segment_fdr` | `"fdr"`, `"bonferroni"`, `"none"`; a fraction | by design: `"fdr"` at `0.10` for a randomized design, `"none"` for an encouragement, `"bonferroni"` under an asymptotic sequential plan | never |
| `sequential` | `incr.Sequential(...)` | `None` | never |
| `previous` | the `Result` of the look before. It carries the plan, so no spec or other keyword is passed with it | `None` | at every look after the first |

| `incr.mean(column)`, `incr.conversion(column)` (bool or 0/1), `incr.ratio(numerator, denominator)`, `incr.quantile(column, q)` | Values | Default | Required when; limits |
|---|---|---|---|
| `name` | text | the column; `"numerator/denominator"` for a ratio | two metrics would share a name |
| `covariate` | a pre-experiment column, numeric or categorical, or a list of them | `None` | never |
| `role` | `"primary"`, `"guardrail"`, `"secondary"` | `None`: reported, decides nothing | never |
| `better` | `"higher"`, `"lower"` | `None`: findings read `higher` or `lower` | for a guardrail; and a two-sided primary without it cannot pass |
| `margin_lift`, `margin_diff` | a fraction of the control arm's value, tested on `lift`; the metric's own units, tested on `diff`. Positive | `None` | exactly one of them for a guardrail. On any other metric with `better`, one may be given: the metric is then tested one-sided, for not being worse than the margin |
| `missing` | `"refuse"`, `"zero"`, `"skip"` (leave the unit out of this metric) | `"refuse"` | never |
| `covariate_missing` | `"refuse"`, `"zero"`, `"mean"` | `"refuse"` | never |
| `cap`, `floor` | fixed upper and lower values, applied after `missing` | `None` | never. `mean` only |
| `method` | `"exact"`: always the finite-sample test | `None`: the finite-sample test when the counts are small for the level the row is tested at, the large-sample one otherwise | never. `conversion` only, and not with a covariate |
| `prior` | `incr.bayes.Normal(mean, sd)`, on the lift | `None` | never |
| `days` | a whole number: the exposure day and the days after it | `None`: every day | never. Needs `date=` and `exposed=`; in a warehouse the window is the measure's |
| on `incr.quantile` | `name`, `role`, `better`, `missing` only | | a covariate, a guardrail role or a one-sided `alternative` is refused as `Unsupported`; journey 10 prints the routes |

| What combines | `covariate` | guardrail with a margin | one-sided `alternative` | `cap`, `floor` | `sequential=` |
|---|---|---|---|---|---|
| `mean` | yes | yes | yes | yes | `method="asymptotic"` |
| `ratio` | yes | yes | yes | no: cap the numerator column before the call | `method="asymptotic"` |
| `conversion`, `retention` | yes, unless `method="exact"` | yes | yes | nothing to cap | `"exact"` or `"asymptotic"` |
| `quantile` | no: leave it out | no: guard an `incr.conversion` of a 0/1 "over the limit" column | no: `alternative="two-sided"` | nothing to cap | no: one call at the end |
| `custom` | no: adjust inside `fn` | no role at all: it is reported and never decides | `fn` chooses its own test | no: cap inside `fn` | no: one call at the end |

| `incr.Randomized(...)`, `incr.Sequential(...)` | Values | Default | Required when |
|---|---|---|---|
| `Randomized(allocation=)` | arm to planned share, summing to 1 | `None`: arm sizes are not checked | with `sequential=`, and for a decision to `pass` |
| `Randomized(scheme=)` | `"independent"` (each unit drawn on its own), `"blocked"`, `"fixed_counts"`, `"quota"`, `"adaptive"` | `None`: not declared, so arm sizes are not checked | with `sequential=`, which takes only `"independent"`, and for a decision to `pass` |
| `Randomized(cluster=)` | column: the units of a cluster share an arm | `None` | units were assigned by cluster |
| `Sequential(method=)` | `"exact"`: finite-sample; conversions only, no covariate. `"asymptotic"`: means, ratios and conversions; one treatment arm | none | always |
| `Sequential(expected_units=)` | the units, all arms together, expected at the decision | `5000` | never. `"asymptotic"` only |
| `Sequential(baseline_rate=)` | the control rate you expect | `None` | never. `"exact"` only; it changes power, not validity |
| `Sequential(segments=)` | segment column to its values, fixed before any outcome | `None` | with `by=` |
| `Sequential(looks=)` | the number of looks planned | `14` | never. Read only by the sizing solvers |

| `incr.switchback.FixedCount(...)`, `Paired(...)`, `Coin(...)` | Values | Default | Required when |
|---|---|---|---|
| `periods`, `treated` | periods per cycle, 3 or more; treatment arm to treated periods per cycle | none | `FixedCount`, always. `Paired` has two periods; `Coin` has windows, not cycles |
| `probability` | `Paired`: the chance a cycle runs control first. `Coin`: the chance a window is treated, or arm to chance | `Paired`: `0.5` | `Coin`, always |
| `shared` | `True`: one draw for every unit. `False`: each unit draws its own | none | always |
| `washout`, `observe` | steps discarded at the start of each period; steps kept after them | none | always |
| `carryover`, `burnout` | kept steps to discard as well; steps at the end of a period that are logged and never kept | `0` | never |
| `first_step`, `step_length` | when the first step begins, a `datetime` with a time zone or its ISO text; a `timedelta`. A period lasts `washout + observe + burnout` steps | `None`: steps are numbered in a column | together, for timestamped events |

| `incr.switchback.draw(law, *, ...)` | Values | Default | Required when |
|---|---|---|---|
| `units`, `cycles` | the unit labels; the number of cycles each runs | none | always |
| `seed` | a whole number: the same seed gives the same schedule | none | always |
| `control` | the control arm's label | none | always |
| `unit`, `cycle`, `period`, `arm` | the schedule's column names; the analysed table carries the first three under the same names | `"unit"`, `"cycle"`, `"period"`, `"arm"` | never |
| `step` | the analysed table's step column, numbered from 0 within each period | `"step"` | never |
| `time` | the analysed table's timestamp column. It replaces `step`, and the table then needs only the unit and this column | `None` | the law has `first_step` and `step_length` |

## The grammar

| Rule | Where it holds |
|---|---|
| 1. An answer is a lowercase function of your data. You never build an object to get one, and there is one `analyze` for every design and every source. | `analyze` in journeys 1 to 6 and 8; `sample_size`; `incr.health.check` |
| 2. A metric is a lowercase function of a column, and each kind is its own function, never a `type=` string. Measures and baselines work the same way. | `mean`, `ratio`, `conversion`, `quantile`; `incr.measure.total`; `Baseline.conversion` |
| 3. Everything else you declare, and everything you get back, is a capitalized noun. | `Exposures`, `Randomized`, `Sequential`, `Spec`, `FixedCount`; `Result`, `Plan`, `Decision` |
| 4. A feature attaches to the thing it is about. About one metric: an option on that metric. About how arms were assigned: `design=`. About how the decision is made: a keyword of `analyze`. A different question: `incr.<topic>.<verb>`, taking your data and spec, or a `Result`. | `covariate`, `role`, `cap`; `Randomized`, `schedule`, `Encouragement`; `by`, `alpha`, `alternative`, `sequential`; `incr.heterogeneity.test` |
| 5. A column is named by the keyword for its role, and the keyword means the same in every call. | `arm`, `unit`, `by`, `date`; `exposed` for exposure time, on `analyze` and on `Exposures`; `time` for an events table's timestamp |
| 6. A fact is stated once. A keyword is left out, and refused if repeated, when the data, the design, the spec or the previous look already declares it. A declaration reused across calls is a `Spec`, passed as one value. | `arm` in journey 8; `unit`, `arm`, `control` in 6; `spec` and `previous` in 5 |
| 7. Every result reads the same way: `print`, `to_frame()`, `to_frame(detail="full")`, `row(...)`, `save`. A default frame has, in order: the keys (`metric`; `segment`, `date` or `estimand` when the call asks for them; `arm`); the arm values `control` and `treatment`; `effect` with `effect_lower` and `effect_upper`, on the `scale` the row was tested on; the interval's `confidence`; `p_value`; `finding`; `reason`. Arm values and `p_value` appear where the method reports them. Twelve columns is the limit: each key beyond `metric` and `arm` moves one column to full detail, `treatment` first, then `p_value`. | Journeys 1 to 6 |
| 8. A scale has one name everywhere: `lift` is relative, `diff` is in the metric's units, and bounds end in `_lower` and `_upper`. | the `scale` column; `lift*` and `diff*` in full detail; `margin_lift`, `margin_diff`; `lift=`, `diff=` in sizing |
| 9. Thin data gives a row with a `reason`, and a null cell in a default frame never appears without one; `finding="unavailable"` says the effect itself is missing. A call that cannot be honoured raises, with `code`, `field`, `value`, `allowed`, `route`. | Journeys 6 and 10 |
| 10. What you leave out takes a stated default, and every default is in the keyword reference. A stricter or different method is a named option. | `alpha=0.05`, two-sided, 80% power; `method="exact"`; `scheme` undeclared until you declare it |

## The vocabulary

| Word | Means | Replaces in today's API |
|---|---|---|
| unit | What was randomized: a user, a store | `unit`, `entity` |
| arm | The group a unit was assigned to | `group`, `group_id`, `variant`, `treatment_group` |
| control | The arm the others are compared with; in a frame, that arm's value | `control_group`, `Randomized(control_group=)`; `mean_control` |
| metric | What is compared, built from columns | `MetricSpec`, `Metric`, `type=`, `value_column` |
| measure; events | A per-unit number built from event rows; a table of them with its time column | `fact`, `aggregation`; `fact_sources`, `timestamp_column` |
| covariate | A pre-experiment column used to narrow intervals | `Method.cuped`, `CupedCovariate`, `decision_method`, `sensitivity_methods`, `n_pre_periods`, `absorb_factor` |
| segment, `by` | A value of a column the result is split by | `breakouts`, `View.breakout`, `dimension`, `dimension_value` |
| arm value | An arm's plain average, ratio or rate of a metric: columns `control`, `treatment` | `mean_control`, `mean_treat` |
| effect, scale | A row's estimate, on the scale it was tested on | `lift.value`, `abs_diff`, `estimate`, `value_scale` |
| lift | Treatment over control, minus one | `relative_lift`, `lift.value`, `value_scale="relative"` |
| diff | Treatment minus control, in the metric's units | `abs_diff`, `estimate`, `delta`, `value_scale="absolute"` |
| `_lower`, `_upper`; confidence | The ends of an interval; the share of the time such an interval covers the truth, 0.95 at `alpha=0.05` | `lb`, `ub`, `abs_lb`, `lift_lb`; `abs_alpha`, `set_level` |
| alternative | The side a test looks at: `two-sided`, `greater`, `less` | `AnalysisPlan(alternative=)` (kept) |
| role | `primary`, `guardrail` or `secondary` | `AnalysisPlan(primary=, secondaries=, guardrails=)`, `ExperimentMetric` |
| better; margin | Which way is good, `higher` or `lower`; the loss a guardrail, or any metric given one, tolerates, as a `lift` or a `diff` | `preferred_direction`; `margin`, `margin_abs` |
| finding | A row's conclusion: `better`, `worse`, `higher`, `lower`, `no_worse`, `inconclusive`, `monitoring`, `unavailable` | `stat_sig()`, `discovery`, `status`, `interpretation` |
| decision | The experiment's verdict: `pass`, `block`, `not_evaluated`, with `reasons` | `result.decisions.program`, `ProgramVerdict`, `reason_codes` |
| reason; note | Why a number is missing; a caution attached to a result | `failure_code`, `relative_unavailable_reason`; advisories, warnings |
| refusal | A call that raised | `CodedError`, `InvalidRequestError`, `CapabilityError`, `context` |
| design; allocation | How arms were assigned; the planned share of units per arm, always arm to share | `Randomized`, `Encouragement`, `Observational`, `SwitchbackAssignment`, `identification`; `allocation`, `PowerDesign.allocation` |
| look | One analysis, of every unit whose outcomes are final, during a sequential experiment | capture, checkpoint, snapshot |
| exposed; date, trend | When a unit entered the experiment; a calendar day of data, read as `daily` or `cumulative` rows | `exposure_date`; `date`, `View.daily`, `View.asof` |
| cycle, period, step; washout, observe | A switchback's repeating block, its slots and their time steps; steps discarded, then kept | `cycle`, `period`, `step`; `washout_steps`, `observation_steps` |
| baseline; plan | A metric's average and spread before the experiment; arm sizes, the effect they detect, and the power | `Baseline`, `planning_baseline`, `var`, `cuped_rho`; `PowerResult`, `n_per_arm`, `mde_relative` |
| spec | The declared analysis, without data | `Experiment`, `AnalysisPlan`, `registration`, `runnable` |
| exposures | Who was exposed, when, and what is measured on them | experiment definition, `reader`, exposure source |
| summary | Per-arm aggregates for the readings asked for, taken in one pass | `from_moments`, evidence, capture, `moments_from_summaries` |
| assignment | The arm a unit gets from its id and a configuration | `Decision`, `AllocationEvaluator.decide` |

## The promised names

24 names, all at the top level. Promised with the core (19): `analyze`, the three solvers, the three metric kinds, `Spec`, `Randomized`, `Baseline`, the four result types, and five errors. Arriving later (5): `Exposures` and `InvalidDefinition` with the warehouse unit, and with them the `incr.measure` namespace (`Events`, `total`, `count`, `occurred`), promised as a namespace; `Sequential` with sequential; `load` and `StaleArtifact` with saved results. Promised with them: `Result.row()`, `Result.to_frame()`, `Result.decision`, `Result.sample_ratio`, the default frame's column names, and `Plan.n_total`. Everything else is experimental until its unit lands and its method is supported: `summarize` and `Summary` (until the decisions and segments units fix what a summary carries), the other reductions in `incr.measure`, the metric kinds `quantile`, `retention` and `custom`, the designs `Encouragement` and `Observational`, and every submodule. A result's row type is not promised; its columns are.

| Kind | Names | Count |
|---|---|---|
| Answers | `analyze`, `sample_size`, `power`, `mde`, `load` | 5 |
| Metric kinds | `mean`, `ratio`, `conversion` | 3 |
| Declarations | `Spec`, `Randomized`, `Baseline`, `Sequential`, `Exposures` | 5 |
| What comes back | `Metric`, `Result`, `Plan`, `Decision` | 4 |
| Errors | `IncrError`, `InvalidArgument`, `InvalidDefinition`, `InvalidData`, `Unsupported`, `OutOfRange`, `StaleArtifact` | 7 |

## From today's calls

| Today | New |
|---|---|
| `from_frame(df, shape="summary", unit=, group=, control=, metrics=, plan=)` then `run(experiment, reader)`; `breakouts=[...]`, `View.breakout(...)`, `result.readout(view)` | `incr.analyze(df, arm=, control=, unit=, metrics=)`; `by=`, one column a call |
| `metrics=["revenue"]`, `{"revenue": "mean"}`, `MetricSpec(name=, type="mean", value_column=)`; `type="conversion"`; `type="ratio", numerator=, denominator=` | `incr.mean(column, name=)`; `incr.conversion(column)`; `incr.ratio(numerator, denominator)`. The kind is always written |
| `MetricSpec(type="quantile", quantile=0.9)`; `missing="zero"`; `conversion_inference="finite_sample"`; `run(..., prior=RelativeLiftPrior(distribution=Normal(mu=, sigma=)))` | `incr.quantile(column, 0.9)`; `missing="zero"`; `method="exact"`; `prior=incr.bayes.Normal(mean, sd)` on the metric |
| `winsorization={"upper_value": v, "lower_value": w}`; `{"upper_percentile": 0.99}` | `cap=v`, `floor=w`; refused, with the route: a `cap` taken as a percentile of pre-experiment data |
| `decision_method=Method.cuped(covariates=CupedCovariate(name=, kind=, missing="impute"))`; `Method.cuped_multicovariate(...)`; `sensitivity_methods=(Method.cuped(...),)`; `estimators.absorb_factor(summary, factor="country")` | `covariate=`, `covariate_missing="mean"`; `covariate=[...]`; a second metric with a `covariate` and its own `name`; `covariate="country"` |
| `AnalysisPlan(primary=, secondaries=, guardrails=[ExperimentMetric(metric=, margin=, margin_abs=)], q=, alternative=, view_multiplicity=MultiplicitySpec(correction=, q=))`; `preferred_direction="increase"` | `role=`, `margin_lift=` or `margin_diff=` on each metric; `fdr=`, `alternative=`, `segment_correction=`, `segment_fdr=` on `analyze`; `better="higher"` |
| `Randomized(control_group=, allocation=, allocation_scheme=)`; `cluster=` | `control=`; `design=incr.Randomized(allocation=, scheme=, cluster=)` |
| `InferenceSpec(kind="always_valid" \| "asymptotic_mean", expected_decision_sample_size=, baseline_rate=, segments=)`, `exposure_date=`; `capture_sequential(..., previous=)`, `sequential_snapshot`, `snapshot_from_json` | `sequential=incr.Sequential(method="exact" \| "asymptotic", expected_units=, baseline_rate=, segments=)`, `exposed=`; `look.save(path)`, `incr.analyze(data, previous=incr.load(path))` |
| `render(result, "brief")`, `readout_table(result)`, `result.to_frame(columns="summary")`, `.readout()`, `next(row for row in results if ...)` | `print(result)`, `result.to_frame()`, `result.row(metric=, arm=)` |
| `row.lift.value`, `.lb`, `.ub`, `abs_diff`, `abs_lb`, `mean_control`, `mean_treat`, `n_treat`, `failure_code`, `stat_sig()`; `result.decisions.program`, `.reason_codes`; `workflows.srm(experiment, reader)` | `lift`, `lift_lower`, `lift_upper`, `diff`, `diff_lower`, `control`, `treatment`, `n_treatment`, `reason`, `finding`; `result.decision`, `.reasons`; `result.sample_ratio` |
| `required_sample_size(relative_lift, baseline, procedure, design)`, `achieved_power`, `minimum_detectable_effect`; `ArmPlanningProcedure`, `PowerDesign`; `n_per_arm`, `n_total`; `power_curve` | `incr.sample_size(baseline, lift=)`, `incr.power`, `incr.mde`; a spec and `metric=`, `allocation=`; `n_treatment`, `n_total`; a loop over `incr.power` |
| `Baseline(mean=, var=)`, `Baseline.from_proportion(p)`, `planning_baseline(experiment, reader, metric)`, `cuped_rho` | `Baseline.mean(mean, sd)`, `Baseline.conversion(rate)`, `Baseline.from_data(df, metric)`, `rho` |
| `SwitchbackAssignment(periods_per_cycle=, sequence=FixedCountOrder(treated_periods=, independence_unit="shared_block"), window=SwitchbackWindow(washout_steps=, observation_steps=), calendar=SwitchbackCalendar(start=, step=))` | `incr.switchback.FixedCount(periods=, treated=, shared=True, washout=, observe=, first_step=, step_length=)` |
| `IndependentBernoulliOrder`, `SharedScheduleOrder`; `BernoulliWindowOrder`; `draw_switchback_schedule(..., complete_event_metrics=)`; `from_switchback_frame(..., step= \| timestamp=, schedule=, pre_assignment_forecasts=)` then `run` | `incr.switchback.Paired(probability=, shared=)`; `incr.switchback.Coin(probability=, shared=)`; `incr.switchback.draw(law, ..., step= \| time=)`, `missing="zero"` on the metric; `incr.analyze(observations, design=schedule, metrics=)`, the forecasts joined in with their clock columns |
| `from_definitions(path, con)` with YAML facts, metrics and experiments; `fact_sources` with `timestamp_column`, `aggregation: sum \| count \| ...` | `incr.Exposures(...)` with measures, or `incr.warehouse.load(path, con)`; `incr.measure.Events(table, time=)`, `incr.measure.total`, `.count`, `.occurred`, ... |
| one `run` with `with_views(...)` sharing one capture; `from_moments`, `moments_from_summaries(rows, metrics=, control=)`; a custom `EvidenceProvider` | `incr.summarize(data, spec, by=[...], trend=)` read by several `analyze` calls; `incr.Summary.from_stats(stats, metrics=)`; a dataframe, an Ibis table or such a summary |
| `run(..., results_store=ParquetResultsStore(dir))`, `store.open_run(...)`, `RunResult.from_handle`; `Experiment.to_json()`, `Experiment.from_json()`, `runnable(experiment, metric)` | `result.save(path)`, `incr.load(path)`; `incr.Spec(...)`, `spec.save(path)`, `incr.load(path)` |
| `CodedError.code`, `.context`; `InvalidRequestError`, `CapabilityError` | `IncrError.code`, `.field`, `.value`, `.allowed`, `.route`; `InvalidArgument`, `InvalidData`, `Unsupported` |
| `workflows.health_check`, `estimators.sample_ratio_mismatch`; `Encouragement(uptake=UptakeSpec(fact=), ...)`; `Observational(adjustment=AdjustmentSet(covariates=))` | `incr.health.check`; `incr.Encouragement(uptake=)`; `incr.Observational(adjust=, seed=)` |
| `shape="panel", date=, exposure_date=`; `View.daily()`, `View.asof()`; `window_days=`; `type="retention"`, `threshold_days` | `date=`, `exposed=`; `trend="daily"`, `"cumulative"`; `days=`; `incr.retention(column, band=)` |
| `segment_heterogeneity(estimates)`, `segment_rollout_recommendation`; `estimate_cate`, `targeting_rule`; `estimators.sitewide(experiment, reader, metric)`; `prepare_dashboard` then `render_dashboard` | `incr.heterogeneity.test(result)`, `.rollout`; `incr.targeting.fit`, `.rule`; `incr.sitewide.impact(exposures, spec, metric=)`; `incr.dashboard.show(data, spec)` |
| `assignment.compile_allocation(config).decide(key, unit)` returning a `Decision`; `assignment.bandit_weights` | `incr.assignment.compile(config).assign(key, unit)` returning an `Assignment`, `.holdout(key, unit)`; `incr.assignment.bandit_weights` |
| The persistent holdout comparison (never public); `estimators.MetricTrends`, `tables.trend_table`; `increment.simulate` | an ordinary comparison on the saved memberships: `incr.analyze(members, arm="group", control="held_out", metrics=[...])`; one group-by on the events table: `purchases.group_by(week=purchases.purchased_at.truncate("W")).agg(revenue=purchases.amount.sum())`; no public place: generators are test support |
