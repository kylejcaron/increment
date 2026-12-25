# What a user writes

**A proposal for the owner.** Every name and convention below is his to decide; the choices of taste are listed in the design report. `incr` stands in for the final import name. Outputs show what comes back: the numbers in journeys 1 to 4 and 7 come from the pilot core, and the guardrail row of 4 and journeys 5 and 6 from today's package, on seeded example tables. They can move as units land. The columns are the proposed ones. Every share, rate and margin is a fraction: `0.05` is 5%. Journeys 1 to 5 use one table, `df`, with one row per user: `user_id`, `variant`, `country`, `enrolled_at`, `revenue`, `orders`, `purchased`, `refunded`, `pre_revenue`.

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
metric          arm        control  treatment  lift    lift_lower  lift_upper  p_value   finding       reason
revenue         treatment  16.2405  17.1514    0.0561  0.0268      0.0862      0.000139  higher        null
revenue/orders  treatment  13.5079  13.6649    0.0116  -0.0161     0.0402      0.416     inconclusive  null
purchased       treatment  0.6992   0.7142     0.0214  0.0033      0.0398      0.0201    higher        null
```
`lift` is relative to control: 0.0561 is 5.6% higher, with a 95% interval (`alpha=0.05`). `finding` says in one word what the row concluded. There is one row per metric and treatment arm. To test one side only, pass `alternative="greater"` (treatment above control) or `"less"`: it applies to every metric in the call, the p-value becomes one-sided and the interval is open on the other side (`lift_upper` is `inf`).

### 2. Adding a pre-experiment covariate (CUPED)
Last month's spend predicts this month's. Name it on the metric.
```python
incr.analyze(df, arm="variant", control="control", metrics=[
    incr.mean("revenue"),
    incr.mean("revenue", covariate="pre_revenue", name="revenue_cuped"),
])
```
```text
metric         arm        control  treatment  lift    lift_lower  lift_upper  p_value   finding  reason
revenue        treatment  16.2405  17.1514    0.0561  0.0268      0.0862      0.000139  higher   null
revenue_cuped  treatment  16.2405  17.1514    0.0648  0.0392      0.0910      4.11e-07  higher   null
```
A metric with a covariate is the adjusted metric: `control` and `treatment` stay each arm's plain average, and the covariate changes the lift and its interval. To see both, declare both, as here. Decide which one you will act on before you look.

### 3. Reading it by segment
```python
incr.analyze(df, arm="variant", control="control", metrics=[incr.mean("revenue")], by="country")
```
```text
metric   segment  arm        control  treatment  lift    lift_lower  lift_upper  p_value  finding  reason
revenue  apac     treatment  16.1243  17.2710    0.0711  0.0067      0.1397      0.0300   higher   null
revenue  eu       treatment  16.0687  16.9421    0.0544  0.0009      0.1107      0.0464   higher   null
revenue  us       treatment  16.3869  17.2270    0.0513  0.0105      0.0936      0.0132   higher   null
```
Each segment is analysed on its own. There is no overall row: that is the call without `by`. A segment's `finding` allows for the number of segments searched (false discovery rate 10%; `fdr=` changes it). Segments never change the decision in journey 4.

### 4. Guardrails and several metrics deciding together
Revenue must go up, refunds must not get worse by more than one percentage point, and the purchase rate is worth knowing.
```python
result = incr.analyze(
    df, arm="variant", control="control",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    metrics=[
        incr.mean("revenue", role="primary", better="higher"),
        incr.conversion("refunded", role="guardrail", better="lower", margin_abs=0.01),
        incr.conversion("purchased", role="secondary", better="higher"),
    ],
)
result.decision, result.to_frame()
```
```text
Decision(verdict='pass', reasons=())
metric     arm        control  treatment  lift     lift_lower  lift_upper  p_value   finding   reason
revenue    treatment  16.2405  17.1514    0.0561   0.0268      0.0862      0.000139  better    null
refunded   treatment  0.0317   0.0309     -0.0275  -1.0        0.1166      0.00001   no_worse  null
purchased  treatment  0.6992   0.7142     0.0214   0.0033      0.0398      0.0201    better    null
```
Primaries share `alpha` between them, and between treatment arms when there are several. A guardrail is a one-sided test that the metric did not move the wrong way by more than its margin (`margin_abs=0.01` is one percentage point here; `margin=0.05` would be 5% of the control level). It uses the full `alpha`, its interval is open on the safe side, and `alternative` does not touch it. Secondaries are selected together at `fdr`. `better` never changes a test; it names the good side, so a row reads `better` or `worse` where an undirected metric reads `higher` or `lower`. A one-sided `alternative` must point the way every primary's `better` does, or the call is refused.

There is one decision, however many arms. It is `pass` when, in every treatment arm, every primary is better and every guardrail no worse, and the arm sizes fit the declared allocation. Otherwise it is `block`, or `not_evaluated` when no primary is declared or a deciding row is unavailable. `reasons` holds one code per failed requirement, built from role and finding: `Decision(verdict='block', reasons=('primary_inconclusive', 'allocation_not_declared'))`. The rows behind a code are those with that role and `finding`. A metric with no role is reported and decides nothing.

### 5. Looking during the experiment
You want to look every day and stop early without inflating false positives. Write the plan down before the first outcome is read, then look as often as you like.
```python
spec = incr.Spec(
    arm="variant", control="control", unit="user_id", exposed="enrolled_at",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    metrics=[incr.conversion("purchased", role="primary")],
    sequential=incr.Sequential(),
)
spec.save("checkout.spec")
look = incr.analyze(users_so_far, **spec)          # the first look: every user so far
look.save("checkout.look")
look = incr.analyze(users_so_far, **spec, previous=incr.open("checkout.look"))   # every later look: again every user so far
```
```text
metric     arm        control  treatment  lift    lift_lower  lift_upper  finding       reason
purchased  treatment  0.6992   0.7142     0.0214  -0.0231     0.0680      inconclusive  null
```
A `Spec` is the keywords of `analyze`, checked without data and saved; `incr.open("checkout.spec")` gives it back. Under `sequential=`, `unit`, `exposed` and a `design` with its `allocation` are required; `exposed` gives the order users arrived in. Each look passes every user so far, and `previous` refuses if the plan changed or an earlier user's data did. A daily check is a look, not `trend=`. The interval holds at every look, so it is wider than journey 1's on the same 20,000 users. A look has no p-value, so its frame has no such column. Conversions use a finite-sample method. Means and ratios use an asymptotic one, for one treatment arm, tuned to the number of users you expect at the decision, all arms together: `incr.Sequential(expected_units=40_000)`.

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
        incr.mean("orders", role="primary"),
        incr.mean("orders", covariate="forecast", name="adjusted_orders", role="primary"),
        incr.ratio("refund", "returns", name="refund_per_return", role="primary"),
    ],
)
```
```text
metric             arm        control  diff    diff_lower  diff_upper  p_value  finding       reason
orders             treatment  45.8958  1.5052  -0.1017     3.1121      0.0244   inconclusive  null
adjusted_orders    treatment  45.8958  2.0668  1.0572      3.0763      0.00001  higher        null
refund_per_return  treatment  null     null    null        null        null     unavailable   zero_denominator
```
A switchback's effect is additive, so the frame shows `diff` with its interval in place of `lift`, and the one level this design defines, `control`: 1.5 more orders per store per kept window. `lift` with its interval is in full detail. Three primaries share `alpha`, which is why 0.0244 is inconclusive. `draw` names the columns the analysed table must carry: the unit, the cycle, the period and a step column (`step=`, by default `"step"`). The other laws are `incr.switchback.Paired` (each two-period cycle is control-then-treatment or the reverse) and `incr.switchback.Coin` (a coin per window). `incr.switchback.check(observations, design=schedule)` reports what the schedule realised before you read an outcome. For timestamped events, the law takes a calendar and `draw` takes `time=` in place of the step column:
```python
law = incr.switchback.FixedCount(
    periods=4, treated={"treatment": 2}, shared=False, washout=0, observe=1,   # a period lasts washout + observe steps
    start=datetime(2025, 3, 1, tzinfo=UTC), step=timedelta(minutes=30),        # so here a period is one 30-minute step
)
schedule = incr.switchback.draw(law, units=stores, cycles=20, seed=7, control="control", unit="store", time="at")
result = incr.analyze(events, design=schedule, metrics=[incr.mean("orders")])  # events needs only store, at, orders
```
An event belongs to the period its timestamp falls in. `cycle=`, `period=` and `arm=` then name columns of `schedule.to_frame()` only, which also has `period_start` and `period_end`.

### 7. Sizing an experiment before launch
```python
base = incr.Baseline.conversion(0.10)                # 10% of users purchase today
incr.sample_size(base, lift=0.10)                    # users needed to detect +10% with 80% power
incr.power(base, lift=0.10, n_control=10_000)        # the power 10,000 per arm gives
incr.mde(base, n_control=10_000)                     # the smallest lift 10,000 per arm detects
```
```text
Plan(n_control=14768, n_treatment=14768, lift=0.1, power=0.8, alpha=0.05, alternative='two-sided')
Plan(n_control=10000, n_treatment=10000, lift=0.1, power=0.6351, alpha=0.05, alternative='two-sided')
Plan(n_control=10000, n_treatment=10000, lift=0.1221, power=0.8, alpha=0.05, alternative='two-sided')
```
Every solver takes `power=`, `alpha=`, `alternative=` and `allocation=` (the treatment share) and returns the same `Plan`. `allocation=0.7` puts 70% of users in treatment; the users needed are `plan.n_control + plan.n_treatment`. A baseline is numbers you know (`Baseline.mean(mean, sd, rho=0.0)`, `Baseline.conversion(rate)`, `Baseline.ratio(...)`; `rho` is the covariate's correlation with the metric) or a table of past users read with the metric you will use: `incr.Baseline.from_data(last_month, incr.mean("revenue", covariate="pre_revenue"))`. On the example table that baseline needs 14,245 users per arm for a 3% lift, against 18,943 without the covariate.

### 8. The same analysis in a warehouse
The events never leave the warehouse; only per-arm aggregates do. You declare who was exposed and what is measured on them, as Ibis tables.
```python
experiment = incr.Experiment(
    exposures, unit="user_id", arm="variant", time="exposed_at",
    start="2025-01-15", end="2025-02-15", observed_through="2025-03-01",
    measures={
        "revenue": incr.total(purchases, "amount", time="purchased_at", days=14),
        "pre_revenue": incr.total(purchases, "amount", time="purchased_at", pre_days=14),
        "orders": incr.count(purchases, time="purchased_at", days=14),
        "purchased": incr.occurred(purchases, time="purchased_at", days=14),
    },
)
result = incr.analyze(experiment, control="control", metrics=[
    incr.mean("revenue", covariate="pre_revenue"), incr.ratio("revenue", "orders"), incr.conversion("purchased"),
])
```
The result reads exactly as in journey 1. Metrics name measures as they name columns. `arm` is not passed: the experiment already says it. `start` and `end` are days, both included. `observed_through` is required: the last day whose events are fully loaded. A measure's table is matched on the unit column, which must have the same name there (`user_id`). `days=14` is each unit's exposure day and the 13 after it; a unit whose window is not over by `observed_through` is left out of that metric and counted. Definitions kept in YAML load into the same two things: `experiment, spec = incr.warehouse.load("definitions/", con, experiment="checkout")`, then `incr.analyze(experiment, **spec)`.

### 9. Reading, saving and reopening a result
```python
print(result)                        # a table for people; in a notebook it renders as HTML
result.to_frame()                    # at most 12 columns, in the library the data came in; backend="pandas" picks another
result.to_frame(detail="full")       # everything: arm sizes, diff and lift with intervals, se, df, level, role
row = result.row(metric="revenue", arm="treatment")   # the one row with these keys (also segment=, day=); result.rows is all
row.lift, row.lift_lower, row.lift_upper              # an attribute has its column's name
result.decision.verdict, result.decision.reasons, result.notes   # notes: cautions such as a skewed ratio denominator
result.save("checkout.result")
again = incr.open("checkout.result") # the same Result, with again.spec and again.provenance
```
With arms `control`, `a` and `b` there are two rows per metric: `arm` is `a` or `b`, and `treatment` is that arm's level. Rows without a role are not corrected for the number of arms. A file written by another release raises `StaleArtifact`, naming the release to pin or the call to run again.

### 10. A refusal, and the fix
```python
incr.analyze(df, arm="variant", control="ctrl", metrics=[incr.mean("revenue")])
```
```text
InvalidArgument: unknown_control: control='ctrl'; allowed: ('control', 'treatment'); control names
the arm that the others are compared with; incr.analyze(..., control=<one of ['control', 'treatment']>)
```
Every refusal is an `incr.IncrError` with five fields: `e.code` (`"unknown_control"`), `e.field` (`"control"`), `e.value` (`"ctrl"`), `e.allowed` (`None` when there is no list to give) and `e.route`, the call that works. Three null revenues raise `InvalidData` `missing_values`, and its route gives the choices: `incr.mean("revenue", missing="zero")` if no value means no purchase, `missing="skip"` if it means not measured. A refusal comes before any number is computed. Data that is merely thin never raises: journey 6's ratio has no returns under treatment, so that one row is empty with `reason="zero_denominator"` and the others stand. A null cell always has a `reason` on its row.

## Where everything else attaches

| You want | You write | Kind |
|---|---|---|
| Exact conversion intervals and sizes; winsorization | `incr.conversion("purchased", method="exact")`; `incr.sample_size(base, lift=0.1, method="exact")`; `incr.mean("revenue", cap=500.0)`, or `cap_percentile=0.99` | metric option |
| A quantile; retention; a statistic of your own | `incr.quantile("latency_ms", 0.9)`; `incr.retention("active", days=(7, 14))`; `incr.custom("orders", fn)`, where `fn(treatment, control)` returns `{"estimate": ..., "p_value": ...}` | metric kind |
| A Bayesian readout | `incr.mean("revenue", prior=incr.bayes.Normal(0.0, 0.10))`: full detail gains `posterior`, `posterior_lower`, `posterior_upper`, `chance_better` | metric option |
| Missing values; several covariates; a model's prediction (CUPAC) | `missing="zero"` or `"skip"`; `covariate_missing="zero"` or `"mean"`; `covariate=["pre_revenue", "plan"]`; a prediction column is a covariate | metric option |
| Days | `incr.analyze(daily, arm="variant", control="control", unit="user_id", day="event_day", exposed="exposed_on", trend="cumulative", metrics=[...])`: one row per `day`, each using all data up to that day; `trend="daily"` uses that day's only. A window: `incr.mean("revenue", days=14)` | columns, keyword |
| Clusters; triggered users | `design=incr.Randomized(cluster="store_id")`; `incr.Experiment(..., trigger=incr.occurred(views, time="viewed_at"))` | design; data declaration |
| Health and sample-ratio checks | `incr.health.check(df, **spec)`: rows of `check`, `finding`, `p_value`, `reason` | submodule |
| Differences across segments, pooling, rollout | `incr.heterogeneity.test(by_result)`, `.contrast(by_result, "us", "eu")`, `.rollout(by_result, cost=...)` | submodule, on a `by` result |
| Effect models and targeting | `incr.targeting.fit(df, **spec, metric="revenue", vary_by=["spend"])`, `.validate(...)`, `.rule(..., fraction=0.4).predict(new_users)` | submodule |
| An encouragement design; an observational comparison | `design=incr.Encouragement(uptake="clicked")`: rows gain `estimand` (`itt`, `uptake`, `late`); `design=incr.Observational(adjust=["tenure_days", "plan_tier"])`, then `incr.observational.sensitivity(result)` | design |
| Logged-policy comparison; assignment; bandit weights | `incr.logged_policy.compare(trace, target=new_policy, reference=old_policy)`; `incr.assignment.compile(config).decide("cart", "user-42")`; `incr.assignment.bandit_weights(arm_stats, maximize="clean")` | submodule |
| Sitewide impact; overlapping experiments | `incr.sitewide.impact(result, metric="revenue")`, with site totals from the `Experiment` or `site_total=`; `incr.overlap.analyze(df, arms=["checkout", "promo"], controls=["off", "off"], metrics=[...])`; `incr.overlap.scan(history, ...)` | submodule |
| Artifacts; saved moments | `ref = incr.artifacts.publish(experiment, "s3://bucket/checkout")`, later `incr.analyze(incr.open(ref), **spec)`; `summary = incr.summarize(df, arm="variant", metrics=[...])`, `summary + other`, `incr.estimate(summary, control="control")` | submodule; functions |
| Specifications; the dashboard | `incr.Spec(...)` refuses whatever can be refused without data, then `.save(path)` and `incr.open(path)`; `incr.dashboard.show(df, **spec, by="country")`, `incr.dashboard.html(..., path="checkout.html")` | declaration; submodule |
| Switchback and sequential sizing; a schedule you did not draw | `base = incr.Baseline.from_data(pilot, incr.mean("orders"), design=schedule)`, then `incr.sample_size(base, diff=2.0)`, `incr.power`, `incr.mde`; `incr.switchback.unusable_chance(law, units=48)`; `incr.sample_size(base, lift=0.02, sequential=incr.Sequential(looks=14))`; `incr.switchback.Schedule(law, log, control="control", ...)` with `draw`'s column keywords | the same solvers; design |

## Keyword reference

One table per call. "none" under Default means the keyword is required whenever the last column says so. A column is given by its name.

| `incr.analyze(data, *, ...)`; `incr.Spec(...)` takes the same without `data` | Values | Default | Required when |
|---|---|---|---|
| `data` | a polars, pandas or pyarrow frame, or an Ibis table, with one row per unit (per unit and day with `day=`; per unit, cycle, period and step, or per event, for a switchback); or an `incr.Experiment` | none | always |
| `metrics` | a list of metrics with distinct names | none | always: the only keyword that is |
| `arm` | column | none | always, unless `data` is an `Experiment` or `design` is a switchback schedule: they declare it, and naming it again is refused |
| `control` | a value of the arm column | none | always, unless `design` is a switchback schedule, which declares it |
| `unit` | column | `None`: each row is taken as one unit | with `day=` or `sequential=`. When given, a repeated unit is refused. An `Experiment` or a schedule declares it |
| `by` | column | `None`: no split | never |
| `exposed` | column: a date, a timestamp, or a number that orders arrival | `None` | with `sequential=`, `trend=`, a metric's `days=` or `incr.retention`, on a dataframe |
| `day`, `trend` | a column of dates; `"daily"` or `"cumulative"` | `None`: one row for the whole table | `day` when rows are per unit and day; `trend` needs `day` |
| `design` | `incr.Randomized(...)`, a switchback schedule, `incr.Encouragement(...)`, `incr.Observational(...)` | `incr.Randomized()` | `Randomized(allocation=...)` with `sequential=`, and for a decision to `pass` |
| `alpha` | 1e-6 to 0.5 | `0.05` | never |
| `alternative` | `"two-sided"`, `"greater"`, `"less"`: treatment against control, for every metric but guardrails | `"two-sided"` | never. It has no per-metric form: a metric to test differently goes in its own call |
| `fdr` | a fraction, or `None` for no selection: used for secondaries and for segments | `0.10` | never |
| `sequential`, `previous` | `incr.Sequential(...)`; the `Result` of the look before | `None` | `previous` at every look after the first |

| `incr.mean(column)`, `incr.conversion(column)` (bool or 0/1), `incr.ratio(numerator, denominator)`, `incr.quantile(column, q)` | Values | Default | Required when; limits |
|---|---|---|---|
| `name` | text | the column; `"numerator/denominator"` for a ratio | two metrics would share a name |
| `covariate` | a pre-experiment column, or a list of them | `None` | never |
| `role` | `"primary"`, `"guardrail"`, `"secondary"` | `None`: reported, decides nothing | never |
| `better` | `"higher"`, `"lower"` | `None`: findings read `higher` or `lower` | for a guardrail |
| `margin`, `margin_abs` | a fraction of the control level; the metric's own units. Positive | `None` | exactly one of them for a guardrail; refused on other roles |
| `missing` | `"refuse"`, `"zero"`, `"skip"` (leave the unit out of this metric) | `"refuse"` | never |
| `covariate_missing` | `"refuse"`, `"zero"`, `"mean"` | `"refuse"` | never |
| `cap`, `cap_percentile` | a value; a fraction, taken over both arms together after `missing` is applied | `None` | never. `mean` only; one of the two |
| `method` | `"exact"` | `None`: the usual method | never. `conversion` only |
| `prior` | `incr.bayes.Normal(mean, sd)`, on the lift | `None` | never |
| `days` | a whole number: the exposure day and the days after it | `None`: every day | never. Needs `day=` and `exposed=`, or a measure |
| on `incr.quantile` | `name`, `role`, `better`, `missing` only | | a covariate, a guardrail role or a one-sided `alternative` is refused as `Unsupported`, with a route |

| `incr.Randomized(...)`, `incr.Sequential(...)` | Values | Default | Required when |
|---|---|---|---|
| `Randomized(allocation=)` | arm to planned share, summing to 1 | `None`: arm sizes are not checked | with `sequential=`, and for a decision to `pass` |
| `Randomized(scheme=)` | `"independent"` (each unit drawn on its own), `"blocked"`, `"fixed_counts"`, `"quota"`, `"adaptive"` | `"independent"` | never. `sequential=` takes only `"independent"` |
| `Randomized(cluster=)` | column: the units of a cluster share an arm | `None` | units were assigned by cluster |
| `Sequential(expected_units=)` | the units, all arms together, expected at the decision | `5000` | never. Means and ratios only |
| `Sequential(baseline_rate=)` | the control rate you expect | `None` | never. Conversions only; it changes power, not validity |
| `Sequential(looks=)` | the number of looks planned | `14` | never. Read only by the sizing solvers |

| `incr.switchback.FixedCount(...)`, `Paired(...)`, `Coin(...)` | Values | Default | Required when |
|---|---|---|---|
| `periods`, `treated` | periods per cycle, 3 or more; treatment arm to treated periods per cycle | none | `FixedCount`, always. `Paired` has two periods; `Coin` has windows, not cycles |
| `probability` | `Paired`: the chance a cycle runs control first. `Coin`: the chance a window is treated, or arm to chance | `Paired`: `0.5` | `Coin`, always |
| `shared` | `True`: one draw for every unit. `False`: each unit draws its own | none | always |
| `washout`, `observe` | steps discarded at the start of each period; steps kept after them | none | always |
| `carryover`, `burnout` | kept steps to discard as well; steps at the end of a period that are logged and never kept | `0` | never |
| `start`, `step` | a `datetime` with a time zone, or its ISO text; a `timedelta`, the length of one step. A period lasts `washout + observe + burnout` steps | `None`: steps are numbered in a column | together, for timestamped events |

| `incr.switchback.draw(law, *, ...)` | Values | Default | Required when |
|---|---|---|---|
| `units`, `cycles` | the unit labels; the number of cycles each runs | none | always |
| `seed` | a whole number: the same seed gives the same schedule | none | always |
| `control` | the control arm's label | none | always |
| `unit`, `cycle`, `period`, `arm` | the schedule's column names; the analysed table carries the first three under the same names | `"unit"`, `"cycle"`, `"period"`, `"arm"` | never |
| `step` | the analysed table's step column, numbered from 0 within each period | `"step"` | never |
| `time` | the analysed table's timestamp column. It replaces `step`, and the table then needs only the unit and this column | `None` | the law has `start` and `step` |

## The grammar

| Rule | Where it holds |
|---|---|
| 1. An answer is a lowercase function of your data. You never build an object to get one, and there is one `analyze` for every design and every source. | `analyze` in journeys 1 to 6 and 8; `sample_size`; `incr.health.check` |
| 2. A metric is a lowercase function of a column, and each kind is its own function, never a `type=` string. Measures and baselines work the same way. | `mean`, `ratio`, `conversion`, `quantile`; `total`, `count`; `Baseline.conversion` |
| 3. Everything else you declare, and everything you get back, is a capitalized noun. | `Experiment`, `Randomized`, `Sequential`, `Spec`, `FixedCount`; `Result`, `Plan`, `Decision` |
| 4. A feature attaches to the thing it is about. About one metric: an option on that metric. About how arms were assigned: `design=`. About how the decision is made: a keyword of `analyze`. A different question: `incr.<topic>.<verb>`, taking your data or a `Result`. | `covariate`, `role`, `cap`; `Randomized`, `schedule`, `Encouragement`; `by`, `alpha`, `alternative`, `sequential`; `incr.heterogeneity.test` |
| 5. A column is named by the keyword for its role, and the keyword is the same in every call. | `arm`, `unit`, `by`, `exposed`, `day`; `time` for a table's timestamp |
| 6. A fact is stated once. Only `metrics` is always required: a keyword is left out, and refused if repeated, when what you pass already declares it. A `Spec` carries the rest from call to call. | `arm` in journey 8; `unit`, `arm`, `control` in 6; `**spec` in 5 |
| 7. Every result reads the same way: `print`, `to_frame()`, `to_frame(detail="full")`, `row(...)`, `rows`, `save`. The default frame is the row's keys, the two levels, one effect with its interval, `p_value`, `finding`, `reason`. It differs in two stated cases: a design whose effect is additive shows `diff` for `lift` and only the `control` level, and a sequential look has no `p_value`. | Journeys 1 to 4, 8 and 9; the two cases in 6 and 5 |
| 8. A column's name says its scale: `lift` is relative, `diff` is in the metric's units, and bounds end in `_lower` and `_upper`. The sizing keywords follow: `lift=` or `diff=`. | Journeys 1, 6, 7 |
| 9. Thin data gives a row with a `reason`, and a null cell never appears without one; `finding="unavailable"` says the effect itself is missing. A call that cannot be honoured raises, with `code`, `field`, `value`, `allowed`, `route`. | Journeys 6 and 10 |
| 10. What you leave out takes the usual convention. A stricter guarantee is a named option. | `alpha=0.05`, two-sided, 80% power; `method="exact"` |

## The vocabulary

| Word | Means | Replaces in today's API |
|---|---|---|
| unit | What was randomized: a user, a store | `unit`, `entity` |
| arm | The group a unit was assigned to | `group`, `group_id`, `variant`, `treatment_group` |
| control | The arm the others are compared with | `control_group`, `Randomized(control_group=)` |
| metric | What is compared, built from columns | `MetricSpec`, `Metric`, `type=`, `value_column` |
| measure | A per-unit number built from event rows | `fact`, `aggregation`, `fact_sources` |
| covariate | A pre-experiment column used to narrow intervals | `Method.cuped`, `CupedCovariate`, `decision_method`, `sensitivity_methods`, `n_pre_periods` |
| segment, `by` | A value of a column the result is split by | `breakouts`, `View.breakout`, `dimension`, `dimension_value` |
| level | An arm's plain value of a metric: columns `control`, `treatment` | `mean_control`, `mean_treat` |
| lift | Treatment over control, minus one | `relative_lift`, `lift.value`, `value_scale="relative"` |
| diff | Treatment minus control, in the metric's units | `abs_diff`, `estimate`, `delta`, `value_scale="absolute"` |
| `_lower`, `_upper` | The ends of an interval | `lb`, `ub`, `abs_lb`, `lift_lb` |
| alternative | The side a test looks at: `two-sided`, `greater`, `less` | `AnalysisPlan(alternative=)` (kept) |
| role | `primary`, `guardrail` or `secondary` | `AnalysisPlan(primary=, secondaries=, guardrails=)`, `ExperimentMetric` |
| better; margin | Which way is good, `higher` or `lower`; the loss a guardrail tolerates | `preferred_direction`; `margin`, `margin_abs` (kept) |
| finding | A row's conclusion: `better`, `worse`, `higher`, `lower`, `no_worse`, `inconclusive`, `unavailable` | `stat_sig()`, `discovery`, `status`, `interpretation` |
| decision | The experiment's verdict: `pass`, `block`, `not_evaluated`, with `reasons` | `result.decisions.program`, `ProgramVerdict`, `reason_codes` |
| reason; note | Why a number is missing; a caution attached to a result | `failure_code`, `relative_unavailable_reason`; advisories, warnings |
| refusal | A call that raised | `CodedError`, `InvalidRequestError`, `CapabilityError`, `context` |
| design; allocation | How arms were assigned; the planned share of units per arm | `Randomized`, `Encouragement`, `Observational`, `SwitchbackAssignment`, `identification`; `allocation` |
| look | One analysis, of every unit so far, during a sequential experiment | capture, checkpoint, snapshot |
| exposed; day, trend | When a unit entered the experiment; a calendar day of data, read as `daily` or `cumulative` rows | `exposure_date`; `date`, `View.daily`, `View.asof` |
| cycle, period, step; washout, observe | A switchback's repeating block, its slots and their time steps; steps discarded, then kept | `cycle`, `period`, `step`; `washout_steps`, `observation_steps` |
| baseline; plan | A metric's level and spread before the experiment; arm sizes, the effect they detect, and the power | `Baseline`, `planning_baseline`, `var`, `cuped_rho`; `PowerResult`, `n_per_arm`, `mde_relative` |
| spec | The declared analysis, without data | `Experiment`, `AnalysisPlan`, `registration`, `runnable` |
| experiment | Who was exposed, when, and what is measured on them | experiment definition, `reader`, exposure source |
| summary | Per-arm moments that can be added together | `from_moments`, evidence, capture |

## The promised names

31 names, all at the top level. Everything else is experimental until its unit lands and its method is supported: the metric kinds `quantile`, `retention` and `custom`, the designs `Encouragement` and `Observational`, and every submodule. Promised with the core (22): `analyze`, `summarize`, `estimate`, the three solvers, the three metric kinds, `Baseline`, `Randomized`, the six result types, and the errors other than `InvalidDefinition` and `StaleArtifact`. Arriving later (9): `Experiment`, the three measures and `InvalidDefinition` with the warehouse unit; `Sequential` with sequential; `Spec`, `open` and `StaleArtifact` with specifications and saved results.

| Kind | Names | Count |
|---|---|---|
| Answers | `analyze`, `summarize`, `estimate`, `sample_size`, `power`, `mde`, `open` | 7 |
| Metric kinds | `mean`, `ratio`, `conversion` | 3 |
| Measures | `total`, `count`, `occurred` | 3 |
| Declarations | `Experiment`, `Baseline`, `Randomized`, `Sequential`, `Spec` | 5 |
| What comes back | `Metric`, `Summary`, `Result`, `Estimate`, `Plan`, `Decision` | 6 |
| Errors | `IncrError`, `InvalidArgument`, `InvalidDefinition`, `InvalidData`, `Unsupported`, `OutOfRange`, `StaleArtifact` | 7 |

## From today's calls

| Today | New |
|---|---|
| `from_frame(df, shape="summary", unit=, group=, control=, metrics=, plan=)` then `run(experiment, reader)`; `breakouts=[...]`, `View.breakout(...)`, `result.readout(view)` | `incr.analyze(df, arm=, control=, unit=, metrics=)`; `by=`, one column a call |
| `metrics=["revenue"]`, `{"revenue": "mean"}`, `MetricSpec(name=, type="mean", value_column=)`; `type="conversion"`; `type="ratio", numerator=, denominator=` | `incr.mean(column, name=)`; `incr.conversion(column)`; `incr.ratio(numerator, denominator)`. The kind is always written |
| `MetricSpec(type="quantile", quantile=0.9)`; `winsorization={"upper_value": v}`; `missing="zero"`; `run(..., prior=RelativeLiftPrior(distribution=Normal(mu=, sigma=)))` | `incr.quantile(column, 0.9)`; `cap=v`; `missing="zero"`; `prior=incr.bayes.Normal(mean, sd)` on the metric |
| `decision_method=Method.cuped(covariates=CupedCovariate(name=, kind=, missing="impute"))`; `Method.cuped_multicovariate(...)`; `sensitivity_methods=(Method.cuped(...),)` beside an unadjusted decision method | `covariate=`, `covariate_missing="mean"`; `covariate=[...]`; a second metric with a `covariate` and its own `name` |
| `AnalysisPlan(primary=, secondaries=, guardrails=[ExperimentMetric(metric=, margin_abs=)], q=, alternative=)`; `preferred_direction="increase"` | `role=`, `margin=` or `margin_abs=` on each metric; `fdr=`, `alternative=` on `analyze`; `better="higher"` |
| `Randomized(control_group=, allocation=, allocation_scheme=)`; `cluster=` | `control=`; `design=incr.Randomized(allocation=, scheme=, cluster=)` |
| `InferenceSpec(kind="always_valid" \| "asymptotic_mean", expected_decision_sample_size=, baseline_rate=)`, `exposure_date=`; `capture_sequential(..., previous=)`, `sequential_snapshot`, `snapshot_from_json` | `sequential=incr.Sequential(expected_units=, baseline_rate=)`, `exposed=`; `look.save(path)`, `previous=incr.open(path)` |
| `render(result, "brief")`, `readout_table(result)`, `result.to_frame(columns="summary")`, `.readout()`, `next(row for row in results if ...)` | `print(result)`, `result.to_frame()`, `result.rows`, `result.row(metric=, arm=)` |
| `row.lift.value`, `.lb`, `.ub`, `mean_control`, `mean_treat`, `abs_diff`, `n_treat`, `failure_code`, `stat_sig()`; `result.decisions.program`, `.reason_codes` | `lift`, `lift_lower`, `lift_upper`, `control`, `treatment`, `diff`, `n_treatment`, `reason`, `finding`; `result.decision`, `.reasons` |
| `required_sample_size(relative_lift, baseline, procedure, design)`, `achieved_power`, `minimum_detectable_effect`; `power_curve` | `incr.sample_size(baseline, lift=)`, `incr.power`, `incr.mde`; a loop over `incr.power` |
| `Baseline(mean=, var=)`, `Baseline.from_proportion(p)`, `planning_baseline(experiment, reader, metric)`, `cuped_rho` | `Baseline.mean(mean, sd)`, `Baseline.conversion(rate)`, `Baseline.from_data(df, metric)`, `rho` |
| `SwitchbackAssignment(periods_per_cycle=, sequence=FixedCountOrder(treated_periods=, independence_unit="shared_block"), window=SwitchbackWindow(washout_steps=, observation_steps=), calendar=SwitchbackCalendar(start=, step=))` | `incr.switchback.FixedCount(periods=, treated=, shared=True, washout=, observe=, start=, step=)` |
| `IndependentBernoulliOrder`, `SharedScheduleOrder`; `BernoulliWindowOrder`; `draw_switchback_schedule`; `from_switchback_frame(..., step= \| timestamp=, schedule=)` then `run` | `incr.switchback.Paired(probability=, shared=)`; `incr.switchback.Coin(probability=, shared=)`; `incr.switchback.draw(law, ..., step= \| time=)`; `incr.analyze(observations, design=schedule, metrics=)` |
| `from_definitions(path, con)` with YAML facts, metrics and experiments | `incr.Experiment(...)` with measures, or `incr.warehouse.load(path, con, experiment=)` |
| `run(..., results_store=ParquetResultsStore(dir))`, `store.open_run(...)`, `RunResult.from_handle`; `Experiment.to_json()`, `Experiment.from_json()`, `runnable(experiment, metric)` | `result.save(path)`, `incr.open(path)`; `incr.Spec(...)`, `spec.save(path)`, `incr.open(path)` |
| `CodedError.code`, `.context`; `InvalidRequestError`, `CapabilityError` | `IncrError.code`, `.field`, `.value`, `.allowed`, `.route`; `InvalidArgument`, `InvalidData`, `Unsupported` |
| `workflows.srm`, `workflows.health_check`, `estimators.sample_ratio_mismatch`; `Encouragement(uptake=UptakeSpec(fact=), ...)`; `Observational(adjustment=AdjustmentSet(covariates=))` | `incr.health.check`; `incr.Encouragement(uptake=)`; `incr.Observational(adjust=)` |
| `shape="panel", date=, exposure_date=`; `View.daily()`, `View.asof()`; `window_days=`; `type="retention"` | `day=`, `exposed=`; `trend="daily"`, `"cumulative"`; `days=`; `incr.retention` |
| `segment_heterogeneity(estimates)`, `segment_rollout_recommendation`; `estimate_cate`, `targeting_rule`; `estimators.sitewide(experiment, reader, metric)`; `prepare_dashboard` then `render_dashboard` | `incr.heterogeneity.test(result)`, `.rollout`; `incr.targeting.fit`, `.rule`; `incr.sitewide.impact(result, metric=)`; `incr.dashboard.show(data, **spec)` |
