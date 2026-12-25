# What a user writes

**A proposal for the owner.** Every name and convention below is his to decide; the choices of taste are listed in the design report. `incr` stands in for the final import name. Outputs show what comes back: the numbers in journeys 1 to 4 and 7 come from the pilot core, and the guardrail row of 4 and journeys 5 and 6 from today's package, on seeded example tables. They can move as units land. The columns are the proposed ones.

Journeys 1 to 5 use one table, `df`, with one row per user: `user_id`, `variant`, `country`, `enrolled_at`, `revenue`, `orders`, `purchased`, `refunded`, `pre_revenue`.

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
`lift` is relative to control: 0.0561 is 5.6% higher, with a 95% interval. `finding` says in one word what the row concluded. `print(result)` shows the same table laid out for reading. There is one row per metric and treatment arm.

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
revenue_cuped  treatment  16.1727  17.2203    0.0648  0.0392      0.0910      4.11e-07  higher   null
```
A metric with a covariate is the adjusted metric. To see both, declare both, as here. Decide which one you will act on before you look.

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
Primaries share `alpha` between them. A guardrail is a one-sided test that the metric did not move the wrong way by more than its margin (`margin_abs` in the metric's units, `margin` as a fraction of control); it uses the full `alpha`, and its interval is open on the safe side. Secondaries are selected together at `fdr`. The verdict is `pass` when every primary is better, every guardrail is no worse and the arm sizes fit the declared allocation; otherwise `block` or `not_evaluated`, with reasons. A metric with no role is reported and decides nothing.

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

look = incr.analyze(users_so_far, **spec)          # the first look
look.save("checkout.look")
look = incr.analyze(users_so_far, **spec, previous=incr.open("checkout.look"))   # every later look
```
```text
metric     arm        control  treatment  lift    lift_lower  lift_upper  p_value  finding       reason
purchased  treatment  0.6992   0.7142     0.0214  -0.0231     0.0680      null     inconclusive  null
```
A `Spec` is the keywords of `analyze`, checked without data and saved. The interval holds at every look, so it is wider than journey 1's on the same 20,000 users; a look has no p-value. `exposed` gives the order users arrived in. `previous` refuses if the plan changed or an earlier user's data did. Conversions use a finite-sample method. Means and ratios use an asymptotic one, which takes the size you expect to decide at: `incr.Sequential(expected_units=40_000)`.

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
metric             arm        control  diff    diff_lower  diff_upper  lift    p_value  finding       reason
orders             treatment  45.8958  1.5052  -0.1017     3.1121      0.0328  0.0244   inconclusive  null
adjusted_orders    treatment  null     2.0668  1.0572      3.0763      null    0.00001  higher        null
refund_per_return  treatment  null     null    null        null        null    null     unavailable   zero_denominator
```
A switchback's effect is additive, so the frame leads with `diff`: 1.5 more orders per store per kept window. Three primaries share `alpha`, which is why 0.0244 is inconclusive. The other ways to draw a schedule are `incr.switchback.Paired` (each two-period cycle is control-then-treatment or the reverse) and `incr.switchback.Coin` (a coin per window). For timestamped events, give the law `start=` and `step=` (a `timedelta`) and name `time=` in place of steps. `incr.switchback.check(observations, design=schedule)` reports what the schedule realised before you read an outcome.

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
Every solver takes `power=`, `alpha=`, `alternative=` and `allocation=` (the treatment share) and returns the same `Plan`. A baseline is numbers you know (`Baseline.mean(mean, sd)`, `Baseline.conversion(rate)`, `Baseline.ratio(...)`) or a table of past users read with the metric you will use: `incr.Baseline.from_data(last_month, incr.mean("revenue", covariate="pre_revenue"))`. On the example table that baseline needs 14,245 users per arm for a 3% lift, against 18,943 without the covariate.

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
The result reads exactly as in journey 1. Metrics name measures as they name columns. `arm` is not passed: the experiment already says it. Units whose 14 days are not over by `observed_through` are left out of that metric and counted. Definitions kept in YAML load into the same two things: `experiment, spec = incr.warehouse.load("definitions/", con, experiment="checkout")`, then `incr.analyze(experiment, **spec)`.

### 9. Reading, saving and reopening a result
```python
print(result)                        # a table for people; in a notebook it renders as HTML
result.to_frame()                    # at most 12 columns, in the library that went in
result.to_frame(detail="full")       # everything: arm sizes, diff and lift with intervals, se, df, level, role
result.rows[0].lift_upper            # typed rows; an attribute has its column's name
result.decision, result.notes        # the verdict; cautions such as a skewed ratio denominator
result.save("checkout.result")
again = incr.open("checkout.result") # the same Result, with again.spec and again.provenance
```
A file written by another release raises `StaleArtifact`, naming the release to pin or the call to run again.

### 10. A refusal, and the fix
```python
incr.analyze(df, arm="variant", control="ctrl", metrics=[incr.mean("revenue")])
```
```text
InvalidArgument: unknown_control: control='ctrl'; allowed: ('control', 'treatment'); control names
the arm that the others are compared with; incr.analyze(..., control=<one of ['control', 'treatment']>)
```
Every refusal is an `incr.IncrError` with five fields: `e.code` (`"unknown_control"`), `e.field` (`"control"`), `e.value` (`"ctrl"`), `e.allowed` and `e.route`, the call that works. Three null revenues raise `InvalidData` `missing_values`, and its route gives the choices: `incr.mean("revenue", missing="zero")` if no value means no purchase, `missing="skip"` if it means not measured. A refusal comes before any number is computed. Data that is merely thin never raises: journey 6's ratio has no returns under treatment, so that one row is empty with `reason="zero_denominator"` and the others stand.

## Where everything else attaches

| You want | You write | Kind |
|---|---|---|
| Exact conversion intervals and sizes | `incr.conversion("purchased", method="exact")`; `incr.sample_size(base, lift=0.1, method="exact")` | metric option |
| A quantile; retention; a statistic of your own | `incr.quantile("latency_ms", 0.9)`; `incr.retention("active", days=(7, 14))`; `incr.custom("orders", fn)`, where `fn(treatment, control)` returns `{"estimate": ..., "p_value": ...}` | metric kind |
| Winsorization; a Bayesian readout | `incr.mean("revenue", cap=500.0)`, or `cap_percentile=0.99`; `incr.mean("revenue", prior=incr.bayes.Normal(0.0, 0.10))`, and full detail gains `posterior`, `posterior_lower`, `posterior_upper`, `chance_better` | metric option |
| Missing values; several covariates; a model's prediction (CUPAC) | `missing="zero"` or `"skip"`; `covariate_missing="zero"` or `"mean"`; `covariate=["pre_revenue", "plan"]`; a prediction column is a covariate | metric option |
| Days | `incr.analyze(daily, ..., day="event_day", exposed="exposed_on", trend="daily")`, or `"cumulative"`: one row per `day`. A window: `incr.mean("revenue", days=14)` | columns, keyword |
| Clusters; triggered users | `design=incr.Randomized(cluster="store_id")`; `incr.Experiment(..., trigger=incr.occurred(views, time="viewed_at"))` | design; data declaration |
| Health and sample-ratio checks | `incr.health.check(df, **spec)`: rows of `check`, `finding`, `p_value`, `reason` | submodule |
| Differences across segments, pooling, rollout | `incr.heterogeneity.test(by_result)`, `.contrast(by_result, "us", "eu")`, `.rollout(by_result, cost=...)` | submodule, on a `by` result |
| Effect models and targeting | `incr.targeting.fit(df, **spec, metric="revenue", vary_by=["spend"])`, `.validate(...)`, `.rule(..., fraction=0.4).predict(new_users)` | submodule |
| An encouragement design | `design=incr.Encouragement(uptake="clicked")`: rows gain `estimand` (`itt`, `uptake`, `late`) | design |
| An observational comparison | `design=incr.Observational(adjust=["tenure_days", "plan_tier"])`; `incr.observational.sensitivity(result)` | design |
| Logged-policy comparison; assignment; bandit weights | `incr.logged_policy.compare(trace, target=new_policy, reference=old_policy)`; `incr.assignment.compile(config).decide("cart", "user-42")`; `incr.assignment.bandit_weights(arm_stats, maximize="clean")` | submodule |
| Sitewide impact | `incr.sitewide.impact(result, metric="revenue")`; site totals come from the `Experiment`, or `site_total=` | submodule, on a result |
| Overlapping experiments | `incr.overlap.analyze(df, arms=["checkout", "promo"], controls=["off", "off"], metrics=[...])`; `incr.overlap.scan(history, ...)` | submodule |
| Artifacts | `ref = incr.artifacts.publish(experiment, "s3://bucket/checkout")`; later `incr.analyze(incr.open(ref), **spec)` | submodule |
| Saved moments | `summary = incr.summarize(df, arm="variant", metrics=[...])`; `summary + other`; `incr.estimate(summary, control="control")` | functions |
| Specifications | `incr.Spec(...)` refuses whatever can be refused without data; `.save(path)`, `incr.open(path)` | declaration |
| The dashboard | `incr.dashboard.show(df, **spec, by="country")`; `incr.dashboard.html(..., path="checkout.html")` | submodule |
| Switchback and sequential sizing | `base = incr.Baseline.from_data(pilot, incr.mean("orders"), design=schedule)`; `incr.sample_size(base, diff=2.0)`, `incr.power`, `incr.mde`; `incr.switchback.unusable_chance(law, units=48)`; `incr.sample_size(base, lift=0.02, sequential=incr.Sequential(looks=14))` | the same solvers |

## The grammar

| Rule | Where it holds |
|---|---|
| 1. An answer is a lowercase function of your data. You never build an object to get one, and there is one `analyze` for every design and every source. | `analyze` in journeys 1 to 6 and 8; `sample_size`; `incr.health.check` |
| 2. A metric is a lowercase function of a column, and each kind is its own function, never a `type=` string. Measures and baselines work the same way. | `mean`, `ratio`, `conversion`, `quantile`; `total`, `count`; `Baseline.conversion` |
| 3. Everything else you declare, and everything you get back, is a capitalized noun. | `Experiment`, `Randomized`, `Sequential`, `Spec`, `FixedCount`; `Result`, `Plan`, `Decision` |
| 4. A feature attaches to the thing it is about. About one metric: an option on that metric. About how arms were assigned: `design=`. About how the decision is made: a keyword of `analyze`. A different question: `incr.<topic>.<verb>`, taking your data or a `Result`. | `covariate`, `role`, `cap`; `Randomized`, `schedule`, `Encouragement`; `by`, `alpha`, `sequential`; `incr.heterogeneity.test` |
| 5. A column is named by the keyword for its role, and the keyword is the same in every call. | `arm`, `unit`, `by`, `exposed`, `day`; `time` for a table's timestamp |
| 6. A fact is stated once. A keyword is left out when what you pass already declares it, and a `Spec` carries the rest from call to call. | `arm` in journey 8; `unit`, `arm`, `control` in 6; `**spec` in 5 |
| 7. Every result reads the same way: `print`, `to_frame()`, `to_frame(detail="full")`, `rows`, `save`. The default frame is the row's keys, the two levels, one effect with its interval, `p_value`, `finding`, `reason`. | Journeys 1 to 6 and 9 |
| 8. A column's name says its scale: `lift` is relative, `diff` is in the metric's units, and bounds end in `_lower` and `_upper`. The sizing keywords follow: `lift=` or `diff=`. | Journeys 1, 6, 7 |
| 9. Thin data gives a row with a `reason`. A call that cannot be honoured raises, with `code`, `field`, `value`, `allowed`, `route`. | Journey 10 |
| 10. What you leave out takes the usual convention. A stricter guarantee is a named option. | `alpha=0.05`, two-sided, 80% power; `method="exact"` |

Keywords of `analyze` (3 required, 11 optional): `arm`, `control`, `metrics`; columns `unit`, `by`, `exposed`, `day`; `trend`, `design`, `alpha`, `alternative`, `fdr`, `sequential`, `previous`.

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
| level | An arm's value of a metric: columns `control`, `treatment` | `mean_control`, `mean_treat` |
| lift | Treatment over control, minus one | `relative_lift`, `lift.value`, `value_scale="relative"` |
| diff | Treatment minus control, in the metric's units | `abs_diff`, `estimate`, `delta`, `value_scale="absolute"` |
| `_lower`, `_upper` | The ends of an interval | `lb`, `ub`, `abs_lb`, `lift_lb` |
| role | `primary`, `guardrail` or `secondary` | `AnalysisPlan(primary=, secondaries=, guardrails=)`, `ExperimentMetric` |
| better | Which way is good: `higher` or `lower` | `preferred_direction` |
| margin | The loss a guardrail tolerates | `margin`, `margin_abs` (kept) |
| finding | A row's conclusion: `better`, `worse`, `higher`, `lower`, `no_worse`, `inconclusive`, `unavailable` | `stat_sig()`, `discovery`, `status`, `interpretation` |
| decision | The experiment's verdict: `pass`, `block`, `not_evaluated` | `result.decisions.program`, `ProgramVerdict` |
| reason; note | Why a number is missing; a caution attached to a result | `failure_code`, `relative_unavailable_reason`; advisories, warnings |
| refusal | A call that raised | `CodedError`, `InvalidRequestError`, `CapabilityError`, `context` |
| design | How arms were assigned | `Randomized`, `Encouragement`, `Observational`, `SwitchbackAssignment`, `identification` |
| allocation | The planned share of units per arm | `allocation`, `PowerDesign.allocation` |
| look | One analysis during a sequential experiment | capture, checkpoint, snapshot |
| exposed | When a unit entered the experiment | `exposure_date`, `enrolled_on` |
| day, trend | A calendar day of data; `daily` or `cumulative` rows | `date`, `View.daily`, `View.asof` |
| cycle, period, step; washout, observe | A switchback's repeating block, its slots and their time steps; steps discarded, then kept | `cycle`, `period`, `step`; `washout_steps`, `observation_steps` |
| baseline | A metric's level and spread before the experiment | `Baseline`, `planning_baseline`, `var`, `cuped_rho` |
| plan | Arm sizes, the effect they detect, and the power | `PowerResult`, `n_per_arm`, `mde_relative` |
| spec | The declared analysis, without data | `Experiment`, `AnalysisPlan`, `registration`, `runnable` |
| experiment | Who was exposed, when, and what is measured on them | experiment definition, `reader`, exposure source |
| summary | Per-arm moments that can be added together | `from_moments`, evidence, capture |

## The promised names

31 names, all at the top level. Everything else is experimental until its unit lands and its method is supported: the metric kinds `quantile`, `retention` and `custom`, the designs `Encouragement` and `Observational`, and every submodule.

| Kind | Names | Count |
|---|---|---|
| Answers | `analyze`, `summarize`, `estimate`, `sample_size`, `power`, `mde`, `open` | 7 |
| Metric kinds | `mean`, `ratio`, `conversion` | 3 |
| Measures | `total`, `count`, `occurred` | 3 |
| Declarations | `Experiment`, `Baseline`, `Randomized`, `Sequential`, `Spec` | 5 |
| What comes back | `Metric`, `Summary`, `Result`, `Estimate`, `Plan`, `Decision` | 6 |
| Errors | `IncrError`, `InvalidArgument`, `InvalidDefinition`, `InvalidData`, `Unsupported`, `OutOfRange`, `StaleArtifact` | 7 |

Promised with the core (22): `analyze`, `summarize`, `estimate`, the three solvers, the three metric kinds, `Baseline`, `Randomized`, the six result types, and the errors other than `InvalidDefinition` and `StaleArtifact`. Arriving later (9): `Experiment`, the three measures and `InvalidDefinition` with the warehouse unit; `Sequential` with sequential; `Spec`, `open` and `StaleArtifact` with specifications and saved results.

## From today's calls

| Today | New |
|---|---|
| `from_frame(df, shape="summary", unit=, group=, control=, metrics=, plan=)` then `run(experiment, reader)` | `incr.analyze(df, arm=, control=, unit=, metrics=)` |
| `metrics=["revenue"]`, `{"revenue": "mean"}`, `MetricSpec(name=, type="mean", value_column=)`; `type="conversion"`; `type="ratio", numerator=, denominator=` | `incr.mean(column, name=)`; `incr.conversion(column)`; `incr.ratio(numerator, denominator)`. The kind is always written |
| `MetricSpec(type="quantile", quantile=0.9)`; `winsorization={"upper_value": v}`; `missing="zero"`; `run(..., prior=RelativeLiftPrior(distribution=Normal(mu=, sigma=)))` | `incr.quantile(column, 0.9)`; `cap=v`; `missing="zero"`; `prior=incr.bayes.Normal(mean, sd)` on the metric |
| `decision_method=Method.cuped(covariates=CupedCovariate(name=, kind=, missing="impute"))`; `Method.cuped_multicovariate(...)` | `covariate=`, `covariate_missing="mean"`; `covariate=[...]` |
| `sensitivity_methods=(Method.cuped(...),)` beside an unadjusted decision method | a second metric with a `covariate` and its own `name` |
| `breakouts=[...]`, `View.breakout(...)`, `result.readout(view)` | `by=`, one column a call |
| `AnalysisPlan(primary=, secondaries=, guardrails=[ExperimentMetric(metric=, margin_abs=)], q=)` | `role=`, `margin=` or `margin_abs=` on each metric; `fdr=` |
| `preferred_direction="increase"` | `better="higher"` |
| `Randomized(control_group=, allocation=, allocation_scheme=)`; `cluster=` | `control=`; `design=incr.Randomized(allocation=, scheme=, cluster=)` |
| `InferenceSpec(kind="always_valid" \| "asymptotic_mean", expected_decision_sample_size=, baseline_rate=)`, `exposure_date=` | `sequential=incr.Sequential(expected_units=, baseline_rate=)`, `exposed=` |
| `capture_sequential(..., previous=)`, `sequential_snapshot`, `snapshot_from_json` | `look.save(path)`; `previous=incr.open(path)` |
| `render(result, "brief")`, `readout_table(result)`, `result.to_frame(columns="summary")`, `.readout()` | `print(result)`, `result.to_frame()`, `result.rows` |
| `row.lift.value`, `.lb`, `.ub`, `mean_control`, `mean_treat`, `abs_diff`, `n_treat`, `failure_code`, `stat_sig()`; `result.decisions.program` | `lift`, `lift_lower`, `lift_upper`, `control`, `treatment`, `diff`, `n_treatment`, `reason`, `finding`; `result.decision` |
| `required_sample_size(relative_lift, baseline, procedure, design)`, `achieved_power`, `minimum_detectable_effect`; `power_curve` | `incr.sample_size(baseline, lift=)`, `incr.power`, `incr.mde`; a loop over `incr.power` |
| `Baseline(mean=, var=)`, `Baseline.from_proportion(p)`, `planning_baseline(experiment, reader, metric)`, `cuped_rho` | `Baseline.mean(mean, sd)`, `Baseline.conversion(rate)`, `Baseline.from_data(df, metric)`, `rho` |
| `SwitchbackAssignment(periods_per_cycle=, sequence=FixedCountOrder(treated_periods=, independence_unit="shared_block"), window=SwitchbackWindow(washout_steps=, observation_steps=))` | `incr.switchback.FixedCount(periods=, treated=, shared=True, washout=, observe=)` |
| `IndependentBernoulliOrder`, `SharedScheduleOrder`; `BernoulliWindowOrder`; `draw_switchback_schedule`; `from_switchback_frame(..., schedule=)` then `run` | `incr.switchback.Paired(probability=, shared=)`; `incr.switchback.Coin(probability=, shared=)`; `incr.switchback.draw(law, ...)`; `incr.analyze(observations, design=schedule, metrics=)` |
| `from_definitions(path, con)` with YAML facts, metrics and experiments | `incr.Experiment(...)` with measures, or `incr.warehouse.load(path, con, experiment=)` |
| `run(..., results_store=ParquetResultsStore(dir))`, `store.open_run(...)`, `RunResult.from_handle` | `result.save(path)`, `incr.open(path)` |
| `Experiment.to_json()`, `Experiment.from_json()`, `runnable(experiment, metric)` | `incr.Spec(...)`, `spec.save(path)`, `incr.open(path)` |
| `CodedError.code`, `.context`; `InvalidRequestError`, `CapabilityError` | `IncrError.code`, `.field`, `.value`, `.allowed`, `.route`; `InvalidArgument`, `InvalidData`, `Unsupported` |
| `workflows.srm`, `workflows.health_check`, `estimators.sample_ratio_mismatch` | `incr.health.check` |
| `Encouragement(uptake=UptakeSpec(fact=), ...)`; `Observational(adjustment=AdjustmentSet(covariates=))` | `incr.Encouragement(uptake=)`; `incr.Observational(adjust=)` |
| `shape="panel", date=, exposure_date=`; `View.daily()`, `View.asof()`; `window_days=`; `type="retention"` | `day=`, `exposed=`; `trend="daily"`, `"cumulative"`; `days=`; `incr.retention` |
| `segment_heterogeneity(estimates)`, `segment_rollout_recommendation`; `estimate_cate`, `targeting_rule` | `incr.heterogeneity.test(result)`, `.rollout`; `incr.targeting.fit`, `.rule` |
| `estimators.sitewide(experiment, reader, metric)`; `prepare_dashboard` then `render_dashboard` | `incr.sitewide.impact(result, metric=)`; `incr.dashboard.show(data, **spec)` |
