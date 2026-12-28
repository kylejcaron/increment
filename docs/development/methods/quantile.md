# Comparing arms at a quantile: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when a metric is a quantile of the outcome over units, such as the 0.9 quantile of latency; written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by a script that follows only this note, replays every call of `pilot/cases/quantile_old.json.xz` from raw inputs with stand-ins for every `increment` name, and compares every recorded field: 99 calls, 263 result rows, 6,840 floats, none off by more than 7.4e-16 relative (that one is a planning answer; every sampling number of a readout is bit-identical). "Ran" names the saved call that shows a rule; "read, not run" says no saved call does.

**File keys.** Under `increment/`: `q` estimation/quantile.py · `cert` estimation/_certified.py · `inf` estimation/inference.py · `fh` estimation/_fixed_horizon.py · `tails` estimation/_tails.py · `var` estimation/variance.py · `res` estimation/results.py · `eng` estimation/engine.py · `rref` estimation/_readout_refusals.py · `ac` estimation/arm_contract.py · `fcr` estimation/_fcr_reinterval.py · `pas` readouts/_passes.py · `mrow` readouts/_metric_rows.py · `rnd` readouts/_randomized.py · `com` readouts/_common.py · `ms` _metric_specs.py · `fv` _frame_validation.py · `fm` _frame_moments.py · `fr` frame.py · `src` sources.py · `req` _readout_request.py · `run` _runnability.py · `seq` sequential_state.py · `sem` semantics/models.py · `bre` breakout/estimates.py · `pb` _planning_baseline.py · `bld` query/builders.py · `ard` query/artifact_reader.py · `nat` query/native_source.py. Documents and tests: `gq` docs/guides/quantile-metrics.md · `lim` docs/limitations.md · `trec` tests/estimation/test_quantile_recovery.py · `tq` tests/estimation/test_quantile.py · `tora` tests/oracles/test_quantile_oracle.py · `tpow` tests/power/test_quantile_power_recovery.py · `tcore` tests/power/test_core.py

**Where the line is drawn.** In scope: the per-unit values, the interval, the p-value, the row, and what is refused. Owned elsewhere and only cited: reading a table, missing values, the near-flat update (`docs/development/methods/plain.md`, here "plain"); roles, levels, families, verdict (`docs/development/methods/decisions.md`, "decisions"); sample size, power and smallest effect (`docs/development/methods/planning.md` §3.4, "planning"); the posterior (unit `bayes`); warehouse collection.

**Notation.** `y_1 <= ... <= y_n` one arm's sorted values; `q` the quantile; `α` the level of the test; `t = α/2`; `Bin(n, p)` a binomial count; `z = Z(α/2)` the upper-tail Normal quantile; `c`, `t` as subscripts mark control and treatment.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "`p_value() <= alpha` exactly when the interval at that alpha excludes zero" (`gq:91-92`) | Not at equality. The p-value is found by halving and lands up to 4e-14 above the level it approaches (§4.3) | ran: `directed.level_of_its_own_p_value`: at `alpha=0.03125` the row is significant with p = 0.031250000000000014, and a family cut at 0.03125 does not select it |
| Sequential requests refuse with `sequential.route.unsupported`, and under explicit registration with `arm.metric.quantile_sequential` (`gq:100-103`) | Automatic `always_valid`: `definition.inference.always_valid_metric_type`, or `sequential.source.invalid` without planned shares. Registration: `sequential.route.unsupported`. The third code is reached only by a planning procedure | ran: `refuse.sequential`, `path.definitions.options`, `power.procedure` |
| A cluster refuses with `arm.metric.quantile_cluster` (`gq:110`) | Three codes: `source.frame.cluster_capability` (one row per unit), `evidence.cluster_unavailable` (panel), the named one (definitions, artifact) | ran: `refuse.cluster` |
| No breakouts: `readout.metric.quantile_breakout` (`gq:111`) | Also `breakout.quantile` (definitions, `asof` by segment) and, by day, `readout.metric.quantile_grain` or `frame.asof.quantile_unsupported` | ran: `refuse.breakout`, `path.definitions.options` |
| No CUPED: `arm.metric.quantile_cuped` (`gq:112`) | A declared method refuses earlier: `frame.metric.cuped_does_apply`, or `definition.experiment.metric_declares_cuped` | ran: `refuse.cuped`, `refuse.declaration` |
| Quantiles "do not support `window_days`" (`gq:44-45`) | Definitions accept it and give a result; a dataframe and a reopened artifact refuse, both with a dataframe code | ran: `path.definitions.options.window_days_complete` |
| "`value_scale="absolute"` is refused outright" (`gq:117`) | So is `"relative"` | ran: `refuse.alternative` |
| "Increment reports `n`, `q`, `level`, and the required `n_min`" (`gq:79`) | In a readout the error's own context has `metric`, `arm`, `error` (prose); the numbers are only on the hidden cause | ran: `option.quantile.feasibility_floor` |
| "sampling floor … twenty for a quantile" (`lim:97`, `lim:178`) | A floor of planning only. A readout of six units per arm gives a median | ran: `option.quantile.feasibility_floor` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran). The first twelve were found by the reference lane, whose report describes them.

1. A saved baseline without its `metric_type` comes back as a plain mean's (`state.baseline.edited_file`).
2. A window works through definitions and refuses through the artifact made from them.
3. An absent control has two codes: `source.frame.control_missing` and `estimation.quantile.control_group_found`.
4. A cluster has three codes, and 5. a view by day four (table above).
6. Positive data refused as non-positive: values 1 and 9, where the allowance of §3.3 takes the lower end to -1.
7. Sizing on a pilot with zeros can refuse with a readout's code. 8. Two uncoded errors: `achieved_power(2**60, ...)` and a polars Decimal column.
9. Sequential codes, 10. `value_scale="relative"` (table above). 11. A column of numeric text or of booleans is accepted.
12. A checkpoint replays with the quantile dropped from its catalog, or with its level changed.
13. **The p-value misses an exact tie with a level** (table above). Exact ties are ordinary here: every p-value is twice a binomial tail, and at the median those are whole multiples of `2^(1-n)`.
14. **One bad arm stops the whole run**, also for other metrics: an arm of five units, or one with a zero at its lower end, refuses a call whose means are fine (`directed.arms_without_a_value`, `refuse.values`).
15. **The plan can make a readable metric unreadable.** Six units per arm carry a median at 0.05; with a second primary the level is 0.025, seven are needed, and the run refuses (`directed.split_level_below_the_bracket`).
16. **A guarded row loses its counts**, and its message speaks of "an arm mean" (`unavailable.lift_guard`).
17. **The two quantiles are never reported.** `mean_control`, `mean_treat`, `abs_diff` are null and no other field holds them.
18. **Large ratios refuse the run.** Quantiles 1e400-fold apart overflow, and a loss below 2^-53 rounds to -1; both raise `estimation.tails.unresolvable` (`directed.large_ratios`).
19. The control-only frame says "no treatment" (`readout.arms.no_treatment`), while a frame without control never reaches the readout.

## 1. The data

One value per unit, no others: the outcome `y`, the arm label (cast to text, `q:726`). No covariate, denominator, cluster or segment.

| Way in | The unit's value |
|---|---|
| dataframe, `shape="summary"` | the column (plain §1.3) |
| dataframe, `shape="panel"` | the correctly rounded sum of the unit's rows (`fm:1739-1761`); ran: `path.panel`, `directed.panel_totals` |
| definitions | the metric's `aggregation` of the unit's events in its window (`bld:1161-1165`); `sum` and `max` give a unit without events 0, `avg_event` leaves it out (ran: `directed.definitions_aggregations`, 200 and 180 units per arm); `avg_calendar_day` refuses (`sem:1730-1739`). A unit whose window is not over is left out |
| reopened artifact | the same, from the published unit-days |
| exported moments | never: no sum holds an order statistic (§7) |

The rows are read whole into memory (`mrow:359-382`). The arms are split, turned to floats and sorted once each (`q:723-728`, `q:462-482`). Row order changes nothing (ran: `edge.row_order`).

**What is needed:** the sorted values, or any table of distinct values with their counts per arm. Everything in §3 and §4 depends on the data through that table alone, and such tables of disjoint parts add up. Sums, however many, do not serve.

## 2. The variants

Per-unit randomization only. Triggered populations work through definitions and artifacts, as for a mean (ran: `path.triggered_population`). Every other design refuses (§7). Several treatment arms: each is compared with control alone; control is prepared once (`q:751-757`).

## 3. The estimator

### 3.1 The point

`Q` is NumPy's linear interpolation (`q:400`): `h = (n-1)·q`, `i = ⌊h⌋`, `g = h - i`, `a = y_{i+1}`, `b = y_{i+2}` (or `a` at the end); `Q = a + (b-a)·g` for `g < 0.5`, else `b - (b-a)·(1-g)`.

### 3.2 The bracket

Ranks `(A, B)` at level `α` (`q:308-339`), 1-based, the comparison `<=` exact:

- `A` is the largest rank with `P(Bin(n, q) <= A-1) <= t`;
- `B = n - K + 1`, with `K` the largest with `P(Bin(n, q) >= n-K+1) <= t`. The second tail is read with `q` itself, not with a rounded `1-q`.
- `A < 1` or `K < 1`: there is no bracket. `B <= A` is checked today and cannot happen: the two tails would sum past `α`.

`low = y_A`, `high = y_B`. **Tied** means that two equal values lie at neighbouring ranks within `A..B` (`q:480-502`). The smallest `n` with a bracket: `n_min`, the smallest `n` with `max(q, 1-q)^n <= t` (`q:273-292`). At `α = 0.05`: 6 for the median, 36 for 0.1 and 0.9, 368 for 0.01 and 0.99.

### 3.3 How finely the outcome was recorded

Three facts per arm; none depends on `α` (`q:394-419`):

- `floor`: the smaller of `ln Q - ln(largest positive value below Q)` and `ln(smallest value above Q) - ln Q`; 0 when `Q <= 0` or neither exists (`q:342-354`).
- `cell`: `share · step`. `share` is the fraction of units whose value occurs at least twice. Over the sorted distinct *repeated* values, with `lo` the largest `<= Q` and `hi` the smallest `>= Q`, `step` is the smallest of `hi - lo` (when they differ), `lo` minus the repeated value before it, and the repeated value after `hi` minus `hi`; 0 with fewer than two repeated values (`q:357-371`).
- `repeated`: how many distinct repeated values lie in `[low, high]` of the bracket at **0.05, whatever `α` is**; 0 when that bracket does not exist (`q:406-412`). The arm is **resolved** at 12 or more (`q:297`, `q:422-423`).

### 3.4 The half-width on the log scale

Refuse when `Q <= 0` or `low <= 0` (`q:500-501`). Then (`q:426-439`):

- bracket not tied, or arm resolved: `w = (ln high - ln low)/2`, the classical (Woodruff) width;
- else `e = min(cell, high - low)/4`, `low' = low - e`, refuse if `low' <= 0`; `w = max(ln Q - ln low', ln(high + e) - ln Q, floor)`.

`w <= 0` refuses as degenerate (`q:455-459`). `SE = w/z` (`q:516-522`). `w` never shrinks as `α` does, because both ends and `e` only move outward.

### 3.5 The contrast

`L = ln(Q_t/Q_c)`: `log1p((Q_t - Q_c)/Q_c)` when `min >= max/2`, else `ln Q_t - ln Q_c` (`var:337-361`). There is no difference in the outcome's units.

## 4. From estimate to row

### 4.1 The interval

1. `S = hypot(SE_t, SE_c)`. `S >= 0.5` withholds the row (§6). `S` depends on `α` and not monotonely (ran: `unavailable.lift_guard`, 0.1046 at 0.05 and 0.1041 at 0.025), so **a pair of arms can pass at one level and fail at another** (ran: `unavailable.family_reissue`; the exact limit: `unavailable.lift_guard_threshold`).
2. The reference is Normal, whatever `n` (`q:99`, `fh:149-155`). The update and the bounds are plain §4.1 steps 3 and 4 with `z` for the t quantile (`inf:637-649`, `tails:139-192`): `lift = expm1(mu)`, `lb, ub = expm1(mu ∓ z·sigma)`. `level = fsum(1, -α)`.
3. `z` cancels: up to rounding and the near-flat update, the log half-width is `hypot(w_t, w_c)`. `z` matters only for `log_se` and the guard.
4. `stat_sig` compares the interval with 0 (`res:2708-2710`).

### 4.2 Which level

A primary: `α/(P·A)`, decisions §3.2, where `A` counts **every enrolled arm, also one in which nobody has a value** (`rnd:229-233`; ran: `directed.arms_without_a_value`, 0.025). A secondary is first cut at the plan's level. `run(alpha=)` without a plan is that level. Family selection is decisions §3.3 on the p-value of §4.3; a selected row is then cut again at `f`, the bracket, the widths and the guard anew. Only the decision row of a selected arm is cut again (`rnd:341-359`, `rnd:500-556`); unselected and sensitivity rows stay at the first level (ran: `directed.selected_with_sensitivity`). A bracket at `f` always exists for a selected row, since its p-value is at most `f`; the guard can still withhold it. A family's own cut cannot be repeated from finished rows (`fcr:30-31`; ran: `directed.finished_quantile_rows`).

### 4.3 The p-value

The smallest level at which the interval excludes no effect; it never depends on `α` (`q:557-624`):

`excludes(a)`: both arms have a bracket at `a` with positive ends, and `|L| > z·hypot(w_t/z, w_c/z)` at level `a`. An arm that would refuse does not exclude; a half-width of 0 does count.

1. Not excluded at the largest float below 1: p = 1. Excluded at 1e-300: p = 1e-300.
2. Else halve `[ln 1e-300, ln(1-2^-53)]` 60 times, keeping the end that excludes; p is that end. Stop early when `exp(mid)` is no longer strictly between the ends.

**What it equals.** Widths change only where a rank moves, that is at `2·P(X <= k)` for one of the four tails. So the exact answer is **twice the largest of the four tails behind the ranks at the level found**. Computing that instead changes no saved p-value by more than 9e-14 relative, and it moves only the exact ties of defect 13. The `z` in `excludes` can be dropped as well: no saved call and none of 580 random pairs of arms changed.

### 4.4 A prior

`mu`, `sd` on the relative lift (`RelativeLiftPrior(Normal)`, also at `run`): the unit `bayes`' Normal posterior of `(L, S)`, at the row's own level, beside an unchanged interval and p-value. On the lift's scale the likelihood is `Normal(expm1(L), e^L·S)` (ran: `path.prior`). A withheld row has none.

### 4.5 Order of rows

Arms by label as text, within an arm the methods in declared order, failed cells after the rows of a low-level call (`q:757-802`, `q:837`); decisions §4.4 orders a readout.

## 5. State between calls

None of its own. A row is saved like a mean's. A pilot's values are kept in the baseline (planning §5). A checkpoint of a sequential experiment lists an unmodelled quantile in its catalog and never estimates it (ran: `directed.checkpoint_on_every_path`, `state.checkpoint.mixed_catalog`).

## 6. Unavailable results

| When | What comes back |
|---|---|
| `S >= 0.5` (`inf:610-618`, `q:789-792`) | a failed cell, `estimation.engine.lift_guard`, `reason = delta_method_unreliable` (`eng:2879-2896`): no numbers, no counts, no p-value. A sensitivity row does the same. Its family goes on: the cell counts as a sure non-rejection |
| an enrolled arm without any value, control included | the cells of that arm (or of all arms) fail with `readout.cell.missing_metric_observations`; the others stand (`pas:530-546`; ran: `directed.arms_without_a_value`) |
| no unit has finished its window | every cell fails the same way (ran: `path.definitions.values`) |
| too few units, a zero or negative end, no spread | **no row: the run refuses** (§7.3) |

## 7. Refusals

Classes: I `InvalidRequestError`, U `UnsupportedRequestError`, C `CapabilityError`, D `DefinitionError`. Every code below was raised by a saved call unless marked.

### 7.1 Declaring

In this order for `MetricSpec` (`ms:183-246`); the checks of a plain metric come around them (plain §7.1).

| Code | Class | When | Context |
|---|---|---|---|
| `frame.metric.type_quantile_needs` | I | `quantile` absent, or not inside (0, 1); NaN too | `name, quantile` |
| `frame.metric.sets_quantile_but` | I | `quantile` on another type | `name, type` |
| `frame.metric.cuped_does_apply` | I | a CUPED method | `name` |
| `conversion_inference.finite_sample.metric_type` | I | the exact conversion test asked for | `metric, metric_type` |
| `frame.metric.winsorization_applies_type` | I | a cap | `name, type` |
| `frame.metric.sets_threshold_days` | I | `threshold_days` | `name, type` |
| `frame.metric.window_days_supported` | I | `window_days`; also at `run` and `planning_baseline` of an artifact whose metric has one (`ard:872-873`, `ms:490-496`, `run:885-890`) | `name` |
| `frame.metric.type_but_sets` | I | a numerator or denominator | `name, type` |
| `frame.metric_type_quantile` | I | the short form `{"latency": "quantile"}` (`ms:389-390`) | `name` |
| `definition.quantile.metric_use_avg` | D | `aggregation: avg_calendar_day` | `name, path` |
| `definition.validation` | D | YAML with `quantile` missing or outside (0, 1) | `errors, path, route` |
| `definition.experiment.metric_declares_cuped` | D | YAML with a CUPED method | `experiment_name, metric_name, path` |

### 7.2 Binding

| Code | Class | When | Context |
|---|---|---|---|
| `source.frame.cluster_capability` | C | a cluster on a summary frame (`fv:1266-1276`) | `cluster, feature, mechanism, metrics, route, uptake` |
| `evidence.cluster_unavailable` | C | a cluster on a panel | `constructor, offered, requested, route` |
| `frame.missing_policy.panel_skip` | U | `missing="skip"` on a panel | `missing` |
| `definition.inference.always_valid_metric_type` | D | a sequential plan with a quantile primary, secondary or guardrail (`seq:82-96`) | `metric, metric_type` |
| `sequential.source.invalid` | C | the same without planned shares | `mechanism, reason, required, route` |
| `plan.guardrail.margin_required`, `plan.guardrail.direction`, `definition.metric_margin_requires_direction`, `plan.observational.relative_margin` | I, I, D, U | the plan's own rules: decisions §7.2 | |
| `source.frame.switchback.metric` | C | a schedule of days | `message, metrics, reason` |

### 7.3 Running

**First fault wins, in this order** (ran: the pairs of faults in `directed.first_refusal` and `refuse.*`; pairs no call combines, such as 8 with 9 or 10 with 11, are placed by reading):

| # | Code | Class | When | Context |
|---|---|---|---|---|
| 1 | `facade.analysis.exploratory_metrics_source_limited`, `kernel.request.population_scope_only`, `facade.analysis.trigger_unsupported` | C, I, C | options no dataframe metric takes (plain §7.3) | |
| 2 | `sequential.route.unsupported` | C | registered sequential state (`q:638-645`) | `reason` |
| 3 | `conversion_inference.finite_sample.metric_type` | I | a decision method asking for the exact test | `metric, metric_type` |
| 4 | `readout.metric.quantile_breakout` | C | rows by segment (`rref:130-138`); `evidence.breakout_unavailable` from moments, `breakout.quantile` for `asof` by segment on definitions (`bre:360-375`) | `metric` |
| 5 | `readout.metric.quantile_grain` | C | by day (`src:376-387`); a panel's `asof`: `frame.asof.quantile_unsupported` (`fm:55-58`, `fm:1303-1304`); a summary or moments: `evidence.grain_unavailable` | `grain, metric` |
| 6 | `readout.metric.quantile_alternative` | U | one-sided, or any shifted null: a guardrail, a margin, `null_abs=0` too (`rref:139-148`) | `metric` |
| 7 | `readout.observational.quantile` | U | an observational design (`run:879-884`, `rref:240-246`) | `metric` |
| 8 | `arm.metric.quantile_cluster` | C | a cluster, on definitions and artifacts (`req:206-226`, `ac:610-627`) | `cluster, metric, metric_type` |
| 9 | `arm.metric.quantile_cuped` | U | CUPED asked for at `run` (`q:646-653`) | `metric` |
| 10 | `breakout.quantile` | C | an encouragement design (`bre:360-375`) | `method, names, reason, remedy` |
| 11 | `readout.assignment.estimands`, `readout.randomized.value_scale` | I, U | `estimands=["late"]`; any `value_scale` | |
| 12 | `evidence.unit_rows_unavailable` | C | the metric is declared over exported moments | `constructor, offered, requested, route` |
| 13 | `readout.arms.no_treatment` | I | only control is there | `control_group, observed_arms` |
| 14 | `estimation.quantile.control_group_found` | I | no control among the units (`q:729-734`) | `arms, control_group` |
| 15 | `estimation.quantile.estimate_quantile.metric_arm` | I | the first bad arm, control before the treatments by label (`q:736-758`) | `metric, arm, error` (prose) |
| 16 | `estimation.tails.unresolvable` | I | the ratio or an end overflows, or rounds to -1 (`tails:139-192`) | `tail_or_alpha, value, what` |

**Behind number 15**, readable only as the exception's `__context__`, in this order: `estimation.diagnostics.alpha` (`alpha`) and `estimation.meta.alpha_too_small` (α/2 is 0) (`q:301-305`); then of `estimation.quantile.`: `log_quantile_se` (`q`), `values_one_dimensional` (`shape`), `values_contain_non` (`n_bad`) (`q:467-477`), `too_small_bound` (`n, q, level, n_min`), `quantile_positive_log` (`q, point, lo`; `lo` is `low`, or `low'` when the allowance did it), `degenerate_spread_order` (`q`). A readout can reach only the last three and `alpha_too_small`: the rest fail earlier.

### 7.4 Elsewhere

| Code | Class | When | Context |
|---|---|---|---|
| `source.frame.quantile_no_moments` | C | exporting moments of an experiment with a quantile, before any read (`src:205-240`); observational: number 7 | `metric, route` |
| `evidence.operation_unavailable` | C | definitions' summaries, panels, factor and day sources (`nat:3995-4010`); exporting a reopened checkpoint | `constructor, offered, requested, route` |
| `analysis.planning_baseline.quantile_source_unavailable`, `.quantile_insufficient_data` | C | a baseline from moments; fewer than two control units (`pb:342-352`) | `metric` |
| `arm.metric.quantile_sequential` | U | a sequential planning procedure (`ac:626-627`) | none |
| `estimation.quantile.no_decision_method` | failed cell | a low-level call with an empty list of methods (`q:696-716`) | `metric, group_id` |
| `estimation.family.exploratory_construction` | U | finished quantile rows given to `select_exploratory_family` | `constructions, rows` |

**Read, not run:** `com:319-332` for a cluster, a breakout and an alternative (the checks above come first); `source.frame.quantile_daily` (`fr:189-193`, `fr:1955-1956`); a count of more than 4,096 whose comparison stays undecided (`q:260-261`, which then rounds outward).

## 8. Missing data

Plain §8 for one row per unit: `error` refuses with the count, `skip` leaves the unit out, `zero` counts it as 0. A zero can then make `low` zero and refuse the run (ran: `option.missing`). The warning on missing by arm is plain §10.3 (ran: `directed.arms_without_a_value`). On a panel a missing day is refused under `error` and 0 under `zero` (ran: `directed.panel_totals`).

## 9. Random procedures

None.

## 10. Notes

A row whose reported width is not the classical one says so in `note` (`q:102-116`, `q:760`, `q:798-799`): with `R = hypot(SE)/hypot(classical SE)` to two decimals, "this row's interval is R times as wide as the classical Woodruff interval: tied values ...", or "has positive width where the classical Woodruff interval has none". `R >= 1`, because the reported interval contains the bracket, and it can print as 1.00. It moves with the level.

## 11. Numerical care that changes outputs

Each step was replaced by plain floats, one at a time, over all 99 calls.

| Step | Today | Plain floats | Largest effect on saved values |
|---|---|---|---|
| binomial tails | enclosed in rational bounds, exact sum when undecided (`q:147-270`, `cert:299`) | SciPy `bdtr`, `bdtrc` | 1 call: the guide's p-value by 1.0e-12 (n = 1,012 and 988); no rank, no tie at a level |
| ranks | seeded by the inverse, then checked against the tail | the inverse alone (`binom.ppf`) | **wrong**: ranks off at exact ties (`directed.alpha_at_a_binomial_tail`, `directed.level_of_its_own_p_value`); at tails of 1e-271 and 1e-300 nonsense (p 0.0011 for 2e-271) |
| `z` | by the upper tail, `norm.isf(α/2)` | `norm.ppf(1 - α/2)` | 3e-12 at the levels saved in readouts, 2e-6 at `α = 1e-12`, infinite below 1e-16; next to `α = 1` it is 0 and the p-value divides by zero |
| `L` | `log1p` near 1 | `ln Q_t - ln Q_c` | 2e-14 in ordinary rows, 6e-4 at an offset of 1e12, and a total loss that should refuse gets a row |
| the point | NumPy's two-sided formula | `a + (b-a)·g` | only the smallest numbers a float holds (`edge.magnitudes.subnormal`, 4 %) |
| near-flat update | plain §4.1 step 3 | left out | 1.8e-11 relative, on one bound near 0 |
| `z/z` in `excludes` | kept | dropped | nothing |
| allowance `e` | §3.4 | left out | up to 1.9-fold on tied data: **not** rounding; it holds the error rate (§15) |

**The last digits depend on:** `scipy.stats.norm.isf`, `math.log`, `log1p`, `expm1`, `numpy.quantile`. Not on `binom.ppf`, which only seeds. SciPy's `bdtr` is off by up to about 1e-12 relative for arms of 700 to 1,500 units; a p-value to be compared below that needs the exact sum.

**Saved values that are rounding noise or sit at the edge of floats** (compare loosely or by reason): in `edge.magnitudes`, the row `neighbouring_int_above_2**53` (its lift is 6.7e-15, the gap between two floats) and `offset_1e12` (1.4e-13, right to about four digits); every number of `subnormal`. No other saved number near zero is noise: p-values down to 1e-300 are exact tails.

## 12. Published procedures

Woodruff (1952): the order statistics at binomial ranks bound a quantile without a model of the distribution. Each arm's bracket holds that guarantee at `α`; halving its log width and combining two arms as if Normal does not carry it over (`gq:49-53`). The allowance, the 12 repeated values and the floor are this package's own, set by simulation (`q:431-433`, `trec:322-325`). The p-value is the usual inversion of a family of intervals; it is valid because the intervals nest.

## 13. Result fields

As a plain lift row (plain §13), except:

| Field | A quantile's row |
|---|---|
| `lift.value, lb, ub, level, alpha, log_mean, log_se` | §4.1; `log_se = S` depends on `α` |
| `scale`, `reference_kind`, `reference_df` | `log`, `normal`, null; the evidence of a low-level call says `quantile_inversion` (`eng:1736-1743`) |
| `quantile_p_value`, `p_value()` | §4.3 (`res:2972-2973`) |
| `n_control`, `n_treat` | units with a value |
| `mean_control`, `mean_treat`, `abs_*`, `null_abs`, `dof`, `n_clusters` | always null |
| `note` | §10 |
| `metric_type` in frames | `quantile` |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/quantiles.py`. File names and line counts below are the proposal's.*

**One module, `increment/quantiles.py`** (not `increment/quantile.py`: importing a submodule of that name would replace the function `incr.quantile`). `UNITS["quantile"] = "incr.quantiles"`. No own value or state, no `payload`.

```
check(spec)                    refuse alternative != "two-sided"; by, trend; sequential; design.kind != "randomized"
needs(metric, spec, schema)    Needs(moments=False, values=True)
cells(reading, metric, spec)   sort each arm once -> Arm; one Cell per treatment arm; cut(test) = §3.4, §4.1; p once per cell
baseline(data, metric, design) the control values (planning §1.3)
solve(...)                     planning §3.4, §2.2
```

**`needs`, in words.** One value per kept unit, **in any order** (the unit sorts; sorted input saves nothing that matters), plus its arm. No moments. **A `Summary` can never serve it**: it holds sums (`docs/api.md` says so, and `reading._check_summed` refuses). **A warehouse could**, exactly, without sending units: `SELECT arm, value, count(*) GROUP BY arm, value` holds all of §1's table, serves every level, and parts of an experiment add up; it is small when the outcome is recorded coarsely and as large as the rows when it is continuous. A few percentiles computed in the warehouse do not serve, because selection sets the level, and hence the ranks, after the read. Proposed: rows first, the table of counts later if transfer hurts; no core type needs to change for it.

| Piece | Holds | Lines (estimate) |
|---|---|---|
| `tail`, `ranks` | §3.2 with `bdtr`, `bdtrc`; a seed and one or two steps | 35 |
| `Arm`: point, facts, width | §3.1, §3.3, §3.4 | 75 |
| `cells`, `cut`, p-value | §4.1, §4.3 as twice a tail, §6 | 85 |
| `check`, `needs` | §7 | 35 |
| `solve`, `baseline` | planning §3.4 | 200 (planning's estimate) |

About **230 lines** without sizing. The proof script's rules for the same parts are 424 lines with their exact-arithmetic and "plain float" switches. Today: `estimation/quantile.py` 930, about 115 of `_certified.py` used for it, and refusals named in 21 files.

**Drop the certified logarithms.** `docs/development/core.md` settles "`quantile` needs exact bounds on a logarithm" as a function in `numerics.py`. It is no longer needed: with SciPy's tails no saved rank, tie, selection or verdict changes (§11). Done: that row is gone, and §11 here is the evidence.

**What the core lacks, by name**

1. `cells.REASONS` has no words for this unit's three refusals. Proposed: `too_few_for_quantile` ("too few units to bound this quantile at this level"), `nonpositive_quantile` ("the quantile, or the lower end of its bounds, is zero or below"), and today's `zero_variance` for no spread. The first two must stay **out of** `NEVER_SELECTED`: a family then refuses for an incomplete member, as today. `unreliable_lift` speaks of "an arm's mean"; say "an arm's value".
2. **`Cell.reason` cannot carry them**: it is for reasons that counts alone settle for every cut, and `too_few_for_quantile` depends on `test.level`. It must come from `cut`.
3. **`plan._cut_again` gives a withheld row a p-value.** It copies the first cut's `p_value` onto whatever the second cut returns. When the guard withholds a selected quantile at `f`, the row reads `reason="unreliable_lift"`, `selected=None` and `p_value=0.001` (I ran `settle` on such a cell). Copy it only onto a row with an effect. No other unit's second cut can lose its effect, so only this one shows it.
4. `Metric` takes `prior` for a mean, and `metrics.KINDS["quantile"]` has no such option; `docs/api.md` allows `name, role, better, missing` only. Today a prior on a quantile works on five ways in. It costs nothing: `bayes.add` reads the row's own point and error. **Needs a ruling**: add the option, or list the loss.
5. `_units.FUNCTIONS["solve"]` is `None`; `planning.Baseline` has no place for a pilot's values (planning §14, points 1 and 2).

Present and sufficient: `Reading.values(metric, None)`, `Units.arm`, `numerics.lift_interval` and `near_flat` with infinite degrees of freedom, `Row.extra`, `Cell.notes`, `reading._check_summed`, `spec._check_clusters`. `Units.arm` holds labels as objects; comparing them once per arm is this unit's only pass over all rows besides the sort.

**The row.** `method="order_statistic"`, `scale="lift"`, `df=None`, `diff=None`; `control` and `treatment` are the arms' quantiles (**new**: null today; needs a ruling, and I recommend it); `extra={"widened": R}`, null when classical, since it changes with the cut and a `Note` may not.

**Differences from today to list**

- An arm that is too small, not positive or without spread costs its own rows, not the run (defects 14, 15); `docs/api.md` rules that thin data never raises. As a member of a family without segments it still refuses the call, like any member with no p-value.
- p-values are exact, up to 9e-14 lower, and a tie with the level is selected (defect 13).
- `unresolvable` ratios become `not_representable`, for that row.
- One refusal, one code: `unsupported` with `field` naming the option, on every way in (defects 2 to 5, 9).
- A withheld row keeps its counts (16). The prose of `note` becomes a number.

**Not carried:** quantiles with `days=` (definitions only today; the API's quantile has no such option), and `quantile_p_value` as a second name of the p-value.

## 15. Today's known-truth checks (read, not run)

| Check | What it knows independently |
|---|---|
| `tora:40-45` | the bracket against ranks from R's `qbinom`, a separate implementation |
| `tq:196`, `tq:219`, `tq:242` | ranks at an exact tail equality, at large asymmetric sizes, and against sums of factorials |
| `tq:842-889` | p of a complete separation equals `2^(1-n)`; the 1e-300 floor |
| `tq:523`, `tq:573` | a known shift is recovered, also on a large offset |
| `tq:811`, `tq:862`, `tq:1040`, `tq:1085`, `tq:1105`, `tq:1128` | interval and p agree; exclusion never flips back as the level grows; widths never shrink as it falls |
| `trec:55-57` (slow, parameter recovery); `trec:37-39` smoke | one arm's 95 % interval covers a log-normal's true 0.9 quantile 93 to 97 % of the time at n = 2,000 |
| `trec:87-97` | 0.99 at n = 100 always refuses: clamped to the largest value it covered about half the time |
| `trec:190`, `trec:216`, `trec:253`, `trec:315` (slow); `trec:306` smoke | coverage on rounded, count, partly unrounded and price-ending data, at most four standard errors below nominal |
| `trec:364` (slow); `trec:350` smoke | **two arms from one rounded population are told apart at most 5 % of the time**, within four standard errors; without the allowance it was about 6 % |
| `trec:378` (slow) | the tie rule widens a typical interval by at most 2 % at n = 5,000 |
| `tpow:98`, `tpow:120` (slow); `tpow:140` smoke | the planned power against the share of simulated experiments that detect |
| `tcore:5735` | planning and readout give the same error at the pilot's own size |

Nothing today checks the two-arm error rate on continuous data, for extreme quantiles, or for arms of unequal size. The new unit should: simulate both arms from one log-normal at n just above `n_min`, at 0.5 and 0.99, and with 1:9 arms.
