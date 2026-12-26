# Fixed caps and floors: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) does with a mean metric whose values are limited, `MetricSpec(winsorization={"upper_value": u, "lower_value": l})`; in the new package `incr.mean(column, cap=u, floor=l)`. A cap taken as a percentile of the analysed table is retired: §7 says what that loses. A limit changes one column before anything is estimated and has no estimator of its own, so this note is short.

**File keys**, under `increment/`: `mod` semantics/models.py · `ms` _metric_specs.py · `fm` _frame_moments.py · `fs` _frame_sequential.py · `bld` query/builders.py · `eng` estimation/engine.py · `enc` estimation/encouragement.py · `arm` estimation/armstats.py · `res` estimation/results.py · `ref` _evidence_refusals.py · `src` sources.py · `sbm` _switchback_metric_admission.py. "Ran" names a saved call of `pilot/cases/winsor_old.json.xz`.

**Notation.** `y` a unit's value of the metric; `l`, `u` the floor and the cap, minus or plus infinity when not given.

**Where the documents and the code disagree**

| Document | Code | Evidence |
|---|---|---|
| "Results expose each arm's resolved cap and capped count" (`docs/guides/metric-types.md`, Winsorization) | Not on rows with several covariates or a category, not on looks, not on a row that has no estimate | ran: `path.mixed_cuped_with_caps`, `path.fixed_cap_sequential`, `missing.fixed_cap_no_relative` |
| "Multiplicity roles are unaffected" (same page) | A secondary with a percentile cap fails the whole run, `family.evidence.incomplete` | ran: `option.level_split` |

**Behaviour that looks like a defect**

1. Moments saved under a sequential plan with a cap of 20 reopen under a cap of 25, or none, and show the cap-20 estimate without a word (`directed.sequential_replay_other_cap`). Moments of a single analysis refuse the same mismatch (`src:1257-1341`), and so does a look continued from a saved snapshot (`directed.sequential_cap_continuation`).
2. Rows of looks, and of several covariates, have null counts and a null cap.
3. A cap that leaves no variation fails the row, and the counts that would explain it are lost with it.
4. `True` and `"20"` are accepted as a cap (read as 1 and 20).

## 1. The declaration

| Rule | Where |
|---|---|
| At least one of the two limits; each a finite number of any sign, 0 included | `mod:1462-1497` |
| `l < u` strictly | `mod:1505-1513` |
| `type="mean"` only | `ms:221-225` |
| In warehouse definitions, any aggregation of a mean metric; the limit is on the unit's total | `bld:1168-1223` |

## 2. What is computed

For each unit, in this order:

1. **The unit's value.** One row per unit: the column. Rows per unit and day, or events: the sum over the metric's window (`days=`), so the limit is on the whole total and never on a day's value.
2. **Missing values.** `zero` makes a missing `y` 0; `skip` leaves the unit out; `error` refuses the call. So with `l > 0` a zero that stands for "no value" is raised to `l`, and counted (`fm:932-933`, `fm:995-1003`).
3. **The limit.** `y' = min(max(y, l), u)` (`fm:694`, `bld:1204`, `fs:408-418`).
4. **The counts**, per arm (per arm and segment with a breakout): `raised = #{y < l}`, `cut = #{y > u}`, `units = #{y}`. Both strict: a value equal to a limit is not counted (`fm:685-692`, `bld:1207-1212`; ran: `directed.cap_on_a_data_value`).

Everything after that is the estimator of the call with `y'` in place of `y`. The estimand is the effect on the mean of `y'`: `E[y'|t]/E[y'|c] - 1` and the difference. It is not the effect on the mean of `y`, and an effect that lies above the cap is not in it. The limits are constants, so the usual standard errors hold with nothing added.

## 3. With other options

| Option | Rule |
|---|---|
| a covariate, one or several, a category | The covariate is **not** limited; its fill for missing values is the mean of its own unlimited values. The slope is of `y'` on `x`, so a pre-period version of the same column correlates less with `y'` than a limited one would; limit it by hand if you want that. Ran: `path.mixed_cuped_with_caps` |
| clusters | Each unit is limited, then summed over its cluster. Counts are of units |
| segments | The same limits in every segment; counts per segment |
| a window (`days=`) | On the total over the window |
| rows by day (daily, as-of, cohort) | Refused for every limit (`ref:132-152`). The refusal is not a statistical one for a fixed limit: a unit's total so far can be limited like any other value. It was never built |
| looks | Each unit is limited as it arrives, so what is accumulated is an ordinary variable with a fixed law. A saved look keeps `y'`: a later change of `y` above the cap is not seen, one below it, or another limit, is refused as a rewritten past (`fs:398-418`; ran: `directed.sequential_cap_continuation`) |
| an encouragement | `y'` in the effect of assignment and on takers; uptake is untouched (`enc:1465`, `enc:1548`, `enc:1603`; ran: `directed.encouragement_with_cap`) |
| observational adjustment | The outcome model and the weighted means use `y'`; counts are of all units with a value, also those the overlap rule trims (read, not run) |
| a prior, roles, margins, sides | Nothing added. A margin is on the limited mean |
| moments saved and added | Counts add; the limits have to be equal (`src:1308-1331`) |
| a trigger | The triggered units are limited and counted |
| sizing | The user's mean and variance have to be those of `y'`; today's solvers do not check (`combo.other_surfaces`) |

## 4. What a row shows

`winsor_lower_bound`, `winsor_upper_bound`: `l` and `u`. `winsor_{control,treatment}_n`: units. `winsor_{control,treatment}_n_{lower,upper}`: raised and cut (`eng:634-672`). The row object has the four shares, count over units (`res:2359-2381`). All null for a metric without limits. No advisory or warning concerns the counts, however many values were moved or however different the arms are; the guide's sentence is "A difference in cap rates may signal a treatment-driven change in the tail; it is diagnostic, not an adjustment."

## 5. When a number is missing

No rule of its own; the estimator's rules read `y'`, which makes three of them likelier (ran: `missing.fixed_cap_no_relative`):

| Input | Row |
|---|---|
| `u <= 0`, or `u` at or below every value, or `l` at or above every value | no variation: no estimate |
| a limited control mean at or below 0 | no lift; the difference stands |
| two units per arm | no lift, too noisy; the difference stands |

## 6. Refusals

| Condition | Today | Protects | |
|---|---|---|---|
| a limit that is not finite | `definition.winsorization.finite` | input | ran |
| `l >= u` | `definition.winsorization.lower_value_below` | input | ran |
| no limit in the declaration | `definition.winsorization.least_one_bound` | input; no counterpart: `cap=None` is no cap | ran |
| a limit on a ratio, conversion, retention or quantile | `frame.metric.winsorization_applies_type` | meaning: limit the column first, or nothing to limit | ran |
| rows by day | `evidence.operation_unavailable` | unfinished | ran |
| a switchback | `source.frame.switchback.metric` (`sbm:254-258`) | unfinished | ran |
| a comparison of the user's own; sitewide impact; metric trends | `comparison.metric_unsupported`; `facade.analysis.sitewide_winsorized_metric`; `report.metric.unsupported` | meaning (sitewide totals cannot be limited by unit); else unfinished | ran |
| saved moments with other limits, or impossible counts | `moments.winsorization.metadata_{missing,conflict,shape}`, `estimation.armstats.arm_stats.winsorization_cap_counts` (`arm:1078-1092`) | input | ran |

The declaration's refusals come before the data is looked at.

**Numerical care.** The comparison with a limit is of floats: a whole number above 2^53 is rounded first. The limit is applied before squares are formed, so a value of 1e300 under a cap is harmless.

## 7. Percentile caps: retired

**Today.** `{"upper_percentile": q}` limits every unit at the type-7 `q` quantile of all arms' values pooled, zeros included, and allows for that cutoff being estimated: a kernel bootstrap-t of 1,999 draws, or an analytic interval from 20,000 units with 100 expected above the cutoff; a rank method on request. All three are "experimental": a confidence set is shown, `stat_sig` is null, and no role, side, covariate, cluster, segment, prior or look is served.

**The calls that hold them.** Whole calls: `route.*`, `state.*`, `direct.*`, `option.percentile_*`, `option.seed_and_stream`, `option.support`, `option.inference_literals`, `option.alpha`, `missing.*` but `fixed_cap_no_relative`, `refuse.percentile_*`, `refuse.columns_and_domains`, `edge.percentile_numeric`, `edge.cutoff_interpolation`, `path.percentile_*`, three `guide.*` and the `directed.*` on roots, routes and ranks. The others have a percentile case beside a fixed one.

**The route.** Take the cap from earlier data and pass the number: `cap=float(before["revenue"].quantile(0.99, "linear"))`. It is then fixed, and everything of §3 is open to it, a finding included.

On the guide's example (400 units, `guide.metric_types_yaml_percentile`), with `pre_revenue` as the earlier data:

| | cap | cut (control, treatment) | lift | 95% interval |
|---|---|---|---|---|
| today, `upper_percentile=0.99` | 68.17 | 2, 2 | 0.3311 | 0.0975 to 0.6268 |
| `cap=` today's own cutoff | 68.17 | 2, 2 | 0.3311 | 0.0935 to 0.6203 |
| the route: 0.99 quantile of `pre_revenue` | 47.76 | 4, 8 | 0.3231 | 0.1090 to 0.5786 |

The point moves by 0.008, under a tenth of its standard error, because the cap is another number. The interval at today's cutoff differs by the bootstrap; the route's is narrower because its cap is lower.

**What a user loses.** A cap without earlier data, that adapts to the table, with an interval that allows for it. Passing the quantile of the analysed table as `cap=` gives the same point and an interval that takes the cutoff as given. In one simulated design (lognormal, 1,000 units per arm, lift 10%) that interval covered 95.3% at the 0.99 quantile and 95.5% at the 0.9 one, against a nominal 95% (`/Users/kylejcaron/.local/share/increment-rebuild/core/reports/caps.md`); that is no proof for other designs, and looks need a cap fixed beforehand in any case.

## 8. What the core has to save

A look is continued from the result of the look before, which carries the whole declaration, limits included; a limit given beside `previous=` is refused. That closes defect 1. A summary keeps its metrics' limits and serves no metric with others.
