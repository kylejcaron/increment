# Comparisons by segment: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when an arm comparison is read once per value of a segment column, and how it corrects for reading many segments; written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/segments_old.json.xz` from raw inputs with a script that follows this note (`pilot/evidence/segments/method/recompute.py` with `notebased.py` and `units.py`; report `pilot/evidence/segments/reports/method.md`). "Ran" means today's package was run and its result is saved; "read" means the code was read. Shared rules are in `docs/development/methods/plain.md`, cited as "plain §n"; uptake rules in `docs/development/methods/encouragement.md`, cited as "encouragement §n".

**File keys.** Under `increment/`: `be` breakout/estimates.py · `brk` readouts/_breakout.py · `nbr` _breakout_readouts.py · `fam` estimation/family.py · `mult` estimation/multiplicity.py · `msc` readouts/_multiplicity_scope.py · `plan` plan.py · `mod` semantics/models.py · `fv` _frame_validation.py · `fr` frame.py · `eng` estimation/engine.py · `res` estimation/results.py · `route` estimation/conversion_route.py · `run` readouts/_run.py · `swf` _source_workflows.py · `sqs` sequential_source.py · `nat` query/native_source.py · `bnd` _binding.py · `exk` kernel/experiment.py · `exp` _exploratory.py · `rty` estimation/readout_types.py. Under `docs/`: `dfi` reference/family-inference.md · `dcap` reference/capabilities-by-entry-point.md. Under `tests/`: `thet` breakout/test_heterogeneity.py · `tfam` estimation/test_exploratory_family.py · `tone` estimation/test_fcr_one_sided.py · `tasy` estimation/test_asymptotic_e_value_calibration.py · `tabs` breakout/test_estimates.py.

**Where the line is drawn.** In scope: the segment label, which units form a segment, the gate that decides whether a segment can be estimated, the level and the family of the segments, the second cut of selected rows, the rows of segments without an estimate, their order, the allocation of a registered plan with predeclared segments, and the two summary tables. A segment's estimate **is** the plain comparison on that segment's units (plain §3, §4), called unchanged. Belonging to other units and stated only as far as segments change them: the finite-sample conversion test (`conversion-exact`), adjustment by several covariates and CUPED on a ratio (`cuped`), the posterior columns (`bayes`), the three encouragement rows (encouragement §2), the confidence sequences and the state of a registered plan (`sequential`), triggers and event windows in the warehouse (`warehouse_defs`), per-day rows (`days`), comparing segments with each other (`heterogeneity`). Not carried over: `run_breakout`, the function on tables of moments (`be:4639-4801`), which applies §3 to §6 to rows the caller supplies (`directed.estimator_function`).

**Notation.** A *cell* is one (metric, segment, treatment arm, method). `alpha` the plan's level, `q` the false discovery level. `down(x)` is the largest float not above the exact value `x`, computed in fractions of the stored floats (plain §12.4). The *decision method* of a metric is the one its verdict would use; the others are *sensitivity* methods. `F(v)` is the exact rational value of a float.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| A one-row-per-unit frame cannot combine several covariates with segments, because "a unit-summary frame has no breakout dimension" (`dcap:10069-10083`) | It runs and returns rows | ran: `method.cuped_multicovariate` |
| Segments of a retention metric under an encouragement design raise `breakout.retention.encouragement` (`dcap:5112`, `dcap:5154`, `dcap:5198`) | The design refuses a retention metric earlier, when binding: `readout.encouragement.retention` | ran: `panel.retention` (`bounded_encouragement`) |
| A cell that cannot be estimated is left out, counted as a non-rejection, or raises `family.evidence.incomplete` (`dfi:281-295`) | Two further outcomes: an uncoded `AssertionError`, and `readout.serialization.identity_mismatch` without any family (defects 1, 2) | ran: `directed.cuped_lost_arms` |
| Boolean labels are `true` and `false` on both frame routes, "so summary and panel sources label the same units identically" (`dcap:11541-11549`) | True of a Boolean column. A pandas `object` column of Booleans gives `True` and `False` (defect 8) | ran: `directed.segment_labels` |
| `family_size` counts "every eligible treatment-arm/segment pair" (`dfi:286-288`) | The count decides the level, but under Bonferroni no row shows it: `family_size` is null (`be:4296-4297`) | ran: every `*.bonferroni` call |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on today's package). 1 to 14 were found while proving this note; 15 to 24 are the reference lane's.

1. **One arm with one unit can refuse the whole view.** With CUPED as the decision method and an arm of one unit in one segment, `"bh"` refuses every segment with `family.evidence.incomplete`; without CUPED the cell is left out (`few_units`). The estimator reads the arm the gate had dropped (`be:3096-3119`, `be:3770-3818`). When an unadjusted sensitivity method is requested as well, `"bonferroni"` and `"none"` refuse too, with `readout.serialization.identity_mismatch`: the unadjusted cell inherits a failure that names the CUPED method (`be:3586-3601`, `rty:573`) (`directed.cuped_lost_arms`: `one_unit_arms`, `one_unit_beside_a_live_arm`).
2. **A treatment mean at or below zero crashes a CUPED decision under `"bh"`**: uncoded `AssertionError`, "decision evidence and failures must not overlap" (`negative_treatment_mean`, `no_conversions`). Under the other corrections the row is shown with an additive difference and `n_treat` null, where the unadjusted method shows `nonpositive_mean`.
3. **One arm of one unit takes every arm of the CUPED method with it** in that segment, the healthy ones included (`one_unit_beside_a_live_arm`).
4. **A sensitivity row can vanish.** When the lift of a sensitivity method cannot be formed and the decision method's can, there is no row at all, not an unavailable one (`constant_in_us`).
5. **A covariate that is constant within one segment refuses the whole `"bh"` view**; a covariate refused for missing values, or one that several-covariate adjustment refuses, costs only its cell (`directed.covariate_fails_in_one_segment`). The list of §4.2 has the second kind of code and not the first; an exact test that cannot represent its tail is not on it either (`correction.alpha_tiny`).
6. **Segments lose what the overall row keeps.** For a mean at or below zero the overall row still shows the additive difference, the arm means and the counts (plain §6.1); a segment's row has none of them (`unavailable.nonpositive_mean`).
7. **The row order of a windowed panel changes from run to run** with two or more treatment arms: the arms come from an unordered group-by (`directed.arm_order`, `panel_windowed_sorted`, recorded sorted).
8. **The label of a segment depends on the dataframe library** (§1.2). A registered plan with levels `true` and `false` on a pandas `object` column finds no unit and shows four empty cells without a word (`state.labels`).
9. **Labels can merge.** A value that is the text `__null__` joins the missing ones; `1` and `"1"` in one pandas column are one segment (`dimension.labels`, `directed.segment_labels`).
10. **A retention metric on definitions without a certified cutoff returns an empty result**, with no refusal and no warning: no unit's window has ended (`path.capability_cells`, `summaries.quantile_and_retention`; with a cutoff: `directed.retention_warehouse`).
11. **The rows of one cell do not lead with the decision method** when it adjusts for several covariates: the unadjusted sensitivity row comes first (§4.7).
12. **A registered plan splits a primary's level over primaries and arms, a fixed one does not** (§2.4 against §4.1), so the same segments are read at different levels.
13. **A sensitivity row gets the Bonferroni level but is no member of the family**: its interval is as wide as the decision row's, its status says `exploratory_unadjusted` (every `*.bonferroni` call with a sensitivity method).
14. **Units in a level that was not declared are dropped silently** by a registered plan (`state.labels`).
15. Text where a list belongs is read letter by letter: `breakouts="country"` is refused for the letter `n`, `run(metrics="revenue")` for a repeated metric `e` (`refuse.*`).
16. Uncoded `AttributeError`: `breakouts=[1]`, a method or a view given as text, a prior given as a number. An unknown keyword of `run` is a `TypeError`.
17. Uncoded errors of the dataframe library: a decimal outcome from polars (`edge.decimals`), a segment column of lists (`directed.segment_labels`). (A column of lists: run by hand on polars; no saved call holds it.)
18. Outcomes near 1e-300 give `zero_variance` in every segment although they vary; near 1e154 one segment refuses the whole run (`edge.near_overflow`).
19. Under encouragement one unusable cell refuses the whole run: an arm with one unit, a covariate constant within one segment (`encouragement.missing_arms`, `directed.covariate_fails_encouragement`).
20. Registered rows are never flagged `low_reliability`, whatever their counts, and `p_value()` on them raises instead of returning null (`state.*`).
21. The order of rows depends on the correction (§4.7).
22. A segment view of an experiment without segments refuses, although the planning code says it returns no rows (`nbr:386-393`).
23. An input with the control arm alone gives an empty result, neither a refusal nor unavailable rows (`unavailable.single_arm_everywhere`); a text column of numbers is accepted as an outcome.
24. The refusal for a segment that changes within a unit names different units from run to run.

## 1. The data

### 1.1 Ways in

| Way in | Segments are | Cite |
|---|---|---|
| dataframe, one row per unit | the columns named in `breakouts=`; the segment is the unit's value | `fr:1279-1346`, `fv:1890-1932` |
| dataframe, one row per unit and day | the same; the value must be the same on every row of a unit, compared as labels | `fv:2112-2131` |
| definitions | properties of the experiment's `breakouts`: `static` (the value on the source, one per unit) or `pre_exposure` (the latest non-null value at a time strictly before the first exposure, else missing); `as_of: event_time` refuses | `nat:2284-2300` |
| published artifact | the properties stored with it, if it was published with the breakout extension | `swf:79-113` |
| saved moments, switchback schedules | none: refused (§7.2) | |

A segment is one value of **one** column. There is no crossing of columns. `View.breakout(())` reads every declared column in the order declared; naming properties reads those, in the order named. Rows of the columns are put one after another, and each column is a separate problem with its own families (`nbr:328-350`; `dimension.*`).

`run(metrics=...)` or the view's own `metrics` narrow the metrics, and with them the family (`dimension.run_metrics_option`). Definitions only: `exploratory_metrics=` adds saved metrics that the plan does not name. They are run as a **separate** pass over the same segments, two-sided at `alpha`, their rows appended after the plan's, **with a family of their own** (`nbr:546-605`; `warehouse.exploratory_metrics`).

With a trigger declared, the view of the triggered population is a further separate pass: only units with a trigger at or after exposure, each window from the first trigger on. The segment is still the one at assignment (`dcap:10320-10330`; `triggered.definitions`).

### 1.2 The label

`dimension_value` is text (`fv:1925-1932`):

| Value | Label |
|---|---|
| null, NaN, NaT | `__null__`: a segment like any other |
| a column stored as Boolean | `true`, `false` |
| anything else | the dataframe library's cast to text |

The cast is not uniform (`directed.segment_labels`, `dimension.labels`):

| Column | polars | pandas | pyarrow |
|---|---|---|---|
| floats `1.0`, `2.5` | `1.0`, `2.5` | `1.0`, `2.5` | `1`, `2.5` |
| timestamps | `… 03:00:00.000000` | `… 03:00:00` | `… 03:00:00.000000` |
| Booleans stored as `object` | not possible | `True`, `False` | not possible |

Categories without a unit make no segment. Segments are the distinct labels among the units read, **sorted as text**: `"10"` before `"2"`, capitals before small letters (`be:4867`, `brk:148`). An unknown level therefore never appears, except under a registered plan (§2.4).

### 1.3 Which units and values count

Every unit of the reading belongs to exactly one segment per column; plain §1.3 decides which units and values count, **before** the split:

| `missing` of the metric | In a segment |
|---|---|
| `error`, `zero` | as plain §1.3; `n` counts all units of the arm in the segment |
| `skip` | the unit leaves this metric only. An arm that has units in the segment but no value there stays as an arm with `n = 0` (`fr:1439-1490`), which gives a reason of its own (§3.1). This holds for one-row-per-unit frames; a panel fills absent days with 0 |

A metric with a window, and a retention metric, keep only units whose window has ended (unit `days`); an arm that loses all units this way is absent, not `n = 0`. A covariate with `missing="impute"` gets the mean over **all** units of the reading, not of the segment (ran: `directed.covariate_fails_in_one_segment`, `missing_us`).

### 1.4 What is passed on

Per metric, segment and arm: the centred moments of plain §1.4 computed over that segment's units alone, with a covariate's moments beside them. Nothing is pooled over segments: the CUPED slope is one per segment, over all arms of the segment (`thet:889-960`). For several covariates the model is fitted on the segment's units.

## 2. The variants

| Variant | Correction | Asked for by |
|---|---|---|
| randomized, fixed horizon | `"bh"` at `q` (default); `"bonferroni"`; `"none"` | the plan's `view_multiplicity`, `MultiplicitySpec(correction, q)`; without one, `"bh"` at the plan's `q`, which defaults to 0.10 |
| encouragement | none, always | |
| registered (sequential) plan | exact conversions: e-BH (default), Bonferroni, none. Asymptotic means: Bonferroni (default), none | the same setting |
| observational | refused | |

(`plan:341-415`, `mod:2638-2664`.) `q` belongs to `"bh"` alone, is above 0 and below 1, and defaults to 0.10 inside `MultiplicitySpec` whatever the plan's `q` is.

### 2.1 Randomized, fixed horizon

For each segment, metric and treatment arm: gate (§3), level (§4.1), the plain estimate of each requested method (plain §3, §4), then the family (§4.2 to §4.4). Assumptions the documents state: arm counts carry no outcome information under randomization, so leaving cells out by count keeps the error statement; BH needs independent or positively dependent p-values over metrics, arms and segments, which is not checked (`dfi:66-70`, `dfi:284-287`).

### 2.2 Which methods, in which lanes

`Method` list of a metric: decision first, then sensitivity, as configured. In each segment they are estimated in groups (`be:3096-3119`, `be:3739-3767`):

| Group | Input |
|---|---|
| all methods that do not adjust for several covariates; with one-covariate CUPED among them each method is alone | the arms the gate left (§3.2); **CUPED instead reads every arm present in the segment** |
| the several-covariate methods | the arms the gate left, with their units |

A conversion or retention metric without a prior that mixes one-covariate CUPED with other methods uses this order instead: unadjusted, several covariates, one-covariate CUPED (`be:3105-3119`); the exemption of §3.1 then does not cover the CUPED cells, which pass the gate again on their own (§3.3).

### 2.3 Encouragement

For each metric in order, for each segment in order (`brk:119-299`): the three effects of encouragement §2 on the segment's units **that have a value of the metric**, all two-sided at `alpha` whatever the plan's side or margins, never corrected.

- Uptake is estimated from the metric's own units and its row carries the metric's name; it appears once per scale for a metric, however many methods are asked for.
- No control arm: the segment is left out with the warning `readouts.breakout.segment_no_control_arm`. An arm with `n = 0` (or a control with it, which then takes all arms): its rows for all effects and methods come after all other rows, `missing_metric_observations`, with the counts shown (`brk:155-185`, `brk:274-299`).
- An arm with one unit refuses the run: `estimation.armstats.arm_stats.least_compute_metric`. There is no gate as in §3.
- A covariate refused for missing values gives failed `itt` and `late` rows, code `frame.validation.metric_covariate_column`, and no uptake row from that method (`brk:188-227`).

### 2.4 A registered plan with predeclared segments

`InferenceSpec(kind, segments={column: (levels...)})` names one column and its levels before any outcome (`sqs:434-545`). There is one cell per metric, arm and declared level, **whether or not a unit is there**; rows are ordered by metric, arm, level. Units in other levels are ignored. The level of a cell is fixed at registration. With `M` metrics, `A` treatment arms, `L` levels and `c_m` the metric's own level (a primary's plan level, divided over primaries by plain §4.3, **and by `A`**; `alpha` for the others):

| Kind, correction | Level of one cell | Family |
|---|---|---|
| exact, BH | `min(c_m, q/(M·A·L))` | yes: e-BH |
| exact, Bonferroni | `c_m / L` | no |
| asymptotic, Bonferroni | `min(c_m, q/M) / L` (one treatment arm only) | yes: each cell on its own |
| either, none | `c_m` | no |

All in exact fractions (`sqs:393-431`, `sqs:523-545`). `q` is the view's under `"bh"`, else the plan's (`sqs:360-390`).

**e-BH** over all `m = M·A·L` cells, empty ones included with log evidence `-inf`: `k` is the largest number such that the `k`-th largest log evidence is at least `-ln(q·k/m)`; cells at or above that cut are selected (`fam:194-230`, `fam:480-597`). Each selected cell's set is computed again at `min(q·R/m, alpha)`, `R` the number selected. `family_threshold` is `q·R/m`. The evidence of a conversion cell with uniform priors: `ln B(1+s_c, 1+f_c) + ln B(1+s_t, 1+f_t)` minus the largest log-likelihood under equal rates, `s·ln(s/n) + f·ln(f/n)` pooled, 0 for an empty term (unit `sequential`).

**Asymptotic Bonferroni**: a cell is a discovery when its own sequence rejects at its own level (`fam:369-442`). Nothing is computed again.

Rows show the counts of the look at which a metric was frozen. `low_reliability` is always false. `p_value()` refuses `sequential.route.unsupported`.

### 2.5 Failures inside one method

| Failure | Costs | Row |
|---|---|---|
| the lift of one arm cannot be formed (plain §6.1): zero variance, unusable standard error, nonpositive mean | that arm's cell | §6.2 |
| the CUPED estimator refuses its input: constant covariate, an arm with one unit | **every** arm of that method in the segment | `estimation_failed` with the code |
| the covariate column is refused for missing values | every arm of that method in the segment | `estimation_failed` |
| the exact test cannot represent its tail | that arm's cell | `estimation_failed` |
| any other refusal, such as sums that overflow | the run | |

(`be:3459-3540`, `be:3625-3737`, `be:3770-3818`.) Other methods and segments are untouched, except as defects 1, 2 and 5 say.

### 2.6 Summary tables (warehouse and artifact only)

`workflows.breakout_summaries(experiment, reader, metrics=None)` returns `{key: {"group_summary", "daily_group_summary"}}`, key `metric:property:source`, with `:assigned` or `:triggered` appended when a trigger is declared, and a column `analysis_population` then (`swf:241-323`). `factor_summaries(experiment, reader)` returns one table per key for the experiment's `factors` and takes no metric selection (`swf:326-370`).

- `group_summary`: one row per segment and arm with the moments of §1.4.
- `daily_group_summary`: per calendar day from the first exposure of the experiment to its declared `observation_end`: every unit exposed on or before that day, with that day's value, 0 without an event. A retention metric's daily table is empty. The rule belongs to `days`.
- Nothing declared, or `metrics=[]`: `{}`.

## 3. The gate

### 3.1 One arm, before any contrast

First match wins (`be:2337-2393`):

| Test on the arm's data in the segment | Reason |
|---|---|
| `n = 0` | `missing_metric_observations` |
| the metric is *exempt* | passes |
| `n < 2` | `few_units` |
| `mean <= 0`, unless the metric has an absolute margin | `nonpositive_mean` |
| ratio with denominator mean `<= 0` | `nonpositive_mean` |

*Exempt* (`be:2278-2315`): a conversion or retention metric under a fixed horizon with at least one method that is not one-covariate CUPED, and with no prior unless that method's `conversion_inference` is `"auto"`. The exact test needs no variance, so one unit per arm and zero events are allowed.

The mean is the arm's `fsum(y)/n` of plain §1.4. The threshold is exactly 0 and 2 (`threshold.*`, `directed.small_arm_boundaries`).

### 3.2 One treatment cell

`all_pairs` is every (metric, treatment arm) seen in any segment. For each, in each segment (`be:3259-3339`, `be:4067-4088`), first match wins:

| Situation | Reason |
|---|---|
| the arm has no units here, control usable | `no_treatment_arm` |
| the arm has no units here, control absent or dropped | `no_control_arm` |
| the arm was dropped for `few_units` | `few_units` |
| the arm was dropped for another reason, control absent or `few_units` | `no_control_arm` |
| the arm was dropped for another reason | that reason |
| the arm is fine, control absent or `few_units` | `no_control_arm` |
| the arm is fine, control dropped for another reason | the control's reason |

*Count reasons* are `few_units`, `no_control_arm`, `no_treatment_arm` (`mult:22`). They follow from arm sizes alone. The other reasons depend on outcomes. Ran with two and three arms: `threshold.few_units_three_arms`, `unavailable.missing_arms_three_arms`.

### 3.3 The second gate for one-covariate CUPED

Two cases pass their CUPED method through §3.1 and §3.2 once more, without the exemption, and only for that method's cells (`be:3919-3945`):

- a conversion or retention metric mixed as in §2.2;
- a ratio with an absolute margin; there the positive-mean test applies to numerator and denominator although the first gate skipped the numerator.

## 4. From estimate to row

### 4.1 The level

Each metric keeps the side and the null (`null_lift`, `null_abs`) the plan gives it, primaries, guardrails and secondaries alike; its **role is dropped**: every segment row says `exploratory`, and the level is the plan's `alpha` whole, not divided over primaries or arms (`brk:756-788`). An additional exploratory metric is two-sided with no margin.

| Correction | First cut of a cell |
|---|---|
| `"none"`, `"bh"` | `alpha` |
| `"bonferroni"` | `down(alpha / max(k, 1))` |

`k` is counted **per metric**, over segments and treatment arms: cells whose arm has units (or an `n = 0` entry) in the segment and whose reason under the decision method is not a count reason; for a CUPED decision of §3.3 the second gate decides (`be:3376-3410`, `be:4874-4895`). It is known before any outcome is estimated, except that a mean at or below zero counts. Sensitivity methods get the same level. Two metrics can therefore have different levels in one view (`correction.bonferroni_two_metrics_unequal_cells`).

A one-sided test uses its level as plain §4.1 does. Whether a conversion uses the delta method or the exact test follows the level it is cut at (plain §12.5), so the same counts can switch test when the number of segments grows (`directed.dense_conversions`).

### 4.2 Selection under `"bh"`

**One family per segment column and population** over all metrics of the pass, segments and arms (`be:4258-4305`, `fam:599-646`). Members: every decision cell whose reason is not a count reason. Sensitivity methods are never members. `m` is the number of members.

| Member | Enters as |
|---|---|
| has an estimate | its p-value at the first cut, under its own side and null |
| failed, and the code is an outcome code | cannot be selected, still counts in `m` |
| failed with any other code | the whole view refuses: `family.evidence.incomplete`, context `failed` lists the cells |

Outcome codes (`mult:28-55`): `estimation.engine.lift_guard`; `breakout.nonpositive_mean`, `.zero_variance`, `.extreme_ratio`; `readout.cell.missing_metric_observations`; `frame.validation.metric_covariate_column`, `.metric_covariate_impute_all_null`; and for several covariates `estimation.cuped_linear.` with `level_support`, `rank_deficiency`, `leverage`, `residual_df`, `nonpositive_component`, `nonfinite_projection`, `missing_refused`, `support_region`.

Step up (plain §12.4): `k` is the largest number with `p_(k) <= down(k·q/m)`; the cut is `down(k·q/m)` and every p-value at or below it is selected. No member at all: nothing happens and no family is recorded.

A conversion that is a member reports its exact p-value when the delta one lies below the smallest level at which its counts are dense (plain §12.5; `directed.dense_conversions`), because the family compares it at levels far below `alpha`.

### 4.3 The second cut

Selected cells are cut again (`be:4388-4490`):

1. `level = min(cut, alpha)`.
2. A one-sided test asks for `down(level/2)` two-sided and then opens its far end (plain §4.4). An exact conversion is instead asked for its own one-sided set at the whole `level` (`route:107-112`).
3. The row keeps the p-value of the first cut, unless the second cut used the exact test (`res:3198-3211`).
4. The method, the null and the side are those of the first cut; counts, reliability flag and arm means do not change.

An unselected cell keeps its first interval, at `alpha`.

### 4.4 Family columns

| Column | `"bh"` member | `"bonferroni"` member | everything else |
|---|---|---|---|
| `family_procedure` | `bh` | `bonferroni` | null |
| `family_axes` | `metric, arm, segment` | `segment`; `arm, segment` when the metric's members cover several arms | null |
| `family_q` | `q` | null | null |
| `family_guarantee` | `finite_sample` | `finite_sample` | null |
| `discovery` | true or false | null | null |
| `family_threshold` | the cut, null when nothing is selected | null | null |
| `family_size` | `m` | null | null |
| `family_nominal_alpha` | `alpha` when selected, else null | null | null |
| `multiplicity_status` | `exploratory_family` | `exploratory_family` | `exploratory_unadjusted` |
| `family_id` | one per column, population and pass | one per metric as well | null |

(`msc:321-441`, `be:4326-4345`.) The result's `families` list has one entry per `family_id`: name `breakout` or `breakout:<metric>`, `dimension`, `q`, guarantee `fdr` or `fwer`, and its members. Registered plans: `family_procedure` is `e_bh` or `bonferroni`, `family_guarantee` is `finite_sample` or `asymptotic_sequential`; `family_q`, `family_size` and `family_nominal_alpha` are on every row when the last column of §2.4 says yes, and null otherwise. Under `"none"` all of them are null.

### 4.5 Counts of cells in frames

Per treatment arm, within one column, population and pass: `source_cell_count` (all rows), `required_cell_count` (decision rows), `available_cell_count` (those with an estimate), `unavailable_cell_count`. `decision_scope_complete` is false when one is unavailable, else null. `roster_complete` is false and `roster_source` is `observed_union`: only segments that were seen are listed.

### 4.6 The verdict

Segments decide nothing. A run with a segment view alone has each of its cells `not_evaluated`, reason `decision.not_evaluated.monitoring_view`, and the program `not_evaluated`; beside an overall view the verdict is the overall view's (plain §4.5; `hypothesis.roles_*`). Saving a run with a segment view alone, or with a narrowed metric list, into a results store refuses `store.decision.reference_invalid` (`doc.selected_segments_without_overall`; unit `store`).

### 4.7 The order of rows

1. By column, in the order asked; within a column the plan's metrics, then the additional exploratory ones; the triggered population after the assigned.
2. `"bh"`: segments in label order, all metrics inside each. `"bonferroni"`, `"none"`: metrics in declared order, segments inside each (`brk:756`).
3. Inside a segment first the rows with an estimate: metric by metric in declared order, group by group (§2.2), by treatment arm, then by method in configured order. Then cells a method lost on its own (§2.5, §3.3), sorted by (metric, arm, method name). Then cells lost at the first gate, sorted by (metric, arm), methods in configured order (`be:3543-3603`).

"By treatment arm" means the order in which arms first appear among the segment's units on a frame or an unwindowed panel; the arm's label on definitions and artifacts; no fixed order on a windowed panel (defect 7) (`directed.arm_order`). Encouragement: §2.3; registered: §2.4.

## 5. State between calls

None for fixed-horizon segments. A registered plan's state is `sequential`'s; what segments add to it: the roster of §2.4 is part of the registration, so changed levels, columns or arms refuse `sequential.continuation.rewrite` at the next look, as do units that change segment (`state.refused_sequences`).

## 6. Unavailable results

### 6.1 Lost at a gate

The row has its keys, side, null and policy, and nothing else: `lift`, additive columns, arm means, `n_control`, `n_treat` null; `reference_kind = "normal"`; `low_reliability` false; `sampling_available` false; p-value, `stat_sig` and `is_favorable` null (`be:4188-4232`).

| `excluded` | `failure_code` | `sampling_reason_code` | In the family |
|---|---|---|---|
| `few_units`, `no_control_arm`, `no_treatment_arm` | null | `breakout.<reason>` | no |
| `nonpositive_mean` | null | `breakout.nonpositive_mean` | counted |
| `missing_metric_observations` | `readout.cell.missing_metric_observations` | the same | counted |

A frame shows `breakout.<reason>` in `failure_code` where the row has null (`backend.frame_options`).

### 6.2 Lost by the decision method's estimate

| What failed | `excluded` | `failure_code` = `sampling_reason_code` | In the family |
|---|---|---|---|
| lift guard: nonpositive mean | `nonpositive_mean` | `estimation.engine.lift_guard` | counted |
| lift guard: zero variance | `zero_variance` | the same | counted |
| lift guard: standard error not finite, or delta method unreliable | `extreme_ratio` | the same | counted |
| any other coded failure of §2.5 | `estimation_failed` | its code | by §4.2 |

(`be:403-416`.) An additive margin does not need a relative estimate: with `null_abs` a mean at or below zero gives a row with the additive columns and a null `lift` (plain §6.1), and it is a member with its p-value (`unavailable.nonpositive_mean_absolute_margin`).

### 6.3 The sibling methods of a lost decision cell

If a sensitivity method has a row or its own failure, that stands. Otherwise it gets a row with the decision cell's `excluded`; after a lift guard `failure_code` is null and `sampling_reason_code` is `breakout.<reason>`; after another failure the code is inherited, which refuses the run when the code came from the estimator (defect 1).

### 6.4 The other way round

- A sensitivity method whose lift is guarded while the decision cell stands: no row (defect 4).
- A CUPED row whose arm the first gate dropped for a nonpositive mean: the row is shown, with a null count for that arm (defect 2).

## 7. Refusals

`V` protects validity, `I` is input hygiene. All rows ran unless marked "read". Classes are today's.

### 7.1 Declaring and binding

In the order checked, after a frame's own checks up to the plan (plain §7.1), except that the first comes before all of them:

| Condition | Class | Code | Kind | Cite |
|---|---|---|---|---|
| segments with clusters | `CapabilityError` | `source.frame.cluster_capability` | V, unsupported | `fr:1254-1265` |
| a column named twice | `InvalidRequestError` | `frame.validation.duplicate_breakout_column` | I | `fv:1906-1907` |
| per name: starts with `_`, or is a name the moments use (`n`, `metric`, `group_id`, `ds`, `ref_y`, `successes`, ...) | " | `frame.validation.breakout_reserved_internal` | I | `fv:1916-1917` |
| per name: is the unit, arm, date, exposure or uptake column | " | `frame.validation.breakout_overlaps_column` | I | `fv:1918-1919` |
| per name: is a metric's or covariate's column | " | `frame.validation.breakout_overlaps_metric` | V | `fv:1920-1921` |
| the column is absent | " | `source.frame.metric_missing` | I | `fv:100` |
| panel: a unit has two labels; the context shows up to a few units, in no fixed order | " | `frame.validation.breakout_unit_stable` | V | `fv:2112-2131` |
| plan: `"bh"` or `"bonferroni"` with an encouragement design | `UnsupportedRequestError` | `plan.corrected_encouragement_breakout` | V, unsupported | `plan:384-386` |
| `MultiplicitySpec("bh", q=None)`; `q` with another correction | `DefinitionError` | `definition.multiplicity.bh_requires_q`, `.bh_q_only_valid_for_bh` | I | `mod:2652-2664` |
| `q` or `alpha` not above 0 and below 1; an unknown correction | `InvalidRequestError` | `model.field.range`, `model.field.literal` | I | `mod:2642` |
| definitions: a property with `as_of: event_time` | `DefinitionError` | `definition.invalid` | V | unit `warehouse_defs` |
| retention or a window on a one-row-per-unit frame | `CapabilityError` | `source.frame.constructor` | V | unit `days` |
| retention with encouragement | " | `readout.encouragement.retention` | unsupported | encouragement §7 |

### 7.2 Asking for the view, before outcomes are estimated, in order

| # | Condition | Class | Code |
|---|---|---|---|
| 1 | `estimands` or `value_scale` with a segment view; an empty or undeclared view selection | `CodedError` | `kernel.run.execution_unavailable` |
| 2 | the view's own metric is not declared, or differs from the declaration | `InvalidRequestError` | `facade.analysis_config.unknown_metric_declared`, `.metric_definition_mismatch` |
| 3 | a property selected twice, or once with and once without its source | " | `kernel.request.invalid` |
| 4 | `run(population=)` differs from the view's | " | `kernel.request.population_scope_only` (`exk:398`) |
| 5 | the triggered population without a trigger, or not from definitions or artifact | `CapabilityError` | `facade.analysis.trigger_unsupported` |
| 6 | no segments declared; a property not declared; a source named on a frame | " | `evidence.breakout_unavailable` |
| 7 | definitions: the property exists under another source | `InvalidRequestError` | `facade.analysis.undeclared_breakout` (`bnd:200`) |
| 8 | `exploratory_metrics` on a frame; one that is unknown or already in the plan | `CapabilityError`; `InvalidRequestError` | `facade.analysis.exploratory_metrics_source_limited` (`exp:29`); `facade.analysis_config.exploratory_metric_unavailable` |
| 9 | `run(metrics=)`: repeated; unknown | `InvalidRequestError` | `facade.analysis_config.duplicate_metric_name`; `.unknown_metric_declared` |
| 10 | registered plan on definitions without a captured look | `CapabilityError` | `sequential.capture.required` |
| 11 | encouragement without a stated exclusion restriction | `IdentificationError` | `identification.encouragement.exclusion_required` |
| 12 | observational design | `UnsupportedRequestError` | `readout.view.observational` |
| 13 | a method's covariate column is absent | `InvalidRequestError` | `source.frame.metric_missing` |
| 14 | two methods of a metric with one name | " | `estimation.engine.method_names_unique` (`eng:696`) |
| 15 | a cap by percentile | `CapabilityError` | `readout.metric.percentile_winsorization` |
| 16 | a quantile metric | " | `readout.metric.quantile_breakout` (`eng:1084`) |
| 17 | a margin with several covariates, or with encouragement | `UnsupportedRequestError` | `readout.margin.breakout` (`eng:1116`) |
| 18 | several covariates with encouragement | " | `estimation.engine.cuped_linear_encouragement` (`eng:999`) |

Rows 5, 6, 10 to 12 and 15 to 18 protect validity; the rest is hygiene. Saved moments refuse at 6; a switchback schedule refuses `facade.analysis.contrast_unavailable`. An artifact published without the extension refuses `artifact.extension.missing` on `run`; definitions with a trigger but no certified snapshot, `source.native.trigger_evidence_required`. **Two faults:** the earlier row wins, and any row of §7.1 beats any here; each neighbouring pair that can be built ran (`directed.which_refusal_wins`). A ratio under encouragement refuses after row 18, while estimating (`estimation.encouragement.late.ratio`).

### 7.3 While estimating

| Condition | Class | Code |
|---|---|---|
| `"bh"`: a member failed with a code not listed in §4.2 | `CapabilityError` | `family.evidence.incomplete` (`fam:299-362`) |
| a sibling inherits a failure that names another method (defect 1) | `WireFormatError` | `readout.serialization.identity_mismatch` (`rty:573`) |
| an arm's sums are not finite or impossible | `InvalidRequestError` | `estimation.armstats.arm_stats.group_summary_moment` |
| encouragement: an arm with one unit; a constant covariate | " | `estimation.armstats.arm_stats.least_compute_metric`; `estimation.cuped.covariate_zero_variance` |

Registered plans, all `sequential.*`: `registration.invalid` (no level, a repeated one, one that is not text, two columns, a Boolean column none of whose levels is `true`, `false` or `__null__`, `fv:1940-1965`), `route.unsupported` (a triggered view; a view of another column, `sqs:1006-1031`; an asymptotic mean with `"bh"`, `sqs:381-385`; more than one treatment arm with an asymptotic mean, run once but not saved), `source.invalid` (a level or `q` that differs from the registration, `sqs:1148-1184`).

### 7.4 Summary tables and results

| Condition | Class | Code |
|---|---|---|
| summary tables from a frame or saved moments | `CapabilityError` | `evidence.breakout_unavailable`; for factors `evidence.operation_unavailable` |
| either table from an artifact published without that extension | " | `evidence.operation_unavailable` |
| a quantile metric among those selected (for factors: among all) | " | `breakout.quantile` (`be:363-375`) |
| `breakout_summaries` with an unbounded retention metric | `InvalidRequestError` | `breakout.retention.unbounded` |
| an unknown metric | " | `facade.analysis_config.unknown_metric_declared` |
| `require_lift()` on a row without a point | " | `breakout.breakout.point_unavailable` |
| changing a result list in place | " | `readout.collection.mutation_unsupported` |

With nothing declared the tables return `{}` before the metric kinds are checked. Uncoded: defects 2, 16 and 17. `breakout.retention.encouragement` (`be:380-390`) is not reachable through `run` (read).

## 8. Missing data

| What is missing | Effect |
|---|---|
| the segment value | the segment `__null__`, tested and counted like any other |
| the segment value before exposure (definitions) | the same, even when a later value exists |
| the metric's value | plain §1.3, then §1.3 here; with `skip` the row's `population` says `observed-only population; counts not recorded per segment` (`run:247`, `run:325-334`) |
| the warning about unequal missingness between arms | raised once for the whole frame when binding, never per segment (plain §10.3) |
| an arm in one segment | an unavailable row, provided some other segment has the arm. An arm without units anywhere has no row (`be:3227-3256`) |
| a covariate value | §1.3 (imputed over all units), §2.5 (refused) |

## 9. Random procedures

None.

## 10. Reliability notes and diagnostics

`low_reliability` is true when either arm has fewer than **50** units with a value of the metric, counted after the gate (`be:4134-4138`). It changes nothing else; a flagged row can be selected. Unavailable and registered rows say false.

Warnings, each given once per call through Python's warning filter, codes `breakout.estimates.*` (`be:2396-2447`, `be:3413-3456`):

| Code | When |
|---|---|
| `row_few_units`, `row_nonpositive_mean`, `row_nonpositive_denominator_mean` | an arm, control included, was dropped for this by §3.1 at either gate |
| `lost_control_metric` | control was dropped for one metric and is usable for another **of the same pass**: all metrics under `"bh"`, one at a time otherwise, so it can only appear under `"bh"` |
| `slice_no_live_control_dropped` | control was dropped for every metric of the pass |
| `slice_no_control_arm` | no control units in the segment |
| `no_row_for_group_metric` | an arm seen in another segment is absent here, control usable |
| `metric_guarded_excluded` | the decision method gave no arm an estimate, for a reason other than a refused covariate |

The advisories of plain §10 (denominator precision, note text) are computed from the segment's arms alone. The assignment check is made for the whole experiment, not per segment.

## 11. Numerical care that changes outputs

Everything of plain §11 applies inside each segment. What segments add:

| Exact step | What a plain float changes |
|---|---|
| `down(alpha/k)` | the last bit of the level, so the last digits of every Bonferroni interval; `alpha/k` can lie above the exact quotient, which spends more than `alpha` |
| `down(k·q/m)`, compared with `<=` | a p-value equal to the threshold could change side; the cut and the level of every selected row in the last bit |
| `down(level/2)` for a one-sided second cut | nothing here: halving is exact |
| fractions in §2.4 | the saved allocations are exact fractions and are compared as such |

Steps of plain §11 that decide a saved segment value beyond 1e-12: centred moments (4,292 values outside `edge.*` and the summary tables; small conversion segments even fail the count check), the exact difference and the log ratio (`edge.large_offsets`, `edge.neighbouring_integers`, `edge.tiny_variance`), the t quantile from the survival side (`correction.alpha_tiny`, 7e-9), the flat-region update of the interval (`directed.conversion_mixed_methods`, 6e-12). `down` in place of a plain quotient moves the last bit of about 60 saved values and nothing beyond 1e-12.

**Values that are rounding noise around zero:** the first centred sums `cy1` and `cden1` in the summary tables, up to 3.4e-12 (387 values in `summaries.definitions`, `.triggered`, `.unit_day_artifact`, `.quantile_and_retention` and `directed.triggered_summaries`). Compare them with an absolute bound. Lifts of 1e-12 to 1e-16 in `edge.*` are real effects at large offsets, reproduced exactly.

The last digits depend on the same library routines as plain §11 lists (`scipy.stats.t.isf`, `t.sf`, `norm.isf`, `log1p`, `expm1`).

## 12. Published procedures

Benjamini and Hochberg (1995), the step-up of §4.2; Benjamini and Yekutieli (2005), intervals of selected parameters at `R·q/m`, §4.3, with today's cap at `alpha` so a selected interval is never narrower than an ordinary one; both step by step in plain §12.4. Wang and Ramdas (2022), e-BH, §2.4: BH applied to `1/e`, valid under any dependence. Bonferroni over the counted cells of a metric. No constants beyond `q` and `alpha`.

## 13. Result fields

A row has the plain fields (plain §13) and:

| Field | Meaning |
|---|---|
| `dimension`, `dimension_value`, `source` | the column, the label (§1.2), and on definitions the source of the property (null on frames) |
| `excluded` | the reason there is no estimate (§6), else null |
| `low_reliability` | §10 |
| `role` | always `exploratory` |
| `policy_name` | `compiled_plan` |
| `population` | null, or the text of §8 |
| `analysis_population` | `assigned` or `triggered` |
| `n_control`, `n_treat` | units with a value of the metric in the segment, as floats |
| `discovery`, `family_*`, `multiplicity_status` | §4.4 |
| `sampling_available`, `sampling_reason_code`, `failure_code` | §6 |
| `source_cell_count`, `required_cell_count`, `available_cell_count`, `unavailable_cell_count`, `decision_scope_complete`, `roster_*` | §4.5, frames only |

Summary tables: `experiment_id`, `metric`, the property, `group_id`, `ds` (daily), `n`, `ref_y`, `cy1`, `cy2`, for a ratio `ref_den`, `cden1`, `cden2`, `cyden`, and `analysis_population`.

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/segments.py`, the family in `increment/plan.py`. File names and line counts below are the proposal's.*

`docs/development/core.md` makes segments a core file, `segments.py`, that hands `reading.py` moments keyed by segment, and puts the family in `plan.py`. This suits the feature: no estimator knows about segments. The words are `docs/api.md`'s: `by="country"`, `segment_correction`, `segment_fdr`.

```
segments.py   labels(column) -> one label per unit, and the levels in order
              split(reading, column) -> Reading      moments by metric, segment, arm
              roster(reading) -> cells asked for     every metric x segment x arm seen, or declared
plan.py       reason(cell) -> None | count | outcome from the arms' moments, before estimating
              family(cells, correction, q, alpha)    levels -> cut -> select -> cut again
```

| Part | Holds | Lines (estimate) |
|---|---|---|
| `segments.py` | labels (§1.2), constancy within a unit, absent and empty arms, the roster | 110 |
| in `plan.py` | the gate (§3), the count for Bonferroni, both families (§4), family columns | 170 |
| in `result.py` | unavailable rows, order, the 50-unit note | 60 |
| **Total** | | **about 340** |

Anchored on the proof: the gate, the levels and the selection take 130 lines in `notebased.py`; labels, split and rosters about 100 in `units.py`.

**Already in the core's draft**: `Moments` per metric, segment, date and arm; `Units` with the segment beside each value; one `Reading` per column; `Cell.cut(test)` with `use` = `member` and `selected`, which is exactly §4.2 and §4.3; the exact-test rule applied at every cut.

**What the core lacks.**

- **A cell without an estimate.** `Cell` has no reason of its own. It needs `reason` and whether the reason is by *count* (no member, no share of the level) or by *outcome* (a member that is never selected). Every `cells()` must return a cell for each arm of the roster, not only for those it could estimate, or `m` and `k` come out wrong.
- **The count before the cut.** Bonferroni needs `k` before the first `cut`, so the reason by count must be known from `n` alone, without estimating.
- **The family per pass.** Bonferroni divides over the cells of one metric, `"bh"` over all; `plan.py` needs the grouping as a rule of the correction.
- **Two counts per arm**: units in the segment, and units with a value (§1.3), to tell `no_treatment_arm` from `missing_metric_observations`. `Reading`'s "enrolled or kept" covers this if it is kept per segment.
- **One rule for text labels** in `reading.py`, the same for each library, for arms and segments.

**Where `docs/development/core.md` is wrong or silent for this unit.**

- "The segments form one family of their own, as today" holds for `"bh"` only. Today's Bonferroni forms one per metric, and metrics without a role form a further one (§1.1, §4.4).
- "`by=` splits the level over neither primaries nor arms, as today" is true of fixed horizons. A registered plan divides a primary's level over both (§2.4). Either is defensible; the page must say which.
- `Reading`'s key needs no date or trend here, but the triggered population is a second `Reading`.
- Encouragement and sequential plans own their segment rules (§2.3, §2.4): both loop over segments themselves. `segments.py` must offer them the split, and the sequential unit the declared levels.

**Rulings to ask for**: labels by one rule (`true`/`false`, whole floats without `.0`); rows by segment, metric and arm label, decision method first (defects 7, 11); a CUPED cell passes the same gate as the unadjusted one (defects 1 to 3, 5); a lost sensitivity row is always shown (defect 4); the additive difference is kept for nonpositive means (defect 6); segments of numbers in numeric order; whether `sensitivity` rows should be cut at the family's level (defect 13).

**Where today's lines go** (estimated; 8,519 in `be`, `brk`, `nbr` and `msc`; the last serves other views too, and about 2,300 lines of `be` are the daily view's): estimates and gates about 900 become the 340 above · one failure passed through five tables per metric, arm and method, about 700, becomes one `reason` · warnings and refusal texts 600 · signatures, re-wrapping and row copying 1,500, gone · request checks 700, to `spec.py` · `run_breakout` 250, not carried.

## 15. Today's known-truth checks (read, not run)

| Test | Truth | Check |
|---|---|---|
| `tfam:1200-1241` | 8 log effects, 4 of them zero, standard error 0.05, `q = 0.2` | 2,000 draws, seed 20261004: the mean share of selected intervals that miss is at most `q` plus 4 Monte Carlo errors, above it without the second cut. Fast form: 40 draws, only that second intervals contain first ones |
| `tone:8-50` | 4 effects, one of 2, 4 or 10 standard errors; one-sided, `q = 0.1` | 100,000 draws per size, seed 73019: the same share is at most `q` plus 4 Monte Carlo errors |
| `thet:799-887` | two segments, log effects 0.20 and 0.10 on a mean of 10 | through `run_breakout` and the segment contrast: coverage in [0.90, 0.99] over 300 draws of 300 units per arm; fast form 20 draws of 100, [0.6, 1.0] |
| `thet:889-960` | two segments with different slopes | the CUPED estimate of each segment equals the one from its own arms |
| `tasy:553-583` | registered family, all null | six looks per draw: the chance of any selection, by an exact binomial bound, at most `q` plus a tolerance |
| `tabs:1981-2057` | 3 conversion metrics, 2 segments, one metric always converting under treatment | one draw: the selected set and its levels equal e-BH on the recorded evidence |

None checks the false discovery rate or the coverage of segments through `run` itself with several metrics and unequal segments. The smallest seeded case with a known answer is `thet:799-843`; its generator is 45 lines.
