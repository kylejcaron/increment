# Sitewide impact: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when a measured effect is scaled to a gain in the whole site's total: `estimators.sitewide(experiment, reader, metric, arm=, alpha=, population=)`. How events become a value per unit is the note `warehouse_reader`; this one adds the site's total and everything from the arms' sums to the published numbers.

**File keys**, under `increment/`: `est` estimation/sitewide.py · `fac` _sitewide.py · `nat` query/native_source.py · `bld` query/builders.py · `src` query/source.py · `eng` estimation/engine.py · `arm` estimation/armstats.py. "Ran" names a saved call of `pilot/cases/sitewide_old.json.xz`.

**Notation.** Arms `C` (control) and `i = 1..k`; `T` is the arm asked about. `n_i` enrolled units, `m_i` clusters. Columns `j`: 0 the outcome, 1 a ratio's denominator. `x_ij` an arm's mean per unit, `d_ij = x_ij - x_Cj`. `V_j` the whole site's total. `N = n_C + Σ n_i`.

**Where the documents and the code disagree**

| Document | Code | Evidence |
|---|---|---|
| "observational and encouragement designs refuse before reading data" (`docs/reference/sitewide-calculation.md`) | True; but the metric's own refusals come after the design's and before the data's, so which one a request with two faults gets is not said anywhere | `fac:246-300`; ran: `refusals.precedence` |
| `unobserved_members` "is zero for supported triggered requests" (`est:314`) | It counts, for assigned units too, those who entered after the metric's last event (defect 1) | ran: `directed.users_after_the_last_event` |
| Taken as fixed by its inputs | To about 1e-15: DuckDB adds in the order of its threads | reference report, defects 1 to 3 |

**Behaviour that looks like a defect** (§9 says what becomes of each)

1. Without snapshot evidence units that enter after the metric's last event are left out of the arms and of `N`: with purchases ending on day 3, 40 of 80 units are scaled. Definitions warn, an artifact does not. Ran: `directed.users_after_the_last_event`.
2. A baseline that is zero but for rounding is accepted: a relative gain of 1.5e16. Ran: `directed.baseline_rounding_noise`.
3. A baseline at or below zero refuses the absolute gain as well, which does not depend on it. Ran: `thresholds.baseline_volume`.
4. `alpha` of the plan is ignored: the interval is at 0.05 unless the call says otherwise. Ran: `combos.plan`.
5. An allocation that omits an enrolled arm refuses the triggered reading with an estimation-layer code. Ran: `directed.allocation_names_absent_arm`.
6. Three codes for one hazard, "this kind of metric has no site total". Ran: `refusals.metric_kinds.*`.
7. `ZeroDivisionError`, `OverflowError` and `TypeError` reach the user for extreme values and wrong types. Ran: `edges.near_overflow`, `refusals.argument_types`.
8. An arm in which nobody has a denominator refuses the call (`ratio_moments_nonpositive_denominator_mean`) although only the site's denominators divide. Ran: `edges.units_without_events`.

## 1. The question

*If arm `T` had gone to every enrolled unit and no other arm to anyone, how much more would the whole site have had over the experiment's days than if nobody had been treated?*

What the answer takes for granted (`est:26-34`):

- **Enrolled units are all who can react.** The effect is multiplied by the enrolled units and by nobody else. What people outside did is in `V` and is taken as untouched. The method does not project the effect onto people outside the experiment.
- **The days are the experiment's**, `start` to `end`. It is no forecast.
- **`V` and the `n_i` are known**, only the means are estimated.
- For triggered units: that a unit is in the set does not depend on its arm, and units that never triggered are unaffected.

## 2. The data

### 2.1 The units

As `warehouse_reader` §2 gives them, with these differences:

| | Rule | Today |
|---|---|---|
| Outcome | the sum, or count of rows, of the events after the unit's first exposure (strictly) through `H` | `nat:4877-4899` |
| `H` | the day of `end`, also when the observation goes on longer; without `end` as in the reader | `nat:4876` |
| Triggered units | those with a trigger row at or after their exposure and not after the *observation's* cutoff, even if after `end`; their outcomes still count from the *exposure* | `nat:4858-4862`; ran: `combos.late_trigger` |
| Covariates, roles, margins, looks | not used | ran: `combos.plan`, `combos.cuped` |

### 2.2 The site's total

`V_j` is the sum (or number) of all rows of the measure's events, whoever they belong to, with `start <= day <= H`; rows without a unit too; 0 without a row (`bld:863-902`; ran: `directed.events_outside_every_unit`). The measure's filters and its rule for nulls apply; a null that no rule explains refuses the call, whoever's row it is in (`nat:4751-4790`). A row before a unit's exposure, or at its very instant, is in `V` and not in the unit's outcome (ran: same call).

### 2.3 Completeness

If the source says through which day its events are complete, that day must be `end` or later (`nat:2798-2811`). If it does not say, assigned units are served and triggered ones refused.

## 3. The numbers

### 3.1 Per arm

Without clusters `x_ij` is the mean of the column over the arm's units, and the covariance of `x_i0, x_i1` the sample covariance (`n - 1`) over `n_i` (`est:646-653`, `est:845-857`).

With clusters, `Y_j` the sum of column `j` in a cluster, `S` its size and bars means over the arm's `m_i` clusters (`est:711-722`, `est:914-935`):

    n_i  = Σ S          x_ij = Ȳ_j / S̄
    a combination Σ_j g_j x_ij has the variance  Var( Σ_j g_j (Y_j - x_ij S) ) / (m_i S̄²),   Var with m_i - 1

### 3.2 Totals

    baseline  B_j = V_j - Σ_i n_i d_ij          nobody treated: every arm's effect is taken out
    shipped   S_j = B_j + N d_Tj                T given to all N

(`est:1092-1096`, `est:1231-1256`). For a mean put `B_1 = S_1 = 1`; then one pair of formulas serves both kinds:

    diff = S_0/S_1 - B_0/B_1        lift = (S_0/S_1) / (B_0/B_1) - 1

For a mean `diff = N d_T0` and `lift = N d_T0 / B_0`. For a ratio it is a difference of two site ratios, not an average of units' ratios.

### 3.3 Errors

By the delta method. From §3.2, `∂B_j/∂d_ij = -n_i` and `∂S_j/∂d_ij = N[i = T] - n_i`, so with `b = ∂B`, `s = ∂S`:

    of diff   g_i0 = s/S_1 - b/B_1                          g_i1 = b B_0/B_1² - s S_0/S_1²
    of lift   g_i0 = (B_1/S_1) (s B_0 - b S_0)/B_0²         g_i1 = (S_0/B_0) (b S_1 - s B_1)/S_1²

A mean has no column 1. The arms' means are independent and every `d_i` holds the same control mean, so

    variance = Σ_i v_i + v_C,   v_i = Var(Σ_j g_ij x_ij),   v_C = Var(Σ_j g_Cj x_Cj),   g_Cj = -Σ_i g_ij

(`est:949-983`, `est:1127-1130`, `est:1285-1345`). For a mean `g_i0` of `diff` is `N` for `T` and 0 for the others.

### 3.4 Interval

`point ± c · se`, two-sided at `alpha` (default 0.05). Without clusters `c` is the *Normal* quantile, not Student's t (`est:1003-1011`). With clusters it is the t quantile with

    df = (Σ v)² / Σ (v² / (m - 1))       over C and all arms, each with its own number of clusters

each of `diff` and `lift` with its own (`est:1014-1032`); when every `v` is 0, `df = m_C - 1`. The interval of the lift is symmetric and not on a log scale.

### 3.5 What is reported beside it

`B`, `S`, `V`; `d_Tj` with its error `sqrt(Var x_Tj + Var x_Cj)` and, for a ratio, their covariance; the `n`; the number of clusters. `N` rounded to a whole number (`fac:193`). For triggered units a test of their counts against the planned shares: Pearson's chi-square at 0.001, an enrolled arm without a triggered unit counted as 0 (`fac:147-180`); without shares, no test. It blocks nothing.

The result is marked as unadjusted: no correction for other metrics, arms or looks.

## 4. When a number is missing

Today every fault below refuses the call.

| Fault | Test | Protects | Ran |
|---|---|---|---|
| baseline of a mean | `B_0 <= 0` (`est:1097`) | a share of nothing has no sign | `thresholds.baseline_volume` |
| baseline or shipped denominator | `B_1 <= 0`, then `S_1 <= 0` (`est:1244`, `est:1257`) | the ratio itself | `thresholds.ratio_baselines` |
| baseline numerator | `B_0 <= 0`, after those (`est:1266`) | the lift | same |
| one unit in an arm, any arm | `n_i < 2` | there is no spread | `edges.tiny_arms` |
| one cluster in an arm, any arm | `m_i < 2` (`est:702`) | same | `thresholds.clusters_per_arm` |
| cluster sizes apart | `abs(n_T/m_T - n_C/m_C) / min(both) > 0.2`, `T` and `C` only (`bld:603-657`) | larger clusters differ in more than their arm | `thresholds.cluster_size_gap` |

Arms without any spread give an error of 0 and an interval of one point (ran: `unavailable.no_variance`).

## 5. Refusals that need no data

In today's order (`fac:246-300`): `alpha` outside (0, 1); a design that is not randomized; a source without raw events; an unknown metric; a metric with limits (winsorized); a kind other than mean and ratio; a window of days, or an aggregation other than sum and count; for triggered units a cluster, a plan of looks, no `end`. After the data: no control, no treatment arm, several arms and none named, an unknown one.

Validity: the design, the kind, the window and the limits, because a sum over units is comparable with a sum over events only when both add up the same rows. The rest is hygiene, or not built.

## 6. Cautions

| Caution | When | Code today |
|---|---|---|
| few clusters | fewer than 40 in all enrolled arms (`eng:184`, `eng:353`) | `estimation.engine.small_total_clusters` |
| people of a treated cluster who never enrolled | always with clusters | `estimation.sitewide.cluster_baseline_assumption` |
| units left out | entered after the last event (`nat`, note `warehouse_reader` §2.3) | `frame.censoring.dropped_units` |

On the second: such people are in `V` as untouched. A mean's `diff` does not depend on them; for a positive effect `B_0` is too high and the lift too small. A ratio can move either way.

## 7. Numerical care

- `d_ij` is a difference of two means that may share a large offset: subtract exact means, not rounded ones.
- `B_0` is a difference of totals. Rounding of the sums leaves a residue of about `2^-53` of the largest total, so a baseline within `2^-40` of the sizes that made it counts as zero (defect 2).
- The derivatives cancel between arms and between columns; formed exactly they do not. A variance within the rounding of the terms it was added from (plain §11) counts as zero: over clusters whose totals follow their sizes only rounding is left.
- Nothing else depends on the last digits; the saved calls agree to 1e-9 or better with plain float sums.

No random procedure. The delta method and Satterthwaite's degrees of freedom (*Biometrics Bulletin* 2, 1946, 110) are the only published procedures.

## 8. Result fields

| Today | New |
|---|---|
| `treatment_group`; `n_control`, `n_treatment`, `n_enrolled`, `scaled_units`; `n_clusters` | `arm`; `n_control`, `n_treatment`, `n_enrolled` (a whole number); `clusters` |
| `site_total_volume`, `baseline_volume`; `baseline_ratio`, `shipped_ratio` | `site_total`, `baseline`, `shipped`, on the metric's scale for either kind |
| `site_total_numerator`, `baseline_numerator`, `shipped_numerator`, `delta_num`, `delta_num_se`, and those of the denominator; `delta`, `delta_se` | `parts`: one entry per column with `site_total`, `baseline`, `shipped`, `unit_diff`, `unit_diff_se` |
| `absolute_impact`, `_se`, `_lb`, `_ub`, `absolute_dof` | `diff`, `diff_se`, `diff_lower`, `diff_upper`, `diff_df` |
| `relative_impact`, `_se`, `_lb`, `_ub`, `relative_dof` | `lift`, `lift_se`, `lift_lower`, `lift_upper`, `lift_df` |
| `alpha` | `confidence` |
| `window`; `assumptions`; `analysis_population` | `first_day`, `last_day`; `assumes` |
| `unobserved_members` | the note `units_left_out` |
| `allocation_balance` | `sample_ratio` |

## 9. What the new package does otherwise

- **One row for each treatment arm** in place of `arm=`. A row has a `reason` where today a call refuses for the numbers alone (§4): a baseline at or below zero keeps `diff`, and one arm's fault leaves the others.
- **No spread at all**: the point, no interval, `zero_variance`, as everywhere in the core.
- **Level**: the spec's `alpha`.
- **Student's t without clusters too**, by the formula of §3.4 with `m = n`. Today's Normal quantile covers 87% in place of 95% at 3 units per arm and 91% at 100 against 10. For a mean the gain's interval is then that of `incr.analyze`'s difference times `N`.
- **One last day for a ratio**: when one of its two events tables stops before the other, both totals and all outcomes end with the earlier. How far a table counts is the reader's rule: the day before its last row, unless it goes on past `observed_through`.
- **A plan of looks is refused**: the interval is for one reading. Today refuses it for triggered units only.
- **A total given that is less than what the enrolled units had** comes with a note, `site_total_too_small`. It is no refusal, because a column below zero outside the experiment can make both true.
- **Triggered units**: chosen by the data, as for `incr.analyze`: an `Exposures` with `trigger=` is read for its triggered units, and `dataclasses.replace(exposures, trigger=None)` for all. Clusters and an open `end` are served for them too: nothing in §3 differs.
- **The test of arm sizes** is the core's, which holds at every look (note `srm_health`): of all assigned units, then of those a trigger picked, as `incr.analyze` checks them. It is not Pearson's.
- **An arm that never triggers** refuses the call, and so does an enrolled arm the allocation leaves out, as `incr.analyze` does.
- **A trigger after the last day of observation**: `incr.warehouse.load` ends `observed_through` at the experiment's own last day, so triggers after it are not seen there. An `Exposures` with a later `observed_through` counts them, as today.
- **Without a warehouse**: the same arithmetic on the sums of a table or a `Summary`, or for two arms of a mean on the row of a `Result`, with the site's total as a number.

Not carried: `delta_cov` and the total number of clusters less two (steps of the calculation), `snapshot_id` and `membership_cutoff` (the reader has no snapshots; the user's own `observed_through` says it), reading from an artifact (artifacts are retired), saving a result as JSON (`to_frame()`).
