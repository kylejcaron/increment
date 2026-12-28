# Sample-ratio and health checks: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it checks arm counts against a planned split and reports whether the data feeding an experiment look healthy, written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing every saved call of `pilot/cases/srm_health_old.json.xz` from raw inputs with a script that follows this note only (`pilot/evidence/srm_health/method/recompute.py`; report `pilot/evidence/srm_health/reports/method.md`). "Ran" means today's package was run on that exact case and names the saved call; "read" means the code was read and no saved call reaches it.

**File keys.** Under `increment/`, this unit's own files: `dg` estimation/diagnostics.py · `hc` _health.py · `ai` estimation/assignment_integrity.py · `sd` _source_diagnostics.py · `hm` estimation/health.py · `rs` readouts/_srm.py · `ti` _trigger_integrity.py. Shared or other units' files: `ev` readouts/_evidence.py · `load` _evidence_loaders.py · `adm` _source_admission.py · `bind` _binding.py · `src` sources.py · `sid` _source_identity.py · `can` _canonical.py · `lab` _labels.py · `frm` frame.py · `fv` _frame_validation.py · `nat` query/native_source.py · `bld` query/builders.py · `qint` query/integrity.py · `asrc` query/source.py · `art` query/artifact_reader.py · `pub` query/artifact_publish.py · `mod` semantics/models.py · `dsc` readouts/_design_scope.py · `csc` readouts/_contrast_scope.py · `swb` switchback.py · `eng` estimation/engine.py · `enc` estimation/encouragement.py · `cupt` estimation/cuped/types.py · `cups` estimation/cuped/scalar.py · `seq` estimation/sequential_runtime.py · `regs` sequential_source.py · `am` estimation/asymptotic_mean.py · `cert` estimation/_certified.py · `best` breakout/estimates.py · `arm` estimation/armstats.py · `fam` estimation/family.py · `decl` declarations.py. Documents: `guide` docs/guides/srm-diagnostics.md · `vr` docs/reference/variance-reduction.md · `cap` docs/reference/capabilities-by-entry-point.md. Today's tests, cited in §15 only: `tdg` tests/estimation/test_diagnostics.py · `te2e` tests/simulate/test_end_to_end.py.

**Where the line is drawn.** In scope: the seven files above (2,600 lines), CUPED covariate balance and missing values by arm (their tests live in `dg`), and what a user of these calls sees. Described only as far as results here depend on them, because they belong to other units: how each reader finds its units, triggers and feeds (§1.2 to §1.6: plain, the warehouse readers, artifacts, switchbacks), the CUPED coefficient and fills (§2.5), the sequential boundary and its tuning (§2.7), canonical JSON (§5.2). Out: the dashboard's capture route through `check_health(observations=)` (`hc:94-106`, `hc:142-149`, `hc:303-321`), `planning_baseline` except its trigger refusal (`sd:335-359`), and `run`'s own table.

**Notation.** `k` arms `a`, counts `n_a`, `n = Σ n_a`; normalised target shares `π_a`; `lnΓ` the log-gamma function; `fsum` the correctly rounded sum of floats; `sf` an upper tail (survival function) and `isf` its inverse. The **accounting labels** are the texts `(unassigned)` and `(mixed assignment)` (`lab:9`, `lab:44`): entries beside the arms, never arms.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| `low_expected_count` "applies only to the fixed asymptotic test, not the always-valid e-process" (`guide:168-169`) | It is set in both modes (`dg:384`), and in a health report, whose test is the always-valid one, it alone turns the conclusion into `warning` (`hc:366-373`) | ran: `directed.health_low_expected_count`, `trigger.fires_in_one_arm` |
| `allocation_history` on portable moments refuses with `evidence.operation_unavailable` (`cap:10854-10862`) | `evidence.assignment.identity_unavailable` when the rows carry counts (`adm:42-49`) | ran: `path.moments_of_summary` |
| "A join that fails for one segment flags that segment" (`vr:845-846`) | The advisory sits on that segment's row, but the warning names no segment, and it is raised twice when the segment is selected (§10) | ran: `directed.balance_where_checked`, `one_segment_of_two` |
| `health_check()` retains "an unavailable status, such as `not_checked_missing_declaration`" (`guide:89-90`) | The check's `code` is `integrity.allocation_scheme_missing`; the status word appears only inside the prose reason (`hc:281-302`). `run` does record the status | ran: `doc.run_status_without_declaration` |
| Automatic `run()` checks "use cumulative assigned counts at randomization grain" (`guide:87-88`) | True, but on a clustered dataframe those counts leave out the unassigned units that `srm` reports on the same data (§2.8) | ran: `directed.frame_enrollment`, `clusters_and_unassigned` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on today's package):

1. **`health_check` fails with a bare `AssertionError`** on a switchback with one coin per window among several arms; `run` on the same data gives one integrity result per treated arm (`ai:218`; `directed.window_law_several_arms`).
2. **`health_check` fails with `CanonicalNumberError`** when a count reaches 2^53, where the snapshot id has no encoding for it; `srm` answers (`can:41-44`; `directed.moments_counts_edges`, `past_2_53_even`).
3. **Large whole counts are refused as fractional.** The test is `float(n) != int(n)`, so `2^53 + 1`, `10^30`, `10^150` are refused and `2^53 + 2` passes (`dg:330`, `dg:804`; `srm.numeric_edges`, `bands.numeric_edges`).
4. **The e-value loses its digits at large totals** (§11): `10^15 ± 3` gives 0.0, and `10^15 ± 10^9` gives 976.0 where the value is 982.6 (`srm.numeric_edges`).
5. **Uncoded errors on extremes**: `2^601` against `2^600`, or `10^400`, `OverflowError`; a NaN count `ValueError`; an infinite count `OverflowError` (`srm.numeric_edges`, `srm.argument_types`).
6. **Accounting entries are not checked like arms**: `(unassigned): 2.7` is truncated to 2 and `-4` is reported as -4 (`dg:325-326`; `srm.accounting_labels`).
7. **`allocation_history` takes any population name**: anything but `"triggered"` gives the assigned history, stamped with that text or with null (`nat:6043-6058`; `directed.history_population_unknown`). `srm` refuses the same name.
8. **An experiment key that no event carries** is refused by `srm`, `health_check` and `unit_counts`, but `allocation_history` answers with an empty table and `trigger_rates` with `{}` (`directed.warehouse_enrollment`, `no_row_names_this_one`).
9. **Assigned counts ignore the observation cutoff; triggered counts obey it.** At a cutoff before the first enrollment all 40 units are assigned and none triggered (`trigger.maturity`, `before_start`), so early trigger rates are too low.
10. **`unit_counts` refuses on an artifact without the counts extension, while `srm` counts the same units there** (`artifact.extensions`, `none`). Unassigned and mixed totals then read 0, not "unknown" (`accounting.artifact`, `without_counts`).
11. **`SRMResult` cannot be pickled or deep-copied.** A `HealthCheck` that holds one pickles but cannot be deep-copied; an `ExperimentHealth` does both (`srm.result_model`, `directed.health_check_copies`, `models.experiment_health`).
12. **`credible_level_too` fires for a level near 0** (`5e-324`, where the lower tail rounds to 0.5) and says the level is too close to 1 (`bands.credible_level`).
13. **Bands without width, or crossed.** A prior of `(1e300, 1e300)` gives `lower == upper == 0.5`; counts `2^1023` and `2^1022` give a lower bound above the upper one, refused with words about touching 0 or 1 (`bands.prior`, `directed.bands_tail_unresolvable`).
14. **The snapshot id of a dataframe does not cover its data**: every outcome changed gives the same id (`state.frame_snapshots`).
15. **Edited moments are believed**: `assignment_counts` of 40 beside a row `n` of 23 is tested as 40 (`state.moments_file`, `counts_edited`).
16. **An empty warehouse reports trigger rates as available**, with no arm (`trigger.empty_warehouse`).
17. **A trigger name written on moments rows** turns the trigger checks from `not_applicable` to `unavailable` (`state.moments_file`, `trigger_name_added`).
18. **The same bad `expected_allocation` is treated four ways by `health_check`**: ignored on a design with no scheme and no trigger, raised under a trigger, raised on an independent scheme, and an uncoded `ValidationError` for a NaN share on a scheme without shares (`refusal.health_arguments`, `trigger.expected_allocation`; §7.4).
19. **Wrong argument types**: digit texts and booleans pass as counts, booleans as shares; lists, `None`, decimal shares and non-text arm keys give uncoded errors (`srm.argument_types`, `bands.refusals`).
20. **The order of the `offered` list** in one refusal's context follows the hash seed (reference report).

## 1. The data

### 1.1 What a reader hands over

Every calculation needs only the following, whichever way the data came in. A **refusal** is an answer too: asking for a part the source cannot supply raises it, with a code.

| Part | Content | Used by |
|---|---|---|
| design | mechanism (`randomized`, `encouragement`, `observational`), shares or none, scheme or none | §2.8, §4 |
| assigned units | arm label to unit count, with the accounting labels | §4.1, `unit_counts` |
| assigned clusters | arm label to number of distinct clusters; only when a cluster is declared | §4.1 |
| triggered counts | `(grain, counts, unit counts)`; unit counts empty at unit grain | §4.1 |
| trigger rates | arm label to share | §4.2 |
| history | rows of day, arm, daily and cumulative counts, per population | `allocation_history` |
| trigger name | or none | §4.2 |
| maturity edges | per metric: an observed day and a finalized day or none, or a refusal | §4.2 |
| feeds | list of (kind, feed, metric, completeness watermark or none), or none | §4.2 |
| cutoff | the source's observation cutoff, or none | §4.2, §5.2 |
| family guarantee | text or none, of a registered triggered plan | §4.2 |
| identity | mapping that names the source | §5.2 |
| switchback law | order, one coin per window, or fixed count | §2.8 |

An arm's label is its text; the labels of a true/false column are `true` and `false` (`lab:12-19`). Direct counts (§2.1, §2.2) come from the caller instead.

### 1.2 Dataframes

| | Rule | Cite |
|---|---|---|
| assigned units | distinct units per arm: rows of a unit summary, distinct ids of a daily panel. Counted before any metric drops missing values | `frm:812-836`, `frm:2510-2522`, `fv:986-994` |
| unassigned | refused by default. With `on_unassigned="exclude"`, a unit with a missing arm (null or NaN) on **any** of its rows is left out whole and counted once under `(unassigned)`; so is a unit without an exposure date when that column is named | `fv:1604-1641`, `fv:1644-1679` |
| a unit under two arms | refused when bound | ran: `accounting.frame_mixed` |
| assigned clusters | distinct cluster labels per arm (unit summary only; a panel cannot be bound with a cluster) | `frm:842-860` |
| triggered counts, rates | refused, `evidence.operation_unavailable`, asked for as `triggered_counts` | `sd:131-140`, `load:88-104` |
| history | refused, `evidence.assignment.identity_unavailable` | `adm:42-49` |
| trigger, feeds, cutoff | none | `ev:577-597`, `ev:637-645` |
| identity | `{"study_id": <experiment id, by default "frame">, "artifacts": []}` | `sid:55-59` |

### 1.3 Moments files

Assigned units are the JSON object in the `assignment_counts` column. Every row must carry it and all must decode to the same mapping: text keys, whole non-negative numbers, no booleans (`src:490-512`, `src:578-595`). Otherwise the file binds, and the counts are refused when asked for (`src:2158-2162`). A repeated key refuses when bound (`src:475-487`). A trigger is known only by a `trigger_name` column (`src:784-792`); its counts, rates and edges are refused, its feeds are none. The identity is the JSON object in `source_identity`; the cutoff is none. Clustered moments cannot be exported (ran: `cluster.moments`).

### 1.4 A warehouse

Events come from an exposure: a fact's rows, or a query that must return `unit_id`, `ts` and `group_id` (`nat:2611-2634`).

- **Key.** If any row of the exposure carries an `experiment_id`, only rows whose key is this experiment's name count; a row without a key is then dropped. If none does, all rows count (`nat:2676-2687`). This holds for enrollment and trigger events alike (`nat:2576-2597`).
- **Day.** The day of an event is the date of its UTC time plus the experiment's fixed offset (`bld:304-326`). A declared start or end without a time zone is already a local day (ran: `directed.warehouse_enrollment`, `day_boundary`).
- **Enrollment.** Rows without a unit or a time are dropped, then rows whose day is before the start day or after the end day; both end days count, at any hour (`bld:348-389`, `bld:392-434`). A unit is **valid** when its remaining rows name exactly one arm and none lacks an arm. Its enrollment is the earliest row, and its cluster is that row's.
- **Invalid units.** Mixed: units with two or more arms. Unassigned: units with a row without an arm. A unit can be both and is counted in both (`bld:469-554`). Under `on_mixed_assignment="error"`, the default, any such unit refuses every read (`qint:112-155`); `"warn"` and `"exclude"` put the totals under the accounting labels when they are not 0 (`nat:6762-6777`). No accounting entry is ever added to triggered counts (`nat:5993-6005`).
- **No match.** If nothing is enrolled and nothing invalid, the exposure's rows carry keys, and none is this experiment's, `srm`, `health_check` and `unit_counts` refuse (`nat:2689-2709`).
- **Triggered.** Valid units with a trigger event at or after their enrollment time and at or before the cutoff, both ends included; the anchor is the earliest such event and the arm is the enrollment's (`bld:437-466`). Needs a declared trigger, then snapshot evidence (`nat:1050-1064`), then valid assignments.
- **Rates.** Triggered over enrolled units per arm, never clusters (`nat:5937-5943`).
- **History.** Days are enrollment days, or first-trigger days. Every observed day is crossed with every observed arm, a quiet arm with 0; sorted by day, then arm; the cumulative count runs per arm. Columns `experiment_id, ds, group_id, n_daily, n_cumulative, analysis_population` (`bld:654-695`, `nat:6031-6058`). A clustered experiment refuses.
- **Clusters.** Distinct cluster labels per arm among valid units; for the triggered population among triggered units, with the unit counts beside them (`nat:5977-5989`, `bld:557-599`).
- **Metrics.** Those its plan names, in any role (`mod:3033-3040`).
- **Edges.** For each feed behind the metric (a ratio has two): with a watermark, the day of `min(cutoff, watermark)` minus one day; without, the day of the cutoff itself; both capped at the observation end, else the experiment end. The observed edge is the smallest over the feeds. The finalized edge equals it when every feed has a watermark, else none (`nat:2761-2791`, `pub:150-166`).
- **Feeds**, each (kind, name) once, in this order (`nat:2834-2890`): the assignment exposure, the trigger, each metric's facts, the uptake fact, an observational design's covariates (this last one read, not run). A fact gives kind `native_feed` and its source's name with that source's watermark. A query gives `native_sql_assignment` or `native_sql_trigger`, the exposure's name and no watermark.
- **Cutoff and identity.** The snapshot evidence's cutoff as ISO text. Identity: `study_id`, `artifacts: []` and, with evidence, `source_snapshot_evidence` holding `observation_cutoff_ts` and `complete_through_by_feed` as ISO texts (`sid:55-68`).

### 1.5 A published artifact

It answers like the warehouse it was published from, limited by the extensions published with it (`asrc:839-852`). Measure statistics bring the trigger population with them.

| Extension | Adds |
|---|---|
| none | assigned units per arm, without accounting totals (`asrc:2399-2402`); `unit_counts()` itself is refused |
| `assignment_counts` | `unit_counts()` and the accounting totals |
| `trigger_population` with `assignment_counts` | triggered counts and rates |
| `trigger_population` | the cutoff, and a feed of that kind named `trigger_population` |
| `trigger_measure_stats` | edges for its metrics, and a feed per metric, named by its kind (`art:2485-2523`, `art:2525-2594`) |
| `cluster_identity` | cluster counts; without it `srm` on a clustered artifact is refused (`cluster.artifact`) |
| assignment rows, from a declared ledger | the assigned history; the triggered one stays refused (`art:1269-1273`; `directed.artifact_history`) |

The watermark of both feeds is the one the source's feeds were published with (ran where all feeds share one).

### 1.6 A switchback table

Order laws hand over nothing to test. Under one coin per window the counts are the treated and control windows of the whole schedule, units that no estimate uses included (`ai:210-231`): each unit's windows are separate draws, or, when all units share one schedule, each window counts once (`swb:2145-2163`; `directed.window_law_shared_block`). `srm` on any switchback refuses, `unit_counts`, rates and history refuse as in §1.2, and a schedule with too few windows per arm refuses when it is bound (ran: `switchback.window_law`).

## 2. The calculations

### 2.1 The sample-ratio test

`sample_ratio_mismatch(counts, expected, alpha=0.001, *, inference="always_valid", grain="unit", unit_counts=None)`. Independence is one unit or, at cluster grain, one cluster. The null is that each assignment is an independent draw with the known shares `π`. Blocked, adaptive, dependent, quota, exact-balance, without-replacement, ramped or reset streams do not meet it, and a triggered subset that treatment can affect says nothing about assignment (`guide:17-31`, `dg:289-299`). The code tests none of this; the declared scheme stands for it (§4.1).

1. Take the accounting entries out of `counts`, truncated to whole numbers (`dg:325-329`).
2. Give every arm of `expected` that was not observed a count of 0 (`dg:254-262`). `k` is the number of arms after this.
3. Shares: `m = max w`, `s = fsum(w_a / m)`, `π_a = (w_a / m) / s` (`dg:365-367`). Weights of any scale are allowed.
4. `e_a = π_a · n`; `X² = Σ (n_a - e_a)² / e_a`, added in arm order, declared arms first (`dg:377-383`).
5. `fixed_p_value = sf(χ²(k-1), X²)` (`dg:386-389`).
6. `log_e_value = lnΓ(k) - lnΓ(k + n) + fsum_a( lnΓ(n_a + 1) - n_a ln π_a )` (`dg:265-278`; §12.1).
7. Alarm `is_srm`: always-valid, `log_e_value >= -ln(alpha)`; fixed, `fixed_p_value < alpha`. The first includes equality, the second does not (`dg:390-395`; `directed.threshold_boundaries`).
8. `min_expected_count = min e_a`; `low_expected_count` when it is below 5 (`dg:384`).

Both statistics are reported in both modes; `inference` only says which one decides. Nothing is carried between looks: the e-value is that of the current counts and may fall below an earlier alarm (ran: `state.cumulative_looks`). `grain` and `unit_counts` are labels and context; they change no number (ran: `srm.grain_and_unit_counts`).

### 2.2 Credible bands of an arm's share

`allocation_posterior_bands(rows, *, credible_level=0.95, prior=(1, 1))`. Each row has a day, an arm and a cumulative count, both keys turned into text. Descriptive: no test and no flag.

`n_total` is the sum over the rows of the same day. With prior `(a0, b0)`: `a = a0 + n`, `b = b0 + (n_total - n)`, `mean = a / (a + b)`, `q = (1 - level) / 2`, `lower = ppf(Beta(a, b), q)`, `upper = isf(Beta(a, b), q)` (`dg:785`, `dg:836-845`). One band per row, in input order.

### 2.3 Missing values by arm

For each metric declared `missing="skip"` on a unit summary without a cluster (`fv:1807-1839`); a daily panel refuses that declaration (ran: `directed.missing_values_kinds`, `panel`). A unit is missing when the metric's column, or either column of a ratio, is null or NaN. Over the arms that hold units, the 2 × k table of missing and present units; expected cell = row total × arm units / all units; `X² = fsum (o - e)² / e` over the `2k` cells, no continuity correction; `p = sf(χ²(k-1), X²)` (`dg:431-448`). There is no test (none, not 1) with fewer than two arms, nothing missing, nothing present, or a smallest expected cell **below 5**. A warning at `p < 0.001` (`fv:284`, `fv:1842-1862`). The result does not change.

### 2.4 Which CUPED cells compare their covariate

| Cell | Test | Where shown |
|---|---|---|
| fixed horizon, one covariate, unit grain: means, conversions, ratios; each treated arm against control; as decision or sensitivity method | §2.5 | advisory and warning (`eng:1312-1346`, `eng:2393-2397`) |
| the same under an encouragement design | §2.5, once for the assigned effect and once for the complier effect, same test | two warnings (`enc:1684-1714`) |
| each breakout segment | §2.5 on the segment's units | advisory on the segment's row; the warning once or twice (§10) |
| several covariates or a categorical one, fixed horizon | §2.6, on the two arms compared only | advisory and warning (`eng:1288-1309`, `cupt:162-182`) |
| a registered asymptotic look | §2.7 | advisory only, no warning (`seq:259-326`) |
| declared cluster | none: CUPED refuses there (ran: `directed.balance_where_checked`, `clustered`) | |

Values are those the adjustment uses, after any fill of missing ones. The level is `0.001` in all three (`dg:451-454`), and the estimate, interval and decision are never changed. Daily cells are tested on their own data too (`vr:845-846`; read, not run).

### 2.5 One covariate: Welch's t

With `v` the sample variances (n - 1): `s_t = √(v_t/n_t)`, `s_c = √(v_c/n_c)`, `SE = hypot(s_t, s_c)`, `d = mean_t - mean_c`, `t = d / SE`. Degrees of freedom with `A = (s_t/SE)²`, `B = (s_c/SE)²`, both divided by the larger: `(A + B)² / (A²/(n_t - 1) + B²/(n_c - 1))` (`arm:411-432`). `p = 2 · sf(t_df, |t|)`. Flagged when `p < 0.001` (`dg:500-525`).

No test when an arm has fewer than 2 units or `SE = 0`. When `t` is past the float range it is recorded as null with reason `past_float_range`, `p` is 0 and the cell is flagged (ran: `balance.cuped_covariate`, `difference_past_float`). When any other number of the advisory is not finite, neither advisory nor warning is given (`eng:1277-1285`).

Beside the test the advisory carries numbers of the CUPED unit: the coefficient `θ = Σ_a cov_a(x, y)/n_a ÷ Σ_a v_a/n_a` over arms with `v_a > 0` (`cups:404-447`), and the move `θ · d`. For a ratio, the two coefficients and no move; for a complier effect, `θ · d` and that over the raw difference in uptake.

### 2.6 Several covariates: Hotelling's T²

Columns: each numeric covariate; one 0/1 column per category level but one; one per missing-value indicator. Let `p` be their number, `ν = n_c + n_t - 2`, `S` the two arms' centred cross products added and divided by `ν`, `d` the difference of means. `T² = n_c n_t/(n_c + n_t) · dᵀS⁻¹d`; `F = T²(ν - p + 1)/(p ν)`; upper tail of `F(p, ν - p + 1)`; flagged below 0.001 (`dg:568-598`). Any columns spanning the same space give the same `F`.

Computed by scaling `S` to unit diagonal, a Cholesky factor, and the squared length of the solved difference. No test when an arm has fewer than 2 units, `ν - p + 1 < 1`, a number is not finite, a column has no spread, the factor fails, or its smallest squared diagonal is at most `p · 2⁻⁵²`. Of these exits only the regular one is reached by a call; near singular fits are dropped or refused earlier by the CUPED unit (read, not run).

### 2.7 One covariate at a sequential look

With exact sums over the look's units: `d`, each arm's sum of squared deviations `S_a`, `V = S_t/n_t² + S_c/n_c²` (divisor `n`, not `n - 1`), `N = n_c + n_t`. It crosses when `d² > K · V`, compared exactly, with `K = (1 + λ/N)(ln(1 + N/λ) - 2 ln 0.001)` and `λ = 1/ρ²` (`dg:601-636`, `am:164-170`; §12.3).

`ρ` is the tuning the cell was registered with: `ρ = √(r/N*)`, `r` the root of `r - ln(1 + r) = -2 ln α_cell`, `N*` the plan's expected size, 5,000 by default (`regs:738`, `am:190-214`). For the last digit: `α_cell` is the exact value of the float (0.05 is 3602879701896397/2⁵⁶), and `ln α` is the log of its numerator minus the log of its denominator. It belongs to the sequential unit. The ready count is 2 (`regs:744`).

No test when an arm has fewer than 2 units, when both `S_a` are 0, or when the cell itself has no inference at this look (`seq:269-289`). The advisory shows `standard_error = √V`, `statistic = ±√(d²/V)`, `boundary = √K`, each root of an exact ratio, and `count = N`. If one of these is past the float range there is no advisory (`seq:290-306`; ran: `directed.balance_sequential_edges`, `past_float`).

### 2.8 Assignment integrity

What `run` records and `health_check` consults. `α = 0.001`, always-valid. The first line that applies decides (`ai:234-376`):

| Condition | status | code | observed | context |
|---|---|---|---|---|
| observational design | `not_applicable` | none | as given | empty |
| no arm design (an order switchback) | `unsupported_assignment` | `integrity.switchback_assignment_law` | as given | empty |
| triggered population | `not_checked_missing_counts` | `integrity.triggered_population_not_checked` | none | `allocation_scheme`, `reason: post_assignment_selection` |
| no scheme | `not_checked_missing_declaration` | `integrity.allocation_scheme_missing` | as given | `allocation_scheme: null` |
| scheme not `independent` | `unsupported_assignment` | `integrity.allocation_scheme_unsupported` | as given | `allocation_scheme` |
| no shares | `not_checked_missing_declaration` | `integrity.allocation_missing_or_nonconstant` | as given | empty |
| no counts | `not_checked_missing_counts` | `integrity.counts_missing` | none | empty |
| arm counts sum to 0 | `not_checked_missing_counts` | `integrity.counts_missing` | empty mapping | empty |
| otherwise §2.1 | `failed` or `not_rejected` | none | tested counts | `allocation_scheme`, `log_e_value`, `unassigned_units`, `mixed_assignment_units` |

`construction` is `always_valid` with `alpha` 0.001 on the last line; `none` with no alpha elsewhere. `expected` is the declared weights as written, normalised only on the last line. `expected` must hold finite numbers, or the result cannot be built (`decl:147-157`).

**Counts `run` gives it** (`dsc:235-270`): assigned population and not observational, else none. The source's assignment counts if it has them (a warehouse or an artifact: clusters when clustered, with accounting labels); else cluster counts, without labels; else unit counts. A capability refusal of the counts reads as "no counts"; any other is raised. `run` first refuses arms outside the declared shares and an experiment without enrolled units.

**Switchbacks** (`csc:225-253`). Fixed counts: `not_applicable`; context `randomization_law: fixed_count`, `treated_periods` and `treatment_probability` (count over periods; per arm if declared so), `periods_per_cycle`, `order_draws` (unit-cycles, or cycles when shared) (`ai:44-77`). One coin per window: §2.1 on the windows of §1.6 against `{control: 1 - p, treatment: p}`; context `randomization_law: bernoulli_window` and the three counts above (`ai:80-82`, `ai:210-231`). Several arms: one result per treated arm in label order, each on that pair's windows with `p = p_a/(p_a + p_0)`, `p_0 = 1 - Σ p` (`swb:1230-1234`).

**Here a trigger leaves the check standing** (`increment/sample_ratio.py`, `check_all`). It cannot change who was assigned, so all assigned units are tested as without it. Where they fit, the units it picked are tested by the same rule, on their total and at the same `α`: a mismatch among these alone blocks with a reason of its own, `trigger_mismatch`. Two checks may fail a sound experiment in up to 2 of 1,000.

### 2.9 A trigger must fire in every arm

`run` on the triggered population and `planning_baseline` refuse when any arm's rate is exactly 0, naming the silent arms and all rates rounded to 4 decimals: a trigger that fires in one arm only is the treatment (`ti:14-31`). `srm` and `health_check` do not apply this rule.

## 3. Metric kinds

The counts do not depend on metrics. Metrics matter in three places only: the edges of §1.4, the columns of §2.3 (one per mean or conversion, two per ratio), and §2.4 (means, conversions and ratios; other kinds take no covariate).

## 4. From counts to a result

### 4.1 `srm(experiment, reader, *, expected, alpha, inference, population)`

In this order (`sd:118-164`, `rs:69-130`, `rs:147-173`):

1. The reader must be open and belong to the experiment (`bind:553-558`).
2. A switchback refuses. An unknown population refuses.
3. Triggered only: the source must offer triggered counts.
4. Assigned only: an observational design returns `NotApplicable`.
5. The target is `expected`, else the design's shares. Without either: refuse, `integrity.allocation_scheme_missing` when no scheme is declared, else `integrity.allocation_missing_or_nonconstant`.
6. Assigned and always-valid only: a scheme other than `independent` returns `NotApplicable`, its reason beginning with `integrity.allocation_scheme_missing: ` or `integrity.allocation_scheme_unsupported: `. A given `expected` does not lift this. The triggered population skips this step.
7. The shares are checked: §7.1 rows 4, 5 for empty shares, 6, 7 and 8.
8. The counts are read, and declared arms filled with 0.
9. §2.1, at unit grain. When clustered: clusters are tested, with the accounting totals of the units, `grain = "cluster"` and the filled unit counts as context. For the triggered population the grain is the source's.

`alpha`, `inference` and undeclared arms are checked only in step 9, so every earlier refusal comes first (ran: `directed.moments_counts_edges`, `counts_missing:*`).

`unit_counts`, `trigger_rates` and `allocation_history` return the reader's answer as it is.

### 4.2 `health_check(experiment, reader, *, expected_allocation=None)`

One report from one pinned snapshot. There is no overall verdict. Six kinds of check, in this order; within a kind by population, metric, feed, an absent one sorting as empty text (`hc:34-41`, `hc:174-181`):

| Check | Population | When available: conclusion | Otherwise |
|---|---|---|---|
| `assigned_allocation` | assigned | `warning` if the alarm, `low_expected_count`, unassigned units or mixed units; else `not_rejected` | below |
| `triggered_balance` | triggered | the same | below |
| `trigger_rates` | triggered | `descriptive`, with `rates` | the reader's refusal: `unavailable` |
| `trigger_maturity`, one per metric | triggered | `descriptive` with a finalized edge, else `warning`; context `observed_edge`, `finalized_edge` | the reader's refusal: `unavailable` |
| `feed_completeness`, one per feed | triggered | `descriptive` when the feed has a watermark | `unavailable`, no code; one check without feed or kind when the source retains no certificates |
| `trigger_assumptions` | triggered | always `descriptive`; states what is assumed | |

Without a declared trigger the last five are `not_applicable`, once each, whatever was passed (`hc:156-165`).

- **Allocation checks** are §4.1 at its defaults with `expected = expected_allocation`. Before the assigned one, §2.8 is asked without counts, `expected_allocation` standing in for the shares when the scheme is `independent` and no shares are declared (`hc:261-302`). Any answer but "counts missing" ends the check: observational is `not_applicable`; the rest are `unavailable` with that code and context.
- **A refusal inside a check** makes it `unavailable` with the refusal's code and context when it is about capability, or when no unit is counted (`estimation.diagnostics.total_observed_count`). Every other refusal is raised to the caller (`hc:323-354`).
- **Context** of an available allocation check: `grain`, `observed`, `expected`, `unassigned_units`, `mixed_assignment_units`, `low_expected_count`; the whole test is in `srm` (`hc:362-383`).
- **A switchback**: `unavailable` with `integrity.switchback_assignment_law`; under one coin per window §2.8's result, `warning` when it failed, context its context with `observed` and `expected`, and no `srm` (`hc:192-260`).
- **Feed label**: the feed's name, or its kind when it has none; `:metric` appended when it is about one metric (`hc:462-498`). Context `evidence_kind`, `watermark` as ISO text or none.
- **Family guarantee** of a registered triggered plan: none without secondaries; `finite_sample` when every secondary is a conversion under the always-valid law; else `asymptotic_sequential` (`fam:457-477`; `directed.trigger_family_guarantee`).
- **Cutoff**: the source's own, ISO text; for an artifact the one published with the trigger population, so none without it (`ev:630-667`).

## 5. State between calls

### 5.1 Nothing is carried

No call saves or registers anything; a sequence of looks is the caller's (§2.1, step 7). A warehouse is read again at every call and an artifact's tables are checked at every read (ran: `state.health_snapshots`, `state.artifact_tables`; the check is the artifact unit's).

### 5.2 The snapshot id

`"sha256:"` and the hex digest of the canonical JSON of `{"source": identity, "cutoff": cutoff, "health_evidence": [check, ...]}` (`src:79-103`).

- Each `check`, in report order, has its ten fields (§13) with `srm` spelled out in all fifteen of its fields, and its context without `reason`, `route`, `description`, `risk`, `counterfactual_trigger_invariance`, `trigger_order_stationarity`, `no_effect_before_trigger`, `triggered_look_predictability`, `family_guarantee_status` (`hc:45-66`).
- A number that is not finite becomes `{"$nonfinite_float": "nan" | "inf" | "-inf"}`.
- Canonical JSON (`can:28-165`) is that of RFC 8785: UTF-8, no spaces, keys sorted by UTF-16 code units, texts not escaped to ASCII, numbers as ECMAScript prints them (`23.0` is `23`, zero is `0`, exponents below `1e-6` and from `1e21`). An integer of size 2^53 or more has no form (defect 2).

The id therefore changes with the checks' numbers and codes, the cutoff and the source's name, not with outcomes. An artifact's identity holds random publication ids, so its id differs from run to run.

### 5.3 The saved form of a report

`ExperimentHealth` and `HealthCheck` go to JSON and back unchanged; a statistic that is not finite is written with the marker above and restored (`hm:85-118`; `directed.health_nonfinite_statistic`). An unknown marker is a `ValidationError`.

## 6. Unavailable results

| Where | What is missing | Recorded |
|---|---|---|
| `srm`, assigned | the whole result | `NotApplicable(check="srm", reason)` (§4.1 steps 4 and 6) |
| health check `unavailable` or `not_applicable` | `conclusion`, `srm`, `rates` | `code` or none; always a `reason` in the context |
| integrity not tested | `alpha`, `log_e_value` | status and code (§2.8) |
| `trigger_maturity` | `finalized_edge` | null, conclusion `warning` |
| covariate balance past the float range | `statistic` | null, `statistic_unavailable_reason` |
| missing by arm, balance not testable | everything | silence: no warning and no note |

## 7. Refusals

"Validity" protects a statistical claim; "hygiene" is input checking. In rows 1 to 22 the code begins with `estimation.diagnostics.` and the class is `InvalidRequestError`, unless said. Every row was run except where marked.

### 7.1 Direct counts and shares

| # | Condition | Kind | Code | Protects | Seen in |
|---|---|---|---|---|---|
| 1 | not `0 < alpha < 1` (NaN included) | argument | `alpha` | hygiene | `srm.alpha` |
| 2 | `inference` not `always_valid` or `fixed` | argument | `inference_always_valid` | hygiene | `srm.refusals` |
| 3 | an arm count with `float(n) != int(n)` | data | `counts_whole_unit` | hygiene | `srm.refusals` |
| 4 | an accounting label among the shares | argument | `expected_allocation_contain` | validity | `srm.accounting_labels` |
| 5 | an observed arm without a share; or empty shares in the source-bound calls | argument | `expected_keys_do` | validity | `srm.refusals`, `refusal.srm_arguments` |
| 6 | a share not finite | argument | `every_expected_share_finite` | hygiene | `srm.refusals` |
| 7 | a share `<= 0` | argument | `every_expected_share_positive` | validity | `srm.refusals` |
| 8 | a normalised share rounds to 0 | range | `expected_share_normalization` | hygiene | `srm.refusals` |
| 9 | fewer than 2 arms after the fill | data | `need_least_groups` | validity | `srm.refusals` |
| 10 | counts sum to `<= 0` | data | `total_observed_count` | validity | `srm.refusals` |
| 11 | a negative arm count | data | `counts_non_negative` | hygiene | `srm.refusals` |
| 12 | no shares given | argument | `predeclared_allocation_support` | validity | `srm.refusals` |
| 13 | always-valid without shares, bound calls | argument | `always_srm_predeclared` | validity | read, not run: §4.1 step 5 refuses first |

Order in `sample_ratio_mismatch`: 1, 2, 3, 4, 5, 9, 10, 11, 12, 6, 7, 8. In the source-bound calls 4, 5 (empty shares), 6, 7, 8 come before the counts are read, the rest after.

### 7.2 Bands

| # | Condition | Kind | Code | Protects | Seen in |
|---|---|---|---|---|---|
| 14 | not `0 < level < 1` | argument | `credible_level` | hygiene | `bands.credible_level` |
| 15 | prior `a0`, then `b0`, not finite and positive | argument | `prior_alpha_finite`, `prior_beta_finite` | hygiene | `bands.prior` |
| 16 | `(1 - level)/2` rounds to 0 or 0.5 | range | `credible_level_too` | hygiene | `bands.credible_level` |
| 17 | a table lacks a needed column | data | `counts_missing_columns` | hygiene | `bands.refusals` |
| 18 | a count not whole, then negative, row by row | data | `n_cumulative_whole`, `n_cumulative_non` | hygiene | `bands.refusals` |
| 19 | more than one `experiment_id` among rows that have the key | data | `allocation_posterior_bands` | validity | `bands.refusals` |
| 20 | a day and arm twice, compared as text | data | `duplicate_ds_group` | validity | `bands.refusals` |
| 21 | the upper bound is not finite | range | `estimation.tails.unresolvable` | hygiene | `directed.bands_tail_unresolvable` |
| 22 | not `0 < lower <= upper < 1` | range | `allocation_band_ds` | validity | `bands.numeric_edges` |

In this order. Rows given as mappings that lack a key give `KeyError`.

### 7.3 Source-bound calls

| Condition | Kind | Class and code | Protects | Seen in |
|---|---|---|---|---|
| closed reader; not a reader; reader of another experiment | argument | `kernel.run.reader_closed`, `.reader_required`, `.execution_unavailable` | hygiene | `refusal.reader_and_experiment` |
| `srm` on a switchback | unsupported | `CapabilityError` `facade.analysis.contrast_unavailable` | validity | `switchback.order_law` |
| unknown population | argument | `InvalidRequestError` `facade.analysis.invalid_population` | hygiene | `refusal.srm_arguments` |
| no target shares | argument | `CapabilityError` `integrity.allocation_scheme_missing`, `integrity.allocation_missing_or_nonconstant` | validity | `law.summary_grid` |
| the source lacks the operation | unsupported | `CapabilityError` `evidence.operation_unavailable` | capability | `path.summary` |
| no record of who was assigned when | unsupported | `CapabilityError` `evidence.assignment.identity_unavailable` | capability | `path.artifact` |
| cluster counts asked of a source without clusters | unsupported | `CapabilityError` `evidence.cluster_unavailable` | validity | `cluster.artifact` |
| moments without usable counts | data | `CapabilityError` `source.moments.assignment_counts` | validity | `state.moments_file` |
| triggered read without snapshot evidence | argument | `CapabilityError` `source.native.trigger_evidence_required` | validity | `trigger.no_snapshot_evidence` |
| mixed units, or only unassigned ones, under `error` | data | `InvalidRequestError` `query.integrity.mixed_assignment_units`, `.unassigned_assignment_units` | validity | `accounting.definitions`, `directed.warehouse_invalid_assignment` |
| no event carries this experiment's key | data | `InvalidRequestError` `source.native.experiment_key_unmatched` | hygiene | `directed.warehouse_enrollment` |
| a trigger silent in an arm (§2.9) | data | `InvalidRequestError` `query.integrity.trigger_arm_missing` | validity | `trigger.never_fires` |
| `assignment_diagnostic` on arms | unsupported | `CapabilityError` `facade.analysis.switchback_only` | hygiene | `directed.assignment_diagnostic` |
| a source without a design | argument | `readout.srm_source_declared` | hygiene | read, not run: such a source cannot be bound (`directed.source_without_design`) |

Order in a warehouse read: trigger declared, snapshot evidence, invalid units, the exposure's columns.

### 7.4 `health_check` and its models

`expected_allocation` that is not a mapping of pairs fails first, uncoded. Then, by the design: without a trigger and with no scheme, or one other than `independent`, the shares are never looked at; with a trigger the triggered balance checks them whatever the scheme; on scheme `independent` the assigned check does. A share that breaks rows 4 to 8 is raised, not reported. On scheme `independent` without declared shares a NaN share raises `ValidationError` before row 6.

| Condition (`hm:128-141`, `hm:173-202`) | Code |
|---|---|
| a check not available has a conclusion | `estimation.health.check.unavailable_conclusion` |
| it has an empty context | `estimation.health.check.unavailable_reason` |
| an available check has no conclusion | `estimation.health.check.available_conclusion` |
| `checks` is not a list or tuple | `estimation.health.experiment.checks_type` |
| checks not in the order of §4.2 | `estimation.health.experiment.stable_order` |
| a word outside a field's vocabulary; a missing or mistyped field | `model.field.literal`, `model.field.missing`, `model.field.type` |

All `InvalidRequestError`, hygiene, seen in `models.*`. Fields are checked before the rules between them, in the order written. Changing a field of a finished result, or giving `SRMResult` a value of the wrong type, is an uncoded `ValidationError`.

## 8. Missing data

| What is absent | Read as |
|---|---|
| an arm of the shares not observed | 0 units (§2.1) |
| an arm not triggered | 0 units, rate 0.0 |
| a day without enrollment in an arm that has some | 0 in the history |
| a day without any enrollment | no row |
| a unit's arm, unit id, event time, exposure date | §1.2, §1.4 |
| a completeness watermark | not certified: no finalized edge, feed `unavailable` |
| an outcome value | does not touch any count; §2.3 |
| a covariate value | as the CUPED fill leaves it (§2.4) |
| the accounting totals of a source that never had them | 0 (defect 10) |

## 9. Random procedures

None. The only random quantity met is an artifact's publication id (§5.2).

## 10. Reliability notes

| Code | Class | Condition | Context |
|---|---|---|---|
| `estimation.cuped.covariate_imbalance` | `IncrementRuntimeWarning` | §2.5, §2.6; as an advisory with severity `warning` also §2.7 | names, means, `difference`, `standard_error`, `statistic`, its reason, `dof`, `p_value`, `alpha`, `constant_arms` (arms whose covariate has no spread), and the CUPED numbers of §2.5. Joint: `covariates`, `statistic_kind: hotelling`, `statistic`, `numerator_dof`, `denominator_dof`, `p_value`, `alpha`. Look: §2.7 with `covariate` null |
| `frame.validation.metric_missing_differs_by_arm` | `IncrementWarning` | §2.3 | `metric`, `n_missing`, `n_units`, `p_value` |
| `low_expected_count` | a field | smallest expected count below 5 | |

A breakout segment's warning does not name the segment. It is raised a second time, identical, when the segment is selected and its deciding method has one covariate, because that cell is then estimated again for its adjusted interval (`best:4385-4460`; for several covariates read, not run; ran: `directed.balance_where_checked`, `one_segment_of_two` twice, `one_segment_not_selected` once).

## 11. Numerical care that changes outputs

Repeating the recomputation of all 109 calls with plain float64 in place of one step at a time (calls that move, largest relative change unless said; the snapshot id moves with any number it covers):

| Step | In its place | Moves |
|---|---|---|
| upper tails (`sf`, `isf`) | `1 - cdf`, `ppf(1 - q)` | 69 calls. Every p-value below about 1e-16 becomes 0 (`1.7e-26` in `directed.snapshot_number_formats`); an upper band bound by up to 4e-6; `credible_level` one step below 1 is refused |
| shares scaled by the largest, `fsum` | divide by a running sum | 5 calls: last digit of a share (`3:2` gives 0.6 for 0.6000000000000001), `X²` and p by 4e-15, a residue of `1.1e-30` becomes 0; shares near `1.7e308` overflow and are refused |
| `fsum` of the e-value's terms | a running sum | 27 calls: absolute error only, 1e-13 at ten thousand units; at `10^15` units 0.0 becomes -4.0 |
| exact means and sums of squares, §2.5 | two passes in floats | 3 calls: 1.7e-15; with a covariate offset of `1e12`, 1.6e-11 on `t` and 1.3e-9 on p |
| `hypot` in §2.5 | `√(a² + b²)` | 2 calls: 9e-15 on p |
| exact sums of a look, §2.7 | floats | 3 calls: 6e-16 |
| exact comparison of a look | floats | no conclusion changes; one call fails, a square past the float range (`past_float`) |
| the boundary's logarithms, §12.3 | `math.log` | nothing |
| `fsum` in §2.3 | a running sum | nothing |

**The e-value is already plain floats** and loses digits as a difference of large `lnΓ` values. Against 80-digit arithmetic the absolute error is 5e-12 at 10⁴ units, 7e-10 at 10⁶, 2e-8 at 10⁸, 2e-6 at 2·10⁹, 0.007 at 2·10¹² and 6.6 at 2·10¹⁵. To match today's digits, keep the formula and the order of §2.1 step 6.

Last digits depend on: `math.lgamma` and `math.log` of the C library; SciPy's `chi2.sf`, `t.sf`, `f.sf`, `beta.ppf`, `beta.isf`; for §2.6 also the BLAS Cholesky, so another choice of columns moves `F` by 1e-14 and its p by 2e-13. The CUPED unit's `θ` and its move differ in the last digit (4e-16) in the recomputation. Every other number reproduces bit for bit (SciPy 1.18.1, NumPy 2.5.4, Python 3.15.2).

## 12. Published procedures

### 12.1 The always-valid multinomial test

The Bayes factor of a uniform Dirichlet prior on the arm probabilities against the point `π`: Lindon and Malek, *Anytime-Valid Inference For Multinomial Count Data* (NeurIPS 2022, arXiv 2011.03567), with all prior weights 1. Integrating the multinomial likelihood over the simplex gives

`E = Γ(k) Π Γ(n_a + 1) / Γ(k + n) ÷ Π π_a^{n_a}`.

Under the null `E` is a non-negative martingale from 1 over cumulative prefixes of independent draws with constant `π`, so by Ville's inequality `P(E ever reaches 1/α) <= α`. Steps: §2.1, 6 and 7. The bound is on the largest `E` so far, so wherever the day of each unit is known the check takes that and not the last (`Arms.entered`; today takes the last), read at the end of whole days. A job may write one arm before the other, and on another clock those are two dates; so before the last day each arm counts as any number from what it had to what it had at the end of the next date, where that is one day later, whichever speaks least against `π`. That is never more than the `E` of the counts as they were, so the bound holds. The price is power: a share of 8% and then 12% is seen less often (`guides/looks.md`). It sees a share that moved and came back. Constants: `Γ(k)` normalises the uniform prior; the `+1` is its weight of 1 per arm. The threshold is compared on the log scale so that `1/α` cannot overflow. Check: counts 2, 1, 0 at equal shares give `E = 0.9`. The package names no source; the attribution is mine.

**The core bets otherwise** (`increment/sample_ratio.py`, `_evidence`). A flat prior spreads its bet over every possible split, so the more arms, the less of it lies near the plan: `E` starts from a deep loss, and four arms at chi-square p = 1.3e-8 stay below 1,000. Any prior that is fixed before the first unit gives a martingale from 1, and so does any average of them. The core takes

`E = 0.9 · mean_s D(π, s) + 0.1 · mean_{a, s} D((π_a, 1 - π_a), s)`, s = 16^0, 16^1, ..., 16^6,

`D(π, s) = Γ(s) / Γ(s + n) · Π_a Γ(s π_a + n_a) / (Γ(s π_a) π_a^{n_a})`, the Dirichlet prior with weights `s π`; the second part has one arm off and the others in their planned proportions, and is left out for two arms. `D` is computed as `Σ_a m_a ((1 + d_a) ln(1 + d_a) - d_a) - ½ Σ_a ln(1 + n_a / (s π_a)) + ½ ln(1 + n / s)` plus what Stirling's formula leaves, with `m_a = π_a (s + n)` and `d_a = (n_a - n π_a) / m_a`: no two large numbers are subtracted, up to 10^16 units.

*Which prior.* Compared where chi-square at 0.001, looked at once, finds 99%: 2 to 15 arms, equal or 95% in the first, 100 to 10 million units, one arm short, all arms off, half against half (`prior/power.txt`, 4,000 runs a case, one look). The flat prior finds 41% (15 arms: 16%), the core 88% (90%); steps of 4, a start at 16 and an end at 10^6 or 3 · 10^8 differ by a point at most. The tenth on one arm lifts a single short arm among 8 or 15 from 90 to 97% and costs the rest nothing that shows. The start at 1 is for few units: nobody in one of two equal arms is seen at unit 16, from 16 on at unit 27, by the flat prior at 14 (`prior/few.txt`). What is left to chi-square is the price of every look; no prior pays it.

*Sound data* (`prior/sound.txt`, 10,000 runs a row): at most 0.08% ever fail in looks from the first unit to 10 million; by day at most 0.01%, also with a job that writes an arm a date early. Ramps are found as before or more often. On the Upworthy archive (`prior/real.txt`): 52% for 40% of the 7,014 tests in the period reported as faulty, 12 for 5 of the 25,471 others.

*Between two days.* `E` is a mean of `Π (θ_a / π_a)^{n_a}` over `θ`, so it is convex in the counts for any prior, and has one least value over what each arm may have had. It lies where every arm has its planned part `t π_a` of some total `t`, or as near as it may. As `t` grows, arms cease to be bound or begin to be; between two such totals the free arms are the same, and the best `t` is what the bound ones hold over their planned share. With the small bet on one arm that is the least to within 1.6, against a solver on 20,000 random days with 2 to 6 arms (`prior/least.txt`): of 7,943 that the next day explains, 3 still fail, and 94 did when only the ends were tried. It errs to the strict side, where the bound holds.

### 12.2 Other tests

Pearson's chi-square for a multinomial and for a 2 × k table; the threshold 5 is the usual rule of thumb, called Cochran's in the code (`dg:103-108`). Welch's t with the Satterthwaite degrees of freedom. Hotelling's two-sample T² in its F form. Beta posterior of a binomial share, equal tails.

### 12.3 The boundary of §2.7

`K` is the squared normal-mixture boundary of Robbins with variance `ρ²`, on the number of units (`am:164-170`). It is rounded up: `ln(1 + N/λ)` from its upper bound and `ln 0.001` from its lower. A bound is made from a decimal logarithm of the exact fraction: divide rounding down (for the lower bound) or up, take the logarithm at 75 or more digits, and step to the next decimal outwards; `ln 1` is exactly 0 (`cert:223-287`). 60 digits are asked for and 15 are guard digits; near 1 more are added. The reported `√K` agrees with `math.log` in every saved call (§11).

## 13. Result fields

**`SRMResult`**: `inference` label; `chi2_stat` `X²`; `fixed_p_value`; `log_e_value`; `df` `k - 1`; `is_srm`; `alpha`; `observed` counts tested, declared arms filled; `expected` normalised shares; `unassigned_units`, `mixed_assignment_units` the accounting totals; `grain` `unit` or `cluster`; `unit_counts` units per arm beside a cluster test; `min_expected_count`; `low_expected_count`. The display names `inference`, `is_srm`, `observed`, `expected`, `chi2_stat`, `fixed_p_value`, `alpha`, `grain` always, `log_e_value` when always-valid, and the sparse flag and accounting totals when set (`dg:137-160`).

**`NotApplicable`**: `check`, `reason`.

**`AllocationBand`**: `ds`, `group_id` texts; `n`, `n_total`; `posterior_a`, `posterior_b`; `mean`; `lower`, `upper`; `credible_level`.

**`HealthCheck`**: `check`; `analysis_population`; `metric`, `feed` or null; `availability` `available`, `unavailable`, `not_applicable`; `conclusion` `not_rejected`, `warning`, `descriptive` or null; `code`; `context`; `srm`; `rates`.

**`ExperimentHealth`**: `checks`; `source_snapshot_id`; `source_cutoff`. Its display shows the number of checks and the other two.

**`IntegrityResult`** in `run`'s metadata: `status`; `analysis_population`; `construction`; `alpha`; `observed`; `expected`; `randomization_grain` (`unit`, `cluster`, or the switchback law's own); `code`; `context`.

**History table**: §1.4. **Warnings**: §10.

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/health.py`, the arm-size test in `increment/sample_ratio.py`. File names and line counts below are the proposal's.*

It serves three things of `docs/api.md`: `result.sample_ratio`, the arm-size part of `result.decision`, and `incr.health.check(data, spec)`.

One structure goes from "read the data" to "compute the row", filled by the reader of each unit:

```
Arms                      what was assigned, and what was planned
  counts                  arm -> units, or clusters when the design names a cluster
  units                   arm -> units, only beside cluster counts
  unassigned, mixed       whole numbers, or None: the source never knew
  shares                  arm -> planned share, normalised, or None
  scheme                  "independent", another word, or None
Feed                      name, complete_through or None
Trigger                   counts per arm, metric -> (observed day, finalized day or None), feeds
```

`check_arms(arms, alpha=0.001) -> SampleRatio` reads only `Arms`. A health report is a list of rows `check, finding, p_value, reason`, with `metric` and `feed` in full detail.

| Module | Holds | Lines (estimate) |
|---|---|---|
| `increment/sample_ratio.py`, core | shares, §2.1, `SampleRatio`, the untested reasons of §2.8 | 130 |
| `increment/health/balance.py` | §2.3, §2.5, §2.6 | 110 |
| `increment/health/check.py` | §4.2 as one table of checks, §2.9 | 170 |
| `increment/health/bands.py` | §2.2 | 70 |
| `increment/health/types.py`, `__init__.py` | rows and public names | 60 |
| **Total** | | **about 540** |

The estimates are judged from the recomputation script, where the rules measure: §2.1 113 lines, §2.2 109, §2.3 to §2.6 103, §2.8 116, §4.1 78, §4.2 214, and 116 for today's two report models, which the rows replace.

**What the core offers and what to ask of it.**

- `increment/errors.py` has the four refusal kinds of §7. The 13 share and count refusals fall to about 5 codes.
- `increment/frame.py` counts units per arm (`Summary`). *Ask:* unassigned units, clusters, and the arms before a metric's missing values are dropped.
- The sample-ratio test is needed by `analyze` for every result and by the decision, so it belongs to the **core**, not to this unit's folder; units may not import each other. *Ask:* the core owner takes `sample_ratio.py`.
- Balance (§2.5, §2.6) is asked by the CUPED unit and missing-by-arm by `analyze`; both only return a note for `result.notes`. *Ask:* a place in the core for functions that several units call, or let those units own them. §2.7 belongs beside the sequential boundary.
- The warehouse part of `increment/warehouse.py` would supply `Trigger`, feeds and mixed units; nothing of it exists there yet.

**What the proposed surface has no place for.** Bands, `allocation_history`, the fixed-look mode and its alpha, `expected` at call time, the snapshot id, and the three-way availability. If they are not carried a user loses the picture of shares over time, a p-value for one planned look, checking a split that was not declared, and telling "not asked" from "cannot be answered". `Randomized(allocation=)` must sum to 1 there; today any weights do. `finding` would read `consistent` or `mismatch`: a warning for sparse arms or unassigned units needs its own word. These are the owner's to decide.

**Where today's 2,600 lines go** (rounded):

| Lines | What | Essential? |
|---|---|---|
| ~560 | the six calculations (`dg:205-413`, `dg:416-448`, `dg:477-636`, `dg:751-874`) | yes; half is docstring and refusals |
| ~330 | result models, displays, JSON and copy hooks (`dg:82-203`, `dg:726-749`, `hm:59-235`) | fields and order; the hooks go with plain dataclasses |
| ~120 | refusal texts and warning prose (`dg:46-80`, `dg:639-723`) | conditions, not prose |
| ~385 | integrity (`ai`) | the table of §2.8; about 100 lines of switchback branches are called by nothing (`ai:85-121`, `ai:190-207`, `ai:264-301`) |
| ~540 | the health report (`hc`) | the table of §4.2; 60 are the dashboard's route |
| ~530 | source-bound calls and orchestration (`sd`, `rs`) | §4.1; the rest is docstring and the planning call |
| ~30 | the trigger rule (`ti`) | yes |

## 15. Today's known-truth checks (read, not run)

| Test | Truth | Check |
|---|---|---|
| `tdg:300-326` | exact enumeration of all paths of 12 fair assignments, alarm at `α = 0.05` | the chance of any alarm is 0.01171875, below 0.05 |
| `tdg:291-298` | the e-value 0.9 of counts 2, 1, 0, solved by hand | within 1e-12 |
| `tdg:868-894`, `tdg:896-912` | Hotelling in closed form; at one covariate the squared pooled t | within the test's tolerance |
| `te2e:98-157`, `te2e:395-409` | simulated experiments with the configured ratio, and with a broken one | few alarms, and an alarm in at least two thirds |

The first is the one to keep: exact, without a seed, and it tests the claim a user relies on.
