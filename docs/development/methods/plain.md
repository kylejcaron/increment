# Plain arm comparisons: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it compares each arm with control on a mean, a ratio or a conversion rate, once, at the end of the experiment; written so that it can be implemented without reading that code. This unit becomes the core that every other unit is built on, so §14 says which pieces are the core's. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/plain_old.json.xz` from raw inputs with a script that follows this note only (`pilot/evidence/plain/method/recompute.py` with `notebased.py`, `reading.py`, `lowlevel.py`; report `pilot/evidence/plain/reports/method.md`). "Ran" means today's package was run on that exact case (the saved call is named); "read" means the code was read and no saved call reaches it.

**File keys.** Under `increment/`: `eng` estimation/engine.py · `arm` estimation/armstats.py · `inf` estimation/inference.py · `var` estimation/variance.py · `tq` estimation/_student_t.py · `tails` estimation/_tails.py · `fh` estimation/_fixed_horizon.py · `res` estimation/results.py · `route` estimation/conversion_route.py · `ac` estimation/arm_contract.py · `fam` estimation/family.py · `mult` estimation/multiplicity.py · `diag` estimation/diagnostics.py · `bern` _bernoulli_moments.py · `fm` _frame_moments.py · `mp` _moment_plan.py · `fv` _frame_validation.py · `ms` _metric_specs.py · `fr` frame.py · `bld` builders.py · `dec` decision.py · `pa` _policy_alpha.py · `comp` compatibility.py · `sm` semantics/models.py · `des` semantics/design.py · `run` readouts/_run.py · `bind` _binding.py · `cfg` _analysis_config.py · `pln` plan.py · `xpl` _exploratory.py · `pas` readouts/_passes.py · `rnd` readouts/_randomized.py · `rsc` readouts/_randomized_scope.py · `dsc` readouts/_design_scope.py · `com` readouts/_common.py · `interp` _interpretation.py · `src` sources.py · `sumr` summaries.py · `imp` impute.py. Documents: `gqs` docs/guides/quickstart.md · `gmt` docs/guides/metric-types.md · `grr` docs/guides/reading-results.md · `gref` docs/guides/refusals.md · `drf` docs/reference/result-fields.md. Today's checks, cited in §15 only: `tcc` tests/estimation/test_cluster_coverage.py · `tcr` tests/estimation/test_cluster_ratio_coverage.py · `tfcr` tests/estimation/test_fcr_one_sided.py · `tfam` tests/estimation/test_family_coverage.py · `tabs` tests/estimation/test_abs_scale.py · `twit` tests/estimation/test_i13_independent_witnesses.py · `crp` calibration/ratio_precision.py · `crs` calibration/ratio_skew.py.

**Where the line is drawn.** In scope: one row per unit from a dataframe; per-arm summaries and exported moment rows of the same units; clustered units; triggered populations as far as the plain path accepts them; the roles, levels, margins and selection that a plain row depends on. Belonging to other units and described only where a plain row depends on them: the finite-sample conversion test (`conversion-exact`; plain adds the rule that chooses it, §3.3), the program verdict and the saved plan (`decisions`; plain adds §4.5), the assignment check (`srm-health`), covariates, caps, priors, quantiles, segments, day axes and sequential plans. How the warehouse builds its per-unit panel belongs to `warehouse_defs`; the rows it then gives were compared with §2 to §4 applied to the same units.

**Notation.** `n` units in an arm; `c` and `t` mark control and treatment. `fsum` is the correctly rounded sum of floats in any order; `F(x)` is the exact rational value of a float; `rnd(q)` is a rational rounded once to a float (an infinity past the float range). `eps = 2^-52`, `u = 2^-53`. `T(p, v)` is the upper-tail Student-t quantile (§12.1), `Z(p)` the Normal one. `alpha` is the level a test is run at; `alpha_eff` is `alpha` for a two-sided test and `2·alpha` for a one-sided one (`fh:54-59`).

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| Without an absolute standard error "`stat_sig` is `False`" (`gmt:723-731`) | The only such unclustered cell is one where both arms are constant. It fails as a whole: `failure_code = estimation.engine.lift_guard`, and `stat_sig` and `p_value` are null (`eng:2139-2140`) | ran: `directed.guardrails_without_lift.both_constant.margin_abs` |
| "Whole-window families refuse for any cell without evidence, including a missing control arm" (`gref:171-172`) | A cell with no uncertainty on any scale, and an arm whose values are all missing, stay in the family as sure non-rejections; only other failures refuse the run (`mult:30-46`, `fam:337-362`) | ran: `directed.secondary_with_a_failed_cell.both_constant.secondary`, `.no_value.secondary` give a result; `.one_value.secondary` refuses |
| The missing-by-arm warning comes "when missing shares differ" (`gqs:96-97`) | Only for `missing="skip"`, unclustered, with every expected count at least 5 and a chi-square p-value below 0.001 (`fv:284`, `fv:1836-1853`, `diag:416-448`) | ran: `advisory.missing_differs_by_arm` (`a_few_in_treatment`, `zero_policy`, `clustered` are silent) |
| "Available arm unit counts and raw means appear as `n_control`, `n_treat`, `mean_control`, and `mean_treat`" on a lift row (`drf:1174`) | A mean row whose lift is withheld because an arm mean is not positive loses all four, though both arms have them; a ratio row keeps them (`eng:2981-2991`, `eng:2142-2151`) | ran: `unavailable.nonpositive_mean`, `unavailable.ratio` |
| The recovered-guardrail example ends with "the guardrail's test rejects" and says no more (`drf:1352-1356`) | The program verdict of that example is `not_evaluated`, because its primary declares no direction | ran: `doc.result_fields_guardrail_recovered` |
| `level` is "the central equivalent"; a selected secondary "keeps its open side at a different `level`" (`drf:980-985`) | A selected one-sided bound is cut at the family level `f`; the row says `level = 1 - f` when unclustered and `1 - 2f` when clustered (§4.4) | ran: `directed.secondaries_reissued.greater`, `.greater_clustered` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on today's package). The first twelve were found by the reference lane and are described in its report; they are named here so that this list is complete.

1. A ratio that is the same in every unit of an arm gets a standard error of about 4e-9 and a p-value of 5e-300 (`unavailable.ratio.constant_ratio_both_arms`; cause in §11). Mended in `incr`: §11 has its rule.
2. A moments file with edited numbers is read without complaint (`state.moments_edited`). The only consistency test is that no sum contradicts another (§5.2).
3. A level below the tail's reach refuses the whole run (`plan.alpha_values`).
4. Codes named for other features are raised on this path (§7, column "code").
5. Outcomes near 1e160 refuse the run; near 1e-300 a mean reads as constant and a ratio refuses the run; neighbouring integers above 2^53 read as constant (`numeric.scales`, `numeric.large_integers`).
6. Ordinary mistakes with uncoded errors (sixty saved ones; §7.5).
7. Requests accepted that one would expect refused: `metrics=[{"name": "revenue"}]`, a one-arm allocation, `alpha="0.05"`, `intervention_grain="store"`, numeric text as an outcome, an empty-text arm label.
8. `run(metrics="revenue")` reads the text letter by letter.
9. `Method.unadjusted()` is called `naive` in its own fields and `unadjusted` on rows.
10. The guide's guardrail example gives no verdict (table above).
11. A clustered mean with a negative control reports a lift of -2.0 where the unclustered path withholds it (§6.2).
12. A moments file that was read cannot be exported again.
13. **The same plan means different things by entry point.** Plan `primary: revenue` with three metrics declared: a dataframe makes the other two secondaries, selected together (`dec:885-903`); definitions leave them out of the result (`dec:904-911`) unless `run(exploratory_metrics=)` names them, and then report them unadjusted (ran: `directed.metrics_left_out_of_the_plan`, `directed.metrics_added_without_a_role`).
14. **A blocked mean row loses its counts and means** (table above); a row blocked by a constant arm or a noisy mean keeps them.
15. **Its reference label is wrong.** Every row without a lift says `reference_kind = "normal"` with no degrees of freedom, while its decision used Welch's t, recorded in `abs_reference_kind` and `abs_reference_df` (`eng:3189-3193`; ran: `unavailable.nonpositive_mean`).
16. **A clustered row with zero relative variance shows a lift and also a failure code** (`failure_code = evidence.p_value.unavailable`, `stat_sig` null, `lift` 0.1) (ran: `cluster.unavailable.constant_within_arms`).
17. **A clustered guardrail with an absolute margin has a verdict and no p-value on its row** (`p_value_reason_code = estimation.results.lift.p_value_cluster_robust_null_abs`, `res:3264-3274`), while the verdict comes from the row's own interval (ran: `directed.cluster_guardrails.margin_abs_0.5`).
18. **The level a primary gets ignores a declared arm nobody was enrolled in.** With three arms declared and two seen, the primary is tested at 0.05, not 0.025 (`rnd:229-233`; ran: `design.allocation_shares.declared_arm_unobserved`).
19. **A one-sided level of a half or more is refused by two codes at two moments**: when binding, if one metric's share reaches 0.5 (`dec:356-357`), else at `run`, whenever the plan's level does (`ac:190-191`) (ran: `directed.one_sided_half_alpha`).
20. **A two-sided plan at level 0.5 or more is refused once it has a guardrail**, because guardrails are one-sided (ran: `directed.one_sided_half_alpha.guardrail_of_a_two_sided_plan`).
21. **Damaged assignment counts in a moments file are dropped silently**: the arms seen in the rows stand in and `roster_complete` turns false (`src:490-512`, `src:578-596`; ran: `directed.moments_rows_refused.counts_garbled`). A repeated key in the same text refuses.
22. **The skew check says a denominator's third moment was not carried when it overflowed.** Cubed residuals of both signs past the float range sum to NaN, which reads as absent (§1.4; ran: `directed.denominator_third_moment.scale_1e+110`).
23. **Zero relative effect, disconnected set.** With a control mean near zero relative to its noise, a clustered row has a p-value and a verdict but no interval on the row (`lb`, `ub` null, no reason column says why); only the set's `geometry` tells. The same data one-sided gives p = 0.09 where two-sided gives 0.0008 (ran: `directed.cluster_set_shapes.far`).
24. **One bad arm stops everything when clustered.** An arm with one unit costs its own cells only; an arm with one cluster refuses the whole run (ran: `unavailable.few_units`, `cluster.shapes.one_cluster_per_arm`).

## 1. The data

### 1.1 Ways in

| Way in | What it holds | What this unit reads |
|---|---|---|
| `from_frame(df, shape="summary")` (`bld:857`, `fr:1172`) | one row per unit: polars, pandas or pyarrow, eager | §1.2 to §1.4 |
| `from_frame(df, shape="panel")` | one row per unit and day | the exact per-unit sum of each column over days (`fm:1739-1785`), then §1.4 on those totals; everything else is unit `days` |
| `from_definitions`, a published artifact | events in a warehouse | per-unit totals built in SQL, reduced there; the results agree with §1.4 on the same units to 4e-14 (ran: `paths.definitions`, `paths.artifact`) |
| `from_moments(rows)` | the exported per-arm rows of §5.1 | §5.2 |
| `moments_from_summaries(rows, metrics=, control=)` | per arm: `n, mean, var`, or `n, successes` | §5.3 |

Roles of a summary frame: `unit`, `group`, optionally `cluster`; `control=` names the control arm, or `design=Randomized(control_group=, allocation=, allocation_scheme=)` does; exactly one of the two. The frame is captured when it is bound: a later change to it does not change the result (`fr:1492-1566`; ran: `backend.captured_at_construction`).

### 1.2 Metrics

A metric has a name, a type, its column(s), a missing-value policy, and optionally a favourable direction and methods (`ms:99-306`).

- Forms accepted (`ms:308-367`): a list of specs, mappings or bare column names; one bare name; or a mapping `name -> "mean" | "conversion" | "ratio"`. A bare name takes its type from storage: Boolean is a conversion, floating point is a mean, anything else refuses (`ms:334-343`).
- Defaults: `type="mean"`, `missing="error"`, no direction. The outcome column is `numerator` for a ratio, else `value_column`, else the name (`ms:286-292`).
- A mapping cannot carry a ratio's columns, so `{"x": "ratio"}` refuses.

### 1.3 Reading a frame

Every step can refuse; §7.1 gives the codes in order.

1. **Group labels** become text: `str(value)`; a Boolean column becomes `"true"`/`"false"` (`fv:942-983`). Two different raw values that give one text refuse. `"(unassigned)"` and `"(mixed assignment)"` are reserved. The control is turned into text the same way; for a Boolean column `True`, `"True"` and `"true"` all work (`fv:512-526`).
2. **Values** become float64 (`fv:888-928`): numbers and Booleans by cast; text and object cells by `float(text.strip())`, which must be finite; NaN in an object cell counts as missing; any other type refuses. Integers above 2^53 round.
3. **Missing** is null or NaN (`fv:1439-1444`). Infinity in any metric column refuses under every policy (`fv:1517-1547`).
4. **Unassigned units** (`on_unassigned`): `"error"` refuses a missing group; `"exclude"` drops every row of a unit with a missing group (`fv:1604-1641`). Later checks and counts see only the units kept.
5. One row per unit (`fv:998-1019`). The control label must be among the arms left (`fv:1056-1074`).
6. **Missing outcomes**, per metric (`fm:596-656`, `fv:1691-1805`): `"error"` refuses; `"zero"` reads each missing cell as 0.0, numerator and denominator separately; `"skip"` leaves the unit out of this metric if either column is missing.
7. A conversion column holds only 0 and 1 (missing cells aside) (`fv:1198-1223`).
8. **Clusters**: every unit has a cluster label and a cluster lies in one arm (`fv:1291-1328`).

An arm's **enrolled** count is its number of distinct units after step 4, whatever each metric keeps.

### 1.4 Centred moments

The state carried from "read" to "compute" is, per metric and arm (`mp:45-69`, `fm:442-518`):

| Slot | Definition |
|---|---|
| `n` | units kept |
| `ref_y` | `fsum(y) / n` |
| `cy1`, `cy2` | `fsum(r)`, `fsum(r·r)` with `r_i = y_i - ref_y`, each residual and product a rounded float |
| `ref_den`, `cden1`, `cden2`, `cden3`, `cyden` | the same for the denominator `w` with `s_i = w_i - ref_den`: `fsum(s)`, `fsum(s·s)`, `fsum((s·s)·s)`, `fsum(r·s)`; ratio metrics only |
| `successes` | the integer number of ones; conversion metrics only (`fm:558-568`) |

`fsum` ignores row order, partitions and library, so a result does not depend on them (`fm:114-132`; ran: `numeric.row_order`). An infinity among the terms gives that infinity, both infinities give NaN. A NaN optional slot reads as absent (`eng:382-393`); a non-finite `ref_y`, `cy1` or `cy2` refuses the run (`arm:957-968`).

From the slots:

- `mean = ref + c1/n` in floats (`arm:516-517`); `exact mean M = F(ref) + F(c1)/n` (`arm:519-521`).
- `var = max(c2 - (c1/√n)·(c1/√n), 0) / (n-1)` (`arm:549-560`, `arm:297-311`).
- `cov = (cyden - (cy1/√n)·(cden1/√n)) / (n-1)` (`arm:562-566`).

**Clusters** (`fm:917-971`): first `Y_k = fsum(y)` and `W_k = fsum(w)` per cluster, with `W_k` the number of the cluster's units when the metric has no denominator; then the slots above over clusters, with `n` the number of clusters, `y = Y_k`, `w = W_k`, and one more variable, the cluster size, of which only the reference and first residual sum are used (§4.2). Every metric kind takes the ratio form.

**Raw sums** (`ArmStats.from_raw_sums`, `arm:1191-1300`). From `n, Σy, Σy²` and optionally `Σw, Σw², Σyw`: `ref = Σ/n`; `c1 = rnd(F(Σ) - n·F(ref))`; `c2 = P(rnd(F(Σ²) - F(Σ)²/n)) + (c1/√n)²`; the cross term likewise without `P`. With `m = |Σ²| + |rnd(F(Σ)²/n)|`, `P(v)` refuses `v < -(4+√n)·eps·m`, turns another negative `v` into 0 with a warning, and warns when `0 < v < 4·eps·m`, returning 0 for the outcome and `v` for the denominator (`arm:209-245`). The first three sums of a denominator must all be given, else it is absent.

**Pooling parts of one arm** (`arm:709-776`): `n = Σ n_p`; new reference `r* = r_1 + (Σ_p (n_p·(r_p - r_1) + c1_p))/n`; with `d_p = r_p - r*`: `c1 = Σ(c1_p + n_p·d_p)`, `c2 = Σ(c2_p + 2·d_p·c1_p + n_p·d_p²)`, cross `Σ(cx_p + d^y·c1^w + d^w·c1^y + n_p·d^y·d^w)`, float sums in the order given. Third moments and success counts are dropped if any part lacks them. Plain estimation from a frame never pools; it is public through `ArmStats.combine`.

## 2. The variants

| Variant | Independent unit | Relative effect | Additive effect | Assumptions the documents state |
|---|---|---|---|---|
| Unclustered, unit-level (§3) | the unit | log ratio with a delta-method SE and a Welch t (§4.1) | difference with its own Welch t | independent units; a large-sample approximation (`gmt:559-560`) |
| Clustered (`cluster=`) (§4.2) | the cluster | a set found by inverting a joint statistic (Fieller), t with `min(K_c, K_t) - 1` df | difference of the two arms' ratios with a Welch t over clusters | units in a cluster are dependent, clusters are not (`gqs:72`); a warning below 40 clusters (`eng:184`) |
| Triggered population | the unit, counted if it triggered | as its variant | as its variant | conditioning on a trigger that treatment affects can bias the comparison (`grr:103-106`) |
| Conversion, small counts | the unit | unit `conversion-exact` | same | §3.3 decides |

**Triggered populations** need an entry point that holds event times: definitions with a `trigger`, or their artifact. A summary frame, a panel and a moments file refuse (`facade.analysis.trigger_unsupported`; ran: `triggered.refused`). The rows are §3 and §4 applied to the triggered units with outcomes counted from the trigger; the level, family and plan are those of the view. Its assignment check reads `not_checked_missing_counts`. Ran and recomputed: `triggered.definitions` (assigned, triggered, and both from an artifact).

**Several treatment arms**: each is compared with control on its own; nothing is pooled across pairs.

## 3. The metric kinds

### 3.1 Mean

With each arm's `mean`, `var`, `n` (`eng:2970-2994`):

- Additive difference `D = rnd(M_t - M_c)` (`arm:523-530`). Per-arm SE `se = √var / √n`.
- Log-scale SE per arm `s = exp((ln var - ln n - 2·ln mean) / 2)`, 0 when `var = 0` (`var:377-406`).
- Log ratio `L` (`var:364-374`, `var:337-361`): `log1p(D / mean_c)` when `|D| <= mean_c/2`; else, when the smaller mean is at least half the larger, `log1p((mean_t - mean_c)/mean_c)`; else `ln mean_t - ln mean_c`.

Both means must be positive for the log scale; otherwise §6.1.

### 3.2 Ratio of means

`R = mean(y) / mean(w)` per arm. `D = rnd(M^y_t/M^w_t - M^y_c/M^w_c)` (`eng:1476-1492`). The published arm values are the float quotients of the float means (`eng:2159-2168`).

**Log ratio** (`eng:2899-2917`): with the exact `q = (M^y_t·M^w_c)/(M^y_c·M^w_t)`: `log1p(rnd(q-1))` when `|q-1| <= 1/2`; else `ln(rnd(q))` when that is a normal float; else `ln(numerator) - ln(denominator)` of `q`.

**Standard errors.** Both are the root of an exact rational quadratic in the float moments `Vy = var(y)`, `Vw = var(w)`, `C = cov`, with `ȳ`, `w̄` the float means:

- log scale (`var:516-636`): `a = 1/F(ȳ)`, `b = -1/F(w̄)`; `Q = a²·Vy + 2ab·C + b²·Vw`; `s = √(Q/n)`.
- additive (`var:644-761`): `a = 1`, `b = -F(ȳ)/F(w̄)`; `se = √(Q/(n·w̄²))`.

Steps, in order, with `slack(m) = (12 + √n)·eps·m` (`var:164-180`), `floor(x) = F((4+√n)·eps)·2n·F(x)²/(n-1)` (`var:255-262`) and `B(V, x) = V + floor(x)` for `V >= 0`, else 0 (`var:265-275`):

1. Covariance screen. If `C² <= B(Vy, ȳ)·B(Vw, w̄)`, pass. If a variance is not positive, also pass when `C² <= slack(1)²·(Vy⁺ + ȳ²)·(Vw⁺ + w̄²)`, else refuse (`var:278-317`). If both are positive, refuse when `Vy - C²/Vw` is negative beyond `slack` (`var:183-223`).
2. If a variance is exactly 0, `C` counts as 0. If both are 0, the log SE is 0.
3. If both are positive and `Q < 0` with `-Q <= a²·floor(ȳ) + b²·floor(w̄)`, `Q` becomes 0 (`var:226-252`).
4. `Q < 0` beyond `slack(|terms|)` refuses; other `Q <= 0` gives an SE of 0.
5. The root is taken once: scale the rational by a power of 4 into `[1, 4)`, float it, `sqrt`, scale back (`arm:145-164`). An SE that is 0 or infinite after this refuses.

Every refusal of the additive SE is raised as `estimation.engine.ratio.negative_variance` (`eng:1495-1526`) and stops the whole run.

### 3.3 Conversion

A conversion is a mean of zeros and ones. The arm is rebuilt from its integer counts, so no stored rounding survives (`arm:1754-1788`, `bern:9-15`): `ref = x/n`, `c1 = rnd(x - n·F(ref))`, `c2 = rnd(x(n-x)/n) + (c1/√n)²`. Then §3.1.

**Which test** (`route:161-190`, `eng:3579-3636`): `need(p) = max(9, 412, ceil(145·Z(p)^4))` at the one-sided tail `p = alpha_eff/2`. If all of `x_c, n_c - x_c, x_t, n_t - x_t` are at least `need(p)` the row is a delta-method row by §3.1; otherwise, or with `conversion_inference="finite_sample"`, it belongs to `conversion-exact`. At `alpha = 0.05` two-sided `need` is 2,140. **The route depends on the level the row is tested at**, so a metric can change test when the plan splits its level or its family reissues it. The one row not routed at `alpha_eff/2` is a selected one-sided secondary: §4.4 step 3.

A delta-method row also records its four counts and `dense_level`: the smallest level at which the counts would still be dense, twice the smallest one-sided tail `p` with `need(p) <= min(counts)` (the tail itself for a one-sided test), found by bisection over the floats of `(0, 1/2)` (`route:207-263`). It is absent under an absolute margin (`eng:3637-3639`). Its use, replacing a p-value below `dense_level` when a family reads it, belongs to `conversion-exact` (`route:287-323`). So does an exact row with no conversion in control; what reaches the plain row is a lower end without a point: `lb` a number, `lift` and `ub` null, no `relative_unavailable_reason`, `scale = "linear"` with the difference beside it (ran: `combo.conversion_exact.zero_control`).

Before the counts are used they are compared with the stored moments (`arm:1680-1751`): `|n·F(ref) + c1 - x|` at most `max(1e-6, g·(x|1-ref| + (n-x)|ref|))` with `k = (n+8)·u`, `g = k/(1-k)`; and `|c2 - x(n-x)/n|` at most `max(1024·(4+√n)·eps·m, g·m)`, `m = max(|c2|, x(n-x)/n, 1)`. A failure is a failed cell; missing counts refuse the run.

### 3.4 Difference of two independent means

`estimation.infer_independent_mean(control, treatment, alpha=, alternative=)` (`inf:1023-1061`, `arm:1914-2065`): per arm `SS = var·(n-1)`, `v = rnd(F(SS)/(n(n-1)))`; estimate `rnd(F(mean_t) - F(mean_c))`; `SE = √fsum(v)`; `df = (Σp)²/Σ(p²/(n-1))` with `p = v/max(v)`; interval `estimate ± T(alpha_eff/2, df)·SE`. It refuses a ratio arm, one arm used twice, and two constant arms. Ran: `lowlevel.independent_mean`.

## 4. From estimate to row

### 4.1 Unclustered interval and p-value

1. Guards, in this order (`inf:593-618`): an arm's `s <= 0` is `zero_variance`; an `s` not finite is `nonfinite_se`; `SE = hypot(s_t, s_c) >= 0.5` is `delta_method_unreliable`. A blocked row follows §6.1.
2. Degrees of freedom on the log scale (`fh:139-141`): `a = s_t/max(s)`, `b = s_c/max(s)`, `df = (a²+b²)²/(a⁴/(n_t-1) + b⁴/(n_c-1))`.
3. The working centre and spread `(mu, sigma)` are `(L, SE)` passed once through a Normal(0, 1e6) update (`inf:198`, `inf:219-246`, `inf:641`): with `r = SE/1e6` and `h = 1 + r²`, `sigma = SE/hypot(1, r)`; `mu = L + r·((r·(0 - L))/h)` when `L >= 0`, else `L/h + r·((r·0)/h)`. It changes last bits only (§11); the row still stores `log_mean = L`, `log_se = SE`. For a supplied `dof` it is skipped.
4. `q = T(alpha_eff/2, df)`; bounds `mu ± q·sigma`; `lift = expm1(mu)`, `lb`, `ub` likewise (`inf:644-649`). `level = fsum(1, -alpha_eff)`. **A one-sided test shows both ends**, each a one-sided bound at `alpha`.
5. Additive interval (`eng:1999-2012`, `inf:656-672`): `SE_D = hypot(se_t, se_c)`; Welch df from the shares `(se/SE_D)²` divided by their maximum; `D ± T(alpha_eff/2, df_D)·SE_D`. Its df differs from the log-scale df.
6. p-value (`res:3014-3030`): `z = (L - log1p(null_lift))/SE`; `2·sf(|z|)`, `sf(z)` or `cdf(z)` of t(df). It uses `L`, not `mu`.
7. `stat_sig` compares the **interval** with the null (`res:2701-2710`): `greater`: `lb > null`; `less`: `ub < null`; two-sided: null outside `[lb, ub]`.

**Margins.** A relative margin moves `null_lift`; an absolute one sets `null_abs`, and then the decision is the additive interval against `null_abs` and the p-value is the t tail of `(D - null_abs)/SE_D` (`res:2684-2685`, `res:3248-3284`). The lift and its interval are still shown.

### 4.2 Clustered

`K` clusters per arm; at least 2 in each, else the whole run refuses (`eng:2348-2408`). With the per-arm additive ratio form of §3.2: `R_c, R_t` exact, `se_c, se_t` floats.

1. Working reference (`eng:1906-1921`): `a = R_t - R_c`, `c = R_c`, `Va = F(se_t)² + F(se_c)²`, `Vc = F(se_c)²`, `Cov = -Vc`, `df = min(K_c, K_t) - 1`.
2. If `Va·Vc = Cov²`, `c != 0` and `Va·c² + Vc·a² = 2·Cov·a·c`, the relative effect has no variance: `relative_unavailable_reason = zero_relative_variance`, the lift is `rnd(a/c)`, no set (`res:3599-3609`).
3. The five numbers are stored as floats; the variances are rounded up, and widened by the covariance's own rounding error `e` (`Va + e·k`, `Vc + e/k`, `k` the power of two nearest `√(Va/Vc)` from bit lengths), so the stored matrix contains the exact one (`res:3610-3641`).
4. **Set of ratios** (`res:4033-4056`): `q` at tail `alpha/2` two-sided or `alpha` one-sided; all `x` with `(c² - q²Vc)x² + (-2ac + 2q²Cov)x + (a² - q²Va) <= 0`, coefficients exact. Leading coefficient positive: an interval; negative with real roots: the two outer rays; negative without: everything; positive without: empty; zero: the half-line of the linear inequality, or everything, or nothing. Roots are found at 80 digits and each endpoint is the nearest float **outside** the root (`res:3660-3711`). `geometry` is `bounded`, `one_sided`, `disconnected`, `all_real` or `empty`.
5. A one-sided test closes the set toward its alternative: `greater` keeps `[lowest end, ∞)`, `less` keeps `(-∞, highest end]` (`res:4059-4074`). That set decides: `stat_sig` is "null not in the set". The row's `lb`, `ub` are the central set's ends, shown when it is bounded or one-sided; `lift = rnd(a/c)`; `alpha`, `level` as in §4.1.
6. p-value (`res:3736-3793`): `S(r) = (a - rc)²/(Va - 2rCov + r²Vc)`. Two-sided: `S(null)`. One-sided: 1 if `a/c` is on the null side; else the smallest of `S(null)`, the limit `c²/Vc`, and `S` at its turning point `(a·Cov - c·Va)/(a·Vc - c·Cov)` if that lies on the null side. The turning point has no effect: it is the largest value of `S` anywhere (`S(r) <= w'Σ⁻¹w`, with equality there), so new code leaves it out. Then `P(|t_df| > √S)`, halved for one-sided (0 where the statistic has no variance, 1 where its numerator is 0 too), from the log tail at the largest float not above `√S`, and rounded up one float; for `S >= 256` the tail is the upper bound of §12.1's series. The core differs in one place (§14, settled 6): with `a/c` on the null side the p-value is that of `S(null)` on the other tail, one half or more.
7. Additive interval: `a ± T(alpha_eff/2, Welch df over clusters)·√Va` (`eng:1935-1948`).
8. Counts (`eng:1978-1986`): `n_control`, `n_treat` are units, `round(K·ref_size + c1_size)`; `n_clusters = K_c + K_t`; the arm means are per-unit means `(K·ref_y + cy1)/units`. A ratio's are null, although step 1 knows both arms' ratios (ran: `cluster.all_kinds`).

An absolute margin decides on the additive interval, as unclustered; its p-value is refused on the row (defect 17).

### 4.3 Roles, levels and margins

| Declared | `role` | Level | Alternative | Cite |
|---|---|---|---|---|
| no plan | null | 0.05 | two-sided | `dec:816-835` |
| primary | `primary` | the largest float at most `alpha/(P·A)`: `P` declared primaries, `A` treatment arms with an enrolled unit | the plan's | `pa:39-68`, `comp:300-348`, `rnd:229-233` |
| guardrail | `guardrail` | `alpha`, never split | from the margin alone | `dec:964-983` |
| any other metric, dataframe | `secondary` | `alpha`, then §4.4 | the plan's | `dec:885-903` |
| any other metric, definitions | not reported | | | `dec:904-911` |
| the same, named in `run(exploratory_metrics=)` | `exploratory` | `alpha`, never split or selected | two-sided, whatever the plan's | `pln:661-685` |

`P` counts declared primaries even when `run(metrics=)` reads fewer (ran: `directed.margins_on_other_roles.one_primary_of_two`). Margins (`sm:1754-1820`): with direction `increase` the null is `-margin` and the test `greater`; with `decrease` it is `+margin` and `less`. A primary or secondary may carry a margin too: the null moves, and a two-sided plan becomes one-sided for that metric (ran: `directed.margins_on_other_roles`). A plan entry may also name its own method, which replaces the metric's (`fr:257-280`).

### 4.4 Secondaries: selection and reissue

(`rnd:374-568`, `fam:143-187`, `fam:599-646`.) Recomputed from the p-values; only the p-value of a finite-sample conversion row was taken from the saved output.

1. **Members**: one cell per secondary metric and treatment arm with an enrolled unit, its decision-method row at level `alpha`. An arm declared and never seen is not a member. A failed cell stays as a sure non-rejection when its code is `estimation.engine.lift_guard` or `readout.cell.missing_metric_observations`, or when the row's relative variance is zero (`mult:30-53`); any other failed member refuses the run with `family.evidence.incomplete`.
2. **Selection** at `q` (default 0.10): the largest `k` with `p_(k) <= down(k·q/m)`; selected are all cells at or below that threshold. `down` rounds toward zero (`comp:300-340`).
3. **Reissue**: with `r` selected, `f = min(down(r·q/m), alpha)`. A selected cell's row is computed again at level `f` two-sided; at `down(f/2)` one-sided, so that `alpha_eff = f`; a clustered row at `f` whatever the side (`res:3323-3330`, `rnd:523-528`). Its p-value does not change, unless a conversion's test changes on the second cut (below), when it is the new test's. A conversion's test is chosen again, by §3.3 at the one-sided tail of the end the row finally shows: `f/2` two-sided, **all of `f`** one-sided, though the one-sided interval is computed at `down(f/2)` (`route:107-112`, `rnd:551`). With 1,500 conversions of 6,000 and `f = 0.05` a one-sided row stays large-sample (`need` is 1,062), where half of `f` would ask for 2,140 (ran: `directed.selected_conversion_route`). Unselected rows, and rows of sensitivity methods, stay at `alpha`.
4. **A selected one-sided row opens its far end** (`res:3423-3562`): `lb = expm1(L - T(f, df)·SE)` with `ub` null for `greater`, mirrored for `less`; `open_side` names the open end. It uses the stored `L` and `SE`. A clustered row keeps the end it had and drops the other. The additive interval stays central at `f` (at `2f` when clustered). Rows without a lift are not touched.

`discovery` is the selection; `family_size = m`, `family_threshold`, `family_q`, `family_procedure = "bh"`; `family_nominal_alpha` (the plan's `alpha`) only on selected rows. The row's own `stat_sig` stays separate.

### 4.5 The verdict

`decisions.program` belongs to unit `decisions`. A plain row supplies its role, `stat_sig`, the side of its rejection and its reason. That side is the interval's side of the null (`res:2745-2800`). For a clustered relative row it is turned round when the control ratio is negative and its sign is established: `c < 0` and `c² > q²·Vc`, with `q` of §4.2 step 4 (`res:4077-4094`). That is the leading coefficient of step 4 being positive, so an established sign and a bounded central set are the same thing; without it the row names no side. A row decided on the difference is never turned (`res:2803-2824`).

### 4.6 Which rows, in which order

One row per (metric, treatment arm, method): metrics in declared order, whatever the order in `run(metrics=)`; arms by label; the decision method first, then the sensitivity methods as given (`rsc:638-639`, `rsc:277-341`). The arms are the declared allocation's, else those counted, else those seen (`dsc:271-298`). Sensitivity rows never enter a family or a verdict.

## 5. State between calls

Plain comparisons register nothing. Two things travel.

### 5.1 Exported moments

`workflows.export_moments(experiment, reader, path)` writes one row per metric and arm: `experiment_id`, `metric`, `group_id`, the slots of §1.4 (`fm:536-554`; slots a metric does not use are null), `successes`, and an envelope repeated on every row (`src:2430-2527`): `moments_format = 12`, `decision_plan` (JSON of the compiled plan), `source_identity` (JSON), `assignment_counts` (JSON, enrolled units per arm), `metric_missingness` (JSON, the `skip` metrics) and winsor fields. The plan's JSON belongs to `decisions` (`decision_wire.py`), the identity to `specification`. The rows reproduce bit for bit from the units (ran: `paths.moments`, `state.moments_round_trips`).

A clustered design, and a source that itself came from moments, cannot be exported (`evidence.cluster_unavailable`, `evidence.operation_unavailable`).

### 5.2 Reading them back

Without `plan=` the file's plan is used, with its levels, roles and margins; with `plan=` the new one replaces it. Metrics may be a subset. Everything from §3 on is unchanged, and the result is identical to the summary's. §7.2 gives the checks. Beyond them, every arm must satisfy, however its moments were made (`arm:956-1070`, `arm:314-364`): finite core slots; a denominator family complete or absent; `|c1| <= √n·√c2` within `(4+√n)·eps` relative; `0 <= successes <= n`. A contradiction between `cden3` and the second moment is only noted (§10.2).

Damaged `assignment_counts`, or counts that differ between rows, are dropped without a word, and the arms seen in the rows are used (defect 21).

### 5.3 Per-arm summaries

`moments_from_summaries(rows, metrics=, control=, study_id="summaries", assignment_counts=None)` (`sumr:394-463`): a mean row gives `ref_y = mean`, `cy1 = 0`, `cy2 = (n-1)·var`; a conversion row the counts of §3.3. Output is sorted by metric, then arm. Without `assignment_counts` the arm list is only "observed", so the result says its scope is incomplete.

## 6. Unavailable results

### 6.1 Unclustered rows whose lift is withheld

| Blocked by | `relative_unavailable_reason` | What the row keeps | Cite |
|---|---|---|---|
| an arm mean `<= 0` (a ratio: its numerator's mean) | `nonpositive_arm_mean` | additive difference, SE, interval; **not** the counts and means of a mean or conversion | `eng:2981-2991`, `eng:2999-3011` |
| an arm with no spread on the log scale | `zero_variance` | additive difference, SE, interval, counts, means | `inf:593-600`, `eng:2109-2138` |
| combined log SE at least 0.5 | `delta_method_unreliable` | the same | `inf:612-618` |

On these rows `lift`, `lb`, `ub`, `alpha` are null and `scale = "linear"`. The decision (`res:3064-3104`):

- no margin: the additive interval against 0, p-value from the additive t;
- an absolute margin: the additive interval against `null_abs`;
- a relative margin: none; `p_value = 1`, `stat_sig = False`, `decision_available = False`. That `False` is not a finding: the decision reads the cell as `not_evaluated` with `decision.evidence.unavailable` (ran: `directed.guardrails_without_lift.constant_control.margin`).

The row **fails** instead (next table) when both additive SEs are 0, or for a ratio when an arm's denominator has a relative SE above 0.15 (`eng:2110-2114`, `eng:2847-2863`).

### 6.2 Clustered rows

| Case | What the row shows |
|---|---|
| zero relative variance | the lift without an interval, the additive interval if its SE is positive; `failure_code = evidence.p_value.unavailable`, reason `zero_relative_variance`; `stat_sig`, `p_value` null |
| control ratio exactly 0 | no lift; the set and p-value stand |
| set disconnected or all real | the lift without an interval; `stat_sig` and `p_value` from the set |
| control ratio negative | a lift with a negative base; the verdict's side is turned round (§4.5). The alternative asks about the lift, not the value: with control -2 and treatment 20 the lift is -11, so `greater` has p = 1 although the value rose (ran: `directed.cluster_set_shapes.negative_control`) |
| arithmetic of the set fails | geometry `unavailable` with a reason; p-value still tried (read) |

There is no guard on a non-positive mean or a noisy log scale here.

### 6.3 Failed cells

A failed cell is a row with `failure_code`, `failure_context` and `sampling_available = False`; every number is null. Each warns `readouts.run.cell_refused` except the last two, which are filled in when the rows are assembled.

| `failure_code` | When | Cite |
|---|---|---|
| `estimation.engine.lift_guard` (`reason`: `zero_variance`, `non_positive_mean`, `delta_method_unreliable`) | §6.1's last paragraph | `eng:2866-2896` |
| `estimation.armstats.arm_stats.least_compute_metric` | an arm of a mean has one observed unit (a conversion arm that small belongs to `conversion-exact`) | `eng:3691-3694` |
| `estimation.variance.ratio_moments_least_two_units` | the same for a ratio | `var:429-457` |
| `estimation.variance.ratio_moments_nonpositive_denominator_mean` | an arm's mean denominator is `<= 0` | `var:460-476` |
| `estimation.binomial.reconstructed_counts_not_binary`, `estimation.binomial.inconsistent_bernoulli_variance` | §3.3's comparison fails | `eng:3587-3590` |
| `readout.cell.missing_metric_observations` | the arm enrolled units and none has a value of this metric | `rsc:378-388` |
| `readout.cell.missing_arm` | the arm is declared and enrolled nobody | `rsc:378-388` |

These codes are local to a cell; **every other refusal stops the whole run**, whatever metric raised it (`pas:206-251`). As a secondary, a cell that fails with the second to fourth rows' codes also stops it (§4.4).

## 7. Refusals

Class letters: I `InvalidRequestError`, C `CapabilityError`, W `WireFormatError`, D `DefinitionError`, U `UnsupportedRequestError`, L `LiftGuardError`, K plain `CodedError`. Kind: A wrong argument, B bad data, N unsupported, R out of range. Validity: V protects the statistics, H input hygiene. Every row ran unless marked *read*; the last column names one saved call.

### 7.1 Binding a summary frame, in the order checked

The first fault in this order is the one reported (ran: `directed.first_refusal`, 21 pairs of faults).

| # | Condition | Code | Class, kind, V/H | Cite | Saved call |
|---|---|---|---|---|---|
| 1 | not exactly one of `control=` and `design=` | `query.fact_resolution.pass_exactly_one` | I A H | `bld:857-900` | `refuse.argument_types.control_none` |
| 2 | an allocation that is empty, lacks the control, or has a share not finite and positive (shares need not sum to 1) | `design.allocation.invalid` | I A V | `des:44-48` | `refuse.declarations.allocation_empty` |
| 3 | not an eager polars, pandas or pyarrow frame | `source.frame.input_type` | I A H | `fv:438-464` | `refuse.argument_types.frame_lazy` |
| 5 | no metrics | `frame.metrics_empty_supply` | I A H | `ms:314-315` | `refuse.declarations.no_metrics` |
| 6 | an entry that is not a name, spec or mapping | `frame.metrics_entries_metricspec` | I A H | `ms:357-360` | `refuse.argument_types.metrics_integer` |
| 7 | a type word not known; `quantile` or `retention` as a bare word | `frame.metric_unknown_type`; `frame.metric_type_quantile`, `frame.metric_type_retention` | I A H | `ms:385-391` | `refuse.declarations.mapping_unknown_type`, `directed.binding_details.mapping_quantile` |
| 8 | a bare name whose column is not Boolean or floating | `frame.metrics.type_required` | I A V | `ms:317-343` | `kind.mapping_and_bare_names.bare_integer` |
| 9 | a ratio without both columns; another type with them | `frame.metric.type_ratio_but`, `frame.metric.type_but_sets` | I A H | `ms:248-265` | `refuse.declarations.ratio_without_denominator` |
| 10 | `missing="impute"` or `"drop"` on an outcome | `frame.metric.missing_impute`, `frame.metric.missing_drop_renamed` | I N V | `ms:274-283` | `missing.policy_refused` |
| 11 | two metrics with one name | `frame.duplicate_metric_name` | I A H | `ms:362-366` | `refuse.declarations.duplicate_metric_names` |
| 12 | a window or a retention type | `source.frame.constructor` | C N H | `fv:1022-1053` | `refuse.unsupported_options.retention` |
| 12a | a column name twice, used or not (before row 8 when a bare name needs its type) | `source.frame.duplicate_columns` | I B H | `fv:467-477` | `directed.binding_details.pandas_column_twice` |
| 13 | a control that is not a scalar label | `source.frame.control_invalid` | I A H | `fv:512-526` | `refuse.argument_types.control_list` |
| 14 | a plan naming an undeclared metric | `plan.metrics.unknown` | I A H | `dec:847-854` | `refuse.declarations.plan_unknown_primary` |
| 15 | a guardrail without a direction, or `neutral` | `plan.guardrail.direction` | I A V | `dec:856-862` | `refuse.declarations.guardrail_without_direction` |
| 16 | a one-sided plan on a primary's bad side | `plan.primary.alternative_direction` | I A V | `dec:864-873` | `plan.alternative_against_direction` |
| 17 | `secondaries=` that is not every other metric | `plan.frame.secondaries` | I A V | `dec:885-894` | `plan.secondaries.some_secondaries` |
| 18 | a guardrail without a margin | `plan.guardrail.margin_required` | I A V | `dec:982-983` | `plan.guardrails.no_margin` |
| 19 | a one-sided test (any guardrail) whose level, split over primaries but not arms, is `>= 0.5` | `decision.arm_decision.one_sided_alpha` | I R V | `dec:356-357` | `directed.one_sided_half_alpha` |
| 20 | clusters with breakouts, a covariate, a quantile or percentile cap | `source.frame.cluster_capability` | C N V | `fv:1226-1288` | `refuse.unsupported_options.cluster_with_cuped` |
| 21 | a unit, group, cluster or metric column is missing | `source.frame.metric_missing` | I A H | `fv:735-755` | `refuse.argument_types.group_none` |
| 22 | a metric reads the unit, group or cluster column | `frame.validation.metric_overlaps_column` | I A H | `fv:756-774` | `refuse.columns_and_domains.metric_is_group` |
| 23 | a ratio of a column to itself | `source.frame.ratio_same_column` | I A V | `fv:775-786` | `refuse.columns_and_domains.ratio_same_column_twice` |
| 24 | two raw labels with one text; a reserved label | `frame.validation.group_label_collision`, `…group_label_reserved` | I B V | `fv:931-983` | `refuse.columns_and_domains.labels_collide` |
| 25 | a metric cell that is not a number | `source.frame.column_dtype` | I B H | `fv:888-928` | `refuse.columns_and_domains` |
| 26 | a missing unit id | `source.frame.null_identity` | I B V | `fv:1497-1514` | `missing.identities.null_unit` |
| 27 | an infinite metric value | `source.frame.non_finite` | I B V | `fv:1517-1547` | `missing.nan_and_infinity` |
| 28 | an unknown `on_unassigned`; a missing group under `"error"` | `source.frame.on_unassigned_invalid`, `source.frame.unassigned` | I A H, I B V | `fv:1624-1638` | `missing.group_labels` |
| 29 | a unit twice (`context.units` names up to five of them, in no fixed order: §7.1 end) | `source.frame.duplicate_units` | I B V | `fv:998-1019` | `missing.identities.duplicate_same_arm` |
| 30 | the control is not among the arms left | `source.frame.control_missing` | I A H | `fv:1056-1074` | `refuse.columns_and_domains.control_absent` |
| 31 | a missing outcome under `"error"`, metrics in order | `frame.validation.metric_value_missing` | I B V | `fv:1746-1747` | `missing.metric_policies.error` |
| 32 | a conversion value other than 0 and 1 | `source.frame.conversion_not_binary` | I B V | `fv:1198-1223` | `refuse.columns_and_domains.conversion_integer_two` |
| 33 | a missing cluster label, or a cluster in two arms | `source.frame.cluster_labels` | I B V | `fv:1291-1328` | `cluster.refusals.spans_arms` |
| 34 | `intervention_grain="cluster"` without a cluster | `source.frame.intervention_grain_without_cluster` | I A H | `fr:405-406` | `cluster.intervention_grain` |
| 35 | an empty `experiment_id` or unknown `shape` | `kernel.request.invalid` | I A H | `bld:949-950` | `refuse.declarations.empty_experiment_id` |

**One list has no fixed order.** Row 29's `context.units` comes from an unordered group-by sorted only by how often each unit repeats, so units repeated equally often change places from run to run, even at one hash seed; with more than five, which five are named can change too (`fv:1007-1018`). The saved calls record it sorted (ran: `directed.binding_details.unit_is_group`). Sort by unit before taking five. Every other list in a saved refusal's context is sorted or follows the order of the input.

While the specs themselves are built, before any of this, a field of the wrong type, range or name refuses `model.field.type`, `.range`, `.nonfinite`, `.literal`, `.unknown` (`alpha` outside `(0, 1)`, a non-positive margin, an unknown keyword) (ran: `plan.alpha_outside`, `refuse.declarations`); the same metric in two roles is `definition.analysis.appears_both_metric` (D); both margins are `definition.experiment.binding_margin_margin` (D).

### 7.2 Reading moment rows, in order

(`src:899-1033`; all W B H unless marked. Ran: `state.moments_edited`, `state.moments_redeclared`, `directed.moments_rows_refused`.)

1. Rows given as a dataframe: `source.frame.input_type` (I A). Then the control must be an arm of the rows or of `assignment_counts`: `source.frame.control_missing` (I A) (`bld:531-545`). Then the metrics, rows 5 to 11 of §7.1. A given `plan=` is checked against them only after everything below (ran: `directed.moments_first_refusal`).
2. Row by row: no `moments_format`: `moments.format.unsupported_legacy`; a stamp that is not a whole number (whole floats and digit text pass), a plan or identity that is not text, an identity missing or not canonical JSON: `moments.format.invalid`.
3. Two formats: `moments.format.mixed`. Different or partly missing identities: `moments.format.invalid`. A format below 11 (`…unsupported_legacy`) or above 13 (`…unsupported_future`).
4. Without `plan=`: rows with different plans, or some without: `moments.plan.conflict`; none has one: `moments.plan.invalid`.
5. Two experiment ids: `moments.rows.experiment_conflict`.
6. Row by row: `n` or `successes` absent as a field: `moments.count_field_missing`; not an integer (a float or Boolean is not): `moments.count_not_integer`; `n < 1` or `successes` outside `[0, n]`: `moments.count_out_of_range`; a denominator without a `cden3` field: `moments.denominator_third_moment_missing`; a metric and arm twice: `moments.rows.duplicate`.
7. A repeated key inside any JSON field: `moments.duplicate_key`. `metric_missingness` unreadable or other than `"skip"`: `moments.format.invalid`.
8. A plan whose JSON is not a plan: `wire.payload.invalid`. A declared metric the plan lacks: `moments.plan.invalid`.

Then, when an arm is formed at `run`, the conditions of §5.2, V, all I B: `estimation.armstats.arm_stats.group_summary_moment` (a core slot not finite), `….partial_family_missing`, `….cross_field_finite`, `….cden3_complete_denominator`, `estimation.armstats.cross_moment_violates` and `…cross_moment_materially` (`c1` against `c2`), `….centered_sum_squares` (`c2 < 0`, however small). Rows of another kind: a ratio's rows read as a mean `estimation.engine.cluster.denominator` (C); a conversion without counts `estimation.binomial.exact_counts_required` (C).

`moments_from_summaries`: 45 saved faults under `moments.summaries.invalid` with a `reason` (`sumr:129-230`, `sumr:295-392`); a metric type it does not take (`ratio`, `covariate`, `cluster`, `sequential`) is `moments.summaries.unsupported` (C).

### 7.3 Running

| Condition | Code | Class, kind, V/H | Cite | Saved call |
|---|---|---|---|---|
| no reader; closed; another experiment's | `kernel.run.reader_required`, `.reader_closed`, `.execution_unavailable` | I, I, K A H | `bind:240`, `bind:378`, `bind:549` | `run.reader_misuse` |
| an unknown or repeated metric in `metrics=` | `facade.analysis_config.unknown_metric_declared`, `.duplicate_metric_name` | I A H | `cfg:476`, `cfg:545` | `run.metrics_selection` |
| `exploratory_metrics=` from anything but definitions; a name the definitions lack or the experiment already declares | `facade.analysis.exploratory_metrics_source_limited`; `facade.analysis_config.exploratory_metric_unavailable` (read) | C, I N H | `xpl:59-80`, `cfg:591-626` | `run.estimands_scale_population.exploratory_metrics` |
| no arm enrolled a unit; only control did | `readout.arms.none_enrolled`, `.no_treatment` | I B V | `com:344-375` | `state.moments_edited.no_rows`, `refuse.columns_and_domains.control_only` |
| an arm seen that the allocation lacks | `readout.roster.undeclared_observed_arms` | I B V | `dsc:280-290` | `design.allocation_shares.observed_arm_undeclared` |
| a one-sided plan at `alpha >= 0.5` | `decision.relative_decision.one_sided_nominal` | I R V | `ac:190-191`, `ac:205-206` | `directed.one_sided_half_alpha.two_primaries` |
| an observational method by name | `estimation.engine.method_name_observational` | I N V | `eng:725-736` | `refuse.unsupported_options` |
| two methods with one name | `estimation.engine.method_names_unique` | I A H | `eng:682-699` | `metric.decision_method` |
| `finite_sample` on a mean or ratio; with clusters | `conversion_inference.finite_sample.metric_type`; `estimation.binomial.finite_sample_unavailable` | I N V | `eng:739-765`, `route:130-158` | `metric.conversion_inference`, `refuse.unsupported_options.cluster_with_finite_sample` |
| `value_scale=`, unknown `estimands=`, `estimands=["late"]`, `population=` against the view | `readout.randomized.value_scale` (U), `readout.estimands.unknown`, `readout.assignment.estimands`, `kernel.request.population_scope_only` | N H | `run:698-699` | `run.estimands_scale_population` |
| no control rows at all | `estimation.engine.control_group_found` | I B V | `eng:2300-2310` | `state.moments_edited.control_rows_dropped` |
| fewer than 2 clusters in an arm | `estimation.encouragement.cluster.arm_needs_two` | I B V | `eng:2348-2408` | `cluster.shapes.one_cluster_per_arm` |
| `alpha/2` rounds to 0 | `estimation.encouragement.alpha_eff_too` | I R V | `fh:100-101` | `plan.alpha_values` |
| a critical value, half-width, bound or `expm1` that is not finite, or a lift that rounds to -1 | `estimation.tails.unresolvable` | I R V | `tails:60-191` | `directed.tiny_alpha_small_arms` |
| an SE that is positive and rounds to 0 or infinity | `estimation.variance.se_log_mean_not_representable`, `…out_of_range`; `estimation.engine.ratio.negative_variance` | I R V | `var:396-406`, `eng:1495-1526` | `lowlevel.variance_functions`, `numeric.scales` |
| a covariance no sample has | `estimation.engine.ratio.negative_variance` | I B V | `var:183-223` | `directed.moments_rows_refused.cyden_beyond_the_variances` |
| a failed secondary cell outside §4.4's list | `family.evidence.incomplete` | C B V | `fam:337-362` | `directed.secondary_with_a_failed_cell.one_value.secondary` |

Order (ran: `directed.first_run_refusal`): the request (reader, metrics, estimands, population), then arms, then allocation, then the plan's level, then cells in the order of §4.6 with primaries and guardrails before secondaries. With only control enrolled and an arm undeclared, `no_treatment` wins; a one-cluster arm refuses on the first selected metric.

### 7.4 Low-level calls and results

`infer_lift` in order: guards of §4.1 (L, `estimation.inference.lift_guard`), alternative, level, `dof <= 0`, a prior with `dof` or arm sizes, arm sizes below 2, nulls not finite or `null_lift <= -1`, additive inputs not finite or an SE `<= 0`, an infinite df (`inf:593-662`, `fh:91-134`; ran: `lowlevel.infer_lift`). `estimate_lift` on rows: `lowlevel.estimate_lift_refusals`, 34 saved faults (`eng:457-570`, `eng:2211-2318`). `impute`: `impute.refusals` (`imp:75-116`, `imp:173-196`). Result objects: a `columns=` that is text, empty or unknown (`results.frame.*`), a view not run (`results.readout.scope_unknown`), an unknown audience (`results.render.audience_invalid`), a lift asked of a row without one (`estimation.results.joint.unavailable`), a level above the row's allocation (`results.operation.alpha_above_allocation`).

### 7.5 Uncoded errors

Sixty saved ones, listed in the reference report: a polars Decimal column (`InvalidOperationError`), `plan=` or `design=` as a mapping or text, a `pyarrow` record batch, `date=` with `shape="summary"`, an unknown `to_frame` backend, `render(None)`, raw sums with `n = 0` or infinity.

## 8. Missing data

1. **Absent units** cannot be seen: a unit without a row is not counted.
2. Null and NaN are the same (§1.3). A missing unit id, cluster label or (by default) group refuses; outcomes follow the metric's policy.
3. Under `"zero"` a ratio's missing numerator and denominator each become 0.
4. Under `"skip"` the row says who was observed: `population = "observed {metric} only ({arm} {kept} of {enrolled} units, ...)"`, arms by label (`run:251-264`); it is set on failed rows too. The enrolled counts, the level split and the assignment check still count every enrolled unit.
5. **Repairs before the call** (`estimators.impute`, `imp:119-232`), each returning `(frame, affected rows)`, where a row counts once however many of its named columns are missing: `zeros` (null and NaN become 0), `drop_null` (whole rows), `pooled_mean` (the mean of the observed values over all arms, as the frame library computes it; the column becomes float64). `pooled_mean` refuses a column declared `roles={col: "outcome"}`, warns for a column without a role, and refuses a column with nothing observed or a mean that is not finite.

## 9. Random procedures

None. Every result is a function of its inputs. Run identifiers and warehouse snapshot ids are random and are not results.

## 10. Reliability notes and diagnostics

| What | Condition | Where it shows | Cite |
|---|---|---|---|
| Small number of clusters `estimation.engine.small_total_clusters` | `K_c + K_t < 40`, per metric and arm pair | warning, advisory | `eng:184`, `eng:353-375` |
| Imprecise denominator `estimation.engine.ratio_denominator_precision` | an arm's `se(w̄)/w̄ > 0.15`, `se = √S2/√n/√(n-1)` with `S2` of §10.2, in that order: at exactly 0.15 the last digit decides, and `√(Vw/n)` decides otherwise (ran: `advisory.ratio_denominator_precision.at_0.15`) | advisory, row's `note` | `var:479-498`, `eng:2411-2433` |
| Skewed denominator `estimation.engine.ratio_denominator_skew` | an arm's `g1/√n > 0.30`; a left skew never flags | warning per arm, advisory, `note` | `var:501-513`, `eng:2436-2523` |
| Missing by arm `frame.validation.metric_missing_differs_by_arm` | §10.3 | warning when binding | `fv:1842-1862` |
| Failed cell `readouts.run.cell_refused` | §6.3 | warning per cell | `pas:252-259` |
| Rounding in raw sums (`centered_sum_squares_clamped`, `…_noise_floor`, `centered_cross_sum_noise_floor`) | §1.4 | warning | `arm:219-244`, `arm:285-293` |
| Covariate role undeclared `impute.pooled_mean_role_undeclared` | §8 | warning | `imp:197-211` |

A warning is given once per cell; the plan's second pass (§4.4) does not repeat it.

**10.1 `note`.** The texts joined by `"; "`: precision, then skew, then the reason a lift is withheld with the reference used; a clustered row has one fixed sentence. The wording is not a contract.

**10.2 Skew** (`arm:568-602`, `arm:1510-1558`). With `e = cden1/n`: `S2 = max(cden2 - (cden1/√n)², 0)`, `S3 = cden3 - 3·e·cden2 + 2n·e³`; `g1 = (S3/S2)/(√S2/√n)`, 0 when `S2 = 0`. It is unavailable, which is noted and never stops the row: `missing` (a denominator slot is null), `underflow` (`cden3 = 0`, `S2 > 0` and `S2/n < (2^-1022/eps)^(2/3)`), `inconsistent` (`cden3` not finite, or `|S3|/S2` above Kirby's bound `b = ((n-2)/√(n-1))·√(S2/n)` by more than `2(4+√n)·eps·max(b, |S3|/S2, √S2, t/S2)`, `t` the sum of the three absolute terms of `S3`; when `S2 = 0`, `|S3|` above `(4+√n)·eps·max(t, |cden2|)`) (`arm:367-408`).

**10.3 Missing by arm** (`diag:416-448`). Table of missing and present units by arm, arms with units only; none missing, none present, fewer than two arms or an expected count below 5: no test. Else Pearson's chi-square without correction, `k-1` df; warn below 0.001.

**10.4 The assignment check** columns (`integrity_status`, `integrity_code`, `integrity_context`) come from `srm-health`. Plain supplies the enrolled counts, the allocation and its scheme. Without both declared: `not_checked_missing_declaration`.

## 11. Numerical care that changes outputs

Each exact step was replaced by plain float64, one at a time, over every recomputed call. "Moved" means a relative difference above 1e-12, or a changed label.

| Step | Plain form tried | Saved calls that move | By how much |
|---|---|---|---|
| Correctly rounded sums (§1.4) | running float sum | `unavailable.ratio`, `numeric.large_integers`, the residual sums in `paths.moments`, `state.moments_round_trips` | outcomes switch: a ratio constant within arms turns from a row into a failed cell, and integers above 2^53 that are one float turn from a failed cell into a row; `cy1`, a value near 0, moves entirely; every other published number under 1e-12 |
| Exact difference of means (§3.1) | `mean_t - mean_c` | `numeric.large_offsets`, `state.moments_edited`, `directed.counts_beyond_float` | 7e-12 at an offset of 1e6; 0.8% of a p-value at 1e15; up to 9e-11 at the largest counts; a lift of 3e-17 becomes 0 |
| `log1p` of the exact difference | `ln(mean_t/mean_c)` | `numeric.large_offsets`, `numeric.small_effects`, `state.moments_edited`, `directed.counts_beyond_float` | a lift of 1e-15 moves by 8%, one of 1e-6 by 6e-11; 1% of a p-value at an offset of 1e15 |
| Exact rational variance of a ratio (§3.2) | float quadratic | `unavailable.ratio`, `numeric.scales` | a constant ratio's bounds move by 2e-9 and its p-value from 5e-300 to 4e-295; at outcomes near 1e-160 and at subnormal ones a row becomes a refusal or an error; elsewhere under 1e-12 |
| Log-form SE of the log mean | `√(var/(n·mean²))` | `unavailable.delta_method`, `numeric.scales`, `lowlevel.variance_functions` | the guard at exactly 0.5 flips, and with it the whole row; 5e-9 at outcomes near 1e-160; 0 at larger and smaller scales |
| Near-flat update (§4.1) | none | `lowlevel.infer_lift.large_increase` only | 1.7e-12; elsewhere last bits, below 5e-14 |
| Conversion arm rebuilt from counts | float products | `summaries.refused_rows` (all successes, one unit) | the published moments of those summary rows only |
| Exact set endpoints (§4.2) | the float of the 80-digit root | none | last bits |
| Student-t quantile (§12.1) | `scipy.stats.t.isf` | `lowlevel.student_t_tails` | up to 9e-4 at tails near 1e-320; a number where today refuses |
| Upper-tail quantile | `ppf(1 - p)` | `plan.alpha_values`, `directed.tiny_alpha_small_arms`, `lowlevel.student_t_tails` | 8e-5 at a level of 1e-12, 7e-7 at 1e-9; at a level one float below 1 a row becomes a refusal |

**Why a constant ratio gets an SE** (defect 1): the float means and products of units with `y = 2w` leave `Vy·w̄² - 2·C·ȳ·w̄ + Vw·ȳ²` about 1e-17 above 0. The exact arithmetic keeps that remainder; the clamp of §3.2 step 3 acts only on negative values. 

*The rule of `incr`* (`numerics.ALIKE`, `LOST`, `leftover`; `moments.covariance`, `spread`). With `u = 2^-53`, the variance of `Σ a_j x_j` is 0 when it is at most `64u·(Σ|a_j| s_j)² + (1.5u·Σ|a_j m_j|)²`, `s_j` and `m_j` the standard deviation and mean of column `j`.
- *First part.* Each product of two residuals is rounded about three times, its sum once and the covariance about three times more: 7u of the sizes at most, and by Cauchy those sizes add up to no more than `(Σ|a_j| s_j)²`. The number of units does not enter, because every sum is correctly rounded: by `fsum`, and in a warehouse without it by two sums, of which one is exact (`Statement.total`). Each merge rounds again; over 365 merged parts the worst seen was 9u.
- *Second part.* A value rounded once is one of the two floats beside the number, at most `2u` of it apart: a standard deviation of at most `u·m`, 1.4 `u·m` for two units. For one column only this part counts.
- *What it costs.* A real scatter about a ratio below `1.6e-7` (for `y = r·w`: `2·√(64u)`) of the spread of `y` reads as none. Just above it the error shown is right within a few per cent, at ten times it within 1e-3. A mean keeps any spread above its last digit: 1e-6 beside 1e9, at 10 to 10,000,000 units.
- Where values are held exactly (switchbacks), only the second part is used, with the root mean square of the values in place of their mean, as a few very large windows decide what rounding leaves (at a lognormal number of items with sigma 3, the mean amount let 9 of 12 fixed prices be tested). For whole numbers and decimals the part is 0; for a column of 32-bit floats `u` is `2^-24`.
- Elsewhere the sums do not say what the column's type was. Where a spread above the rule is still no more than `1.5·2^-23` of `Σ|a_j m_j|` and a column has 32 bits, the note `single_precision` says so (a ratio of about 1,000 items a user; a mean of one number). A regression on several covariates is judged on its values: an error is 0 up to `1.5u` of the outcome's size and `64u` of what the covariates give of it (5u of both together was the most seen in 1,500 exact outcomes). An observational design is judged by `1.5u` of the outcomes at the weights its units have: 1e-6 beside 1e9 has an error there too.

**Library routines the last digits depend on** (SciPy 1.x as installed): `special.ndtri`, `betaincinv`, `betainccinv`, `betaln`, `zeta`; `stats.t.sf`, `.cdf`, `.logsf`; `stats.norm.isf`, `.sf`; `stats.chi2.sf`; C `log`, `exp`, `log1p`, `expm1`, `hypot`, `sqrt`.

## 12. Published procedures

### 12.1 Student-t upper-tail quantile

`T(p, v)` (`tq:19-64`): NaN outside `0 < p < 1`, `v > 0`; 0 at `p = 1/2`; `-T(1-p, v)` above it. Then, with `z = -ndtri(p)`:

1. `v` infinite, or `(-log1p(-1/(2v)) + z²/(v - 1/2))/2 <= u/4` for `v > 1/2`: return `z`; the t quantile differs from the Normal one by less than a quarter ulp.
2. If `v > √u` and `2p` is a normal float: `x = betaincinv(v/2, 1/2, 2p)`, `y = betainccinv(1/2, v/2, 2p)`; `√v·√y/√x`. This is the identity `x = v/(v+T²)`, taking `1 - x` from its own routine so that neither end cancels. It serves every ordinary case.
3. Otherwise invert the logarithm of the tail (`tq:113-179`). With `T = e^w`: `ln P(T > e^w) = (v/2)·ln X - ln(v·B(v/2, 1/2)) - ln(Y)/2 + ln H`, `X = v/(v+T²)`, `Y = 1-X`, and `H` the alternating series `1 - (1/T²)·v/(v+2) + (1·3/T⁴)·v²/((v+2)(v+4)) - ...`, whose partial sums bound it from both sides; stop when the bounds agree to `4u`. Safeguarded Newton steps on `w` between `ln z` and the leading-order root, until the bracket is `8u` wide. Beyond the float range the answer is infinity.
4. Two more branches serve `v <= √u` and quantiles within 1e-10 of the largest float (`tq:182-326`). A plain row has `v >= 1`; no saved call and no recompute reaches them (read).

**Critical value** (`tails:60-137`): refuses unless the quantile is finite and positive.

### 12.2 Welch-Satterthwaite degrees of freedom

Welch (1947) and Satterthwaite (1946): `(v_a + v_b)²/(v_a²/(n_a-1) + v_b²/(n_b-1))`, formed on components divided by the larger (`arm:411-432`).

### 12.3 Fieller's set

Fieller (1954), for the ratio `a/c` of two correlated estimates; §4.2 steps 4 to 6. Its one-sided p-value is that of the smallest statistic over the null half-line, so it matches the closed set exactly; an estimate inside the null is tested at the null's end (§14, settled 6).

### 12.4 Benjamini-Hochberg and the reissued interval

Benjamini and Hochberg (1995) step-up; Benjamini and Yekutieli (2005) false-coverage intervals at `r·q/m`; §4.4.

### 12.5 The dense-count rule

Not published: `412` and `145` are at least 1.25 times what the package's own campaign measured, the floor binding at a one-sided tail of 0.1 and the slope at 0.0005 (`route:73-80`). `9` is the smallest count at which the log SE stays under the guard.

### 12.6 The two thresholds on denominators

Chosen by simulation, not published. 0.15: the smallest value on a 0.01 grid that flags every design covering below 0.93 and none covering 0.945 or more (`crp:14-20`). 0.30: the lower edge of the first of two neighbouring bins, 0.05 wide, that both cover below 0.935 (`crs:17-18`); it marks where trouble starts, and samples below it are not certified.

## 13. Result fields

The readout frame has 145 columns; a plain row fills these. `=` marks a column recompute compares on every row it covers.

| Column | Meaning |
|---|---|
| `metric`, `group_id`, `method`, `method_role` = | keys; `method_role` is `decision` or `sensitivity` |
| `metric_type`, `preferred_direction`, `control_group`, `treatment_group`, `comparison` = | the declaration, and `"{arm} vs {control}"` |
| `lift`, `lb`, `ub`, `open_side` = | §4.1, §4.2, §4.4 |
| `mean_control`, `mean_treat` = | arm means; a ratio's arm ratios; clustered: per-unit means |
| `n_control`, `n_treat` = | units with a value; clustered: units |
| `n_clusters`, `dof` = | clustered only |
| `abs_diff`, `abs_se`, `abs_lb`, `abs_ub`, `abs_alpha`, `abs_reference_kind`, `abs_reference_df` = | the additive difference; `abs_alpha` is `alpha_eff` |
| `reference_kind`, `reference_df`, `scale` = | relative reference: `t` (`normal` on a row without a lift); `log`, or `linear` when clustered or withheld |
| `alternative`, `null_lift`, `null_abs` = | the test |
| `p_value`, `p_value_reason_code`, `stat_sig` = | §4.1, §4.2, §6 |
| `relative_unavailable_reason`, `note` = | §6, §10.1 |
| `relative_confidence_set` = | clustered: the reference's six numbers, level, intervals, geometry |
| `delta_evidence` = | dense conversion: four counts and `dense_level` |
| `role`, `multiplicity_status`, `discovery`, `family_size`, `family_threshold`, `family_q`, `family_procedure`, `family_axes`, `family_nominal_alpha` = | §4.4; status is `declared_plan`, `undeclared_plan` or `exploratory_unadjusted` |
| `population` = | §8 |
| `failure_code`, `failure_context`, `sampling_available`, `sampling_reason_code` = | §6.3; the reason code repeats the failure code |
| `source_cell_count` = | rows of this arm |
| `required_cell_count`, `available_cell_count`, `unavailable_cell_count` = | decision rows of this arm, and how many have evidence; not compared in runs with a finite-sample conversion |
| `decision_scope_complete` = | every decision row of the run has evidence and the arm list is known (`interp:495-560`) |
| `roster_source`, `roster_complete` = | §4.6; complete unless `observed_union` |
| `advisories` = (codes) | all advisories of this arm's rows |
| `estimand`, `value_scale`, `inference`, `analysis_population`, `view_partial`, `coherence` | constants here: `itt`, `relative`, `fixed`, `assigned` or `triggered`, false, as asked |
| `integrity_*`, `family_id`, `source_snapshot_id`, `retained_family`, `unavailable_cells` | other units, or a digest |

`result.to_frame()` puts `scope_view`, `scope_values`, `scope_key` in front. On the row object, `lift` also carries `level`, `alpha`, `log_mean`, `log_se`. The remaining columns are null on a plain row and belong to the units named in their prefix (`posterior_`, `set_`, `sequential_`, `winsor_`, weights, quantile).

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/compare.py`, and the core files that [CORE.md](../core.md) lists. File names and line counts below are the proposal's.*

**Recommendation.** Core files own every declared word and the plan; units only turn data into *cells*; one core file, `_units.py`, is the only place that names units.

**The structure passed from reading to computing**, `Reading`: `metrics`; `arms` (sorted text labels), `control`, `units` (enrolled per arm); `moments: {(metric, segment, date, arm): Moments}`; `values(metric)`, per-unit columns, called only by an estimator that says it needs them; `notes`. `Moments` = `n`, `ref`, `c1`, `c2` (matrix over outcome, denominator, covariates), `c3` (denominator), `successes` (integer), `units` (when `n` counts clusters).

**The structure passed from units to the plan**, `Cell`: `metric, arm, segment, date, estimand` and `cut(test) -> Row`. `Test` = `level, alternative, null_lift, null_diff`. The plan makes the tests, cuts every cell, selects, and cuts selected cells again (§4.4). Nothing else needs to know about levels.

| Core file | Holds | Lines (est.) | Today |
|---|---|---|---|
| `metrics.py`, `design.py`, `spec.py` | every option of the API page as inert values; checks without data; save and load | 550 | `ms`, `des`, parts of `sm`, kernel |
| `errors.py` | the five refusals | 100 | `errors.py` |
| `numerics.py` | exact sums, §12.1, `down`, Fieller, exact root | 420 | `tq`, `tails`, `fh`, parts of `arm`, `var`, `res`, `fm` |
| `reading.py` | §1.3, clusters, moments, summaries, `impute` rules | 520 | `fv`, `fm`, `fr`, `sumr`, `imp` |
| `compare.py` | §3 and §4.1, §4.2, the dense-count rule: the plain estimator | 520 | `eng`, `inf`, `var`, `route` rule |
| `plan.py` | §4.3 to §4.5: roles, level split (metrics, arms, segments), margins, selection, verdict | 420 | `dec`, `pa`, `fam`, `rnd`, `decide/` |
| `sample_ratio.py` | the arm-size check, because `analyze` always runs it | 120 | part of `srm-health` |
| `segments.py`, `days.py`, `planning.py` | their units; `planning` holds the solvers' search | own notes | own notes |
| `result.py`, `analysis.py`, `_units.py` | rows to frames, print, save; the one entry; the table below | 500 | `interp`, `result_envelope.py`, `run` |

Measured: the script that follows this note is 3,595 lines with its comparisons, of which the method itself (`notebased.py`, `reading.py`) is 2,058 including all float variants. What `pilot/incr` has today and what must change: `Moments` sums in float, has no third moment, no counts, no clusters; `estimate_pair` lacks the guards, the additive p-value convention, one-sided central intervals, clusters and the dense rule; there is no plan; `errors.py`, `Metric`, `Result` and the frame checks are the right shape and can grow.

**How a unit attaches.** Two ways were compared.

| | (a) Core owns the vocabulary and one dispatch file | (b) Units register themselves |
|---|---|---|
| Who imports the unit | `_units.py`, by name, when an option asks | something must import every unit first: that file is (a) again, without the table |
| Automatic use | works: a conversion with small counts needs `conversion_exact` although the user wrote no option | fails unless the unit happens to be imported |
| `Spec` without data, saved and reloaded | the core knows every word | a spec's meaning depends on what was imported |
| Behaviour | the same in every process | depends on import order |
| Cost | one table line in a core file per unit | none in the core |

Take (a). The rule for the boundary test: no file under `increment/` imports a unit; only `_units.py` may call `importlib`, on names in its own table; a test loads every table entry. Values that belong to a unit (a schedule, a prior) carry a `kind` word; the table is keyed by it, so the core never imports their classes.

| Asked for by | Table key → unit function | Hands back |
|---|---|---|
| `covariate`; small counts or `method="exact"`; `incr.quantile`; `incr.custom` | `cells(reading, metric) -> [Cell]` | cells |
| `cap`, `floor` | `transform(values, metric)`, before moments | the values, counts for full detail |
| `prior` | `add(row, moments, test)`, after the cut | extra columns |
| `design=` schedule, `Encouragement`, `Observational` | `read(data, spec) -> [Cell]` | cells with their own keys (`estimand`) |
| `sequential=`, `previous=` | `look(reading, spec, previous) -> (rows, state)` | finished rows, and state the result saves; it selects by its own rule |
| `sample_size`, `power`, `mde` | `power(baseline, n_c, n_t, effect, test) -> float`, or its own `solve` | one number, or a `Plan` |

`needs(metric)` in each entry says whether moments suffice or values are wanted, so the reader and the warehouse collect once. Extra full-detail columns go in `Row.extra`; their names and types are declared in `result.py`, so a saved result reads back without its unit. A unit that needs another's estimator (encouragement with a covariate) is given it as an argument by the core. Submodules a user calls directly (`health`, `heterogeneity`, `targeting`, `logged_policy`, `assignment`, `sitewide`, `overlap`, `dashboard`) import the core and are not in the table.

**Settled by the coordinator.**

1. The API page has one rule: a metric with no role is tested on the call's side, reported unadjusted and decides nothing. In a two-sided call that is today's `exploratory_metrics` (§4.3); under a one-sided plan those stay two-sided (ran: `directed.metrics_added_without_a_role.greater`), so there the new row is a one-sided primary's row (§4.1) without a decision. Today's dataframe route, which makes unnamed metrics secondaries and selects them together, one-sided or not, is spelled `role="secondary"`, and the comparison with today translates it so (defect 13).
2. A selected one-sided secondary shows one end (§4.4), as today. The API page is corrected.
3. A row whose lift is withheld reads `scale="diff"`. What today leaves null stays null with its reason, except the arm values and counts, which are kept (defect 14; `docs/differences.md`).
4. A disconnected set reads `reason="disconnected_interval"`.
5. Defects are fixed after the comparison with today ends, one listed change at a time.
6. Three rules of today were changed since, each listed in `docs/differences.md`; the comparison switches them back (`tests/plain_support.py`, `todays_rules`). A one-sided p-value over clusters is 1 today when the estimate lies in the null; it is now that of the statistic at the null's end. The confidence beside a single end is one minus the chance beyond that end. A conversion without an event in control, tested against no margin, has a difference without an interval.

## 15. Today's known-truth checks

| Check | What it knows | Where |
|---|---|---|
| Clustered intervals cover at the nominal rate where unclustered ones do not (ratio too, with a negative control mean) | simulated clusters with known effect | `tcc:80-90`, `tcr:94-104`, `tcr:120-125` |
| One-sided reissued bounds keep the false-coverage rate | simulated secondaries | `tfcr:9-20`, `tfcr:75-80` |
| Selection keeps the false discovery rate | simulated nulls and effects | `tfam:230-243` |
| The additive effect is recovered with nominal coverage | simulated oracle | `tabs:1148-1152` |
| The mean test under a sharp null | full enumeration of assignments | `twit:142-143` |
| Coverage of the ratio against denominator precision and skew | grids of denominators and sizes | `calibration/ratio_precision.py`, `calibration/ratio_skew.py` |
| Coverage of small arms, and the dense-count rule | exact binomial sums; simulation | `calibration/small_arm_intervals.py`, `calibration/conversion_route.py` |
| Clustered coverage by number of clusters | simulation | `calibration/cluster_diagnostics.py` |

They were read, not run. The data generators are `increment/simulate/dgp.py` and `cluster_dgp.py`.
