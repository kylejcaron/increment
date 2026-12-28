# Encouragement designs: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes for an experiment that randomises a nudge and not the treatment: the effect of the nudge (`itt`), its effect on uptake (`compliance`), and the effect of the treatment on the units whose uptake the nudge changed (`late`); written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/encouragement_old.json.xz` from raw inputs with a script that follows this note (`pilot/evidence/encouragement/method/recompute.py` with `notebased.py`; report `pilot/evidence/encouragement/reports/method.md`). "Ran" means today's package was run on that exact case (the saved call is named); "read" means the code was read and no saved call reaches it. The recompute covers 89 of the 105 saved calls: 3,151 rows and 90,896 values, no mismatch, 89,470 of them equal to the last bit and the rest within 7.1e-14; the 16 left out are registered sequences (unit `sequential`), declarations, pickling and one call of binding refusals.

**File keys.** Under `increment/`: `enc` estimation/encouragement.py · `ro` readouts/_encouragement.py · `ev` _evidence_types.py · `des` semantics/design.py · `arm` estimation/armstats.py · `cup` estimation/cuped/scalar.py · `eng` estimation/engine.py · `inf` estimation/inference.py · `res` estimation/results.py · `diag` estimation/diagnostics.py · `be` breakout/estimates.py · `fr` frame.py · `fv` _frame_validation.py · `fm` _frame_moments.py · `brk` readouts/_breakout.py · `aso` readouts/_asof.py · `day` _day_axis.py · `dsc` readouts/_design_scope.py · `com` readouts/_common.py · `pas` readouts/_passes.py · `rt` estimation/readout_types.py · `plan` plan.py · `evl` decide/evaluator.py · `src` sources.py · `nat` query/native_source.py. Documents: `gen` docs/guides/encouragement.md · `drc` docs/reference/causal-methods.md. The plain note is `docs/development/methods/plain.md`, cited as "plain §n". Today's checks, cited in §15 only: `trec` tests/estimation/test_encouragement_recovery.py · `tcup` tests/estimation/test_cuped_late_recovery.py · `twel` tests/calibration/test_cluster_late_welch_df.py · `tcal` tests/estimation/test_encouragement_calibration.py · `tenc` tests/estimation/test_encouragement.py.

**Where the line is drawn.** In scope: the design, the uptake cohort and its saved state, the first stage and its gate, the compliance rows, the LATE rows (unit, clustered, CUPED), what the design changes in levels, families, views and row order, and every refusal named for it. Belonging to other units and stated only as far as these rows need them: ITT itself, which **is** the plain comparison on the assigned arms (plain §3 and §4, called unchanged, `enc:1093-1116`); the finite-sample conversion test (`conversion-exact`); the CUPED slope and adjusted ITT (`cuped`; §2.4 says what LATE takes from it); the per-day outcome windows (`days`); segments; the warehouse SQL; the confidence sequences of a registered plan (`sequential`; §2.6 gives the rules this design adds); the verdict (`decisions`; §4.8).

**Notation.** Arms `c` and `t`; `n` units; `d` uptake, 0 or 1; `y` outcome; `x` covariate. `fsum` is the correctly rounded sum; `F(v)` the exact rational value of a float; `rnd` one rounding to a float; `eps = 2^-52`. `z(p)` is the upper-tail Normal quantile, `T(p, v)` the Student-t one (plain §12.1). `alpha_eff` is `alpha`, or `2·alpha` for a one-sided test. `W(a, m, b, k)` is the Welch-Satterthwaite df of two variance terms: divide both by the larger, then `(a+b)²/(a²/m + b²/k)`; `m` when both are 0 (`arm:411-432`).

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "Daily uptake is a first-stage rate" (`gen:142`, `drc:921`), read as each day's own rate | The daily view shows, per day, the uptake of everyone enrolled **by** that day through that day: the same numbers as the as-of view (`day:219-240`, `day:845-866`) | ran: `path.day_axis.*.daily_compliance` equals `.asof_compliance`; recomputed as one rule |
| A clustered LATE uses "a `t_{K_T + K_C - 2}` working reference" (`enc:1811-1814`) | Welch-Satterthwaite over the two arms' own variance terms, for uptake and LATE (`enc:281`, `enc:485-487`) | ran: `option.cluster`; recomputed |
| Missing compliance payload raises `source.compliance_summary.legacy_uptake_state` (`drc:1099-1100`) | A null payload is `source.compliance_summary.invalid_state`; an absent column is `evidence.operation_unavailable` | ran: `state.saved_moments.summary_removed`, `.summary_column_absent` |
| Design-level compliance with `run(..., by=...)` refuses `readout.run.segment_unsupported` (`drc:859-860`) | `run` takes no `by`; a segmented run view refuses `kernel.scope.invalid` | ran: `option.views.summary.segmented_compliance_only` |
| "`compliance` is unaffected" by a side, and a prior "forwards to every requested estimand" (`enc:1787-1797`) | True of the estimator called directly. `run` passes no prior to the design-level uptake row (`ro:475-484`), so it never has a posterior there; a segment's uptake row does (`brk:222-232`) | ran: `option.prior`, `directed.breakout_policy.prior` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on today's package). Items 1 to 9 were found while proving this note; 10 to 19 are the reference lane's.

1. **A certain result from rounding noise.** When every unit has the same outcome, the relative LATE row reads `lift = lb = ub = 2.2e-16` with `p_value = 1.7e-94` and `stat_sig = True`. Its standard error is about 1e-17 instead of 0, so the guard for "no sampling variance" (`enc:1515-1516`) does not fire (`missing.itt.constant_outcome`).
2. **The relative LATE loses small effects at a large offset.** It is formed as `ln N1 - ln N0` and shown as `exp(·) - 1` (`enc:599`, `enc:1537-1539`), where ITT uses the exact difference and `expm1`. At an offset of 1e15 the additive LATE is 2.46 with p = 9e-7 and the relative row is 0.0 with p = 1.0 (`edge.magnitudes.offset_1e15`, `.integers_above_2_53`); at 1e9 the relative lift is wrong in the seventh digit.
3. **The order of the rows follows the order of the data.** ITT and LATE rows list the treatment arms in the order their first units appear in the input; uptake rows, and every as-of row, list them by label (`directed.arm_order`).
4. **A segment read ignores the plan's side and its split.** Under `alternative="greater"` or a primary with two treatment arms, segment rows are two-sided at the plan's `alpha` (`brk:222-232`; `directed.breakout_policy.greater`, `.three_arms`).
5. **A weak first stage takes the whole decision with it.** A primary whose LATE is suppressed makes the program `not_evaluated`, though its ITT row is available (`combo.decisions.primary_weak`); asking for `("itt", "compliance")` avoids it.
6. **An as-of ITT cell that has no estimate carries no failure code.** `failure_code` is null, `unavailable = "nonpositive_mean"` and `sampling_available = False`, where the whole-window row says `estimation.engine.lift_guard` (`path.day_axis.panel.asof`, first day).
7. **A first stage without variance is shown two ways.** Clustered uptake rows get an interval of zero width, `lb = ub = lift`, and a p-value that refuses; unit-level ones get a point alone (§6.2).
8. **Clustered ITT rows lose their unit counts and arm means** under this design (`n_control`, `n_treat`, `mean_control`, `mean_treat` null), because the covariate slot carries uptake totals instead of cluster sizes (`eng:1978-1986`); the randomized design shows them (`option.cluster`).
9. **An artifact serves a CUPED LATE only if the plan it was published with named the method.** The same request made on `run` refuses `artifact.extension.missing`, while definitions serve it (`directed.cuped_warehouse`).
10. With no outcome metric, the default request returns no rows instead of refusing (`path.empty_outcome_catalog`).
11. `estimands=("itt", "itt")` fails with `readout.serialization.identity_mismatch` (`option.estimands`).
12. A design with `allocation` cannot be pickled or deep-copied (`refusal.round_trips`).
13. Outcomes near 1e-300 raise an uncoded `OverflowError` in the relative LATE's variance, `1/N0²` (`enc:607-609`; `edge.magnitudes`).
14. Other uncoded errors: integers above 2^53 from pyarrow, a decimal outcome, `window_days=1.5`, a design given as text, `estimands=5` (§7.5).
15. Loose types: `min_first_stage_z=True` and `"2"`, `window_days="7"` are accepted.
16. Family order changes between two publications of the same artifact data.
17. In segment rows the uptake row is named after the outcome metric (`revenue`), not `uptake` (`brk:253-254`).
18. Reloading saved moments with a randomized design refuses with "compliance study identity differs from cube", which does not name the cause.
19. The two unreached documented codes in the table above.

## 1. The data

### 1.1 The design

`Encouragement` (`des:220-268`), frozen, unknown fields refused:

| Field | Values | Default |
|---|---|---|
| `control_group` | text, the arm that was not nudged | required |
| `uptake` | `UptakeSpec(fact, window_days)`: the 0/1 column, or the warehouse fact; `window_days` a whole number `>= 1` or null (ever) (`des:189-205`) | required; null |
| `exclusion_restriction` | `ExclusionRestriction(justification)`, text of at least one character (`des:208-217`) | null |
| `one_sided` | control cannot take up | `False` |
| `allocation`, `allocation_scheme` | as `Randomized` (unit `srm-health`) | null |
| `min_first_stage_z` | a finite number `> 0`: the LATE gate (`des:242`) | `4.0` |

Assumptions the documents state (`gen:7-19`): ITT and compliance need random assignment only. LATE also needs relevance (a first stage), exclusion (assignment moves the outcome only through uptake) and monotonicity (no defiers). Declaring exclusion records a justification; nothing tests it.

### 1.2 Uptake of one unit

Uptake is one 0/1 value per unit and never comes from an outcome's rows.

| Way in | `d = 1` when | Cite |
|---|---|---|
| dataframe, one row per unit | the uptake column is 1 or true. The column is `uptake=`, else `design.uptake.fact`. A window is not applied: the column is taken as given | `fv:1089-1105`, `fm:2053-2100` |
| dataframe, one row per unit and day | any day in the window has 1: days `0 <= day - exposure < window_days`, no right end without a window. Without an exposure date every row counts, and a window refuses | `fm:1748-1783`, `fv:2167-2174` |
| definitions, artifact | any uptake event at `ts` with `enrolled <= ts < enrolled + 24h·window_days`, on raw UTC timestamps, before any day is formed; events after the snapshot cutoff do not count | `nat:3756-3893`, `drc:1038-1045` |
| saved moments | the stored totals of §5 | `src:2235-2263` |

Every unit needs a value: a null, NaN, 0.5 or 2 refuses `source.frame.uptake_not_binary` even when only uptake is asked for (`fv:1180-1195`; ran: `refusal.columns`). On definitions a unit without an uptake event is a 0.

**As of day `D`** (needs exposure dates): units enrolled on or before `D`, uptake through `D` (`fm:2104-2160`, `nat:3805-3814`). **Completed windows only**: units with `D - exposure day >= window_days`; without a window it refuses (`fm:2132-2138`, `ev:707-710`); definitions also require the window to end by the feed's certified edge (`nat:3831-3852`, read). **Triggered** (definitions, artifact): units whose first trigger is on or before `D`; the uptake window still starts at assignment (`nat:3816-3830`).

### 1.3 Outcomes and cohorts

Two cohorts, on purpose:

- **The enrolled cohort**: every assigned unit (or triggered, on that view). It gives the design-level uptake row, so that row does not move with the metrics asked for, their order, or their missing values (ran: `reference.cohorts`, `option.run_metrics`).
- **An outcome's cohort**: the units that metric keeps after its missing-value policy (plain §1.3) and, on definitions, those whose outcome window ended by the snapshot cutoff. ITT and LATE, **including LATE's own first stage**, use it.

In a segment read both come from the outcome's cohort inside the segment (`brk:222-232`).

On a panel an unwindowed outcome is the unit's exact sum over days from exposure on; a windowed one refuses on the whole-window view under this design (`source.frame.windowed_encouragement_total`, `fr:1938-1951`) and works as of each day. A winsorized mean uses the capped values everywhere, LATE included.

### 1.4 Moments per arm

Plain §1.4's centred sums of the outcome, plus:

| Slot | Definition |
|---|---|
| `K` (`sum_d`) | `fsum(d)` |
| `cyd`, `cy2d` | `fsum(d·r)`, `fsum(d·r²)` with `r = y - ref_y`: centred on the arm's **overall** reference, not the takers' |
| `ref_x, cx1, cx2, cxy` | the covariate's own centred sums and its cross sum with `y` (only with CUPED) |
| `cxd` | `fsum(d·(x - ref_x))` |

From them, with `n-1` in every variance and `[a·b/n]` computed as `(a/√n)·(b/√n)` (`arm:532-643`, `arm:297-311`):

| Quantity | Formula |
|---|---|
| `mean_d`, `var_d` | `K/n`; `K(n-K)/n/(n-1)` |
| `cov_yd`, `cov_xd` | `(cyd - [cy1·K/n])/(n-1)`; `(cxd - [cx1·K/n])/(n-1)` |
| `mean_yd` (mean of `y·d`) | `(cyd + ref·K)/n` |
| `mean_y0` (mean of `y·(1-d)`) | `(ref·(n-K) + cy1 - cyd)/n`, never a difference of two means |
| `var_yd` | `V/(n-1)`, `V = cy2d + 2·ref·cyd·q + ref²·K·q - cyd²/n`, `q = 1 - K/n`. With `m` the sum of the four terms' sizes: `V < -(4+√n)·eps·m` refuses, other `V < 4·eps·m` becomes 0 (`arm:616-633`, `arm:209-245`) |
| `cov_y_yd` | `(cy2d + ref·(cyd - cy1·K/n) - cy1·cyd/n)/(n-1)` (`arm:635-643`) |

An arm with one unit has no variance: `estimation.armstats.arm_stats.least_compute_metric`.

**Clusters** (`fm:917-971`): totals per cluster first, `Y_k = fsum(y)`, `M_k` its number of units, `U_k = fsum(d)`. The moments are then over clusters: outcome `Y`, denominator `M`, and `U` in the covariate slot (`x_role = "uptake_total"`), with cross sums `Y·M`, `Y·U`, `U·M`. `n` is the number of clusters.

### 1.5 The uptake summary

Per arm of the enrolled cohort: `n_units`, `uptake_total`; with clusters also `n_clusters` and the centred sums of `(U, M)` (`fm:2053-2100`, `ev:795-843`). It is all the design-level row reads (`enc:285-333`).

## 2. The estimates

### 2.1 The first stage

| | `B` | `Var(B)` | Degrees of freedom |
|---|---|---|---|
| units (`enc:256-260`) | `mean_d_t - mean_d_c` | `var_d_t/n_t + var_d_c/n_c` | none: Normal |
| clusters (`enc:263-282`) | `R_t - R_c`, `R = mean(U)/mean(M)` (total uptake over total members, not a mean of cluster rates) | `s_t² + s_c²`, `s` the additive ratio SE of plain §3.2 on `(U, M)` | `W(s_t², K_t-1, s_c², K_c-1)` |

`Z = B/√Var(B)`; without variance `+inf`, `-inf` or `0.0` by the sign of `B` (`enc:1164-1171`). With `g = min_first_stage_z`:

- **weak** when `Z < g`: LATE is withheld (`enc:1172`);
- **negative** when also `Z <= -g`: the code changes (`enc:1173`);
- **near the gate** when `g <= Z < g + 1`: LATE is shown with a caveat in its note (`enc:1183-1191`).

Both edges ran on unit, clustered, CUPED, conversion and as-of reads (`threshold.*`, `directed.gate_edges`). `one_sided=True` with any control uptake refuses as soon as a first stage is computed (`enc:1151-1159`): for uptake or LATE, not for ITT alone.

### 2.2 Compliance (uptake)

Always two-sided, at the plan's whole `alpha`, never split and never adjusted by a covariate. Three forms (`enc:1423-1443`):

| When | Row | Interval |
|---|---|---|
| clusters | `absolute`: `B` | `B ± T(alpha/2, df)·√Var(B)` (`enc:1211-1258`) |
| control uptake is 0 | `absolute`: `mean_d_t`, SE `√(var_d_t/n_t)` | Normal `z(alpha/2)` (`enc:1261-1322`) |
| control uptake above 0 | `relative`: the **plain mean comparison** (plain §3.1, §4.1) of the two rates, each arm entered as `ref = K/n`, `c1 = 0`, `c2 = K(n-K)/n`; Welch t on the log scale; it also carries the additive difference with its own Welch t (`enc:1325-1383`) | plain §4.1 |
| the relative form is blocked (plain §6.1) | `absolute`: `B` | Normal, SE `√Var(B)` (`enc:1384-1420`) |

So the same quantity, `B`, has a Welch t interval in `abs_lb`/`abs_ub` of the relative row and a Normal interval on the absolute rows. The uptake is never tested by the finite-sample conversion route (`enc:730-738`).

### 2.3 LATE

**Additive** (`enc:414-428`), the Wald ratio with its delta-method variance:

- `A = rnd(M_t - M_c)`, the exact difference of the outcome means, which is the ITT row's `abs_diff`; `tau = A/B`;
- `VA = var_y_t/n_t + var_y_c/n_c`; `C = cov_yd_t/n_t + cov_yd_c/n_c`;
- `V = VA - 2·tau·C + tau²·Var(B)`; `SE = √(V/B²)`.

`V` below 0 becomes 0 when `V >= -(4+√n)·eps·m`, `n = n_t + n_c`, `m = |VA| + |2·tau·C| + |tau²·Var(B)|`; further below it refuses `estimation.encouragement.negative_variance` (`enc:233-246`, `arm:177-205`). Interval and test: Normal.

**Clustered** (`enc:431-488`): `A` is the exact difference of the arms' `ΣY/ΣM`; `B` of §2.1. Per arm, with `a = mean(Y)/mean(M)`, `b = mean(U)/mean(M)`, `m̄ = mean(M)`: `s_a`, `s_b` the additive ratio SEs, and

`cov_ab = (cov(Y,U) - b·cov(Y,M) - a·cov(U,M) + a·b·var(M)) / (n·m̄²)`, each term divided by `m̄²` before the sum (`eng:1528-1555`).

`V = Σs_a² - 2·tau·Σcov_ab + tau²·Σs_b²`, `SE` as above. Reference: t with `df = W(q_t, K_t-1, q_c, K_c-1)`, `q = max(s_a² - 2·tau·cov_ab + tau²·s_b², 0)` per arm. No relative form is built.

**Relative to the compliers' control mean** (`enc:545-610`; units only, unadjusted only):

- `N1 = mean_yd_t - mean_yd_c`; `N0 = mean_y0_c - mean_y0_t`. `N1/N0` is the compliers' treated mean over their control mean; the first stage cancels.
- `Var(N1) = Σ var_yd/n`; `Var(N0) = Σ (var_y + var_yd - 2·cov_y_yd)/n`, each arm's term under the same clamp rule, `n` its own units; both sums by `fsum`.
- Withheld with a reason, in this order: `N0 <= 0`; `Var(N0) > 0` and `N0/√Var(N0) < 3`; `N1 <= 0`; `Var(N1) > 0` and `N1/√Var(N1) < 3` (`enc:249-250`, `enc:577-598`).
- `theta = ln N1 - ln N0`; `Var(theta) = Σ over arms of (gy²·var_y + gd²·var_yd + 2·gy·gd·cov_y_yd)/n` with `(gy, gd) = (1/N0, 1/N1 - 1/N0)` for treatment and its negative for control. `Var(theta) = 0` withholds the row too (`enc:1514-1516`).
- Shown as `exp(theta) - 1`, bounds `exp(theta ± z·SE) - 1`.

Why 3: below it the log of a mean is not close to Normal; with both floors `SE <= √2/3 < 0.5`, plain's own ceiling (`enc:545-562`).

### 2.4 CUPED

Unit-level, one continuous covariate, on mean and conversion outcomes (`enc:491-542`). ITT is adjusted by unit `cuped`; LATE takes from it, for the pair of arms:

- `theta_x = Σ cov(y,x)/n / Σ var(x)/n` over the two arms, leaving out an arm whose covariate is constant (`cup:404-447`);
- `A* = rnd((M_t - M_c) - F(theta_x)·(X_t - X_c))` in exact arithmetic (`cup:252-262`), which is the adjusted ITT row's `abs_diff`;
- `VA* = Σ rnd(var_y - 2·theta_x·cov(y,x) + theta_x²·var_x)/n`, each quadratic exact over the float moments, floored at 0 (`cup:287-333`);
- `C* = Σ (cov_yd - theta_x·cov_xd)/n`.

Then §2.3 with `A*, VA*, C*` and the **raw** `B, Var(B)`: the gate, the caveat and the uptake row do not move with a covariate, and `LATE = adjusted ITT / uptake` exactly. Dropping the `cov_xd` term under-covers (`enc:510-514`). No relative form. The adjusted ITT row keeps the arms' plain means in `mean_control`, `mean_treat`.

When the adjusted SE exceeds the unadjusted one the note says so with their ratio (`enc:1594-1602`). The covariate may come from a column, or on definitions from the outcome's own total over `[exposure day - n_pre_periods, first exposure)`, 0 without events (ran: `directed.cuped_warehouse`).

### 2.5 Views

| View | Uptake rows | ITT and LATE rows |
|---|---|---|
| whole window | §2.2 on the enrolled cohort, once per arm | per metric, method and arm at the metric's level (§4.3) |
| segments | per segment **and metric**, from that outcome's cohort; named after the metric | two-sided at the plan's `alpha`, no family, no split (`brk:119-300`) |
| as of each day | §1.2's cohort of the day, at the plan's `alpha` | the metric's level, a primary split over the arms seen by that day; no family (`aso:185-203`) |
| daily | the as-of cohort; `n_control`, `n_treat` are its units | ITT belongs to unit `days`; LATE refuses |

A day on which an arm has one unit gives an unavailable uptake row (`day:693-748`); a day with no enrolled unit gives none, except that a declared last day on which nobody was observed can appear as an unavailable row with counts 0 (`reference.daily_warehouse`; the axis itself is unit `days`).

### 2.6 A registered (sequential) plan

The numbers belong to `sequential`. This design adds (`enc:1860-1908`, `plan:688-735`, `com:247-283`):

- only raw ITT and **relative** uptake can be monitored; LATE, a prior, clusters, a shifted null or an adjusted method refuse `sequential.route.unsupported`; so does uptake under `one_sided=True`, where a rate and not a ratio is the target;
- uptake is an exact Bernoulli cell and needs a `SequentialCompliancePolicy`; it joins the selection only when the policy says `family=True`;
- the estimands asked must be the registered ones, the control arm too;
- a repeated as-of read needs completed windows, and both the outcomes' and the uptake's windows bounded;
- uptake alone can be monitored beside outcomes that cannot, such as an unbounded retention metric, when the registration names uptake only (ran: `directed.retention_registered`; the automatic registration refuses).

The monitored uptake lift is the plain ratio of rates minus 1; the fixed-horizon one differs in the twelfth digit because of plain §4.1 step 3 (9.0 against 8.99999999999792 on the same units).

## 3. The metric kinds

| Kind | ITT | LATE |
|---|---|---|
| mean, fixed caps included | plain §3.1 | §2.3, §2.4 |
| conversion | plain §3.3: the finite-sample test when its counts are small for the level | §2.3 on the 0/1 outcome, always Normal, whatever ITT's route; additive LATE is a difference of rates |
| ratio | plain §3.2 | refuses `estimation.encouragement.late.ratio`: the Wald numerator would be the numerator's mean alone (`enc:1986-1987`). A weak first stage comes first and gives a row, not a refusal. The same by day: ITT and uptake are served, the default request refuses at the first day whose first stage passes (ran: `directed.asof_ratio`) |
| retention | refuses `readout.encouragement.retention`, uptake alone allowed (`enc:796-798`): its maturity rule would change the first stage's population by metric | |
| quantile, percentile caps | refuse (§7) | |

## 4. From estimate to row

### 4.1 Interval and test

For an additive LATE and an absolute uptake row (`enc:613-685`): `value ± q·SE`, `q = z(alpha_eff/2)` or `T(alpha_eff/2, df)`; `level = fsum(1, -alpha_eff)`; `scale = "linear"`. The p-value is the reference's tail at `value/SE` (`2·sf(|·|)`, `sf`, or `cdf`); `stat_sig` compares the interval with 0 as in plain §4.1 step 7. A relative LATE does the same on the log scale (`scale = "log"`) and converts the ends. A one-sided row shows both ends, each a one-sided bound at `alpha`. No near-flat update (plain §4.1 step 3) is applied here.

### 4.2 Labels

`value_scale` is `relative` or `absolute`; `null_lift = 0.0` on every LATE and uptake row; `reference_kind` is `t` with clusters or on a relative uptake row, else `normal`. `method` of an uptake row is always `unadjusted` and its role `decision`.

### 4.3 Levels, sides and margins

- The plain rule (plain §4.3): a primary's `alpha` is divided by primaries times treatment arms; the plan's side applies to ITT **and both LATE rows**. Uptake has neither.
- A guardrail's margin moves ITT's null only. Its LATE rows keep the null 0, take the margin's side and level, and carry no margin verdict (`enc:1799-1804`; ran: `path.margin_guardrail`, recomputed). A whole-window request with a margin and without ITT refuses.
- Metrics are estimated in groups that share method, side, level, null and family membership (`ro:106-152`): this changes nothing in the numbers.

### 4.4 Secondaries

Plain §4.4 with these rules (`ro:487-659`):

1. The family's members are the **ITT** decision rows of the secondaries, one per metric and arm that has rows; LATE and uptake are never members, so a weak first stage does not shrink the family. Without ITT in the request nothing is selected and every row stays at `alpha`.
2. A selected cell reissues its ITT **and its LATE rows** at the family's level, halved for a one-sided test, whole when clustered (ran: `directed.cluster_family_one_sided`). Sensitivity rows and unselected cells stay at `alpha`.
3. A reissued one-sided LATE keeps the end its test uses, cut at the whole effective level: `value ± q(alpha_eff)·SE` (through `expm1` for the relative row), the other end null and `open_side` naming it (`res:3423-3562`). Its p-value does not depend on the level.
4. `discovery`, `family_q` and `family_threshold` appear on ITT decision rows only; `role = "secondary"` on all. `family_size` is null under this design.

### 4.5 Rows and roles

Per metric: for each method ITT, additive LATE, then relative LATE if built. `estimands` picks among the three; the default is all.

### 4.6 Order

Whole window (`ro:445-450`, `dsc:722`, `dsc:757-800`, `rt:1136-1137`):

1. uptake rows, arms by label;
2. each metric in declared order; within it each method, decision first; within a method the ITT rows of every arm, then the LATE rows arm by arm; arms in order of first appearance in the data;
3. last, every cell without an estimate, sorted by side, estimand, arm, method, method role, metric as text. A **sensitivity** cell whose covariate could not be used keeps its place in step 2 (`pas:155-203`).

Segments: metric, segment as text, method, then ITT rows; uptake and LATE per arm; weak LATE cells after the method's other rows; the cells of §6.4 at the very end. As of: day, metric, arm by label, method name, ITT before LATE; uptake rows close each day.

### 4.7 A Normal prior

An unwrapped `Normal(mu, sigma)` never moves an interval. It adds a posterior on each row's own scale (`inf:219-246`, `inf:282-335`): the log lift for ITT and relative LATE, the additive value for additive LATE, the rate difference for an absolute uptake row. `posterior_prob_favorable` is given for ITT when the metric declares a direction and is null for LATE and uptake, which are given none (`enc:1500`, `enc:1567`). A mixture or relative-lift prior refuses.

### 4.8 What the verdict reads

(`evl:299-308`, `evl:359-367`, `evl:723-759`; ran: `combo.decisions`.) Uptake decides nothing. A primary is judged on its ITT **and** its additive LATE; the relative LATE is not counted twice. A guardrail is judged on ITT alone.

## 5. State between calls

### 5.1 Saved moments

`export_moments` writes plain §5.1's rows with `sum_d, cyd, cy2d` (and `cxd`) filled, and one more column on every row: `compliance_summary`, the JSON (sorted keys, no spaces) of (`ev:1034-1062`, `src:2372-2383`)

| Key | Value |
|---|---|
| `version` | `1` |
| `study_id`, `control_group`, `cohort` | text; `cohort` is the uptake fact |
| `window_days`, `one_sided`, `cluster` | as declared; the cluster column's name or null |
| `as_of` | null in a file. In a summary written alone: an ISO date as text, a number as it is, text as `{"label": ...}`, a datetime as `{"datetime": ...}` |
| `arms` | sorted by label: `group_id, n_units, uptake_total, n_clusters, ref_uptake, cluster_uptake1, cluster_uptake2, ref_size, cluster_size1, cluster_size2, cluster_cross`; the last eight null without clusters |
| `observation_cutoff` | ISO datetime with a zone; present only when the cutoff removed an enrolled unit |

Without outcome metrics the file is one row holding only this state (`src:2279-2303`).

### 5.2 Reading them back

The reader names the design again. It must agree on control arm, fact, window and `one_sided` (`ev:713-733`); `min_first_stage_z` and exclusion may differ. The arms' `n_units` must equal the file's assignment counts, or be no more than them when a cutoff is recorded; every moment row's arm, study and grain must fit (`src:1437-1482`). The file's plan and methods are used unless the reader passes its own (ran: `state.saved_moments_sources.cuped_read_unadjusted` gives CUPED rows). §7.4 lists what a malformed summary refuses.

A sequential checkpoint also travels (unit `sequential`); its uptake cell is a count of takers and units per arm.

## 6. Unavailable results

### 6.1 LATE withheld by the gate

A row with `lift` and everything after it null, `value_scale = "absolute"`, `failure_code` `estimation.encouragement.late.weak_first_stage` or `.negative_first_stage`, one per requested method. `failure_context`: `metric`, `group_id`, `method`, `first_stage_estimate` (`B`), `first_stage_se`, `first_stage_z`, `min_first_stage_z`; when `Z` is infinite `first_stage_z` is null and `first_stage_z_reason = "first_stage_without_sampling_variance"` (`enc:870-894`, `ro:210-233`).

### 6.2 A point without an interval

| Case | Row |
|---|---|
| additive LATE with `SE = 0` | `lift` only; `p_value_reason_code = estimation.results.lift.p_value_missing_log_mean_or_se`; `stat_sig = False` (`enc:688-718`) |
| uptake with no variance, units | the same |
| uptake with no variance, clusters | `lb = ub = lift`, `stat_sig` by those ends, p-value refused (`estimation.results.lift.liftestimate_log_se`) |

### 6.3 The relative LATE row withheld

There is no row. The additive row's `note` says why: `complier control mean estimated <= 0`, `complier control mean too imprecise`, `complier treated mean estimated <= 0`, `complier treated mean too imprecise`, `complier means have no sampling variance`, or the clustered or CUPED sentence. The uptake row's note does the same for its relative form.

### 6.4 Other cells

| `failure_code` | When |
|---|---|
| `readout.cell.missing_metric_observations` | an enrolled arm (or control) has no value of the metric: ITT and LATE cells; context `unobserved_arm` names the empty arm, control first (`dsc:193-212`). In a segment: ITT, uptake (on every scale the metric's other segments show) and LATE (`brk:274-299`). By day: an arm of one unit, `unavailable = "few_units"` |
| `frame.validation.metric_covariate_column`, or its all-null form | the CUPED covariate is missing for a unit: that method's ITT and LATE cells (`ro:180-206`) |
| `estimation.engine.lift_guard` | ITT only (plain §6.3); LATE stands |
| no row at all | a segment without a control arm, with the warning `readouts.breakout.segment_no_control_arm` |

A failed ITT, LATE or uptake cell never removes the others.

## 7. Refusals

Kind: A wrong argument, D bad data, U unsupported, R out of range. V protects statistical validity, H is input hygiene. "Ran" names one saved call. Codes without a prefix start with `estimation.encouragement.`.

### 7.1 Declaring and binding

| Condition | Kind | Code | V/H | Ran |
|---|---|---|---|---|
| a missing, unknown or mistyped field; `min_first_stage_z <= 0` or not finite; an empty justification | A | `model.field.missing`, `.unknown`, `.type`, `.range`, `.nonfinite`, `.length`, `.literal` | H | `option.min_first_stage_z`, `option.exclusion_restriction`, `refusal.declarations` |
| `window_days` is a boolean | A | `definition.assignment.reject_bool` | H | `option.uptake_window_days` |
| allocation empty, without control, or not positive | A | `design.allocation.invalid` | H | `option.allocation` |
| the plan corrects segments (`MultiplicitySpec(correction=)` other than `"none"`) | U | `plan.corrected_encouragement_breakout` | V | `directed.breakout_policy.corrected` |
| a sequential plan with a margin; with CUPED unless only uptake is read | U | `plan.encouragement.margin`, `.sequential_cuped` | V | `guide.margins`, `refusal.unsupported` |
| `cluster=` with CUPED, or with a ratio metric | U | `source.frame.cluster_capability` | V | `option.cluster` |
| the uptake column absent, or a frame without columns | D | `source.frame.metric_missing` | H | `refusal.columns` |
| no row of the control arm, so also a frame with every column and no rows, even for uptake alone | D | `source.frame.control_missing` | H | `refusal.columns`, `directed.frame_without_rows` |
| uptake not 0/1 on every row | D | `source.frame.uptake_not_binary` | V | `refusal.columns` |
| a windowed uptake on a panel without exposure dates | A | `source.panel.exposure_date` | V | `option.uptake_window_days` |
| a retention metric on a dataframe | U | `source.frame.constructor` | V | `path.retention` |
| the design on a switchback frame | U | `source.frame.switchback.identification` | V | `path.design_readouts` |

### 7.2 Asking, before any outcome is read, in order

| # | Condition | Kind | Code | V/H | Ran |
|---|---|---|---|---|---|
| 1 | an unknown estimand | A | `readout.estimands.unknown` | H | `option.estimands` |
| 2 | `late` asked (also by default) without exclusion, in any view but the daily | U | `identification.encouragement.exclusion_required` | V | `guide.without_exclusion` |
| 3 | uptake with ITT or LATE and no outcome metric, whole window or as-of | A | `readout.encouragement.outcome_required` | H | `guide.uptake_only` |
| 4 | `value_scale=` | A | `readout.encouragement.value_scale` | H | `option.value_scale` |
| 5 | clusters and a ratio metric, from definitions or an artifact | U | `readout.encouragement.cluster_ratio` | V | `directed.cluster_definitions` |
| 6 | a retention metric | U | `readout.encouragement.retention`; as-of `breakout.retention.encouragement` | V | `path.retention`, `directed.retention_registered` |
| 7 | a margin and no ITT | A | `readout.encouragement.margin` | V | `guide.margins` |

5 to 7 do not apply when only uptake is asked. That 1 comes before 2 and 2 before 3, 4 and 7 ran in `directed.which_refusal_wins`. Further: a daily LATE, `facade.analysis.encouragement_daily_late`; an as-of or segment margin, `readout.metric_declare_non`, `readout.margin.breakout`; a mixture prior, `estimation.adjust.prior.type`; a prior with clusters, `arm.adjustment.cluster_prior`; a quantile, `breakout.quantile`; percentile caps, `readout.metric.percentile_winsorization`; a trigger on a source without event times, `facade.analysis.trigger_unsupported`; completed windows without an uptake window, `source.compliance_summary.completed_window_required`; an open as-of read of an exact sequential plan, `readout.encouragement.asof_completion`, and unbounded windows, `.asof_unbounded`. All ran (`guide.margins`, `guide.daily_monitoring`, `option.prior`, `option.cluster`, `option.metric_kinds`, `option.views`, `directed.refusals_other_routes`).

### 7.3 Estimating: the first arm and metric that meets one stops the run

| Condition | Kind | Code | V/H | Ran |
|---|---|---|---|---|
| the control arm absent | D | `control.missing` (a family records it instead; `ro:371-401`) | H | `estimator.estimate_encouragement` |
| no treatment arm | D | `readout.arms.no_treatment` | H | `refusal.columns`, `directed.which_refusal_wins` |
| `one_sided` and control uptake | D | `one_sided_encouragement` | V | `path.one_sided` |
| a clustered arm with one cluster | D | `cluster.arm_needs_two` | V | `threshold.cluster_counts` |
| LATE of a ratio metric past the gate | U | `late.ratio` | V | `option.metric_kinds` |
| a variance below 0 beyond rounding | D | `negative_variance` | V | `estimator.moments_edited` |
| a covariate without its uptake cross sum | D | `cuped_adjusted_late` | V | `directed.refusals_other_routes` |
| the covariate absent, or constant in both arms | D | `estimation.cuped.arm_no_covariate`, `.covariate_zero_variance` | V | `combo.cuped_sources`, `refusal.values` |
| `alpha_eff/2` rounds to 0 | R | `alpha_eff_too` | H | `option.alpha` |
| `sum_d` outside `[0, n]`; a partial uptake family; no uptake at all | D | `estimation.armstats.arm_stats.sum_d_outside`, `.partial_family_missing`, `.mean_d_needs_uptake_sum` | H | `estimator.moments_edited` |

Called directly, `estimate_encouragement` also checks: an unknown estimand (`unknown_estimand_supported`), an unknown side (`estimation.binomial.unknown_alternative`), repeated method names, clusters with CUPED (`arm.adjustment.cluster_cuped`) or a ratio (`cluster.ratio`), a level outside `(0, 1)`: `model.field.range` when ITT or a relative uptake row is built, `estimation.diagnostics.alpha` when only LATE is; a one-sided level of a half or more: `decision.relative_decision.one_sided_nominal` or `estimation.inference.one_sided_alpha_doubles` likewise. An empty method list gives no rows and `no_decision_method` for every cell. All ran (`estimator.estimate_encouragement`, `directed.estimator_cluster`).

`one_sided_encouragement` wins over `late.ratio`; a weak first stage over `late.ratio`; exclusion over everything in this table (ran: `directed.which_refusal_wins`).

### 7.4 The uptake summary

Checked when it is built or read, first failure reported (`ev:830-896`, `ev:962-1017`, `ev:1064-1119`; ran: `directed.compliance_state`, `estimator.estimate_compliance`, `state.saved_moments`). Codes start with `source.`.

| Condition | Code |
|---|---|
| `n_units` not a whole number `>= 1` | `compliance_arm.n_units_positive` |
| `uptake_total` not finite or outside `[0, n_units]` | `compliance_arm.uptake_total_bounds` |
| some but not all of the seven cluster sums | `compliance_arm.partial_cluster_family` |
| `n_clusters` without the sums, or the reverse | `compliance_arm.cluster_family_declaration_mismatch` |
| `n_clusters` outside `[1, n_units]` | `compliance_arm.n_clusters_positive` |
| a cluster sum not finite | `compliance_arm.cluster_family_finite` |
| an arm twice | `compliance_summary.duplicate_arms` |
| the summary's grain differs from an arm's | `compliance_summary.cluster_family_mismatch` |
| the design disagrees with it | `compliance_summary.design_mismatch` |
| an empty label, study, cohort or cluster; a wrong type; another version; a missing or extra key; another study; counts that differ from the assignment | `compliance_summary.invalid_state` |
| `K·ref + c1` differs from the stated total by more than 64 units in the last place of the larger (at least of 1); a negative square sum; `cov² > var_U·var_M` beyond 64 such units | `compliance_summary.invalid_state` |
| no saved state in an old source | `compliance_summary.legacy_uptake_state` (read, not run) |

### 7.5 Uncoded and unreached

Uncoded today (ran): `AttributeError` for a design given as text, a mapping or a class; `TypeError` for `estimands=5`; `ValidationError` for `window_days=1.5`; `OverflowError` for outcomes near 1e-300; `ArrowInvalid` and a polars error for the inputs of defect 14.

Read, not run, because an earlier check always answers first (reference report): `needs_uptake_cyd`, `prior_inference_are`, `prior_cluster_robust`, `sequential_inference_cluster`, `dof_positive_reference`, `readout.encouragement.correction`, `readout.inference.sequential_view`, `readout.run.segment_unsupported`, `source.frame.compliance_no_uptake`, `source.frame.compliance_design_mismatch`.

## 8. Missing data

| Missing | Effect |
|---|---|
| uptake, any row | refuses, whatever is asked (§1.2) |
| an outcome, `missing="skip"` | the unit leaves that metric's ITT, LATE and LATE's first stage; it stays in the uptake row. So the two first stages can differ, and one metric's LATE can be weak while uptake is strong (`reference.cohorts`) |
| an outcome, `"zero"` | read as 0 in every place |
| an outcome on a panel, `"skip"` | refuses `frame.missing_policy.panel_skip` |
| the covariate | the CUPED cells fail; the unadjusted ones stand; `"impute"` uses the mean over all units |
| an event, on definitions | 0 for the outcome, the covariate and uptake |

## 9. Random procedures

None. Every number is fixed by the inputs.

## 10. Reliability notes and diagnostics

| Code | Condition | Where |
|---|---|---|
| `estimation.engine.small_total_clusters` | fewer than 40 clusters in the two arms (`eng:184`) | a warning, and an advisory for the outcome's cells and for uptake: context `metric_name`, `n_clusters`, `cluster`, `floor = 40` |
| `estimation.cuped.covariate_imbalance` | a CUPED cell whose covariate means differ: `|x̄_t - x̄_c| / hypot(se_t, se_c)` on Welch's t, two-sided p below 0.001 (`diag:477-525`) | once for ITT, once for LATE; the LATE one adds `theta`, `itt_adjustment_shift = theta·(x̄_t - x̄_c)`, `late_adjustment_shift` = that over `B` (`enc:1684-1715`) |

Every row of an arm (in its segment or day) lists the distinct advisories of all that arm's cells.

Shown only as text in `note`: the near-gate caveat; "effectively one-sided" when a two-sided design has no control uptake; the withheld relative forms; that CUPED widened the interval; "late suppressed: ..." on the uptake row, only when the estimator is asked for uptake and LATE in one call (so in segments, not in the whole window); and on every row read by day "monitoring readout: fixed-alpha, not valid under repeated looks", plus "uptake unwindowed: complier definition drifts as the window grows" on uptake and LATE rows without an uptake window (`be:5254-5290`). The new code needs these as stable codes, since a note's wording is free.

## 11. Numerical care that changes outputs

Each careful step was replaced by its plain float64 form, one at a time, and the 80 calls recomputed at that point (of the 95 saved before this note) run again. "Moved" counts values no longer bit-identical that were before; "far" those beyond 1e-12 relative or lost.

| Step | Plain form tried | Moved | Far | Where it is beyond 1e-9 |
|---|---|---|---|---|
| centred moments (§1.4) | raw sums about zero | 10,947 | 690 | `edge.magnitudes` only (offsets of 1e9 and more, integers above 2^53); elsewhere a conversion's raw sums fail the plain route's own count check (`estimation.binomial.inconsistent_bernoulli_variance`), two first stages at the gate change side, and small p-values (8e-51) move in the eleventh digit |
| correctly rounded sums | running sums | 4,105 | 23 | `edge.magnitudes`: `offset_1e9`, `offset_1e9_cluster`, integers above 2^53 |
| exact difference of means (`A`) | subtract two float means | 4,295 | 33 | `edge.magnitudes`: `offset_1e9`, `offset_1e15`, integers above 2^53 |
| `mean_y0` by expansion | `mean_y - mean_yd` | 1,366 | 2 | the p-value of the relative LATE at `offset_1e9` |
| exact CUPED contrast and residual variance | float expressions | 633 | 13 | `offset_1e9_cuped` |
| `[a·b/n]` descaled | `a·b/n` | 26 | 0 | none |
| the clamp of §2.3 | refuse any negative | 3 | 3 | none: only the code a corrupt file gets |
| Normal quantile from the survival side | `ppf(1 - p)` | 3,372 | 5 | `option.alpha.almost_one`, vanishing `alpha` |

Plain §11 covers the steps inside ITT. So, for ordinary magnitudes and levels, this unit needs centring and one exact subtraction; the rest guards the ends of the float range.

**Last digits depend on** SciPy's `norm.isf`, `norm.sf`, `t.sf` and the t quantile of plain §12.1, and the C library's `log` and `exp`. Warehouse sums differ from `fsum` by at most 7e-14 relative on the saved calls: `path.*`, `state.artifact` and `directed.cuped_warehouse` need a tolerance, not equality.

**Rounding noise around zero** (a relative tolerance is the wrong comparison): the relative LATE of `missing.itt.constant_outcome` (all three numbers 2.2e-16, and its p-value 1.7e-94); the relative LATE of `edge.magnitudes.offset_1e15` (bounds ±1e-15) and `.integers_above_2_53` (lower bound -1.1e-16); `cy1` of `state.saved_moments.file` (1e-13). They reproduce only in the order of operations given here.

## 12. Published procedures

**LATE**: Imbens and Angrist 1994, "Identification and Estimation of Local Average Treatment Effects": under random assignment, exclusion, relevance and monotonicity the Wald ratio is the mean effect on compliers. **The compliers' two means** `N1/B` and `N0/B`: Imbens and Rubin 1997, "Estimating Outcome Distributions for Compliers in Instrumental Variables Models", by subtracting always- and never-takers' parts. The code names both (`enc:1-16`, `drc:1110-1112`). The variances are first-order delta methods on the arm means of `(y, d, y·d, x)`. **The gate**: `Z >= 4` is this package's choice, stricter than the usual `F > 10` (`Z > 3.2`; Staiger and Stock 1997); the documents cite no source for 4. The clustered variance is Liang and Zeger 1986 on the linearised ratios, its reference Satterthwaite 1946. CUPED: Deng et al. 2013, with the pooled slope of `cup:1-60`. Benjamini-Hochberg and the reissued interval: plain §12.4.

## 13. Result fields

| Column | Meaning here |
|---|---|
| `metric` | the outcome; `uptake` on an uptake row (in segments, the outcome's name) |
| `group_id`, `treatment_group`, `control_group`, `comparison` | the arms |
| `estimand` | `itt`, `compliance`, `late` |
| `value_scale`, `scale` | `relative` or `absolute`; `log` or `linear` |
| `lift`, `lb`, `ub`, `open_side` | the estimate and its interval on `value_scale`; §4.4 |
| `p_value`, `p_value_reason_code`, `stat_sig` | §4.1 |
| `alternative`, `null_lift`, `null_abs` | the test; the nulls differ from 0 on ITT only |
| `reference_kind`, `reference_df`, `dof` | `normal`, or `t` with its df |
| `n_clusters` | clusters in the two arms |
| `abs_*`, `mean_*`, `n_*`, `relative_unavailable_reason` | plain §13, on ITT and relative uptake rows; null on LATE (by day, uptake rows give the units) |
| `method`, `method_role`, `role`, `metric_type` | labels; `role` null and `metric_type` null on uptake rows |
| `discovery`, `family_q`, `family_threshold` | §4.4, on ITT decision rows |
| `posterior_*` | §4.7 |
| `failure_code`, `failure_context`, `sampling_available`, `unavailable` | §6 |
| `advisories`, `note` | §10 |
| `ds`, `dimension`, `dimension_value` | the day; the segment |
| `population` | which units a `skip` metric kept (plain §13); on ITT and LATE rows |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/encouragement.py`. File names and line counts below are the proposal's.*

It fits `docs/development/core.md` (a draft): the unit is the entry `design=Encouragement` of `_units.py`, `read(data, spec)`, and hands back `Cell`s. The surface is `docs/api.md`'s: `design=incr.Encouragement(uptake="clicked", ...)` on the one `analyze`; rows gain the key `estimand`, with `itt` on `lift` and `uptake` and `late` on `diff`; the relative LATE and relative uptake go to full detail. The structure from "read the data" to "compute the row" is, per arm and per metric (one more with no metric, for uptake):

```
ArmState          one arm, one outcome's kept units (or the enrolled units)
  y               the core's centred moments (units, or cluster totals over sizes)
  takers          K; with clusters the centred sums of (U, M)
  y_takers        cyd, cy2d                          absent for uptake alone and with clusters
  x               ref, cx1, cx2, cxy, cxd            absent without a covariate
Stage             B, Var(B), Z, df, state: strong | near | weak | negative
```

| Module (`increment/encouragement/`) | Holds | Lines (estimate) |
|---|---|---|
| `state.py` | uptake per unit (§1.2), the two cohorts (§1.3), `ArmState` (§1.4), its saved form (§5, §7.4) | 200 |
| `estimate.py` | first stage and gate, uptake, the LATE forms (§2) | 190 |
| `cells.py` | which cells, what each does with a test, reasons, notes (§4, §6, §10) | 150 |
| `__init__.py` | `read` | 20 |
| **Total** | | **about 560** |

Anchored on the proof: the estimates of §2 and §4.1 take 560 lines in `notebased.py`, with notes and float switches. `Encouragement` itself and its checks without data are core words (`design.py`).

**What the core already offers in its draft**: `Reading` (moments per metric, segment, date and arm; `values(metric)`; the units enrolled per arm), `Cell.cut(test)`, the plain estimator, selection and verdict, covariate balance as a note. `cut` suits this unit: a selected LATE is the same cell cut again.

**What this unit asks of it.**

- **`Cell` needs to say how the plan treats it.** Three facts the draft has no place for: a cell the plan never splits, sides or selects (`uptake`); one that is not a family member but is cut again when its `itt` cell is selected (`late`); one that takes the test's level and side but not its null (`late` of a guardrail).
- **The verdict** must let a primary need two cells, `itt` and `late`, and a guardrail one.
- **A second set of units per arm**: enrolled units beside each metric's kept ones, and one 0/1 column carried through the reader, the day axis and the segments.
- **The plain estimator callable on two arms' moments**, for `itt` and for the relative uptake row.
- **`numerics.py`**: the Welch df of two variance terms, the clamp of a cancelled variance, the exact difference of means, the additive ratio SE and its cross term.
- **CUPED for a pair**: `theta` and the adjusted contrast must come through the core, since no unit imports another, and `cxd` must be collected beside its moments.
- **The warehouse unit**: uptake in a window anchored on a timestamp, not on a day.
- **A refusal** for a missing identifying assumption (today `IdentificationError`), or the ruling that `Unsupported` serves.

**Rulings to ask for**: the uptake interval on `diff` (Welch t beside a relative row, Normal otherwise: §2.2); whether a withheld LATE should block a decision (defect 5); rows by arm label (defect 3); `expm1` and a noise floor in the relative LATE (defects 1, 2); where `one_sided`, the gate, the window and the exclusion statement are written, since the API shows `uptake=` only and has no `estimands=`: a user who cannot decline LATE must declare exclusion.

**Where today's 2,683 lines go** (rounded, estimated): the estimates of §2 about 420 · notes and row building 560 · refusal texts and re-checks of the request 520, mostly to the core · grouping, family and reissue 400, to `plan.py` · signatures and argument passing 380 and docstrings and imports 400, gone.

## 15. Today's known-truth checks (read, not run)

| Test | Truth | Check |
|---|---|---|
| `trec:87-91` (fast) | 2,000 units per arm, uptake 0 and 0.5, effect on takers 2.0 | 20 seeded draws from seed 11: mean error of the additive LATE below 0.3, coverage at least 0.80 |
| `trec:93-108` | the same generator, 4,000 per arm, one-sided and two-sided | 300 draws: mean error below 0.05, coverage of the 95% interval in [0.92, 0.98] |
| `trec:109-129` | the compliers' ratio 12/10, so 0.20 | 300 draws from seed 303: mean error below 0.05, coverage in [0.92, 0.98] |
| `tcup:159-164`, `tcup:248-251` (fast) | LATE 0.8 with a helpful covariate; 5.0 with one that predicts uptake only | 25 draws: mean error below 0.15 and a smaller spread with CUPED; a larger spread in the second case |
| `tcup:167-270` | the same two | 4,000 draws, 4,000 per arm (500 in one test): mean error below 0.01 (0.02), SE within 5% of the spread, coverage at least 0.935; dropping `theta·cov_xd` covers below 0.943 |
| `twel:345-354` | a clustered generator with a LATE of 2.0 (`twel:71`) | 2,000 draws per cell of cluster counts, variance ratio and size: coverage of the Welch and pooled df against pinned values; nominal for Welch at 5 and 25 clusters |
| `twel:357-364` (fast) | the same, 6 draws | the Welch interval equals the package's within 1e-9 and covers at least as often as the pooled one |
| `tcal:163-178` | effect 2.0, uptake 0.6, 40 per arm, through DuckDB | one draw: finite, the right sign |
| `tcal:181-213` | the same, 150 per arm | 60 draws: mean error below 0.10, spread over SE in [0.75, 1.30], coverage in [0.90, 0.99] |
| `tenc:337-352` | 2.0; a ratio of 1.2 | one seeded draw each, within 0.35 and 0.06 |

The smallest seeded case with a known answer is `trec:87-91`; its generator (`trec:36-65`) is twenty lines.
