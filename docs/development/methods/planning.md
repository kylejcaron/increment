# Planning before launch: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it finds a sample size, a power or a smallest detectable effect by formula, and when it reads a baseline from a pilot; written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/planning_old.json.xz` from raw inputs with a script that follows this note only and never imports today's package (`pilot/evidence/planning/method/recompute.py` with `plan.py`, `pilot.py`, `quantiles.py`, `numerics.py`, `model.py`; report `pilot/evidence/planning/reports/method.md`). "Ran" means today's package was run on that case; "read" means it was not. `plain §n` is `docs/development/methods/plain.md`.

**File keys.** Under `increment/`: `core` power/core.py · `nt` power/_noncentral_t.py · `sh` power/_shared.py · `srch` power/_search.py · `cur` power/curve.py · `pb` _planning_baseline.py · `ac` estimation/arm_contract.py · `comp` compatibility.py · `route` estimation/conversion_route.py · `bin` power/_binomial.py · `quant` estimation/quantile.py · `cup` estimation/cuped/scalar.py · `tails` estimation/_tails.py · `trig` _trigger_integrity.py · `pub` query/artifact_publish.py · `lit` _literals.py. Documents: `gpa` docs/guides/power-analysis.md · `rpm` docs/reference/planning-methods.md. Tests: `tcal` tests/power/test_calibration.py · `tclu` tests/power/test_cluster_design_effect.py · `tabk` tests/power/test_absorption_knob.py · `tqpr` tests/power/test_quantile_power_recovery.py · `tcor` tests/power/test_core.py · `tpb` tests/test_analysis_planning_baseline.py.

**Where the line is drawn.** In scope: a mean, a ratio, and a rate planned by the closed form; roles and levels; clusters, triggers, uptake, CUPED and absorbed factors as fields of a baseline; curves; baselines read from a pilot. Also written down and proved here, because today's code for them sits in this unit's file: quantile sizing with its search grid (§3.4) and Cochran's Q power (§3.5). Belonging to other units: a rate whose decision is enumerated over counts (`conversion-exact`; this note gives the rule that sends a plan there, §3.3), sequential plans (`sequential`), switchbacks (`switchback-planning`), segment contrasts (`heterogeneity`), and how a frame or a warehouse is read (plain §1, `warehouse`).

**Notation.** `v` effective variance per unit, `m0` control mean, `c` compliance, `q` trigger rate, `a` treatment share; `n_t`, `n_c` assigned units; `N_t`, `N_c` analysed units; `L` a supplied lift, `L0` the null lift; `θ` a log ratio; `d` a signed log distance from the null; `S²` the variance of the log ratio. `Φ`, `z(p)` the Normal distribution and its upper-tail quantile, `T(p, ν)` the Student one (plain §12.1). `down(x/k)` is the largest float not above the exact quotient. `dec(x)` is the exact value of a float's shortest decimal text, so `dec(0.1)` is 1/10. `LMAX = ln(1.797e308)`. "Two-sided", "greater", "less" are the three sides.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "A sensitivity-only CUPED result earns no credit for an unadjusted decision" (`gpa:240-241`) | True of a procedure the user builds. A baseline **read from a pilot** takes the credit from a sensitivity method too (`pb:216-218`), and the procedure the solvers then choose turns CUPED into the decision (`sh:134-147`) | ran: `directed.pilot_cuped_fit`: 236 per arm by default, 605 when CUPED is declared as a sensitivity |
| Every conversion and retention variance is raised to its 80% upper bound, "so a small pilot plans for more variance than it measured" (`rpm:64-69`) | It is raised, but a rate planned from its counts never reads the variance, so the allowance has no effect there | ran: `combination.conversion_counts.declared_variance_is_not_read` |
| An artifact published without `trigger_population` and `assignment_counts` refuses (`rpm:45-47`) | Leaving out `trigger_population` alone does not refuse: publishing the trigger measure statistics adds it back (`pub:443-452`) | ran: `ingress.trigger.artifact_without:trigger_population` |
| The noncentral-t series omits at most 2^-53 of the tail (`nt:612-613`) | True of the terms it leaves out, not of the value: the incomplete-beta routine under it is off by 1e-12 at 3e5 degrees of freedom, 1.6e-11 at 6e6 and 9e-11 at 1e7. The integral branch is not | ran: `tkern.py`, 1,500 random requests |
| `cuped_rho` is an absolute correlation (`core:480-482`) | Any value in (-1, 1) is accepted and the sign is ignored | ran: `options.baseline_cuped_rho` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran). The first changes answers by a factor; it is known (`p1gc`, repair P01) and still in today's package. When it is fixed there, the difference is listed for the comparison.

1. **A pilot metric with CUPED only as a sensitivity method is sized as if CUPED were the decision** (first row above). The experiment is 2.6 times too small for the test it will run.
2. A pilot's uncertainty is dropped for rates planned from counts (second row above).
3. Misspelled words pass: `standard(role="tertiary")` is planned as a primary (`options.role_secondary.unknown_role`), `preferred_direction="up"` counts as none, `Baseline(sd=20.0)` and any unknown saved field are ignored.
4. A quantile metric under a declared cluster gets a baseline with no cluster fields, from definitions and from an artifact, so its plan ignores the clustering (`ingress.cluster`). A frame refuses the same request.
5. A quantile dump relabelled `mean` restores as an ordinary mean baseline and loses its pilot values silently (`state.refused_restores`).
6. An encouragement declared one-sided accepts control units that took up, and plans with the difference (`directed.encouragement_control_uptake`).
7. The smallest effect can have far more power than asked for: with a null of 0.2 and compliance 0.3 the answer has power 1.0 against 0.8, because `L0 / c` is coarser in floats than the effect (`unavailable.numerical_resolution.coarse_null_spacing_exceeds_target`). Documented (`rpm:894-901`).
8. Refusals that name another feature or nothing: a null at or below -1 is `sequential.route.unsupported`; a pilot with nobody taking up, a zero or negative control mean or a constant outcome refuses with an empty context (`power.baseline.*`).
9. Ordinary mistakes with uncoded errors (§7.5).
10. `units_per_week=np.int64(50_000)` is refused; `np.float64(50_000.0)` is accepted.
11. A quantile size is "a size on this path", not the smallest: with another grid the guide's pilot gives 838 per arm instead of 853 (§3.4).

## 1. The data

### 1.1 Ways in

| Way in | What it holds |
|---|---|
| `Baseline(mean=, var=, ...)` | numbers the user knows; `var` is per unit, not of the mean |
| `from_proportion(p)` | `mean = p`, `var = p(1-p)`, kind conversion (`core:689-694`) |
| `from_summary(SummaryStats(n, mean, var), confidence=0.80)` | the variance raised by §1.2 (`core:662-686`) |
| `from_ratio(ȳ, w̄, Vy, Vw, C)` | `mean = ȳ/w̄`, `var = (Vy + r²·Vw - 2r·C)/w̄²` with `r = ȳ/w̄`, all exact on the floats, rounded once (`core:386-404`, `core:733-767`); plain float when an input is not finite. **Not** raised by §1.2 |
| `from_absorption(mean, var, icc)` | sets `icc` (`core:697-730`) |
| `planning_baseline(experiment, reader, metric)` | §1.3 |

Fields and defaults (`core:509-529`): `mean`, `var`; `cuped_rho = 0`, `icc = 0` (an absorbed factor), `compliance = 1`, `trigger_rate = 1`, `cluster_icc = 0`, `avg_cluster_size = 1`, `cluster_size_cv = 0`, `cluster_participation = None`, `metric_type = "mean"`. Any number type and numeric text are read as floats; `True` is 1.

### 1.2 A pilot's variance

`var · df / χ²_isf(confidence, df)`, `df = n - 1` (`core:407-422`): the one-sided upper confidence bound of a Normal sample's variance. At 80%: 1.21 at 50 units, 1.02 at 5,000 (ran: `reference.pilot_variance_bound`).

### 1.3 A baseline read from a pilot (`pb:128-226`)

Everything is the **control arm** of the analysed population: the assigned units, or under a declared trigger the units in which it fired, with outcomes counted from the trigger.

1. **Unclustered mean, conversion, retention** (`pb:356-389`): mean and variance from the exact centred moments of plain §1.4; variance by §1.2 with `df = n - 1`. The kind is kept.
2. **Unclustered ratio** (`pb:392-405`): `from_ratio` on the moments, then §1.2 with `df = n - 1`.
3. **CUPED** (`pb:408-450`), when the decision method **or any sensitivity method** is CUPED: `cuped_rho = √max(0, 1 - adj/raw)`.
   - The slope is fitted over **all** arms of the pilot: `b = Σ_g (C_g/n_g) / Σ_g (Vx_g/n_g)`, arms with `Vx_g = 0` left out (`cup:398-450`). `C_g`, `Vx_g` are the arm's covariance and covariate variance.
   - Mean: `raw = Vy`; `adj = Vy - 2b·C + b²·Vx` on the control arm, exact, negative rounding set to 0 (`cup:287-333`).
   - Ratio: one slope for the numerator and one for the denominator; the control arm's adjusted `Vy`, `Vw` as above and `C' = C - b_w·C_yx - b_y·C_wx + b_y·b_w·Vx`; `raw` and `adj` are both the linearised variance of §1.1 at the **unadjusted** means (`pb:425-446`).
   - A slope that adds variance on the control arm gives `rho = 0` (ran: `directed.pilot_cuped_fit.slope_that_adds_variance`).
   - `adj <= (4 + √n)·2^-52·A` refuses: the covariate repeats the outcome. `A` is `Vy`, or for a ratio `(Vy + r²·Vw + 2|r·C|)/w̄²`.
4. **Clustered** (`pb:453-515`): from per-unit rows, since a clustered source's moments are cluster totals. Mean and `ddof=1` variance over units; for a ratio `from_ratio` with the units' covariance. The variance is raised with `df = K - 1`, `K` the contributing control clusters. Then the cluster fields (`pb:564-594`), on `y`, or on the score `y - R·w` for a ratio:
   - `n_k` the cluster sizes, `N = Σn_k`; `MSB = Σ n_k(ȳ_k - ȳ)²/(K-1)`, `MSW = Σ(y - ȳ_k)²/(N-K)`, `n0 = (N - Σn_k²/N)/(K-1)`.
   - `cluster_icc = 0` when `MSB <= MSW`, else `min((MSB - MSW)/(MSB + (n0-1)·MSW), 0.999)`.
   - `avg_cluster_size = N/K`; `cluster_size_cv = sd(n_k)/mean(n_k)` with the population `sd`.
5. **Trigger** (`pb:299-325`): `trigger_rate` = control units in which it fired / control units assigned. When clustered (`pb:229-290`): `avg_cluster_size` = assigned units / assigned clusters, `cluster_participation` = contributing / assigned clusters; `cluster_icc` and `cluster_size_cv` stay those of the contributing clusters. The mean size implied by the four counts must equal the observed one to 4 ulp.
6. **Encouragement** (`pb:518-561`): `compliance` = treatment's uptake share minus control's, over units (also when clustered). With several treatment arms the exact shares must agree, else it refuses.
7. **Quantile** (`pb:328-353`): the control values, sorted; `mean` is the sample quantile; `var = m·(mean·se)²` with §3.4's `se` at the pilot's own size `m` and level 0.05. Not raised; the solvers never read it.

A frame, a panel and a moments file carry no trigger: they plan the assigned units at `trigger_rate = 1`. The entry points give the same baseline to about 1e-15 (ran: `ingress.*`), not bit for bit.

### 1.4 What a baseline must satisfy, in this order (`core:558-629`)

Types and required fields first, in field order. Then: `mean` finite and > 0; `var` finite and > 0; `cuped_rho` in (-1, 1); `compliance` in (0, 1]; `trigger_rate` in (0, 1]; `icc` in [0, 1); `cluster_icc` in [0, 1); participation finite and in (0, 1]; with `q = 1` participation is none or 1; with `q < 1` and cluster size above 1 it is required; cluster size finite and at least 1; `cluster_size_cv` finite and at least 0; the analysed mean size (next line) finite and at least 1, checked when participation is given; `cluster_icc > 0` needs an analysed mean size above 1.

**Analysed mean size** `m̄ = size·q/participation`, read as exactly 1 when within `4·2^-52` of it (`core:444-452`).

### 1.5 The effective variance (`core:633-658`)

`v = var · (1 - rho²) · (1 - icc) · DEFF`, `DEFF = 1 + ((1 + cv²)·m̄ - 1)·cluster_icc` (Kish), 1 when the size is 1 or the correlation 0. The factors are applied as if independent; the estimators behind them are not fitted together.

## 2. The model

One variant, with options. Independent unit: the unit, or the cluster when `avg_cluster_size > 1`. Estimate: the log ratio of the two arms' means. The documents state the assumption: a mean keeps the control arm's **absolute** variance in treatment, a rate has the Bernoulli shape at the treatment rate (`rpm:456-473`).

### 2.1 Power at given sizes

1. **Sizes.** `floor = ⌈least/q⌉`, `least` 2, or 20 for a quantile (`core:1748-1753`). `n_t` = the asked size, `n_c = max(floor, ⌈n_t·(1-a)/a⌉)` in floats (`sh:44-49`). Analysed: `N = n·q`, not rounded; for a rate planned from counts `round(n·q)`, half to even (`core:3215-3220`).
2. **Effect.** `θ = ln(1 + L·c)`; `d = ln(1 + (L·c - L0)/(1 + L0))`, or the difference of the two logarithms when that ratio is not finite or rounds to -1 (`core:1497-1508`). Note that `L` is an effect on takers and `L0` is the null on the assigned.
3. **Variance**, in logarithms (`core:1426-1473`): `k = v/m0²`; mean or ratio `S² = k·e^{-2θ}/N_t + k/N_c`; rate `S² = k·(e^{-θ} - m0)/(1 - m0)/N_t + k/N_c`.
4. **Noncentrality** `λ = d/√S²`, infinite past the float range (`srch:63-71`).
5. **Degrees of freedom** (`core:1607-1643`): none unless clustered. `K = ⌈n/size⌉` clusters per arm from **assigned** units; represented clusters `K' = ⌊K·participation⌋`, taken as the nearest whole number when the product is within `ulp(K·p) + K·ulp(p) + p·ulp(K)` of it; `ν = min(K'_t, K'_c) - 1`. Fewer than 2 represented in an arm refuses.
6. **Power** (`nt:706-752`), with `p` the tail level of §4.1:
   - `λ = 0`: `2p` two-sided, `p` one-sided. `λ` infinite: 1 on the test's side or two-sided, else 0.
   - Normal: two-sided `Φ(λ - z(p)) + Φ(-z(p) - λ)`; greater the first term, less the second.
   - Clustered: `t = T(p, ν)`, and the same with the noncentral t: greater `P(T'(ν, λ) > t)`, less `P(T'(ν, -λ) > t)`, two-sided the sum. `t` infinite refuses (`tails:87-101`).

### 2.2 Sample size

The smallest `n_t >= floor` with power (§2.1) at least the target **and** the log-scale guard of §2.4 met (`core:4373-4415`). Both improve as an arm grows, so the first size that passes ends the search; how it is searched does not matter. Sizes without a t reference (`ν <= 0`) do not pass. No size up to `⌊1.797e308 · min(a, 1-a)⌋` passes: refuse. Checks before the search, in this order (`core:4516-4542`): greater with `d < 0`; less with `d > 0`; `d = 0`.

The closed formula `((z(p) + z(1-target))²·s²/d²)`, with `s²` the variance at one unit in total, is only a starting point: it leaves out the smaller tail, the guard, the t and the floor (§11).

### 2.3 Smallest detectable effect (`core:2677-2727`)

The answer `m` is relative to the null. **Its absolute lift** is `A(m) = (L0 + (1 + L0)·(m·c))/c`, and `m` itself at `L0 = 0` (`core:2360-2366`). Direction: down for "less", up otherwise.

**The distance and place of a candidate `m`** (`core:2368-2420`):
- `m = 0` or `L0 = 0`: `d = ln(1 + m·c)`, `θ = ln(1 + L0) + d`. Not admissible when `θ >= LMAX`, or when the implied lift (`A(0)` at zero, else `(e^θ - 1)/c`) is not finite or not above -1.
- Otherwise it is scored exactly as a supplied lift `A(m)` (§2.1 step 2), so that power at the reported lift equals the power reported. Not admissible when `A(m)` is not finite, not above -1, or `θ >= LMAX`. A `d` on the wrong side of the null counts as the null.
- A rate follows §3.2; a decrease whose rate rounds above one counts as the null.

**Steps**
1. **Nearest admissible effect** `m_lo` (`core:2537-2596`): 0 when the null is admissible. Otherwise, with `θ0 = ln(1 + L0)` and the floor `θ_f = ln(1 - c)`:
   - `θ0 > θ_f` (the null's own lift among takers overflows): an increase is unrepresentable; a decrease starts at the first admissible float, unless the skipped band, up to its most detectable point, already reaches the target: unrepresentable.
   - else (the null lies below everything partial uptake can reach): a decrease is unattainable, `empty_admissible_direction`; an increase starts at the first admissible float above the floor.
2. Power at `m_lo` already reaches the target: with `m_lo = 0` there is no smallest effect, `at_or_below_null_power`; else `m_lo` is the answer.
3. **Farthest candidate that can help.** Up: the last admissible float; below target there, an unbounded metric is unrepresentable, a rate is unattainable (`bounded_rate_ceiling`, with the power there). Down: power rises to one peak and falls (§2.3.1); use the peak when it is nearer than the last admissible float. Below target there: compare the power at `min(peak, wall)`, `wall = min(-θ_f, θ0 - θ_f)`; at the target: unrepresentable; else unattainable, `noncentrality_peak` when the peak is nearer than the wall, `relative_lift_floor` when not, with that power.
4. The answer is the first float between `m_lo` and that candidate whose power reaches the target: the answer reaches it, the float before does not. Bisecting the ordered floats finds it.
5. The guard of §2.4.
6. With `L0 ≠ 0`: when `A(m) = A(0)` in floats, the null's own rounding produced the power: `numerical_resolution` (`core:2422-2439`).

The reported power is the power at the answer, not the target.

**2.3.1 The peak of a decrease** (`core:2270-2302`, `core:2598-2626`). Along `θ = θ0 - d`, `S² = A·e^{r·d} + B`. The most detectable distance is `d = y/r` with `e^y·(2 - y) + 2B/A = 0`. Mean or ratio: `r = 2`, `B/A = (N_t/N_c)·e^{2θ0}`. Rate: `r = 1`, `B/A = p0·((1 - m0)·N_t/(m0·N_c) - 1)`, `p0 = m0·e^{θ0}`. The root is in (1, 2) for `B < 0`, 2 at `B = 0`, above 2 otherwise (solve `y + ln(y - 2) = ln(2B/A)`).

### 2.4 The guard on the log scale (`core:2148-2253`)

The analysis refuses a lift whose combined log-scale error is 0.5 or more (plain §6.1). Where it will use that test, a plan must stay **strictly below 0.5**: a fixed-horizon, unclustered, randomised plan without an absorbed factor and not decided from counts. Uptake, clusters, an absorbed factor, an "observational" label and sequential plans have no guard.

`se = hypot(s_t, s_c)`, `s = exp((ln V - ln N - 2 ln μ)/2)`, with control `V = v`, `μ = m0`; treatment `μ = m0·(1 + L·c)`, and `V = v` for a mean, `v·μ(1-μ)/(m0(1-m0))` with `μ <= 1` for a rate (0 variance gives 0). For an effect search `μ = m0·(1+L0)(1+m·c)` at `m = 0` or `L0 = 0`, else `m0·(1 + A(m)·c)`.

- **Size**: part of what a size must pass, so a noisy metric can need more units than power asks: 417 instead of 316 (ran: `reference.noisy_log_guard`).
- **Effect**: growing the effect shrinks only treatment's error. Up: the first float past the power answer that also passes. Down, or none passes: `delta_method_unreliable`, with the error at the farthest effect.
- **Power of a supplied effect** is reported even where the guard fails; only its companion effect is missing.

## 3. The metric kinds

### 3.1 Mean and ratio

As §2. They differ only in how the baseline is built. The kind of the procedure, not of the baseline, picks the variance shape: a rate baseline under a mean procedure is planned as a mean (ran: `options.metric_type_mismatch`). With no procedure given, the baseline's kind selects it, clustered when `cluster_icc > 0` or the size is above 1 (`core:4422-4427`).

### 3.2 A rate (conversion, retention) by the closed form

`m0` must be in (0, 1). **A treatment rate is judged as written** (`core:1523-1596`): `dec(m0)·(1 + dec(L)·dec(c))` for a supplied lift, `dec(m0)·(1 + dec(L0))` for the null, `dec(m0)(1 + dec(L0))(1 + dec(m)·dec(c))` for a composed candidate. Above 1: refuse (a candidate is not admissible). Exactly 1, or below 1 while `ln m0 + θ` rounds above 0: put `θ = -ln m0`, keep `d`. So +25% on 0.8 is planned and the next float above it is refused.

### 3.3 Which rates are planned by the closed form

A rate is **decided from counts** when it is unclustered, has no CUPED or absorbed factor, is fixed-horizon and is not winsorized (`core:2873-2892`). With a prior it is still so decided at analysis, but planned by the closed form without the guard (`core:2895-2899`).

A plan decided from counts is enumerated by `conversion-exact`, unless, under `conversion_inference="auto"`, both hold at its treatment rate `p_t = min(1, e^{ln m0 + θ})` (`core:2970-2975`):
- its counts are dense almost surely: with `M = max(412, ⌈145·z(p)⁴⌉)`, the chance that any of the four success and failure counts is below `M` is at most 1e-6 (`route:211-216`, `route:326-357`);
- the lattice is too large: the product over arms of `F⁻¹(1 - 5e-13) - F⁻¹(5e-13) + 1` binomial counts exceeds 100,000 (`bin:173`, `bin:206`, `bin:1424-1431`).

Then every formula of §2 applies, with whole analysed counts and no guard. A smallest effect is closed-form only when every effect from the null to the answer is; a size only when the answer is. `finite_sample` always enumerates. All closed-form rate rows of the saved calls reproduce with this rule.

### 3.4 A quantile

Unit `quantile` owns the readout; this is what sizing adds. `y` is the pilot's sorted control sample of size `m`, `α` the undivided level of §4.1, `z = z(α/2)`.

**Ranks at size n** (`quant:308-339`): `a - 1` is the largest `k` with `P(Bin(n, quantile) <= k) <= α/2`; `b = n - a' + 1` with `a'` the same for `1 - quantile`. None when `a < 1`, `b > n` or `b <= a`. **Facts of a sample** (`quant:375-423`): `point` the interpolated quantile; `floor` the log gap to the nearest other positive value; `cell` the smallest step between repeated values around the point times the share of units whose value repeats; `rep` the repeated values the 95% ranks span. **Half-width** (`quant:426-439`): `(ln hi - ln lo)/2` when the ranks at the pilot's size hold no tie or `rep >= 12`; else push both ends out by `min(cell, hi - lo)/4` and take the largest of the two log distances from the point and `floor`. The error is half-width / `z`.

**At another size n** (`core:1215-1400`):
- `rep_n = ⌊1 + (rep - 1)·√(m/n)⌋`, 0 when `rep = 0`; `floor` and `cell` move by `max(0, 1 - m/n)` toward their limits, `cell` of the sample with every value doubled and `ln(1 + cell/point)`.
- No tie in the pilot's ranks: the log distances of the pilot's two ends from the point are multiplied by `√(m/n)`.
- With ties and `n ≠ m`: average the half-width over a Normal shift `δ` of standard deviation `√(quantile(1-quantile)·|1/m - 1/n|)`, reading point, ends as the pilot's values at `quantile + δ`, `a/n + δ`, `b/n + δ` (rank `⌊m·p + ½⌋`, kept in 1..m). The integrand is constant between the shifts at which one of the three reads changes value (`(i + ½)/m` for a change after rank `i`), so the average is a finite sum: each piece's Normal mass times the half-width at its midpoint. Shifts are kept within ±8 standard deviations and within `[(a-½)/m - a/n, (m-n+b+½)/m - b/n]` for `n < m`, `[(b-n+m-½)/m - b/n, (a+½)/m - a/n]` for `n > m`; the end pieces take the tails.
- `S² = se(N_t)² + se(N_c)²`, analysed sizes rounded; the guard uses the same two errors. Normal reference.

**Size: the search grid decides the answer** (`core:1806`, `core:1809-1978`). Power is not monotone in `n`. Assigned sizes are tried in increasing order from `f`, the first size at which both arms have ranks (and at least 20 analysed units), to `⌈2^40/q⌉`:

`f`, `⌊m/q⌋`, `⌈m/q⌉`, `⌈2^40/q⌉`, the last size at which each arm still has `rep_n >= 12` and the one after, and `⌈f·2^(k/4)⌉` for `k = 0, 1, ...`: **four per doubling**.

A size with no positive interval is passed over. At the first grid size that passes power and guard: bisect between it and the grid size before; go to the start of the run of sizes with the same analysed counts; then walk down, run by run, until `⌈1/(min(quantile, 1-quantile)·min(1, (1-a)/a)·q)⌉` sizes in a row fail; the smallest passing size met is the answer. When one unit fewer has the power but not the guard, warn (§10). None passes: §7.3.

### 3.5 Cochran's Q (belongs to `heterogeneity`)

Fixed effects (`core:5077-5144`): `λ = Σ w_k(θ_k - θ̄_w)²`, `w = 1/var`, centred on the smallest-variance segment; power `P(χ'²(K-1, λ) > χ²_isf(α, K-1))`, 1 when a contrast leaves the float range or `√λ >= √crit + 40`. Random spread `τ` (`core:5147-5210`): equal variances, `P(χ²(K-1) > crit/(1 + τ²/var))`; else the noncentral form with `λ = τ²(Σw - Σw²/Σw)`.

## 4. From plan to level, and to rows

### 4.1 The level a plan is tested at (`ac:315-536`)

| Role | Family size `s` | Level `f` | Side |
|---|---|---|---|
| primary | `comparisons` | `alpha` | as declared |
| guardrail | 1, whatever `comparisons` | `alpha` | one-sided, from the favourable direction or the declared side |
| secondary, fixed horizon | `secondaries · comparisons` | `q` (default 0.10), not `alpha` | as declared |
| secondary, sequential | `secondaries`, plus one when an uptake policy joins the family | `min(alpha·s, q)` | as declared |

`α = f` when `s = 1` without a family, else `down(f/s)`; the tail level is `p = α` one-sided and `down(f/(2s))` two-sided (`comp:300-343`). A quotient below the smallest float refuses. A one-sided `f` must be below 0.5. Several primaries have no option: the analysis divides by primaries times arms (plain §4.3), so the user passes that product as `comparisons`.

A secondary is planned at `q/s`, the level at which it is found when it is the only finding: conservative for step-up selection. Its row is estimated at `alpha`, kept as `member_alpha`, which only the routing of counts reads.

### 4.2 What the baseline adds to the procedure (`sh:119-147`)

`compliance ≠ 1` makes an undeclared design an encouragement; `trigger_rate ≠ 1` a triggered population; `icc ≠ 0` an absorbed factor; `cuped_rho ≠ 0` with no CUPED method anywhere makes CUPED the decision method. When a CUPED method exists but is not the decision, `cuped_rho` is set to 0 (`core:1674-1676`).

### 4.3 The result

Size and power carry the companion effect: §2.3 at the same sizes and target, or null with its reason. Reported counts: `n_total = n_t + n_c`; clusters `⌈n/size⌉` per arm, summed; triggered units `round(N_t)` and `round(N_t + N_c)`, present only when `q < 1`. `effective_var` is `v` after §4.2.

### 4.4 Curves (`cur:378-450`)

Exactly one of `relative_lift` and `target_power`. Rows in the order sizes, then lifts or targets, then procedures, duplicates kept. Each row is one solver call; the design's target is replaced by the row's. `duration_days = ⌈7·n_total/units_per_week⌉`. `alpha` is the row's `α`. Threads are used only for sequential rows and change nothing. The frame defaults to pandas, then polars, then pyarrow (`lit:24-36`); optional counts are float columns.

## 5. State between calls

Planning registers nothing. A baseline's saved form is its JSON dump, fields in declaration order, `metric_type` left out when it is `mean`; a quantile adds `metric_name`, `quantile_q`, `pilot_values` ascending (`core:510-555`, `core:828-843`). Reading it back runs §1.4 again; `metric_type = "quantile"` selects the quantile class and needs at least two finite values, re-sorted; an edited `mean` or `var` of a quantile changes nothing; an edited level plans differently. `model_copy` does not validate. A saved result must satisfy: power in [0, 1]; both bounds or none, enclosing the power, and equal to it at the lower end under `lower_bound`; an effect or a reason, not both; the effect above -1; `effective_var` positive (`core:1119-1151`).

A sequential plan returns the declaration to register, `asymptotic_mean` with `expected_decision_sample_size = n_total`; passing it back into planning refuses.

## 6. Unavailable results

A size or power row keeps its answer; only `mde_relative` is null. `minimum_detectable_effect` and an effect curve refuse instead.

| Reason | When |
|---|---|
| `at_or_below_null_power` | the target is at or below the power at the null (§2.3 step 2) |
| `unattainable` | `noncentrality_peak`, `relative_lift_floor`, `bounded_rate_ceiling`, `empty_admissible_direction` |
| `unrepresentable` | an answer exists, no float lift expresses it |
| `numerical_resolution` | §2.3 step 6 |
| `delta_method_unreliable` | §2.4 |

A size is still found for a target at or below the null's power.

## 7. Refusals

Kind: A wrong argument, D bad data, U unsupported, R out of range. V/H: protects validity, or hygiene. Class is `InvalidRequestError` unless marked C (`CapabilityError`) or X (`UnsupportedRequestError`). "ran" names a saved call.

### 7.1 Baselines

| Code | Condition | Kind | V/H | Ran |
|---|---|---|---|---|
| `power.finite` | `mean`, `var`, participation, cluster size or cv not finite; a lift; `tau_b` | A | H | `options.baseline_mean_var` |
| `power.baseline.mean`, `.var_zero_variance` | not above 0 | R | V | same; `edges.pilot_no_variance` |
| `power.baseline.cuped_rho`, `.compliance`, `.trigger_rate`, `.icc`, `.cluster_icc`, `.avg_cluster_size`, `.cluster_size_cv` | §1.4 | R | V | `options.baseline_*` |
| `power.baseline.cluster_participation`, `.cluster_participation_triggered`, `.cluster_participation_untriggered`, `.cluster_analyzed_mean`, `.cluster_icc_avg` | §1.4 | R/A | V | `options.baseline_cluster_participation` |
| `power.baseline.summarystats_bound_pilot` | pilot of fewer than 2 units | D | V | `options.from_summary` |
| `power.baseline.confidence`, `.confidence_produces_non` | outside (0, 1); the bound overflows | A | H | `directed.pilot_bound_not_finite` |
| `power.baseline.mean_den` | denominator mean not above 0 | R | V | `options.from_ratio` |
| `power.quantile_baseline.pilot_values_missing`, `.cuped_unsupported`, `.metric_not_quantile` | fewer than 2 values; `rho ≠ 0`; wrong metric, or a quantile baseline under another kind | A | V | `state.refused_restores`, `options.metric_type_mismatch` |
| `estimation.quantile.values_contain_non`, `.values_one_dimensional`, `.too_small_bound`, `.quantile_positive_log`, `.degenerate_spread_order` | values not finite; nested; no ranks at this size; an end not above 0; no spread | D | V | `state.saved_baselines`, `unavailable.quantile` |
| `model.field.type`, `.missing`, `.literal`, `.range`, `.nonfinite`, `.unknown` | a field of a declaration; `SummaryStats` and declarations below too | A | H | `options.*` |

### 7.2 Read from a pilot (`analysis.planning_baseline.*` are C)

| Code | Condition | Kind | V/H | Ran |
|---|---|---|---|---|
| `kernel.run.reader_required`, `facade.analysis_config.unknown_metric_declared` | no reader; metric not declared | A | H | `ingress.unit_summary` |
| `analysis.planning_baseline.quantile_source_unavailable`, `.quantile_insufficient_data` | moments file; fewer than 2 values | U/D | V | `ingress.moments`, `edges.pilot_no_variance` |
| `analysis.planning_baseline.covariate_source_unavailable` | CUPED declared, moments without the covariate | U | V | `directed.moments_without_covariate` |
| `analysis.planning_baseline.cuped_no_residual_variance` | §1.3 step 3 | D | V | `edges.pilot_no_variance` |
| `estimation.cuped.covariate_zero_variance` | the covariate is constant in every arm | D | V | same |
| `analysis.planning_baseline.cluster_icc_not_estimable` | fewer than 2 control clusters, or one unit in each | D | V | same |
| `analysis.planning_baseline.ambiguous_compliance` | treatment arms' uptake contrasts differ; lists them, smallest first | D | V | `ingress.encouragement` |
| `analysis.planning_baseline.trigger_evidence_unavailable` | declared trigger, no population or counts in the artifact | U | V | `ingress.trigger` |
| `query.integrity.trigger_arm_missing` | the trigger never fires in some arm (`trig:14-30`) | D | V | `directed.trigger_silent_arm` |
| `analysis.planning_baseline.trigger_metric_population_unavailable` | clustered and triggered, outcome missing for an eligible control unit | D | V | `directed.clustered_trigger_outcomes` |
| `estimation.armstats.arm_stats.group_summary_moment` | sums overflow | R | H | `edges.pilot_numbers` |
| `analysis.planning_baseline.design_unavailable`, `.trigger_membership_unavailable`, `.trigger_population_inconsistent` | no declared design; counts missing; counts disagree with the rows | D | V | **read, not run**: earlier checks answer first |

Refusals while binding the pilot belong to plain §7.1 and the warehouse unit. Saved here: `source.frame.input_type`, `.control_missing`, `.metric_missing`, `.null_identity`, `.unassigned`, `.duplicate_units`, `.non_finite`, `.cluster_capability`, `.quantile_no_moments`; `frame.validation.metric_value_missing`, `.metric_covariate_column`; `query.fact_resolution.pass_exactly_one`; `evidence.cluster_unavailable`; `moments.plan.invalid`; `artifact.evidence.unavailable`, `artifact.extension.missing`; `source.frame.switchback.metric`.

### 7.3 Solvers and curves

| Code | Condition | Kind | V/H | Ran |
|---|---|---|---|---|
| `power.procedure_armplanningprocedure`, `power.power_solvers_relative` | not a procedure; an absolute decision | A/U | H | `refusals.wrong_types`, `options.value_scale` |
| `power.planned_looks_positive`, `power.planned_looks` | not a whole number; below 1, also at a fixed horizon | A | H | `options.planned_looks` |
| `power.bounded_metric.baseline`, `.rate_above_one` | §3.2 | R | V | `options.bounded_rates` |
| `power.core.n_per_arm_int`, `.n_per_arm_min` | not a whole number (Booleans and 100.0 are not); below `floor` | A | H | `options.n_per_arm` |
| `power.require_relative_domain` | a lift at or below -1 | R | V | `options.relative_lift` |
| `power.relative_lift_lies`, `power.relative_lift_lies_above_null`, `power.size_design_relative` | §2.2: wrong side; at the null | A | V | `options.null_lift` |
| `power.sample_size_detecting` | §2.2: no size; or a counted rate whose treatment rate is 0 | R | H | `directed.size_beyond_float64`, `directed.rate_boundary_sizes` |
| `power.cluster.too_few_clusters` | §2.1 step 5 | R | V | `options.baseline_avg_cluster_size` |
| `estimation.tails.unresolvable` | the t critical value is not finite | R | H | `directed.cluster_critical_value_beyond_float64` |
| `power.minimum_detectable_effect.unattainable`, `.unrepresentable`, `.numerical_resolution`, `.delta_method_unreliable`, `.design_search_minimum` | §6 | R | V | `unavailable.*` |
| `power.quantile_size_search_unreachable` | no size has the power; context: the largest of the grid's powers and of the power at the error's limit (both arms at `n → ∞`), and `recording_grid` when the target is at or above it, else `sample_size_limit` | R | V | `unavailable.quantile` |
| `power.quantile_size_search_delta_method_unreliable` | sizes with the power exist, none passes the guard; the smallest such error | R | V | same |
| `power.exactly_one_relative`, `power.scalar_numeric_sequence`, `power.empty`, `power.curve.n_per_arm_int`, `power.curve.n_per_arm_min`, `power.units_per_week_finite_positive`, `power.max_workers_positive`, `power.max_workers` | curve arguments; the curve's own floor is 2 | A | H | `curve.arguments`, `curve.sequential` |
| `power.power.check`, `power.power.effective_var`, `power.power_bounds_paired`, `power.power_bounds_enclose`, `power.power_bounds_required`, `power.power_is_lower_bound`, `power.mde_relative_unavailable`, `power.mde_unavailable_reason` | an edited result (§5) | D | H | `state.result_invariants` |
| `estimation.diagnostics.alpha`, `estimation.meta.var_finite_strictly`, `power.need_least_segments`, `power.tau_b`, `power.theta_contains_non`, `power.theta_var_one`, `power.theta_var_same` | Cochran's Q arguments | A | H | `combination.segment_heterogeneity` |
| `power.log_exp_needs`, `power.noncentral_t_unresolved` | internal | R | H | **read, not run**: no input found |

### 7.4 Procedures

| Code | Condition | Kind | V/H | Ran |
|---|---|---|---|---|
| `arm_planning.secondary_requires_count`, `.secondaries_without_secondary_role`, `.preferred_direction_without_guardrail_role` | role and its options disagree | A | H | `options.role_secondary`, `options.role_guardrail` |
| `arm_planning.guardrail_requires_one_sided`, `.guardrail_neutral_requires_direction`, `.guardrail_preferred_direction_conflict` | a guardrail without a side, or with two | A | V | `options.role_guardrail` |
| `arm_planning.sequential_secondary_one_arm`, `.inference_spec_segments_unplannable`, `.inference_spec_registration_unplannable`, `.inference_spec_expected_n_unplannable`, `.inference_spec_adjustments_unplannable`; `sequential.registration.invalid` | declarations planning cannot use | U | V | `options.inference`, `directed.registered_inference`, `options.compliance_policy` |
| `sequential.route.unsupported` (C) | a null at or below -1; `always_valid`; a trigger under a sequential plan; a registered runtime policy; a signed ratio | U | V | `options.null_lift`, `refusals.unsupported_combinations` |
| `decision.relative_decision.one_sided_nominal`, `allocation.alpha.underflow` | §4.1 | R | V | `options.alpha` |
| `decision.family.axes_contain_unknown`, `.axes_contain_duplicates`, `.axes_use_canonical`, `.uncorrected_policy_empty`, `.policy_least_one`; `decision.arm_planning.scalar_power_unsupported_family`, `.uncorrected_family_size` | the full constructor's family | A/U | H | `refusals.procedure_fields` |
| `conversion_inference.finite_sample.metric_type`, `.cuped`; `estimation.binomial.finite_sample_unavailable` | `finite_sample` on a non-rate; with CUPED; clustered, with a prior, sequential or adjusted | U | V | `options.conversion_inference`, `directed.finite_sample_declared_by_hand` |
| `power.cuped_linear_unavailable` | several covariates | U | V | `refusals.cuped_methods` |
| `readout.metric.percentile_winsorization` (C) | percentile caps outside a two-sided, plain, unsegmented plan | U | V | `refusals.winsorization` |
| `arm.baseline.iid_cluster_knobs`, `.cluster_size_required`, `.compliance_undeclared` (C) | cluster fields without a clustered plan; a clustered plan with size 1; uptake under an "observational" label | A | V | `options.clustered`, `refusals.procedure_fields` |
| `arm.baseline.absorption_undeclared`, `.triggering_undeclared`, `.cuped_undeclared` (C) | the same for the other fields | A | V | **read, not run**: §4.2 fills them in first |
| `arm.inference.cluster`, `arm.adjustment.cluster_cuped`, `arm.adjustment.cluster_prior`, `arm.metric.quantile_cluster` (C); `arm.adjustment.sequential_prior`; `arm.metric.quantile_cuped`, `arm.metric.quantile_sequential`, `readout.metric.quantile_alternative` (X) | unsupported pairs; a quantile is planned two-sided against 0 only | U | V | `refusals.unsupported_combinations` |

From other units' solvers, saved here once: `power.binomial_arm_ceiling_exceeded`, `power.binomial_arm_ceiling_below_smallest_design`, `power.binomial_tail_level_unrepresentable`, `power.boundary_crossing_quadrature`, `readout.metric.quantile_breakout`, `power.binomial_enclosure_requires_counts`.

### 7.5 Which fault wins, and uncoded errors

Solver order (`core:4504-4542`, `core:4809-4831`): default procedure from the baseline · procedure type · its own fields · relative decision · several covariates · baseline fields · quantile baseline under another kind · CUPED with `finite_sample` · §7.4's unsupported pairs (trigger with sequential, percentile caps, baseline fields, cluster pairs, sequential pairs, quantile pairs) · quantile side · `finite_sample` · design · looks · baseline and null rate · **size** · **lift** (finite, above -1, rate) · side and null · clusters. A curve checks: one of lift and target · procedures and looks · design · sizes · `units_per_week` · `max_workers` · lifts or targets are not empty · then row by row. Ran: `directed.two_faults`, 19 pairs.

Uncoded today (class only): a mapping or `None` as baseline without a procedure (`AttributeError`); a number or `SummaryStats` as baseline, a number or text as design, malformed JSON, a fractional `comparisons` (`ValidationError`); a lift that is text, `None`, a list or a `Decimal`, `comparisons` as text (`TypeError`); sizes past the float range (`OverflowError`); `to_frame("numpy")` (`ValueError`).

## 8. Missing data

A pilot's missing outcome, covariate, group and unit follow plain §1.3 and §8; nothing is added here. A unit without a metric value is not in an event-average metric; when clustered and triggered that refuses (§7.2). An absent companion effect is null with a reason, never 0.

## 9. Random procedures

None.

## 10. Notes and diagnostics

| What | Condition | Content |
|---|---|---|
| warning `power.quantile_size_at_delta_method_limit` (`core:2133-2145`) | a quantile size set by the guard, not by power | `n_per_arm`, the planned error, 0.5 |
| `power_basis` | `asymptotic` here; `exact` or `lower_bound` from `conversion-exact` | |
| `numerical_qualification` | `closed_form_model_only_v1`; sequential `sequential_crossing_quadrature_v1`; enumerated `scipy_special_function_error_model_conditional_v1` (`core:1003-1019`) | a label of the basis |

`planned_enclosure` (`core:4770-4796`) is an internal diagnostic no public name reaches: it runs the checks of §7.5, refuses a plan not decided from counts, and returns the enumeration's parts. One saved call records it (`directed.planned_enclosure`). It is **not carried**; nothing a user can call loses anything.

## 11. Numerical care that changes outputs

Each step was replaced by its plain form, one at a time, over every recomputed call. "Moves" means above 1e-12 relative, or a changed label.

| Step | Plain form tried | Saved calls that move | By how much |
|---|---|---|---|
| Search for the smallest size (§2.2) | the closed formula, rounded up | 20 calls | one unit in common plans (30,919 against 30,920); 316 for 417 where the guard binds; 3,554 for 8 where the target is below the null's power; 0.0002% at large sizes, from rounding the rare tail |
| Answer that reaches the target itself (§2.3 step 4) | `brentq` | `state.pilot_to_plan`: the size for a found effect is 92 instead of 91; targets of 1 - 1e-6 and nearer, or just above `α` | 4e-11 to 1e-3 of the effect; else under 1e-12 |
| Rate judged as written (§3.2) | float products | `options.bounded_rates`, 54 values | +25% on 0.8 or a 25% null on 0.8 flips from a plan to a refusal |
| Exact ratio variance (§1.1) | floats | `options.from_ratio` only | a variance of 2.8e-16 by 20%; a proportional pair turns from refused to planned |
| Tail level by survival functions | `ppf(1 - p)` | 4 calls with `p` at 1e-9 or below, or 1,000 arms | 2e-9 of an effect at 1e-9; an answer lost at 1e-300 |
| Distance by one `log1p` (§2.1) | difference of logarithms | 4 calls with adjacent floats or effects near 1e-16 | up to a factor of 3 there |
| Variance in logarithms | `k·(e^{-2θ}/N_t + 1/N_c)` | sizes above 1e15, means of 1e±300 | the last digits of a size no float resolves |
| Cluster ratios read to the nearest whole (§1.4, §2.1) | floats | `directed.participation_rounding` only | one cluster fewer (28.999999999999996); a refusal where one unit contributes per cluster |
| Noncentral t (§12.1) | `scipy.stats.nct.sf` | 3 values below 1e-196 | elsewhere under 1e-12 |
| Student quantile, `down`, exact pilot sums, exact CUPED variance, exact uptake shares | `t.isf`, `/`, `sum`, floats, floats | none | |

**What the last digits depend on:** SciPy `ndtr`, `ndtri`, `chi2.isf`, `betaincinv`, `betainccinv`, `betaln`, `log_ndtr`, `binom.ppf`, `.isf`, `.cdf`; C `log`, `exp`, `log1p`, `expm1`, `hypot`.

**Saved values that are rounding noise or sit at the edge of floats** (compare them loosely or by reason): `options.from_ratio.near_proportional` (variance 2.8e-16) and `.large_offsets` (3e-30); effects under `unavailable.numerical_resolution` (4e-17) and `directed.saturated_noncentrality` (5e-324); `unresolved_interval` ends of 5e-324; `lift_one_ulp_from_null` and `lift_next_float_above_null`; tails near 1e-200 in `directed.cluster_t_reference`; `edges.pilot_numbers.ratio_large_offset` (variance 1.3e-16, real but hanging on offsets of 1e9). No list in this unit's refusals changes order between processes.

## 12. Published procedures

### 12.1 Noncentral-t tail

`T' = (Z + λ)/W`, `W = √(χ²_ν/ν)`. With `u = ln W`: `P(T' > t) = ∫ f(u)·Φ(λ - t·e^u) du`, `ln f = k - (ν/2)(e^{2u} - 1 - 2u)`, `k = ½ ln(ν/π) - [lnΓ(ν/2) - (ν/2 - ½)ln(ν/2) + ν/2 - ½ ln 2π]` (Stirling's series for the bracket from `ν/2 = 10`; the series of `e^x - 1 - x` below ½). The integrand is log-concave: find its top, go out on each side to `e^-50` of it, and sum 4,000 equal steps. For `λ > t` compute the chance of missing and subtract. A hundred lines; every saved clustered power reproduces to 1.7e-13 or better, against 752 lines today (panels, a series by Gil, Segura and Temme (2023), fallbacks). `scipy.stats.nct` agrees to 4e-10 or better over 4,000 random plans with power above 1e-5 (`nctscan.py`) and is enough at the engineering standard's 1e-9.

### 12.2 The rest

| Procedure | Use | Source |
|---|---|---|
| Upper confidence bound of a variance | §1.2 | chi-square quantile, Normal data; the 80% is this package's choice |
| Design effect with unequal sizes | §1.5 | Kish (1965): `(1 + cv²)·m̄` in place of `m̄` |
| Intraclass correlation from one-way analysis of variance | §1.3 step 4 | Fisher; `n0` for unequal groups |
| Delta method for a log ratio | §2.1 | textbook |
| Noncentral chi-square power of Cochran's Q | §3.5 | exact for Normal estimates with known variances |

Constants of this package, not published: the guard 0.5, `412` and `145` (plain §12.5), `1e-6`, `5e-13` and `100,000` cells of §3.3, `12` repeated values, four grid steps per doubling, `0.999` as the largest correlation read from a pilot, `2^40` units.

## 13. Result fields

`=` marks a field recompute compares on every closed-form and quantile row.

| Field | Meaning |
|---|---|
| `n_per_arm` = | assigned **treatment** units |
| `n_total` = | assigned units, both arms |
| `power` = | §2.1 at those sizes; at the found effect for an effect search |
| `power_lower`, `power_upper`, `power_basis`, `numerical_qualification` = | null, null and the labels of §10 here |
| `mde_relative`, `mde_unavailable_reason` = | §2.3, relative to the null; §6 |
| `effective_var` = | §1.5 after §4.2; a quantile's §1.3 step 7 |
| `n_clusters_per_arm`, `n_clusters_total` = | null when not clustered |
| `n_triggered_per_arm`, `n_triggered_total` = | null when not triggered |
| `expected_n_total`, `inference_to_declare` = | sequential only; the declaration is compared, the size is not |
| `planned_metric_name`, `planned_quantile` = | quantile only |
| curve: `solve_for`, `relative_lift`, `target_power`, `alpha`, `duration_days` = | the row's question, its `α`, §4.4 |
| curve: `expected_duration_days` | sequential |
| baseline: the fields of §1.1, `design_effect`, `effective_var` = | §1.5 |

How a result prints is presentation and was not compared.

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/planning.py`, `increment/closed_form.py` and `increment/pilot.py`. File names and line counts below are the proposal's.*

`planning.py`, one core file, owns three declared values and one loop.

```
Baseline   kind, mean, var; rho, absorbed, uptake, eligible;
           cluster (size, icc, cv, taking_part) or none; values (quantile) or none
Shape      share of treatment, and n_control or n_treatment, or neither
Point      power, lower, upper, basis            one evaluation
Plan       n_control, n_treatment, n_total, lift, power, alpha, alternative;
           clusters, eligible units; basis, lower, upper; reason
```

`power_at(baseline, n_t, n_c, lift, test) -> Point` holds §2.1; `sample_size` and `mde` are searches over it. Everything a unit replaces is that one function, or the whole search.

| Piece | Holds | Lines (estimate) |
|---|---|---|
| values and their checks | §1.1, §1.4, §1.5, `Plan` | 220 |
| `power_at`, guard, clusters | §2.1, §2.4, §3.2 | 160 |
| the two searches | §2.2, §2.3 | 230 |
| `from_data` | §1.3 | 140 |
| the role's test, dispatch | §4.1, §4.2, §7.5 | 110 |
| in `numerics.py`: noncentral t | §12.1 | 10 with SciPy's, 100 without |

About **870 lines** (the proof script's parts, plus docstrings) against 7,446 today, without the quantile (200, to the quantile unit) and the enumeration. Of today's `core`, about 2,260 lines are other units' searches; docstrings, comments and blank lines outside those are 1,500 across the unit; the noncentral t is 752; curves (450) become a loop over `incr.power`.

**From the core** (`docs/development/core.md`): `Test` (level, side, null); `numerics` (the t quantile, `down`, exact sums); `compare.py`'s covariate slope and its small-counts rule; `reading`'s `Reading`; `errors`.

**What the core lacks for this unit**

1. **`solve(...)` has no signature.** Proposed: `solve(question, baseline, shape, lift, test) -> Plan`, `question` one of `size`, `power`, `effect`. Three units need their own search, because power is not monotone (counts, quantiles) or is certified (sequential); a unit with only its own power hands back `power_at`. **Settled since:** `solve(request)`, in `docs/development/core.md`.
2. **`plan.py` must say what test a metric would be planned at, without data**: `planned_test(spec, metric) -> Test`. A secondary is planned at `fdr/m`, a level no cell is ever cut at first, so the split `plan.py` makes for `cut` does not give it. Sequential members use `min(alpha·m, fdr)/m`.
3. **The covariate slope is needed over every arm of the pilot**, weighted by `1/n`; `docs/development/core.md` offers it for two arms.
4. **A clustered baseline needs the spread between units**, and `Moments` of a clustered reading are over cluster totals. `needs` must be able to ask for values, or the reader must also return per arm the unit-level sums of squares and per cluster `Σy` and count; from those §1.3 step 4 follows without rows.
5. **`Arms` counts enrolled units only.** §1.3 step 5 needs eligible units and contributing clusters beside them, per arm, and `Reading`'s sets of units need `eligible` beside enrolled and kept.
6. **The small-counts rule must work before data**: `compare.py` applies it to counts; planning needs its probability form (§3.3), which belongs in `exact.py` beside the enumeration, so that `planning.py` asks once and never learns the cell limit.

**Where `docs/development/core.md` and `docs/api.md` do not fit**

- `docs/development/core.md` gives `planning.py` "the solvers' search" and no owner for `Baseline` and `Plan`. They belong here; `Baseline` must not sit in `design.py`, since `solve` units extend it.
- `Plan.lift` is an absolute lift; today's `mde_relative` is relative to the null. The new value is `A(m)` of §2.3 and the comparison converts. This also removes step 6's puzzle from the user's sight.
- `docs/api.md` sizes by `n_control`; today derives **control from treatment**, rounding up. Equal shares agree. With unequal shares `n_control=25_000` and today's rule differ by a unit; accept `n_treatment=` too, and size by treatment as today until the comparison ends.
- `Baseline.mean(mean, sd, rho=)` has no place for uptake, an eligible share, an absorbed factor or clusters. Proposed keywords: `uptake=`, `eligible=`, `absorbed=`, `cluster=incr.Clusters(size, icc, cv, taking_part)`, or only through `from_data` with a `design`; **needs a ruling**.
- `from_data(df, metric)` needs `control=` or `design=` to know the control arm; "a table of past users" with no arm is the plain case and has none.
- Reasons stay the five of §6; `Plan.reason` names one and `lift` is null.

**Not carried, and what a user loses:** the companion effect beside every size and power (call `mde` at those sizes); `power_curve` with its frame and `duration_days` (a loop and a division); the full procedure constructor; `planned_enclosure`; `numerical_qualification`. The first is the only one users read; keep it if the owner wants it, at the cost of a second search per call.

**Fix after the comparison ends:** defect 1 first (credit only the decision's covariate; the API has one covariate per metric, so it disappears if `from_data` ignores sensitivities), then 2, 3 and 4.

## 15. Today's known-truth checks (read, not run)

| Check | What it knows independently |
|---|---|
| `tcal:81-190` (slow, parameter recovery) | detection rate of the real pipeline on simulated negative-binomial counts at the planned size, within 0.07 of the power for that generator |
| `tcal:198-260`, `tcal:320` (parameter recovery) | a guardrail sized at a true lift of 0 passes at the target rate; false passes at the null boundary |
| `tclu:511-560` (parameter recovery) | equal and unequal clusters simulated: corrected sizes reach nominal power, uncorrected ones do not |
| `tabk:191-240` (parameter recovery) | the predicted cut in the error against `absorb_one_way` on simulated factors |
| `tqpr:96-140` (parameter recovery) | planned against measured power of a quantile readout at the median and the 90th percentile |
| `tcor:4498-4800` | noncentral-t tails against closed forms at 1, 2 and 3 degrees of freedom and against an odd-extension oracle |
| `tcor:3567-3680` | power and the smallest size against an independently written two-arm formula, and one unit fewer failing |
| `tcor:4269-4310` | the peak of a decrease against a scan |
| `tcor:2592-2676` | Cochran's Q for two segments against the Normal contrast; random effects by simulation (parameter recovery) |
| `tcor:5735-5760` | a quantile's planned error equals the readout's on the pilot at its own size |
| `tpb:448-500`, `tpb:660-720` | a pilot's CUPED credit equals the analysis's own error reduction; the ratio's correlation is that of its linearised score |
| `tpb:2108-2230` | every way in gives the unit summary's baseline |

Worth keeping: the four simulations, the closed forms of the t at 1 to 3 degrees of freedom, "one unit fewer fails", and the pilot's credit against the analysis.
