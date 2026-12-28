# Switchback planning by closed form: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it sizes a switchback without simulating it: power, smallest effect and size for paired orders and for a coin per window; the chance that a schedule cannot be analysed; and the certified bounds for the unit-cycle envelope test. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/sbplan_old.json.xz` with code that follows this note only (`pilot/evidence/sbplan/method/`: `recompute.py` with `notebased.py`; report `../reports/method.md`). Two parts are not proved that way: the checks a declaration or an edited saved result goes through (§1.1, §1.2, §1.5, the invariants of §5) ran on today's classes and were read from them, not predicted; and the binding and reduction of a pilot frame belongs to `switchback`.

**File keys.** Under `increment/`: `sbp` power/switchback.py · `pln` power/switchback_planning.py · `rul` power/_planning_rule.py · `grd` power/_switchback_guards.py · `win` power/switchback_windows.py · `sch` power/switchback_schedule.py · `ucp` power/unit_cycle.py · `uc` _unit_cycle.py · `suc` semantics/unit_cycle.py · `sb` switchback.py · `dec` decision.py · `comp` compatibility.py · `cor` power/core.py · `nct` power/_noncentral_t.py · `st` estimation/_student_t.py. Documents: `pm` docs/reference/planning-methods.md · `si` docs/reference/switchback-inference.md. Tests (§15): `t1` tests/power/test_switchback.py · `t2` tests/power/test_switchback_planning_calibration.py · `t3` tests/power/test_switchback_schedule.py · `t4` tests/power/test_switchback_windows.py · `t5` tests/power/test_unit_cycle_power.py · `t6` tests/simulate/test_unit_cycle_calibration.py · `t7` tests/test_window_admission_rule.py.

**Where the line is drawn.** In scope: `sbp`, `pln`, `rul`, `grd`, `win`, `sch`, `ucp`, the bounds in `uc`, and the two baselines a pilot of one of these laws gives. Left to others: how a pilot frame is bound, reduced and refused (`switchback`, `docs/development/methods/switchback.md`); how a plan becomes a rule (`decisions`, §4); every answer that simulates from a pilot (`sbplan_sim`): `switchback_profile_plan`, and the size and effect searches given a trajectory or conversion pilot.

**Notation.** `n` replicates (units, or blocks of a shared schedule); `δ` the effect in the metric's units; `δ0` the null of the rule; `α` its level; `s = ±1` the favourable direction (§4); `F(x)` the exact rational of a float; `down`, `up` the nearest float not above, not below; `fsum` the correctly rounded sum; `t_q(tail, ν)` the upper-tail Student-t quantile; `T(ν, c)` a noncentral-t variable; `Φ` the normal cdf; `p` the chance of control first, `q = 1 - p`.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| The shared size search starts at "the first size where conditional power times the probability of realizing both orders reaches the target" (`pm:1108`) | It starts where that product reaches the target **minus 1e-9** (`sbp:1345`) | ran: `directed.shared_size_scan`; matters only when the first crossing is within 1e-9 |
| `numerical_resolution` means, "for a runtime-binomial plan, also that the effect search would have stored more cells than the replay bound allows" (`pm:1210-1212`) | No runtime-binomial plan and no replay bound exist in these files | read |
| `unrepresentable` means "a mathematical solution lies outside the representable planning domain" (`pm:1208-1209`) | A coin-per-window size search also returns it at an undocumented limit of 2^20 units or windows (`win:754`) | ran: saved `directed.window_size_cap` |
| Power for a coin per window is "`B` times the normal-approximation power" (`si:755`) | The two-sided form counts one tail only: `B Φ(|δ-δ0|/se - t)`, so power at the null is about `B α/2` (`win:865-890`) | ran: saved `window.delta_and_target.delta.0.0` (0.02437 at α = 0.05) |
| `units=` and `cycles=` refuse with `power.switchback.size` (`pm:1086-1087`) | For the smallest effect only `cycles=` exists and for the size only `units=` and `cycles=`; the power function has neither, so they raise a bare `TypeError` | ran: saved `refuse.arguments.calls` |
| `arm=` "names one treated arm of a several-arm window baseline" (`pm:1085`) | A two-arm window baseline also accepts `arm=` when it names its own treated arm (`win:670-700`) | ran: saved `refuse.arguments.calls` |
| The relative-bounds chance is null with `metadata_mismatch` when the rule's metric differs from the baseline's (`si:729-730`) | No public call can reach it: the plan is refused first with `metric_not_in_plan` (`rul:98-107`) | ran: saved `refuse.plans.metric_not_in_plan`; the branch itself read |
| `unit_cycle_model_power`, `_mde`, `_required_units` are the module's functions (`si:597-598`) | They are missing from its `__all__` (`ucp:3035`) | ran: saved `surface.names` |

**Behaviour that looks like a defect** (reproduced, not fixed; ran unless marked):

1. **Two-sided coin-per-window power drops the far tail.** A target below `B α/2` returns the null itself as the smallest effect (saved `window.delta_and_target`). At ordinary power the dropped tail is negligible.
2. **Admission of a shared schedule is unavailable above about 45 million blocks** (`p = 0.5`: 45,300,923 answers, 45,300,924 does not), so power and the smallest effect are too; the sum stops after 65,536 counts (`sbp:618`, `sbp:733-734`). A float tail sum, and the schedule check, still answer (saved `directed.admission_budget_edge`, `moment.shared_admission`).
3. **A shared size can be larger than a size that is enough.** Admission is not monotone in blocks: at `p = 0.5` and an effect that settles the test, 25 blocks reach 1 - 1e-7 and 26, 27 and 28 do not (saved `directed.shared_size_scan`). The answer is the first that reaches; adding blocks can lose it again.
4. **Answers at a target next to one are decided by the last bits of the power function** (saved `moment.target_power.largest`: 449 units at `1 - 2^-53`).
5. **At α = 1e-320 power is unavailable at two units but not at three**, and the size search stops at two with no answer (saved `moment.alpha`).
6. **The size cap of a coin per window is reported as `unrepresentable`** (third row above).
7. **Bare Python errors from public input**: `target_power=None` or text, `mc_error="0.05"`, `metrics=3` (`TypeError`); a window SD of 1e154 (`OverflowError`); `SwitchbackWindowBaseline.from_pilot` of a wrong type (`AttributeError`); bad `SwitchbackWindowBaseline` fields, a coin probability of 0, a zero treated count (pydantic's uncoded `ValidationError`).
8. **`True` and `"2.5"` are accepted as effects** by the solvers (`grd:120-140`); `effect_grid="12"` is read as the effects 1 and 2.
9. **A coin with a one-arm mapping** `{"treatment": 0.4}` makes a baseline that every solver then refuses (`source.frame.switchback.assignment`), and `from_switchback_panel` refuses a several-arm coin that `from_switchback_frame` accepts.
10. **A several-arm coin pilot whose arm holds 3 of 64 windows still gives a baseline**, without a warning (saved `directed.thin_window_arms`).
11. **A conversion declaration is accepted over a baseline of totals**; a two-arm window pilot does not record whether it measured a ratio, so either declaration passes (`rul:108-112`).
12. **Edited saved results load** when only the rule's alpha of a unit-cycle power result changes, or a closed-form result gains search fields and a wrong `df` (`sbp:371-375`; saved `refuse.edited_results`).
13. **Two branches of today's noncentral-t differ from each other by up to 5.6e-12** at more than 10^5 degrees of freedom; the rule of §12.1 agrees with the integral branch to 2e-15 (`nct:603-752`; probe `kernel.py`, `k2.py`). For `planning`, not this unit.

## 1. The data

Six public calls: `switchback_achieved_power(n, delta, baseline, plan, metrics=, arm=)`, `switchback_minimum_detectable_effect(n, baseline, plan, target_power=0.8, metrics=, arm=, cycles=)`, `switchback_required_blocks_or_units(delta, baseline, plan, target_power=0.8, metrics=, arm=, units=, cycles=)` (`pln:110-133`, `pln:172-215`, `pln:255-306`), `switchback_schedule_refusal_probability(assignment, n, cycles_per_unit=1, arm=)` (`sch:374-431`), and in `increment.power.unit_cycle` the lower bound and the declared-law functions of §2.6. The first three take one of two summaries.

### 1.1 Paired orders: `SwitchbackBaseline` (`sbp:84-266`)

The analysis of a paired order (control first with chance `p`, then the other) turns each replicate's contribution into `A + D G`. `A` is what it measures at a reference effect `δref`; `G` is the average inverse-probability weight of its orders; `D = δ - δref`. The summary holds `delta_ref`, `sd_a`, `sd_g` (≥ 0), `rho` in [-1, 1] (0 when an SD is 0), and either `cycles_per_unit` (independent orders; replicate = unit) or `shared_roster` (one order per block for the roster; replicate = block). Optional: `effect_bounds`, a finite closed interval that must hold `delta_ref`; `mean_control > 0` with `sd_control ≥ 0`, both or neither. Only a sum is modelled; a conversion refuses (`bounded_model_required`), and so does a fixed count.

### 1.2 Coin per window: `SwitchbackWindowBaseline` (`win:304-357`)

`sd_control`, and optionally `sd_treated` (default: `sd_control`), the within-series SD of one window's value; `mean_control` optional; `windows_per_unit ≥ 4` at unit grain, absent on a shared schedule (`win:65-75`). A two-arm law has one number each and a `treatment_group`. A several-arm law takes one number for all arms or one per arm, with exactly the law's arms as keys (`win:231-253`).

### 1.3 Paired summary from a pilot (`sb:573-692`, `sb:291-313`)

The switchback unit reduces the pilot to one row per replicate. Kept steps only; periods summed; `x_i` the contribution at the pilot's own weighted contrast, `g_i` the mean weight, `c_i` the control level contribution. Replicates are in the text order of their keys (a block number is compared as text: `"10"` before `"2"`). With `y_1` the first replicate and `mean(y) = fsum(y - y_1)/n`:

- `delta_ref = fsum(x_1, mean(x))`, unless the caller gives one; `sd_a² = fsum((x - x_1 - mean)²)/(n-1)`; `sd_g` the same of `g`, by `hypot`; `rho` the fsum of products of the two residual vectors, each divided by its norm, clipped to [-1, 1], and 0 when a norm is 0.
- `mean_control = fsum(c_1, mean(c))` and its SD are kept only when the level is above 0 and both the level and its sum of squares are finite (`sb:656-672`). Otherwise both are left out and nothing is said.
- `cycles_per_unit` = cycles ÷ units; the roster is the pilot's.

A ratio or a forecast-adjusted metric refuses (`planning_requires_outcome_model`, `sb:609-614`).

### 1.4 Window SDs

**From a pilot** (`win:191-222`, `win:360-411`): the switchback unit gives, per unit (or for the roster) and arm, the count `n_u` and the exact variance `s_u²` of the kept windows. For a ratio the values are `(Y - R D)/D̄`, `R` and `D̄` weighted over units with the analysis's weights. Pooled variance at its 80% upper chi-square bound (`win:78-89`, `cor:407-422`):

`sd² = [Σ (n_u - 1) s_u² / ν] · ν / χ²_{0.2}(ν)`, `ν = Σ (n_u - 1)`, `χ²_{0.2}` the lower 20% point.

The bracket is exact, the factor is one float, the product is rounded once and then rooted. `windows_per_unit` is cycles per unit times periods (`win:173-188`). `mean_control` is the pilot's control level when positive; with several arms, only when every arm's is; a ratio records none. Several arms each keep their own pair of SDs. A forecast metric refuses (`forecast_column`), a zero denominator refuses with `zero_denominator` and the arm (`sb:547-571`).

**From untreated history** (`win:414-512`): a matrix units × windows of finite numbers, and for a ratio the same shape of denominators. Cut each row into consecutive stretches of `windows_per_unit` (default: the whole row); drop the remainder. On a shared schedule average the rows first (`win:165-170`) and cut that. In each stretch take the variance of each series, for a ratio about `R = ΣȲ/ΣD̄` over the stretch's rows with equal weights, and pool as above. `sd_treated` and `mean_control` stay empty.

### 1.5 The declared law of §2.6 (`suc:43-230`)

`UnitCycleJointLaw`: unit types with weights `w > 0`; each type a tuple of cycles, all types the same number `C`; each cycle two means (`ct_mean`, `tc_mean`), two noise loads and two innovation counts (≥ 1); a `reuse_probability` in [0, 1]; a centred innovation (normal, gamma of shape `k`, lognormal of shape `s`), variance one; an independent paired order with `p`. `UnitCycleVarianceEnvelope`: the metric, groups, assignment, `C`, a bound `v0 ≥ 0` on the residual variance, and its provenance.

### 1.6 Arguments

| Argument | Accepted | Cite |
|---|---|---|
| `n`, paired | integer (Python or NumPy, not bool) in [2, 2^53] | `sbp:604-615` |
| `n`, coin | integer ≥ 1 units or ≥ 4 windows, at most 2^53 | `win:65-75` |
| `delta` | anything `float()` takes, finite | `grd:120-140` |
| `target_power` | finite, strictly in (0, 1) | `grd:109-117` |
| `arm` | none on paired; own arm or none on a two-arm coin; needed for power on several arms, optional for size and effect | `pln:73-84`, `win:670-700` |
| `units`, `cycles` | none on these summaries | `pln:56-66` |
| unit-cycle `n`, `max_n`, `repetitions`, `batch_size` ≥ 1; `seed` ≥ 0 | integers, not bool | `ucp:1435-1446` |
| unit-cycle `target_power`, `mc_error` | finite in (0, 1), not bool | `ucp:1449-1458` |
| unit-cycle effect | as `delta`, but not bool | `ucp:1461-1491` |

## 2. The variants

### 2.1 Paired orders: the moment-t model

**Assumptions** stated: the additive effect moves every kept step alike, the replicate moments of the pilot carry over, and the t statistic of the analysis is noncentral t (`pm:1110-1115`, `power_kind = moment_t_approximation`).

**2.1.1 Power** (`sbp:795-861`, `sbp:871-911`). With `d = δ - δref`:

- `V(δ) = (sd_a + rho d sd_g)² + d² sd_g² (1 - rho²)`, exactly. Zero gives `degenerate_zero_variance`.
- `se = sqrt(V/n)`, the float nearest the exact root; `df = n - 1`; `nc = (δ - δ0)/sqrt(V/n)`.
- `tail = down(α/2)` two-sided, else `α`; `t = t_q(tail, df)`.
- power given a usable schedule: two-sided `P(T(df,|nc|) > t) + P(T(df,-|nc|) > t)`; greater `P(T(df,nc) > t)`; less `P(T(df,-nc) > t)`. `nc = 0` gives `tail` (times 2 two-sided) without the integral. An infinite `nc` gives 1 or 0.
- `power = that × admission`; admission is 1 for independent orders, §2.2 for a shared schedule.

An independent schedule's own refusal chance (§2.5) is **not** in the power.

**2.1.2 A declared domain.** An effect outside `effect_bounds` gives no power (`effect_outside_domain`, `sbp:864-868`).

**2.1.3 Smallest effect** (`sbp:1213-1308`). Work on `x = s(δ - δ0) ≥ 0`, up to the largest float or the far end of the domain; `start` is the null or the near end of the domain. `V = a x² + 2 b x + c`, `a = sd_g²`, `b = s(rho sd_a sd_g + (δ0 - δref) sd_g²)`, `c = V(δ0)`. Two-sided searches the favourable side only. In order:

1. Shared: admission ≤ target → `unattained`; closer to the target than its enclosure → `numerical_resolution` (`sbp:1172-1189`). `want = target / admission`.
2. No room in the domain → `effect_outside_domain`. The null itself reaches the target → the null.
3. `a = c = 0` → `degenerate_zero_variance`.
4. `c = 0`: power is one constant for `x > 0` (`nc = sqrt(n/a)`). Below `want` → `unattained`; else the first float past the null, `unrepresentable` when the domain has none (`sbp:1143-1169`).
5. `a > 0, b ≥ 0`: power rises to a limit at `nc = sqrt(n/a)`; limit ≤ `want` → `unattained`.
6. `b < 0`: `x²/V` peaks at `x* = -c/b`. Peak below `want` → `unattained`. Otherwise the search stops at the last float before the peak, and the first float after it is tried alone (`sbp:1062-1102`, `sbp:1105-1140`).
7. Solve `power(nc) = want` for `nc`, then `(n - nc² a) x² - 2 nc² b x - nc² c = 0` for the smaller root, by the form that does not cancel (`sbp:924-950`, `sbp:964-986`).
8. Answer the **first float** at which the published power reaches the target (`sbp:989-1059`). None in range: `unattained` at a domain end, else `unrepresentable`.

**2.1.4 Smallest size** (`sbp:1361-1452`). `δ` at or on the wrong side of the null → `non_favorable_effect`; two-sided accepts either side. No power at `n = 2` → that reason. Independent: the smallest `n` in [2, 2^53] by doubling and bisection; power rises with `n`.

Shared: power is `cond(n) A(n)` and `A` is not monotone. Let `both(n) = 1 - p^n - q^n`. Start at the first `n` with `cond·both ≥ target - 1e-9`, then try up to 4,096 sizes in order; none → `search_budget_exhausted` (`sbp:1319-1358`, `sbp:1413-1420`).

**The scan is not needed as today runs it.** The split check refuses with chance below 1e-6, so `both - 1e-6 ≤ A ≤ both`. The answer therefore lies between the first `n` with `cond·both ≥ target - 1e-9` and the first with `cond·(both - 1e-6) ≥ target`. Two bisections give that bracket; the sizes in it must be tried in order, because a bisection could step over the first crossing. On 1,500 random requests with targets 0.5 to 0.999 the bracket held one size 1,406 times and never more than eight; on 400 more, 100 of them within 5e-6 of one, the bracketed search gave today's answer every time (`scan.py`, `scan2.py`, `bracket.py`). Only a target above `1 - 1e-6` can have no upper end. There the 4,096 sizes must still be walked to report `search_budget_exhausted`, but with a float admission (§11) instead of the exact one: that reproduced both saved full scans. So a two-second budget does not depend on the exact enclosure.

### 2.2 Admission of a paired schedule (`uc:260-309`, `sbp:655-755`)

A split of `k` control-first orders in `n` is usable when the exact two-sided binomial p-value (sum of the masses not above that of `k`) is at least 1e-6. The usable `k` form one run around the mode `floor((n+1)p)`; find both ends by bisection. For a shared schedule both orders must also occur: `k` in [1, n-1]. `A(n)` is the binomial mass of the run. Today it is enclosed to 2^-60 by summing outwards from the mode in 80 digits, and unavailable when 65,536 counts do not settle it (`numerical_resolution`).

### 2.3 Chance that percent-of-control bounds are finite

Paired, when the summary has a control level (`sbp:758-792`): `A(n) P(T(n-1, mean_control/(sd_control/√n)) > t_q)`, two-sided at `α/2`. `sd_control = 0` gives **0**, not 1. A coin per window (`win:766-801`): `B P(T(df, mean_control sqrt(K̄ q T)/sd_control) > t)`. The smallest effect also gets `mde_relative = mde / mean_control` (`grd:155-169`).

### 2.4 Coin per window

**Assumptions** stated: windows of a series independent, normal contrast, expected counts stand in for random ones (`si:753-757`).

`T` windows per series, `N` series (shared: `T = n`, `N = 1`). `p`, `q` the chances of the arm and of control; with several arms the rest belongs to the others. All per arm against control (`win:703-743`, `win:865-890`):

- `A` = chance a series is kept: at least 2 windows of the arm and 2 of control (`uc:369-395`, `uc:429-457`). `B = 1 - (1-A)^N`, `K̄ = N A / B`. `B = 0` as a float refuses.
- `a = sd_treated²/(pT)`, `b = sd_control²/(qT)`; `se = sqrt((a+b)/K̄)`; `df = K̄ (a+b)²/(a²/(pT-1) + b²/(qT-1))`.
- `power = B Φ(gap/se - t_q(tail, df))`; `gap = |δ - δ0|` two-sided, else `s(δ - δ0)`; `tail = α/2` or `α`.
- both SDs 0, or a square or sum that underflows → `degenerate_zero_variance`; `pT < 2` or `qT < 2` → `insufficient_expected_windows`. `B` is still reported.

**Smallest effect** (`win:941-1021`): `B ≤ target` → `unattained`; else `δ0 + s·se·max(0, t_q + Φ⁻¹(target/B))`. Power is then recomputed at that float. **Smallest size** (`win:1024-1112`): from 1 unit or 4 windows, double to 2^20, bisect; unavailable sizes count as not reaching.

**Several arms, no `arm=`**: solve each arm. Effect: the first arm (schedule order) without an answer, else the arm whose answer is farthest from the null. Size: `delta` one number or a mapping with exactly the arms; the first arm without an answer, else the arm that needs most. The result names its arm.

### 2.5 The chance that a schedule cannot be analysed

`D` draws: `n × cycles_per_unit` cycles, or `n` blocks.

| Law | Event | Calculation |
|---|---|---|
| paired | the split check refuses; shared: or one order never occurs | `P(k < low) + P(k > high)` from the binomial tails (`sch:415-431`) |
| fixed count, one arm, `m` of `K` treated | some position is never treated or never control in `D` draws | `Σ_{a≤K-m, b≤m, (a,b)≠0} (-1)^{a+b+1} C(K,a) C(K-a,b) [C(K-a-b, m-b)/C(K,m)]^D` (`sch:25-44`) |
| fixed count, several, `arm=` | some position the pair can hold (it held the arm or control at least once) never held one of the two | inclusion and exclusion over positions that never held either, only one, the other (`sch:61-95`) |
| fixed count, several, whole design | some position never held some label | inclusion and exclusion over the set of labels missing at each position, positions grouped by set (`sch:131-192`) |
| coin, one arm or `arm=` | no series is kept | `(1-A)^N` (`win:1192`) |
| coin, several, whole design | some arm has no kept series | inclusion and exclusion over sets `S` of arms: each term is `P(a series is lost for every arm of S)^N`, from `P(control ≤ 1) + P(every arm of S ≤ 1) - P(both)` (`uc:467-508`) |

Limits (`sch:196-198`, `sch:201-256`): 3 ≤ K ≤ 512; the pair and design sums are priced before they run and refuse above 1e8 and 8e6 (`pair_refusal_too_costly`, `design_refusal_too_costly`), a design of more than five labels at once. The price is a formula of `K`, the counts and `D`; `notebased.py` has it (`pair_work`, `design_work`), and a rewrite may set its own. A refused design carries bounds (`sch:259-290`): below, the largest pair chance among the arms whose price fits one shared budget of 1e8; above, `min(1, K Σ_labels (1 - n_l/K)^D)`. Eleven coin arms or more refuse with `max_j R_j^N` and `min(1, Σ_j R_j^N)` (`win:1116-1133`). A mapping with one arm is the one-arm case (`sch:347-371`). For independent paired orders `cycles_per_unit` multiplies `n`; on a shared schedule it must be 1.

### 2.6 Unit-cycle envelope

Research functions, documented as such. All exact in rationals; every published bound rounded outwards.

**2.6.1 Moments of a declared law** (`ucp:1306-1403`). `w1 = 1/(2p)`, `w2 = 1/(2q)`; type mean `m = Σ_c (ct_mean + tc_mean)/(2C)`; `μ = Σ w m / Σ w` is the reference effect. Per type, over its cycles with weighted means `x = w1 ct_mean`, `y = w2 tc_mean` and loads `k`, `l` weighted the same way: order variance `pq Σ(x - y)²`; at the reference, `pq Σ(x - y - μ(w1 - w2))²`; covariance `pq Σ(x-y)(w1-w2)`; noise `(1-r) Σ(p k²/count1 + q l²/count2) + r (pq Σ(k-l)² + (Σ(p k + q l))²)`, `r` the reuse chance. Each over `C²`, averaged over types, plus the variance of `m` over types for the two variances. `Var G = pq (w1-w2)²/C`. `sd_a`, `sd_g` nearest roots, `residual_variance_upper` rounded up, `rho = Cov/(sd_a sd_g)`. The envelope of the law takes that variance and `C` (`ucp:1406-1432`).

**2.6.2 The test it bounds** (`uc:319-346`, `ucp:1947-1992`). `R` = upper bound of the split check's refusal chance: the sum of `exp(-m KL(k/m, p))` at the first refused count on each side of `m = nC` cycles, rounded up (§12.2). `ε = down(α - R)`; none left → refusal `admission_exhausts_alpha`. Published cutoff: the smallest float `c` with `c² ≥ v0/(nε)`, one-sided times `(1-ε)` (Chebyshev; Cantelli). The decision itself compares the exact squared residual with the same expression at `cap = pred(α) - R`, `pred` the next float down: reject when `r² ≥ v0/(n cap)` (one-sided `×(1-cap)`), `r ≠ 0`, right sign. `v0 = 0` rejects any non-zero residual; `cap ≤ 0` never rejects.

**2.6.3 Counting an experiment** at effect `δ` (`ucp:2450-2493`). An experiment has mean residual `U`, mean weight `G`, control-first count. Not admitted: counted refused; if its draw failed, in `failed_refused`. Admitted: (i) a failed draw is `sampling_failed` and `possible`; (ii) an estimate the analysis cannot state (§2.6.5) is `known_runtime_refused`; (iii) otherwise `r = U + (δ - δ0)G` is tested; a rejection counts in `possible_rejected`, and in `rejected` only when §2.6.6 certifies it, else the experiment is `availability_uncertified`. `power = rejected / attempted`, null when some admitted draw is unresolved.

**2.6.4 Monte Carlo bounds** (`ucp:1653-1754`). `lower = down(max(0, rejected/N - ρ))`, `upper = up(min(1, possible/N + ρ))`; `ρ = up(sqrt(ln(1/e)/(2N)))`, at most 1 (Hoeffding). `e = down(mc_error/2)`; over a grid of `g` effects or `max_n` sizes, `e = down(down(mc_error/g)/2)`. With `simultaneous_effects=True` one fit covers every float effect: `e = down(down(mc_error/2^64)/2)` when `down(mc_error/2^65) > 0` and that `ρ` is below `terms` times the DKW radius `sqrt(ln(2/e')/(2N))`, `terms` 4 two-sided or 2, `e' = down(mc_error/(2 terms))`; otherwise the DKW radius times `terms`. An error that rounds to 0 refuses (`mc_error_allocation`).

**2.6.5 What the analysis can state** (`uc:140-176`). Point `U + δG`, bounds `(point ∓ c)/G`, slope `G` must round to finite floats, outward for the bounds. First failure names the reason, in that order: `point_unrepresentable`, `finite_float_unrepresentable`, `outward_float_unrepresentable`, `slope_unrepresentable` (the last unreachable in a simulation, read).

**2.6.6 Certified descriptive moments** (`ucp:2269-2346`). One unit, or no spread in `U` and `G`: the point is finite. Otherwise, with centred sums `Quu, Qug, Qgg`, `z` the float of the mean at the effect of least spread (`-Qug/Qgg` or the null, clipped to floats), `h = 2^{(1023 - bits(n) - 8) div 2}/2` and `[l, u]` the floats in `z ± h` widened to their rounding cells, `d = min(z - l, u - z)`: certified when `2[(U + δG - z)² + Quu + 2δQug + δ²Qgg] < d²`. Today finds the interval of accepted effects by a search over floats; the inequality at `δ` is the same test and needs no search.

**2.6.7 Lower bound without a law** (`ucp:1580-1641`). `Δ = s(δ - δ0)`, `Gmin = 1/(2 max(p,q))`, `b` the rejection root rounded up, `g = Δ Gmin - b`. `Δ ≤ 0` → 0, `non_favorable_effect`; `g ≤ 0` → 0, `insufficient_separation`; else `max(0, g²/(v0/n + g²) - R) - L`, rounded down, not below 0 (Cantelli). `L` bounds the chance the estimate cannot be stated (`ucp:2231-2266`): Chebyshev on the mean against the room left by every float limit of §2.6.5 at `G` = its two extremes, plus Chebyshev on each unit against a quarter of the width of §2.6.6; 0 when `v0 = 0` (and for the second term at `p = 1/2`, or `n = 1`). A bound removed by `L` says `runtime_availability_not_certified`.

**2.6.8 Grid and sizes** (`ucp:2553-2666`, `ucp:2681-3032`). Grid: finite, distinct, starting at the null or beyond in the favourable direction, strictly outward (`ucp:2496-2550`). One set of experiments serves every effect; `plausible_effect` the first with `upper ≥ target`, `feasible_effect` the first with `lower ≥ target`. Top-level counts are those at the null; `power_at_feasible` is the full power record of the chosen effect. Sizes 1..`max_n`: experiment `j` is one run of `max_n` units read after each unit. A size whose budget is exhausted is left out; any other numerical failure of a size makes it plausible. Status `numerical_incomplete` when any draw or size failed numerically, else `bracketed` or `search_limit`.

## 3. Metric kinds

| Kind | Paired orders | Coin per window |
|---|---|---|
| mean (a total) | §2.1 | §2.4 |
| conversion | declaring one over a summary of totals passes; the pilot of one is `sbplan_sim`'s | same formulas on the window's 0/1 value |
| ratio | `planning_requires_outcome_model` from a pilot; `metric_kind_mismatch` in a plan | linearised SD (§1.4); effect in ratio units |
| forecast-adjusted | `planning_requires_outcome_model` | refused as a baseline; sized unadjusted. A plan naming the forecast is planned without it (`rul:163-174`) |

## 4. From the plan to the rule

`plan=None` is the analysis without a plan. `metrics=None` declares the baseline's metric alone. The rule is the one the analysis would compile for this metric (`rul:83-145`, `dec:800-1018`); this unit reads only role, level, side, null and preferred direction from it. Without a plan: two-sided, null 0, `α = 0.05`. A primary takes the plan's side and `down(α/(primaries × arms))` (`comp:300-343`). A guardrail keeps the plan's `α`, two-sided. A margin `m` in the metric's units moves the null to `-m` when higher is better, `+m` when lower is, and makes a two-sided rule one-sided in the better direction. Refused: a declared metric that is neither primary nor guardrail (`family_inference`), a relative margin, any `q` but the default, a guardrail without a direction, one-sided `α ≥ 0.5`. `s = -1` when the side is `less`, or two-sided with `preferred_direction = "decrease"`; else +1 (`grd:143-149`).

Results have no interval and no p-value.

## 5. State between calls

Nothing is registered. Results and summaries are saved as JSON and read back; reading re-checks:

- closed forms (`sbp:356-406`): each number is null exactly when its reason is set; `df = n - 1`; `mde_abs = delta`; `mde_relative = mde_abs/mean_control`. The coin's result: the null-reason pairs only.
- unit cycle (`ucp:303-545`, `ucp:597-914`, `ucp:961-1270`): the counts partition (`admitted ≤ attempted`, `failed = failed_refused + known_runtime_refused + availability_uncertified + sampling_failed`, `rejected ≤ possible_rejected ≤ admitted - known_runtime_refused`, reasons sum to `failed`); `power = rejected/attempted`; allocations, radius and bounds recomputed from the counts; grid rules of §2.6.8; the certificate must match the search in effect or size, seed, sampler, budget and target; statuses follow from the fields.
- sampler names are saved: `rng = numpy.PCG64/SeedSequence(seed,replicate)/unit-prefix-v2`, `sampler = finite_type_reuse_exact_micro_v2`. A v1 pair still loads; a mixture refuses (`ucp:164-184`). `numpy_version` is saved with them.

A mapping or dataclass-like copy passed as a unit-cycle rule or law is validated again before use.

## 6. Unavailable results

Reasons; "all" = power, its error and what follows from them.

| Reason | When | Missing |
|---|---|---|
| `effect_outside_domain` | effect outside `effect_bounds`; no room for the smallest effect | all |
| `degenerate_zero_variance` | `V(δ) = 0`; both window SDs 0 or underflowing | all; coin keeps `admission_probability` |
| `unattained` | ceiling, limit, peak or domain end below the target | effect |
| `unrepresentable` | the answer, the error or a ratio has no float; size past 2^53, or 2^20 for a coin | that number |
| `numerical_resolution` | critical value without a float; admission not settled; target inside its enclosure | power, effect or size |
| `search_budget_exhausted` | 4,096 shared sizes tried | size |
| `non_favorable_effect` | size asked at or behind the null | size |
| `insufficient_expected_windows` | `pT < 2` or `qT < 2` | all but admission |
| `not_requested` | `mde_*` on power and size results; relative fields without a control level | that number |

When a size or effect is missing, `n` or `delta` and everything computed at it carry the same reason (`sbp:501-547`, `win:893-938`). Unit cycle: `grid_exhausted`, `search_limit`, `numerical_failures` for a null power, and the lower bound's three reasons (§2.6.7).

## 7. Refusals

Class `InvalidRequestError` unless said. Kind: A argument, D data, U unsupported, R range. V: protects validity; H: input hygiene. All rows **ran** (saved calls, `refuse.*` unless named) except those marked.

| Code | Field or reason | Condition | Kind | V/H |
|---|---|---|---|---|
| `power.switchback.n` | `n`; `cycles_per_unit` | counts of §1.6; `n × cycles` above 2^53; exponent out of decimal range | A/R | H |
| | `probability_treated` | windows below four on a copied summary; `B` underflows | R | V |
| | `pair_refusal_too_costly`, `design_refusal_too_costly` | §2.5 | R | H |
| `power.switchback.delta` | `delta` | not a finite number; several-arm mapping without exactly the arms; answer overflows | A/R | H |
| `power.switchback.target_power` | `target_power` | outside (0, 1) | A | H |
| `power.switchback.arm` | `not_window_law`, `several_arms_need_arm`, `unknown_arm` | §1.6 | A | V |
| `power.switchback.size` | `size_axis_unsupported` | `units=` or `cycles=` given | U | H |
| `power.switchback.plan` | `not_a_plan`, `metric_type_required`, `plan_metrics_undeclared`, `metric_kind_mismatch` | `rul:53-80`, `rul:83-145` | A | V |
| | `reference` | a window summary copied onto a paired law | A | V |
| `power.switchback.baseline` | `metric_not_in_plan` | the declared metrics lack the baseline's | A | V |
| | `baseline`, `assignment`, `aggregation/estimand`, `control_group/treatment_group`, `control_group`, `treatment_group`, `cycles_per_unit/shared_roster`, `sd_a/sd_g/rho`, `effect_bounds`, `delta_ref/effect_bounds`, `mean_control`, `sd_control`, `sd_treated`, `windows_per_unit`, `arm` | declarations of §1.1, §1.2; not a summary; window SD bound overflows | A | H |
| | `assignment.sequence.scheme` | wrong law for the summary | U | V |
| | `non_window_law`, `several_arm_history`, `history_shape`, `invalid_history_value`, `invalid_plan_length`, `history_shorter_than_plan`, `fewer_than_four_windows`, `zero_denominator` | §1.4, history | A/D | V |
| | `forecast_column` | pilot of a forecast metric | U | V |
| | `treated_periods`, `periods_per_cycle/treated_periods` | 3 ≤ K ≤ 512, counts ≥ 1, control left | A | H |
| `power.switchback.roster` | `shared_roster` | empty, blank or repeated ids | A | H |
| `power.switchback.bounded_model_required` | `aggregation` | paired conversion | U | V |
| `power.switchback.result` | any field of §5 | an edited closed-form result | D | H |
| `power.unit_cycle.input` | `n`, `max_n`, `repetitions`, `batch_size`, `seed`, `target_power`, `mc_error`, `effect_delta`, `effect_grid`, `effect_grid[i]`, `simultaneous_effects` | §1.6, §2.6.8 | A | H |
| `power.unit_cycle.law` | `law` | not a law | A | H |
| `power.unit_cycle.procedure` | `envelope`, `procedure`, `procedure.metric/envelope.metric`, `procedure.reference` or the differing pairs | the rule must carry the envelope being planned, equal in every field | A | V |
| `power.unit_cycle.numerical` | `residual_variance_upper`, `mc_error_allocation` | no float; budget share rounds to 0 | R | V |
| `power.unit_cycle.result` | any field of §5 | an edited result | D | H |
| `unit_cycle.error_budget_exhausted` | `admission_exhausts_alpha` | `α ≤ R` | R | V |
| `unit_cycle.numerical` | `cutoff_unrepresentable`, `effective_alpha_underflow` | no float. The first ran as the reason sizes are unavailable (`directed.unit_cycle_corners`); as a refusal, and the second, read, not run | R | V |
| `unit_cycle.reference_mismatch` | `unadjusted_reference_on_joint_metric` | envelope with a forecast | A | V |
| `definition.unit_cycle.aggregation`, `.assignment`, `.cycles`, `.groups`, `.nonempty` | | §1.5 | A | V |
| `definition.assignment.fixed_count`; `model.field.length`, `.literal`, `.missing`, `.nonfinite`, `.range`, `.type`, `.unknown` | the field | declarations and saved results read by pydantic | A | H |
| `decision.arm_decision.one_sided_alpha`, `decision.contrast_decision.reference_metric`, `plan.guardrail.direction` | | §4 | A | V |
| `source.frame.switchback.plan` (`CapabilityError`) | `family_inference`, `multiplicity_q`, `relative_margin` | §4 | U | V |
| `source.frame.switchback.metric` (`CapabilityError`) | `planning_requires_outcome_model`, `insufficient_windows_per_arm` | §1.3; a pilot arm without two windows | U/D | V |
| `source.frame.switchback.response_unobserved` (`CapabilityError`) | `unobserved_response` | §8 | D | V |
| `source.frame.switchback.assignment` | `per_arm_probabilities`, `treated_probability_total` | one-arm mapping; probabilities sum to one | A | H |
| `source.frame.switchback.numeric`, `.schedule`, `.units` | `centered_contrast_reduction_overflow`, `incomplete_schedule`, `shared_schedule_missing_cycle_order`, `insufficient_independent_units` | the switchback unit's own | D | V |

Read, not run: `nonfinite_reference_effect` (`sb:633-638`), `unit_cycle.invalid_design`, `binomial_admission_*` (`uc:260-290`); `planning_requires_replicates` (`sb:622-627`), which the reduction refuses earlier.

**Bare errors** (ran, class only saved): `TypeError`, `OverflowError`, `AttributeError`, pydantic `ValidationError`; see defects 7 and 12.

**Which refusal wins** (ran, `directed.which_refusal_wins`):

| Call | Order |
|---|---|
| paired power | summary, `arm`, plan, `n`, `delta` |
| paired effect | `cycles`, summary, `arm`, plan, `n`, target |
| paired size | `units`/`cycles`, mapping `delta`, summary, `arm`, plan, target, `delta` |
| coin power | plan, `delta`, `n`, `arm` |
| coin size | plan, target, `arm`, `delta` |
| schedule, fixed or paired | assignment, `n`, `cycles`, draws, `arm` |
| schedule, coin | `arm` on one probability, `cycles`, `n` |
| unit-cycle bound | `n`, effect, envelope, rule, metric, reference |
| model power | `simultaneous_effects`, `n`, effect, `repetitions`, `seed`, `mc_error`, `batch_size`, law, rule |
| model grid | `n`, target, Monte Carlo inputs, law, rule, grid, budget |
| model sizes | `max_n`, effect, target, Monte Carlo inputs, law, rule |

## 8. Missing data

A pilot with an absent or null value in a **kept** step refuses planning of that metric (`unobserved_response`), at any grain; discarded steps may be absent. An absent kept row without an assignment log is an incomplete schedule instead. Nothing is counted as zero (saved `pilot.missing_data`). History: NaN, infinity, text or ragged rows refuse. A control level that cannot be used is dropped silently (§1.3).

## 9. Random procedures

Only the declared-law functions draw (`ucp:1757-1928`). Experiment `j` (from 0) uses `Generator(PCG64(SeedSequence([seed, j])))`. For each of its units in order:

1. `pick` below the sum of integer weights (weights times the least common denominator of their exact values): the type, by cumulative weight.
2. Reuse: a draw below the denominator of the exact `reuse_probability`, true when below its numerator.
3. For each cycle, control first when a draw below the denominator of the exact `p` is below its numerator.
4. With reuse, one innovation for the unit, drawn only when the weighted loads of the drawn orders do not sum to zero. Otherwise, for each cycle whose drawn load is not zero, `count` innovations averaged; a load of zero draws nothing.

A draw below `m` takes `bits = bitlength(m-1)`, joins `ceil(bits/64)` raw words, low word first, keeps the low `bits`, and repeats until below `m`; `m = 1` takes no word. Innovations: normal `standard_normal()`; gamma `(gamma(k) - k)/sqrt(k)`; lognormal from one normal `z`: `expm1(sz - s²/2)/sqrt(expm1(s²))` when `s² < 1`, else `(exp(sz - s²) - exp(-s²/2))/sqrt(-expm1(-s²))`. Failures are recorded, never redrawn: `gamma_sample_resolution` (a gamma draw of 0, or `k + sqrt(k) = k`), `innovation_scale_unrepresentable`, `innovation_tail_underflow`; `innovation_unrepresentable` read, not run.

Unit residual: `Σ_c w (mean - μ + load·e)/C`, `w = 1/(2p)` or `1/(2q)`; slope `Σ_c w/C`. `batch_size` changes no number. The first units of an experiment are the same for every `n`.

## 10. Reliability notes and diagnostics

No warning is raised by any saved call. Diagnostics are fields: `admission_probability`, `relative_bounds_probability`, the reasons (§6), the counts and statuses of the unit-cycle results (§13).

## 11. Numerical care that changes outputs

Each exact step was replaced by plain float64, one at a time, over the saved calls that use it (`plain.py`, `plain.log`; numbers beyond 1e-12):

| Step | What moves in floats |
|---|---|
| `V(δ)`, `sqrt(V/n)`, `nc` | only effects or SDs near 1e±154 and beyond, exact zeros of `V` (`rho = ±1`), a peak at 1e200; worst: a number turns into a null |
| `down(α/2)`, `down(α/m)` | nothing |
| exact admission against the float tail sum | nothing, except that floats **answer** `directed.unresolved_admission` (24 fields) |
| first float at the target | answers at the very end of a domain (`moment.effect_bounds`), 10 effects by less than 1e-9 |
| root of the quadratic | overflow above about 1e150 |
| exact 80-digit Chernoff bound, float logs instead | `unitcycle.lower_bound` at 1e4 and 1e12 units (1.6e-11, 7.7e-4) |
| true binomial tail in place of the Chernoff bound | every unit-cycle bound: a different, tighter rule, not rounding |
| envelope cutoff root | only variances near the ends of the range |
| outward rounding | last bits; a law of subnormal numbers fails |
| law moments | means above 2^53 or near overflow: `power` moves (`offset_above_2**53`) |
| simulated state | nothing |
| Hoeffding radius | last bits, but a saved v1 record is compared bit for bit and stops loading |
| centred sums of data (§1.3, §1.4) | offsets near 1e15 to 2^53: SDs wrong in the first digits. **Centre first** and floats suffice |
| schedule sums | alternating terms cancel: NaN at 512 positions, values above 1. Needs decimals or integers |
| kept-series chance of a coin | last bits |

**Library routines behind the last digits:** SciPy `betaincinv`, `betainccinv`, `ndtri`, `log_ndtr`, `gammainc` and today's own noncentral-t kernel; `scipy.stats.nct` for §2.3 and `norm`, `t` for §2.4; `binomtest`, `binom`; `chi2.isf`; `brentq`; NumPy's PCG64 and its normal and gamma samplers.

**Flat powers.** 21 recomputed effects differ by more than 1e-12 (at most 3.7e-6) although the power at both floats agrees to the last bits: the power curve is flat there, and any kernel picks its own first float (3 in `moment.target_power`, 18 in `directed.mde_corners`).

**Saved values that are rounding noise around zero:** none of the statistical ones. The three smallest that are not inputs or true tiny probabilities are `moment.mde_shapes.domain_starts_at_zero_variance` (`standard_error` 1.99e-16, one float past an exact zero of `V`), `directed.boundary_equality` (`lower_bound` 1.97e-31, an exact tie plus one float) and the `5e-324` effects ("first float past the null"). Compare those by rule, not by value.

## 12. Published procedures

### 12.1 Noncentral-t tail

`T = (Z + c)/sqrt(χ²_ν/ν)`. With `u = ln(sqrt(χ²_ν/ν))`, `P(T > t) = ∫ f(u) Φ(c - t eᵘ) du`, `ln f = k - (ν/2)(e^{2u} - 1 - 2u)`, `k = ½ ln(ν/π) - [lnΓ(ν/2) - (ν/2 - ½) ln(ν/2) + ν/2 - ½ ln 2π]`. The integrand is smooth and log-concave: find its mode, go out to where it is below `e^-50` of it, and sum with equal steps no wider than a fifth of its fastest scale, `t eᵘ + sqrt(2ν) + 1`. When `c > t` compute the chance of missing and subtract. About 60 lines; it matches today's 752-line kernel to 1e-12 on every saved call and over 4,000 random requests to 5.6e-12, where today's two branches disagree by as much (defect 13). Quantile: invert the incomplete beta for `ν/(ν+t²)` on the side that keeps digits; a normal quantile when `ν` is so large that they agree to a rounding; a series in `ν/(ν+t²)` when `2·tail` is subnormal (`st:19-64`).

### 12.2 The rest

| Procedure | Use | Steps |
|---|---|---|
| Exact two-sided binomial test, minimum-likelihood form | §2.2 | sum the masses not above the observed one; limit 1e-6 |
| Chernoff bound in Kullback-Leibler form | §2.6.2 | `P(X ≥ k) ≤ exp(-n KL(k/n, p))` for `k > np`, mirrored below; each logarithm rounded so the exponent cannot be too low (`uc:229-256`) |
| Chebyshev, Cantelli | §2.6.2, §2.6.7 | `P(|X| ≥ c) ≤ v/c²`; one side `v/(v + c²)` |
| Hoeffding; Dvoretzky-Kiefer-Wolfowitz with Massart's constant | §2.6.4 | `exp(-2Nρ²)`; `2 exp(-2Nρ²)` |
| Welch-Satterthwaite | §2.4 | expected counts in place of observed |
| 80% upper bound of a variance | §1.4 | chi-square quantile, normal data |
| Inclusion and exclusion over empty cells | §2.5 | exact integers; digits `ceil(K log10(3, 5 or 2^L - 1)) + 30`, enough that cancellation leaves 30 |

## 13. Result fields

**Paired** (`SwitchbackPowerResult`): `n` units or blocks · `df` = n - 1 · `delta` effect asked for or found · `standard_error` at it · `power` including admission · `mde_abs` = `delta` on an effect search · `admission_probability` §2.2 · `mde_relative` · `relative_bounds_probability` §2.3 · nine `*_unavailable_reason`. Ten fields belong to `sbplan_sim` and stay empty: `status`, `power_lower`, `power_upper`, `bracket`, `points`, `size_axis`, `assumption`, `route`, `limit`, `limit_kind`.
**Coin** (`SwitchbackWindowPowerResult`): the same without `mde_abs`; `arm`; `df` is Welch's, `n` units or windows.
**Lower bound**: `lower_bound`, `cutoff`, `effective_alpha` (ε), `refusal_probability_upper` (R), `reason`.
**Law moments**: `reference_effect` μ, `sd_a`, `sd_g`, `rho`, `residual_variance_upper`, a reason for each.
**Model power**: `power`, `lower_bound`, `upper_bound`; `attempted`, `admitted`, `rejected`, `possible_rejected`, `failed`, `failed_refused`, `known_runtime_refused`, `availability_uncertified`, `sampling_failed`, `failures` (reason and count, by reason); `cdf_bands`, `cdf_terms_per_bound`, `cdf_error_each`, `cdf_radius`, `mc_method`, `mc_status`, `numerical_status`; the three of the cutoff.
**Model effect**: `plausible_effect`, `feasible_effect`, `power_at_feasible`, `mc_error_per_effect`, the counts at `diagnostic_effect` (the null), `search_status`. **Model size**: `plausible_n`, `feasible_n`, `checked_n`, `unavailable_n`, `unavailable_reasons`, `mc_error_per_n`, the counts summed over sizes (`*_across_n`), `search_status`.
**Schedule check**: one probability.

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/switchback/planning/`. File names and line counts below are the proposal's.*

One structure passes from "read the pilot" to "compute":

```
Spread                    frozen; one per arm against control
  law, arm
  kind                    "paired" | "coin"
  paired:  ref, sd_a, sd_g, rho, cycles (None when shared)
  coin:    sd_treated, sd_control, windows (None when shared)
  control                 (level, sd) or None
```

`power_at(spread, rule, n, diff) -> Point(power, se, df, admission, reason)` is the only formula; both searches call it.

| Module (`increment/switchback/planning/`) | Holds | Statements in the proof engine | Lines (estimate) |
|---|---|---|---|
| `spread.py` | the two summaries, from a reduced pilot or history (§1) | 55 | 130 |
| `closed.py` | paired and coin power, effect, size, admission (§2.1 to §2.4) | 355 | 320 |
| `unusable.py` | the schedule checks (§2.5) | 110 | 150 |
| `envelope.py` | the declared law, its draws and bounds (§2.6), if kept | 295 | 380 |

About 600 lines without the envelope and 980 with it, against today's 6,784. Statement counts are rounded from `notebased.py`; lines are a judgement. With the engineering standard's range (1e-30 to 1e30, targets to 0.9999) the exact variance, the exact admission, the ordinal search for a first float and the 4,096-size walk all go: a root by `brentq` and the bracket of §2.1.4 are enough. The decimals in `unusable.py` and centring stay.

**Reused from `increment/switchback/`:** `types.Law`, `refuse` · `numeric.exact`, `down`, `up`, `nearest`, `root`, `root_up`, `share` (the level split), `t_quantile`, `split_p`, `accepted_counts`, `split_refusal_bound`, `envelope_level`, `SPLIT_FLOOR` · `row.procedures` (level, side, null) · `panel.panel` and `estimate`'s per-arm levels, control level and window spreads, which are private there and need a public reducer returning `x_i, g_i, c_i` and `(n_u, s_u²)` · `declare`'s laws and envelope. `t_quantile` has no answer for a subnormal tail; the levels 1e-320 and 5e-324 saved here need one, or a ruling that they go.

A unit may not import another, so this must live inside `increment/switchback/`, as `sbplan_sim` also recommends for itself; otherwise those names move to the core.

**What `sbplan_sim` should take from here:** the plan-to-rule step (§4) and search direction, the argument checks and their order (§1.6, §7), the `Point`/result type with one reason per missing number, `mde_relative`, and `unusable` for "how often is the schedule thrown away". It should not take the admission sum: it tests its own drawn schedules.

**Surface** (`docs/api.md`, table of rarer tasks): `base = incr.Baseline.from_data(pilot, incr.mean("orders"), design=schedule)`; `incr.sample_size(base, diff=2.0)`, `incr.power(base, diff=2.0, ...)`, `incr.mde(base, ...)`; `incr.switchback.unusable_chance(law, units=48)`.

**Asks of the core** (`increment/planning.py` plans a log ratio with a normal reference): (1) `Baseline.from_data` and the three solvers dispatch on a design; (2) `diff=` beside `lift=`; (3) a noncentral-t power function (§12.1) and the t quantile by its upper tail; (4) a `Plan` that can hold units, blocks or windows, an admission chance, an arm, and a missing number with its reason; (5) a first-true search over integers; (6) one level split shared by plan and analysis, floored.

**Open for a ruling:** how a size is spelled for a switchback (`units=`, `blocks=`; `n_control` has no meaning); where a summary typed by hand, or untreated history, enters the API; `cycles=` and `arm=` on `unusable_chance`; whether power means "given a usable schedule" or includes admission (today: includes it on shared schedules only); whether the unit-cycle research functions are kept at all; the levels and targets outside the core's range; whether the coin's two-sided power gains its second tail (changes saved numbers below power 0.1 or so).

**Today's 6,784 lines** (by line ranges, rounded): result types that check themselves 1,470 (1,100 of them in `ucp`); the rest of the envelope, with its SQLite store, 1,940; the paired solver 900, much of it certifying the last float; the coin solver 500; schedule checks 510; summaries and history 660; public functions, plan-to-rule and guards 660; headers 150.

## 15. Today's known-truth checks (read, not run)

| Check | What it knows independently |
|---|---|
| `t1:626` (slow, parameter recovery) | shared power against 200,000 simulated admissions and noncentral-t draws |
| `t1:1011` | the pilot's covariance predicts the spread of the panel estimate |
| `t1:150`, `t1:355`, `t1:509` | two-branch oracle; one-degree-of-freedom closed form; admission by enumeration |
| `t2:276`, `t2:325`, `t2:401` (parameter recovery), `t2:499` | 32 cells of a frozen bounded law: estimator mean, variance and planned variance; smallest root by an independent solver |
| `t3:60`, `t3:84`, `t3:229`, `t3:242`, `t3:315`, `t3:410` | schedule chances against enumeration, the real loader and 200,000 draws at 8 positions |
| `t4:158`, `t4:216`, `t4:314`, `t4:332` | coin admission by enumeration; planned variance against the analysis |
| `t5:231`, `t5:375`, `t5:718` | law moments by full enumeration; the bound against rational Cantelli; error budgets |
| `t5:1693` (parameter recovery) | declared-law power against a normal tail |
| `t6:229`, `t6:332`, `t6:532`, `t6:842`, `t6:857` (last two parameter recovery) | coverage and power of the envelope test on a representative grid and a useful-power witness |
| `t7:27`, `t7:86` | the kept-window rule by enumeration |

A longer campaign (`calibration/unit_cycle.py`) is outside pytest, and the documents say it has never been run (`si:927-933`).
