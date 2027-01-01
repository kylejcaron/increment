# Switchback analysis: the method

What 0.1 (commit a4f474f04) computes for a switchback panel, written so it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing 354 saved result rows from raw inputs with a script that follows this note only; all compared numbers are bit-identical. The refusals of §6 were read from the code and not executed.

**File keys.** In 0.1, under `increment/`: `sb` switchback.py · `con` estimation/contrast.py · `cres` estimation/contrast_results.py · `res` estimation/results.py · `uc` _unit_cycle.py · `met` estimation/switchback_metrics.py · `win` estimation/switchback_windows.py · `fmet` _frame_switchback_metrics.py · `fobs` _frame_switchback_observations.py · `fcal` _frame_switchback_calendar.py · `fsch` _frame_switchback_schedule.py · `draw` _switchback_draw.py · `adm` _switchback_metric_admission.py · `rf` _switchback_refusals.py · `asg` semantics/assignment.py · `suc` semantics/unit_cycle.py · `fv` _frame_validation.py · `dec` decision.py · `study` _study.py · `comp` compatibility.py · `mod` semantics/models.py · `tq` estimation/_student_t.py.

**Notation.** U units, C cycles, K periods per cycle. A window has washout `w`, observation `o`, carryover order `k`, burn-out `b` steps. `F(x)` is the exact rational value of a float; `↓`/`↑` round an exact rational to the nearest float not above/below it ("outward" when applied to a lower/upper bound); `fsum` is the correctly rounded float sum. `t_q(tail, ν)` is the upper-tail Student-t quantile of §10.

## 1. The data

### 1.1 Panel

One row per unit × cycle × period × step, with an arm label and the outcome columns (`sb:3281-3320`).

| Role | Rule | Cite |
|---|---|---|
| unit | Non-empty text. Units are ordered by their text. | `fv:2252-2295`, `sb:1033-1050` |
| cycle | Integers `0..C-1`, contiguous. Not booleans, not floats. | `fv:2396-2431` |
| period | Integers `0..K-1`. May be omitted only under a per-window law (one period per window). | `fv:2432-2438`, `rf:195-202` |
| step | Integers `0..w+o+b-1`. May be omitted only under a per-window law with `w=0, o=1, b=0, k=0`. Replaced by a timestamp under a calendar. | `fv:2439-2445`, `rf:203-211` |
| arm | Non-empty text, the control label or a declared treatment label; constant within a unit-cycle-period. | `fv:2610-2668` |
| outcomes | One column per mean or conversion; numerator and denominator columns per ratio. An outcome column may not be a role column. | `fobs:537-562` |

K is 2 for the two paired laws (default; any other value is refused), at least 3 for fixed counts with `0 < Σm < K`, and 1 for per-window laws (`asg:379-426`).

### 1.2 Window and retained steps

A period has `S = w + o + b` steps in this order: washout, observation, burn-out (`asg:295-296`). Step `s` is **retained** when `w + k <= s < w + o`; `r = o - k >= 1` steps are retained (`sb:937-941`, `asg:282-292`). No other step enters a value; the dense route still requires the other steps to be present and non-null (§6, §7).

Each unit-cycle-period is reduced to one exact number per column (`sb:866-902`, `sb:963-980`, `sb:2336-2351`): for a mean, a ratio numerator or a ratio denominator, the exact rational sum of the column over retained steps; for a conversion, 1 if any retained step holds a non-zero (or true) value, else 0.

### 1.3 Events on a calendar

A calendar is a start instant with a time zone (stored in UTC) and a positive step duration (`asg:299-352`). It requires a schedule log (§1.4) and a `timestamp` column in place of `step` (`sb:3103-3112`, `rf:171-194`).

- **Placement** (`fcal:65-125`). For an event at instant `t` (a timestamp without a zone is UTC), in integer microseconds since the epoch: `i = floor((t - start) / step)`; `step = i mod S`; `period = (i div S) mod K`; `cycle = i div (S·K)`. An event exactly on a boundary belongs to the step that starts there.
- **Horizon**. Events with `t < start` or `t >= start + C·K·S·step` are dropped and counted (`events_before_start`, `events_after_end`). If events were supplied and none is inside, refuse.
- **Daylight saving**. There is no adjustment: the grid is fixed-length in UTC. A one-day step is 24 hours, so after a clock change the local time of every boundary shifts by an hour. Saved `doc.calendar_events` (start 10:00 America/Los_Angeles on 2 March 2026, daily steps across 8 March) reproduces under this rule.
- **Events in one step combine** per unit, cycle, period and step (`fcal:262-275`, `fcal:406-523`): an integer column adds exactly (refused if the total leaves the signed 64-bit range, `fcal:246-259`); a decimal column adds exactly; a float column adds with `fsum`, giving one float per step; a conversion is true when any event value is non-zero, with no 0/1 check. A null or NaN in any event makes the step unknown (§7). Arm labels of one step's events must agree.
- A drawn log on a calendar carries `period_start = start + step·(j·S)` and `period_end = period_start + step·S`, `j = cycle·K + period` (`fsch:192-203`).

### 1.4 Schedule log and roster

`schedule` is a log with one arm per unit, cycle and period (no step), the declared roster `units` (sorted, distinct, non-empty text) and the declared `cycles` count (`fobs:80-137`). With a log (`fobs:285-357`, `fobs:360-409`, `fobs:565-615`):

1. The log must hold exactly one non-null arm for every `(unit, c, p)` in `units × 0..cycles-1 × 0..K-1`. Outside that grid, a duplicate, or a unit that is not text: refuse. A missing or null cell: refuse `assignment_unrecorded`.
2. Arms come from the log. The observation frame may omit the arm column; if present it must equal the log's arm.
3. An observation needs a text unit, a logged `(unit, c, p)` and `0 <= step < S`; a duplicate `(unit, c, p, step)` refuses.
4. Only retained steps are read. A missing discarded step is harmless. A missing or null retained step makes the metric unavailable, not the study (§5, §7).

Without a log (the dense route) every step `0..S-1` of every unit-cycle-period must appear exactly once, and arms come from the rows (`sb:3448-3455`, `fv:2536-2606`).

### 1.5 Arms and allocation

The control label is declared. Treatment labels are: the keys of a per-arm mapping; else the non-control key of the allocation; else, for a per-window law with the allocation omitted, the single non-control label observed (`sb:1053-1115`, `sb:1140-1167`, `study:219-231`). A declared allocation must match the law (`study:52-127`):

| Law | Required weights (control, treatment) |
|---|---|
| paired orders | exactly `0.5, 0.5` |
| fixed count, two arms | control in `{(K-m)/K, 1-m/K}`, treatment in `{m/K, 1-(K-m)/K}`, both positive |
| per-window, two arms | treatment `== p`, and `control + treatment == 1.0` in floats |
| per-arm fixed count | each arm within one ulp of `count/K`; may be omitted |
| per-arm window | each treatment weight `== p_arm`; may be omitted |

All: finite, non-negative, `|sum - 1| <= 1e-12`, and exactly the law's arm labels.

## 2. Assignment laws

For every law the estimate is a mean over **independent replicates**; the variance is their sample variance. `Y[u,c,j]` is the period value of §1.2, `T`/`C` mark treated and control periods.

| Law | Replicate | n | Per-replicate contrast `x_i` | Cite |
|---|---|---|---|---|
| independent order per unit-cycle, CT probability `p` | unit | U | `(1/C) Σ_c ω_c (Y_T − Y_C)`, `ω_c = 1/(2p)` if the cycle is control-first, else `1/(2(1−p))` | `sb:1614-1747` |
| shared order per block | block (cycle) | C | `(1/U) Σ_u ω_b (Y_T − Y_C)`, `ω_b` by the block's order | `sb:1783-1898` |
| fixed count `m` of `K`, per unit-cycle | unit | U | `S_T/(m·C) − S_C/((K−m)·C)`, sums over the unit's treated and control periods | `sb:2439-2514` |
| fixed count, shared block | block | C | `S_T/(m·U) − S_C/((K−m)·U)`, sums over the roster in the block | `sb:2439-2514` |
| coin per window, per unit | window, within each kept unit | Σ windows | two-sample comparison inside each unit, combined by window share (§2.5) | `sb:1278-1387` |
| coin per window, shared | window of the roster-mean series | C | the same on the one series of roster means | `sb:1314-1322` |

### 2.1 Point, variance, degrees of freedom (paired and fixed-count laws)

Point `x̄`, `M2 = Σ(x_i − x̄)²`, `SE = sqrt(M2) / sqrt(n−1) / sqrt(n)` (three separate square roots), `dof = n − 1` (`con:1242-1399`, `con:1286`). The statistic `t = (point − null)/SE` is judged against the schedules the law could have drawn (§4.2.1), not against Student t; only a cycle of more than 64 periods for control and the arm, which no 64-bit mask holds, keeps the t. The arithmetic differs by law and changes the last bits:

- **Paired laws.** Each `x_i` is formed exactly and rounded once to a float (`sb:1689-1694`, `sb:1839-1840`). With replicates in text order of their key (unit text; block number as text) and `x_1` the first: `res_i = x_i − x_1`, `mean = fsum(res)/n`, `M2 = fsum((res_i − mean)²)`, point `= fsum(x_1, mean)` (`con:726-740`, `con:810-831`, `con:1277`).
- **Fixed count.** Exact throughout: `x̄ = Σx_i / n` and `M2` as rationals, each rounded once (`uc:69-90`, `sb:2474-2476`). The exact `x̄` is kept as the test centre (§4.2).

Minimum replication: unit grain needs `U >= 2` whenever a metric of this section will be estimated without an envelope (the exact rule is in §6, "Statistical admission"); a shared paired law needs `C >= 2` and both orders present.

### 2.2 Schedule admission

| Law | Admitted when | Cite |
|---|---|---|
| independent order | two-sided exact binomial p-value of the CT count among `U·C` draws at `p` is `>= 1e-6` | `sb:2033`, `uc:210-226` |
| shared order | the same over `C` blocks, every unit follows the block's order, and both orders occur | `sb:1750-1780`, `sb:2020-2038` |
| fixed count, two arms | every unit-cycle has exactly `m` treated periods; across draws (unit-cycles, or blocks when shared) every position is treated at least once and control at least once; a shared block has one order | `fv:2610-2668`, `sb:2079-2101` |
| coin per window, two arms | a unit is **kept** when it has at least 2 treated and 2 control windows; at least one unit is kept; a shared roster has one order | `sb:2136-2142`, `sb:2183-2226` |
| per-arm laws | order agreement only; support is judged per pair (§2.3, §2.4) | `sb:2229-2241`, `sb:2266-2270` |

### 2.3 Several arms, fixed count (`sb:2591-2637`, `sb:2704-2754`)

For each treatment arm `a` in name order, with `m_a` its count and `m_0 = K − Σm` the control's: keep only the periods labelled control or `a` in every unit-cycle (there must be `m_0 + m_a` of them), and apply the two-arm fixed-count formulas with `K := m_0 + m_a`, `m := m_a`. Rows report these pair values as `periods_per_cycle`, `treated_periods`, `treatment_probability = m_a/(m_0+m_a)`.

Pair support (`sb:2104-2122`): a position is unsupported for the pair when, across draws, `a` or the control is at that position in every draw or in none, and the pair occupies it in at least one draw. Any unsupported position gives an unavailable row for every metric of that pair (§5); other pairs are unaffected.

### 2.4 Several arms, coin per window (`sb:1390-1433`, `sb:2145-2180`)

For each arm `a`: keep the windows labelled control or `a`; within them a window is treated with probability `p_a / (p_a + p_0)`, `p_0 = 1 − Σp` (`sb:1230-1234`). Apply §2.5 to those windows. A unit is kept for the pair with at least 2 windows of each label; no kept unit gives an unavailable row with `n_units = n_cycles = 0`; `n_blocks` stays `C` under a shared schedule. A pair with no window of either label refuses the whole result (§6).

### 2.5 Coin per window: the estimator (`win:281-299`, `win:218-237`)

A **series** is one kept unit's pair windows in cycle order, or for a shared schedule the single series whose value in each window is the exact mean over the whole roster (`sb:1314-1326`). For series `s`: `n_1s, n_0s` treated and control windows, `ȳ_as` arm means, `s²_as` arm sample variances (divisor `n − 1`), all exact rationals.

- weights `w_s = (n_1s + n_0s) / Σ_v (n_1v + n_0v)`; point `Σ_s w_s (ȳ_1s − ȳ_0s)`
- variance `V = Σ_s w_s² (s²_1s/n_1s + s²_0s/n_0s)`, `SE` = the scaled float root of the exact `V` (§10)
- `dof = V² / Σ_{s,a} [w_s⁴ (s²_as/n_as)² / (n_as − 1)]` (Welch–Satterthwaite), reference Student t
- `V = 0`: point and `SE = 0.0` with reason `zero_standard_error` (§5).

## 3. Metric kinds

| Kind | Period value | Estimator | Method label | Cite |
|---|---|---|---|---|
| mean | retained total | §2, §4.2.1 | `switchback_unit_schedule` / `switchback_block_schedule`; `switchback_unit_t` / `switchback_block_t` past 64 periods | `con:1363-1364` |
| conversion | any-event indicator | §2 on the 0/1 values (a difference of proportions of periods) | same | `sb:1718` |
| ratio | numerator and denominator totals | §3.1, or §3.3 under a window law | `switchback_ratio_delta_t` | `cres:107-112` |
| forecast-adjusted mean | retained total, plus one forecast per period | §3.2, or §3.4 under a window law | `switchback_cuped_jackknife_t` | `cres:113-118` |
| any kind under a window law | as above | §2.5, §3.3, §3.4 | `switchback_window_welch_t` | `cres:100-106` |

A ratio or a conversion with a forecast does not exist: it is refused (`adm:77-83`).

**Arm levels.** Ratios and forecast adjustment use the exact per-replicate arm level of a column `V` (`fmet:239-275`); a paired or fixed-count lift divides by the window level of §4.5 instead: paired laws `L_a,i = (1/C) Σ_c ω_c V_a[i,c]` (unit) or `(1/U) Σ_u ω_b V_a[u,b]` (block); fixed count `L_T,i = S_T/(m·N)`, `L_C,i = S_C/((K−m)·N)`, `N = C` (unit) or `U` (block). `x_i = L_T,i − L_C,i`.

### 3.1 Ratio (`met:150-188`)

Rows `(YT_i, DT_i, YC_i, DC_i)` are the arm levels of numerator and denominator. `r_a = ΣY_a / ΣD_a`; point `r_T − r_C`. Checks in order:

1. `ΣD_a = 0` for an arm: `zero_denominator`, no point (treatment checked first).
2. `n = 1`: `insufficient_replicates`, point only.
3. For each arm with `rel_a = Σ(n·D_a,i − ΣD_a)² / (n(n−1)(ΣD_a)²) > 0`: if `F(t_q(α/2, n−1))² · rel_a >= 1`, `weak_denominator`, point only, naming that arm (the plain comparison's rule, `plain.md` §6.4, at this critical value) (`met:121-147`). `α` is the metric's own level, always halved.
4. `ψ_a,i = (Y_a,i − r_a D_a,i) / (ΣD_a/n)`; `Var = Σ(ψ_T,i − ψ_C,i)² / (n(n−1))`; `SE` = the scaled float root of the exact `Var` (§10); `dof = n − 1`. `Var = 0`: `zero_spread`, point only.

### 3.2 Forecast-adjusted mean (`met:207-266`, `fmet:290-337`)

`y_i` is the outcome contrast `x_i`; `f_i` is the same contrast of the forecast column (one forecast per unit, cycle and period, weighted like an outcome). Regress `y` on `f` with an intercept, exactly:

- `n < 2`: `insufficient_replicates`, no point. Then `det = n·Σf² − (Σf)²`; `det ≤ 2^-40 · n·Σf²`, forecasts alike up to rounding as in a redrawn fit (§4.2.1): `rank_deficient`, no point.
- point = intercept `(Σf²·Σy − Σf·Σfy) / det`. It is not shifted by the observed forecast mean.
- `n = 2`: `insufficient_replicates`, point only.
- Delete each replicate and refit: `a_(i)`. A determinant on deletion at most `2^-40` of its first term, as above: `high_leverage`, point only.
- `Var = ((n−1)/n) Σ(a_(i) − ā)²`, `dof = n − 2`. `Var = 0`: `zero_spread`, point only.
- The sum of squares is computed as `z_i = float((a_(i) − min)/(max − min))`, `z̄ = fsum(z)/n`, `F(fsum((z_i − z̄)²)) · (n−1)/n · (max − min)²`, each square formed by multiplication, not `** 2` (§10) (`met:191-204`).

The forecast table (`fmet:163-236`) has the panel's unit, cycle and period columns, the forecast column, and `forecast_at`, `assigned_at`: exactly one row per scheduled unit-cycle-period, both clocks dates or both datetimes in one zone, and the latest `forecast_at` strictly before the earliest `assigned_at`.

### 3.3 Ratio under a window law (`win:322-348`, `win:254-278`, `win:186-195`)

With series weights `w_s` (§2.5) and per series-arm means `ȳ_as`, `d̄_as`: `Ȳ_a = Σ w_s ȳ_as`, `D̄_a = Σ w_s d̄_as`, `R_a = Ȳ_a/D̄_a`, point `R_T − R_C`.

1. `D̄_a = 0`: `zero_denominator`, no point (treatment first).
2. `rel_a = Σ_s w_s² M_dd,as / (n_as (n_as−1) D̄_a²)` with Satterthwaite dof over those terms; if `rel_a > 0` and `F(t_q(α/2, dof_a))² · rel_a >= 1`: `weak_denominator`, point only (the plain comparison's rule, `plain.md` §6.4, at this critical value).
3. `s²_as = (M_yy − 2 R_a M_yd + R_a² M_dd) / (D̄_a² (n_as − 1))` (centred sums within the series-arm); `V = Σ w_s² s²_as / n_as`; dof as §2.5. `V = 0`: `zero_spread`.

### 3.4 Forecast adjustment under a window law (`win:351-454`)

One slope per arm, shared by all series. A lone series needs 3 windows per arm (`insufficient_replicates`, no point); with several series the 2 per arm of a kept unit are enough, so the reason cannot occur there. `F_s` is the series' mean forecast over all its pair windows. In one arm, over its windows: `x = f − f̄_s`, `e = y − ȳ_s`, `Sxx = Σx²`, `b = Σxe/Sxx`, `gap = Σ_s w_s (f̄_s − F_s)`, `level = Σ_s w_s ȳ_s − b·gap`. Point `level_T − level_C`.

- `Sxx = 0` in an arm: `rank_deficient`, no point.
- Why the variance has this form. The fit is `y` on one intercept per series and one slope, so the arm's level is a weighted sum of its outcomes, `level = Σ c_j y_j` with `c_j = w_s/n_s − x_j·gap/Sxx`. Window `j` has residual `r_j = e_j − b·x_j` and leverage `h_j = 1/n_s + x_j²/Sxx`. The HC2 variance of the level is `Σ c_j² r_j² / (1 − h_j)`, taken series by series.
- Per series and arm `v_s = Σ_j round128[c_j² r_j² / (1 − h_j)]`; `h_j = 1` (the window alone fixes its own fitted value): `high_leverage`, point only.
- `round128(v)`: with `e = bitlen(numerator) − bitlen(denominator)`, round `v · 2^(128−e)` to the nearest integer, ties to even, and divide by `2^(128−e)`. The terms have unrelated denominators, so their exact sum would grow with every window; 128 bits is far finer than the 53 of the float the variance ends in, and the rounding is part of the published result (`win:406-412`).
- `V = Σ v_s` over both arms; `dof = V² / Σ [v_s² / (n_s − 1 − 1/N_series)]`. `V = 0`: `zero_spread`.

## 4. From estimate to row

### 4.1 Interval (level `α` of §4.4; `q = t_q(α/2, dof)` two-sided, `t_q(α, dof)` one-sided)

| Row | Bounds | One-sided plan shows | Cite |
|---|---|---|---|
| paired or fixed-count mean, conversion and forecast-adjusted mean | the effects not ruled out (§4.2.1), at level `α` two-sided, `α` on each side one-sided | one bound on its side; the other end stays open | `redraw.py` |
| the same past 64 periods | `point ∓ q·SE` | both bounds, no open side | `con:997-1024` |
| ratio, window | the same outward form from the exact centre | one bound; `open_side = "upper"` for `greater`, `"lower"` for `less` | `con:1615-1650` |
| envelope | §4.6 | one bound, open side as above | `con:1078-1088` |
| any row with `SE = 0` | none (§5) | — | `con:1302-1303` |

A one-sided row whose own level is `0.5` or more is refused (`decision.arm_decision.one_sided_alpha`, `estimation/decision_types.py:113-117`): the central interval it would show has level `2α >= 1`. The level is the row's own, after the split of §4.4; a guardrail's is the plan's `alpha`. A row under a variance envelope is exempt (§4.6): its interval is one-sided. Run on 0.1: one primary `greater` at 0.5 and at 0.6, and a guardrail at 0.5, are refused; two primaries `greater` at 0.9 (0.45 each) and at `1 − 2^−53`, a two-sided plan at 0.6, and an envelope `greater` at 0.6 are analysed. An earlier version of this note said the opposite, from a check whose four primaries each had level `α/4`.

### 4.2 p-value

| Row | Statistic and tail | Cite |
|---|---|---|
| paired or fixed-count mean, conversion and forecast-adjusted mean | the share of schedules at least as far out (§4.2.1) | `redraw.py` |
| ratio, window, and past 64 periods | `z = float((centre − F(null)) / F(SE))` from the exact centre; `greater`: `stdtr(dof, −z)`, `less`: `stdtr(dof, z)`, two-sided: `2·stdtr(dof, −abs(z))` (scipy.special). Stored as `residual_p_value`; `residual_side` is the sign of the exact `centre − null` (`greater`, `less`, `split`) | `uc:115-134`, `con:1687-1693` |
| envelope | §4.6 | `con:1090-1104` |

The paired p-value is not a row field: it is computed when the result frame is built, and the frame has a `p_value` column only if some row is fixed-count, per-window, ratio or forecast-adjusted (`cres:1364-1376`). Significance is `p < α` where a residual p-value exists, else "the interval excludes the null" (`res:2885-2909`).

#### 4.2.1 The test over the schedules (paired orders and fixed counts)

**Schedules.** One set for each arm's pair against control, shared by its metrics. A paired law redraws each draw's order; a fixed count redraws which of the pair's positions carry the arm. A schedule is kept if the law admits it (§2.2, §2.3), so the chances of the rest are renormalised. Up to 4,096 schedules are all listed, each with its exact chance; above that 9,999 admitted ones are drawn from a fixed start, in at most 50 batches.

**Pieces.** With the hypothesised effect `τ`, every treated kept window less `τ` is that window under control; under schedule `s` its treated windows get `τ` back. Each replicate contrast is then linear in `τ`, and with `δ = τ − x̄` it is `P_si + δ·Q_si`. Values are subtracted exactly, divided by their largest term, and only then made floats. With `p`, `q` the means over replicates and `pp`, `pq`, `qq` their centred sums, schedule `s` has `t_s(δ) = (p + δq) / sqrt((pp + 2δ pq + δ² qq)/(n(n−1)))`. A schedule without spread, decided in whole numbers, has `t = 0` when `|mean| <= 1e-9 · sqrt(max(1, mean², own))`, `own = p² + (pp + δ²qq)/n` being the replicates' own mean square, and `±∞` otherwise: terms are at most 1, so rounding in a mean is of the size of `1`, however small the mean.

**p-value.** At `τ = null` the observed `t = (x̄ − null)/SE` is compared with every `t_s`, within a relative `1e-9`, two-sided by `|t_s| ≥ |t|` and one-sided by sign. Listed schedules give the sum of the chances of those that hit; drawn ones `(1 + count)/(M + 1)`, with standard error `p_se = sqrt(p(1 − p)/M)`. Past `1e100` scale units from the estimate (`redraw.FAR`) the p-value is its limit as the null goes far away, so that the null's square is never formed. The note `draws_near_level` says when `|p − α| < 2 p_se`.

**Ends.** The interval holds the effects whose p-value is at least `α`: each end is the farthest such effect on its side. A p-value need not fall steadily from the estimate, so the ends are found from the points where a schedule's membership changes, the roots of `n(n−1) SE² (p + δq)² = δ² (pp + 2δ pq + δ² qq)`, and not by halving. A side whose p-value at the far limit (`τ → ∓∞`) is at least `α` has no end; there the schedules that hit are those with `qq = 0`, `q ≠ 0` and `|q| SE sqrt(n) ≥ sqrt(pp/(n−1))`.

**Both tests.** A row's p-value is the larger of this p-value and Student t's of the same replicates (§4.1, §4.2), at every null, 0 included, and its interval runs from the lower of the two lower ends to the higher of the two upper ends; where the schedules have no end, it has none. Taking one effect out of every treated window is exact at no effect, but where most windows are 0 any effect breaks their ties in line with the schedule that ran, and the schedules alone rule out effects just beside 0. A null is ruled out only where both rule it out, so the row covers at least as often as either test (§4.7). `p_se` is given only when the schedules' p-value is the larger. An end within `1e-9` of the error of a null that is not ruled out is that null.

**The smallest p-value** of a law at a size is the chance of the rarest group of schedules that tie, over the admitted chance, with `D` the number of draws (`UC`, or `C` when shared). Own paired orders at 0.5: `2^{1−D}`; shared at 0.5: `2/(2^D − 2)`; at `p ≠ 0.5`, that of the next-rarest schedule, as the schedules of one order throughout tie. A fixed count: `1/N` (`2/N` two-sided with as many periods of each arm), `N` counted by inclusion and exclusion. Several arms under a fixed count count their listed schedules.

**Planning** reads the same smallest p-value, and plans at the level the steps leave (`sbplan.md` §2.1.1).

**Why a row has no interval.** `too_few_schedules`: the smallest p-value is not below `α`, or the effects at a far limit are not ruled out because too few other schedules exist (also: own orders of fewer than three units). `common_schedule`: an uneven order whose law could reach `α`, where the schedule drawn is so likely that it is not ruled out. The row then shows its estimate and p-value, and says what to run next (§4.4).

**A forecast-adjusted mean** is redrawn as a mean is: under schedule `s` the outcome contrasts are `P_si + δ·Q_si`, and their intercept on the forecast contrasts and its jackknife error (§3.2) replace the mean and its error. The forecast contrasts are taken under `s`, as its contrasts compare other windows, but the forecasts themselves stay: they were made before any assignment, so no schedule could have moved them. Both the intercept and each fit leaving one replicate out are linear in the outcome, so the statistic is `(p + δq)/sqrt((pp + 2δ pq + δ² qq)/(n(n−1)))` as above, with `p`, `q` the intercepts of `P`, `Q` and `pp`, `pq`, `qq` from the left-out fits, and the p-value, the limits and the ends are those of a mean. A redrawn fit whose forecast contrasts are alike, or alike with one replicate left out, to within `2^-40` of their squares has no intercept; it counts as far out on every side, in the p-value, the limits and the ends, as the observed fit would be refused (`constant_covariate`, `high_leverage`). The row then takes the larger p-value with its own Student t (df `n − 2`), as a mean does.

A ratio keeps Student t. Where the law's smallest p-value is not below `α` it shows no p-value and no interval (`too_few_schedules`): the t could read below a level that no schedule of the law can reach, and would then contradict an interval that cannot end.

### 4.3 Null, sides and guardrail margins (`dec:800-1017`, `mod:1286-1319`, `mod:1754-1820`)

| Role | Null `null_abs` | Alternative | Level |
|---|---|---|---|
| no plan (`unassigned`) | 0 | two-sided | 0.05 |
| primary | 0 | the plan's alternative; a one-sided plan must agree with a declared direction | §4.4 |
| guardrail with absolute margin `δ > 0` | `−δ` if the metric should increase, `+δ` if it should decrease | the favourable tail (`greater` / `less`); ignores the plan's alternative | the plan's `alpha`, unsplit |

A guardrail needs an explicit non-neutral direction and a margin. A metric of a plan that is neither primary nor guardrail is a secondary and is refused (§6). Relative margins and non-zero relative nulls are refused.

### 4.4 Alpha (`dec:790-797`, `comp:300-348`)

A primary is tested at `alpha / (primaries × treatment arms)`: the largest float not above the exact quotient of `F(alpha)`. Guardrails and unplanned metrics keep `alpha`. The arm count is 1 for two-arm designs. Unavailable rows carry the same level.

A redrawn switchback's mean or unadjusted conversion needs a level above `redraw.FLOOR = 1e-4`, the least p-value a schedule gives. At or below it the call is refused with `out_of_range` on `alpha`, before data is read, and the route names the least alpha that clears the lowest of those levels, over every metric listed (`_smallest_alpha`). A coin, a ratio, an adjusted mean and a wide fixed count keep Student's t and are not checked.

An interval end that is missing gives advice for the next run (`redraw.advice`): an uneven paired order gets control-first probability `0.5`, and cycles or units that let the law reach the level at the size it has; a law that cannot reach the level gets the cycles that let it; otherwise one more cycle or one more unit. Under a fixed count these sizes are the fewest that can do, not a promise: whether an end exists also depends on the schedule drawn and on the data, and the note says "at least".

### 4.5 Lift as a percent of the control level (`con:1480-1539`)

`lift = Δ̂ / μ̂_C`, with a Fieller set on `(Δ̂, μ̂_C)`. **Paired orders and fixed counts** differ: the level is the mean of every window of the pair, `μ̂_C(Δ) = Ȳ − s·Δ`, with `Ȳ` the unweighted mean of all windows and `s` the arm's share of them (½ for paired orders). The lift is `Δ̂ / μ̂_C(Δ̂)`; its interval is the difference's interval, each end mapped through `μ̂_C(·)`. Where the level is at most 0 at an end, the lifts run through infinity and split in two, so the lift has no interval (`disconnected_interval`). When `Ȳ < 0`, `μ̂_C(·)` falls as the difference grows, so the lift's lower end comes from the difference's upper end and the two ends swap; a one-sided row shows the opposite end. The level moves with the difference because a lift must agree with it; the Fieller set on a redrawn interval would not. Coins, ratios and forecasts keep the Fieller set.

| Law | `μ̂_C` and moments | Cite |
|---|---|---|
| paired | not a Fieller set: `μ̂_C(Δ) = Ȳ − ½·Δ`, `Ȳ` the mean of every window; the lift is `Δ̂ / μ̂_C(Δ̂)`, and each end of `Δ` maps through `μ̂_C` at that end | `levels.py`, `row.py` (`_mapped`) |
| fixed count | the same with `s = m/K`, the arm's share of the windows | `levels.py`, `row.py` (`_mapped`) |
| window difference | exact: `μ̂_C = Σ w_s ȳ_0s`, `var_c = Σ w_s² s²_0s/n_0s`, `cov = −var_c`, `var_a = V`, `df` = the Welch dof; `μ̂_C` rounded to a float | `win:302-319`, `con:1542-1549` |

First condition that applies:

| # | Condition | Reason recorded | Lift point |
|---|---|---|---|
| 1 | ratio, forecast-adjusted or envelope row | `unsupported_construction` | none |
| 2 | no additive point | `insufficient_replicates` or `numeric_range` when that is the additive reason, else `unobserved_response` | none |
| 3 | control level not representable as a float | `control_level_unrecorded` | none |
| 4 | `μ̂_C = 0` | `zero_denominator` (keeps `mean_control = 0`) | none |
| 5 | `μ̂_C < 0` | `nonpositive_arm_mean` | none |
| 6 | point but no test (`SE = 0`, or `var_a = 0`; or the test is `numeric_range`, §5) | `zero_standard_error`; `numeric_range` in the last case (`con:1724`, read from the code, not reached by a run) | `float(F(Δ̂)/F(μ̂_C))` |
| 7 | `var_a > 0` and `var_c = 0` | `zero_variance` | kept |
| 8 | `var_a·var_c − cov² < 0` | `joint_covariance_indefinite` | kept |
| 9 | determinant 0 and `var_a μ̂_C² + var_c Δ̂² = 2 cov Δ̂ μ̂_C` | `zero_relative_variance` | kept |
| 10 | otherwise | none | kept, with bounds when the set is bounded |
| — | binary64 overflow: of the quotient, or of the set; of a variance | `relative_unrepresentable` (no point); `joint_covariance_unrepresentable` (point kept). Not reached by a saved call | — |

The set (`res:3588-3640`, `res:4017-4056`, `res:3660-3711`): `cross = float(cov)`, `err = |F(cross) − cov|`; `var_a' = ↑(var_a + err·2^e)`, `var_c' = ↑(var_c + err/2^e)` with `e = (bitlen(var_a) − bitlen(var_c)) div 2` (bit lengths of numerator minus denominator; `e = 0` when `err = 0`). `q = t_q(α/2, df)` two-sided (the tail is nudged down one float if `2·tail > α`) or `t_q(α, df)` one-sided. Solve exactly `A θ² + B θ + C0 <= 0` with `A = c² − q² var_c'`, `B = −2ac + 2q² cross`, `C0 = a² − q² var_a'`, `a = Δ̂`, `c = μ̂_C` as floats. Bounds exist only when `A > 0` and the discriminant is non-negative: the two roots, the lower rounded down and the upper rounded up to floats that provably enclose the exact roots (80-digit decimal root as a first guess, then exact sign tests). Otherwise the point is kept without bounds and with no reason. A one-sided plan also shows both bounds (coverage `1 − 2α`).

### 4.6 Optional references (`sb:1182-1227`, `rf:95-140`)

| Reference | Applies to | Result |
|---|---|---|
| unit-cycle t approximation | the default for an unadjusted metric on a unit-grain paired or fixed-count law; may be declared explicitly, with the same result | §2.1 |
| variance envelope `V0` | independent order only, a mean metric, one treatment arm; its declared assignment, arms and cycles per unit must equal the analysis | below |
| none allowed | shared laws, window laws, ratio and forecast-adjusted metrics | refused if supplied |

A reference is given per metric name in a mapping. Its value is a t-approximation or an envelope declaration (in 0.1 a mapping that spells one out also passes); anything else is an error, never the default (§6). The checks against the law, the metric and the arms need no data; the envelope's cycles per unit are compared once the data's cycles are known.

**Envelope row** (`con:1027-1164`, `uc:319-346`). `x = Σ_i x_i / U` exact; slope `G = (ct·ω_CT + tc·ω_TC)/(U·C)`.

1. Split rule: accepted CT counts are the `k` with binomial p-value `>= 1e-6` (an interval `[lo, hi]`). `r = ↑ min(1, B(lo−1) + B(hi+1))`, where `B(k) = exp(−n·KL(k/n ‖ p))` is the Chernoff bound of the tail ending at `k`, and a side with no refused count contributes 0. The search for `lo` and `hi` and the evaluation of `B` are stated in §10.4 (`uc:229-309`).
2. `α_eff = ↓(F(α) − F(r))`; refuse if not positive. This is judged at admission, after the realized schedule is admitted and for every declared envelope, also one whose metric is unobserved (`sb:3528-3533`); with no plan the level is 0.05, which no design uses up (the largest `r` over `n <= 3000` is `1.2e-5`). Cutoff `c = ⌈sqrt⌉(V0/U/α_eff)` two-sided, `⌈sqrt⌉(V0/U·(1−α_eff)/α_eff)` one-sided, the smallest float whose square is not below the exact value (`uc:179-200`).
3. Bounds `↓((x − c)/G)`, `↑((x + c)/G)`; a one-sided plan drops the far bound. Point `float(x)`; `mean_slope = float(G)`.
4. Residual `R = x − null·G`; `v = V0/U`. `p = 1` if `R = 0` or (one-sided) `R` is on the unfavourable side; two-sided `min(1, v/R²)`; one-sided `v/(v + R²)`. Report `↑ min(1, p + r)` as `residual_p_value`; `residual_side` is the sign of `R`.
5. `standard_error` is the descriptive §2.1 value (null with one unit, reason `insufficient_replicates`); `dof` is null with reason `not_applicable`; lift is condition 1. Labels: `switchback_unit_variance_envelope`, `residual_chebyshev` (two-sided) or `residual_cantelli`, estimand `mean_unit_retained_window_difference`.

### 4.7 Does it hold

No effect, at least 1,000 experiments a case; coverage of the 95% interval unless said. "Row" is what a row shows, the schedule test and Student t together (a row without an interval counts as holding 0); "t" is Student t alone.

| Design | t | Row |
|---|---|---|
| own orders, 4 units × 1 cycle at 0.5 / 0.8 | 87.3% / 58.5% | 100% (no interval in 100% / 81.9%) |
| 4 × 6 at 0.5 / 0.8 | 95.6% / 94.4% | 94.3% / 95.2% |
| 8 × 1 at 0.5 / 0.8 | 93.6% / 82.1% | 94.3% / 100% |
| 20 × 1 at 0.8 | 92.0% | 94.8% |
| 20 × 6 at 0.5 / 0.8 | 94.5% / 94.9% | 95.4% / 95.0% |
| shared, 3 units, 6 blocks at 0.5 / 6 blocks at 0.8 | 99.6% / 99.9% | 99.6% / 100% |
| shared, 20 blocks at 0.5 / 0.8 | 94.3% / 93.8% | 95.4% / 95.8% |
| share with p below 0.05: 4 × 2 at 0.5 / 6 × 1 | 4.5% / 4.9% | 5.1% / 3.8% |
| share with p below 0.05: 4 × 2 / 8 × 1 at 0.8 | 13.9% / 18.0% | 0.1% / 0.0% |
| coin 0.2, 92% zeros (t only) | 90.3% | 94.6% (a redraw test not shipped) |
| forecast-adjusted mean, effect 1 sd, 8 × 1 / 8 × 4 at 0.8 (600 experiments) | 93.3% / 94.0% | 98.5% / 95.3% |
| the same: a guardrail whose margin is the true effect passes | 9.8% / 10.7% | 1.8% / 5.7% |
| fixed count of control, A and B, 8 × 1 / 20 × 6 | 99.1% / 95.2% | 99.0% / 93.8% |
| the busy period: false difference, fixed count 4 of 5, 48 shared cycles | 7.1% | 3.1% |

**With an effect**, the same runs through the package's own pieces at the true effect, 1,000 to 2,000 experiments a case (coverage se 0.6 to 0.7 points): the schedules alone, Student t, and both (the row).

| Design | Schedules | t | Both | Guardrail at the true effect passes: schedules / t / both |
|---|---|---|---|---|
| conversion 3% → 2%, own orders 6 × 6 at 0.5 / 0.8 | 77.6 / 78.5% | 99.5 / 99.4% | 99.8 / 99.7% | 22.4 / 1.0 / 1.0%; 28.6 / 3.6 / 3.6% |
| the same, three arms of a fixed count, 6 × 6 | 77.3% | 99.8% | 99.8% | 22.7 / 0.9 / 0.9% |
| conversion 2% → 3%, fixed count 1 of 4, 6 × 6 | 68.7% | 94.0% | 94.2% | 31.3 / 26.0 / 26.0% |
| conversion 3% → 2%, shared fixed count 2 of 3, 6 units × 12 blocks | 87.1% | 88.3% | 88.5% | 13.0 / 12.9 / 12.3% |
| the same with 30 units, or 40 blocks, or 30% → 20% | 95.1 to 95.6% | 94.8 to 95.5% | 95.2 to 95.8% | |
| spend mostly zero, 5% → 3%, own orders 6 × 6 at 0.5 / 0.8 | 86.2 / 83.7% | 96.5 / 94.2% | 96.7 / 94.2% | 15.1 / 7.9 / 7.8%; 23.1 / 9.8 / 9.6% |
| normal, effect 1 sd, 4 × 2 at 0.5 / 0.8; 6 × 1 at 0.7; 8 × 4 at 0.8 | 94.2 / 97.0%; 96.8%; 96.2% | 93.8 / 95.1%; 94.5%; 94.6% | 95.5 / 98.9%; 97.8%; 96.3% | |

Where both fail, windows with an event are rare and the arms hold uneven shares; for a conversion the note `few_events` says so by the coins' rule, under every law: the arm with under two thirds of the other's windows has fewer than 10 with an event, or without one. Spend that is mostly zero under paired orders holds even shares and gets no note; with a long tail (log-sd 1.5, own orders 6 × 6, 5% → 3%) it covers 82.8% at 0.5 and 80.1% at 0.8, and the guardrail passes in 22 to 25%, as with the t. Paired orders with rare events keep their coverage and still pass a guardrail at its boundary too often: 9.4% at 12 × 7 at 0.5 (3% → 2%, coverage 97.3%), 9.8% at 6 × 6 at 0.8 (5% → 3%, 99.4%). The larger p-value costs power at 0: at 0.5, 26.1 → 20.7% and 52.0 → 44.1% at 4 × 2, 39.5 → 38.0% at 6 × 1, 40.8 → 40.0% at 8 × 4; at 0.8, 15.4 → 7.6% at 4 × 2.

**The lift** (effect 3): the difference's interval mapped through control's level covers 95.3% at 20 × 1 at 0.8 and 95.5 / 95.0% at 4 × 6 / 20 × 6 at 0.5 (2,000 each); Fieller at the redraws' critical value covered 1.3% to 95.8% there and was rejected. At lifts of 0 and 20% it covers 94.4 to 99.9% at 4 × 2 and 8 × 4, 0.5 and 0.8. Relative to control's level over all stores that could have been drawn, 94.5 to 95.3% at 8 × 4.

**Effects that differ between units** (normal around 3 a window, sd 2; 1,000 each). The difference's 95% interval held the average over the units that ran in 95.5 to 98.8% of runs and the average over all units that could have run in 94.0 to 98.5% (4 × 6, 8 × 1, 8 × 6 and 20 × 6 at 0.5 and 0.8).

**The weighted lift point** of an uneven order lay outside the mapped interval in up to 6.6% of experiments (20 × 1 at 0.8), so the point is divided by the same all-windows level.

## 5. Unavailable results

A row is always returned for each requested metric and arm pair. Columns: E estimate, S standard error, D dof, B bounds, P p-value, L lift point, LB lift bounds, MC `mean_control`. `·` = null.

| Case | E | S | D | B | P | L | LB | MC | `failure_code` · reason | Cite |
|---|---|---|---|---|---|---|---|---|---|---|
| retained response unobserved (§7) | · | · | · | · | · | · | · | · | `source.frame.switchback.response_unobserved` · `unobserved_response`, with count, first key, arm: on two arms the arm of the first unmeasured key; on a several-arm pair the control if it is unobserved, else the treatment, with that arm's own count and key (`fobs:233-247`) | `sb:3115-3174` |
| forecast missing at a scheduled key (§7) | · | · | · | · | · | · | · | · | `source.frame.switchback.metric` · `missing_forecast` | `fmet:316-331` |
| several-arm fixed count, pair lacks position support | · | · | · | · | · | · | · | · | `source.frame.switchback.schedule` · `missing_position_support` | `sb:2640-2675` |
| several-arm window, no unit kept for the pair (`n_units = n_cycles = 0`) | · | · | · | · | · | · | · | · | `source.frame.switchback.schedule` · `insufficient_windows_per_arm` | `sb:1250-1275` |
| ratio, zero denominator in an arm | · | · | · | · | · | · | · | · | `evidence.p_value.unavailable` · `zero_denominator` + arm | `con:1708-1729` |
| forecast fit rank deficient | · | · | · | · | · | · | · | · | `evidence.p_value.unavailable` · `rank_deficient` | same |
| forecast-adjusted window fit, lone series with fewer than 3 windows in an arm (the difference and ratio fits cannot lack replicates: a kept unit has 2 per arm) | · | · | · | · | · | · | · | · | `evidence.p_value.unavailable` · `insufficient_replicates` | same |
| ratio weak denominator / zero spread; forecast high leverage / zero spread / two replicates | ✓ | · | · | · | · | · | · | · | `evidence.p_value.unavailable` · `weak_denominator` (+ arm), `zero_spread`, `high_leverage`, `insufficient_replicates` | same |
| interval endpoint, or the float root of the variance (§10), not representable; a window difference keeps its lift point and `mean_control` with lift reason `numeric_range` (§4.5 row 6) | ✓ | · | · | · | · | · | · | · | `evidence.p_value.unavailable` · `numeric_range` | `con:1706`, `met:82-90` |
| paired or fixed-count mean or forecast-adjusted mean: the law's schedules cannot reach the level, or a side's far limit is not ruled out | ✓ | ✓ | ✓ | · | ✓ | ✓ | · | ✓ | `too_few_schedules`; `common_schedule` under an uneven order (§4.2.1) | `row.py` |
| ratio, the law cannot reach the level | ✓ | · | · | · | · | · | · | · | `too_few_schedules` | `row.py` |
| paired or fixed count, `SE = 0` | ✓ | 0.0 | ✓ | · | · | ✓ | · | ✓ | `evidence.p_value.unavailable` · `zero_standard_error`; lift reason the same | `con:1749-1758` |
| window difference, `V = 0` | ✓ | 0.0 | · | · | · | ✓ | · | ✓ | `evidence.p_value.unavailable` · `zero_standard_error` | `win:293-297` |
| test available, lift not (§4.5 rows 3–9) | ✓ | ✓ | ✓ | ✓ | ✓ | per §4.5 | · | per §4.5 | none; `relative_unavailable_reason` only | `con:1480-1539` |
| envelope with one unit | ✓ | · | · | ✓ | ✓ | · | · | · | none; `standard_error_unavailable_reason = insufficient_replicates` | `con:1105-1109` |

Rows without a point keep the design counts, the method labels the metric would have had (the envelope's method, reference and estimand when an envelope is declared for it; run on 0.1), the level, null and alternative. Their lift reason is `unsupported_construction` for ratio and forecast-adjusted metrics and `unobserved_response` otherwise, including the two schedule cases (`con:1472-1477`). An unobserved several-arm window pair reports `n_units = U`, `n_cycles = U·C` and no window counts (`sb:3218-3228`).

## 6. Refusals

Kind: **A** wrong argument, **D** bad data, **U** unsupported. 0.1 raises `CapabilityError` for U and one class, `InvalidRequestError`, for both A and D; the A/D split here is this note's reading of whether the call or the data is at fault. **V** = protects statistical validity, **H** = input hygiene. Code prefix `s.` = `source.frame.switchback.`; the word after `·` is the `reason`. Refusals happen before any row is computed; the order is declarations, roles, metrics, references and plan, then the data (`sb:3330-3534`). So a plan or reference fault is reported before a data fault. Within the data the order is: domains, an envelope's cycles per unit, duplicate and missing rows, arm labels and counts, values, the two-unit rule, schedule admission, an envelope's used-up level, then the forecast table (`sb:3457-3533`), so too few units is reported before a late forecast. Run on 0.1 with two faults in one input: a wrong cycle count is reported ahead of an infinite, null or text value, a duplicate row, a missing row, a third arm, one unit and an implausible split, and behind a non-integer cycle; a used-up level is reported behind every one of those. All of these are refused when the analysis is bound, so before any row and also where only the diagnostic is asked. The numeric refusals of the reductions (a period total, contrast or spread that is not a finite float; saved `refuse.values`, `metric.numeric_extremes`) are raised at binding too, after the forecast table. Two refusals come later, when the result is run: a one-off count check on a several-arm coin (under "Statistical admission") and an interval half-width that is not finite (`estimation.contrast.contrast_interval_half`, `con:1331-1332`; read from the code).

| Condition (exact test) | Kind | 0.1's code · reason | | Cite |
|---|---|---|---|---|
| **Declarations** | | | | |
| identification is not a randomized design; assignment is not a switchback | A | `s.identification` · `unsupported_identification`; `s.assignment` · `unsupported_assignment` | H | `sb:2929-2952` |
| paired law with K ≠ 2 | A | `model.field.literal` | H | `asg:393-408` |
| fixed count with `K < 3` or `Σm >= K`; window law with K ≠ 1 | A | `definition.assignment.fixed_count`; `definition.assignment.bernoulli_window_periods` | H | `asg:413-426` |
| per-arm window probabilities sum to 1 or more; a one-arm mapping used as two-arm | A | `s.assignment` · `treated_probability_total`, `per_arm_probabilities` | H | `asg:171-203` |
| carryover not an integer, or outside `0 <= k < o`; boolean step counts | A | `definition.assignment.carryover_order_type`, `…carryover_order_range`, `…reject_bool` | V | `asg:263-292` |
| calendar start without a zone, numeric start or step, step `<= 0` | A | `definition.assignment.calendar` · `naive_start`, `numeric_start`, `numeric_step`, `nonpositive_step` | H | `asg:309-352` |
| allocation missing (non-window two-arm), wrong labels, not finite, `abs(sum−1) > 1e-12`, control also in a per-arm mapping, more than one treatment without a per-arm law | A | `s.identification` · `invalid_allocation` | H | `sb:1053-1094`, `study:52-99` |
| allocation differs from the law's exposure (§1.5) | A | `s.identification` · `unequal_allocation` | V | `study:102-127` |
| window law, allocation omitted, observed labels do not give exactly one treatment | D | `s.identification` · `invalid_allocation` | H | `sb:1140-1167` |
| **Roles and columns** | | | | |
| frame is lazy or not a dataframe | A | `source.frame.input_type` | H | `fv:438-464` |
| calendar without timestamp; timestamp without calendar; step with calendar; period omitted off a window law; step omitted off a one-step window law | A | `s.columns` · `timestamp_required`, `timestamp_without_calendar`, `step_with_calendar`, `period_required`, `step_required` | H | `rf:171-211` |
| a role given as something other than the name of a column (`unit=1`, `cycle=("cycle",)`, `step=1.5`; run on 0.1) | A | `s.columns` · `missing_column`; a list (`unit=["unit"]`) is an uncoded `TypeError` in 0.1 | H | `fobs:537-562` |
| calendar without a schedule log | A | `s.observation_design` | H | `sb:3103-3112` |
| a role or metric column is absent; a metric reads a role column; two roles share a column (log route) | A | `s.columns` · `missing_column`, `metric_overlaps_column`, `overlapping_roles` | H | `fobs:537-562`, `fobs:584-589` |
| unit or arm label empty or not text | D | `s.columns` · `empty_label`, `non_string_label` (arm); `s.domain` · same (unit) | H | `fv:2252-2295` |
| **Domains and dense schedule** | | | | |
| no rows; cycle, period or step not exact non-boolean integers | D | `s.domain` · `empty_domain`, `non_integral_domain` | H | `fv:2322-2352` |
| cycles not `0..C-1`; periods not `0..K-1`; steps not the expected range | D | `s.domain` · `non_contiguous_cycle_domain`, `unexpected_domain` | H | `fv:2396-2445` |
| null unit, null arm | D | `s.missingness` · `null_unit`, `null_group` | H | `fv:2409-2414`, `fv:2529-2534` |
| duplicate (unit, cycle, period, step); a unit with fewer rows than `C·K·steps` | D | `s.schedule` · `duplicate_schedule_cells`, `incomplete_schedule` | V | `fv:2536-2606` |
| two arms inside one unit-cycle-period; an arm outside the declared labels; wrong number of treated periods in a unit-cycle | D | `s.schedule` · `conflicting_arms`, `third_arm`, `invalid_period_assignment` | V | `fv:2617-2667` |
| **Schedule log** | | | | |
| roster or metric names not distinct non-empty text; cycles not a positive integer | A | `s.observation_design` | H | `fobs:49-64` |
| log unit not text; cell outside roster, cycles or periods; duplicate cell | D | `s.schedule` · `unit_not_text`, `off_schedule_assignment`, `duplicate_assignment_cells` | V | `fobs:302-331` |
| a declared cell missing or null in the log | D | `s.assignment_unrecorded` | V | `fobs:341-356` |
| observation off the log or step outside `0..S-1`; arm label differs from the log; duplicate observation | D | `s.schedule` · `off_schedule_observation`, `observation_arm_mismatch`, `duplicate_schedule_cells` | V | `fobs:369-408` |
| `missing="zero"` metrics and the log's complete-event metrics are not the same set | U | `s.event_coverage` · `coverage_not_declared`, `zero_policy_not_declared` | V | `fobs:121-131` |
| drawn log passed with a different assignment or identification; neither passed nor drawn | A | `s.observation_design` | H | `fobs:144-169` |
| **Calendar** | | | | |
| timestamp column is not a datetime; null timestamp; events supplied and none inside the horizon | D | `s.calendar` · `not_a_timestamp`, `null_timestamp`, `no_events_in_horizon` | H | `fcal:47-109` |
| horizon end not a representable instant | A | `s.observation_design` (field `cycles`) | H | `asg:522-540` |
| events of one step carry different arm labels | D | `s.schedule` · `observation_arm_mismatch` | V | `fcal:388-403` |
| **Values** | | | | |
| dense route: null or NaN outcome, in any step | D | `s.missingness` · `null_metric` | V | `fv:2679-2692`, `fmet:67-76` |
| non-numeric outcome; infinite outcome; conversion not boolean or 0/1 (the rule for each kind follows the table) | D | `s.numeric` · `nonnumeric_metric`, `nonfinite_numeric`, `non_binary_conversion` | H | `fv:2693-2739`, `fmet:77-93` |
| a period total, a replicate contrast or a centred moment is not a finite float; integer events of one step total outside signed 64 bits | D | `s.numeric` · `aggregated_outcome_overflow`, `inverse_probability_nonfinite`, `cycle_contribution_overflow`, `centered_contrast_reduction_overflow`, `unit_slope_nonfinite` | H | `sb:1582-1611`, `sb:1639-1745`, `sb:2473-2483`, `fcal:246-259` |
| **Metrics and forecasts** | | | | |
| type other than mean, conversion, ratio | U | `s.metric` · `unsupported_metric_type` | H | `adm:195-205` |
| winsorization, `missing` other than `error` (or `zero` with a log), sensitivity methods, prior, non-CUPED method, renamed CUPED | U | `s.metric` · `ignored_metric_option` | H | `adm:254-311`, `adm:85-94` |
| `window_days`; several covariates | U | `s.metric` · `unsupported_metric_option`, `cuped_linear_construction_unsupported` | H | `adm:274-286`, `adm:321-326` |
| forecast adjustment on a ratio or conversion; covariate not one continuous complete column | U | `s.metric` · `cuped_requires_mean`, `invalid_forecast_declaration` | V | `adm:77-109` |
| adjusted metric without a forecast table; a forecast table with no adjusted metric | U | `s.metric` · `pre_assignment_forecasts_required`, `unused_forecasts` | H | `fmet:175-181`, `adm:314-319` |
| forecast table: columns missing or repeated; not one row per scheduled key; clocks of mixed type; latest forecast not before first assignment; non-numeric or infinite forecast | U | `s.metric` · `forecast_columns`, `forecast_keys`, `forecast_clock_dtype`, `forecast_not_pre_assignment`, `nonnumeric_forecast`, `nonfinite_forecast` | V | `fmet:96-236`, `fv:1463-1486` |
| duplicate metric names; no metrics; unknown type name; a categorical or a second covariate on the adjustment method | A | `frame.duplicate_metric_name`, `frame.metrics_empty_supply`, `frame.metric_unknown_type`, `estimation.engine.method_covariates` | H | `_metric_specs.py:308-367`, `declarations.py:802-805` |
| a metric name that is empty or only spaces, in a list or a mapping (run on 0.1) | A | `definition.unit_cycle.references` · `invalid metric key` (the name is used as a reference key) | H | `suc:142-143` |
| **Plan** | | | | |
| a one-sided row whose own level is `0.5` or more and that has no variance envelope (§4.1) | A | `decision.arm_decision.one_sided_alpha` | V | `estimation/decision_types.py:113-117` |
| `q` other than 0.10; view multiplicity; non-fixed inference; relative margin; plan-level method, sensitivity or prior | U | `s.plan` · `multiplicity_q`, `view_multiplicity`, `unsupported_inference`, `relative_margin`, `unsupported_plan_override` | V | `dec:639-697` |
| a declared metric is neither primary nor guardrail under a plan (a secondary) | U | `s.plan` · `family_inference` | V | `dec:700-712` |
| plan names an undeclared metric; guardrail without explicit direction or margin; one-sided plan against a primary's direction | A | `plan.metrics.unknown`, `plan.guardrail.direction`, `plan.guardrail.margin_required`, `plan.primary.alternative_direction` | V | `dec:847-874`, `dec:982-983` |
| **References** | | | | |
| `contrast_references` is not a mapping (a list, a text); a key that is not text or is blank (run on 0.1) | A | `definition.unit_cycle.references` · `references must be a mapping`, `invalid metric key` | H | `suc:135-143` |
| a reference value that is not a t-approximation or an envelope declaration (`"envelope"`, `None`, `30.0`, the class instead of an instance) | A | a Pydantic `ValidationError` in 0.1, with no code; it is never read as the default | V | `suc:144-149` |
| any reference under a window law | U | `source.switchback.contrast_reference` · `window_law_reference` | V | `sb:1170-1179` |
| reference for an undeclared metric, a ratio or adjusted metric, a shared law; envelope with a different assignment or arms, off the independent order, on a conversion, or with other cycles per unit | A | `unit_cycle.reference_mismatch` · `undeclared_metric`, `unadjusted_reference_on_joint_metric`, `unit_reference_on_shared_schedule`, `assignment_or_groups`, `additive_conversion_unsupported`, `cycles_per_unit` | V | `sb:1195-1223`, `sb:3468-3472` |
| envelope built on a non-independent law; envelope keyed under another metric | A | `definition.unit_cycle.assignment`, `definition.unit_cycle.references` | V | `suc:57-73`, `suc:135-155` |
| split-refusal bound uses up alpha (`F(α) − F(r) <= 0`); at admission, last | A | `unit_cycle.error_budget_exhausted` | V | `uc:332-339`, `sb:3528-3533` |
| **Statistical admission** | | | | |
| fewer than 2 units, unit grain, not a window law, and some metric that will be estimated here lacks an envelope. "Will be estimated here": not a ratio, not forecast-adjusted, and, on a two-arm design, not unobserved (§7). So one unit whose only such metric is unobserved gives an unavailable row, not a refusal (run on 0.1) | D | `s.units` · `insufficient_independent_units` | V | `sb:3473-3505` |
| paired law: binomial p-value of the realized CT count `< 1e-6` (draws = unit-cycles, or blocks when shared) | D | `s.schedule` · `implausible_realized_split` | V | `sb:2026-2076` |
| shared paired law: all blocks one order | D | `s.schedule` · `shared_schedule_missing_cycle_order` | V | `sb:2038` |
| shared law: units disagree on a block's order | D | `s.schedule` · `shared_block_order_mismatch` | V | `sb:1766-1779`, `sb:2083-2090`, `sb:2189-2193` |
| fixed count, two arms: a position always or never treated across draws | D | `s.schedule` · `missing_position_support` | V | `sb:2093-2100` |
| window law, two arms: no unit with 2 treated and 2 control windows | D | `s.schedule` · `insufficient_windows_per_arm` | V | `sb:2196-2214` |
| several-arm coin per window: for some arm, no window anywhere is labelled that arm or the control (for example every window is one treatment). Raised when the result is run; the diagnostic is still returned. Run on 0.1: all `B` refuses; `B` and `C` without control, or control only, give unavailable rows | D | `estimation.diagnostics.total_observed_count` (the assignment-integrity count of that pair is zero) | V | `estimation/assignment_integrity.py:210-231`, `estimation/diagnostics.py:350-352` |
| **Draw** | | | | |
| seed not an integer in `0..2^63−1`; column names not distinct or reserved (`draw_seed`, `draw_procedure`, and `period_start`, `period_end` on a calendar) | A | `s.observation_design` | H | `fsch:44-64` |
| more than `2^64` possible orders or arrangements per cycle | A | `s.assignment` · `fixed_count_orders_exceed_draw_space` | H | `draw:141-156`, `draw:225-239` |
| no admitted schedule in 100 attempts | D | `s.schedule` · `no_supported_draw` | V | `fsch:158-172` |
| **Not refused in 0.1: uncoded errors** (saved outputs) | | | | |
| a parallel assignment passed to the frame entry point or to the draw; `None` as the panel frame; calendar events whose arm column is a pandas categorical or an Arrow dictionary (a Polars categorical is accepted) | A | `AttributeError`, `TypeError`, `ArrowNotImplementedError` with no code | H | saved `refuse.declarations`, `refuse.draws`, `refuse.input_types`, `calendar.value_kinds` |

**Which values each metric kind accepts** (run on 0.1 on the dense and the log route, which agree; `fv:2693-2739`, `fmet:60-93`). "Number" includes numpy numbers and `Decimal` or `Fraction` objects in a pandas object column.

| Column used as | Accepted | Refused |
|---|---|---|
| a plain mean's outcome | anything Python's `float()` reads as a finite number: booleans, integers, floats, decimals, and text that spells a number | anything else, and infinities (`nonfinite_numeric`) |
| a conversion's outcome | booleans; a real number other than a decimal (`numbers.Real`: integer, float, fraction) equal to 0 or 1 (`fv:2702`) | any other number; a decimal even when it is 0.00 or 1.00; text (`non_binary_conversion`) |
| a ratio's numerator or denominator; the outcome of a forecast-adjusted mean | a numeric column: integers, floats, decimals; an object column whose values are all numbers and none a boolean (`fmet:45-51`) | a boolean column; text (`nonnumeric_metric`); infinities (`nonfinite_numeric`) |
| a forecast | integers, floats, decimals | a boolean column; text (`s.metric` · `nonnumeric_forecast`, kind U); infinities (`nonfinite_forecast`) |

Text as a plain mean's outcome is accepted in 0.1 and is carried; it looks like an oversight in 0.1, since the same column is refused in every other use.

## 7. Missing data

| Situation | Dense route (no log) | Log route |
|---|---|---|
| a row absent for a discarded step (washout, carryover, burn-out) | refused (`incomplete_schedule`) | ignored |
| a row absent for a retained step | refused | the metric is unobserved in that period's arm — unless the metric is `missing="zero"`, named a complete event feed by the log, and not a ratio: then the step counts as zero (false for a conversion) (`fobs:423-458`, `fobs:525-534`) |
| a recorded null or NaN | refused (`null_metric`), in any step | unobserved if in a retained step; never zero |
| a ratio with an absent retained step | refused | unobserved even with `missing="zero"`: a denominator is never supplied (`fobs:439`) |
| a forecast value null at a scheduled key | only metrics using that forecast are unavailable (`missing_forecast`, with the count and first key); a missing key refuses the table | the same (`fv:1463-1486`, `fmet:316-331`) |
| a whole unit or the last cycle absent from the log | — | refused (`assignment_unrecorded`) |

An unobserved metric (`fobs:213-250`): on a two-arm design the whole metric is one unavailable row. On a per-arm design only the pairs that include an arm with an unobserved period are unavailable; the other pairs are estimated (`sb:3115-3262`). Other metrics keep their results and their level. There is no complete-case analysis. `missing="zero"` without a log is refused (`adm:262`).

## 8. Drawing a schedule (`draw:41-384`, `fsch:94-218`)

`draw(assignment, identification, units, cycles, seed)`; the roster is sorted, so its order never matters.

**Word.** `word(procedure, seed, stage, label, cycle, attempt, counter)` = the first 8 bytes, big-endian, of SHA-256 over: `procedure` (ASCII) · one zero byte · three length-prefixed fields (4-byte big-endian length, then bytes): `str(seed)`, `stage`, `label` · `cycle` as 8 bytes, `attempt` as 4, `counter` as 4, big-endian. `stage` is the law's scheme name; `label` is the unit, or the empty string for a shared law.

| Design | `procedure` | One cycle's draw |
|---|---|---|
| paired order | `increment.switchback.schedule.v1` | control-first iff `word·den < num·2^64`, with `num/den` the exact ratio of the float `p` (counter 0) |
| fixed count, two arms | same | `index` = first `word mod n` over counters 0, 1, … with `word < floor(2^64/n)·n`, `n = C(K, m)`; treated positions = the `index`-th `m`-subset of `0..K-1` in lexicographic order |
| coin per window, two arms | same | treated iff `word·den < num·2^64` for `p` (counter 0) |
| fixed count, several arms | `increment.switchback.multi_arm_schedule.v1` | `index` as above with `n` = the multinomial count of arrangements; arms in name order each take a lexicographic subset of the still-free positions, the first arm being the most significant mixed-radix digit (radix = arrangements of the remaining arms and control); control takes the rest |
| coin per window, per-arm | `increment.switchback.multi_arm_window.v1` | thresholds `T_j = floor(Σ_{i<=j} F(p_i) · 2^64)` over arms in name order; the arm is the first `j` with `word < T_j`, else control (counter 0) |

**The steps, and why each is what it is** (`draw:81-205`). `W = 2^64`, the number of words.

- *Coin.* A word `w` stands for the point `w/W` of `[0, 1)`. "Below `p`" means `w/W < p` as exact rationals, `p` being the float's exact value: `w·den < num·W`. A float product would round at the boundary, and two machines could then disagree on a draw.
- *Uniform index over `n` options.* `W` is not a multiple of `n`, so `w mod n` alone would favour the low indices. Words at or above the last whole multiple `W − (W mod n)` are passed over, counters 0, 1, 2, … in turn, and the first word below it gives `w mod n`. More than `W` options cannot be addressed and are refused.
- *The subset at rank `r`* among the `m`-subsets of `0..K−1` in lexicographic order. Go through the elements `e = 0, 1, …`. With `t` members still to choose, the subsets that take `e` next number `C(K−e−1, t−1)`. If `r` is below that number, `e` is a member; otherwise subtract it from `r` and leave `e` out. Stop when `m` members are chosen.
- *Several arms, fixed count.* Counts `m_1 … m_A` for the arms in name order and `m_0` for the control. The arrangements number `Π_i C(m_0 + … + m_i, m_i)`, a multinomial. The index is read as mixed-radix digits, the first arm the most significant: for arm `i`, `digit = index div R_i`, `index = index mod R_i`, where `R_i` is the number of arrangements of the later arms and the control. The digit is the rank of the arm's subset among the positions still free, in their order; the control takes what is left.
- *Several arms, coin.* The thresholds are whole numbers, `T_j = floor(Σ_{i<=j} F(p_i)·W)`, fixed once per law; the word is compared with them as an integer. This is not the same rule as the two-arm coin at a boundary word, and each law keeps its own.

**Redraw.** Attempts 0..99; the first attempt that is admitted is kept and `draw_attempts` is its 1-based number. Not admitted: any `s.schedule` refusal of §6 (implausible split, missing order, missing position support, no kept unit); for several arms, any pair with an unsupported position (fixed count) or with no unit holding 2 windows of each label (window). After 100, refuse.

**Log.** One row per unit, cycle, period in that order: the four role columns, `draw_seed`, `draw_procedure`, and on a calendar the period bounds of §1.3. The result also carries the assignment, identification, seed, procedure, attempts and column names, so the analysis may omit them; a different declaration is refused.

**To get identical schedules a fresh implementation must copy exactly:** the byte framing and field order above; the three procedure strings; SHA-256 and the 8-byte big-endian read; the exact rational threshold tests (no float comparison); rejection sampling with that limit and counter sequence; lexicographic unranking and the name-ordered mixed radix; sorted units and the empty label for shared laws; the admission tests, including scipy's two-sided exact binomial p-value at the `1e-6` boundary; and the attempt numbering. All 2,112 drawn cells of the saved draw calls, and the saved attempt counts, reproduce under these rules.

## 9. The assignment diagnostic (`sb:200-283`, `sb:2244-2333`)

Built from the admitted schedule before any outcome is reduced.

| Field | Value |
|---|---|
| `randomization_law`, `independence_grain` | the law's scheme and grain |
| `schedule_complete` | always true (an incomplete schedule refuses) |
| `n_units` | roster size; under a two-arm unit-grain window law, the kept units |
| `n_cycles` | `n_units × C` |
| `n_blocks` | `C` for a shared law, else null |
| `probability_ct`, `ct_cycles`, `tc_cycles` | paired laws only: `p` and the realized order counts (unit-cycles, or blocks when shared); `ct_count`/`tc_count` are aliases |
| `periods_per_cycle` | `K` for fixed count, 1 for window laws, null for paired |
| `treated_periods`, `treatment_probability` | two-arm fixed count: `m`, `m/K`; two-arm window: null, `p` |
| `per_arm_treated_periods`, `per_arm_treatment_probability` | the per-arm mapping of a several-arm law |
| `assigned_treated_windows`, `assigned_control_windows` | two-arm window law: window counts over all units (row 0 only when shared) |
| `treated_windows`, `control_windows`, `excluded_units` | the same over kept units, and the number of units not kept |
| `washout_steps`, `observation_steps`, `burnout_steps`, `carryover_order`, `retained_steps` | the window; `retained_steps = o − k` |
| `washout_rows`, `observation_rows`, `burnout_rows`, `retained_rows` | `U·C·K` (full roster) times the matching step count |
| `events_before_start`, `events_after_end` | events dropped outside a calendar horizon; null without a calendar |
| `identifying_assumption`, `integrity_failures` | `no_residual_carryover_after_discarded_steps`; always empty |

It is not a balance test and holds no p-value. 3,443 saved diagnostic fields reproduce.

## 10. Numerical care that changes outputs

| Where exact rational arithmetic is used | What a float implementation gets wrong (measured on the saved calls) | Cite |
|---|---|---|
| Inputs are read as their exact values (integers, decimals, the binary value of a float); period totals are exact | Converting inputs to floats first: `metric.large_integers` (counts near `2^53`) gives estimate 3.87 for 3.07, SE 0.60 for 0.12, p-value off by a factor of 185; `metric.numeric_extremes` changes; 3 more calls move in the last bit. Rounding period totals first: 18 calls move | `sb:702-834`, `sb:2336-2351` |
| Arm levels and replicate contrasts formed exactly, rounded once | rounding arm levels before subtracting: 41 of 68 calls move (up to `5e-13`), the two calls above fail, and `doc.pilot_unequal_order` reports a different lift reason | `fmet:239-275`, `sb:1689-1694` |
| Fixed-count mean and `M2` exact; test centre exact | float pipeline: 17 calls move by up to `4e-15` | `uc:69-90` |
| Test statistic from the exact centre minus the null (fixed, ratio, adjusted, window) | using the rounded point: 18 calls move by up to `8e-15`; matters when a guardrail margin is within a few floats of the estimate | `uc:115-134` |
| Window moments, weights, Welch dof exact; HC2 terms to 128 bits | float moments: 13 calls move, up to `6e-12`; `metric.degenerate_fits` (constant ratio) returns SE `1.3e-9` and an interval where 0.1 reports `zero_spread` | `win:63-70`, `win:406-412` |
| Ratio and forecast fits on integer-scaled exact columns; zero tests (`zero_denominator`, `rank_deficient`, `high_leverage`, `zero_spread`) are exact equalities, but for the forecast fit's determinants (§3.2) | the same failure as the row above: an exact degeneracy becomes a tiny number (inferred for the non-window fits; measured for the window fit) | `met:48-65`, `met:207-234` |
| Outward rounding of fixed/ratio/adjusted/window bounds, lift bounds, envelope bounds, cutoff and p-value | nearest rounding: up to `3e-15` | `uc:53-66`, `res:3648-3683` |
| Alpha split rounded down | nearest rounding can exceed the exact share (inferred; no saved call lands on such a float) | `comp:300-338` |
| Calendar: integer and decimal events of a step added exactly, floats by `fsum` to one float | adding float events of a step exactly instead: 8 calendar calls move by up to `3e-15` | `fcal:235-269` |

Float steps that must be copied as written for identical bits: the paired-law centred moments (first-replicate shift, `fsum`), `SE = sqrt(M2)/sqrt(n−1)/sqrt(n)`, the lift co-moments, the jackknife scaling of §3.2, and the two rules below.

- **Root of an exact variance** (`met:82-90`): `SE = ldexp(sqrt(float(V / 4^s)), s)` with `s = (bitlen(numerator) − bitlen(denominator)) div 2`. The same bits as `sqrt(float(V))` in the ordinary range, and still a standard error when `V` itself is below about `1e-308` or above `1e308` (outcomes scaled by `1e-310` under a window law give a full row in 0.1). A root that is zero or overflows gives `numeric_range`.
- **Squares.** The paired-law moments and lift co-moments square with `** 2` (`con:738`, `con:758`, `con:824`); the jackknife of §3.2 squares by multiplication (`met:199-204`). On the machine used here `x ** 2 != x * x` for 0.13% of random values; following the wrong one moved the standard error of 1 random panel in 1,376 by one unit in the last place.

### 10.1 Rounding an exact value to a float (`uc:53-66`, `met:68-74`, `res:3648-3657`)

Python's conversion of a rational to a float is correctly rounded to nearest and fails when the value is beyond the largest float.

- `↓x`: convert; if the float is above `x`, take the next float down. `↑x`: the mirror. If there is no finite float on that side, the value is not representable (a refusal, or a missing lift, as each rule says).
- *Nearest, for a point estimate*: convert. Not representable when the conversion fails, or when a non-zero value becomes `0.0` (a point of zero would misstate it).
- Decimal first guesses use 80 significant digits, far more than the 17 a float holds, so the float taken from a guess is within one float of the exact value. A guess is never a result: an exact comparison always follows.

### 10.2 Roots (`met:82-90`, `uc:179-200`)

- *Standard error of an exact variance*: the scaled float root stated above.
- *Certified root, for the envelope cutoff*: the smallest float `c` with `F(c)² >= v`. Start from any float near `sqrt(v)` (the scaled float root is within a float or two). While `F(c)² < v`, step up one float. Then, while the float below `c` still has a square `>= v`, step down. The result does not depend on the start. `v = 0` gives `0.0`; a root above every float is not representable.

### 10.3 The t tail from an exact centre (`uc:115-134`)

`d = centre − F(null)` exactly. `z = float(d / F(SE))`: one rounding, after the subtraction, so a null a few floats from the estimate is not lost; if the quotient is beyond the floats, `z = ±inf` by the sign of `d`. Tail by `scipy.special.stdtr` (the t distribution function): `greater` `stdtr(ν, −z)`, `less` `stdtr(ν, z)`, two-sided `2·stdtr(ν, −|z|)`. The lower tail of `−z` is used, not `1 −` the tail of `z`, so a small p-value keeps its digits. The side is the sign of the exact `d`.

### 10.4 The split rule's accepted counts and the Chernoff bound (`uc:229-309`)

**Accepted counts.** A count `k` of control-first cycles among `n` is accepted when `binomtest(k, n, p).pvalue >= 1e-6` (scipy's two-sided exact test, which adds the probabilities of all counts no more likely than `k`). Binomial probabilities rise to the mode `m = min(n, floor((n+1)·F(p)))` and fall after it, so the accepted counts are one run that contains `m`. Each end is found by halving: `lo` between `−1` (refused by convention) and `m`, `hi` between `m` and `n+1`. That is about `2·log2(n)` tests instead of `n+1`; on every `(n, p)` of a grid of 80 it gives the same `lo, hi` as testing every count, and at `n = 500,000` the bound takes 0.01 s instead of 74 s.

**The bound.** `B(k) = exp(E)`, `E = n·ln n + k·ln p + (n−k)·ln(1−p) − k·ln k − (n−k)·ln(n−k)` (this is `−n·KL(k/n ‖ p)` with the division taken inside the logarithms; a term with coefficient 0 is left out). It must not come out below its true value, so:

- arithmetic is decimal with every operation rounded up (`ROUND_CEILING`);
- the precision is `max(80, digits(n) + 32, 4 − e_p)` digits, `e_p` being the (negative) decimal exponent of the exact `p`: enough to hold `p` and `1 − p` exactly, and to keep 32 digits after multiplying a logarithm by a coefficient as large as `n`;
- the exponent range is `±999999`, so no step underflows or overflows;
- a decimal `ln` is correctly rounded, so the true logarithm lies strictly between its two neighbours; take the neighbour above when the coefficient is positive and the one below when it is negative;
- `E >= 0` gives 1. `E < −800` gives the smallest positive float `5e−324`: `exp(−745)` is already below it, and −800 leaves a margin. Otherwise `exp(E)`, then its upper neighbour, capped at 1.

`r = ↑ min(1, B(lo−1) + B(hi+1))`.

### 10.5 The bounds of the Fieller set (`res:3660-3711`)

For `A θ² + B θ + C0 <= 0` with `A > 0` and a positive discriminant `D`, the set is the interval between the two roots. The lower bound is the largest float not above the smaller root and the upper bound the smallest float not below the larger root. A float `g` is at or below the smaller root exactly when `g <= −B/(2A)` and the polynomial at `g` is `>= 0`; both are exact tests on rationals. So: take a first guess for each root, step outward one float at a time until the test holds, then step back inward while the next float still passes.

First guesses, in 80-digit decimals: `s = sqrt(D)`, `q = −(B + s)/2` if `B >= 0` else `−(B − s)/2`, roots `q/A` and `C0/q`. This pair avoids subtracting nearly equal numbers, which the textbook formula does for one of the roots. 0.1's code makes at most four outward steps from the guess and has no inward step; with an 80-digit guess both procedures return the same floats (the saved, live and random lifts agree in every bit). `D = 0`: `↓` and `↑` of the double root. A guess or a bound beyond the floats: the lift is not representable (§4.5).

### 10.6 The t quantile

Why the steps are what they are. With `x = ν/(ν + t²)`, the upper tail of `t` is half the regularized incomplete beta function `I_x(ν/2, ½)`; so `x = betaincinv(ν/2, ½, 2·tail)` and `t = sqrt(ν(1−x)/x)`. `1 − x` is taken from the complementary inverse `betainccinv(½, ν/2, 2·tail)` instead of by subtraction, which would lose every digit when `x` is near 1. The three square roots are taken separately, in that order, and this fixes the last bit. The normal shortcut applies when the t and normal quantiles are the same float: the test bounds their relative gap by a quarter of a float's rounding unit, `2^−53 / 4 = 2^−55`, and needs `ν > 0.5` for `ν − 0.5` to be positive.

`t_q(tail, ν)` (`tq:19-49`): `0` at `tail = 0.5`; `−t_q(1−tail, ν)` above it; `z = −ndtri(tail)`; return `z` if `ν > 0.5` and `½[−log1p(−0.5/ν) + z²/(ν−0.5)] <= 2^−55`; otherwise `sqrt(ν)·sqrt(betainccinv(½, ν/2, 2·tail)) / sqrt(betaincinv(ν/2, ½, 2·tail))`. The beta form is used only when both inverse-beta values exceed the smallest normal float and the result is finite and positive. Further fallbacks for other tails and tiny `ν` (`tq:51-64`) are not reached by any saved call and are not carried by `increment/switchback/numeric.py`: measured against 0.1's function, they begin at a tail below about `1e-154` with 1 degree of freedom and between `1e-200` and `1e-300` with 1.5, and not through `1e-300` with 2 or more. There a paired or fixed-count row refuses and other rows report `numeric_range`, where 0.1 returns a very wide interval. `scipy.stats.t.isf` differs by up to `1.6e-14` relative in the bounds.

Values near overflow: a period total, contrast or moment that is not a finite float refuses (§6); a control level that is not representable only removes the lift (`control_level_unrecorded`, `sb:2390-2402`).

## 11. Result fields

| Column | Meaning |
|---|---|
| `metric`, `control_group`, `treatment_group` | the comparison |
| `role` | `primary`, `guardrail` or `unassigned` |
| `method`, `reference` | the calculation (§3 labels); reference `unit_t_approximation`, `block_t`, `residual_chebyshev`, `residual_cantelli`, `switchback_ratio_delta_t`, `switchback_cuped_jackknife_t`, `window_welch_t` |
| `estimand` | `retained_window_total_difference`, `…conversion_difference`, `…ratio_difference`, or `mean_unit_retained_window_difference` (envelope) |
| `aggregation`, `randomization_law`, `independence_grain` | `sum`, `any` (conversion) or `ratio`; the law and its grain |
| `estimate`, `lb`, `ub`, `open_side` | additive effect and interval (§4.1) |
| `standard_error`, `dof` | §2–§3; `dof` null for the envelope |
| `p_value` | §4.2; column present only as described there |
| `alternative`, `null_abs`, `alpha` | the tested side, the additive null, the row's level (§4.3–4.4) |
| `lift`, `lift_lb`, `lift_ub`, `mean_control`, `relative_unavailable_reason` | §4.5, as fractions |
| `residual_p_value`, `residual_side` | §4.2, §4.6; null on paired t rows |
| `effective_alpha`, `refusal_probability_upper`, `residual_cutoff` | envelope only: `α_eff`, `r`, `c` |
| `mean_slope` | independent order, unadjusted: `float(mean_i G_i)` from float cycle weights; envelope: `float(G)`; fixed count: 1.0 on unadjusted rows and on unavailable several-arm pair rows; otherwise null |
| `n_units`, `n_cycles`, `n_blocks` | roster (kept units under a unit-grain window law), `n_units × C` (pair windows of kept units for a several-arm window pair; `U ×` pair windows when shared), blocks when shared (for a shared several-arm window pair: its pair windows, or `C` when it has no kept unit) |
| `ct_cycles`, `tc_cycles`, `probability_ct` | paired laws: realized order counts and `p` |
| `minimum_cycles_per_unit`, `maximum_cycles_per_unit` | independent order, unadjusted: `C` |
| `periods_per_cycle`, `treated_periods`, `treatment_probability` | fixed count: `K`, `m`, `m/K` (pair values for several arms); window: 1, null, `p` (pair probability for several arms) |
| `assigned_treated_windows`, `assigned_control_windows`, `treated_windows`, `control_windows`, `excluded_units` | window laws: counts for the pair, over all units and over kept units |
| `washout_steps`, `observation_steps`, `carryover_order`, `retained_steps` | the window |
| `forecast_column`, `failure_code`, `failure_context` | the forecast of an adjusted metric; §5 |
| `sampling_available`, `point_available` | whether a test ran; whether a point exists |

### 11.1 Reliability notes (`readouts/_contrast_scope.py:44-104`, `estimation/contrast_results.py:581-610`, `_interpretation.py:414-431`)

In 0.1 a result says in two ways that an interval may be unreliable. Both are read from the finished rows. On 600 random panels of every law, 0.1's analysis emitted no other warning and no other advisory code.

**Advisory `estimation.contrast.approximate_t`.** A row carries it when it has a test (no failure, and a standard error that is not null and not zero) and its reference is one of `block_t`, `unit_t_approximation`, `switchback_ratio_delta_t`, `switchback_cuped_jackknife_t`, `window_welch_t`. An envelope row never does. Here only rows still tested by Student t carry the note `approximate_t` (ratios, forecast-adjusted means, coins, and cycles past 64 periods); a redrawn row carries none. Its context is the row's `reference`. In 0.1 each row lists the advisories of its own control–treatment pair, distinct by code and reference and sorted by reference. For a result as a whole: the distinct (code, reference) pairs over all rows, sorted; on a two-arm design that is the list on every row.

The advisory's wording has one extra sentence for a several-arm design: when the row's independent repeats (`n_blocks` if not null, else `n_cycles`) number fewer than 14, "a few unusual periods can sway it". 14 is the fewest shared blocks any design had in the simulations behind 0.1's statement (`_switchback_small_design.py:5-11`). It is wording inside the same advisory, not a second code.

**Warnings**, under a per-window law only. Take the rows with at least one kept window in each arm (`treated_windows > 0` and `control_windows > 0`); with none, nothing is emitted.

1. `readouts.switchback.few_minority_windows`: among those rows, the first whose smaller arm has the fewest kept windows; if that count is below 40, warn, naming the arm (the treatment if it has strictly fewer windows than the control, else the control) and the count.
2. `readouts.switchback.excluded_units`: the first of those rows with the most `excluded_units`; if that is above 0, warn with the count and the total `n_units + excluded_units`.

In that order. Rows are in result order: metrics as declared, arms by name. Each warning carries its facts beside its wording: `minority_arm`, `retained_windows` and `threshold` (40) for the first; `excluded_units` and `units` (the total) for the second (`readouts/_common.py:187-205`).
