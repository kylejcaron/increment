# The exact conversion test: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when a conversion or retention has too few events for the large-sample comparison, or when the finite-sample test is asked for; and how it plans sizes for rates from their counts. Written to be implemented without reading that code. Proven by `method/recompute.py`, which imports nothing of `increment`; results in the lane's report.

**File keys.** Under `increment/`: `brr` estimation/binomial_rr.py · `fh` estimation/_fixed_horizon.py · `sup` estimation/_binomial_support.py · `rd` estimation/risk_difference.py · `route` estimation/conversion_route.py · `eng` estimation/engine.py · `res` estimation/results.py · `rnd` readouts/_randomized.py · `bp` power/_binomial.py · `pc` power/core.py. Under `docs/`: `lim` limitations.md · `drf` reference/result-fields.md · `pmd` reference/planning-methods.md · `api` api.md. Tests: `tbr` tests/estimation/test_binomial_rr.py · `tbg` tests/estimation/test_binomial_grid_calibration.py · `tba` tests/estimation/test_binomial_abs_sidecar.py · `tcc` tests/estimation/test_conversion_composite.py · `tcr` tests/estimation/test_conversion_route_calibration.py · `tbp` tests/power/test_binomial_planning.py · `tcp` tests/power/test_conversion_route_planning.py. "Plain §x" is `docs/development/methods/plain.md`, "planning §x" `docs/development/methods/planning.md`.

**Where the line is drawn.** In scope: everything computed from the four counts of one control and one treatment arm; the p-value a family reads from a large-sample row's counts; the second cut of a selected row; enumerated power, size and smallest effect of a rate. Elsewhere: reading data, the count rule, levels, selection (plain); the baseline, the plan's level, the closed form (planning); segments, days, encouragement, observational, posteriors, sequential tests, the store. Their saved rows in this unit's calls were still checked from the counts each row carries.

**Notation.** `x_c` of `n_c` control units and `x_t` of `n_t` treatment units converted; `q` and `p` are the true rates, `R = p/q`, lift `R - 1`. `K = n_c·X_t - n_t·X_c`, observed `k`. `eps = 2^-52`. `α` is the level the row is tested at, `u` the level of one tail: `α/2` two-sided, `α` one-sided. `beta` is the nuisance budget. `z(p)` is the upper Normal quantile, except in §2.6. `up` and `down` move one float. "Float order" means the operations are done in float64 in the order written; the last digits depend on it. "Ran" means a saved call shows it on today's package.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| A row with a set and no point fills "`set_lower`, `set_upper`, ... from `binomial_set` only" (`drf:1175`) | `lb` and `ub` are filled from the set too, while `lift` is null | ran: `docs.result_fields.missing_point`, `lb = 1.6156` |
| `minimum_detectable_effect` on a design the test refuses raises `power.binomial_tail_level_unrepresentable` (`lim:773-774`, `pmd:272-275`) | Only under `finite_sample`. Under `auto` it is `power.minimum_detectable_effect.numerical_resolution`, "the evaluation budgets leave the far end's enclosure unresolved" | ran: `plan.refusal.tail_level`, `float_margin:auto:mde` and `solver_floor:auto` |
| "the solver floor refuses every size" (`pmd:286`) | Under `auto` a size comes back: the first at which the counts are dense, 1,019,622 per arm at `α = 3.1e-8` | ran: `plan.refusal.tail_level`, `solver_floor:auto` |
| "Finite-sample metric-type and CUPED refusals raise `InvalidRequestError`" (`api:2033`) | Written in a definitions file they raise `DefinitionError`, with the same code | ran: `directed.definition_file_option` |
| A stored set refuses a null "exactly where a fresh inversion of these counts at this null and level is" (docstring, `res:447-450`) | It checks the float margin only: it answers for arms above 1e9 (0.155 at 2e9) and for a null of NaN | ran: `set.null_p_value.edges` |

**Behaviour that looks like a defect** (reproduced, not fixed; all ran on today's package):

1. **The planned size depends on where its search starts** (§2.12). At treatment share 0.8 (`plan.design.allocation`) today says 223 per arm; 218 and 221 reach the target too, 224 and 227 do not. Of 59 random small plans, 7 change size when the search starts at the closed form's size.
2. **An `auto` size whose level the exact test refuses jumps to where counts turn dense**, with power 1.0 and nothing said: 688,692 and 1,019,622 per arm, and 1.08e12 (`plan.option.alpha`, `plan.refusal.tail_level`).
3. An exact row cannot be cut again by hand: `reintervalize` and `reissue` refuse with `estimation.winsor.reinversion_required`, a code of another feature, though the family does exactly that (`state.row.retested`).
4. A two-sided large-sample row reintervalized to one side keeps its two-sided `dense_level`; saved, it cannot be read back (`directed.delta_row_on_another_side`).
5. An arm above 2^53 on the exact route ends the run with an uncoded `ValidationError`: the refusal's own context cannot be stored (`counts.beyond_2_53`). At 2e9 the same request gives a failed cell.
6. `null_p_value(nan)` returns 2.0000019e-06, the answer for a null of -1 (`set.null_p_value.edges`).
7. A row copied to a null of -1 refuses its p-value and still says `stat_sig = True` (`state.row.retested`).
8. A selected exact row's p-value changes with the reissue (§3.4): selected at 4.949e-06, it reports 2.058e-06.
9. Edited evidence is accepted: a recorded exact p-value raised to 0.5, another reading level (`state.row.edited_payload`).
10. A large-sample family row copied to one side keeps the recorded two-sided exact p-value: 4.949e-06 for both (`state.row.retested`, `composite_escalated.alternative=greater`).
11. Copying a family row to another null joins its notes with `; ` where the first reading used ` | ` (`directed.retest_notes`).

Not defects, but surprising: swapping the arms changes the two-sided p-value of no effect (0.104 for 12/200 against 25/200, 0.159 the other way), because only the control rate is unknown under the null and its interval comes from the control arm; and the approximate additive interval can exclude zero where the exact p-value does not reject (0/50 against 5/50, p = 0.299).

## 1. The data

Four whole numbers per row: `x_c, n_c, x_t, n_t`. Everything else about the units is irrelevant here.

| Way in | Where the counts come from |
|---|---|
| dataframe, definitions, unit-day artifact, panel | the ones among the units the metric keeps (plain §1) |
| moment rows | `successes` and `n`, checked against the float sums within rounding (plain §3.3); a row without `successes` refuses with `estimation.binomial.exact_counts_required` |
| `moments_from_summaries` | `n` and `successes` as whole numbers, `0 <= x <= n`; a bool, a float or a fraction refuses with `moments.summaries.invalid` |

All ways give the same row bit for bit, except that sources that sum in SQL differ in the last digits of `abs_diff` and `abs_se`. The independence assumed is that of units; clusters are refused.

## 2. The test

This is today's test, kept as the record of what the saved numbers come from. `incr` does not use it any more: its own is in §17.

### 2.1 What it is

Two independent binomial counts. The null `R = r` leaves `q` unknown, so the tail of `K` is maximised over `q` in an interval that holds the true `q` with probability `1 - beta`, and `beta` is added to the result (Berger and Boos 1994):

- `p₊(r) = min(1, beta + sup_{q in [a,b]} P(K >= k; q, min(rq, 1)))`, small when treatment is better than `r`;
- `p₋(r) = min(1, beta + sup_{q in [a, min(b, 1/r)]} P(K <= k; q, rq))`, small when it is worse.

`p₊` never falls and `p₋` never rises with `r`. The order `K` does not depend on `r`: it is the difference of the two rates, unscaled, in whole numbers (`brr:12-52`). Two-sided: `p = min(1, 2·min(p₊, p₋))`. The confidence set is every `r` with `p₊(r) >= u` and `p₋(r) >= u`; a one-sided set uses one of the two at `u = α` and runs to the natural end of the other (`R = 0`, or no upper end).

`beta = min(1e-6, α/32)`, fixed by the level alone (`brr:196-201`).

**Every number is an upper bound, and the digits are those of the search.** The supremum is found by a search that stops early, and the ends of the set by a second search that stops at a log width between `2^-40` and `2^-11`. An end can lie up to 0.05% outside the ideal one, so **another search gives other digits**: to match today, follow §2.4 to §2.7 step by step. Done so, every saved set reproduces to the last bit.

### 2.2 The interval for the control rate (`brr:277-352`)

Clopper-Pearson at `1 - beta`, with `h = beta/2`:

| | `x_c = 0` | `x_c = n_c` | else |
|---|---|---|---|
| `a` | 0 | as else; `h` when `n_c = 1` | `down(Beta(x_c, n_c - x_c + 1).ppf(h))` |
| `b` | as else; `up1(1 - h)` when `n_c = 1` | 1 | `up(Beta(x_c + 1, n_c - x_c).isf(h))` |

`up` and `down` move the value away from the interval by 1e-6 of the smaller of it and its complement, then by one float (`up1` is that one float): for `v < 1/2`, `v·(1 ± 1e-6)`; else `1 - (1 - v)·(1 ∓ 1e-6)`; kept in `[0, 1]`. Where a Beta quantile is needed, `beta < 1e-9` refuses, which is `α < 3.2e-8`.

### 2.3 The joint tail (`brr:355-571`, `sup:1-167`)

`P(K >= k; q, p) = Σ_i Bin(i; n_c, q)·P(X_t > c_i)`, `c_i = ceil((k + n_t·i)/n_c) - 1`; `P(K <= k) = Σ_i Bin(i; n_c, q)·P(X_t <= c_i)`, `c_i = floor((k + n_t·i)/n_c)`, both by whole-number division (64 bits are enough up to 1e9 units per arm).

**Which `i`** (`brr:369-391`). All of `0..n_c` up to 256 units. Above, those the Chernoff bound cannot drop: at the low end every `m` with `n·D(m/n || a) >= -ln(5e-13)` is dropped, at the high end the same against `b`, `D(x || q) = x ln(x/q) + (1-x) ln((1-x)/(1-q))`. One window serves every `q` of the search. Each end that was cut adds `5e-13` to the tail: `omitted`. The bound is rounded so that it never claims too much (§12.2); the window is found by bisection on `m`.

**The value**, in float order: `min(1, (dot + omitted) + margin)`, `dot` the dot product of the two vectors, `margin = (A(n_c) + A(n_t) + terms)·eps`, `A(n) = max(2048, n)` (`brr:252-263`). `margin` covers the errors of SciPy's binomial routines and of the sum. The most a value can lie above the true tail is `noise = omitted + 2·margin`.

### 2.4 The supremum (`brr:658-750`)

Best-first bisection of `[a, b]`. `F(q)` is the value of §2.3 on the null line; for "plus" its rate is `p(q) = min(rq, 1)` (0 at `r = 0`), for "minus" `rq`. For a piece `[s, e]`:

- **corner** bound: for plus the tail at `(q = s, p = p(e))`, for minus at `(q = e, p = p(s))`: a tail is monotone in each rate;
- **curve** bound: `max(F(s), F(e)) + I·(e - s)²/4`, `I` the larger of `n_c/(q(1-q)) + n_t·r/(q(1-rq))` at the two ends, because `|F''| <= 2I`;
- the piece's bound is the smallest of 1, the corner and the curve; the corner alone when `I` is infinite (`q` at 0 or 1, or `rq >= 1`).

Loop. `upper = min(1, max(largest bound, best F seen))`; `low = max(0, best - noise)`. Stop, in this order of tests, when

1. `upper - low <= 2^-14 · max(beta + low, u) + noise`; or
2. `beta + low >= ceiling`, if a ceiling is given; or
3. for a probe of the set's end only: `beta + upper < u` or `beta + low >= u`, since the side is then known; or
4. 2,048 splits have run, or the midpoint equals an end. The bound is valid but looser, and the search counts as **open**.

Otherwise split the piece with the largest bound (a tie goes to the smaller `s`) at `(s + e)/2`. `p₊` or `p₋` is `min(1, beta + upper)`.

The order of splits does not depend on `u`, the ceiling or the kind of question. **Only the stopping step does.** §11.2 uses this.

### 2.5 The p-value at the null (`brr:853-1035`)

`r = 1 + null_lift`. One-sided: the one test, with rules 1 and 4. Two-sided: first the side the counts favour (plus when `x_t·n_c >= r·x_c·n_t`), then the other with the first's p as its ceiling (rule 2), because only the smaller is reported. The side of a two-sided rejection is that of the smaller p, the first on a tie.

`p₋(r)` with `min(b, 1/r) < a` is `beta` exactly, with nothing summed: control alone rules `r` out ("structural", `brr:830-850`).

**When the level cannot be resolved** (`brr:266-274`, `brr:853-877`): if `u - beta <= (A(n_c) + A(n_t) + 1)·eps`, no sum can fall below `u`, and the call refuses unless the null is structurally rejected. At 1e8 units per arm that is a two-sided `α` below about 9.5e-8, at 1e9 below 9.5e-7.

A p-value is read at the level it will be compared with. The same counts at another `u` or `beta` can give another p in the fifth digit.

### 2.6 The search for an end (`brr:1041-1326`)

`f(r)` is `p₊` for the lower end, `p₋` for the upper, each from a probe with rule 3. A probe's **score** is `z(p) - z(u)`, `z = ndtri`, `p` kept in `[1e-300, 1 - 2^-53]`. The scores place the next probe, so the digits of a settled p matter, not only its side.

- Tolerance `τ`: `s·2^-7` kept within `[2^-40, 2^-11]`, `s = √((n_c-x_c+½)/((n_c+1)(x_c+½)) + (n_t-x_t+½)/((n_t+1)(x_t+½)))`.
- Start `r₀ = (n_c·x_t)/(n_t·x_c)`, 1 when either count is 0.
- Farthest point: `1e12` for the lower end; `min(2/a, largest float)` for the upper.

Steps.

1. Lower: if `f(0) >= u` the end is 0. Upper: with `a = 0` there is no upper end and nothing is searched; if `f(farthest) >= u` refuse (possible only when `1/a` overflows); if `f(0) < u` the end is 0.
2. Bracket: if `r₀` is above the crossing, halve until a point is below (giving up at `r₀·2^-40`: the end is then reported as 0, with a note); else double, never past the farthest point.
3. Narrow. `w = log1p((hi - lo)/lo)`; budget `max(0, ⌈log2(w/τ)⌉) + 2` probes. While `w > τ`, with `j` probes of the budget left (this one included) and `A = ln lo`, `B = ln hi`, `m = ½(A + B)`:
   - `x = A + (B - A)·s_lo/(s_lo - s_hi)`, or `m` when the scores are equal;
   - keep `x` in `[A + ½τ, B - ½τ]`, then in `m ± max(½·g·2^j - ½(B - A), 0)` with `g = τ - 2^-48·(1 + max(|A|, |B|))`; probe `exp(x)`. When that is not strictly inside, probe `√lo·√hi`.
   - After the budget, bisect with `√lo·√hi` until `w <= τ`. A bracket that touches 0 is not narrowed.
4. **The null is never left on the wrong side.** If it lies in `[lo, hi]`: probe it when strictly inside, then bisect, at most 60 times, while the end equals it.
5. The end is the bracket's outer side: `lo` for the lower end, `hi` for the upper.

Two-sided: the lower end first, then the upper, then the p-value.

### 2.7 From the ratio to the lift (`brr:1591-1622`)

A lower end of 0 gives a lift of exactly -1; any other end gives `end - 1` moved one float outward. The point is `(n_c·x_t)/(n_t·x_c) - 1`, exactly -1 when `x_t = 0`, none when `x_c = 0`.

### 2.8 The additive difference of an exact row (`rd:1-186`, `fh:180-192`, `eng:2591-2606`)

The difference `D = x_t/n_t - x_c/n_c` is rounded once from the exact fraction. `abs_se` is the plain (Wald) one, `√(var_t/n_t + var_c/n_c)` with `n - 1`, null when an arm has one unit or it is 0; nothing else uses it. The interval and the test of an absolute margin are the **score** test of Miettinen and Nurminen (1985): approximate, unlike §2.1.

`z(δ) = (D - δ)/√V`, `V = (p̃_t(1-p̃_t)/n_t + p̃_c(1-p̃_c)/n_c)·N/(N-1)`, `N = n_c + n_t`, with `(p̃_c, p̃_t)` the rates of greatest likelihood under `p̃_t - p̃_c = δ`. `z = 0` when `D = δ`; `±∞` when `V` is not positive or `|δ| > 1`. P-value: `Φ(-z)` for greater, `Φ(z)` for less, `min(1, 2Φ(-|z|))` two-sided. Interval: the two `δ` with `|z(δ)| = Z(α_eff/2)`, where `α_eff = α` two-sided and `2α` one-sided, so a one-sided row shows both ends here; each is found by Brent's method on `atan z(δ) ∓ atan(crit)` between `D` and -1 or 1 (absolute tolerance `2^-60`; `D` itself when it is already the wall).

**The restricted rates** (`rd:32-118`). `p̃_c` lies in `[max(0, -δ), min(1, 1-δ)]` and the likelihood is concave in it. With slope `x_t/(p+δ) - (n_t-x_t)/(1-p-δ) + x_c/p - (n_c-x_c)/(1-p)` (a zero count gives 0, a zero rate infinity): the low wall if the slope there is not positive, the high wall if it is not negative there, else its root. Start from the published cubic's trigonometric root and polish by at most 64 Newton steps kept inside a shrinking bracket, until a step is below one float of `p`.

### 2.9 What a plan decides (`pc:2873-2899`, `pc:3150-3220`, `bp:216-250`, `bp:1447-1534`)

Planning's §3.3 says which rate plans are decided from counts and when the closed form replaces the sum below. Everything here is for the rest.

The plan's test at whole analysed sizes `(n_c, n_t)` rejects or not at each pair `(x_c, x_t)`: under `auto` a pair whose four counts are at least `M = max(412, ⌈145·z(u)⁴⌉)` is **routed** to the delta method (plain §4.1, rebuilt from the counts), every other pair to the exact test; `finite_sample` routes none. `u` is the plan's one tail (planning §4.1), `beta = min(1e-6, α/32)` from the plan's own level `α`. An exact pair rejects upward when `p₊(r) < u` and downward when `p₋(r) < u`, each by §2.4 with rule 3; a delta pair rejects when its interval lies strictly beyond the null. The composite p-value of §3.3 is **not** used: a secondary is planned by the test of its count pair at `q/m` (`pmd:95-98` says so).

**Which control counts the exact test answers.** `decided_from = 0` normally. When an arm exceeds 1e9 or `beta < 1e-9` (with `n_c > 1`): none. When `u - beta <= (A(n_c) + A(n_t) + 1)·eps` (§2.5): from the smallest `x_c` at which control alone rejects the null (§2.5, "structural"; found by bisection, only for two-sided and `less`), else none. This last case never decides a plan: a null rate above 1 is refused first (`power.bounded_metric.rate_above_one`), so `1/r >= p_c`, and the control window always holds counts below `decided_from`. Its code need not be written.

### 2.10 Power by summing over counts (`bp:1405-1445`, `bp:1599-1690`, `bp:2089-2310`)

At true rates `(p_c, p_t)`, `p_t = min(1, exp(ln p_c + θ))`:

1. **Windows.** Per arm the counts from `ppf(5e-13)` to `isf(5e-13)`; one count when the rate is 0 or 1. `omitted` is the mass outside, `up((below + above)·G(e, ulp/2))`, `e = A(n)·eps` the error of a binomial routine, `G(e₁, e₂, ...) = up(1/Π(1 - e_i))` computed in fractions.
2. **Undecidable plans.** If the exact test does not answer every control count, let `off` be the mass of pairs that are not routed and lie below `decided_from`. `off > 5e-7` refuses (§7.2); a size search instead treats the size as unknown (lower 0, upper 1). `finite_sample` refuses before any sum when `decided_from` is above its control window's first count.
3. **Cells.** The control window times the treatment windows of this solve (overlapping or touching ones merged) may not exceed 10,000,000.
4. **Budget.** At most 100,000 routed pairs, and 150,000 exact one-sided decisions (two per pair when two-sided). Beyond that the heaviest are taken: the weight is cut at `10^(k/32)`, `k` the smallest whole number whose kept pairs fit. Exact pairs are skipped altogether when the mass that is not routed is at most 5e-7.
5. **Sums**, in float order: `P₁ = w_c·R₊·w_t`, `P₂ = w_c·(R₋ and not R₊)·w_t`; `power = P₁ + P₂`. With `g = G(e_c, e_t, γ(rows), γ(columns), ulp/2)`, `γ(k) = k·2^-53/(1 - k·2^-53)`: `lower = max(0, down(power/g))`, `upper = min(1, up(up(up(power·g) + up(lost·g)) + omitted))`, `lost` the mass of undecided pairs.
6. **What is stated.** `error = up(max(power - lower, upper - power))`. At most 1e-6: `power`, basis `exact`. Else `lower`, basis `lower_bound`.

**A pair's decision need not be found by its own search.** `P(K >= k)` rises and falls with the treatment count, so a pair decided with room to spare (its bound clear of `u` by `2^-14·u + 4·noise`) decides every pair beyond it in the same control row, and only the few pairs in the narrow band between are searched one by one. The proof does this; every saved power, 120 per arm to 15,597, comes out bit-equal. Today searches each pair, after settling those its first bound decides (`bp:1184-1320`).

### 2.11 The smallest effect (`pc:3224-3735`)

**This is today's search; the core has another.** Where the closed form plans the counts, its answer stands, as here. Elsewhere the core starts beside that answer and halves between a lift without the power and one with it, until they are within `1e-10·(1 + |lift|)`; the upper one is the answer. There are no bounds, no budget and no `numerical_resolution`. Today's search refused where the pairs left undecided moved the power by about 1e-7 between neighbouring lifts, such as at 12,600 per arm and a rate of 6%, though the power at those sizes is given. Where both answer, all saved lifts agree within 6e-8. The core's lift can be the later of two that lie so close: it is one with the power, beside one without. The rest of this section, and `pairs.most` in §14, describe today.

Effects `m` are measured from the null as in planning §2.3, with its nearest and farthest effects. When every effect from the null to the closed form's answer is planned by the closed form, that answer stands.

`search(lo, hi)` looks for the first effect whose **lower** end reaches the target, the half nearer the null first:

1. If `lo` reaches it: `lo`.
2. `top` = upper bound on the stated power over `[lo, hi]` (below). `top < target`: nothing here.
3. Both ends **straddle** (unresolved, `lower < target <= upper`): pass over, remember the first such band.
4. Narrow enough, `|hi - lo| <= (1e-8 + 1e-8|hi|)/4` or neighbouring floats: `hi` if it reaches; else, if an end straddles, pass over; else remember the band as unresolved.
5. Else split at `m = expm1((ln(1 + c·lo) + ln(1 + c·hi))/2)/c`, `c` the scale of planning §2.3, and search the left half, then the right. A later answer more than `1e-8 + 1e-8|m|` past an unresolved band is not accepted.

At most 512 evaluations and bounds together. **The bound** is the smaller of two, each raised for the rounding of the sums:
- *closure*: for each control count, from the pairs this search has decided (undecided ones may reject), the first treatment count `t` that may reject upward and the last `s` that may reject downward; then `Σ w_c·min(1, P(X >= t; p_hi) + P(X <= s; p_lo) + edge)`;
- *curve*: `max(upper(lo), upper(hi)) + C·(p_hi - p_lo)²/8`, `C = min(2n(n-1), 2n/min(p(1-p)))` over both ends, used when that term is below 1. The second derivative of any rejection probability in one rate is at most `C`.

Where part of the interval is planned by the closed form, its largest power there joins the closure bound.

Outcomes, in order: an answer; a band left unresolved, the far end straddling, or a band passed over: `numerical_resolution`; else `unattainable`. The null effect itself reaching the target: `at_or_below_null_power`.

Under partial uptake a shifted null divided by the uptake can pass every float (planning §2.3). For `less` the search then starts at the first effect that can be written, once the bound shows that the band before it cannot reach the target; else `numerical_resolution` (ran: `directed.plan_partial_uptake`, `null_past_the_floats`).

### 2.12 The sample size (`pc:3899-4295`)

Power is not monotone in `n`, so **the path decides the answer**: the size is the upper of two neighbouring sizes of which only the upper reaches the target, not the smallest that does. At share 0.8 of treatment (saved in `plan.design.allocation`) today answers 223; the same search started from the closed form's size answers 228.

1. **Start** `S`: the closed form's size (planning §2.2) with plug-in odds at the two rates and the Normal distance at the target.
2. **Ceiling.** Under `auto`, from `S` upward by doubling and then bisecting, the first size at which the counts are dense (planning §3.3). If there is one below arms of 2^50, the ceiling is that of 2^50. Else the largest size whose arms stay within 1e9 and whose exact test is not dominated (§2.5); and when its cells at either rate exceed 10,000,000, the size bisection finds for that limit less its 1/128. A plan the exact test does not answer even at the least size refuses.
3. **Proposal**, unless `S` is dense: run step 4 with the exact tail replaced by the Normal one, `Φ(∓(d ∓ h/2 - (p - q))/√(p(1-p)/n_t + q(1-q)/n_c))`, `d` the observed difference of the rates and `h = gcd(n_c, n_t)/(n_c·n_t)` its step (exact where a rate is 0 or 1), comparing `power` instead of `lower`. Its answer is the new start, and the slope of its last bracket is kept.
4. **Bracket.** `reached(n)`: `lower >= target`. All steps use the line of `ndtri(power)` in `√n`: through the two last sizes; with one size, by the kept slope, else through `-z(u)` at 0. Call its crossing `g`.
   - No size reached yet, stride number `s = 1, 2, ...`: next `min(ceiling, max(n + 2^max(0, s-2), ⌊min(g, 4n + 4)⌋))`; at the ceiling refuse.
   - Only reached sizes: first `n - 1`; then `max(floor, min(n - 2^max(0, s-2), max(⌊g⌋, ⌊n/4⌋)))`.
   - Both: `round(g)` kept strictly inside, or the middle after two stalls (the bracket shrank by less than half; a step next to an end is forgiven every other time).
   - Stop when the two ends are neighbours, or the reached one is the least size.

Then the row's own power and smallest effect are those of `achieved_power` at that size.

## 3. The metric kinds

### 3.1 Conversion and retention

The same: `x` ones among `n` units. A retention is a conversion over the units whose band has closed (unit `days`). All else depends on the four counts and the request only.

### 3.2 Which rows come here (`eng:2528-2562`, `eng:3546-3602`)

Plain §3.3 holds the count rule. The tail it reads is `α_eff/2` of the row's own level: `α/2` two-sided, `α` one-sided. Eligible are conversions and retentions without covariate adjustment, clusters, sequential inference or a ratio's denominator. A prior leaves an `auto` row's routing alone and adds a posterior (unit `bayes`). An encouragement's uptake is dropped first.

### 3.3 A delta row read by a family (`res:4237-4297`, `route:266-323`, `eng:3650-3669`)

A secondary's p-value is compared at levels far below `α`, where the delta method is not valid. Let `U` be the row's `dense_level` (plain §3.3), `p_d` its delta p-value:

`p = p_d` when `p_d >= U`; else `min(p_e, U)`, `p_e` the exact p-value of §2.5 at the row's own null, level `α`, tail `u` and `beta`.

`p_e` is not computed, and `p = U`, when `U <= beta` or the exact route refuses (its code is kept as `exact_unavailable`). `delta_evidence` keeps `composite = true`, `p_e` as `escalated_p_value` (null when `p_d >= U`), and the null and level it was read at. Applied to decision rows of secondaries, to segments selected together, and by `select_exploratory_family`; never to a primary, a guardrail or a sensitivity row. The interval does not change. Reading the row at another null computes `p_e` again at the kept level (`res:1242-1280`, `res:3031-3040`).

### 3.4 A selected row cut again (`rnd:374-568`, `res:4348-4505`)

At the family's level `f` (plain §4.4) the counts choose the test again, at tail `f/2` two-sided or `f` one-sided (`route:107-112`): a delta row can turn exact.

- Two-sided exact row: §2 at `f`.
- One-sided exact row: cut at `down(f/2)`, then its shown end again at `f`. Kept from the first: `alpha = f`, `level = 1 - f`, and the additive interval at `f` central. From the second: the open end's bound, `decision_alpha = f`, `beta(f)`, the note. So the decision spends all of `f` on its side.
- Its **p-value is read again at `f`** and so changes, by up to 60% at the smallest p-values, where `beta` dominates: selected at 4.949e-06, the row reports 2.058e-06. A delta row keeps its p-value.

## 4. From estimate to row

### 4.1 The row

| Number | Value |
|---|---|
| shown level | `α_eff = α` two-sided, `2α` one-sided; `level = fsum(1, -α_eff)` |
| lift, interval | §2.7; **a one-sided row is open**: `greater` has no upper end, `less` starts at -1. The plain row shows both ends |
| additive | §2.8 at `α_eff`, central for every side |
| arm values | `x/n`, `n` |
| scale, reference | `linear`, `binomial`; additive reference `score` |

### 4.2 The decision (`res:2670-2718`, `res:2930-3041`)

`stat_sig` is `p < decision_alpha`, **strict**, `decision_alpha = α`; the plain row compares its interval. The interval's end and the p-value agree because the null is probed (§2.6 step 4). Rejection side: §2.5. A shifted relative null is `r = 1 + null_lift`. An **absolute margin** is decided by §2.8 alone: the interval of the difference against `null_abs`, the p-value of the score test; the exact lift is shown beside it.

### 4.3 Levels and families

Plain §4.3 and §4.4 with the p-values of §2.5 and §3.3. An exact row of a family is a member with its own p-value. A cell the exact test refuses ends the whole call (`family.evidence.incomplete`; ran: `directed.family_with_a_refused_row`); a primary or guardrail in that state is a failed cell and the rest stand.

`select_exploratory_family(rows, q)` does the same afterwards over finished rows: it reads `α` as `decision_alpha` (exact) or the row's level (delta), refuses rows already in a family and two rows of one metric and arm, and cuts selected rows again from their counts by §3.4, one-sided ones too (ran: `directed.exploratory_geometry`).

## 5. State between calls

Nothing is registered. What is saved:

- **The set** (`res:323-430`), as JSON: `lower`, `upper` (null: no end), `alpha`, `level`, `decision_alpha`, `geometry` (`central`, `lower_bound`, `upper_bound`), `method = "binomial_bb_difference_v3"`, `numerical_qualification`, the four counts, `nuisance_beta`. Its p-value is **computed again from the counts whenever it is asked for**, never stored: a change of the search changes the p-value of every saved row, so the method name must change with it.
- **The delta evidence** (`res:480-566`): counts, `dense_level`, `composite`, `escalated_p_value`, `exact_unavailable`, `reading_null_lift`, `reading_alpha`.
- Moment rows carry `successes` (plain §5.1). A second cut from them gives the frame's row, bit for bit.

Read back, in this order: the method name; each field's type and range; `|level - fsum(1, -alpha)| <= 1e-15`; `decision_alpha` is `alpha`, or for a one-sided set also `alpha/2`; `nuisance_beta = min(1e-6, decision_alpha/32)` exactly; `lower <= upper`; `x <= n`; no upper end when `x_c = 0`. On the row: geometry matches the side, a point exists when `x_c > 0`, equals §2.7's within 1e-9, and carries the set's four numbers. Delta evidence: `x <= n`; at most one of `escalated_p_value` and `exact_unavailable`, and only when composite; a composite one has its null and level; `dense_level` is the rule's within 1e-12 relative (`route:267-285`). **Not checked:** the end points (read) and the recorded exact p-value (ran) against the counts.

## 6. Unavailable results

| Case | What is missing | Recorded |
|---|---|---|
| `x_c = 0` | the point, the upper end; `lift` is null. The set, `stat_sig` and p-value stand | no reason on the row; `point_available = false` |
| one unit in an arm, or no spread in either | `abs_se` | nothing; interval and test do not use it |
| arm above 1e9 on the exact route | the whole row | `failure_code = estimation.binomial.finite_sample_arm_ceiling_exceeded` |
| level below the solver's floor, or dominated by the float margin (§2.2, §2.5) | the whole row | `estimation.binomial.tail_unrepresentable` |
| counts that contradict the moments | the whole row | `estimation.binomial.inconsistent_bernoulli_variance`, `...reconstructed_counts_not_binary` (plain §3.3) |
| no unit of an arm has a value | the whole row | `readout.cell.missing_metric_observations` |
| a composite whose exact reading refused | `escalated_p_value`; the p-value is `U` | `exact_unavailable`, note |
| plan: no smallest effect | `mde_relative` | `at_or_below_null_power`, `unattainable`, `numerical_resolution`, `unrepresentable` (§2.11) |
| plan in closed form | `power_lower`, `power_upper` | `power_basis = asymptotic` |

A failed row warns `readouts.run.cell_refused`; a failed sensitivity row is dropped without a word (`eng:2695-2709`).

## 7. Refusals

Kind: **V** protects validity, **H** is input hygiene. All rows were run unless they say "read". A failed cell is a row with a `failure_code`, not an error; everything else raises. `invalid` stands for `InvalidRequestError`. What plain §7 and planning §7 already list is not repeated.

### 7.1 Analysis

| Condition | Kind | Today | Ran by |
|---|---|---|---|
| exact route and an arm above 1,000,000,000 (`brr:1336`, `brr:1458`) | out of range, V (whole-number thresholds need 63 bits; also cost) | failed cell `estimation.binomial.finite_sample_arm_ceiling_exceeded` | `counts.arm_ceiling` |
| the same with an arm above 2^53 | defect 5 | uncoded pydantic `ValidationError`, the run ends | `counts.beyond_2_53` |
| `α < 3.2e-8` (`beta < 1e-9`), unless the control arm has one unit (`brr:294`) | out of range, V | failed cell `estimation.binomial.tail_unrepresentable`, context `beta, x, n` | `level.alpha.solver_floor_below`, `level.alpha.tiny_1e-12` |
| `u - beta <= (A(n_c)+A(n_t)+1)·eps` and the null is not structurally rejected (`brr:266-274`) | out of range, V | the same code, context `alpha, margin, n_c, n_t` | `counts.float_margin` |
| a rate so small that SciPy's pmf overflows (`brr:393-405`) | out of range, V | the same code, context `primitive` | read: with arms up to 1e9 no level and null reaches such a rate |
| the upper end's farthest point is not rejected (`1/a` past the largest float) | out of range, V | the same code, context `r` | read, for the same reason |
| counts not whole, `n < 1`, `x > n` in the test itself | bad data, H | failed cell `estimation.binomial.invalid_counts` | read: moments are checked first (plain §3.3) |
| `finite_sample` with a covariate-adjusted method | unsupported, V | `invalid`, `conversion_inference.finite_sample.cuped`, at declaration (`DefinitionError` from a definitions file) | `refusal.declaration.cuped`, `directed.definition_file_option` |
| `finite_sample` on a mean, ratio or quantile | wrong argument, V | `conversion_inference.finite_sample.metric_type`, at declaration (`DefinitionError` from a definitions file); at `run` for a method given there | `refusal.declaration.metric_type`, `directed.definition_file_option` |
| `finite_sample` with clusters, then with a prior | unsupported, V | `estimation.binomial.finite_sample_unavailable`, at `run` | `refusal.unsupported.cluster`, `.prior` |
| `finite_sample` with sequential inference | unsupported, V | `CapabilityError`, `sequential.route.unsupported`, at binding | `refusal.unsupported.sequential` |
| a `conversion_inference` other than its two words | wrong argument, H | `model.field.literal` | `refusal.types` |
| one-sided and `alpha >= 1/2` | out of range, V | `decision.arm_decision.one_sided_alpha` | `level.alternative.directional_alpha` |
| the same on the low-level call; an informative prior or sequential spec there (`eng:2611-2662`) | | `estimation.binomial.alpha_doubling_unrepresentable`, `.prior_unsupported`, `.fixed_horizon_required` | read: the caller has refused or rerouted all three before |
| **Asked of a set or row** | | | |
| `null_p_value` below `-1` | wrong argument, H | `BinomialDataError`, `estimation.binomial.tail_unrepresentable`, context `r` | `set.null_p_value.edges` |
| `null_p_value` at a null the float margin leaves open, for a set that was cut at a structural one (`brr:853-877`) | out of range, V | the same, context `alpha, margin, n_c, n_t` | `directed.null_past_the_float_margin` |
| an unknown alternative | wrong argument, H | `estimation.binomial.unknown_alternative` | `set.null_p_value.edges` |
| p-value of a row whose null is `-1` or below | wrong argument, H | `estimation.results.lift.p_value_null_lift_not_representable_dof` | `state.row.retested` |
| `require_lift()` when `x_c = 0` | | `estimation.results.lift.binomial_lift_availability` | `docs.result_fields.missing_point` |
| `reintervalize` or `reissue` of an exact row (`res:2088-2091`) | defect 3 | `estimation.winsor.reinversion_required` | `state.row.retested` |
| the same above the row's own allocation | wrong argument, V | `CodedError`, `results.operation.alpha_above_allocation` (first) | `state.row.retested` |
| `reintervalize` of a composite row on another side | unsupported, V | `results.operation.unsupported` | `state.row.retested` |
| a saved set or row that breaks a rule of §5 | bad data, V | `estimation.results.binomial.{obsolete_construction, decision_metadata, interval_inverted, counts_out_of_range}`, `estimation.results.delta.{counts_out_of_range, dense_level}`, `estimation.results.lift.{binomial_lift_availability, absolute_reference_mismatch, reference_df_required_for_t}` | `set.construction`, `state.row.edited_payload` |
| `select_exploratory_family` over rows already in a family, or twice one metric and arm | wrong argument, V | `estimation.family.exploratory_pre_corrected`; `CapabilityError`, `family.evidence.incomplete` | `combo.family.exploratory_selection` |

**Two faults** (`brr:1446-1470`; ran: `directed.two_exact_faults`): counts; null below 0; arm ceiling; unknown side; float margin; solver floor. A too-large arm is named before a too-small level. When a level is both dominated and below the floor, a two-sided or `less` test names the floor, because the margin's exception needs the control interval first; `greater` names the margin. Clusters are named before a prior, a prior before sequential inference (`route:136-158`).

### 7.2 Planning

| Condition | Kind | Today | Ran by |
|---|---|---|---|
| power, or effect under `finite_sample`, with an arm above 1e9 on the exact route | out of range, V | `power.binomial_arm_ceiling_exceeded` | `plan.refusal.arm_ceiling` |
| the same for a level the exact test does not answer (§2.10 step 2) | out of range, V | `power.binomial_tail_level_unrepresentable`, context `cause` (`solver_floor` or `float_margin`), `scope`, `decided_from` | `plan.refusal.tail_level` |
| a size, when even the smallest design has such an arm or level | out of range, V | `power.binomial_arm_ceiling_below_smallest_design`; the tail code with `scope = smallest` | both |
| more than 10,000,000 cells (§2.10 step 3) | out of range, cost | `power.binomial_replay_bound_exceeded`, context `cells`, `p_c`, `p_t` | `plan.refusal.replay_bound` |
| a size search that reaches the cell ceiling | cost | the same code with `power`, `power_reached` | `directed.plan_size_stops_at_cells` |
| a size search that reaches the arm ceiling or the size where the margin dominates | out of range | `power.binomial_size_search_unreachable` | `plan.refusal.arm_ceiling`, `.tail_level` |
| a size search whose ceiling straddles the target (`pc:3973-3985`) | cost | `power.binomial_probability_unresolved` | `directed.plan_size_stops_at_cells` |
| an `auto` size past the dense ceiling | out of range | `power.sample_size_detecting` | read |
| no smallest effect, asked alone | | `power.minimum_detectable_effect.{unattainable, numerical_resolution, design_search_minimum}`; the cell code when cells ran out | `plan.*` |
| lift at the null, or on the wrong side, asked for a size | wrong argument, V | `power.size_design_relative`, `power.relative_lift_lies`, `power.relative_lift_lies_above_null` | `plan.option.alternative.*` |

Order: baseline and procedure (planning §7.5), arm ceiling, level, cells at the null, then cells at the effect.

## 8. Missing data

Plain §8. A missing outcome is refused, counted as 0 or left out by the metric's policy before the counts are formed; the test sees only the four counts. An arm with units and no value is a failed cell. Two outcomes are special to counts and not missing: a control arm without a conversion (§6), and an arm of one unit, which is tested like any other.

## 9. Random procedures

None. Nothing here draws.

## 10. Notes and diagnostics

| Where | Condition | Text begins |
|---|---|---|
| `note` | a search for the set or the p-value ended open (§2.4 rule 4): the count of such probes and the largest `upper - low` among them, doubled when two-sided, shown to three digits rounded up (`brr:1378-1424`) | `binomial nuisance search stopped short of its gap target` |
| `note` | an end the search gave up on (§2.6 step 2). Needs `x_c = 0` and a treatment rate below about 1e-12 over the level: 3 of 3,925 random cuts, `directed.end_too_low_to_find` | `binomial endpoint resolution not reached` |
| `note` | composite p-value replaced (§3.3): exact below `U`; or `U`, because the exact one is not below it, `U <= beta`, or the route refused | `conversion p-value escalated to the exact p-value`, `conversion p-value capped at its dense level` |
| warning `readouts.run.cell_refused` | a decision row failed | |
| `power_basis`, `power_lower`, `power_upper`, `numerical_qualification` | §2.10 step 6 | |

Exact notes join with ` | `, a composite note with `; `. A second cut, or a copy at another null, drops what the first said of these and writes its own; a note of another kind stays (`route:91-106`; ran: `directed.retest_notes`).

## 11. Numerical care that changes outputs

### 11.1 What decides the digits

Each step replaced by plain float64, one at a time, over the 127 calls that are not plans (9,279 numbers, 0 off with every step in place), and over five planning calls:

| Step | Plain version | Calls off | Largest relative change |
|---|---|---|---|
| the widening of `[a, b]` (§2.2) | none | 83 | 3.6e-5, p-values near `beta`; else about 1e-6 |
| `margin` (§2.3) | 0 | 91 | 1.7e-4 at `α` near its floor, about 4e-11 elsewhere; and a refusal turns into an answer (`combo.family.composite_exact_unavailable`: p 1.5e-7 becomes 1.3e-8) |
| the window (§2.3) | every count up to 1e6 units | 9 of 39 tried | 5.2e-7, p-values near `beta` |
| the curve bound (§2.4) | corner alone | 82 | 7.5e-3: more searches run out of splits, and ends move |
| the polish of the restricted rate (§2.8) | the cubic's root alone | 5 | **0.62** at 1e9 units, 6.7e-3 at 1e8, 2e-10 at 100,000 |
| the difference from the fraction (§2.8) | `x_t/n_t - x_c/n_c` | 1 | 2.9e-11 |
| thresholds in whole numbers | float division and floor | 0 | none here; wrong above about 67,000,000 units (`lim:671-672`) |
| the window's allowance (§12.2) | plain logarithms | 0 | none |
| `numpy.dot` | `math.fsum` | 0 | 46 numbers move, all below 1e-12 |
| planning: `G` (§2.10) | 1 | 0 | 66 of 192 numbers, 9.3e-13, only the two ends |

In the five planning calls none of these but the last moves any number: a size, an effect or a power depends on the decisions, not on the digits of the bounds. **To keep, because plain floats would be wrong:** the polish; whole-number thresholds; `margin` where the level is small beside it. **The rest only makes the bound provable.**

**The library decides last digits.** `scipy.stats.binom` (its pmf, cdf and sf through Boost: `brr:393-470`), `scipy.special.ndtri` for the scores, `scipy.stats.beta.ppf/isf`, `numpy.dot` (its order of summation), `scipy.optimize.brentq` for the additive interval, `scipy.stats.norm.isf` in the count rule. Another build may move a p-value's last digits, and with it a probe; the set stays valid.

### 11.2 Where the time goes, and what a second cut can keep

About 80% of a cut is SciPy's binomial pmf, cdf and sf: 0.48 of 0.60 s for 2,500 of 6,000 against 2,600 of 6,000, in 2,239 vectors. A cut makes 35 to 40 probes, each a search with up to 2,048 splits, each split three tails. The cost follows the width of the control window and how flat the tail is in `q`, not the number of units: 0.05 s for 400 of 4,000,000 against 470; 11 to 16 s for 400,000 against 20,000 units one-sided; 8 s for 60,000,000 of 1e8.

**What can be kept between cuts of the same counts, without changing a digit:**

1. *Vectors*, by rate and window. Today keeps 24 MiB of each kind for the whole process.
2. *Searches.* The order of splits does not depend on the question (§2.4), so a search kept with the bounds after every split is read again under another level, `beta`, ceiling or purpose, and goes on from where it stopped. Its key is the side, `r`, `a` and `b`. `beta` is 1e-6 for every `α >= 3.2e-5`, so `[a, b]` is the same in all ordinary second cuts.
3. *The p-value.* It is found by the cut; asked again, it need not be searched.

*Not* shareable: the probe points of §2.6 (they follow the scores against the level), so a warm start from the first cut's ends gives other digits.

Measured: a second cut at half the level, best of three; the results were identical in all six cases (`timing2.py`).

| Counts, two-sided | First cut | Second, nothing kept | Vectors kept | Searches kept too | Splits, second cut |
|---|---|---|---|---|---|
| 12/200, 25/200 | 0.008 s | 0.021 s | 0.010 s | 0.010 s | 347 → 297 |
| 2,500/6,000, 2,600/6,000 | 0.52 | 0.88 | 0.57 | 0.61 | 2,412 → 1,953 |
| the same, `greater` | 0.32 | 0.56 | 0.26 | 0.26 | 1,396 → 939 |
| 2,500/5,000, 2,650/5,000 | 0.84 | 0.99 | 0.21 | 0.21 | 2,844 → 760 |
| 400/4,000,000, 470/4,000,000 | 0.05 | 0.07 | 0.05 | 0.03 | 423 → 319 |
| 30/100,000, 52/100,000 | 0.01 | 0.014 | 0.008 | 0.008 | 278 → 226 |

So keep the vectors (today does); keeping searches as well removes a fifth to three quarters of the splits and almost no time, because their vectors were kept. The machine was loaded: read the ratios, not the seconds.

## 12. Published procedures

### 12.1 The test

Berger and Boos (1994, JASA 89:1012-1016): `sup` over a `1 - beta` region of the nuisance parameter, plus `beta`. Region: Clopper and Pearson (1934). Test statistic: the unscaled difference of the rates, whatever `r`; a statistic that follows `r` (Miettinen-Nurminen or a likelihood ratio) gives shorter sets and is not what today does.

### 12.2 The support window (`sup:43-167`)

Chernoff and Hoeffding: `P(X <= m) <= exp(-n·D(m/n || q))` for `m/n <= q`, and the mirror. Dropped at the low end is the largest `m` with `L(m) >= T`, `T = up(-ln(5e-13)·(1 + 8·eps))`, found by bisection between 0 (kept whole if 0 itself fails) and `⌊n·a⌋ + 1`. `L` evaluates `n·D` at the float next above `m/n` as `x·ln(x/q) + (1-x)·(log1p(-x) - log1p(-q))`, less `eps·(n·(E₁ + E₂) + 2·value) + 10·2^-1074·(n+1)`, one float down; `E₁ = x·(5|ln(x/q)| + 1)`, `E₂ = 6(1-x)(|log1p(-x)| + |log1p(-q)|)`. When `x/q` is not a normal float: `ln x - ln q` and `E₁ = 6x(|ln x| + |ln q|)`. The high end is the mirror. The allowance never moved a window of a saved call (§11.1), so a plain evaluation gives the same digits; it is kept for the bound's sake.

### 12.3 The constants

| Constant | Value | Why |
|---|---|---|
| `beta` | `min(1e-6, α/32)` | small beside the level, fixed before data; a p-value never falls below it |
| solver floor | `beta >= 1e-9` | below it SciPy's Beta quantile was measured to be wrong for small `n` (`brr:283-294`) |
| widening of `[a, b]` | 1e-6 of the nearer side | the quantile's error, measured against 60-digit arithmetic |
| omitted mass | 5e-13 a side | far below `beta` |
| full sum | up to 256 units | windowing saves nothing |
| `A(n)` | `max(2048, n)·eps` | the largest error of SciPy's three routines measured to 1e9 trials is a quarter of it |
| gap | `2^-14` | 98.5% of searches reach it within 1,024 splits, 99.6% within 2,048 (`brr:602-616`) |
| `τ` | 1/128 of the standard error, in `[2^-40, 2^-11]` | an end within a hundredth of the error, never coarser than 0.05% |
| arm ceiling | 1e9 | `2·10^18 < 2^63`; and the largest size the safeguards were measured at |
| planning | 1e-6, 150,000, 100,000, 10,000,000 | cost limits, with the stated error they leave |

### 12.4 The additive interval

Miettinen and Nurminen (1985, Statistics in Medicine 4:213-226) with their factor `N/(N-1)`; the restricted rates from the closed root of their cubic, polished.

## 13. Result fields

What the plain row has is in plain §13; here, what an exact row puts there.

| Column | Value |
|---|---|
| `lift` | §2.7; null when `x_c = 0` |
| `lb`, `ub`, `open_side` | the set's ends; `ub` null and `open_side = "upper"` when it has none. **Filled from the set even when `lift` is null** |
| `level`, `alpha` | `1 - α_eff`, `α_eff`; null when `lift` is null |
| `set_lower`, `set_upper`, `set_level`, `set_numerical_qualification` | the set |
| `p_value`, `stat_sig` | §2.5, §4.2 |
| `reference_kind`, `scale` | `binomial`, `linear`; `reference_df`, `dof`, `log_mean`, `log_se` null |
| `abs_diff`, `abs_se`, `abs_lb`, `abs_ub`, `abs_alpha`, `abs_reference_kind` | §2.8; `score` |
| `n_control`, `n_treat`, `mean_control`, `mean_treat` | units and rates |
| `point_available` | `x_c > 0` |
| `note` | §10 |
| on the object: `binomial_set`, `delta_evidence` | §5 |
| in `readout_table`: `conversion_route` | `finite_sample`, `delta` or null |
| plan: `power`, `power_basis`, `power_lower`, `power_upper` | §2.10 |
| plan: `n_per_arm`, `mde_relative`, `mde_unavailable_reason` | §2.12, §2.11 |


## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/exact.py`, sizes in `increment/exact_power.py`. File names and line counts below are the proposal's.*

`exact.py` already stands in the core (538 lines, written from §2 by another lane and bit-equal to today on 2,500 random cuts too) and follows §2.1 to §2.8 and §11.2: `Conversions(counts).cut(level, side, null) -> Lift`, `.p_value(...)`, `difference(counts, spent)`, `difference_p_value(...)`. `compare.py` holds the route (§3.2), the family's p-value (§3.3) and the row. What is missing is planning.

**One new file**, `exact_power.py`, imported by `planning.py` only when a rate is decided from counts, so an analysis never loads it:

```
Pairs      n_control, n_treatment, test, routed_from; rows: {(control count, side): first or last rejecting count}
Point      power, lower, upper, basis
pairs.power(rate_control, rate_treatment) -> Point          §2.10
pairs.most(rate_control, rate_from, rate_to) -> float       §2.11, the bound
solve(question, baseline, shape, lift, test) -> Plan        planning §14's signature; §2.11, §2.12
```

`Pairs` is the one structure: a row of it is one number per side (where the rejections begin) plus the few counts the search left out of order, instead of today's three arrays of up to 10,000,000 cells. It finds a row's edge by the certified extension of §2.10.

| Piece | Holds | Lines (estimate) |
|---|---|---|
| in `exact.py`: which control counts are answered; one count pair's side at a level | §2.9 | 40 |
| `Pairs`, windows, budget, sums | §2.9, §2.10 | 210 |
| bound and smallest effect | §2.11 | 170 |
| proposal and size | §2.12 | 190 |
| refusals | §7.2 | 60 |

About **670 lines** beside the 538, against 5,055 today in the six files that are this unit's own, about 1,700 lines of `pc`, and its share of `res` and `eng`. The proof's `counts.py` and `solvers.py` are 1,117 lines, with today's refusal contexts.

**From the core:** `Test`, `Row`, `Cell`, `REASONS` (`beyond_exact_test`), `numerics.critical`, `errors.refuse`; planning's `Baseline`, `Shape`, `Plan`. They fit: `metrics.py` checks `method="exact"` against a covariate, `spec.py` against clusters and `Sequential`.

**What the core lacks for this unit**

1. `solve` is still `None` in `_units.py`; planning §14 item 1 is the shape needed here too.
2. `Test` halves its level inside the cell when `use="selected"`; a plan needs `u` and `beta(α)` for `q/m`. `Test(level=q/m)` gives both. Nothing to add.
3. The count rule lives in `compare.py` as counts against a level. Planning needs its probability form and its floor `M` before data: move `DENSE` and `needed(tail)` to `exact.py`, where both can read them (planning asks for the same).
4. `exact.py` has no way to run a second tail in place of the exact one. The proposal of §2.12 needs one; `_Window.tail` is the only thing to replace.
5. An end the search gave up on (§10) comes back as `lower = -1.0` with nothing said; `Lift.excess` covers only the other note.
6. `Conversions.cut` refuses arms above 1e9 as `out_of_range`; `REASONS["beyond_exact_test"]` speaks of the level only. The row's `reason` cannot tell the two apart.
7. `Row.p_value` is stored, so §5's recomputation at a copied null has no call. No loss: cut the cell at another `null`.

**Needs a ruling**

- *Sizes.* To give today's numbers, the start and the path of §2.12 are part of the method. The alternative is a rule one can state: the smallest size from which every larger one, up to some count, reaches the target; or the smallest that does. Both change today's sizes by a few units. Recommended after the comparison ends (defect 1).
- *An `auto` size whose exact route refuses the level* (defect 2): refuse, or say so in `Plan.reason`.
- *The exact p-value of a selected row* (defect 8): `docs/development/core.md` says the second cut's stands; it is today's.

**Not carried:** `reintervalize`, `reissue`, `null_p_value` on a stored set, `model_copy` at another null, the saved-set checks of §5 (a saved result keeps the numbers), `numerical_qualification`, `delta_evidence`, the notes' wording. A user who wants another null calls `analyze` again.

**Speed.** `exact.py` keeps both vectors and searches (§11.2). The vectors are what costs. A shorter window (the omitted mass at 5e-13 is far below `beta`) or evaluating the binomial once per window by recurrence would save more, and both change digits: after the comparison.

## 15. Today's known-truth checks (read, not run)

| Check | What it knows independently |
|---|---|
| `calibration/binomial_oracle.py` | the binomial pmf, cdf and sf in 60-digit decimal arithmetic, no SciPy |
| `tbr:104-230` | tails and suprema against exact fractions and decimals, at singular ends too |
| `tbr:231-460` | the search's bounds bracket an independent supremum; the cap only loosens |
| `tbr:631-715` | thresholds against exact quotients, to the arm ceiling |
| `tbr:1206-1235`, `tbr:1239-1314` | ends contain a finer reference search's; an interval excludes the null exactly when its p-value is below the level |
| `tbr:1316-1590` | the window's omitted mass against exact tails; the Chernoff exponent against decimals |
| `tbr:1696-1775` | SciPy's error against the oracle, to 1e9 trials |
| `tbr:1928-2055` | tails, Clopper-Pearson ends and omitted mass at large arms against the oracle |
| `tbg:343` with `calibration/binomial_grid.py` (slow) | **coverage by summing every pair of counts** over a grid of rates: the one check of the statistical claim itself |
| `tba:96-126`, `tba:229` | the score interval inverts its test; its size at the margin's edge (approximate, slow) |
| `tcr:91-130`, `tcr:175-228` with `calibration/conversion_route.py` (parameter recovery) | non-coverage of the count rule's mix of both tests; this is what set 412 and 145 |
| `tcr:797-875` | non-coverage of the composite p-value at levels below the row's |
| `tbp:105-180`, `tbp:1145-1245` | planned decisions equal the analysis's at the same counts |
| `tbp:1246-1370` | power's range contains the exact sum in fractions |
| `tbp:1548-1696` | the first detectable effect on a lattice whose power is not monotone, against a scan |
| `tcp:258-272` (parameter recovery) | planned power against simulated analyses |
| `scripts/measure_binomial_ceiling.py` | the oracle checks at the arm ceiling; latency |

Worth keeping: the oracle, coverage by full summation, containment of a finer reference, "interval excludes the null exactly when p is below the level", and planned decisions against analysed ones.

## 16. Saved values that are rounding noise

One: `cy1` of an exported moment row, 2.2e-16 (`state.moments.chain`): what rounding left of a sum that is zero. Compare it absolutely. The tiny p-values (down to 5.7e-205), `power_upper` (3e-323 to 4.5e-13) and `dense_level` (2.8e-42) are real numbers and reproduce bit for bit. `abs_diff` and `abs_se` of rows summed in SQL carry noise in their last digits, 6.8e-13 relative at most.

## 17. The test `incr` uses instead

Written after the comparison with today; the evidence is in `pilot/evidence/core/reports/sharper.md` and `review-sharper.md`. Code: `exact.py`, planning `exact_power.py`. It replaces §2.1 to §2.12, on both scales, with and without a margin, so also the approximate score interval of §2.8.

**Why.** §2.1 orders the tables by the plain difference of the rates, whatever their noise. The worst control rate is then the highest one the data allow, far from the true one, and false alarms are 0.5 to 2% where 5% are allowed.

| | |
|---|---|
| Distance `y(x; e)` of a table from an effect `e` | the score `z` of Miettinen and Nurminen at the rates likeliest under `e`, its skewness `g` taken out by solving `z = y + g(y² - 1)/6`; `g` within ±3 |
| Rates tried under `e` | the line `p = q(1 + e)`, or `q + e`, inside the box of both arms' Clopper-Pearson intervals, each missing the truth with a chance of 5e-10; its two ends, and rates 0.3 standard errors apart between them. A parabola goes through each three in a row, and the highest top is raised by 0.4%. No rate of the box is as high as `e`: 1; none as low: only the 1e-9 |
| `most(order, least, e)` | 1e-9 plus the largest chance, over those rates, of the tables with `y(·; order) >= least`, made whole so that more in treatment or fewer in control never leaves the set |
| p-value of `e`, one side | `most(e, y(x; e), e)`; two-sided twice that of the side the data lie on |
| Lower end at a tail `u` | `a` solves `y(x; a) = z(u)`; the end is the `e` with `most(a, min(z(u), y(x; a)), e) = u`, so that the table itself is always summed, found to 0.002 standard errors and reported that much lower; within 0.004 of the null the side is asked at the null itself |
| Upper end, and "less" | the same with the arms, and so the effect, turned round |
| Finding | the p-value is below the level **and** the interval leaves out the null. If only one says so, the interval's end is moved to the null, or the p-value to the next number above the level. Without a margin the interval on the other scale is then widened to hold 0 too |
| No conversion in control | tested on the difference; against a margin of the lift on the lift, which has a lower end and no estimate. The row shows the scale that was tested |

**What is guaranteed, and how it was checked.** False alarms and misses are at most the level at every rate and size; the argument is at the top of `exact.py`. Its three numerical steps were checked by summing over every table, at rates of 0 and 1 too:

| Sum | Configurations | Largest chance over what is allowed |
|---|---|---|
| misses beside 26,230 reported ends, 2/2 to 120/12 and 100/100, tails 0.05 to 5e-7 | 48 | 0.995 |
| the p-value at every cut above 1e-7, margins of -30% to +50% and ±2 and ±10 points | 270 | 0.997 |
| what a row shows: `P(shown p <= c) / c` for cuts from 0.2 to 2.5 times the level | 384 | 0.996 |
| both at real sizes, 200 to 20,000 per arm, rates 0.1 to 70%, tails to 5e-7 | 250 | 0.996 |

**What it does not do**

- *Levels do not nest.* The ranking follows the level, so another `alpha`, also a looser one, can take a finding away: 5.4% of experiments at 60 per arm (30% against 50%) over levels from 0.02 to 0.10, 0.8% at 200. One ranking for all levels costs up to 60 points of power at strict ones. A cure that seems to keep the power is row 27 of `docs/development/later.md`.
- *A selected row is cut again at another level*, so it can be selected and read `inconclusive`, and its p-value can be the raised one. The p-value it was selected by is valid at every cut.
- *Lift and difference are two intervals.* The lift can leave out 0 where the difference holds it, in 0.01% of experiments over 40 random designs, 0.4% in the worst; the row is decided on the scale it names. The other way round is mended.
- *No p-value is below 2e-9* two-sided, though at 9,006 against 9,817 of 30,000 the large-sample one is 2,000 times smaller. Levels below 4e-9 are refused.
- *A lower end of -100%* means that treatment has no conversion. For the difference, -100 points are reported only when every unit of control and none of treatment converts.
- *The lift does not mirror* when conversions and the others are exchanged: no ratio does. The difference and the p-value of no effect do.

**A one-sided row tested on the difference** (its margin is in points, or control has no conversion) has the test's level at each end, selected or not, and says so in its confidence: 90% at a level of 0.05.

**What requiring both costs.** Over 400 random designs, 0.04 points of power against the interval alone (0.08 with a smaller arm below 30, at most 3.5 in one design) and 0.3 against the p-value alone.

**Power** (`exact_power.py`). Refused for arms above 10^9 units, and where more than 10,000,000 tables lie near an edge (at a rate of 50%, some tens of millions of units per arm). For each count of one arm, the first count of the other from which both rankings reject. The tables near that edge are ranked once, and the largest chance of all of them is found on one grid, 0.1 standard errors apart. In 17 designs it equals the sum over `compare.py`'s own verdicts to five digits: equal and unequal arms, 14 to 9,072, increases and decreases, one side and two. Where control has no conversion the row is asked of `exact.py` on the difference, as the analysis asks it; 44 plans of 30 to 600 per arm at rates of 1 to 5%, where that is likely, agree to 2e-6. What is left out is at most 1e-5. A size has the power together with the eight after it (fewer next to the largest arms the test takes; asked for by name, the exact test is refused there), and is the first such from where halving crossed the power; where the power wavers, a slightly smaller one can have it too.
