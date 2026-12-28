# Sizing an experiment that is looked at: the method

How many units an experiment needs when it may stop at any of its looks, what power given arms have, and the smallest lift they find. The looks themselves, their boundary and their evidence are in `docs/development/methods/sequential.md` ("the looks note"); one test at the end, the baselines and the search are in `docs/development/methods/planning.md` ("the planning note"). This note adds what sizing needs on top of the two. The code is `increment/sequential/sizing.py`.

**File keys**, under `increment/`: `ps` power/sequential.py · `pc` power/core.py · `pi` power/_sequential_inverse.py · `ce` power/_sequential_certificate.py · `sh` power/_shared.py · `ac` estimation/arm_contract.py · `am` estimation/asymptotic_mean.py. Documents: `g` docs/guides/power-analysis.md · `r` docs/reference/planning-methods.md. **ran**: seen on today's package; **read**: only read.

**Notation.** `K` looks planned; `t_k` the share of the planned units that have come at look `k`; `n_c`, `n_t` units of each arm at the last look, `N` their sum; `m`, `v` control's mean and the variance of a unit; `x0` the null lift, `r0 = 1 + x0`; `r = 1 + lift · uptake` treatment's mean over control's; `α` the level of the metric's test; `Φ`, `φ` the Normal distribution and density.

**Where the line is drawn.** Carried: everything `required_sample_size`, `achieved_power` and `minimum_detectable_effect` do under `InferenceSpec(kind="asymptotic_mean")`. Described, not carried: `increment.power.sequential` and its functions, which are documented but not promised, and `power_curve` (§9).

**Where the documents and the code disagree**

| Document says | Code does | Evidence |
|---|---|---|
| `maximum_power` is what "the most detectable admissible alternative reaches" (message of `unattainable`) | it is the largest upper bound the search met, and moves with the target | ran: 0.44 and 0.55 where the peak is 0.021 |
| planned and runtime boundaries differ at intermediate looks of unequal arms (`r:619-624`) | true of today; here they do not (§2.1) | derived |
| nothing says that a plan's power is off when arms are unequal | it is, by up to 17 points (§8, 1) | simulated |

## 1. Inputs

| Input | From | Used for |
|---|---|---|
| `m`, `v`, whether the metric is a rate, the covariate's correlation, the absorbed share, uptake, the share analysed | `Baseline`, planning note §1 | `v` after covariate and factor; `r`; the units a look counts |
| the skewness of what a unit adds to the average | `Baseline.skewness`, from past users or typed; of a rate from the rate | the units a look compares (§2.4) |
| `K` | `Sequential(looks=)`, 14 | the schedule |
| method, `baseline_rate` | `Sequential` | which boundary |
| `α`, side, `x0`, whether the test is a member of a family | the spec, for the metric's role | the boundary |
| shares of the arms | the spec's design | `n_c` beside `n_t` |

`expected_units` of the spec is **not** an input: it is what sizing answers (§5). Today refuses a declared one (`ac:415`); here it has a default that cannot be told from a choice, so it is replaced and the plan shows by what.

**Levels**, all from the planning note §4.1 with one difference: under looks a secondary is planned at `min(α, q / secondaries)`, not `q / secondaries` (`ac:438-443`; ran `option.secondary_level`).

## 2. The asymptotic method

### 2.1 The boundary

The looks note §2.2, read at look `k` with the tuning made for the last look: with `x* - ln(1 + x*) = -2 ln α` and `y = x* t_k`, a look stops when the squared standardized estimate passes

`c_k² = (1 + 1/y) · (ln(1 + y) - 2 ln a)`

`a` is `α` for a two-sided test and for any member of a family, `2α` for a one-sided test alone (`ps:685-707`, `pc:2058-2078`; ran `guide.one_sided_boundaries`). The boundary has two sides whatever the test's: crossing the one it does not look for stops the experiment and is no detection.

**The schedule.** `t_k = k / K`: looks after equal numbers of units. Both arms grow in proportion, so where a look compares all units (§2.4 has the other case) the share of the units and the share of the information are one number, and the boundary is the one a look will really use. Then `c_k` depends on `α`, `K` and the side alone.

Today rounds each look up to whole units, `max(2, ⌈k n_t / K⌉)` for treatment and the same rule for control (`ps:136-147`, `sh:44`), merges looks with equal counts, and puts look `j` at `V_K / V_j`, the ratio of the variances (`ps:150-164`). Over 600 random plans the rounding moved the planned size of an arm by one unit in 45 and never by more. Without it power rises with every unit, which §5 needs.

**The floor.** A look with fewer than 20 units in the smaller arm gives no verdict (ruled; the looks report §4), twice as many for each tenth of the level: 40 at 0.005 (`boundary.least`). So it is left out: the first look is the smallest `k` with `min(n_c, n_t) · k / K` at that floor, and smaller arms are refused. Today counts looks from 2 units (`pc:1748`).

### 2.2 The drift

A look tests the gap between treatment and `r0` times control. At the last look it lies, in standard errors,

`z = m (r - r0) / √(v_t / n_t + r0² v / n_c)`

from 0, with `v_t = v · max(1, r)²` for a mean or a ratio, and `v_t = v · p_t (1 - p_t) / (p (1 - p))` for a rate `p = m`, `p_t = p r`. `m (r - r0)` is computed as `m r0 · expm1(d)`, `d = ln r - ln r0`, so that a lift beside the null keeps its digits.

**Not as today, ruled.** Today plans on the log ratio (`pc:1426-1480`, `pc:2081-2087`), as one test at the end is analysed:

`z = d / √(v_t / (n_t m² r²) + v / (n_c m²))`

The look tests the gap, not the logarithm. The two agree to first order at equal arms only. §8 has what follows.

**Not as today, ruled** (review of sizing, finding 5): today's `v_t = v` says that a lift adds the same amount to every value. An increase that multiplies the values, as most lifts of revenue do, multiplies their standard deviation too; `max(1, r)` takes for each direction the case that needs more units. So `|z|` cannot pass `√(n_t v) m / v`, however large the lift: with few units and a noisy metric no lift is found often enough.

### 2.3 Metric kinds

A ratio's `v` is that of its unit's linear part, a covariate multiplies `v` by `1 - ρ²`, an absorbed factor by `1 - share`, an encouragement enters through `r`: all planning note §1. Nothing more is special to looks.

### 2.4 Skewed values in unequal arms: new

There a look compares all of the smaller arm with a part of the larger one, since the gap of all units is skewed and gives false alarms (`_level_arms`; the looks report §14). A plan counts what will be compared.

1. **Skewness of both arms together**, each around its own mean, as a look measures it. With `f² = v_t / v` (§2.2), `g_c` and `g_t` the skewness of the arms and `w_c`, `w_t` their shares of `N`:

   `g = (w_c g_c + w_t g_t f³) / (w_c + w_t f²)^1.5`

   For a mean or a ratio `g_c = g_t`, the baseline's; for a rate `p` it is `(1 - 2p) / √(p (1 - p))`, each arm at its own rate.
2. **Units compared at look `k`** (`_compared`). Let `s = t_k min(n_c, n_t)`. The skewness of the gap between `s` and `m` such units is `|g| (m - s) / √(s m (s + m))`, which rises with `m`. The larger arm gives the `m` at which it is 0.04 (`boundary.ADMITTED`), or all of its `t_k max(n_c, n_t)` when that is fewer. With `h = s (0.04 / g)²`: `m = s (2 + h + √(h (h + 8))) / (2 (1 - h))`, and no limit from `h = 1` on. Equal arms and symmetric values are compared whole.
3. **Information.** With `a_k`, `u_k` the units of control and treatment compared, a look knows `I_k = 1 / (v_t / u_k + r0² v / a_k)`. Units once compared are taken to stay so. In fact some leave again at 26 to 40% of looks, as the skewness is measured anew at each, and at 1 to 5% fewer are compared than before (the looks report §16); then the gap at one look has, with that at a later one, the variance of the later as covariance, and `S` of §4 has independent steps in the share `I_k / I_K`. That share takes the place of `t_k` in §4, steps 1 to 4 (`Limits.shares`).
4. **Boundary.** `c_k²` of §2.1 with `y = x* (a_k + u_k) / (a_K + u_K)`: read at the units compared, narrowest at those of the last look. The drift is `z = m (r - r0) √I_K`.
5. **Units on average** count all that have come, compared or not: `t_k` in step 5 of §4 stays (`Limits.came`).

A plan at unequal shares for a mean or a ratio whose baseline has no skewness (typed without it, or from a `Summary`) takes the values to be symmetric, and says so with the note `skewness_unknown`.

Not planned for: the skewness a look measures varies about the true one and is too small in small samples; the larger arm's part is a whole number of units; the part follows from the arms as they came, which lie near the plan; and an arm with one value takes the other's spread. §7 has what they amount to.

## 3. The exact method: new

Today refuses it (`ac:392-399`). The evidence of the looks note §2.4 is `ln e = ln Q - ln L(r0)`. Write `ln L^` for the largest likelihood without a null; then

`ln e = G - C`, `G = ln L^ - ln L(r0)`, `C = ln L^ - ln Q`

`2G` is the square of a nearly standard Normal, centred where the rates put it. `C`, the cost of the prior, is by Laplace's method `-½ Σ_arms ln(2π p̂ (1 - p̂) / n) - Σ_arms ln prior(p̂)`: it moves with the logarithm of the units and hardly with the outcomes. So a look stops when the square passes

`c_k² = 2 (C_k - ln α)`

with `C_k` taken at the counts expected at look `k`, `t_k n p` and `t_k n (1 - p)` in each arm, through the evidence function itself, and

`z = sign(r - r0) · √(2 G)` at the counts expected at the last look.

One- and two-sided tests spend `α` alike. There is no floor. Several treatment arms are allowed; the smallest is sized (planning note), and the units on average are those until **its** test stops.

`G` is a difference of sums that grow with the units, so its digits run out: at 10^12 units its error is about 1e-4, at 10^15 it decides. The planner stops at 10^12 units an arm.

This is an approximation, checked by simulating counts: §7. It errs to the safe side where few conversions or non-conversions are expected.

## 4. The chance to stop

`S_t = z_t √t`, with `z_t` the standardized estimate at share `t`, has independent Normal steps: mean `z Δ`, variance `Δ` over a step `Δ`. Look `k` stops when `|S| >= b_k = c_k √t_k`. Armitage, McPherson and Rowe (JRSS A 132, 1969, 235-244); Jennison and Turnbull, *Group Sequential Methods*, 2000, §19.2.

1. Without drift, let `f_k(s)` be the density of `S` at look `k` for paths that have not stopped before or at it: `f_1(s) = φ(s / √t_1) / √t_1`, and `f_k(s) = ∫_{-b_{k-1}}^{b_{k-1}} f_{k-1}(u) φ((s - u) / √Δ) / √Δ du`, each on `[-b_k, b_k]`.
2. With drift `z` the density is `f_k(s) · exp(z s - z² t_k / 2)`: the likelihood ratio of a path rests on its end alone. So step 1 is done once per boundary, and any drift costs one sum.
3. The chance to stop above at look `k` is `∫ f_{k-1}(u) e^{z u - z² t_{k-1} / 2} Φ((u + z Δ - b_k) / √Δ) du`, below likewise with `Φ((-b_k - u - z Δ) / √Δ)`.
4. **Power**: the sum over looks of both chances for a two-sided test, of the one on its side for a one-sided test. Two-sided power counts a verdict in either direction, as one test at the end does.
5. **Units on average**: the share is `Σ_k t_k P(stop at k, on either side) + P(never)`, times the planned units, rounded once (`pc:1157-1166`).

**Quadrature.** Gauss-Legendre on each `[-b_k, b_k]`, about 3.2 nodes for each standard deviation of the shortest step in the longest half-interval, plus 16. Against three times as many nodes, over levels 1e-12 to 0.4, 1 to 256 looks and drifts -3 to 40: relative error below 1e-11 in any chance above 1e-14.

Today's own numbers carry certificates (interval bounds on the quadrature, `ps:464-575`; boxes of sizes and effects, `ce`, `pi`). They prove that no smaller size was passed over. §5 replaces them by an argument.

## 5. The three answers

**Power rises** with the units and with the distance of the lift from the null, for the asymptotic method:
- `|z|` rises with both. In the units: at once. In the distance, for a mean that increases: the slope of `ln z` is `1/(r - r0)` less at most `1/r`, which is above 0. For a rate falling from `p`: the slope of `ln |z|` has the sign of `2 p_t (1 - p_t) - (2 p_t - 1)(p - p_t)` or better, and `p - p_t <= 1 - p_t` makes it positive; the other cases are easier.
- Two-sided: the paths that never stop fill a set that is convex and symmetric, whose chance falls as the drift grows (Anderson, Proc. AMS 6, 1955, 170-176).
- One-sided: raising the drift raises every path, so one that first left above still does.
- The floor only adds looks as arms grow.
- Where units are held back (§2.4) the larger arm's part rises with the units, but a larger increase also raises the skewness of both arms together and so lowers it. No argument covers that; it was computed: 67,200 powers over skewness -2 to 33, rates 0.01 to 0.9, shares 0.02 to 0.98, 1, 5 and 14 looks and each side, and none falls by more than 3e-12 from one size or lift to the next (`held/rises.py`).

So bisection finds the first size and the smallest lift, by the planning note's search. For the exact method the cost of the prior moves too; there it was checked on each size from 20 to 499 of three plans, where power fell only below 0.0022, less than any level a plan asks for.

| Question | Answer |
|---|---|
| size | the smallest `n_t` with the power, `n_c` beside it by the shares |
| power | §4 at the arms given |
| smallest lift | the first beyond the null with the power, on the tested side; upwards for a two-sided test |

**What to declare** (`pc:4711-4715`): the spec's `Sequential` with `expected_units` = the units of both arms that the last look compares (§2.4). These are all units analysed at the planned size, but for skewed values in unequal arms, where they are fewer: 220 of 940 for an exponential metric halved in a 10% canary. For the exact method it is as it was; for a conversion with `method="exact"` in an asymptotic plan, all units analysed.

**How much more than one look.** Where all units are compared, the ratio of the sizes with and without looks depends on `α`, side, power and `K` alone. Largest number / average number, over the units of one test at the end, at equal shares and a small lift:

| `α`, side, power | 1 look | 2 | 4 | 7 | 14 | 28 | 100 | 256 |
|---|---|---|---|---|---|---|---|---|
| 0.05, two, 0.8 | 1.92 / 1.92 | 1.89 / 1.55 | 1.84 / 1.35 | 1.80 / 1.25 | 1.76 / 1.16 | 1.72 / 1.11 | 1.68 / 1.05 | 1.65 / 1.02 |
| 0.05, two, 0.9 | 1.77 / 1.77 | 1.75 / 1.33 | 1.72 / 1.13 | 1.69 / 1.03 | 1.65 / 0.95 | 1.63 / 0.90 | 1.59 / 0.85 | 1.57 / 0.84 |
| 0.05, one, 0.8 | 2.11 / 2.11 | 2.06 / 1.65 | 2.00 / 1.42 | 1.95 / 1.30 | 1.89 / 1.20 | 1.84 / 1.14 | 1.78 / 1.07 | 1.76 / 1.04 |
| 0.05, one, 0.9 | 1.91 / 1.91 | 1.88 / 1.39 | 1.83 / 1.16 | 1.80 / 1.05 | 1.75 / 0.97 | 1.72 / 0.91 | 1.67 / 0.85 | 1.65 / 0.83 |
| 0.01, two, 0.8 | 1.67 / 1.67 | 1.65 / 1.40 | 1.63 / 1.24 | 1.60 / 1.15 | 1.57 / 1.08 | 1.55 / 1.04 | 1.51 / 0.99 | 1.50 / 0.97 |

From 256 to 1,000 looks the size falls by another 1.2%, which is why 256 is the most that is walked. For the exact method there is no such table: its cost grows with the units. At 10% and +10% it needs 2.8 times the units of the asymptotic method, 2.3 times with `baseline_rate=0.1`; over rates of 1% to 50% and lifts of -50% to +100%, 1.5 to 3.8 times.

**The formula and the simulation the brief asks about.** The table is the formula: one factor times the closed-form size of the planning note, right to 1% for lifts up to 10% at equal shares. Taking only the last look's boundary, `Φ(z - c_K)`, is the column "1 look", 9% too large at 14 looks. A plain simulation of `S_t` has error `√(0.16 / paths)` in the power, and 1% of size is about 0.004 of power at 0.8: it needs 10,000 paths per size tried for one standard error of 1%.

## 6. Refusals

The spec's own rules (clusters, a prior, a quantile, several arms under the asymptotic method, several covariates, `margin_diff` under the exact method or with an encouragement, one-sided uptake) are the looks note §7 and come first, when the spec is made. Then the planning note's, then:

| Condition | Here | Today | |
|---|---|---|---|
| `margin_diff` under the asymptotic method: a look tests it, but it cannot be sized yet, with or without looks | `unsupported`, `margin_diff` | the spec is refused | read |
| `looks` above 256 | `out_of_range`, `looks` | `power.boundary_crossing_quadrature`; answered when the counts merge into fewer looks | ran |
| a lift above 10^6, or more than 10^12 units an arm | `out_of_range`, the planner's | answered | ran |
| fewer units in an arm than the floor (§2.1), asymptotic | `out_of_range`, `n_control` or `n_treatment` | below 2: `power.core.n_per_arm_min` | ran |
| `by=` | `unsupported`; the route drops `segments` too | plans a segment through the full constructor | ran |
| the target is reached with no effect | `out_of_range`, `power` | `power.sequential_mde.design_search_minimum` | ran |
| no lift reaches the target | `out_of_range`, `power` | `...unattainable`, `...unrepresentable`, `...decrease_unrepresentable`, `...compliance_unrepresentable` | ran |
| the lift is the null, or on the side not tested | `conflicting_option`, `lift` | `power.size_design_relative`, `power.relative_lift_lies`, `..._above_null` | ran |

**Answered here, refused today**, because a certificate could not be given (ran): a size whose power straddles the target, a target equal to a power, sizes beyond 1,024 times the closed form, unequal arms whose looks nearly coincide, 32 or more looks of lopsided arms. Also units of which only a share is analysed (`trigger_rate`, today `sequential.route.unsupported`): the looks count analysed units.

**Missing data**: none; sizing reads a baseline. **Random procedures**: none.

## 7. Does it hold

Units drawn, and read at every look by the unit's own test: the report has the table. Known-variance paths, 100,000 each, 56 plans (a mean and a 10% rate; 50%, 20%, 10%, 80% treated; lifts ±2% to ±50%): planned at 0.80, simulated 0.798 to 0.808.

**Skewed values in unequal arms** (§2.4; `split/planned_came.py`, 2,000 runs a plan, standard error 0.009, 50 looks). Seventy-seven plans for 0.80: normal, exponential, lognormal, a revenue with 90% zeros and a 10% rate; 5, 10, 20, 50 and 90% treated; changes of -50% to +50%. Simulated power 0.790 to 0.992, with the larger arm cut by the units that came; by the planned shares it was within 0.009 of that. The same with the skewness left out, for the 42 skewed means at unequal shares: 0.254 to 0.928.

| Values, treated, change | Units planned | Power | Planned without the skewness | Power |
|---|---|---|---|---|
| exponential, 10%, -50% | 940 | 0.983 | 600 | 0.780 |
| exponential, 10%, +20% | 6,200 | 0.803 | 5,170 | 0.631 |
| exponential, 5%, +50% | 3,140 | 0.823 | 2,460 | 0.387 |
| revenue, 10%, +50% | 42,170 | 0.820 | 32,950 | 0.531 |
| 10% rate, 10%, -20% | 29,280 | 0.805 | | |

**False alarms of that cut**, a look after every user to 3,000, the worst of two-sided and both one-sided tests. Units that come as planned, 5 to 90% treated (`split/plain.py`, 10,000 runs a case, standard error 0.22%): at most 4.7% at 0.05 and 1.0% at 0.01. Segments and experiments that lie otherwise than planned, 2 to 90% treated where 10 to 90% was planned, and 60/40 and 55/45 with their crossings (`split/split.py`, 72 cases, 4,000 runs each, standard error 0.34%): at most 5.5% and 1.1%.

What the plan does not know, and which way it errs:
- A decrease that multiplies every value shrinks the spread, which the plan does not count on (§2.2): 0.84 to 0.99 for 0.80, with skewed values and without.
- The variance is estimated at each look, so arms below about 100 units stop a little more often than planned: 0.83 for 0.80 at 63 per arm.
- Exact method, small arms or few conversions: 0.81 to 0.93 for 0.80.
- Below about ten units an arm the exact method's number is no guide: at one unit it says 0.05 where no verdict is possible.

## 8. Today's behaviour that looks like a defect

Numbers 1 to 9 of `sequential_sizing/reports/reference.md` stand. New:

1. **The power promised is not the power given when arms are unequal or lifts large** (§2.2). At today's size for 80%, simulated:

   | Share treated | mean, sd = mean: +10% | +30% | +50% | -30% | rate 10%: +10% | +30% | +50% | -30% |
   |---|---|---|---|---|---|---|---|---|
   | 50% | 0.804 | 0.820 | 0.847 | 0.836 | 0.802 | 0.806 | 0.812 | 0.811 |
   | 20% | 0.774 | 0.733 | 0.715 | 0.910 | 0.770 | 0.720 | 0.679 | 0.898 |
   | 10% | 0.762 | 0.696 | 0.650 | 0.928 | 0.761 | 0.692 | 0.630 | 0.922 |
   | 80% | 0.830 | 0.884 | 0.925 | 0.718 | 0.830 | 0.875 | 0.912 | 0.692 |

   Fixed here, as ruled: a listed difference. The means of this table have the same amount added to each value. Where the lift multiplies them, today's size gives less still, equal arms included:

   | Share treated | +2% | +10% | +30% | +50% |
   |---|---|---|---|---|
   | 50% | 0.786 | 0.751 | 0.660 | 0.584 |
   | 20% | 0.778 | 0.688 | 0.486 | 0.345 |
   | 10% | 0.772 | 0.667 | 0.427 | 0.279 |
   | 80% | 0.802 | 0.811 | 0.828 | 0.841 |
2. The reference report's number 3, power that falls towards 0 for near-total decreases, is the same fault: the logarithm of a mean near 0 has an error without bound; the gap has not.
3. A power within rounding of 0 or 1 is refused (`power.boundary_crossing_quadrature`) where a formula would say 1.0: 9 of 600 random requests, at equal and unequal arms. ran.

## 9. Not carried, with the route

| Today | Route | Lost |
|---|---|---|
| `mde_relative` beside a size or a power | `incr.mde` (ruled, planning) | |
| `power_curve`, durations | a loop over `incr.power`; a division | |
| a segment family planned through the full constructor | the spec without `by=` and `segments=`, `alpha=` divided by the segments, and the units of one segment | for a one-sided test this gives 11 to 15% too few units: a look spends `α` on a segment and `2α` on a metric alone. The same metric as the only `role="secondary"`, with `fdr=` that divided level, gives the right size |
| an uptake policy counted in the family of secondaries | one more secondary in the spec | |
| `increment.power.sequential`: boundaries, power and expected share for a drift; enclosures | `Boundary.tuned(...).square(...)` is not public | numbers for a drift without a metric |
| the certified enclosure and the reasons a search gave up | none needed: nothing is given up | |

## 10. Numbers that decide

Today's exact statement of a size (first size whose certified power reaches the target) and §5's agree on every saved and random request with today's looks and drift put back: 314 saved and 548 of a first random batch, sizes equal, powers within 2e-11, lifts within 5e-10. No exact arithmetic is needed. `Boundary` rounds its square up by a part in 2^50, which moves no shown digit.

## 11. Result fields

| Field of `Plan` | Meaning |
|---|---|
| `n_control`, `n_treatment`, `n_total` | the most units needed: those at the last look |
| `n_expected` | units of the whole experiment when it stops, on average, if the lift is the one asked about |
| `lift`, `power`, `alpha`, `alternative` | as without looks; `alpha` is the metric's level |
| `sequential` | the `Sequential` to declare |
| `basis` | `"asymptotic"`, for both methods: a Normal calculation |
