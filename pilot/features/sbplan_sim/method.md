# Sizing a switchback by simulation from a pilot: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it sizes a switchback by simulating it from a pilot, written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing every saved call of `pilot/cases/sbplan_sim_old.json.xz` from raw inputs with an engine that follows this note only (`/Users/kylejcaron/.local/share/increment-rebuild/sbplan_sim/method/notebased.py`, run by `recompute.py`; report `/Users/kylejcaron/.local/share/increment-rebuild/sbplan_sim/reports/method.md`). "Ran" means today's package was run on that exact case; "read" means the code was read and no case reaches it.

**File keys.** Under `increment/`: `pf` power/switchback_profiles.py · `se` power/switchback_profile_search.py · `pr` power/_planning_rule.py · `pl` power/switchback_planning.py · `gd` power/_switchback_guards.py · `res` power/switchback.py · `uc` _unit_cycle.py · `draw` _switchback_draw.py · `fsch` _frame_switchback_schedule.py · `tq` estimation/_student_t.py · `dt` estimation/decision_types.py · `dec` decision.py · `comp` compatibility.py · `mod` semantics/models.py · `refs` _unit_cycle_references.py · `sb` switchback.py · `lit` _literals.py. Documents: `guide` docs/guides/switchback.md · `pguide` docs/guides/power-analysis.md · `refdoc` docs/reference/planning-methods.md. Today's tests, cited in §15 only: `tpf` tests/power/test_switchback_profiles.py · `tse` tests/power/test_switchback_profile_search.py · `cal` calibration/switchback_duration_validation.py.

**Where the line is drawn.** In scope: the two pilots (`SwitchbackTrajectoryBaseline`, `SwitchbackConversionBaseline`), the grid (`switchback_profile_plan`), and what `switchback_required_blocks_or_units` and `switchback_minimum_detectable_effect` do when given a pilot. Described only as far as results here depend on it: how a plan compiles to a level, side and null (`decisions`; §4.1), how a dataframe is reduced to period totals (`switchback`, `pilot/switchback-method.md` §1), the closed forms, the schedule-refusal chance and `SwitchbackPowerResult` for other baselines (`sbplan`), the deep Student-t tail (shared; §12.2). There is no warehouse path.

**Notation.** `K` positions per cycle; treatment arms `a` with `m_a` treated positions per cycle; `m_0 = K - sum m_a` control positions. A **replicate** is what is independent: a store (all its cycles) when each store-cycle draws its own order, a block (the whole roster) when the roster shares one schedule. `n` replicates in a simulated study, `g` cycles inside a store (`g = 1` for a block), `R` replicates in the pilot, `C` cycles per store in the pilot, `S` stores on the roster. `F(x)` is the exact rational value of a float and `D(x)` the rational of its shortest decimal form (`0.1 -> 1/10`; an integer or rational is itself) (`dt:51-57`). `fl` rounds to the nearest float, `dn`/`up` to the neighbouring float below/above unless exact (`uc:53-66`). `next(x, y)` is the next float after `x` towards `y`. `t_q(tail, nu)` is the upper-tail Student-t quantile (§12.2). All constants: 262,144 windows, 4,096 cells, 512 studies a batch, 100 redraws, 4,096 tabulated arrangements (`pf:68-69`, `pf:517-521`, `pf:1482`, `draw:34`); search: 256, 1,024 and 4,096 studies, ratio 1.10, multiples 1.05 and 1.15, error 0.05, seed 0, 1,000 stores, 8 times the pilot, 16 doublings, smallest size 2 (`se:61-73`).

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "If no size up to the search's limit reaches it, the status is `ceiling_reached`" (`guide:687-689`, `refdoc:946-949`); the result prints "No size up to 16 blocks reaches the target power" (`res:442-445`) | One pass of 256 studies at the limit decides, with no bounds (`se:411-425`). A limit that does reach the target can be reported as not reaching it, and a limit passed by luck is reported as `not_attained` or `undecided` instead of `ceiling_reached` | ran: saved `directed.ceiling_by_luck` (target 0.72: `ceiling_reached` at 16 blocks, while a 16,384-study grid at 16 blocks has power 0.747, `attained`), `directed.size_not_attained` (limit passed in stage one, power 0.650 there against a target of 0.668); §9.6 for how often a seed decides it |
| "The answer is accurate to about ten percent" (`guide:683`) | The bracket is within ten percent; the answer is the first of up to three sizes above it whose lower bound clears the target, so it also depends on the fixed seed | ran under 40 seeds: §9.6 |
| "Every simulated study counts, including schedules that leave a position without control" (`guide:678-679`, `refdoc:1022`) and "Each draw is redrawn until every control-arm pair has support, up to 100 attempts" (`refdoc:1057-1060`) | Both hold, for different designs: one treatment group is drawn once and an unusable schedule counts as a miss (`pf:1490-1500`); several arms are redrawn up to 100 times (`pf:625-649`). The schedule tool redraws both (`fsch:135`) | ran: saved `doc.five_blocks_one_control` (2 arms, 3,023 of 3,125 unusable), `random.draws_by_law` |
| "An MDE query reports the first representable favorable absolute effect, including the null itself" (`refdoc:1189-1192`) | True of the closed form only. A pilot's answer is the smallest of at most three simulated effects (§6.5) | ran: saved `smallest.trajectory` |
| The Monte Carlo error "must be strictly between zero and one" (`pf:1619-1622`) | Values so small that the per-tail share rounds to zero refuse too: `5e-324` on one cell (`pf:931-937`) | ran: saved `option.mc_error.5e-324` |
| A `SwitchbackProfilePlan` checks that its limits "match the counts and the full declared grid" (`pf:1110-1113`) | Its seed, cycles, target power, admission failures and pilot can be edited and it still loads (§5) | ran: saved `state.saved_grid`, `state.saved_answers` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on today's package). Numbers 1 to 12 are the reference lane's, checked again here; 13 to 18 are new.

1. **Totals near 1e300, or near 1e-320, make every study a decision failure.** The squared spread leaves the float range, power reads 0 and the size search answers `ceiling_reached` with the advice to plan more stores (saved `edge.near_overflow.1e300`, `.tiny_1e-320`).
2. **A large common offset changes the smallest effect.** The first effect step is computed from rounded levels (§6.4) although the simulation is exact: at 1e30 the size is unchanged, the smallest effect is not (saved `edge.large_offsets.1e30`, `directed.effect_step_at_target`).
3. **Perfect separation never rejects.** Untreated risk 0 and effect +1 give every study a zero standard error, so power is 0 (saved `edge.no_variance.conversion_always_differs`, `grid.conversion_risk_ends`).
4. **The effect search assumes power rises to one with the effect.** Where few schedules are usable it levels off below one, and near that level the bracket is noise: four shared blocks at target 0.5 give 1,785 to 1,904 on data with a spread of a few units (saved `smallest.no_answer.short_shared_4_target_0.5`).
5. **An effect ceiling talks about size** ("The search stops at this size") (saved `print.answers.effect_ceiling`).
6. **Uncoded errors from public input:** `OverflowError` from the smallest effect on totals beyond the float range; `TypeError` for a `target_power` that is not a number (searches only) and for `metrics=5`; `ValueError` for an unknown frame backend; `TypeError` for a grid without `sizes` or `effects` (saved `edge.near_overflow.integers_past_float_range.smallest`, `refuse.search_requests`, `refuse.rule.metrics_is_a_number`, `backend.grid_frames`, `refuse.grid_requests`).
7. **One hazard, two codes.** A per-store coin-flip conversion pilot refuses as `power.switchback.plan` from the grid and `power.switchback.baseline` from the searches; building it is accepted (saved `refuse.grid_requests.coin_conversion_unit`, `refuse.search_requests.size_coin_conversion_unit`, `baseline.specified`).
8. **Codes that name the wrong argument.** A NaN or infinite `target_power` or `mc_error` refuses under `power.switchback.delta`; an `mc_error` of 1.0 refuses with field `target_power` (saved `option.target_power.nan`, `option.mc_error.1.0`).
9. **`mc_error = 5e-324` refuses** (table above).
10. **A saved grid or answer accepts edits** that contradict it (table above, §5).
11. **A several-arm pilot built by hand accepts one shared `delta_ref`;** `from_pilot` refuses it (saved `refuse.baseline_declarations.delta_ref_scalar_several_arms`, `refuse.pilot_arrays.delta_ref_scalar_several_arms`).
12. **A single arm given by name (`{"B": 2}`)** is accepted when built by hand and refused by `from_pilot`; the grid and both searches refuse it only when the first study is drawn, so a size search at a zero effect still answers (saved `rule.several_arms_level.one_named_arm_dict`, `directed.named_single_arm`).
13. **The smallest effect fails uncoded at small levels.** Its first step takes a normal quantile at `1 - tail`, which is 1.0 once the tail is at or below `2^-54` (two-sided level about 1.1e-16): `StatisticsError`. The size search at the same level answers (saved `directed.small_levels.smallest_1e-16`, `.size_1e-16`).
14. **Three "different" effects can be one.** With a null of 1e17 neighbouring effects are 16 apart, so the three simulated steps are reported as the same effect three times (saved `directed.effect_lost_in_a_large_null`). Steps are made distinct, effects are not.
15. **A two-arm plan counts schedules the schedule tool would redraw** (third row of the table above), so it understates the power of a design drawn with that tool. With five blocks and one control position of five, 3.8% of single draws are usable (`5!/5^5`), so no effect reaches 4% power; the tool, which redraws up to 100 times, found a usable schedule for 197 of 200 seeds (ran, not saved).
16. **A hand-built pilot of one store or one block is accepted** although `from_pilot` needs two. Every simulated replicate is then the same store, so the differences between stores are missing from the power (saved `directed.one_replicate_pilots`).
17. **A coin-flip pilot, a wrong-sided effect outside [0, 1] and a design past the window budget all answer `not_attained`** when the effect is not favourable, because that test comes first (saved `directed.which_refusal_wins.size`).
18. **A search can say "no" when the answer is yes.** At the limit, one unlucky pass of 256 studies ends the search with "No size up to 16 blocks reaches the target power" although 16 blocks do (saved `directed.ceiling_by_luck`). Below the limit, an unlucky placement leaves all reported sizes short and the search does not look further up (`se:446-447`): 1 of 40 seeds on one pilot of ten (§9.6).

## 1. The data

### 1.1 A pilot

| Field | Rule | Cite |
|---|---|---|
| assignment | the law (fixed count, paired order), `K`, whether the roster shares one schedule, the window | `pf:77` |
| `metric`, `control_group`, `treatment_group` | text, at least one character; the two groups differ. With several arms the arms are those of the assignment, sorted, and `treatment_group` changes no number | `pf:78-80`, `pf:102-103`, `pf:133-141` |
| `roster` | store names: text, distinct, sorted, none blank after trimming | `pf:81`, `pf:104-107` |
| `cycles_per_unit` (`C`) | integer `>= 1`, not a boolean | `pf:82` |
| `delta_ref` | the fitted effect already removed; one finite number, or one per arm when several arms. Recorded; changes no planning number | `pf:83`, `pf:160-172` |
| **mean:** `profiles` | exact rationals, untreated: store x cycle x position, or block x store x position on a shared schedule | `pf:266`, `pf:268-285` |
| **conversion:** `untreated_risk` | a float in `[0, 1]`: the chance of any event in one retained window | `pf:344` |

A mean needs a fixed-count law; a conversion takes a fixed count or a paired order. `profiles` accept integers, floats (binary value), `Decimal`, `Fraction` and fraction text such as `"7/3"`.

### 1.2 From reduced arrays (`from_pilot`)

`observed` and `treated` are indexed store, cycle, position; `treated` is one 0/1 array, or one per arm when there are several arms. Values are kept as Python objects, so integers beyond `2^53`, `Decimal` and `Fraction` stay exact; a NumPy scalar becomes its Python value first (`pf:127-130`, `pf:195-198`).

Checks in order, each refusing (§7.2): the assignment; the form of `treated`; a one-arm mapping; rectangular arrays; coin law; shapes equal and `K` positions; roster length and text; indicators 0/1; no position in two arms; each arm's count per cycle; on a shared schedule all stores alike; at least two replicates; support (`pf:175-243`). **Support:** for a fixed count, over the independent draws (store-cycles, or blocks) every position the arm or the control ever holds must be held by both at least once; for paired orders the realized split must pass §2.3.

Then stores are sorted by name (`pf:244-252`), and `delta_ref` is read (`pf:160-172`).

- **Mean:** each total becomes `F(Y) - F(delta_ref of its arm)` for treated positions, `F(Y)` for control; a value that is not a finite number refuses (`pf:301-318`). On a shared schedule the first two axes swap.
- **Conversion:** values must be 0/1. The risk uses control windows only; `delta_ref` is checked and not removed (`pf:361-384`).
  - fixed count: `events in control windows / control windows`, one division;
  - paired order with control-first probability `p`: with `s_j`, `c_j` events and control windows at position `j`, `fl( (s_1 (1-p) + s_2 p) / (c_1 (1-p) + c_2 p) )` with `p = F(p)`, exact until the last step. This weights each window by the inverse of its position's control probability (`p` first, `1-p` second).

### 1.3 By hand

The constructors check the types and ranges of §1.1, then: distinct groups; roster; `delta_ref` keys when it is a mapping; for a mean, the law and the shape of `profiles` (`pf:100-110`, `pf:268-285`). A coin-flip conversion pilot, one store, and one block pass (defects 7, 16).

### 1.4 From an analysed experiment

`planning_baseline(experiment, reader, metric)` hands the reduced period totals (a conversion: 1 if any retained value is nonzero) and the realized labels to `from_pilot`, with `delta_ref` = the analysis's own point estimate for that arm (`sb:485-545`, `sb:573-656`): the mean over replicates of treated mean minus control mean (`pilot/switchback-method.md` §2.1). Recomputed from the reduced arrays for every frame call. A metric with a ratio or forecast adjustment, a missing outcome or one unit refuses in the `switchback` unit (saved `baseline.frame_unsupported`).

### 1.5 What rows and values count

Every array cell counts. There is no missing value: an absent, null or non-finite cell refuses. Retained steps are chosen before this unit sees the data.

## 2. One simulated study

`n` replicates of `g` cycles (`g = 1` on a shared schedule) at one effect per arm, judged by the rule of §4. `n`, `g` from a design: stores and cycles, or roster and blocks (`pf:1318-1336`).

**Unit of independence** the replicate. **Reference** Student t on `n - 1`. **Assumptions the documents state** (`refdoc:965-989`, `pguide:357-365`, `pguide:406-409`, `guide:676-681`, `guide:881-887`, module text `pf:1-17`): the pilot represents the replicates to come; the effect is a constant shift of every treated window; a store's cycles are interchangeable when the planned length differs from the pilot's; conversion windows are independent given arm, across stores too; no carryover after the discarded steps. Power is conditional on the pilot; the limits cover simulation error only.

### 2.1 Untreated values, mean

- shared schedule: a block is one row of `K` values, the mean over its stores of each position (exact);
- `n` replicates are drawn from the `R` pilot replicates with replacement;
- stores, `g = C`: a drawn store keeps its own `C` cycles in order;
- stores, `g != C` (longer or shorter): each of its `g` cycles is one of that store's own `C` cycles, whole, with replacement (`pf:1464`, `pf:1471-1477`).

Contrasts use differences within a row only, so any constant may be subtracted from a row first (`pf:791-797`).

### 2.2 The replicate contrast

- **Mean, one treatment group** (`pf:831-842`): with `T` the sum over treated positions and `A` over all positions of the replicate's `g` rows, `x_i = delta + (K T - m A) / (g m (K - m))`.
- **Conversion, fixed count** (`pf:862-866`): the same with 0/1 values and no `delta` (the risks hold it). On a shared schedule the rows are the `S` stores of the block: `g` is `S` here.
- **Several arms, arm `a`** (`pf:652-672`): only positions held by `a` or by control: `K_a = m_a + m_0`, `A_a = A - (sum over other arms)`, `x_i = delta_a + (K_a T_a - m_a A_a) / (g m_a (K_a - m_a))`.

  All three are "treated mean minus control mean", averaged over the rows of the replicate.
- **Conversion, paired order** (`pf:867-882`): `d = y_2 - y_1` in a row. With `a_i` the sum of `d` over control-first rows and `c_i` the sum of `-d` over treatment-first rows, `x_i = fl( a_i / (2 g p) + c_i / (2 g (1 - p)) )`, `p = F(p)`, rounded once. If `1/(2p)` (or `1/(2(1-p))`) is beyond the float range, a study in which that order occurs is a decision failure.

### 2.3 Which schedules can be analysed

- **Fixed count, one treatment group** (`pf:471-477`): every position must be treated in some draw and not in every draw, over the study's `n g` independent draws. Otherwise the study is an **admission failure**.
- **Paired order** (`pf:450-468`): `k` control-first draws of `N = n g`; the two-sided exact binomial p-value of `k` (SciPy's `binomtest(k, N, p)`) must be `>= 1e-6`; on a shared schedule also `0 < k < N`. With per-store orders a study with one order throughout can pass.
- **Several arms** (`pf:603-649`): control and every arm must each be mixed (held in some draw, not in all) at every position. The whole schedule is redrawn until it is, at most 100 times; a study still unsupported is an admission failure **for every arm**.

### 2.4 Test of one study, fixed count (`pf:686-729`, `uc:69-137`)

`xbar` and `M2 = sum (x_i - xbar)^2` are exact rationals; then

1. `M2 = 0` exactly: **zero standard error** if `fl(xbar)` is finite, else decision failure;
2. `v = fl(M2)`; beyond the float range, or 0 although `M2 > 0`: decision failure;
3. `s = sqrt(v) / sqrt(n-1) / sqrt(n)`, in that order;
4. `q = t_q(tail, n-1)`; `xbar - q s` and `xbar + q s` (exact) must both round outward to finite floats, whatever the alternative: else decision failure;
5. `z = fl( (xbar - F(null)) / F(s) )`, infinite when beyond the float range; `P = 2 T(-|z|)` two-sided, `T(-z)` greater, `T(z)` less, `T` the t distribution function on `n-1` (SciPy's `stdtr`);
6. **rejected** when `P < alpha` strictly.

If `q` does not exist (`alpha = 5e-324` two-sided, whose half is 0) every supported study is a decision failure (`pf:701-705`).

### 2.5 Test of one study, paired order (`pf:732-768`)

In floats, with `r = x_1`: `u_i = x_i - r`, `w = fsum(u)/n`, `point = fsum(r, w)`, `s = sqrt(fsum((u_i - w)^2)) / sqrt(n-1) / sqrt(n)`, `half = q s`. An end `point -+ half` that is not finite: decision failure; `s = 0`: zero standard error; else rejected when `point - half > null` (not for "less") or `point + half < null` (not for "greater").

### 2.6 Counting

Each supported study is, per arm, one of zero standard error, decision failure, rejected, or none of these. Admission failures count once per study. `power = rejected / studies`: **every** study is in the denominator (`pf:1490-1527`).

### 2.7 Size of one study

`windows = n x W x max(number of named arms, 1)` with `W = g K` for stores, `K` for a mean on a shared schedule, `S K` for a conversion on one (`pf:1262-1281`). More than 262,144 refuses with `cap` and `requested`.

## 3. Metric kinds

| Kind | Model | Estimator |
|---|---|---|
| mean of retained-window totals | whole pilot profiles plus a constant shift | §2.1, §2.2, §2.4 |
| conversion | independent 0/1 windows with risks `D(p0)` (control) and `D(p0) + D(delta_a)` (arm `a`); each must be in `[0, 1]`, exactly (`pf:437-447`) | §2.2, §2.4 or §2.5 |

`D`, not `F`: a risk of 0.1 with an effect of 0.9 is exactly 1. A metric declared as retention or quantile is planned as the pilot measured it: only a ratio refuses (ran: saved `refuse.rule.quantile_declared`). Ratio, forecast-adjusted and winsorized metrics have no pilot here. A forecast adjustment declared for the planned metric is dropped and the plain t reference used (`pr:163-174`; saved `rule.metric_declarations.planned_metric_adjusted_unit`).

## 4. The rule, the limits and the verdicts

### 4.1 Rule compiled from the plan (`pr:53-160`, `dec:619-741`, `dec:790-1000`, `comp:300-348`, `mod:1286-1319`, `mod:1754-1820`, `refs:17-27`)

| | no plan | primary | guardrail with `margin_abs = d` |
|---|---|---|---|
| level | 0.05 | greatest float `<= F(alpha) / (primaries x arms)` | the plan's `alpha`, **not** divided over arms |
| side | two-sided | the plan's | greater for "increase", less for "decrease" |
| null | 0 | 0 | `-d` for "increase", `+d` for "decrease" |
| role | `unassigned` | `primary` | `guardrail` |

`arms` is the number of named treatment arms, 1 if none. `metrics=None` declares the pilot's metric alone. Other metrics matter only through the number of primaries. A one-sided level must be below 0.5. `tail = alpha/2` two-sided, `alpha` one-sided. Reference label: `unit_t_approximation` for stores, `block_t` for blocks. **Search direction** (`gd:143-152`): downwards for "less", or two-sided with a declared "decrease"; else upwards.

### 4.2 Limits on power (`pf:931-954`)

For a level of error `e` over `cells` simultaneous statements, `tail = dn( F(e) / (2 cells) )`; zero refuses. For `h` rejections in `N` studies: `lower = B(h, N-h+1; tail)`, `upper = Bc(h+1, N-h; tail)`, the inverses of the regularized incomplete beta function and of its complement (SciPy's `betaincinv`, `betainccinv`), 0 at `h = 0` and 1 at `h = N`; then one float outward, kept in `[0, 1]`. (Clopper-Pearson 1934; Bonferroni over tails and cells.)

`cells` = sizes x effects x arms for a grid (all arms, also when effects are listed per arm); reported designs x judged arms for a search (`pf:940-943`, `se:237`).

### 4.3 Verdicts

One cell (`pf:1039-1043`): `attained` when `lower >= target`; else `undecided` when `upper >= target`; else `not_attained`. Over arms (`pf:1390-1397`): `not_attained` if any arm is, else `undecided` if any is, else `attained`. Scanning (`pf:1400-1407`): skip `not_attained`; the first `undecided` ends the scan with no value; the first `attained` is the answer; none: `not_attained`.

### 4.4 No interval, p-value or lift

The published numbers are powers with limits. `standard_error`, `mde_relative` and `relative_bounds_probability` are always null with reason `not_requested` (§6.6).

## 5. The grid, and what is saved

`switchback_profile_plan(pilot, plan=None, *, metrics, sizes, effects, target_power=0.8, repetitions=4096, seed=0, mc_error=0.05, cycles=None)` (`pf:1582-1686`).

- **Sizes** are sorted ascending. A size is stores (with `cycles` each, the pilot's by default) or blocks; `cycles` on a shared schedule refuses. `cycles` equal to the pilot's is stored as null.
- **Effects**: one sequence, kept in the order given, for every arm; or a mapping from every arm to its own sequence, whose sorted union is simulated (`pf:1359-1387`). At each effect **all** arms get it; an arm reports only the effects it listed.
- Cells are simulated effect by effect, sizes ascending within each (§9.2), and listed size by size, effects in stored order within each (`pf:1658-1672`).
- `grid_points(arm)`; `to_frame(backend)`: arms sorted, then that listing; columns `arm, units, cycles, effect, power, power_lower, power_upper, status`; the default library is pandas, else polars, else pyarrow (`lit:24-36`).
- `grid_size(delta, arm=None)`: scan the sizes with the joint verdict over the judged arms (§4.3) (`pf:1250-1259`).
- `grid_mde(n, arm=None)`: per arm, scan the effects from the null outward in the search direction, the null included; joint status over arms; the value is the one farthest from the null (`pf:1222-1248`).

**State.** Nothing is registered between calls. Pilots, grids and answers can be written to JSON and read back equal; exact totals are written as fraction text (`"7/3"`), numbers as JSON numbers. Reading back re-checks, in this order, else `power.switchback.result` (`pf:969-977`, `pf:1072-1113`):

1. unknown fields, types and ranges; per cell `failures + zero_se + decision_failures + rejected <= attempts` and `power = rejected/attempts`;
2. the pilot's metric is the rule's, no forecast, and the reference fits the grain (`power.switchback.plan`);
3. no `cycles` on a shared schedule; the reference label;
4. one cell per size and effect, in order, within the cap; sizes sorted and distinct, effects distinct;
5. per cell: a conversion's risks in range (`power.switchback.delta`); the arms, attempts and place in the listing; the limits recomputed from the counts equal the saved ones exactly.

A saved answer checks (`res:355-404`): each null has its reason and each value none; `n` and `df` null together; `df = n - 1` unless the answer counts cycles; `mde_abs = delta`; no `mde_relative`. Not checked: §"defects" 10. Refusals keep class, code and context through pickle and deep copy.

## 6. The searches

`required(delta, pilot, plan, ...)` (`se:364-447`) and `smallest(n, pilot, plan, ...)` (`se:526-631`), reached from the two public calls when they are given a pilot (`pl:193-202`, `pl:278-288`). Both have no public seed.

**Judged arms**: the one named by `arm`, else all. **Placement power** at a design: the smallest `rejected / studies` over judged arms; "reaches" means `>= target` (`se:131-140`). All arms are simulated even when one is judged.

### 6.1 Axis and limit of the size search

| Given | Size counts | Design at size `x` | Limit |
|---|---|---|---|
| nothing | `units` | `x` stores, `C` cycles | 1,000 |
| `cycles=c` | `units` | `x` stores, `c` cycles | 1,000 |
| `units=u` | `cycles` | `u` stores, `x` cycles | `8 C` |
| shared schedule | `blocks` | the roster, `x` blocks | `8 C` |

The window budget at one step of the axis gives `floor(262144 / windows per step)`; when smaller than the limit it replaces it. The limit is `window_budget` in that case, else `search_bound`; never below 2 (`se:402-406`, `pf:1292-1303`).

Before any draw: if a judged arm's effect is at the null or on the side a one-sided test does not look at (exact comparison, `se:319-325`): `not_attained`, reason `non_favorable_effect`. Then size 2 must fit the budget.

### 6.2 Placing the size (stream 1)

1. Sizes `2, 4, 8, ...`, the last one the limit itself, 256 studies each, until one reaches the target. That one is `high`, the one before it `low` (null when size 2 reaches it). None: `ceiling_reached`.
2. While `high > max(low + 1, ceil(1.1 low))`: `mid = floor((low + high)/2)` at 1,024 studies; reaching moves `high`, else `low` (`se:450-460`). `1.1 low` is the float product.

### 6.3 Reporting (stream 2)

Sizes `high`, then `max(previous + 1, ceil(1.05 high))`, then the same with `1.15`, stopping at the first above the limit (`se:463-471`). 4,096 studies each; limits at error 0.05 over these sizes and the judged arms. The answer is the smallest size whose joint verdict is `attained`. Otherwise no size; the status, power and limits are those of the size with the largest hardest-arm power (the smallest such size on a tie).

### 6.4 Smallest effect: first step (`se:478-512`)

`step = (z(1 - tail) + z(target)) x sigma x sqrt(2 / (replicates x rows x f))`, in floats, `z` the normal quantile (`statistics.NormalDist().inv_cdf`), and 1.0 when that is not finite and positive.

- `f` = the fewest positions any arm or the control holds in a cycle (1 for paired orders), at least 1;
- `replicates x rows`: stores x cycles; blocks x 1 for a mean; blocks x `S` for a conversion;
- mean: levels as floats (block means over stores first on a shared schedule), centred on each row's mean, `sigma = sqrt(mean(centred^2) x K / (K - 1))`, the mean over all cells by NumPy (§11.2);
- conversion: `sigma = sqrt(p0 (1 - p0))`, or 0.5 when that is 0.

**Cap** for a conversion (`se:515-523`): `fl(1 - D(p0) - D(null))` upwards, `fl(D(p0) + D(null))` downwards, moved down by floats until `D(p0) + D(null + sign x cap)` is in `[0, 1]`. A cap `<= 0`: `not_attained`, reason `effect_outside_domain`, before any draw. The first step is at most the cap.

### 6.5 Placing and reporting the effect

The effect at a step is `fl(null + sign x step)`, the same for every arm. Stream 1:

1. 256 studies at the first step. If it reaches the target, halve up to 16 times while the half still reaches it: `high` is the last that did, `low` the one that did not (null after 16). If not, double (never past the cap) up to 16 times until one reaches it; `low` is the one before. None: `ceiling_reached` with limit `null + sign x step`, kind `effect_domain` at the cap, else `search_bound` (`se:583-612`).
2. While `high > 1.1 low`: `mid = (low + high)/2` at 1,024 studies.
3. Stream 2: 4,096 studies at each distinct value of `high`, `1.05 high`, `1.15 high` (capped), ascending; the answer is the first joint `attained`, as in §6.3.

### 6.6 The result (`se:263-315`)

| | attained | not attained or undecided | ceiling | not favourable / outside domain |
|---|---|---|---|---|
| `power`, `power_lower`, `power_upper` | hardest judged arm at the answer | hardest arm at the best design | null | null |
| `admission_probability` | `(4096 - admission failures)/4096` at that design | same | null | null |
| `points`, `bracket` | all reported designs; (`low`, `high`) | same | empty; null | empty; null |
| `limit`, `limit_kind`, `route` | null | null | set | null |

`hardest` = the smallest power, the first arm on a tie. In a size search `delta` is the effect asked for (null with reason `given_per_arm` when a mapping was given and no arm named), `n` the answer, `df = n - 1`, or stores minus one when `n` counts cycles. In an effect search `n` and `df = n - 1` are as given and `delta = mde_abs`. `assumption`: `independent_windows` for a conversion; `resampled_cycles` when stores run another number of cycles than the pilot's; else `pilot_cycles` (`pf:1306-1315`). Without an answer it is taken at the best size, at the limit after a ceiling, at size 2 when not favourable.

**Reasons for a null:** `unattained` (no answer; also power after a ceiling), `non_favorable_effect`, `effect_outside_domain`, `given_per_arm`, `not_requested`.

## 7. Refusals

All `InvalidRequestError` unless said. Code column: `X` stands for `power.switchback.X`. Kind: A wrong argument, D bad data, U unsupported, R out of range. V: protects statistical validity; H: input hygiene. All rows **ran** unless marked. The context always has `field`, `value`, `constraint` (what must hold) and `route` (what to do); some a `reason`.

### 7.1 Grid, in the order they are checked

| # | Condition | Code; field (reason) | Kind | |
|---|---|---|---|---|
| 1 | not one of the two pilots | `baseline`; baseline | A | H |
| 2 | the plan: §7.4 | | | |
| 3 | pilot and rule do not fit: per-store coin law | `plan`; plan | U | V |
| 4 | `cycles` on a shared schedule | `size`; cycles (`size_axis_unsupported`) | A | V |
| 5 | `cycles` not an integer `>= 1` (booleans, floats and text are not integers) | `n`; cycles | A | H |
| 6 | the control named as a treatment arm (several arms) | `baseline`; assignment (`control_as_treatment`) | A | V |
| 7 | `target_power`, then `mc_error`, not a finite int or float | `delta`; that name | A | H |
| 8 | either not in `(0, 1)` | `target_power`; target_power | R | V |
| 9 | `repetitions` not an integer `>= 1`; then `seed` not an integer `>= 0` | `n`; that name | A | H |
| 10 | `sizes` has no length | `n`; n | A | H |
| 11 | `effects` is text, bytes or has no length; more than 4,096; an entry not a finite int or float | `delta`; effects | A | H |
| 12 | `effects` a mapping with one group; keys not exactly the arms; an arm's list empty or repeating | `delta`; effects | A | H |
| 13 | sizes x effects x arms not in 1 to 4,096 | `n`; n (`cap`, `requested`) | R | H |
| 14 | a size not an integer `>= 2` | `n`; sizes | A | V |
| 15 | the largest size past 262,144 windows | `n`; n (`cap`, `requested`) | R | H |
| 16 | `repetitions > 2^53` | `n`; repetitions | R | H |
| 17 | a repeated size or effect | `result`; result | A | V |
| 18 | a conversion risk outside `[0, 1]` | `delta`; untreated_risk/delta | R | V |
| 19 | the per-tail error rounds to 0 | `result`; mc_error | R | V |
| 20 | when drawing: a shared coin law; a single arm given by name | `baseline`; assignment.sequence.scheme, or assignment (`per_arm_counts`) | U | V |

Questions to a finished grid: an unknown arm (`arm`; `unknown_arm`), no arm named with several (`grid_points` only, `arm`; `several_arms_need_arm`), an effect or size not on it (`delta`; `n`). The arm is checked before the effect; the size before the arm (read).

### 7.2 `from_pilot`, in order (all `baseline`; baseline, kind D, unless said)

not an assignment (A) · `treated` not in the form the arms need (field treated, A) · one arm given by name (field assignment, `per_arm_counts`, U) · arrays not rectangular · coin law (field assignment.sequence.scheme, U) · shapes · `roster`: text, wrong length or non-text entries (code `roster`) · indicators not 0/1 · two arms at one position · counts differ from the design (V) · stores differ on a shared schedule (V) · fewer than two replicates (V) · a position never held by both labels, or an order split below 1e-6 (V) · `delta_ref` not finite or keyed wrongly (code `delta`, A) · a total that is not a finite number, or a conversion value not 0/1 · then the checks of §7.3.

### 7.3 Building by hand

`delta_ref` not finite (`delta`) wins over every other field fault (ran with an unknown field); a field missing, unknown, of the wrong type, out of range or too short: `model.field.*` naming the field (A or D, H); then control = treatment (`baseline`); roster unsorted, repeated or blank (`roster`); `delta_ref` keys (`delta`); a mean with a coin law, or with paired orders (`baseline`, U, V); profile shape (`baseline`).

### 7.4 The plan (`pr:53-145`; the last group belongs to `decisions`)

In order: not an `AnalysisPlan` (`plan`; plan, `not_a_plan`) · a metric other than the pilot's named without a type (`plan`; metrics, `metric_type_required`) · the pilot's metric not declared (`baseline`; metric, `metric_not_in_plan`) · declared as a ratio (`plan`; plan, `metric_kind_mismatch`) · then the compiler: a `q` other than 0.10, a per-metric override, a relative margin, sequential inference, a secondary metric, a repeated metric (`CapabilityError`, `source.frame.switchback.plan`, reasons `multiplicity_q`, `unsupported_plan_override`, `relative_margin`, `unsupported_inference`, `family_inference`, `duplicate_metric`; also `view_multiplicity`, **read**) · a metric the plan names but `metrics` does not declare (`plan`; metrics, `plan_metrics_undeclared` when `metrics=None`, else `plan.metrics.unknown`) · a guardrail without a direction or margin (`plan.guardrail.direction`, `plan.guardrail.margin_required`) · a one-sided plan against a primary's declared direction (`plan.primary.alternative_direction`) · a one-sided level `>= 0.5` (`decision.arm_decision.one_sided_alpha`).

### 7.5 The searches, in order

| Size | Smallest effect |
|---|---|
| pilot type (anything else goes to the closed forms) · plan · `target_power` not in `(0, 1)` (`target_power`) · unknown `arm` (`arm`, `unknown_arm`) · `units` or `cycles` on a shared schedule, both together (`size`) · a fixed `units < 2` or `cycles < 1` (`n`) · effect: not finite, or keys not the arms (`delta`) · **not favourable: an answer, not a refusal** · size 2 past the budget (`n`) · on the first study: risk outside `[0, 1]` for **any** arm (`delta`), coin law or named single arm (`baseline`) | pilot type · plan · `target_power` · `arm` · `n < 2` (`n`) · `cycles` on a shared schedule (`size`) · `cycles < 1` (`n`) · past the budget (`n`) · **no effect inside `[0, 1]`: an answer** · on the first study: coin law, named single arm (`baseline`) |

Which one wins was run for 54 pairs of faults, three of which end in an answer: saved `directed.which_refusal_wins`.

**Guards no input reaches** (read): a per-arm law with no counts (`pf:578-585`), limits that contradict the observed rate (`pf:952-953`), a split whose p-value and accepted range disagree (`pf:458-462`), two paired cases (`pf:749-750`, `pf:474-475`).

## 8. Missing data

None is carried. A missing outcome refuses before a pilot exists (`switchback` unit), an absent, null or NaN array cell refuses in `from_pilot`. Nothing is counted as zero.

## 9. Random draws

Everything is drawn from NumPy's PCG64. The order below decides every count. It was proved twice: with NumPy's generator, and with one written in plain Python from §9.5 (no `numpy.random`), both of which reproduce the saved counts exactly (report, "draws").

### 9.1 Streams

- **Grid:** one generator, `Generator(PCG64(seed))`, for the whole grid. It is never restarted, so a cell's draws depend on the cells before it.
- **Search:** `SeedSequence(0).spawn(2)`; the first child places (stream 1), the second reports (stream 2) (`se:246-248`). Both start afresh at every call and run on through its designs.

### 9.2 Order of the grid's cells

For each effect in stored order (as given; sorted when given per arm), for each size ascending: all `repetitions` studies (`pf:1652-1671`).

### 9.3 Order inside one cell

Studies are drawn in **batches** of `B = min(512, floor(262144 / windows of one study))`, the last one smaller (`pf:1482-1488`). `B` is part of the result: with 256 instead, other counts come out. For a batch of `b` studies:

1. **Schedules** of the whole batch, for study, replicate, cycle in that nesting (last fastest):
   - *fixed count, one treatment group:* the row `[1 x m, 0 x (K-m)]` is shuffled for each cycle: `rng.permuted(array of shape (b, n, g, K), axis=-1)`;
   - *paired:* `b n g` coins (§9.4) with chance `F(p)`; heads is control-first;
   - *several arms:* up to 100 rounds; each round draws schedules for the studies still without support, in study order, tests them (§2.3) and keeps the good ones. A round for `j` studies needs `N = j n g` arrangements, `W` = number of distinct arrangements:
     - `W <= 4096`: read `N + 16` 64-bit words, drop those `>= floor(2^64/W) W`, and read `missing + 16` more until there are `N`; use the first `N`, each `mod W`. The surplus words are lost;
     - `W > 4096`: read words in blocks of 4,096 and use them one by one with the same rejection; the rest of the last block is lost at the end of the round.
2. **Mean:** `rng.integers(R, size=(b, n))`, the pilot replicate of each; then, only when stores run another number of cycles than the pilot's, `rng.integers(C, size=(b, n, g))`. Studies left without support draw too.
3. **Conversion:** for each distinct treated risk, in the order its first arm appears (arms sorted): one coin for every window of the arms with that risk, in the order study, replicate, row, position; then one coin for every other window at the control risk. On a shared schedule the rows are the stores of the block.

`rng.integers(1, ...)` and coins with chance 0 or 1 read nothing (ran: saved `directed.one_replicate_pilots`, `grid.conversion_risk_ends`).

### 9.4 A coin and an arrangement

- **Coin** with rational chance `c = u/v` strictly between 0 and 1 (`pf:486-499`): one 64-bit word `w` (`bit_generator.random_raw`), heads when `w < floor(2^64 u / v)`. When `w` equals that number and the division left a remainder `r`, toss again with chance `r/v` (1 in `2^64`; read, not run).
- **Arrangement** number `i` in `0..W-1` (`draw:98-112`, `draw:178-198`): arms in sorted order, each choosing its `m_a` positions among those still free; the control takes the rest. For arm `a`, `digit = floor(i / after)`, `i <- i mod after`, `after` = the number of ways to place the later arms and the control; `digit` is the rank of the chosen subset in lexicographic order. `W = K! / (m_0! prod m_a!)`. The control's name plays no part.

### 9.5 NumPy's part, step by step

For an implementation that does not call NumPy, or a NumPy that changes. Sources: NumPy 2.5.4's `bit_generator.pyx`, `_generator.pyx`; O'Neill 2014 (PCG); Lemire 2019.

1. **Seeding.** The seed as 32-bit words, least significant first; a spawned child pads them with zeros to 4 and appends its number (0 or 1). `hash(v)`: `v ^= h; h *= M; v *= h; v ^= v >> 16`, all mod `2^32`, `h` carried on. `mix(x, y)`: `r = 0xca01f9dd x - 0x4973f715 y; r ^= r >> 16`. With `h = 0x43b0d7e5`, `M = 0x931e8875`: fill a pool of 4 with `hash` of the first four words (0 when absent); for each source `i` and target `j != i`, `pool[j] = mix(pool[j], hash(pool[i]))`; for each further word and every `j`, `pool[j] = mix(pool[j], hash(word))`. Output 8 words `hash(pool[0..3], twice round)` with `h = 0x8b51f9dd`, `M = 0x58f38ded`; pairs, low word first, give four 64-bit words `a, b, c, d`.
2. **PCG64.** `inc = 2 (c 2^64 + d) + 1`; `s = (inc + a 2^64 + b) A + inc` with `A = 0x2360ed051fc65da44385df649fccf645`, mod `2^128`. A 64-bit word: `s = s A + inc`, then `(high ^ low)` of `s` rotated right by its top 6 bits.
3. **32-bit halves.** `integers` and `permuted` use halves: a new word gives its low half first and keeps the high half for the next request. The kept half survives across calls and cells; `random_raw` neither uses nor clears it.
4. **`integers(H)`**, `H > 1` (Lemire): `t = half x H`; while `t mod 2^32 < (2^32 - H) mod H` draw again; result `t >> 32`.
5. **`permuted`** of a row of `K`: for `i = K-1` down to 1: `j` = a half masked to the bits of `i`, redrawn while `> i`; swap entries `i` and `j`.

### 9.6 What another seed would move

The grid's seed is public; the searches' is not. Measured with the note's engine: 40 seeds each.

| Search (pilot of the reference script) | Seed 0 | Answers over 40 seeds (count) |
|---|---|---|
| stores for +0.5 | 80 | 80 (30), 83 (3), 84 (3), 88 (4) |
| stores for +1 | 22 | 21 (2), 22 (32), 23 (6) |
| stores for +2 | 8 | 7 (20), 8 (20) |
| cycles for +1 with 6 stores | 26 | 26 (37), 28 (3) |
| blocks for +1, shared | 76 | 74 (2), 76 (18), 79 (1), 80 (15), 83 (3), none (1, `undecided`) |
| blocks for +2, shared | 20 | 20 (28), 21 (8), 22 (4) |
| stores for +2, three arms | 11 | 11 (40) |
| the guide's pilot, +6 | 15 | 15 (8), **16 (32)** |
| conversion, fixed count, +0.2 | 12 | 12 (40) |
| conversion, paired, +0.2 | 40 | 40 (15), 42 (19), 44 (5), 46 (1) |
| smallest effect, 12 stores | 1.398 | 1.398 to 1.476, sd 2.2% |
| smallest effect, 24 blocks | 1.844 | 1.807 to 1.844, sd 0.3% |
| the guide's pilot, 48 blocks | 2.166 | 2.166 to 2.222, median 2.222, sd 1.2% |
| smallest effect, three arms, 10 stores | 2.062 | 2.062 to 2.258, sd 1.4% |
| smallest effect, conversion, 30 stores | 0.1215 | 0.120 to 0.1315, sd 1.9% |

- **Sizes** move by one step of a small answer and by up to about 15% of a larger one (40 to 46); effects by 0.3% to 2.2% (sd), 10% at most. The guide's own "15 blocks" is what 8 of 40 seeds give.
- **Reported power** varies more than its simulation error, because it belongs to whichever size was chosen: 0.815 to 0.90 across seeds. At one fixed design its standard deviation is `sqrt(p(1-p)/4096)`, at most 0.8 points.
- **Verdicts at the search's limit** are close to a coin toss when power there is near the target. At 16 blocks (power 0.744, 40,000 studies) and target 0.72: `attained` 30, `ceiling_reached` 8, `undecided` 2; at target 0.70: 39 and 1 `ceiling_reached`; at 0.74: 4, 18 and 18.
- **Grid counts** move by the binomial amount: over 40 seeds the standard deviation of power at 0.54 and 0.83 was 0.024 and 0.019 with 512 studies (theory 0.022, 0.017), 0.0084 and 0.0051 with 4,096 (0.0078, 0.0059). At 512 studies the verdict at power 0.83 was `attained` 14 times and `undecided` 26; at 4,096 always `attained`.

Never moved by a seed: refusals, `non_favorable_effect` and `effect_outside_domain` answers, limits (`limit`) and their kinds, the first effect step, the rule, the pilot.

## 10. Notes and diagnostics

No warning or advisory is ever emitted (every saved call records none).

| Field | Meaning |
|---|---|
| `admission_failures` | studies whose schedule could not be analysed (§2.3) |
| `zero_se` | per arm, supported studies whose replicates all agree |
| `decision_failures` | per arm, supported studies whose test cannot be held in floats |
| `status`, `limit_kind`, `assumption` | §4.3, §6.1, §6.6 |

**Printed answer** (`res:410-498`): `SwitchbackPowerResult(`, then lines indented by two, then `)`. The answer (`answer: 14 units, each running 14 cycles`; `32 blocks`; `28 cycles per unit, with 8 units`; `smallest effect: 0.509 in orders, with ...`, three significant digits) or `none.` and why; `power: 86% (85% to 88% allowing for simulation error)`, with `, for the hardest arm to detect` when several arms were judged; `assumes: ...`; `next step: ...` after a ceiling. Percentages have no decimals.

**Route after a ceiling** (`se:79-102`): stores: run a longer pilot or plan with more stores; blocks: run a longer pilot, or simulate more blocks with the grid (only the longer pilot when the window budget set the limit); then what the limit means: it bounds the search, not the designs; past the budget use an external simulation; or no difference inside `[0, 1]` reaches the target.

## 11. Numerical care that changes outputs

### 11.1 What plain floats would change

One step at a time replaced by its plain form, all calls recomputed:

| Step (§) | Plain form tried | What moves |
|---|---|---|
| `D` for risks and effects (3) | `F` | `0.1 + 0.9` is above 1 and the grid refuses: `grid.conversion_risk_ends.decimal_risk_sum`. A cap moves by one rounding (9e-16) |
| exact profiles (2.1) | levels as floats | totals beyond `2^53` or with an offset of 1e30 lose the data: `edge.large_integers` (power 0.17 read as 0.03 or 0), `edge.large_offsets`, `directed.effect_step_at_target` (smallest effect 1.15 read as 0.22); totals past the float range fail: `edge.near_overflow`, `edge.no_variance.same_huge_profile_every_store`; an effect of 1e300 swallows the data. **Ordinary data:** the next row's fault |
| exact moments (2.4) | float mean and standard deviation of the `x_i` | **ordinary data:** a study whose replicates agree exactly gets a standard error of about 1e-16 instead of 0 and counts as a rejection. Seen at 3 replicates, and once at 7: power up by 1 to 3 studies in 4,096 (`smallest.trajectory.unit_3`, `size.target_power.5e-324`, `size.conversion.fixed_unit_down`, `directed.placement_at_target`) and by up to 2 in 200 (`random.draws_by_law`). Otherwise only the ends of the float range |
| `z` rounded once from the exact difference (2.4) | `(float mean - null) / s` | nothing |
| paired contrast rounded once (2.2); `fsum` (2.5) | float products and sums | nothing, nothing |
| level split rounded down (4.1); tail rounded down (4.2) | plain division | nothing, nothing |
| limits one float outward (4.2) | not moved | 3,813 limits by one float (2.2e-16); a grid saved by one version is then refused by the other |
| coin by whole 64-bit words (9.4) | `rng.random() < p` | nothing: a NumPy double reads one word and keeps its top 53 bits, so a coin differs with chance below `2^-52` |

So, for data inside the engineering standard's range, float64 needs one care: a spread that is exactly zero must be recognised as zero. Working in whole numbers (`K T - m A` before dividing) does it for whole-number totals; a relative floor on `M2` is the general form. The rest can go at step 10, with the outward float on the limits a choice.

### 11.2 Library routines the last digits depend on

`betaincinv`, `betainccinv` (every power limit), `stdtr` (decisions only), `ndtri` (large degrees of freedom only), `binomtest` (paired splits), all SciPy 1.18.1; `NormalDist.inv_cdf` and NumPy's `mean` (the first effect step, hence every digit of `bracket` and `mde_abs`): the mean over all cells of `centred^2` is NumPy's pairwise sum over the array in store (block), cycle, position order; row and roster means are NumPy's along that axis. NumPy 2.5.4's PCG64 stream decides every count. Nothing here uses an iterative solver of its own.

### 11.3 Values that are rounding noise around zero

None. Powers are ratios of integers; a lower limit is exactly 0 or at least 1.6e-5 (1.6e-14 with a tiny `mc_error`). The only other saved floats below 1e-9 in size are inputs, levels and the schedule-refusal chances of the `sbplan` unit.

## 12. Published procedures

### 12.1 Sources

Clopper and Pearson (1934) limits with a Bonferroni share (§4.2). One-sample t test on replicate contrasts (§2.4, §2.5). Exact two-sided binomial test by the "as or less likely" rule, as SciPy has it (§2.3), with the floor 1e-6 shared with the analysis. Resampling whole clusters: replicates are drawn with replacement, and cycles within a store when the length changes (a two-level bootstrap; the documents name no source). Uniform schedules: Fisher-Yates shuffles; Lehmer-style unranking of a multiset arrangement with rejection to remove modulo bias (§9.4). The two-stage search is the package's own; the constants are choices for speed (256, 1,024) and precision (4,096: a standard error of at most 0.8 points).

### 12.2 The Student-t quantile `t_q(tail, nu)` (`tq:19-64`)

Here `nu = n - 1 >= 1`. (1) `z = -ndtri(tail)`; return `z` if `0.5 (-log1p(-0.5/nu) + z (z/(nu - 0.5))) <= 2^-55`. (2) If `2 tail` is at least the smallest normal float: `x = betaincinv(nu/2, 1/2, 2 tail)`, `y = betainccinv(1/2, nu/2, 2 tail)`, return `sqrt(nu) sqrt(y) / sqrt(x)`. (3) A subnormal `2 tail` needs the deep-tail forms of the shared code; `pilot/features/logged_policy/method.md` §12.2 states them. In this feature (3) matters only through "is `q` finite": with such a level nothing is rejected (ran: saved `directed.small_levels`). A one-sided level is below 0.5, so `tail < 0.5` always. For a fixed count `q` enters only step 4 of §2.4; for paired orders it decides.

## 13. Result fields

**Grid:** `baseline`, `procedure` (metric, role, alternative, null_abs, alpha, preferred_direction, reference, forecast_column = null, family, inference), `reference`, `sizes`, `effects`, `repetitions`, `seed`, `mc_error`, `target_power`, `cycles`, `power_kind`, `interval_method` (constants), `points`.

**Point:** `n` size · `delta` effect · `attempts` studies · `admission_failures` · `zero_se`, `decision_failures`, `rejected` · `power` · `power_lower`, `power_upper` · with several arms these last six per arm under `arms`. A `GridPoint` adds `arm`, `status`, `units`, `cycles`.

**Selection:** `status`, `value` (size or effect, null unless attained).

**Search answer:** `n`, `df`, `delta`, `mde_abs`, `power`, `power_lower`, `power_upper`, `admission_probability`, each null's `*_unavailable_reason`, `status`, `bracket`, `points`, `size_axis` (null for an effect search), `assumption`, `limit`, `limit_kind`, `route`, `baseline`, `procedure`, `power_kind` (§6.6); `standard_error`, `mde_relative`, `relative_bounds_probability` always null.

## 14. A proposed clean design

The structure passed from "read the data" to "compute", replacing two pilot classes:

```
Pilot                    frozen; made by from_data, or by hand
  law, control, arms     the switchback unit's Law
  units, cycles          the roster; cycles per unit
  profiles | rate        replicate x row x position, untreated; or the untreated risk
```

`simulate(pilot, rule, units, cycles, effect per arm, studies, rng) -> Counts` is the only thing that draws; the grid and both searches are loops around it.

| Module | Holds | Statements in the proof engine | Lines (estimate) |
|---|---|---|---|
| `pilot.py` | reduce, checks, untreated values or risk (§1) | 222 | 230 |
| `simulate.py` | schedules, values, contrasts, verdicts, counts (§2, §9) | 381 (with the plain forms and planted changes) | 340 |
| `search.py` | placing, reporting, the two searches, the printed answer (§6, §10) | 287 | 300 |
| `grid.py` | limits, verdicts, the grid, its selections and re-check (§4.2, §5) | 287 | 270 |
| `types.py` | `Pilot`, `Counts`, `Point`, result, refusal codes | - | 110 |

About 1,250 lines against 2,390 today. Statements are measured on `notebased.py`; lines are a judgement from them. The rule of §4.1 (150 statements there) belongs to `decisions` and is not counted.

**Surface** (`pilot/API.md` journey 7 and its table of rarer tasks): `base = incr.Baseline.from_data(pilot, incr.mean("orders"), design=schedule)`, then `incr.sample_size(base, diff=2.0)`, `incr.mde(base, ...)`, and `incr.power(base, ...)`, which today refuses a pilot (`switchback_achieved_power`) and would be one cell of the grid. API.md has no word yet for: which axis is fixed (`units=`, `cycles=`), an effect per arm, a hand-stated rate, a power curve, the seed. Those need a ruling.

**What it would call in `pilot/incr/switchback/`** (run: 2,000 simulated studies over ten designs, judged one by one by its schedule checks, `estimate.fit` and `row.rows` through a `Panel`: 2,593 verdicts and 7 unusable schedules, none different from the engine's):

| Need | There | Use |
|---|---|---|
| the law and its arms | `types.Law` | as it is |
| which schedules are analysable | `schedule.unsupported_positions`, `numeric.split_p`, `SPLIT_FLOOR` | same rule, one study at a time; the simulator needs it over a batch of arrays |
| arrangement of rank `i` | `schedule._subset`, `_arrangements`, the end of `_cycle` | same procedure; make public. Its random words are SHA-256, the simulator's are PCG64: only the unranking is shared |
| contrast, spread, standard error, tail | `estimate._fixed`, `_paired`, `numeric.tail_exact`, `t_quantile` | same numbers; per study through `Panel` it is far too slow for 20,000 studies a search, so the simulator keeps an array form and a test holds it to these functions |
| the fitted effect and reduced totals | `panel.panel`, `estimate.fit(...).point` | builds the pilot |
| level, side and null from the plan | `row.procedures` | as it is |

A unit may not import another (common rule 7). So `Law`, `t_quantile`, `share` (the level split), `down`/`up`, `split_p`, the unranking and the plan's procedures must move to the core, or this unit be a module of `switchback`. **Recommended:** make it `incr/switchback/planning/`, since every row of the table is a switchback rule and `sbplan` needs the same ones.

**Asks of the core** (`pilot/incr/*.py`): the list above; `errors.py` to carry `cap` and `requested`; `planning.Plan` to hold a power interval, a status and a search limit, or this unit keeps its own result; `check_alpha`'s range `[1e-6, 0.5]` (drops saved levels 1e-300 to 1e-12 and 0.999) and planning's power range `[0.01, 0.9999]` (drops the end cases of `target_power`).

**Today's 2,390 lines** (measured by function): searches 560, simulator 516, grid with its stored types and re-validation 508, pilot 293, imports and small checks 140, docstrings 158, blank lines and comments between functions 215.

## 15. Today's known-truth checks (read, not run)

| Test | Truth | Check |
|---|---|---|
| `tpf:131-155` | all `5^5` schedules of five blocks enumerated: 120 usable | counts within 6 binomial standard errors, exact power inside the limits |
| `tpf:202-229` | equal-risk paired conversions: 512 outcomes enumerated, per store and shared | same |
| `tpf:232-254` | fixed-count conversion on a shared schedule, enumerated; the zero-hit limit in closed form | same |
| `tpf:429-464` | whole-store resampling, enumerated over stores and schedules; block members move together | same |
| `tpf:848-856`, `tpf:870-877` | every usable design rejects; no usable design exists | counts exactly |
| `tpf:936-953` | arrangements uniform over the distinct ones | frequencies |
| `tpf:1629-1696` | planner and analysis decide alike on one schedule, per arm | equality |
| `tse:97-107` | a 16,384-study grid with another seed | power inside the reported limits |
| `tse:118-123` | dense grid crosses 0.8 at 154 stores | answer at most 20% above |
| `cal:1-15` | fresh studies from a known law at 2 and 4 times the pilot's length | power within 0.05 (recorded run: 36 of 36 pass, largest gap 0.027) |

The smallest seeded case with a known answer is `tpf:131-155`: 3,125 schedules, 120 usable, all of them rejecting at a shift of 0.75.
