# Method: experiments that ran on the same units

What today's package computes for overlapping experiments, and which of it the new unit `incr.overlap` carries. Written from the code at tag `answer-key-2026-12-25`, the guide `docs/guides/overlapping-experiments.md`, the page `docs/reference/overlap-warehouse.md` and the saved calls of `pilot/cases/overlap_old.json.xz`.

File keys: `est` = `estimation/overlap.py`, `scan` = `estimation/interaction_scan.py`, `sem` = `semantics/overlap.py`, `ssc` = `semantics/interaction_scan.py`, `shi` = `semantics/interaction_history.py`, `cap` = `_frame_overlap.py`, `ev` = `_overlap_evidence.py`, `mom` = `_overlap_moments.py`, `pow` = `power/overlap.py`, `sdk` = `_overlap_sdk.py`, `hq` = `query/interaction_history.py`, `wq` = `query/overlap.py`, `bind` = `_interaction_binding.py`, all under `increment/`.

Notation. Experiments `A`, `B`, ...; each has two arms, off (control) and on. A *group* is one combination of arms, written as bits in the order of the experiments: `10` is A on, B off. In group `g`: `n_g` units with a value, `m_g` their mean, `S_g` their sum of squares about it, `v_g = S_g / (n_g (n_g - 1))` the variance of the mean, `k_g` the successes of a conversion. `a0, a1`, `b0, b1`: the planned shares of off and on. `t(q, df)`: the Student-t value with upper tail `q`.

## 1. The inputs

**The population** is the units that are in *every* experiment compared: eligible for each, that fact fixed before either assignment, and randomized in each (`cap:328-353`, `sem:417-429`). A unit held out, not enrolled, or sent by a layer to a sibling experiment is in none of the groups; it is not a control. Its assigned arm counts, whatever it was delivered.

| Input | Today | What it says |
|---|---|---|
| roster, decisions, deliveries, outcomes | four long tables, by dataframe (`cap:521`) or DuckDB (`wq:1700`), with timestamps, archive digests and a receipt of how far each is complete | who is eligible and when, each first decision, each delivery, one final value per unit and metric |
| an allocator's archive | bytes, `sdk_overlap_plan` (`sdk:199`) | arms, whole weights, layers, holdouts |
| four history tables and the definitions | `prepare_interactions` (`shi`, `hq`) | the same for every pair of the configured experiments |

Per unit and metric one number is left: a mean's value, or 0/1. Outcomes count for the assigned units only (`cap:480-498`). The new unit's metrics may have the core's `cap=` and `floor=`, applied to each value first; today's cannot.

**The new unit's input** is a table with one row per unit, an arm column per experiment (null: not in it) and the outcome columns; or that table in a warehouse; a compiled assignment gives such a column with `compiled.arms(<experiment>, ids)`. The arithmetic below starts at the same per-unit numbers.

**Independence.** Each unit must be drawn on its own, and the draws of the experiments must be independent. The code can only refute it from declarations (§5.2). Nothing today tests the group sizes against the planned shares; the new unit does, with the core's arm-size test on all groups at once.

## 2. The comparisons

Every comparison is a weighted sum of group means, `effect = sum_g c_g m_g` with `sum_g c_g = 0`.

**Two experiments** (`est:127-139`), groups in the order `00, 10, 01, 11`:

| Name today | New name (`A`, `B` are the experiments' names) | `c` |
|---|---|---|
| `a_marginal` | `A with B as planned` | `(-b0, b0, -b1, b1)` |
| `b_marginal` | `B with A as planned` | `(-a0, -a1, a0, a1)` |
| `a_given_b_off` | `A with B off` | `(-1, 1, 0, 0)` |
| `a_given_b_on` | `A with B on` | `(0, 0, -1, 1)` |
| `b_given_a_off` | `B with A off` | `(-1, 0, 1, 0)` |
| `b_given_a_on` | `B with A on` | `(0, -1, 0, 1)` |
| `joint_launch` | `both` | `(-1, 0, 0, 1)` |
| `interaction` | `interaction` | `(1, -1, -1, 1)` |

The two marginal rows use the **planned** shares, never the realized ones.

**Three to five experiments** (`ssc:83-88`, `scan:415-492`), the first being the one asked about. For each of the `2^(k-1)` settings `s` of the others, `A with <s>` is `m_{1s} - m_{0s}`. Beside them three signed sums; with `sigma(g)` the product over the experiments left free of `+1` if on and `-1` if off:

| Today | New name | Groups | `c_g` |
|---|---|---|---|
| `without` | `interaction with <last> off` | last off | `sigma(g)` over all but the last |
| `with` | `interaction with <last> on` | last on | the same |
| `change` | `interaction` | all | `sigma(g)` over all |

`change = with - without`. With two experiments the same rule gives the interaction.

**The two sides of a row** (new, no number of today's): `effect = on - off`. Split `c` by the last experiment left free: `on` is the sum over its on groups, `off` minus the sum over its off groups. For an effect these are the averages with and without the experiment; for an interaction, the lower-order effect with the last experiment on and off.

## 3. From groups to a row

**Point** `sum c_g m_g`. **Error** `se = sqrt(sum h_g)`, `h_g = c_g^2 v_g`: units are independent, so group means are. The new unit first raises a small `v_g`, a departure from today: the least spread, §3.2. **Degrees of freedom** (Welch and Satterthwaite; `est:220-236`)

    df = 1 / sum_g ((h_g / sum h)^2 / (n_g - 1)),   over groups with c_g != 0.

A conversion is a mean of zeros and ones, with `S = k (n - k) / n`; no pooled or exact test (`ev`, `exact_overlap_binary_moments`).

**Level.** All `M` comparisons that are tested, over all metrics, share `alpha` equally (Bonferroni). The upper tail of each interval is `alpha / (2 M)`, rounded down (`est:267-272`). One that cannot be computed still counts in `M`. So `confidence = 1 - alpha / M`, and

    lower, upper = effect -+ t(alpha / (2 M), df) se.

**P-value** (`est:298-302`): two-sided at the null, `p = 2 P(T_df <= -|effect - null| / se)`; adjusted `min(1, M p)`. The null is 0, or for an averaged effect of a metric with a margin the loss it tolerates: `-margin` when higher is better, `+margin` when lower is (`est:259-262`). An interaction is tested against 0 whatever its metric's margin.

**What is concluded** (`est:239-256`), by the interval with strict inequalities; a bound exactly on the null concludes nothing:

| Today: alternative, decision | New `finding` |
|---|---|
| `difference`, `reject` | `better`/`worse`; `higher`/`lower` for a metric that does not say which is good, and always for an interaction, which has no good side and no margin |
| `benefit`, `clear` | `better` |
| `benefit`, `inconclusive` | `inconclusive`, or `worse` when the whole interval is on the bad side |
| `noninferiority`, `clear`: the interval's bad end is inside the margin | `no_worse` |
| `noninferiority`, `loss_beyond_tolerance`: the whole interval is past the margin | `worse` |
| anything else | `inconclusive` |

`benefit` and `difference` have one interval and one p-value (saved `pair.each_contrast_alone_*`), so the new unit has no such choice.

**An untested comparison** shows its estimate, `se` and `df`, no interval, no p-value, and reads `not_tested`.

**Which are tested.** Today every claim is written out. The new unit's `compare=` names them; left out, two experiments get the interaction for a plain metric, `both` and the interaction for a primary, `both` for a guardrail, and three or more get everything of §2.

**Launching both** (`est:396-410`). Of the `both` rows that are tested, take the primaries and guardrails:

| Today | When, first that holds | New `decision` |
|---|---|---|
| `not_requested` | no primary's or guardrail's `both` is tested (three or more experiments, `compare=` without `both`, or no role) | `not_evaluated`, `incomplete_scope`; no `launching both` line is printed |
| `not_requested` | a guardrail's `both` is tested, no primary's | `not_evaluated`, `primary_unavailable` |
| `insufficient_evidence` | a delivery contradicts an assignment, or one of the rows has too few units (§4) or no interval | `not_evaluated` |
| `criteria_met` | every one is `clear` | `pass`; `block`, `one_alone_better`, when one change alone is shown to be better than both (§3.3) |
| `not_met` | otherwise | `block` |

A plan that tests a primary's `both` must test every guardrail's and every other primary's (`sem:259-263`); in the new unit the missing one makes the decision `not_evaluated`. The new unit also blocks when the group sizes do not fit the planned shares, or none were declared, as every analysis of the core does.

### 3.1 The lift (`scan:189-266`)

Today only in a scan; the new unit gives it for every effect. With `c = m_off`, `t = m_on`, `e = t - c`, `q = t(alpha / (2 M), min(n_c, n_t) - 1)`:

- `c <= 0`: no lift, `relative_baseline_nonpositive`; new `lift_reason`: `nonpositive_mean`.
- `lift = e / c`. The interval is Fieller's set: every `x` with `(e - x c)^2 <= q^2 (v_t + (1 + x)^2 v_c)`. With `V = q^2 v / c^2` for each side, `a = 1 - V_c`:

      centre = (lift + V_c) / a,   half = sqrt(V_c (1 + lift)^2 + a V_t) / a.

- `a <= 0`: the average is too close to zero for its noise; no lift, not even the point, `relative_baseline_uncertain`; new: `unreliable_lift`.
- An `as planned` row has more groups on each side: `v` is then `sum w_g^2 v_g`, and `df` the smallest `n_g - 1`. Extension; not in today's package.
- **An interaction's lift** (`scan:236-266`) is A's lift with B on minus A's lift with B off. Its ends come from the ends of those two, `lower_on - upper_off` and `upper_on - lower_off`, which need no level of their own because both intervals are in the family; it has none unless all three rows have an interval. On this scale A and B are not interchangeable: B's lifts give another number.

### 3.2 The scan

For the experiment `A` and each other one, three rows per metric: `A with other off`, `A with other on`, `interaction` (`ssc:37-43`, `scan:47-50`), on the units in both.

| Family | `M` |
|---|---|
| one experiment against each of `r` others, `K` metrics (`ssc:1373`) | `3 r K` |
| all pairs of `E` experiments, `K` metrics (`shi:1017-1027`, `ssc:1066`); today a pair whose dates cannot overlap is left out | today `3 E (E - 1) K`; new `5 E (E - 1) K / 2` |
| sets of three to five (`ssc:1074`), a family of its own | `K` times the sum of `2^(k-1) + 3` over the sets |

Unmeasured pairs count: name every experiment you would have looked at, also one no unit is in yet. **Departure from today:** the interaction of a pair is one number from either side, `(1, -1, -1, 1)` with the middle groups exchanged, with one interval and one p-value. Today it is listed and counted twice; here once, under the experiment named first, and `row(experiment=, other=)` finds it in either order. Four experiments have 30 tests, not 36. In 10,000 scans of four experiments without any effect, 1,600 units each, 3.0% had a false finding (2.5% when counted twice), where 5% is allowed: the tests of a scan share groups, so Bonferroni has room to spare. Only the interaction's lift differs by side; the other side's is the difference of its two effects' lifts. Decisions are `detected` / `none_detected` by the interval.

**The least spread. Departure from today: it changes numbers.** Today each group has its own variance only. In a scan, in `analyze` and in `simulate` the variance of a group's values, `S_g / (n_g - 1)`, is at least that of all units compared, each about its own group's average: `sum S_g / sum (n_g - 1)` over all groups. (About their common average it would grow with the experiments' own effects, and a large effect of one would hide that of another.) It goes into `se`, `df` and the lifts; a group whose values are all the same keeps its reason, and `to_frame("groups")` shows its own spread. Why: with mostly-zero values a small group misses the rare large ones by chance, its variance is then too small, and a level of `0.05 / M` reaches far out. Without it, scans of ten experiments with 10% treated and no effect found something about half of the time, and `analyze` with one interaction 0.12 of the time, where 0.05 is promised.

### 3.3 One change alone against both. Departure from today: it changes verdicts

`both` compares with neither, so it can pass where one change alone is better than both. For a primary whose `both` is concluded `better` or `no_worse`, the new unit therefore looks at `A with B on` and `B with A on`, which are `both` less one alone, at the level of every other test, `alpha / M`, two-sided:

| What it sees | Verdict | `reasons`, and a note with the two averages and the comparison to name in `compare=` |
|---|---|---|
| an interval wholly on the bad side (of the margin, if there is one) | `block` | `one_alone_better` |
| only the average on that side | stays | `one_alone_looks_better`; not named beside a `block` |

It is looked at also when `compare` does not name it; the row then stays `not_tested`.

**Why it takes nothing from `alpha`.** The two are looked at only after `both` is concluded. If that conclusion is false, the error is counted already. If it is true, the test of `both` cannot err, and its `alpha / M` is free for the two harmful ends, of `alpha / (2 M)` each. So the chance of any false conclusion, these included, stays at most `alpha`: Bonferroni's gatekeeping (Dmitrienko, Offen and Westfall, *Statistics in Medicine* 22, 2003). And a stricter verdict can pass falsely no more often.

**Why this rule.** The share of simulated runs that pass, with 2,400 units in four equal groups, a standard deviation of 3.5 and the default `compare`; 200,000 runs of Normal averages. "Best" says whether both are truly better than each alone.

| Effect of A alone, B alone, interaction | Best | better than neither | **and no harm shown** | and no average worse | and each shown to help |
|---|---|---|---|---|---|
| 0.6, 0.6, 0 | yes | 1.000 | 1.000 | 0.997 | 0.642 |
| 0.8, 0.3, 0 | yes | 0.999 | 0.999 | 0.931 | 0.225 |
| 0.8, 0.1, 0 | yes | 0.987 | 0.984 | 0.688 | 0.040 |
| 0.8, 0.3, -0.1 | yes | 0.997 | 0.996 | 0.837 | 0.104 |
| 0.8, 0, 0 | as good as A | 0.957 | 0.948 | 0.494 | 0.013 |
| 0.8, 0.3, -0.4 | no | 0.890 | 0.866 | 0.304 | 0.003 |
| 1, 0.75, -1.25 | no | 0.590 | 0.307 | 0.004 | 0.000 |
| 2, 1.5, -2.5 | no | 0.997 | 0.003 | 0.000 | 0.000 |
| 4, 3, -5, the example notebook | no | 1.000 | 0.000 | 0.000 | 0.000 |
| 0, 0, 0 | no better than neither | 0.012 | 0.012 | 0.011 | 0.001 |

The last two rules turn many good launches into a `block`. The chosen one costs a good launch at most 0.003 here and stops a clear loss; a small one (0.8, 0.3, -0.4: both are 0.1 worse than A alone) still passes, and two runs in three then have the note. The note also comes by chance: in 7% of the passes of 0.8, 0.3, 0. With this unit itself, 8,000 experiments of 0.8, 0, 0 had any false conclusion in 2.9%, where 5% is allowed.

A guardrail asks only whether both lose too much against neither, so it has no such look.

## 4. When a number is missing

Judged over the groups with `c_g != 0` only; one group never empties another comparison (`est:150-194`). The first line that holds:

| Today | Condition | What is left | New `reason` |
|---|---|---|---|
| `no_target` | nobody is in both | nothing | `no_units`; if nothing at all can be compared the call is refused |
| `pending_outcomes`, `missing_outcomes` | a unit of the group has no final value | nothing | none: a missing value is refused, read as zero, or left out, as the metric's `missing=` says |
| `empty_cell` | no unit in a group | nothing | `no_units`; `no_values` when `missing="skip"` left none |
| `singleton_cell` | `n_g = 1` | the estimate | `too_few_units` |
| `zero_cell_variance` | `S_g = 0` | the estimate | `zero_variance` |
| `small_cell` | tested, `n_g < 30` | everything, but nothing is concluded | `small_group` |
| `sparse_binary_events` | tested conversion, `min(k_g, n_g - k_g) < 10` | the same | `few_conversions` |
| (row not claimed) | untested | estimate, `se`, `df` | `not_tested` |
| `p_boundary_numeric_range` | the p-value is no positive float | the p-value | none: it reads 0 |
| `estimation.tails.unresolvable`, `overlap.numeric.range` | an interval's end or the critical value has no float | the estimate (scan); a refused call (pair) | `not_representable`, in every call |
| `metric_missing`, `metric_mismatch`, `pair_evidence_missing`, `allocation_switch`, `archive_missing`, `incompatible_window`, ... (`ssc:1271-1345`, `hq`) | a pair's sources do not fit the scan's declaration | nothing | does not arise: one table has one definition per column. `same_layer` stays |
| `incomplete_inventory` | the list of experiments was not certified complete | no intervals in the whole scan | not carried (§8) |

Thresholds: 30 units, 10 events and 10 non-events, on the *observed* counts. An outcome that is a measured zero is a value.

## 5. What is refused

### 5.1 In the new unit

| Condition | Class and code | Protects | Today |
|---|---|---|---|
| fewer than two experiments, or for `analyze` and `simulate` more than five | `InvalidArgument` `invalid_option` | input | exactly two; sets of 3 to 5 |
| an experiment named twice; `controls`, `allocations`, `delivered` of another length | `invalid_option` | input | `duplicate_experiment` |
| an arm column absent; also a metric's column | `unknown_column`, `conflicting_option` | input | `missing_columns` |
| control not among the arms | `unknown_control` | input | plan's `off` |
| a third arm | `Unsupported` `unsupported` | validity: `on` would be a mixture | `nonbinary_experiment` |
| nobody in two groups; no other arm and no allocation to name it | `InvalidData` `too_few_arms` | nothing to compare | rows without numbers |
| an allocation without the control, with other than two arms, or a share not above 0 | `unknown_control`, `invalid_option`, `out_of_range` | input | `invalid_value` |
| an arm the allocation does not have | `undeclared_arm` | input | `invalid_disposition` |
| two experiments of one layer | `too_few_arms` in `analyze`, rows with `no_units` in a scan | nobody is in both | `same_layer` |
| a ratio, quantile, custom statistic, covariate, prior, `method="exact"`, `margin_lift`, `days`, a retention band | `unsupported` | no such estimate here | not declarable, or `unsupported_metric_kind` |
| an unknown comparison or metric in `compare` | `invalid_option`, `unknown_metric` | input | `unknown_metric`, `invalid_value` |
| `as planned` without shares | `missing_option` | validity: realized shares are not the plan | a plan always has them |
| a role or a margin in a scan | `unsupported` | a scan explores; it launches nothing | read as secondary, without margin |
| a repeated unit; a missing, infinite, non-numeric or non-0/1 value; `alpha` outside (0, 1) | the core's | the core's | `duplicate_key`, `invalid_value` |
| `simulate`: a group without a row, `units` or `runs` below 1, `seed` not a whole number from 0 | `too_few_arms`, `out_of_range`, `invalid_option` | input | `expected_four_cells`, `invalid_value` |

### 5.2 Today's other refusals, and where they go

| Today | In the new package |
|---|---|
| law: `shared_arm_draw`, `joint_gate_impossible`, `admission_not_guaranteed`, `shared_gate_mismatch`, `mixed_archive_origins` (`sem:154-184`, `sdk:241-248`, `shi:757`) | one compiled configuration cannot have them, but for closed enrolment, which leaves nobody in both. For arm columns the user states independence; the group sizes are tested against the shares |
| order of time: eligibility after entry, before either decision and before any delivery; decisions before the start; gates (`cap:239-325`) | the table has no times; the query of §12 leaves out what today refuses for |
| receipts: feed coverage, cutoffs, archive, law and content digests (`sem:347-415`, `wq:719-1318`) | not carried. In a warehouse `Exposures(observed_through=)` leaves out units whose window is not over |
| `assignment.replay_mismatch`: a recorded decision differs from its archive (`sdk:137-161`) | `delivered=` beside columns from `compiled.arms` counts the units whose recorded arm differs, and withholds the decision |
| saved documents: format, digest, order (`ev`, `est:470-700`) | not carried |

Class order when an input has two faults: declarations, then columns, arms, then the core's order for a table.

## 6. Deliveries (`cap:356-414`)

Per group and experiment, today counts events in `[start, end)`: matching the assignment, inconsistent with it, and units without any. An event is inconsistent when its experiment, arm, revision or target differs from the unit's recorded decision, or the unit was not assigned. The estimate never changes: it is of the assignment. One inconsistent event of a unit in the population withholds the launch decision and labels the result `as_assigned_with_delivery_conflicts`. An empty log is not a conflict.

New: `delivered=` names, per experiment, a column with the arm the unit got, null for none. Counted per group: units that got their arm, another arm, or nothing. A unit that got another arm withholds the decision. Lost: several events of one unit, and deliveries to units outside both experiments.

## 7. Planning by simulation (`pow`)

Resampling: each imagined outcome table is the population of its group. This is the parametric bootstrap from an empirical distribution (Efron and Tibshirani, *An Introduction to the Bootstrap*, 1993, ch. 6), with multinomial group sizes.

1. Groups `00, 10, 01, 11` have probabilities `p_g`, the products of the planned shares, exact fractions of the weights as given.
2. For each group turn its table, metrics as columns in the declared order, into its distinct rows in lexicographic order with their frequencies divided by the number of rows (`numpy.unique(axis=0)`); `-0.0` is `0.0`.
3. `rng = numpy.random.Generator(numpy.random.PCG64(seed))`, one stream for all runs.
4. **Departure from today: a seed gives other counts.** In each run draw the group sizes at once, `rng.multinomial(n, p)`, in the order `00, 10, 01, 11`. Today draws them one after another from the least likely, `rng.binomial(left, p_g / P)`, `P` being one minus the chances already taken: the same law, other draws.
5. Then in that order, for each group, `rng.multinomial(n_g, proportions)` over its distinct rows.
6. Rows of the run by §3 with every value observed. A run counts as *ready* when its row has an interval and no reason, and as a *finding* when it concludes `better` for an effect of a metric that says which way is good, `no_worse` for an effect with a margin, and any difference for an interaction or a metric without a good side.

Reported per comparison: the true effect from the group tables; the share of **all** runs with a finding, its 95% Clopper-Pearson interval (beta quantiles, 0 and 1 at the ends); the share of ready runs. If the true effect is not in the direction a finding claims (0 for a difference, at or past the null for the others), the share is a false-alarm rate, not power. A true effect below 1e-12 of the values' spread is 0: group averages of decimals differ by rounding. Also the share of runs in which launching both passes, by the whole verdict (§3.3).

Today's `benefit` or `difference` is chosen per claim; the rule in step 6 gives the same counts for every saved call, with today's draw of the sizes in step 4 and without the least spread. The draws assume nothing missing and nothing misdelivered. A seed repeats a run on one NumPy release: NumPy does not promise the streams of `Generator` methods across releases.

## 8. Not carried, with the route

| Today | What a user loses | Route |
|---|---|---|
| four timestamped tables, their time-order checks, digests and coverage receipts | proof that logs are complete and data unchanged | the query of §12 keeps only units whose eligibility was settled before any experiment could act; `Exposures(observed_through=)`; pin the table |
| `prepare_interactions` from history tables and YAML definitions | the package finding each unit's arms and outcomes itself; experiments with other dates in one family | §12, run on the page's own records; or `exposures.units()` per experiment, joined on the unit (run on DuckDB). One call per set of dates |
| certified list of experiments, `incomplete_inventory` | intervals withheld when the list may be incomplete | the user names the experiments |
| registration before launch, plan and family digests, `from_json` with a pinned digest, formats 1 and 2, replay | tamper evidence | save the call; `to_frame()` |
| `VerifiedInteractionAttachment`, the interaction pages of the dashboard | | the dashboard unit draws these rows |
| `benefit` / `difference` per claim | nothing in the numbers (§3) | read `finding` |
| the 8 x 8 covariance of the comparisons | the variance of a sum of comparisons | `sum_g c_g d_g v_g` from `to_frame("groups")`: `v = sd^2 / n` |
| two archives, one per experiment | | two arm columns, each from its own `compiled.arms` |
| gate and eligibility counts | why a unit is in one experiment only | `assign_all(...)` gives each unit's `status` |
| sets of experiments beside a scan, in one family of sets | | one call of `analyze` per set, `alpha` divided by hand |

## 9. Numbers that need care

- **Large offsets.** Means of `1e15` with spreads near 1 (saved `numeric.large_offset`) and neighbouring floats at `1e16`: subtract one number, a group's own average, from every mean before weighting, and keep the mean as a rounded part and the rest. Then plain floats agree with today's fractions. Weighting raw means by planned shares would lose 1e-1.
- **`S_g = 0` exactly** decides between a point and an interval. A constant column such as 0.1 leaves residuals of rounding: residuals that are all alike are none.
- **Today's bounds are rounded outward** by one float; the new ones are not. Difference below 1e-15 relative, visible only where a margin is set to the bound itself (saved `pair.guardrail_margin_threshold`).
- **Values of very different size in one group.** With 1e100 beside 1, today's fractions still show that all values moved by 2.4 (saved `warehouse.same_rows_as_frames`, `numeric.signed_and_cancelling`); the core's sums hold 16 digits and show 0. The error is 1e99 there, so nothing concluded changes.
- **Extreme values** (saved `numeric.near_overflow`, spreads of 1e-160 and 1e154): sums of squares leave the floats. Today refuses; the core refuses the overflow, and an underflow reads as no variance.
- **Levels** down to 1e-320 have a critical value today from a logarithmic tail; the core's `t_quantile` has the same reach.

## 10. Where documents and code disagree

| Document | Code |
|---|---|
| Guide: an interval below the size limits "may be shown" | always shown when a variance exists |
| `overlap-warehouse.md`: "each comparison verifies every included experiment's inputs"; a reader expects unit by unit | one violating unit makes the whole pair unavailable (`hq`, `_spine`) |
| Guide: groups with one outcome "yield no interval" | also no `se` or `df`; the point stays |

## 11. Behaviour of today that looks like a defect

1. A p-value that underflows is null with a reason, while its row still decides `reject` (saved `missing.p_value_out_of_range`).
2. In a pair, one interval without a float refuses the whole call; in a scan it costs its row.
3. `alpha=5e-324` is a valid plan and then cannot be analysed.
4. In a family of all ordered pairs each interaction is tested twice: `M` is a fifth larger than the number of different tests. Mended here (§3.2).
5. Nothing compares the group sizes with the planned shares, though a dependence between two draws shows there first.
6. `margin_abs=1`, an integer, is taken by a field declared a strict float; `simulate_overlap` refuses an integer above 2^53 as `invalid_dataframe`; pandas columns backed by pyarrow raise `TypeError` there.
7. Uncoded errors: `simulate_overlap(plan=None)`, `freeze_interaction_scan(inventory=None)`, `bind_interaction_scan` with a `from_frame` reader, a sealed archive without its marker table.
8. A receipt's `generation_id` does not depend on its cutoff.
9. The dashboard says "No planned interaction metrics are shown in this view." in views that show them.

## 12. From the four history tables to one table of units

A user of `prepare_interactions` has eligibility, decisions, deliveries and archives in DuckDB, and events. The query below makes the unit's table from them. What it does to a unit, where today makes a whole pair unavailable (§10): it leaves the unit out when its eligibility was settled only after an experiment could act on it. That choice looks at nothing an experiment can have changed among the units kept, so it does not bias them. It takes the first decision; today refuses a second one that differs.

The records are those of `docs/reference/overlap-warehouse.md`, made here by a compiled configuration. An archive is such a configuration in bytes: `incr.assignment.compile(json.loads(archive_payload))`, and `assign_all` gives the arms again, to compare with the decisions recorded.

```python
import ibis, incr, polars as pl
from datetime import datetime, timedelta, UTC

NAMES, ENTRY, START = (
    list("ABCD"),
    datetime(2026, 1, 8, tzinfo=UTC),
    datetime(2026, 1, 15, tzinfo=UTC),
)
# Records in today's four tables (columns unused here left out), as the reference page makes them.
arms = [{"key": "off", "weight_bps": 5000}, {"key": "on", "weight_bps": 5000}]
config = {
    "protocol": 1,
    "revision": "r1",
    "layers": [],
    "holdouts": [],
    "experiments": [{"key": name, "enrollment_bps": 10000, "arms": arms} for name in NAMES],
}
compiled, units = incr.assignment.compile(config), [f"account:{i}" for i in range(512)]
drawn = {name: compiled.assign_all(name, units) for name in NAMES}
eligibility, decisions, deliveries, events = [], [], [], []
for i, unit in enumerate(units):
    on = {name: drawn[name][i].arm == "on" for name in NAMES}
    for at, name in enumerate(NAMES):
        one = drawn[name][i]
        eligibility.append((unit, name, True, ENTRY + timedelta(seconds=at + 1)))
        decisions.append(
            (
                f"{unit}:{name}",
                unit,
                name,
                one.status,
                one.experiment,
                one.arm,
                ENTRY + timedelta(seconds=20 + at),
            )
        )
        deliveries.append((unit, name, one.arm, START + timedelta(hours=9, minutes=1)))
    spent = 10.0 + i % 5 + 4 * on["A"] + 3 * on["B"] - 5 * on["A"] * on["B"]
    events += [(unit, START + timedelta(hours=10), "spend", spent)]
    events += [(unit, START + timedelta(hours=11), "purchase", None)] if i % 3 == 0 else []
con = ibis.duckdb.connect()  # in earnest: your file, with these tables in it
for name, rows, columns in (
    ("eligibility", eligibility, ["unit_id", "experiment_id", "eligible", "eligibility_at"]),
    (
        "decisions",
        decisions,
        [
            "event_id",
            "unit_id",
            "experiment_id",
            "status",
            "selected_experiment",
            "arm",
            "decided_at",
        ],
    ),
    ("deliveries", deliveries, ["unit_id", "experiment_id", "delivered_arm", "delivered_at"]),
    ("events", events, ["account", "ts", "event", "amount"]),
):
    con.create_table(
        name, pl.DataFrame(rows, schema=columns, orient="row", infer_schema_length=None).to_arrow()
    )

# The route: one row per unit, an arm per experiment, what it was delivered, its outcomes.
arm = ", ".join(f"max(arm) FILTER (experiment_id = '{name}') AS \"{name}\"" for name in NAMES)
got = ", ".join(f"max(got) FILTER (experiment_id = '{name}') AS \"got_{name}\"" for name in NAMES)
table = con.sql(f"""
WITH begun AS (          -- the first moment any experiment could have acted on the unit
  SELECT unit_id, min(moment) AS begins FROM (
    SELECT unit_id, decided_at AS moment FROM decisions UNION ALL SELECT unit_id, delivered_at FROM deliveries
  ) GROUP BY unit_id
), entitled AS (         -- eligible, and that was settled before then
  SELECT e.unit_id, e.experiment_id FROM eligibility e JOIN begun USING (unit_id)
  GROUP BY e.unit_id, e.experiment_id, begun.begins HAVING bool_and(e.eligible) AND max(e.eligibility_at) < begun.begins
), decided AS (          -- the first decision counts, whatever came later
  SELECT * FROM decisions QUALIFY row_number() OVER (PARTITION BY unit_id, experiment_id ORDER BY decided_at, event_id) = 1
), assigned AS (         -- held out, not enrolled or another experiment's: in none of the groups
  SELECT unit_id, experiment_id, arm FROM decided JOIN entitled USING (unit_id, experiment_id)
  WHERE status = 'assigned' AND selected_experiment = experiment_id
), received AS (         -- the assigned arm only if nothing else was delivered
  SELECT unit_id, experiment_id, coalesce(max(delivered_arm) FILTER (delivered_arm <> arm), max(arm)) AS got
  FROM deliveries JOIN assigned USING (unit_id, experiment_id)
  WHERE delivered_at >= '2026-01-15 00:00:00+00' AND delivered_at < '2026-01-23 00:00:00+00' GROUP BY ALL
), outcome AS (          -- the same window for every unit, over before you look
  SELECT account AS unit_id, sum(amount) FILTER (event = 'spend') AS spend, bool_or(event = 'purchase') AS purchased
  FROM events WHERE ts >= '2026-01-15 00:00:00+00' AND ts < '2026-01-23 00:00:00+00' GROUP BY account
)
SELECT unit_id, {arm}, {got}, coalesce(any_value(spend), 0) AS spend, coalesce(any_value(purchased), false) AS purchased
FROM assigned LEFT JOIN received USING (unit_id, experiment_id) LEFT JOIN outcome USING (unit_id) GROUP BY unit_id
""")
result = incr.overlap.scan(
    table,
    arms=NAMES,
    controls=["off"] * 4,
    unit="unit_id",
    alpha=0.025,
    metrics=[incr.mean("spend"), incr.conversion("purchased")],
)
for row in result.rows:
    if (row.experiment, row.other) == ("A", "B"):
        print(
            row.metric,
            row.comparison,
            *(f"{x:.6f}" for x in (row.effect, row.effect_lower, row.effect_upper)),
            row.finding,
        )
pair = incr.overlap.analyze(
    table,
    arms=["A", "B"],
    controls=["off"] * 2,
    delivered=["got_A", "got_B"],
    unit="unit_id",
    allocations=[{"off": 1, "on": 1}] * 2,
    metrics=[incr.mean("spend", role="primary", better="higher")],
)
print(
    pair.decision.verdict,
    pair.sample_ratio.finding,
    "units given another arm:",
    sum(row.other_arm for row in pair.delivered),
)
```

It prints

```text
spend other off 4.254771 3.628789 4.880753 higher
spend other on -1.387500 -2.045008 -0.729992 lower
spend interaction -5.642271 -6.543960 -4.740582 lower
purchased other off -0.060168 -0.265895 0.145560 inconclusive
purchased other on 0.106286 -0.117538 0.330109 inconclusive
purchased interaction 0.166453 -0.135516 0.468422 inconclusive
block consistent units given another arm: 0
```

The `spend` effects are those of the saved call `guide.interaction_reports`. Its intervals are the same to the last digit shown with the least spread of §3.2 switched off and each interaction counted twice: 3.620080 to 4.889462, -2.035307 to -0.739693 and -6.542822 to -4.741720. Launching both is a `block` because A alone spends more than both (§3.3).

**What matches today.** Every saved call gives today's numbers, but for the differences §4, §9 and §11 name, when the new rules are switched off: the least spread and the single count of an interaction (§3.2), one change alone against both (§3.3) and the group sizes in one draw (§7, step 4). With them, intervals of `analyze` and `scan` differ a little, some launches that passed are blocked, and a seed of `simulate` gives other counts.
