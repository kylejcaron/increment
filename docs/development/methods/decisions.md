# Decisions from several metrics: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) does between "every metric has an estimate" and "ship or not": the role of each metric, the level each test gets, margins, families and selection, the reissued intervals, and the verdict with its reasons. Written so that it can be implemented without reading that code. **It rests on two notes and does not restate them**: `docs/development/methods/plain.md` ("plain": the row at a given level, its §4.3 to §4.5, `down`, the t quantile) and `docs/development/methods/segments.md` ("segments": which cells exist by segment and their family, its §4). Where those are incomplete, §2 to §4 here say so and win.

Checked by recomputing the saved calls of `pilot/cases/decisions_old.json.xz` with a script that follows this note (`pilot/evidence/decisions/method/recompute.py`, with `rules.py`, `extra.py`; report `pilot/evidence/decisions/reports/method.md`). **ran** names a saved call on today's package that shows the rule; **read** means only the code was read.

**File keys.** Under `increment/`: `evl` decide/evaluator.py · `dec` decision.py · `pln` plan.py · `pa` _policy_alpha.py · `comp` compatibility.py · `sm` semantics/models.py · `msc` readouts/_multiplicity_scope.py · `rnd` readouts/_randomized.py · `be` breakout/estimates.py · `fam` estimation/family.py · `mult` estimation/multiplicity.py · `xf` estimation/exploratory_family.py · `fcr` estimation/_fcr_reinterval.py · `res` estimation/results.py · `eng` estimation/engine.py · `env` result_envelope.py · `run` _run.py · `exm` _exploratory.py · `wire` decision_wire.py · `dlog` store/decision_log.py · `kc` kernel/contracts.py · `can` _canonical.py · `bld` builders.py. Documents: `gmul` docs/guides/multiplicity.md · `gmt` docs/guides/metric-types.md · `rfam` docs/reference/family-inference.md · `rrf` docs/reference/result-fields.md. Tests: `tfam` tests/estimation/test_family_coverage.py · `txf` tests/estimation/test_exploratory_family.py · `tone` tests/estimation/test_fcr_one_sided.py · `tpow` tests/power/test_calibration.py · `tasy` tests/estimation/test_asymptotic_e_value_calibration.py.

**Where the line is drawn.** In scope: the plan as declared and as compiled, levels, families, selection, reissue at the selected level, `select_exploratory_family`, verdicts, the plan's saved form, the decision log. A row's own numbers at a given level belong to its unit; so do the check of arm sizes (`srm-health`: this unit reads its status word), e-values (`sequential`: this unit gives e-BH), what a run saves beyond its plan (`store`).

**Notation.** `alpha`, `q` the plan's levels; `P` declared primaries; `A` treatment arms; `K` segments; `m` family members; `r` selected ones; `f` the level selected rows are cut at. `down(x)` is the largest float not above the exact `x` (`comp:300-348`); it refuses `allocation.alpha.underflow` when that is 0.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "Choosing metrics for a read is not permission to redefine" a family (`gmul:94-95`) | `run(metrics=...)` without a store shrinks the secondary family: `m` is counted over the metrics read, so selection and intervals change. `P` is not changed | ran: `warehouse.roles_and_bindings.metrics_subset` |
| A plan entry's margin "overrides the metric's own" (`gmt:718-721`) | only on the same scale; on the other scale it refuses `definition.metric_both_relative` (`sm:1754-1820`) | ran: `warehouse.catalog_margins.binding_other_scale` |
| "as-of views to no correction unless segmented" (`gmul:117-118`, `rfam:261-263`) | segmented as-of views are uncorrected too unless `view_multiplicity` names Bonferroni; BH there refuses at `run` | ran: `view.asof_corrections` |
| "The selected interval equals the one `run_breakout(correction="bh")` returns for the same cell" (`xf:382-383`) | to about 1e-14, not bit for bit: finished rows are cut from the stored log mean and error, a view from the moments | ran: `explore.matches_breakout_view` |
| Finished rows are reissued "at `1 - R*q/m`" (`xf:379-383`) | a one-sided clustered row at `1 - R·q/(2m)`; the same row as a secondary at `1 - R·q/m` | ran: `directed.finished_one_sided_rows.clustered:greater`, `.clustered_secondaries:greater` |
| A segment or row with zero relative variance "stays in `m` as a non-rejection" (`xf:394-397`) | it does as a secondary; a clustered finished row that still shows a lift refuses the family | ran: `directed.exploratory_rows_without_evidence.clustered_zero_variance` |
| The zero-variance example prints a family of two with one discovery (`rfam:140-183`) | the rows do; the family's verdict is `not_evaluated` with `results.operation.unsupported` | ran: `guide.family_zero_variance_member` |
| "In-family" absolute margins are tested on the additive scale (`rfam:267-271`) | also clustered secondaries, but their row then refuses to give its p-value, so the family's verdict is `not_evaluated` though the row says selected | ran: `directed.clustered_signs_and_families.secondary_in_units` |
| A bad line in a log has its own code (`store.decision.schema_unsupported`, `.timestamp_invalid`) | every one reads `store.decision.log_corrupt` | ran: `state.refused_log_files` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran unless marked). Numbers 1 to 19 of the reference lane's report are not repeated; they are rows of the table above and of §7, or named in the text as "ref n". Found while proving this note:

1. **`from_moments` ignores a plan entry's own method.** The same 12,000 units and plan give the exact test from a frame (p = 0.0276) and the large-sample one from moments (p = 0.0260) (`bld:616-625`; `directed.entry_method_on_moments`). A method on the metric itself is honoured.
2. **A primary with a sensitivity method never has a family verdict.** The sensitivity row is a member of the primary family, is not evaluated, and holds the family back (`family.sensitivity_rows`). The program is not affected.
3. **A margin under a one-sided plan can test for harm.** Plan `greater`, secondary `latency` (good is lower), `margin=0.02`: the null moves to +2% but the side stays `greater`, so a latency 8.8% worse is a "discovery" (direction `adverse`) (`directed.margins_under_a_one_sided_plan.greater:margin`). A two-sided plan tests that it is not more than 2% worse. Only primaries are protected (§7.2).
4. **One-sided clustered finished rows are cut at half the level** of the same rows as secondaries (table above); the interval is too wide, never too narrow.
5. **A failed secondary's row** shows no `discovery`, `family_size` or `family_threshold`, although it counts in `m`; the family verdict says `discovery = False` (`family.members_without_evidence`). A clustered row with zero relative variance shows them.
6. **Encouragement secondaries** lack `family_size` and `family_nominal_alpha` (`combine.encouragement`).
7. **Metrics added by `run(exploratory_metrics=)`** form a family called `exploratory` in the whole-window view and `unassigned` in day views (`directed.exploratory_metrics_in_views`).
8. **A stored plan with `declared` edited to false** takes the role off primary and guardrail rows, keeps it and the selection on secondaries, and still gives a program verdict, `pass` (`state.moments_stored_plan.edited_declared_false`).
9. **A stored plan's two copies of `q` can differ**: selection uses the plan's, `family_q` and the family verdict the procedure's (`state.moments_stored_plan.edited_q`).
10. **An arm nobody was enrolled in** is outside the run's family, yet among finished rows it refuses the whole family, with the reason "normal reference on the log scale" (`directed.clustered_signs_and_families.finished_with_an_unseen_arm`).
11. **A logged as-of Bonferroni family of a primary spends `alpha/P`**, though its cells were cut at `alpha/(P·A·K)` which sums to it only when every arm and segment is present that day (`directed.logged_asof_and_registered_families`).
12. **An as-of primary's level falls as arms arrive**: `A` is counted per date, so one arm alone is tested at `alpha/P` and later at `alpha/(P·A)` (`directed.level_by_arms_and_segments`).

## 1. The data

This unit reads no table. Its inputs are the declared plan and metrics, and from every estimated cell: its key; its role; the arms and clusters behind it; whether the test rejects, on which side; its p-value; why a number is missing. Four calls differ from "declare, then run":

| Call | Input | Section |
|---|---|---|
| `select_exploratory_family(rows, q=)`, `exploratory_family_exclusion(row)` | finished, uncorrected rows of a whole-window or segment view | §3.6 |
| `bh_select`, `bh_select_with_nonrejections`, `e_bh_select`, `log_e_threshold` | plain numbers | §3.3, §3.5 |
| `from_moments(rows)` without `plan=` | the plan stored in the rows | §5.1 |
| `DecisionLog(path=).replay(resolve, registration)` | saved lines and saved runs | §5.3 |

## 2. The plan

### 2.1 Declared

`AnalysisPlan(alpha=0.05, q=0.10, alternative="two-sided", primary=None, secondaries=None, guardrails=(), view_multiplicity=None, inference=None)` (`sm:2667-2840`). A role entry is a metric's name, or `ExperimentMetric(metric, margin, margin_abs, decision_method, sensitivity_methods, prior)` (`sm:2438-2475`); an entry's method or prior replaces the metric's own (but defect 1). `primary` is one entry or several. `MultiplicitySpec(correction, q)`: `q` only with `"bh"`, default 0.10 whatever the plan's `q` (`sm:2638-2665`). Text numbers are read as numbers (ref 18).

### 2.2 Role, side and family

| Declared | Role | Whole-window family | Multiplicity status |
|---|---|---|---|
| no plan | none | none | `undeclared_plan` |
| primary | `primary` | `primary`, no correction | `declared_plan` |
| guardrail | `guardrail` | `guardrail`, no correction | `declared_plan` |
| secondary; on a frame every other metric (`dec:875-903`) | `secondary` | `secondary`, BH at the plan's `q`; sequential: e-BH | `declared_plan` |
| any other metric with definitions (`dec:904-911`) | left out | | |
| the same, named in `run(exploratory_metrics=)` (`pln:661-685`) | `exploratory`; level `alpha`; two-sided whatever the plan's side, unless §2.3 gives it one | `exploratory`, no correction | `exploratory_unadjusted` |

The **favourable side** is fixed here, before data (`sm:1224-1233`, `dec:1017`): `increase` gives `greater`, `decrease` gives `less`; a metric with no direction takes a one-sided plan's side; else there is none. It never changes a test.

### 2.3 Margins

A margin `d > 0` moves the null against the good side: `-d` with `increase`, `+d` with `decrease`, on the relative scale (`margin`) or in units (`margin_abs`) (`sm:1236-1319`). An entry's margin replaces the metric's on the same scale. The side then is (`dec:967-973`, `sm:1754-1820`):

| | Two-sided plan | One-sided plan |
|---|---|---|
| guardrail | the good side | the good side |
| primary or secondary with a margin | the good side | the plan's side (defect 3) |
| exploratory with a margin | the good side | the good side |
| no margin | two-sided | the plan's side |

A guardrail without a margin refuses. An exploratory metric keeps a margin declared on the metric itself, and is then tested one-sided like the second row, under any plan (ran: `directed.exploratory_metric_with_a_catalog_margin`); plain §4.3 says two-sided without that exception.

### 2.4 The correction of views split by segment

`pln:340-413`. `view_multiplicity` when given, else the default; `q` is the spec's, else the plan's.

| View | Default | `bh` asked | Bonferroni asked |
|---|---|---|---|
| segments, randomized | BH | BH | Bonferroni |
| segments, encouragement | none | refused at binding | refused at binding |
| segments, exact sequential | e-BH | e-BH | Bonferroni |
| segments, asymptotic sequential | Bonferroni, with the plan's `q` | refused | Bonferroni, with the plan's `q` |
| as-of, by segment | none | refused at `run` | Bonferroni |
| as-of or daily without segments | none, whatever was asked (ref 16) | | |

## 3. Levels, families, selection

### 3.1 One rounding rule

Every division of a level is one exact division rounded down: `down(a·k/n)`. Not two in a row: `down(down(alpha/P)/A)` can be smaller. `e`-values: §3.5.

### 3.2 The level a cell is first tested at

(`pa:39-93`, `rnd:642-697`, `be:5662-5706`; segments §4.1 for segments.)

| Cell | Level |
|---|---|
| primary, whole window | `down(alpha/(P·A))`; `A` = treatment arms with an enrolled unit, also when none of its units has a value of this metric; without enrolment counts, the arms the metric's values reach |
| primary, as-of or daily | `down(alpha/(P·A·K))`; `A` = arms with a unit exposed by that date **in that date and segment**; `K` below |
| guardrail, secondary, exploratory, no role | `alpha`; as-of by segment under Bonferroni `down(alpha/K)` |
| any segment row | segments §4.1: `alpha`, whatever the role; Bonferroni `down(alpha/k)` |
| no plan | 0.05 |

`P` counts declared primaries, also those a narrower `run(metrics=)` leaves out. `K` is 1 unless the view is as-of by segment under Bonferroni; then it is the number of segments the metric has **anywhere in the view**, whatever the date. (ran: `directed.level_by_arms_and_segments`, `level.alpha_alone_and_divided`.) The compiled plan stores `down(alpha/P)`, without arms (`dec:790-797`; switchback: with arms, `dec:700`).

A one-sided level of 1/2 or more is refused (§7.2). A declared arm without units gets rows with `readout.cell.missing_arm`, and is in no family.

### 3.3 Selection

`fam:143-186`, `fam:599-646`, `rnd:374-568`. Family: one per population, the secondaries' decision rows of the effect of assignment, one per metric and arm with an enrolled unit.

| Member | Enters as |
|---|---|
| has a p-value | the p-value of its first cut, at its own side and null; a conversion in a family reads the composite one (plain §3.3, unit `conversion-exact`) |
| clustered, margin in units | the additive t tail at the clustered Welch df, which its row does not show (`eng:1789-1851`) |
| the same, and the difference has no error (constant clusters in both arms) | the run refuses: `family.evidence.incomplete`; without a margin, or with a relative one, the same clusters are a sure non-rejection (ran: `check.constant_clusters` of `decisions/method/corrections.sh`) |
| failed with a "sure non-rejection" code | never selected, even at `q = 1`; counts in `m` |
| failed otherwise | the run refuses: `family.evidence.incomplete` |

Sure non-rejections (`mult:28-53`): `estimation.engine.lift_guard`; `readout.cell.missing_metric_observations`; `breakout.nonpositive_mean`, `.zero_variance`, `.extreme_ratio`; the eight codes `estimation.cuped_linear.*` of segments §4.2; `frame.validation.metric_covariate_column`, `.metric_covariate_impute_all_null`; and `evidence.p_value.unavailable` with reason `zero_relative_variance`.

Step up: the largest `k` with `p_(k) <= down(k·q/m)`; the cut is `c = down(k·q/m)`; selected is every member with `p <= c`, ties included; nothing when no `k` holds.

**Reissue** at `f = min(c, alpha)` (`fam:636-637`, `res:3323-3330`):

| Selected row | Cut again at | Then |
|---|---|---|
| two-sided | `f` | |
| one-sided | `down(f/2)` | the far end opens (plain §4.4) |
| one-sided, clustered | `f` as a secondary; `down(f/2)` as a finished row (defect 4) | the far end opens |
| one-sided exact conversion | its own one-sided set at `f` | |

The first cut's p-value stays, unless the second cut used the exact test. Null and side do not change. Unselected rows and sensitivity rows keep `alpha`. When `c > alpha`, a selected row may fail its own test: `discovery` and `stat_sig` answer different questions.

### 3.4 Which rows form a family

`msc:40-440`. A family is listed even without a correction; its verdict is §4.2. Name, by view:

| View | Families | Axes |
|---|---|---|
| whole window | one per role and population: `primary`, `guardrail`, `secondary`, `exploratory` | corrected ones only: metric, arm |
| as-of, daily | the same per **metric and date**; secondaries form none | none |
| as-of by segment under Bonferroni | primaries and secondaries: `asof`, per metric and date, over arms and segments; guardrails as above | metric, arm |
| segments, BH or e-BH | `breakout`, one per column and population over all metrics | metric, arm, segment |
| segments, Bonferroni | `breakout:<metric>`, one per metric; asymptotic sequential: one `breakout` | segment, and arm when there are several |
| switchback | none; every row says so | |

In no family: rows without a role; an arm without enrolled units; under a correction, sensitivity rows. Uncorrected role families do hold the sensitivity rows (defect 2). Effects on takers of an encouragement join the primary and guardrail families and no secondary one; uptake joins none, unless a sequential plan registers it (unit `sequential`). Bonferroni is a family in name only: nothing is selected, and `family_q` is null unless asymptotic.

### 3.5 e-BH

`fam:189-229`. Inputs are lower bounds on `ln e`; `-inf` abstains and counts. The largest `k` whose `k`-th largest value reaches `t_k`, an upper bound on `-ln(k·q/m)` with `k·q/m` exact; selected is every value at or above it. `t_k` is minus the lower end of an enclosure of the logarithm: compute `ln` with `75 + ceil(lost/3)` decimal digits, `lost` the bits by which numerator and denominator exceed the float range, round to a float, step one float down. Reproduced exactly (ran: `select.e_bh`). A step whose level underflows as a float refuses. The `q` used is the registration's exact fraction. The reissue is the sequential unit's.

### 3.6 A family of finished rows

`select_exploratory_family(rows, q)` (`xf:362-457`). In order:

1. `q` finite, in `(0, 1]`; an empty list returns empty.
2. Rows that may not enter, the first hazard any row has, all its rows named (`xf:190-222`): not a whole-window or segment row; already carries a family column; a sensitivity row; sequential. A row with a prior and no sampling statement: `readout.legacy.sampling_unreconstructible`.
3. How each interval was built (`fcr:24-55`), or refuse `estimation.family.exploratory_construction` with one reason per row: effect on takers or uptake; additive scale; quantile; independent means; percentile caps; additive interval without its level; an open end; no stored log mean and error; any row without a lift and without a reason (defect 10).
4. Members are all rows except segment cells excluded by counts (`few_units`, `no_control_arm`, `no_treatment_arm`), which return unchanged. A sure non-rejection without a lift counts. Any other missing p-value refuses `family.evidence.incomplete`; so does a clustered row with a lift and zero relative variance.
5. Step up at `q` over whole-window and segment rows together; axes are metric, arm, and segment when any row has one.
6. A selected row is cut at `min(c, its own level)`: its own level is what its row says (`fcr:66-85`): the clustered or exact set's level, else the interval's, halved when one-sided. A row with only an additive interval has that one cut again. `allocation_alpha` is the effective level of the new cut (twice the one-sided one).
7. Every member gets the family columns and `exploratory_family`; `family_nominal_alpha` (its own level) only when selected.

`exploratory_family_exclusion(row)` returns the reason of step 2 or 3, or none.

## 4. The verdict

### 4.1 One cell

`evl:293-331`, `evl:480-558`; contrast rows `evl:255-290`. The first that holds:

| Cell | Status | Reason |
|---|---|---|
| segment, as-of or daily view; uptake | `not_evaluated` | `decision.not_evaluated.monitoring_view` |
| sensitivity row; metric outside the plan | `not_evaluated` | `decision.not_evaluated.exploratory_view` |
| failed cell | `not_evaluated` | its failure code |
| row without a test (relative margin and no lift) | `not_evaluated` | why the lift is missing, and `decision.evidence.unavailable` |
| the test rejects | `reject` | |
| it does not | `retain` | |

The test is the row's own at the level it was finally cut at, not its selection. `discovery` is copied from the row. A selected row can read `retain`.

**Direction**, only for `reject` (`evl:36-41`, `res:2780-2824`): the side of the null the interval lies on. For a clustered relative row that side is turned round when the control ratio is negative, and is open unless the control's sign is resolved: `c² > T²·var_c`, `T` the critical value of the row's level (`res:4077-4092`). Plain §4.5 lacks that condition. A set on both sides of the null is open too. Then, in this order: no favourable side `unspecified`, whatever the side; open side `not_established`; else `favorable` or `adverse` (ran: `directed.direction_not_established`; the same data without a direction: `check.open_side` of `decisions/method/corrections.sh`). A row judged on the additive scale is never turned round.

### 4.2 One family

`evl:570-721`. Members in the order of their keys, each with its cell's verdict, then:

- **BH or e-BH**: selected again from the finished rows' own p-values, at the family's `q`. A member without one is a sure non-rejection by §3.3's codes, except zero relative variance; its code is added to its reasons. Any other missing p-value: all members `not_evaluated`, with `results.operation.unsupported` and their own codes. A row that refuses to give its p-value (clustered, margin in units): the same with that refusal's code alone.
- **Bonferroni**: `discovery` is `reject`.
- **none**: unchanged.

Status: `not_evaluated` when the selection failed or a member is `not_evaluated` (whole window: uptake aside); else `reject` when a member is selected (BH, e-BH) or rejects (Bonferroni, none); else `retain`. Reasons: all members', sorted. Families of segment and day views are therefore always `not_evaluated`.

### 4.3 The program

`evl:723-812`. Cells that count: decision rows of the whole-window or switchback view, not uptake. Of effects on takers: only the additive row counts for a primary, none for a guardrail. **A role is missing** when a primary or guardrail of the plan has no such cell in a population that was read; also when `run(metrics=)` left it out. First line that holds, over all arms and populations:

| | Status | Reasons |
|---|---|---|
| 1. no primary declared, one missing or `not_evaluated` | `not_evaluated` | `decision.primary.not_evaluated`, and the cells' reasons |
| 2. a primary adverse, not rejecting, or without an established direction | `block` | all that apply of `decision.primary.adverse`, `.not_rejected`, `.direction_not_established` |
| 3. a primary `unspecified` | `not_evaluated` | `decision.primary.direction_unspecified` |
| 4. a guardrail missing or `not_evaluated` | `not_evaluated` | `decision.guardrail.not_evaluated`, and the cells' reasons |
| 5. a guardrail that does not reject, or adverse or `not_established` | `block` | `decision.guardrail.not_certified` |
| 6. an integrity reason | `block` | |
| 7. otherwise | `pass` | none |

**Integrity reasons** are added to every line: `integrity.<status>` for each status other than `not_rejected` of the assigned population's check, of each source with a primary or guardrail cell; `integrity.unknown` when it has none (`evl:70-85`, `evl:451-477`). Without a primary or guardrail cell there are none. A failed check beside a missing primary leaves `not_evaluated`. Reasons are a sorted set.

Every order above ran: `verdict.program_statuses`, `directed.verdict_with_two_reasons`, `verdict.multi_arm`, `warehouse.populations`, `combine.encouragement`.

**The core adds a verdict per treatment arm**, `Decision.arms`: the same lines over the cells of that arm alone. Nothing is tested again. The primaries' level is already shared over the arms, so the chance that any arm passes by mistake stays at `alpha`; a guardrail has its level in each arm, so of k arms exactly at their margin one or more passes its guardrail in up to k times `alpha` of experiments.

### 4.4 Which rows, in which order

Plain §4.6 and segments §4.7. Cell verdicts follow the rows; members of a family follow the canonical text of their keys; families follow their digest, so their order carries no meaning.

## 5. State between calls

### 5.1 The compiled plan

Written by `export_moments`, held by every run (`wire:649-722`). JSON fields: `wire_version` (4 fixed, 5 sequential), `declared`, `alpha`, `q`, `path` (`warehouse`, `frame`), `inference`, `compliance`, `procedures` by metric, `view_policies` (`asof`, `randomized_breakout`, `encouragement_breakout`); `q_explicit` only when the user gave `q`; `arm_count` only when not 1. A procedure: `metric`, `role`, `kind`, `axis` and `scale` (`relative` or `absolute`), `alternative`, `null_lift` or `null_abs`, `alpha` (§3.2, primaries without arms), `decision_method`, `sensitivity_methods`, `methods_explicitly_empty`, `prior`, `prior_is_global`, `family` (`member`, and the family's `name`, `correction`, `q`, `axes`, `guarantee`), `inference`, `favorable_side` when there is one. `validity_regime` only when asymptotic. In a moments row it is compact JSON with sorted keys.

**Registration**: SHA-256 of the canonical JSON of `{"schema": 1, "kind": "registration", "payload": <the plan>}` (`kc:85-89`, `wire:737-768`). Canonical (`can:100-160`, RFC 8785): keys in UTF-16 order, no spaces, UTF-8, floats as the shortest text that reads back, no `.0`, exponent form below 1e-6 and from 1e21. The saved hashes reproduce. The binding's version is 2 when any procedure has a favourable side, else 1 (`wire:725-734`).

**Reading back** (`wire:871-952`), in order: duplicate keys; not JSON or no object; removed inference kinds, old sequential versions; unknown or missing fields and types (`wire.payload.invalid`); each family's correction against `q` and `guarantee`; null at or below -1; versions; then across the plan: every level equals §3.2's, one inference, contrast procedures only on a contrast plan; last, each procedure under its own name. A missing `wire_version` reads as 2. What passes unnoticed: ref 7, defects 8 and 9.

### 5.2 Saving and logging

A run may be saved or logged when (`run:385-406`, `run:1174-1217`), before any data is read: the experiment's and the reader's registrations agree; `metrics=`, if given, names exactly the plan's; no method, prior or population is overridden; no switchback plan is logged; no percentile cap is saved. All refuse `store.decision.reference_invalid` except the last two. A used run id: `store.run.duplicate`. The saved run holds the plan and its registration, and decides again to the same verdicts.

### 5.3 The decision log

One event per corrected family (`run:434-508`), one JSON line each, appended (`dlog:285-332`): `schema_version` (2 with a plan, else 1), `experiment_id`, `family_id`, `registration_hash`, `decided_at` (ISO, with zone), `rule` (`bh`, `ebh`, `bonferroni`), `threshold`, `alpha_spent` (the same number), `references` (every member's key and the run's id), `evidence_digest` (`sha256:` and 64 hex digits), `integrity_status` (the assigned check's words joined by commas; `unknown` without one: always so for segment and day views), `outcome` and `reason_codes` (§4.2's), `decision_plan` (registration, version, the plan).

**Level spent** (`evl:171-205`): BH, e-BH and asymptotic Bonferroni: the family's `q`. Bonferroni by segment: exact sequential the sum of its cells' registered levels (`alpha` in the saved cases: `directed.exact_segments_bonferroni`), else the plan's `alpha`. As-of: a primary's compiled level `down(alpha/P)`, else `alpha`.

**Opening a file**: any line that is not such an object, blank lines included, a naive time, an unknown rule or version, a malformed digest, a plan that does not hash to its registration: `store.decision.log_corrupt`. An empty file is an empty log.

**Replay** (`dlog:108-283`), per event; the first mismatch refuses `store.decision.reference_invalid`: a plan given to the call against the registration; the event's registration; one run, at least one reference; the run exists (`store.run.not_found`); its digest; the event has a plan; a plan given equals it; the run's equals it; experiment and run ids; the family exists; its members; rule and integrity; threshold; level spent. Then outcome and reasons: `store.decision.outcome_mismatch`. It returns each event's full decisions. The same event twice replays twice.

## 6. Unavailable results

This unit takes no number away from a row. It leaves these empty:

| Case | Empty | Reason shown |
|---|---|---|
| nothing selected | `family_threshold`, every `family_nominal_alpha` (e-BH: filled) | none |
| unselected member | `family_nominal_alpha` | none |
| failed secondary | `discovery`, `family_size`, `family_threshold`, `family_nominal_alpha` | its `failure_code` (defect 5) |
| Bonferroni member | `discovery`, `family_size`, `family_threshold`, `family_q` | none |
| selected one-sided row | the far end | `open_side` |
| verdict not evaluated | `direction` | `reason_codes` |

## 7. Refusals

"wrong" wrong argument, "bad" bad data, "unsup." unsupported, "range" out of range; V protects validity, H is hygiene. All ran unless marked read. Classes: `InvalidRequestError` (I), `DefinitionError` (D), `UnsupportedRequestError` (U), `CapabilityError` (C), `WireFormatError` (W). The `store.*` codes come as I, or as the bare `CodedError` when a run is refused before it reads (§5.2).

### 7.1 Declaring, without data

Fields are checked in the order of §2.1 (`primary`, `secondaries`, `guardrails` last), unknown fields after them; the first fault names the code. Then the checks of the whole.

| Condition | Kind | Class, code | |
|---|---|---|---|
| `alpha`, `q`, a spec's `q` not in the open (0, 1), NaN and booleans included | range | I `model.field.range` | V |
| `margin`, `margin_abs` not above 0; infinite or NaN | range | I `model.field.range`; `model.field.nonfinite` | V |
| wrong word for `alternative`, `correction` | wrong | I `model.field.literal` | H |
| missing or unknown field, wrong type | wrong | I `model.field.missing`, `.unknown`, `.type` | H |
| both margins on one entry; on one metric | wrong | D `definition.experiment.binding_margin_margin`; `definition.metric_base.margin_margin_abs` | V |
| spec: BH with `q=None`; `q` without BH | wrong | D `definition.multiplicity.bh_requires_q`; `.bh_q_only_valid_for_bh` | H |
| a metric in two roles; twice in one | wrong | D `definition.analysis.appears_both_metric`; `.appears_more_once` | V |
| `compliance` without `inference` | wrong | I `sequential.registration.invalid` | V |
| in definitions: a metric's bad margin; a plan naming an unknown or report-only metric | wrong | D `definition.validation`; `definition.invalid` | H |

Two roles win over twice. Plans, primaries and guardrail mappings of a foreign type raise uncoded errors (ref 11).

### 7.2 Binding the plan to the metrics, in this order

`dec:837-1007`, then `pln:584-752`. Conditions 7 to 9 go metric by metric in declared order.

| | Condition | Kind | Class, code | |
|---|---|---|---|---|
| 1 | a name that is no metric | wrong | I `plan.metrics.unknown` | H |
| 2 | a guardrail without direction, or neutral | wrong | I `plan.guardrail.direction` | V |
| 3 | one-sided plan against a primary's direction | wrong | I `plan.primary.alternative_direction` | V |
| 4 | frame, moments: a prior on an entry | unsup. | I `plan.frame.override` | H |
| 5 | frame, moments: `secondaries` given and not exactly the metrics left | wrong | I `plan.frame.secondaries` | H |
| 6 | the metric's margin on one scale, the entry's on the other | wrong | D `definition.metric_both_relative` | V |
| 7 | a margin without direction; neutral | wrong | D `definition.metric_margin_requires_direction`, `definition.metric_margin_abs_requires_direction`; `definition.metric_margin_non`, `definition.metric_margin_abs_requires_non_neutral_direction` | V |
| 8 | `margin >= 1` with `increase` | range | D `definition.metric_margin_implies_unrepresentable_null_lift` | V |
| 9 | a guardrail without margin | wrong | I `plan.guardrail.margin_required` | V |
| 10 | observational design and a relative margin | unsup. | U `plan.observational.relative_margin` | V |
| 11 | margin in units and a prior on the lift | unsup. | U `plan.metric_priors_relative` | V |
| 12 | margin in units under a sequential plan | unsup. | I `decision.absolute_arm.procedures_fixed_inference` | V |
| 13 | a one-sided test whose compiled level is 1/2 or more (guardrails too: ref 9) | range | I `decision.arm_decision.one_sided_alpha` | V |
| 14 | encouragement and a view correction; sequential encouragement and a margin | unsup. | U `plan.corrected_encouragement_breakout`; `plan.encouragement.margin` | V |
| 15 | asymptotic plan and a BH view | unsup. | C `sequential.route.unsupported` | V |

Switchback (`dec:619-741`), all C `source.frame.switchback.plan`: a `q` other than 0.10 (0.10 written out passes: ref 13), a view correction, an entry's method or prior, a relative margin, `inference`, and any metric that is neither primary nor guardrail. Ran in pairs (`directed.two_faults_in_a_plan`): 1 before 2 before 3 before 5; 4 before 5 before 9 before 13; 7 to 9 by metric. The places of 6, 10 to 12, 14 and 15 were read.

### 7.3 Running

| Condition | Kind | Class, code | |
|---|---|---|---|
| `exploratory_metrics=` on anything but definitions | unsup. | C `facade.analysis.exploratory_metrics_source_limited` | H |
| an exploratory name declared already, unknown, or a total | wrong | I `facade.analysis_config.exploratory_metric_unavailable` | V |
| BH on an as-of view by segment | unsup. | U `facade.analysis.bh_segmented_asof` | V |
| observational: segments; day views | unsup. | U `readout.view.observational`; U `facade.analysis.observational_day_axis` | V |
| a one-sided test of a quantile, so every quantile guardrail | unsup. | U `readout.metric.quantile_alternative` | V |
| no treatment arm has units | bad | I `readout.arms.no_treatment` | H |
| a divided level is 0 | range | I `allocation.alpha.underflow` | V |
| `alpha` undivided at 5e-324 (ref 8) | range | I `estimation.encouragement.alpha_eff_too` | V |
| a member without evidence (§3.3) | bad | C `family.evidence.incomplete` | V |

### 7.4 The low-level calls

`q` outside `(0, 1]`: I `estimation.family.bh_select_q_finite`, before the values; a p-value outside [0, 1] or NaN: `estimation.family.p_values_finite`; an e-value that is NaN, a boolean or no number: `estimation.family.e_values_finite`; `log_e_threshold` at 0 or below: `estimation.certified.nonpositive_log_domain`. An empty list with a good `q` selects nothing. Finished rows: §3.6; codes `estimation.family.exploratory_row`, `.exploratory_pre_corrected`, `.exploratory_non_decision` (I), `.exploratory_sequential`, `.exploratory_construction` (U).

### 7.5 A stored plan

All W, H unless V, in the order of §5.1: `wire.payload.duplicate_key`, `wire.payload.invalid`, `wire.multiplicity.validate_policy` (no `q` with BH), `wire.multiplicity.bh` (a `q` without), `wire.multiplicity.guarantee_mismatch`, `wire.procedure.invalid_inference` (V), `wire.compiled_plan.procedure_alpha_mismatch` (V), `wire.compiled_plan.frame_contrast_requires_contrast`, `wire.compiled_plan.arm_plan_requires_arm`, `wire.procedure.metric_mismatch`; C `sequential.continuation.legacy`. In moments rows: `moments.plan.conflict` when rows differ, `moments.plan.invalid` when metrics lack a procedure, `moments.format.invalid`. Read only: `wire.compiled_plan.procedure_inference_mismatch`, `wire.compiled_plan.compliance_mismatch`. A changed family `q` shows at `run` as `readout.serialization.duplicate_cell_key` (ref 7).

Saving, logging and replay: §5.2, §5.3; also `store.decision.event_invalid` (not an event), `store.run.identity_incomplete` (empty run id), `results.readout.not_retained` (asking a reopened result for its rows).

**Read, not run, and why:** `plan.metric.report_only` (definitions refuse first), `decision.relative_arm.null_lift_greater` (condition 8 is first), `decision.family.nofamily_membership_mark`, `readout.correction.invalid`, `readout.encouragement.correction`, `decision.family.level_missing`, `decision.family.member_missing`: each is behind a check that a public call meets first.

## 8. Missing data

An arm with units and no value of a metric counts in `A` and in `m`; an arm without units counts in neither (§3.2, §3.3). A primary or guardrail so affected makes the program `not_evaluated`. Everything else: plain §8.

## 9. Random procedures

None.

## 10. Reliability notes and diagnostics

This unit adds one warning, `decision.family.quantile_always_valid_excluded` (`dec:1000-1006`): a quantile secondary under an exact sequential plan; the run then refuses (read; the refusal ran: `directed.plan_edges_other_designs`). `multiplicity_status` is §2.2's word; for segment and finished rows segments §4.4 and §3.6.

## 11. Numerical care that changes outputs

Each exact step replaced by plain float64, one at a time, over the 107 recomputed calls. "Moves" means above 1e-12, or another label or outcome.

| Step | Plain form | Saved calls that move |
|---|---|---|
| `down(k·q/m)`, `down(alpha/n)` | `k*q/m`, `alpha/n` | `select.bh` (an equality at the documented boundary flips one selection), and three underflows that stop refusing |
| `t_k` of §3.5 | `-log(k*q/m)` | `select.e_bh`: thresholds and ties, by one float |
| `f = min(c, alpha)` | without the cap | every family with `c > alpha`: 3,545 values |
| the rows' own steps (plain §11) | running sums, difference of means, `log` of the ratio, SE from the variance | `directed.p_value_on_the_threshold` under each of the four: a p-value moves by about 1e-14, leaves its threshold, and the selection flips |
| difference of means, `log` of the ratio | as above | `edge.numeric` (integers above 2^53 lose their effect), `view.breakout_alpha_and_arms` (1.5e-12) |
| SE from the variance | as above | `edge.numeric` at 1e150: 4e-12 |
| upper-tail t quantile | `ppf(1-p)` | `level.alpha_values`, `explore.whole_window`, `view.breakout_q_values`, at levels of 1e-12: up to 7e-5 |

A p-value exactly on its threshold is selected (`directed.p_value_on_the_threshold`). The quadratic variance of a ratio, the near-flat update, the exact set's ends and `t.isf` of SciPy move nothing here. Library routines the last digits depend on: plain §11's, and C `log`. **Rounding noise around zero: no saved value.** The smallest nonzero effects, 1.8e-15 in `edge.numeric.integers_above_2_53`, are exact differences of large integers, and the other tiny values are levels and margins that were asked for. Digests depend on every digit of the plan and on versions; only the registration is comparable.

## 12. Published procedures

| Procedure | Source | Steps |
|---|---|---|
| Step-up selection at `q` | Benjamini and Hochberg (1995); positive dependence, Benjamini and Yekutieli (2001) | §3.3 |
| Interval after selection at `r·q/m` | Benjamini and Yekutieli (2005) | §3.3; capped at `alpha`, which only widens |
| e-BH | Wang and Ramdas (2022) | §3.5 |
| All guardrails at the full `alpha` | intersection-union test, Berger (1982) | §3.2, §4.3 line 5 |
| Bonferroni over primaries, arms, segments | | §3.2 |

The step-up counts sure non-rejections in `m`, so it is never more liberal than leaving them out. Constants: `q = 0.10`, `alpha = 0.05` are defaults only.

## 13. Result fields

| Field | Meaning |
|---|---|
| `role`, `alternative`, `null_lift`, `null_abs` | §2.2, §2.3; `role` is `exploratory` on every segment row |
| `lift.alpha`, `lift.level`, `abs_alpha` | the effective level of the shown interval (twice a one-sided one) and `1 -` it |
| `discovery` | selected; null outside BH and e-BH |
| `family_q`, `family_size`, `family_threshold` | `q`, `m`, `c` |
| `family_nominal_alpha` | the level before selection, on selected rows |
| `family_procedure`, `family_axes`, `family_guarantee` | `bh`, `e_bh`, `bonferroni`; §3.4; `finite_sample` or `asymptotic_sequential` |
| `multiplicity_status`, `allocation_alpha` | §2.2; §3.6 step 6 |
| `metadata.scope.families[]` | name, view, population, dimension, metric and date, policy (`correction`, `q`, `axes`, `guarantee`: `fdr`, `fwer`, `none`), members, `complete` |
| `decisions.cells[]` | `role`, `status`, `discovery`, `reason_codes`, `membership`, `direction` |
| `decisions.families[]` | `procedure`, `members` (verdicts), `status`, `reason_codes` |
| `decisions.program` | `status`, `reason_codes` |
| `family_id`, `identity_hash`, `source_snapshot_id`, `evidence_digest` | digests of the `store` unit; not needed by the method |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/plan.py`. File names and line counts below are the proposal's.*

**One core file, `plan.py`, about 330 lines** (estimate; my script's rules for §2 to §4 with their refusals, without finished rows, saved plan and log, measure 513 lines, comments and e-BH included). Pure functions over `Spec` and `Cell`; it reads no data and imports `cells`, `errors`, `numerics`, `spec`. Today: `dec` 1,053, `pln` 752, `pa` 93, `fam` 646, `msc` 785, `evl` 822, parts of `rnd`, `be`, `xf`, `fcr`.

| Function | Does | Lines |
|---|---|---|
| `tests(spec, reading) -> {Key: Test}` | role, side, null, level by §2.3 and §3.2; `use="member"` for secondaries and segment rows under `"fdr"` | 80 |
| `families(spec, cells) -> [Family]` | §3.4, two kinds only: the secondaries, and the segments (all metrics under `"fdr"`, per metric under Bonferroni). Families without a correction are not needed: no word of the API shows them | 40 |
| `select(p_values, q) -> (chosen, cut)` | §3.3; e-BH stays in the sequential unit, which selects its own | 25 |
| `settle(spec, reading, cells) -> [Row]` | cut, drop count reasons, select, cut again with `use="selected"` at `f`, keep the first p-value, set `role`, `alternative`, `selected`, `finding`; `follows` and `apart` cells | 110 |
| `decide(spec, rows, sample_ratio) -> Decision` | §4.3 | 75 |

**Data passed.** `Cell` in, `Row` out; one internal `Family(rule, q, members)`. The level split is computed in one place from `Arms.units` and the dates' own moments; no compiled plan is stored: a saved `Spec` says the same, because every rule here is a function of the spec.

**What the contract files lack**

1. **Side of a clustered rejection with an unresolved or negative control**: `Row.direction` ("higher", "lower", none) carries it. The cell must apply §4.1's test, since the plan never sees `c` and `var_c`. The docstring should say so: "on the metric's own scale, turned round for a negative control".
2. **A clustered cell with a margin in units** (`interval_only`): the API refuses margins on secondaries, so no family needs its p-value; a guardrail has `rejected` without one. Nothing to add. **Settled since:** margins stay on any metric, so a family can hold such a member: it is selected by the p-value its row does not show, as today, and the row's reason is `interval_only`.
3. **`NEVER_SELECTED`** (`cells.py`) matches §3.3 for whole-window rows. Under `by=` the count reasons `too_few_units` and `no_units` must drop out **before** `m` is counted; whole-window `too_few_units` must refuse (**settled since:** it stays in the family as surely not selected, as does `unknown_spread`). The rule belongs in `plan.py`; the set needs a sibling `NOT_A_MEMBER = {"no_units", "too_few_units"}` with that difference in its comment. The reasons of several covariates (§3.3) are missing from `REASONS`.
4. **The numbers behind a selection** (`m`, `c`, `q`) have no field on `Row`. Offer them in `extra` (`family_size`, `family_threshold`) or once on the result; `Effect.confidence` already shows `f`.
5. **`Test.level` with `use="selected"`** is the level of both sides together, "the cell halves it". For clustered cells today does not halve as a secondary (§3.3). Say in `Test` that a clustered cell cuts its set at `level` itself.
6. **`share(alpha, parts)`** (`numerics.py`) covers `down(alpha/n)`; the cut needs `down(k·q/m)`: call `down(Fraction(q) * k / m)`. A result of 0 must refuse; `share` does not.
7. **`Spec.segment_rule`** returns 0.10 when `segment_fdr` is unset. Today a plan's own `q` applies there when no view correction was named (§2.4). To reproduce a call with `q` changed, the comparison passes `segment_fdr=q`; the API's rule stays.
8. **`_check_plan`** refuses `alpha >= 0.5` for every one-sided call; today two one-sided primaries at 0.8 bind and only the run refuses. Same outcome, earlier.
9. **Narrower than today, by the API page**: margins only on guardrails (defect 3 disappears); no per-metric sensitivity rows (defect 2); one population per call; `metrics=` per call is another spec (first row of the disagreements). CORE's ruling "accept what today accepts" and the page disagree on margins: the page should win, and the comparison leaves those calls out. **Settled since:** the page now allows a margin on any metric, and the comparison keeps those calls, except where a one-sided plan makes today test for harm (a listed difference).
10. **Verdict words**: `Row.finding` for a guardrail that rejects is `no_worse`. `Decision.reasons` needs one word for "several populations", which no longer exists, and none for `integrity.unknown`.

**Not in the core.** Families of finished rows across calls (§3.6) have no word in the API; if wanted, `plan.select` and `use="selected"` serve them. The decision log and replay (§5.3) stay with `store`: a line needs the spec, the rule, `q` or `alpha`, the members and the outcome; replay is "load the result, call `decide` again, compare".

**Order of checks**, because a call has several faults: metric's own fields, the spec's words, roles against sides, then units' `check`. §7.2's order is not worth keeping.

## 15. Today's known-truth checks

Read, not run.

| Check | What it knows | Where |
|---|---|---|
| BH keeps the false discovery rate: mean at most 0.08 at `q = 0.10` with 10 of 20 nulls | simulated p-values | `tfam:231-248` |
| e-BH does over repeated looks, two-sided and one-sided; the wrong side is almost never selected | a Gaussian model whose e-value is exact | `tfam:253-313` |
| The deployed sequential family, stopped at the first discovery, stays below `q` plus a tolerance | 120 simulated experiments, exact upper bound | `tfam:438-482`, `tasy:555-580` |
| Intervals of selected finished rows miss at most a share `q`; the uncorrected ones miss more | 2,000 simulated families of 8 | `txf:1201-1241` |
| One-sided reissued bounds do too | simulated secondaries | `tone:10-20` |
| A guardrail is certified at most at `alpha` when the loss equals its margin | simulated arms | `tpow:321-340` |
| The step-up against hand-computed selections; e-BH equals BH on `1/e` | arithmetic | `tests/estimation/test_family.py` |

Nothing today checks the program verdict against a known truth: no test says how often it passes when a guardrail is harmful, or when several primaries are null.
