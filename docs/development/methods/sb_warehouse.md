# Switchbacks read from a warehouse: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) does when a switchback is declared in definitions and its roster, assignment log, events and forecasts are warehouse tables. The statistics are those of `docs/development/methods/switchback.md` (cited as **SB §**); this note covers what comes before them: how rows become exact period values, how the schedule and its source are checked, time zones and calendars, and every refusal. It is proven: a script that follows this note and SB recomputes `pilot/cases/sb_warehouse_old.json.xz` from the raw tables (`pilot/evidence/sb_warehouse/method/recompute.py`, with `declared.py`, `events.py` and `standin.py`; report `pilot/evidence/sb_warehouse/reports/method.md`). Every compared number is bit-identical, also on 500 random warehouses. "Ran" means today's package was run on DuckDB 1.5.5 with one thread through ibis 12.0.0; call names are those of the saved file.

**File keys.** Under `increment/`: `swh` query/switchback_source.py · `swc` query/_switchback_calendar.py · `ts` query/_timestamps.py · `rr` query/_relation_resolver.py · `ses` query/session.py · `sm` semantics/models.py · `asg` semantics/assignment.py · `ld` semantics/loader.py · `des` semantics/design.py · `adm` _switchback_metric_admission.py · `rf` _switchback_refusals.py · `prc` _switchback_procedures.py · `study` _study.py · `dec` decision.py · `bld` builders.py · `bind` _binding.py · `con` estimation/contrast.py · `sb` switchback.py · `fv` _frame_validation.py · `led` _assignment_ledger_contract.py · `evs` _evidence_scopes.py · `dig` readouts/_source_digest.py · `scope` readouts/_contrast_scope.py. Under `docs/`: `gsb` guides/switchback.md · `rsb` reference/switchback-inference.md. Tests are cited by path in the last part but one.

**Where the line is drawn.** In scope: the `design:` block of a switchback, its four relations, the calendar, the checks on all of them, the period values, and what a run adds to a row. Other units: every estimator, interval, p-value and lift, admission formulas, the draw and the diagnostic's fields (SB §2 to §4, §8, §9); the level split (SB §4.4); definitions files in general, the saved catalog and `run()`'s shared options (`warehouse_defs`); health checks and decisions built from finished rows (`srm_health`, `decisions`).

**Notation.** `w`, `o`, `k`, `b`: washout, observation, carryover and burn-out steps; `S = w + o + b`; `K` periods per cycle; `C` cycles; `U` units. A *key* is `(unit, cycle, period)`; a *cell* is a key and a step. `s.` stands for `source.frame.switchback.`; the word after `·` is the refusal's `reason`.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| Fact columns are integer, DECIMAL "or (for a conversion) boolean" (`gsb:1336`, `rsb:74-76`) | Only floating types are refused (`swh:423-429`). A BOOLEAN fact runs for a mean, a ratio and an adjusted mean; true counts 1 | ran: `directed.boolean_facts` |
| Cycle, period and step columns "must have an integer type" (`gsb:1333`, `rsb:73-74`) | HUGEINT, which the database counts as an integer type, is refused as `DECIMAL(38, 0)` | ran: `metric.key_types` |
| Fewer than two units refuse with `s.units` (`rsb:472-474`) | A run refuses with `estimation.contrast.switchback_unit_inference` (`con:1258-1259`), and only when some unadjusted pair would be estimated. `s.units` is raised for an empty roster only (`swh:945-952`) | ran: `refuse.roster`, `directed.one_unit` |
| Live reads refuse with `source.switchback.capture_required` (`rsb:79`) | So does a HUGEINT response of 1e38 or more, with advice about TEMP privilege | ran: `directed.total_limits.HUGEINT_at_1e38`; cause in §3.2 |
| "copies … into warehouse TEMP tables" (`gsb:1453-1455`) | One TEMP table holds all of them, one `UNION ALL` branch each (`ses:2288-2324`) | read |
| Null units and null arms have refusals of their own (reasons `null_unit`, `null_group`: `swh:926-932`, `swh:1505-1511`) | A NULL arrives as NaN, so the tests for `None` never fire (defect 1) | ran: `directed.null_labels`, `refuse.roster.null_unit` |

**The two routes differ** on the same rows. The rest agrees: 184 comparisons, floats within 8.3e-14 (reference report).

| Input | Warehouse | Dataframe |
|---|---|---|
| coin per window with a probability per arm | `s.assignment` · `per_arm_probabilities` | runs |
| conversion values other than 0 and 1 off a calendar | non-zero is an event | `s.numeric` · `non_binary_conversion` |
| several rows in one cell off a calendar | combined | refused |
| integer events of one step past 64 bits, on a calendar | exact | refused (SB §1.3) |
| a floating fact | refused | runs |
| one unit, several arms, every unadjusted pair unavailable | unavailable rows | `s.units` |
| the law | the declaration as written, never compared with the log's draw (`gsb:1498-1502`) | a drawn schedule must match its declaration |

**Behaviour that looks like a defect** (reproduced, not fixed; ran unless marked). Numbers 1 to 9 are in the reference lane's report too; causes are added here.

1. **NULL labels are read as NaN.** A NULL roster unit is reported as an unrecorded assignment of unit `nan`, a NULL arm as `non_string_label`, a NULL log unit as `unit_not_text` (`swh:970`). One NULL in the log's cycle or period column turns the whole column into floats, so the refusal names the first row's valid value, `0.0` (`directed.null_labels`).
2. **The snapshot id does not say which responses were read.** It leaves floats out of what it hashes (`dig:14-17`), so for a mean or a conversion it stays the same when the responses and the estimate change; for a ratio and an adjusted mean, whose statistics hold exact numbers, it does change (`directed.snapshot_id_by_metric`).
3. **A large HUGEINT refuses with advice about privileges.** Ibis reads HUGEINT as `DECIMAL(38, 0)`; a value of 1e38 fails that cast inside the copy (`ses:2300-2309`), any failure of the copy counts as a missing privilege (`ses:2467-2474`, `swh:1375-1382`).
4. **Totals are refused far below what the type holds**: §3.2.
5. **Rows of one step whose running total passes 2^127 refuse though their sum is small**, and the refusal names no period (`directed.total_limits.DECIMAL_38_0_rows_of_a_step_cancel`). With several DuckDB threads the location is also lost in other cases.
6. **Errors without a code**: §7.6.
7. **`invalid_period_assignment` puts the column's name in `period`** (`swh:171`).
8. **A conversion may read any number, a mean any flag**: tables above.
9. **An experiment edited after binding** is refused by the name of a field only (`bind:215-229`).
10. **On a calendar, a value column spelled `Cycle` or `STEP` is silently replaced** by the computed cycle or step number: the estimate is that of the clock (0.0 instead of 4.5). Column names are compared with case, the database ignores it (`swc:114-124`). Exactly `cycle` or `period` is an uncoded error; `step` and `group` are read correctly (`directed.calendar_name_clashes`).
11. **A blank unit `''`** refuses with the code of another feature, `evidence.assignment.invalid` · `missing_identity` (`led:291-293`), after every schedule check.
12. **Column names are case-sensitive, relation names are not** (`directed.column_name_case`).
13. **One unit**: `assignment_diagnostic` answers, the mean refuses at `run`, a ratio gives a point without an interval, an adjusted mean gives no point (`directed.one_unit`).
14. **`run(metrics=[...])` skips the refusals of the other metrics**: a floating fact of an unread metric is not reported (`directed.metrics_read_by_a_subset`).
15. **A step of a month is 30 days and one of a year 365**, without a word (`directed.calendar_step_words`): `step: P1M` drifts off the calendar months.
16. **Shares are compared bit for bit.** `treatment: 0.5000000000000001` is refused on a paired law, one float above 1/3 is accepted for a per-arm count, two floats above is not (`directed.allocation_rules`).

## 1. The data

### 1.1 The declaration

`design:` of an experiment, `mechanism: switchback` (`sm:2010-2021`):

| Field | Value | Default |
|---|---|---|
| `assignment` | law, window, `periods_per_cycle`, optional calendar: SB §1.2, §1.3, §2 | required |
| `cycles` | a positive integer, not a flag, float or text (`sm:2151-2162`) | required |
| `roster`, `schedule`, `observations` | a relation: `name`, `schema.name` or `catalog.schema.name`, or a mapping of `name`, `schema`, `catalog`; each part must be an SQL identifier (`sm:1994-2007`, `sm:704`) | required |
| `forecasts` | a relation | none |
| `columns` | column of each role (§1.2) | the role's own name |
| `complete_event_metrics` | names of metrics whose absent steps mean zero; distinct (`sm:2174-2185`) | none |

From the experiment itself: `control_group`, optional `allocation`, `plan`, `entity`. Types are read loosely: `"1"`, `1.0` and `1` are the same number of steps, `"0.5"` the same probability; a flag is refused, and the carryover order must be a true integer (`asg:267-279`; ran: `directed.declared_types`).

Metrics and facts come from the same definitions. A fact has a name and a `column`. Which column of `observations` a fact reads (`swh:220-234`):

| | `column: x` | `column: null` |
|---|---|---|
| no calendar | `x` | the column named like the fact |
| calendar | `x` | no column: every event row counts 1 |

The fact source's own SQL is never run (`gsb:1333-1335`).

### 1.2 Roles and columns

Defaults: `unit`, `cycle`, `period`, `step`, `group`; `timestamp` on a calendar (`sm:1983-1991`, `swh:387-389`).

- `period: null` is allowed under a coin per window: every row has period 0. `step: null` needs, besides, a window of one step (`w=0, o=1, k=0, b=0`): every row has step 0 (`rf:195-211`, `swh:329-339`).
- A calendar replaces `cycle`, `period` and `step` on the events: the step role must be absent or null; the events need only the unit and the timestamp (`rf:187-194`, `swh:391-395`, `sm:2073-2095`). `cycle` and `period` still name columns of the log and the forecasts.
- Roles must be distinct. On a calendar the timestamp counts and the step does not (`sm:2118-2138`).

| Relation | Columns read | Rows |
|---|---|---|
| roster | unit | one per unit |
| schedule | unit, cycle, period, group; no step | one per key |
| observations | the four keys, or unit and timestamp; the fact columns of the metrics read | any number per cell |
| forecasts | unit, cycle, period, `forecast_at`, `assigned_at`, the forecast columns (names of the clocks are fixed, `swh:1174`) | one per key |

A column that no metric reads is ignored, whatever its name or type.

### 1.3 Roster and log

- Units are ordered by `repr` of the text (`swh:944`): plain text order, except that names holding an apostrophe come before all others, because Python quotes them with `"`. This order decides which key a refusal or an unavailable row names, never a number (ran: `directed.unit_names`).
- The grid is `units × 0..C-1 × 0..K-1` (`swh:1016-1021`). The log must hold each of its keys exactly once and nothing else.
- Each arm label must be non-empty text and either the control or a declared treatment.
- Per unit and cycle, each treatment has its declared number of periods: 1 under the paired laws, `m`, or `m_a` per arm; a coin per window has no quota (`swh:133-174`).
- Then the schedule is admitted by SB §2.2, for the whole roster, before a response is looked at.

### 1.4 Which rows count

A cell is **retained** when `w + k <= step < w + o` (`swh:702-706`). Rows of other steps must still have a logged key and `0 <= step < S`; their values are never read, so a null there is harmless.

### 1.5 Arms and shares

As SB §1.5, with these additions (`bld:208-268`, `swh:1524-1571`, `study:102-127`):

| Law | `allocation` omitted | Written |
|---|---|---|
| paired orders | refused | exactly `0.5, 0.5` |
| fixed count `m` of `K` | refused | control `(K-m)/K` or `1-m/K`; treatment `m/K` or `1-(K-m)/K`, as floats |
| fixed count per arm, at least two treatment arms | derived: `m_a/K`, control the rest (`sm:2968-2972`) | each share within one float step (`ulp`) of `m_a/K` |
| coin per window, chance `p` | derived from the log: the one label that is not the control gets `p`, the control `1-p`. The log is read when the experiment is bound, only its arm column | treatment `== p` and `control + p == 1.0` |

Every written allocation: `|sum - 1| <= 1e-12`; each share above 0, the control among them (`des:127-144`). A mapping of counts with one treatment arm is refused.

### 1.6 Forecasts

Read only for metrics whose plan entry says `decision_method: {name: cuped, variance_reduction: cuped, covariates: [{name: <column>, kind: continuous}]}` (`adm:134-151`). Let `F` be the relation:

1. `max(forecast_at) < min(assigned_at)` over the whole relation, no null in either, at least one row (`swh:1253-1273`). The two clocks are only compared with each other: both DATE, or both TIMESTAMP with the same zone (`swh:1198-1212`).
2. Its keys are exactly the grid of §1.3, each once.
3. A null forecast, or NaN in a floating column, is missing: only the metrics that use the column become unavailable. An infinity refuses.
4. A value counts exactly: a DOUBLE as its binary value, a DECIMAL as written.

## 2. Calendars and time zones

### 2.1 Reading a time

| Stored type | Read as |
|---|---|
| timestamp without a zone, any precision | UTC, whatever the session's zone |
| timestamp with a zone | its instant, converted by the database's own function, never by a cast (`ts:47-109`) |
| DATE, text, number | refused (`swh:404-409`) |

The stored precision is kept: an event one nanosecond before a boundary belongs to the earlier step (ran: `directed.calendar_clock_types`). The zone conversion exists for DuckDB, Postgres, Snowflake and BigQuery; every other database raises an uncoded error (`ts:77-98`; read).

### 2.2 Placing an event

With `start` in UTC and `step` a whole number of microseconds `d` (`swc:90-124`):

```
i      = floor((t - start) / d)            t, start in the column's own precision
step   = i mod S
period = (i div S) mod K
cycle  = i div (S*K)
end    = start + d*C*K*S                   (asg:522-540)
```

An event counts when `start <= t < end`; earlier and later ones are counted and dropped, whichever unit they name (`swc:28-58`). There is no daylight-saving rule: steps have a fixed length in UTC, so after a clock change a daily step begins an hour later by the local clock, and local times stored without a zone land in the wrong step (ran: `directed.calendar_daylight_saving`; the same feed gives 67.2 with zones and 37.2 without).

The calendar's own fields (`asg:299-353`): `start`, a date and time with a zone, as ISO 8601 text or a native YAML time; `step`, a positive duration, as ISO 8601 (`PT1H`, `P1D`) or as `1 day`, `1:00:00`, `1 days 12:00:00`. A week is 7 days, a month 30, a year 365.

### 2.3 Combining the events of a step

As off a calendar (§3.1). An occurrence fact is the number of event rows of the step, nulls elsewhere in the row included; it needs `aggregation: count` or none.

## 3. From rows to period values

### 3.1 One metric

For each key and each retained step present, over its rows (`swh:687-748`):

| Kind | A step's value | A period's value | A step is null when |
|---|---|---|---|
| mean | sum of the non-null values, exact | sum of the steps | any row is null |
| conversion | is any non-null value not 0 (or true)? | any of the steps | any row is null |
| ratio | the two sums | the two sums | either column is null in any row |

A step is **unmeasured** when it is null; or when it has no row, unless the metric is in `complete_event_metrics` and is not a ratio (`swh:821-838`). Then:

- `missing_count` = unmeasured steps, null and absent together, over all keys.
- `first_missing_key` = the first key in roster order with an unmeasured step, and its smallest such step (`swh:495-518`).
- Two arms: one unmeasured step makes the whole metric one unavailable row; `arm` is the arm of the first key (`swh:528-543`).
- Counts per arm: only the pairs that hold the arm are unavailable; the row names the control if the control lost a step, else the treatment, with that arm's own count and first key (`swh:564-591`, `sb:3177-3216`).
- A period without rows, of a metric with a complete feed, is 0 (a conversion: no event).

The period values are exact whole or decimal numbers and go to SB §3 unchanged: `outcome[u][c][k]`, and `denominator`, `forecast` the same way.

### 3.2 The largest total

Ibis gives the sum of a `DECIMAL(p, s)` or HUGEINT column the type `DECIMAL(38, max(s, 2))`. The total of one period refuses when

```
|total| >= 10^(38 - max(s, 2))      1e36 for a whole-number HUGEINT or DECIMAL(38,0); 1e34 at scale 4
```

or when the database's own 128-bit running sum of one step's rows passes `2^127 / 10^s` (`swh:81-85`, `swh:749-807`). The refusal names the first such period in roster order; steps that cancel within a period are fine, because only the period's total is converted. Sums of columns up to 64 bits are added in 128 bits and have no such limit. A conversion has no total. Ran: `numeric.overflow`, `directed.overflow_by_design`, `directed.total_limits`. Other databases have their own sum types (read).

## 4. What a run adds to a row

Interval, p-value, lift and level: SB §4. The plan is SB §4.3 with these rules of the warehouse route (`prc:50-84`, `bld:233-240`):

- An unadjusted mean or conversion on a unit-grain order law gets the t reference; nothing else may be declared.
- `alpha` of a primary: the largest float not above `alpha / (primaries × treatment arms)`; of a guardrail: `alpha`.
- `run(metrics=[...])` reads fewer metrics and changes no level.

## 5. State between calls

### 5.1 What is kept

Nothing is saved between runs. Each run, and each diagnostic, copies its relations anew in one `CREATE TEMP TABLE … AS` statement, so all are read at one moment, and drops the copy afterwards (`swh:1394-1482`, `ses:2241-2344`). A second run on the same reader sees changed tables (ran: `state.runs_on_one_reader`). The copy holds only the columns of §1.2 and, on a calendar, only the events inside the horizon with four counts beside them (`swh:1438-1468`).

The bound experiment stores the declaration, with the derived allocation filled in and the calendar step written `PT86400S` (`asg:355-367`). A run compares the experiment with the one its reader was built for; the first difference is refused by name (§7.4).

### 5.2 The snapshot id

`source_snapshot_id` is a digest of canonical JSON of the evidence behind the rows, with every float replaced by null (`dig:14-58`, `dig:94-101`). It is recorded, not recomputed: its text depends on today's internal containers. What it can tell is defect 2. The new design should hash the exact period values (§14).

## 6. Unavailable results

Those of SB §5, with two facts filled as §3.1 says. The forecast row names the count of missing forecasts and the least such key in plain text order (`fv:1478-1485`). Several-arm pairs without position support: SB §2.3.

## 7. Refusals

Kind: **A** wrong argument, **D** bad data, **U** unsupported. **V** protects validity, **H** is input hygiene. Class today: `InvalidRequestError` for A and D, `CapabilityError` for U; what the loader raises becomes `DefinitionError`, except U (`ld:381-411`). Every row ran unless marked *read*.

### 7.1 Loading the definitions, in the order checked

Fields are read top to bottom. A coded refusal stops at once; a malformed field (`definition.validation`, naming the field) is collected and raised after the fields that remain. So a bad `cycles` is reported before a negative washout, and a negative washout before a carryover out of range (ran: `directed.first_refusal_on_load`).

| Condition | Kind | Code · reason | | Cite |
|---|---|---|---|---|
| `contrast_references` present, even null: coin per window; counts for several arms; other fixed counts or a shared order; any other law | U | `source.switchback.contrast_reference` · `window_law_reference`; `several_arms`; `order_without_envelope`; none | V | `sm:2023-2071` |
| a chance not in (0, 1); a count not a positive integer; an unknown law, grain or field; `periods_per_cycle` not 2 on a paired law; washout or burn-out below 0, observation below 1; a required field absent | A | `definition.validation` | H | `asg:377-410`, `asg:262-265` |
| a flag as a number of steps; a carryover order that is not an integer; not `0 <= k < o` | A | `definition.assignment.reject_bool`; `….carryover_order_type`; `….carryover_order_range` | V | `asg:267-292` |
| chances per arm totalling 1 or more | A | `s.assignment` · `treated_probability_total` | V | `asg:170-186` |
| fixed count with `K < 3` or treated `>= K`; a coin with `K != 1` | A | `definition.assignment.fixed_count`; `….bernoulli_window_periods` | H | `asg:412-427` |
| calendar: `start` a number; without a zone; `step` a number; not above 0 | A | `definition.assignment.calendar` · `numeric_start`; `naive_start`; `numeric_step`; `nonpositive_step` | H | `asg:309-353` |
| `cycles` not a positive integer | A | `s.observation_design` · `supply a positive integer` | H | `sm:2151-2162` |
| a relation of more than three parts, or a part that is no identifier | A | `definition.single_sql_identifier` | H | `sm:1994-2007` |
| the same metric twice in `complete_event_metrics` | A | `s.observation_design` · `supply distinct nonempty names` | H | `sm:2174-2185` |
| roles that do not fit (§1.2) | A | `s.columns` · `timestamp_without_calendar`, `step_with_calendar`, `period_required`, `step_required`, then `overlapping_roles` | H | `rf:171-211`, `sm:2097-2139` |
| counts per arm that include the control | A | `s.identification` · `invalid_allocation` | H | `asg:501-508` |
| a share of 0 or less, or no share for the control | A | `design.allocation.invalid` | H | `des:137-144` |

Then, over the whole file, per experiment (`sm:3769-3824`, `adm:174-327`):

| Condition | Kind | Code · reason | | Cite |
|---|---|---|---|---|
| `cluster` | A | `s.assignment` · `clustered_assignment` | V | `sm:3782-3787` |
| trigger, pre-periods, breakouts or factors | U | `s.plan` · `unsupported_design_options` | V | `sm:3788-3799` |
| the calendar's end is past year 9999 | A | `s.observation_design`, field `cycles` | H | `asg:530-539` |
| a metric other than mean, conversion, ratio | U | `s.metric` · `unsupported_metric_type` | H | `adm:195-206` |
| covariates on a plan entry; several covariates | U | `s.metric` · `cuped_linear_construction_unsupported` | V | `adm:210-223` |
| per metric in plan order: filters; an aggregation other than sum (an occurrence on a calendar: other than count); winsorization | U | `s.metric` · `unsupported_measure`; the same; `ignored_metric_option` | V | `adm:226-260` |
| an adjusted metric that is not a mean; a CUPED method under another name; a covariate that is a property or may be missing | U | `s.metric` · `cuped_requires_mean`; `ignored_metric_option`; `invalid_forecast_declaration` | V | `adm:64-109` |
| adjustment without `forecasts`; `forecasts` without adjustment | U | `s.metric` · `pre_assignment_forecasts_required`; `unused_forecasts` | H | `adm:154-171` |
| `window_days` on a metric read | U | `s.metric` · `unsupported_metric_option` | V | `adm:321-326` |
| a complete feed of a metric the plan does not name | U | `s.event_coverage` · `zero_policy_not_declared` | V | `sm:3815-3824` |
| an unknown metric or fact, another entity, an occurrence fact summed | A | `definition.invalid`, last, all faults together | H | `sm:3480-3488` |

Before both tables, a metric's own block may refuse (`definition.ratio.metric_numerator_denominator`, `definition.metric_base.rollout_cost_preferred`, `definition.method.covariates`, `definition.analysis.appears_more_once`): unit `warehouse_defs`.

### 7.2 Binding the experiment, in the order checked (`bld:208-281`)

| Condition | Kind | Code · reason | | Cite |
|---|---|---|---|---|
| a coin with a chance per arm, even one arm | A | `s.assignment` · `per_arm_probabilities` | V | `asg:210-230` |
| the plan, in this order: `q` other than 0.10; view multiplicity; a method, sensitivity or prior on an entry; a relative margin; sequential inference | U | `s.plan` · `multiplicity_q`; `view_multiplicity`; `unsupported_plan_override`; `relative_margin`; `unsupported_inference` | V | `dec:638-698` |
| a guardrail without a direction; a one-sided plan against a primary's direction; a guardrail without a margin | A | `plan.guardrail.direction`; `plan.primary.alternative_direction`; `plan.guardrail.margin_required` | V | `dec:856-873`, `dec:982-983` |
| secondaries | U | `s.plan` · `family_inference` | V | `dec:702-713` |
| a one-sided test at a level of 0.5 or more | A | `decision.arm_decision.one_sided_alpha` | V | SB §6; *read* here |
| counts per arm: other arms than the law's, or one treatment arm; shares not totalling 1; a share off by more than one float step | A | `s.identification` · `invalid_allocation`; the same; `unequal_allocation` | V | `study:69-99` |
| a coin without shares: the log relation or its arm column is missing; a label is null, empty or no text; not exactly one other label | D | uncoded; `s.columns` · `missing_columns`; `empty_label`, `non_string_label`; `s.identification` · `invalid_allocation` | V | `swh:1543-1566` |
| no shares; not exactly one treatment arm | A | `facade.study.switchback_study.identification_allocation_exactly`; `….identification_exactly_one` | H | `study:262-277` |
| shares not totalling 1; shares that differ from the law's | A | `s.identification` · `invalid_allocation`; `unequal_allocation` | V | `study:102-127` |
| a fact of a metric read with a `missing` policy | U | `s.metric` · `ignored_metric_option`, field `missing` | V | `swh:188-208` |

### 7.3 Before the copy

| Condition | Kind | Code · reason | | Cite |
|---|---|---|---|---|
| `coherence="live"` | A | `source.switchback.capture_required` | V | `evs:514` |
| the reader is closed; it was built for another or an edited experiment | A | `kernel.run.reader_closed`; `kernel.run.execution_unavailable`, with `field` | H | `bind:215-246`, `bind:373-381` |
| a relation does not exist, in the order roster, schedule, observations, forecasts; also a forecasts relation that no metric of this run uses | A | uncoded `TableNotFound` | H | `swh:313-328` |
| a column is missing: roster, then log, then observations; all missing names of one relation | A | `s.columns` · `missing_columns` | H | `swh:411-421`, `swh:1424-1434` |
| the timestamp column is no timestamp | D | `s.calendar` · `not_a_timestamp` | H | `swh:404-409` |
| a fact is FLOAT or DOUBLE (also inside a conversion) | D | `source.switchback.float_fact` | V | `swh:423-429` |
| forecast columns missing or repeated; the unit not text; cycle or period no whole number; the clocks of two types; a forecast not numeric or a flag | U | `s.metric` · `forecast_columns`; `forecast_keys`; the same; `forecast_clock_dtype`; `nonnumeric_forecast` | V | `swh:1165-1220` |
| the copy fails | D | `source.switchback.capture_required` | V | `swh:1375-1382` |

### 7.4 On the copy, in the order checked (`swh:1343-1354`)

| Condition | Kind | Code · reason | | Cite |
|---|---|---|---|---|
| a unit twice in the roster; no unit | D | `s.schedule` · `duplicate_roster_units`; `s.units` · `empty_roster` | V | `swh:933-952` |
| log rows in stored order, each row in this order: unit no text; cycle, then period, no whole number; outside the grid; a key again; the arm null or no text, or empty | D | `s.schedule` · `unit_not_text`; `s.domain` · `non_integral_domain`; `s.schedule` · `off_schedule_assignment`; `duplicate_assignment_cells`; `s.columns` · `non_string_label`, `empty_label` | V | `swh:966-1015` |
| keys without a row: their number and the first | D | `s.assignment_unrecorded` | V | `swh:1022-1030` |
| an arm nobody declared | D | `s.schedule` · `third_arm` | V | `swh:1031-1041` |
| the wrong number of periods of an arm in a cycle | D | `s.schedule` · `invalid_period_assignment` | V | `swh:1050-1059` |
| admission, SB §2.2 | D | `s.schedule` · `shared_block_order_mismatch`, `implausible_realized_split`, `shared_schedule_missing_cycle_order`, `missing_position_support`, `insufficient_windows_per_arm` (at most 20 units named, in name order) | V | `swh:1061-1063`, `sb:1996-2241` |
| a unit named `''` | D | `evidence.assignment.invalid` · `missing_identity` | H | `swh:1064-1071`, `led:291-293` |
| calendar: any null time; else events, but none inside | D | `s.calendar` · `null_timestamp`; `no_events_in_horizon`. A feed without a row passes | V | `swc:70-87` |
| forecasts: no row, a null clock, or not earlier; a null key; a key off the grid; a repeated key; a grid key without a row; an infinity. A fault of a key off the grid, repeated or absent names the least such key | U | `s.metric` · `forecast_not_pre_assignment`; four times `forecast_keys`; `nonfinite_forecast` | V | `swh:1269-1341` |
| events off a calendar: cycle, period, step no whole number (by type, in that order); null in any | D | `s.domain` · `non_integral_domain` | H | `swh:622-655` |
| an event of a key the log lacks; a step outside `0..S-1`. The least cell is named, nulls last | D | `s.schedule` · `off_schedule_observation` | V | `swh:656-685` |
| then per metric in plan order: a total too large (§3.2), checked before unmeasured steps | D | `s.numeric` · `aggregated_outcome_overflow` | H | `swh:759-807` |
| last: fewer than two units, unit grain, not a coin, and some unadjusted pair with both arms measured and its positions supported | D | `estimation.contrast.switchback_unit_inference` | V | `con:1252-1260` |

`assignment_diagnostic` makes the checks of roster, log and, on a calendar, timestamps and horizon; it reads no fact, forecast or event key (`swh:1084-1099`, `swh:1409-1423`).

### 7.5 Which of two faults is reported

The one earlier in the tables above; within a relation's rows, stored order for the log and least key for forecasts and events; then the metric's place in the plan. Ran in 37 pairs (`directed.first_refusal`, `…_on_a_calendar`, `…_on_load`).

### 7.6 Errors without a code (all ran)

| Input | Error |
|---|---|
| a relation that does not exist | `TableNotFound` |
| unit column of the events not text | `IbisTypeError` |
| a text or date fact: conversion; mean or ratio | `IbisTypeError`; `AttributeError`, both after the checks on event keys |
| a fact on a role column off a calendar, or on the calendar's `cycle` or `period`; a ratio of two facts on one column | `IbisInputError` |

The new unit should refuse each with a code.

### 7.7 Never raised on DuckDB (*read, not run*)

`s.missingness` · `null_unit`, `null_group`; `s.numeric` · `aggregated_outcome_nonfinite` (`swh:878-891`); `nonfinite_forecast` for a NaN inside a NUMERIC column (`swh:1322-1328`); a cast or sum error of another database; `refuse_assignment_selection` of `swh:1101-1150`, which no public call reaches.

## 8. Missing data

| Situation | Result |
|---|---|
| no row in a discarded step, or a null there | nothing |
| no row in a retained step | unmeasured; zero with a complete feed, except for a ratio |
| a null value in a retained step, also beside other rows | unmeasured, always |
| an empty events table | every metric is unavailable; one with a complete feed is 0 in every period and ends as `zero_standard_error` (`calendar.unplaceable_events`) |
| no log row for a key | the study refuses |
| a null forecast; no forecast row | the metric is unavailable; the study refuses |
| an event outside the calendar | dropped and counted |
| an event of an unknown unit inside the calendar; outside | refused; dropped and counted (`directed.events_off_the_schedule`) |

## 9. Random procedures

None. Schedules are drawn before launch (SB §8) and only read here.

## 10. Reliability notes and diagnostics

SB §11.1 and §9. The diagnostic's `events_before_start` and `events_after_end` are the counts of §2.2, null without a calendar (`swh:363-371`). A row lists the approximate references of all rows of its own pair of arms (`scope:44-60`). Loading warns `definition.metric.variable_window_days_none` once for means and conversions without `window_days` that no switchback reads (`ld:178`).

## 11. Numerical care that changes outputs

Each exact step was replaced by floats, one at a time; "moves" counts changed fields in the rows and refusals.

| Exact step | Plain floats instead | Saved calls that move |
|---|---|---|
| each value exact (integer or decimal) | round each value to a float, then add | `numeric.large_integers` (estimate 8.42 becomes 8.83 above 2^53, 60 fields), `numeric.decimals_and_offsets` (0.004417 becomes 0.004430 at an offset of 1e12, 16 fields), `directed.overflow_by_design` and `directed.total_limits` (a total just below the limit rounds onto it and is refused; elsewhere 7e-16) |
| period totals exact | round each total; or add floats in row order | the same four calls, by as much |
| exact limit of §3.2 | compare as floats | `directed.overflow_by_design`, `directed.total_limits`: a total just past the limit passes |
| whole microseconds or nanoseconds | float seconds | `directed.calendar_clock_types` (0.53 relative) |
| the column's own precision | round to microseconds | `directed.calendar_clock_types` |
| exact forecasts | round each forecast to a float | none |

Off those calls nothing in a row moves by a bit: SB rounds only at the end. The last digits of rows depend on what SB §10 names; reading depends on no numerical library, only on the database's integer and decimal sums.

**Saved values that are rounding noise around zero:** only the 43 non-zero values of `agreement.largest_relative_gap_within_1e-9`, between 2e-16 and 8.3e-14: the distance between today's two routes, which exists because the dataframe holds floats. A rewrite should be held to "at most 1e-9", not to the digits; the counts beside them (`unequal.*`) are of the same kind. The small lifts of `numeric.large_integers` and `numeric.decimals_and_offsets` (4e-16, 2e-15) and the small p-values are true values and must reproduce.

## 12. Published procedures

None of its own. Times of day in a zone use the database's own zone tables; durations are fixed lengths (§2.2).

## 13. Result fields

The fields are SB §11, computed from the declaration instead of a frame. What this route sets:

| Field | Value |
|---|---|
| `failure_context` of an unobserved metric | `metric`, `reason`, `missing_count`, `first_missing_key` = [unit, cycle, period, step], `arm` |
| `failure_context` of a missing forecast | `metric`, `reason`, `column`, `missing_count`, `first_missing_key` = [unit, cycle, period] |
| `forecast_column` | the forecast of an adjusted metric |
| `coherence` | always `captured` |
| `source_snapshot_id` | §5.2 |
| `events_before_start`, `events_after_end` | diagnostic only |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/switchback/warehouse.py`. File names and line counts below are the proposal's.*

**Recommendation.** One new file, `increment/switchback/warehouse.py`, that turns tables into the `Panel` the rebuilt unit already analyses. It runs one aggregating query instead of copying rows to a TEMP table.

```python
design = incr.switchback.Schedule(
    law,
    con.table("log"),
    units=con.table("stores"),
    cycles=28,
    control="control",
    unit="store_id",
    time="ordered_at",
)
incr.analyze(con.table("orders"), design=design, metrics=[incr.mean("fee", missing="zero")])
```

`read(data, spec, needs)` of the switchback unit is called for a dataframe and for a table alike (CORE.md: a design's own `read` comes before a data source's). For a table it does, in this order:

1. **Check types from the schemas**: columns, whole-number keys, timestamp, exact facts, forecast clocks. No row read.
2. **One statement**: a tagged `UNION ALL` of five small aggregates, so all are from one moment, with no TEMP privilege and no `capture_required`:

| Branch | Rows | Columns |
|---|---|---|
| roster | U | unit |
| log | about U·C·K | unit, cycle, period, arm |
| periods | at most U·C·K, and any key off the log | key; per fact the exact sum, "any not zero", steps present, null steps, first null and first absent retained step; least and greatest step |
| forecasts | U·C·K | key, value; both clocks' extremes and null counts on each row |
| horizon | 1 | null, before, inside, after |

3. **Check in Python** in the order of §7.4 and build `Panel(law, units, cycles, labels, measures, …, events_outside)`; then admission, estimates and rows run as they are.

The structure passed on is `Panel` (SB §12), as `Reading.payload`. Its `Measure` already holds exact values, `unobserved` by arm and the forecast.

| File | Holds | Lines (estimate) |
|---|---|---|
| `switchback/warehouse.py` | schema checks 60, the statement with calendar and sums 130, rows to `Panel` 110 | 300 |
| `switchback/panel.py` | split so that log, quota and forecast checks take plain rows; today they take a dataframe | +30 |
| `switchback/declare.py` | a `Schedule` whose log and roster are tables, saved as relation names | +40 |

Anchor: `events.py`, the recomputation of the same steps with raw rows, is 530 lines with every refusal of §7.3 and §7.4 and the float variants. The finished switchback unit came to 1.8 times its estimate; expect 370 to 650.

**Alone, without the warehouse unit**: everything above. It needs only Ibis tables. **Asked of the warehouse unit** (`increment/warehouse/`): the zone conversion of §2.1 as one shared function (`_instant` in the pilot's `warehouse.py` is the start); loading YAML into this `Schedule` and spec, with §7.1; the test that all tables share one connection; reopening a table from its saved name.

**What the contract files lack for this unit**

| File | Lacks |
|---|---|
| `design.py`, API.md | a schedule whose log and roster are tables. `units=` and `cycles=` must be given: a log cannot show what it lacks |
| `cells.py` | `Reading.source` is there, but nothing says what to hash: hash the periods branch, so that changed responses change the id |
| `errors.py` | nothing: `details` holds the cell. But unit ids are hidden, and §7.4 names them: refuse with cycle, period, step and a count, and the unit's position |
| `metrics.py` | nothing: `missing="zero"` replaces `complete_event_metrics`. It must stay refused on a ratio. Counting events needs a metric over rows; today it is a fact without a column |
| `_units.py` | who leads for `incr.measure` sources under a schedule. Proposed: a schedule takes tables only, and refuses an `Exposures` |

**Kept, and changed later as listed changes**: every defect above that changes an answer. Not worth carrying: 5, 7, 11 and the uncoded errors, which the comparison can translate, and the limits of 3 and 4, which come from the TEMP copy and Ibis' sum type.

**Where today's lines go**: `swh` 1,571, `swc` 124, `rr` 45 and `ts` 116 lines become the 300 above and the shared zone function. In `swh`, 272 lines are refusal calls with their wording, 168 check the schedule, 177 the forecasts, 322 reduce one metric, 89 make the copy, and 50 give assignment evidence that no public call reaches (these overlap). `query/ledger.py` and `query/_assignment_identity.py` (436) belong to assignment and are never imported here.

## 15. Today's known-truth checks

Read, not run. "Oracle" means a value known without the package.

| Check | Oracle | Where |
|---|---|---|
| An event on a boundary belongs to the later step; events outside are counted; naive times are UTC; steps are elapsed time over a clock change | hand-placed events | `tests/test_frame_switchback_calendar.py:56,71,79,84` (dataframe route; the warehouse is held to it by the next row) |
| Placement and horizon counts equal the dataframe route's | the other route | `tests/test_switchback_warehouse_declaration.py:5509,5580,5712` |
| Neighbouring integers above 2^53 | exact arithmetic | `tests/test_switchback_execution_context.py:187` |
| Discarded steps change nothing; integer precision and overflow; only recorded nulls count as missing in a complete feed | hand-built tables | `tests/test_switchback_warehouse_declaration.py:1476,1642,2899` |
| Coin per window; derived allocation; no period column | the other route | `tests/test_switchback_warehouse_window.py:278,757,885` |
| A whole journey; copying the roster of a shared law adds no precision | the other route; the same data twice | `tests/query/test_warehouse_switchback.py:135,215` |
| The same on a live Postgres | the dataframe route | `integration/warehouse_execution/test_postgres_execution.py:1867,2049` |
| Recovery of a planted effect over drawn schedules | simulation | `tests/test_frame_switchback_schedule.py:437` |
| Coverage of each law's interval | simulation | `calibration/switchback_windows.py`, `calibration/switchback_multiple_arms.py`, `calibration/switchback_percent_lift.py`, `calibration/switchback_duration_validation.py` |

None starts from raw events and a known effect: a check that plants an effect in timed events and recovers it through the calendar is missing today.
