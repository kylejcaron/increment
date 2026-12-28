# Warehouse definitions: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) accepts as experiments written in YAML, what it makes of them, and what it refuses. From tables of events to a value per unit is the note `warehouse_reader`; this one ends where each metric is a fact, a window and an aggregation.

**File keys**, under `increment/`: `load` semantics/loader.py · `mod` semantics/models.py · `fac` query/fact_resolution.py · `dims` query/dims.py · `nat` query/native_source.py · `bld` query/builders.py · `ses` query/session.py. "Ran" names a saved call of `pilot/cases/warehouse_defs_old.json.xz`. Every file those calls load was also loaded by the new package and the two answers compared: 905 loads, 401 of them refused by both (§7).

**Notation.** "Name" is any non-empty text. "Day" is a local day (§3.2). `n` is `n_pre_periods`.

**Where the documents and the code disagree** (`docs/reference/warehouse-definitions.md`)

| Document | Code | Evidence |
|---|---|---|
| The per-metric bindings example | It does not load: it names a metric that is nowhere defined | ran: `reference.fragments`, `metric_bindings_as_written` |
| The cluster example | It does not load: `start` is missing | reference report |
| "If omitted, SQL is checked against the connection's dialect" (line 75) | True when a connection is given; loading without one uses a general parser, which refuses some DuckDB-only operators | ran: `load.sql_admission.no_dialect` |
| `as_of: static` is "asserted unchanged" (95) | A static property that does change is read at its latest row, exposure or not; nothing notices | `bld:1583-1618`; ran: `panel.breakouts` |

**Behaviour that looks like a defect**

1. A column a file names and the SQL does not give is found by the run, not when the files are bound; some of these end in `IbisTypeError` or `CatalogException` (ran: `bind.source_columns`).
2. `exposures: [{fact: ""}]` loads (ran: `load.exposures`).
3. An empty directory loads with a warning, an empty file is refused (ran: `load.layout`).
4. Unmistakable nonsense in SQL (`SELEC * FRM events`) is refused as "not read-only" (ran: `load.sql_admission`).
5. `window_days: "7"` and `skip_missing: "yes"` are read as 7 and true; a Boolean as a number is refused. Kept.
6. An allocation of `{a: 1, b: 1}` is read as shares after division; nothing says that the sum was not 1. Kept.
7. An unknown fact is told twice. The new package tells it once.
8. A numeric `experiment_id` fails inside Ibis. The new package refuses with a route.
9. An empty text as unit id is a unit.

## 1. The files

A path is one file or a directory, searched below for `*.yaml` and `*.yml` in the order of their paths (`load:484-522`). A file is a mapping with any of five lists and three single keys; each single key may appear in one file only.

| Section | An entry is | Must have |
|---|---|---|
| `fact_sources` | one query whose rows are events | `name`, `sql`, `timestamp_column`, `entities`, `facts` |
| `dim_sources` | one query whose rows describe an entity | `name`, `sql`, `entity`, `properties` |
| `exposures` | who saw which arm, by `sql` or by `fact` | `name` |
| `metrics` | what is measured per unit | `name`, `type`, and what its type needs |
| `experiments` | what is compared | `name`, `exposure`, `unit`, `start`, `control_group`, `plan` |
| `dialect`, `day_boundary`, `week_start` | text | |

A key written twice in one mapping is refused, not overwritten; an unknown key is refused with its place; a merge (`<<`) is allowed once per mapping (`load:47-130`, `load:523-575`). Every fault of all files is reported in one refusal.

**SQL** is parsed in the declared dialect, else the connection's. Admitted: one statement whose top is a query and in which no part writes, defines, locks (`FOR UPDATE`), selects into a table, calls a function that acts on the session or the file system (`load:835-958`), or, in the new package, is one of the obvious ways to secrets, settings, raw files and queries in text (`duckdb_secrets`, `current_setting`, `read_text`, `query`). This keeps a file from changing anything, and no more: its SQL can read whatever the connection may read, `read_csv` any file, so a file from someone you do not trust needs a connection that may read little. A connection whose dialect SQLGlot does not know is refused, as nobody could check its SQL. It is never edited: every other step reads from it by name.

## 2. What the files say of each other

| Rule | Today's code |
|---|---|
| Names are unique in their section, over all files; facts over all sources; a property over its source and the dimensions it joins | `definition.duplicates`, `definition.dim.duplicate_property_name` |
| A property is not called `ts`, `unit_id`, `event`, `experiment_id`; of a joined dimension also not `valid_from`, `valid_to` | `definition.fact.source_declares_propert` |
| A property's own name does not hide a fact's value column, nor read the time column | `definition.fact.source_renames_*` |
| Every fact, dimension, exposure, metric named exists; a joined dimension's entity is one of the source's | `definition.invalid` |
| A filter has as many values as its operator takes (`in`, `not_in` one or more; `between` two in order; the others one), all finite, of the property's type | `definition.filter.*` |
| Aggregating anything but `count` needs a fact with a column | `definition.invalid` |
| An exposure has either `sql` or `fact`; `filters` go with `fact` | `definition.exposure.*` |
| A dimension with `validity` names `valid_from` and `valid_to`, or `changed_at`; none of its properties is static. Without it all are | `definition.dim.*` |
| `ratio`: the two sides differ and have one window. `avg_calendar_day` is for a mean only | `definition.ratio.*` |
| `retention`: `threshold_days` is `a >= 0` or `[a, b]` with `0 <= a < b`; no `window_days` | `definition.retention.*` |
| `total` and `active` are figures of a period: no window, and no experiment may name them | `definition.total.*`, `definition.active.*` |
| One margin at most, with a written direction that is not neutral, below 1 when more is better | `definition.metric.*`, `plan.*` |
| `winsorization`: one limit per side, lower below upper | `definition.winsorization.*` |

(`mod:1322-2660`, across files `mod:3491-4640`.)

**Experiments** (`mod:2667-3366`, `load:602-730`)

- The exposure's source, the trigger's, every metric's, the uptake's and every covariate's has the experiment's `unit` among its entities, and a metric's `entity` is that unit.
- `start <= end <= observation_end`, compared as days; `observation_end` needs `end`. All three carry a zone or none does.
- A metric has one role. `primary` may be one entry or a list.
- `allocation` names control and at least one more arm.
- `cluster` differs from `unit`, and goes with no breakout and no factor.
- A breakout, factor or covariate names a property that exactly one source of the unit has, or names its `source`. It is not `as_of: event_time`, which is the default, because a value after exposure can be an effect. A breakout or factor holds text, whole numbers or Booleans. A breakout's property is on every metric's source unless `skip_missing: true`.
- A continuous covariate is a number or Boolean, a categorical one text. `cuped` takes one continuous covariate, or none and `n > 0`; `cuped_multicovariate` takes several, each once. A covariate measured from a fact needs `n > 0`.

## 3. What an experiment is as data

### 3.1 The exposure

By `sql`: the columns `unit_id`, `ts`, `group_id` and, optionally, `experiment_id` and the cluster's. By `fact`: the rows of the source with `event` equal to the fact's name that pass the filters, with `group_id` a column of the source (`nat:2578-2674`). Rows are then kept by `experiment_id` as in `warehouse_reader` §1.

### 3.2 Days

`day_boundary` is `UTC` or `UTC±HH:MM` with quarter hours and at most 14 hours (`mod:2193-2220`); an experiment's own wins over the file's. A local day is the date of the instant plus the offset. `start`, `end` and `observation_end` without a zone are read as days of that clock; with one they are moved to it (`mod:2902-3070`). They are whole days: a time of day that is not midnight is refused, and 23:59 is allowed for the two ends. Today reads rows up to such an instant. `week_start` matters for calendar reports only.

### 3.3 A fact

The rows of its source with `event = <name>`; its value is `column`, or nothing, when only the row counts. `missing` is what a null value means (`warehouse_reader` §4). A filter's value must fit the type a property declares; the column itself is not converted.

### 3.4 Dimensions

Each dimension named in a source's `dims` is joined to its rows by entity, keeping rows without a match with nulls (`dims:132-185`):

| `validity` | Row of the dimension used for an event at `t` | Refused |
|---|---|---|
| none | the entity's one row | two rows for an entity |
| `valid_from`, `valid_to` | `valid_from <= t < valid_to`, a null `valid_to` never ends | two rows that begin together, or overlap |
| `changed_at` | the last change at or before `t` (each row holds until the next) | two changes at one instant |

Instants are compared as UTC. The refusals are checked by a query of their own, once per use (`dims:92-130`).

A dimension's property is then a property of the event, so a unit's *trait* from it (`warehouse_reader` §2.5) needs an event of the unit: a unit with no event before exposure has no `pre_exposure` trait, although the dimension knows it.

### 3.5 Shared metrics

A `metric_definitions:` block, one over all files, names a file of the package `increment_metrics` and which of its metrics to `use`. That file, and any it imports, lies in the directory of the definitions and is not read as definitions of ours. Each metric becomes the entry of `metrics:` it stands for (`increment/warehouse/shared.py`), and from there on nothing tells it apart:

| There | Here |
|---|---|
| a formula `a / b` of two sums or row counts | `ratio`; each side keeps its own filter |
| `per_unit_mean` | `mean`, with `sum` or `count` |
| `conversion` | `conversion` |

Other formulas and filters through a join or on a date are refused (`unsupported`), as today. A sum needs the fact with the same column and `missing: error`; a count, one without `missing: skip`; a filter, one property with the same column and type.

What the shared file says of its tables is counted in the statement of the analysis, for the metrics it reads:

| Said | Refused when | Code |
|---|---|---|
| `row_key` names each row once | over all rows of the fact, a key repeats; a key, unit or time is null | `duplicate_units`, `missing_values` |
| the population is who counts | its rows are not exactly the enrolled units, each once | `unmatched_rows`, `duplicate_units`, `missing_values` |
| | its key has another type than the exposures' unit; the experiment has a `trigger` | `invalid_option`, `unsupported` |

Today's checks are the same. They are stricter than a wrong number needs in two places, and are kept: rows of people outside the experiment count too, and so do rows outside a metric's filter and days.

## 4. What a plan is as an analysis

### 4.1 Metrics

| `type` | Measure of `warehouse_reader` §2.4 |
|---|---|
| `mean` | its fact by its `aggregation` over `window_days`; a fixed limit clips the unit's total |
| `ratio` | two of them |
| `conversion` | whether the fact occurs within `window_days` |
| `retention` | whether it occurs on a day in `[a, b)`, or on `a` or later |
| `quantile` | the quantile of a mean's values over units |

`preferred_direction` defaults to `increase` for display, but a test only knows a direction that was written. `margin` is a fraction of control, `margin_abs` in the metric's units; an entry's own wins over the metric's.

### 4.2 The plan

`alpha` is 0.05 and shared by the primaries and their arms; `q`, 0.10, is the share of false findings among secondaries; guardrails are tested against their margin; `view_multiplicity` governs segments, its own `q` 0.10. These are the rules of the note `decisions`.

### 4.3 Methods

A plan entry has one deciding method and any number of `sensitivity_methods`, which are read and decide nothing.

| Method | Covariate |
|---|---|
| none, or `variance_reduction: none` | none |
| `cuped` without covariates | the metric's own sum before exposure, 0 for a unit without rows; a ratio's numerator; for a conversion the count |
| `cuped` with one | that trait or measure; `missing`: `refuse`, `zero`, `impute` (the mean of all units) |
| `cuped_multicovariate` | several; `missing`: `refuse` or `impute-indicator` |
| `conversion_inference: finite_sample` | none; the exact test |

### 4.4 Designs

`allocation` and `allocation_scheme` make the sample-ratio test possible. `encouragement` names an uptake fact, whose filters do not exist, a window in days of 24 hours, a written justification for the effect on takers, and `one_sided`. `observational` names the traits that explain the choice. `inference` is `always_valid` (with a `baseline_rate`) or `asymptotic_mean` (with an expected number of units). A `prior` of `{mu, sigma}` is a Normal on the logarithm of treatment over control, except where arms were chosen, where it is on the lift; `{type: relative_lift, distribution: ...}` is on the lift (note `bayes`, 1).

## 5. Missing results

Nothing here produces a number. What a definition cannot serve is refused before the run, except SQL that the warehouse rejects and columns it does not give, which only the warehouse knows.

## 6. Refusals of binding

| Refused when | Today | Here |
|---|---|---|
| no connection | an "offline" copy of the definitions is used, or `kernel.definitions.catalog_missing` | `spec()` works, `exposures()` refuses |
| several experiments and no name | `kernel.request.invalid` | `invalid_option`, with the names |
| the warehouse rejects a query | the driver's error | `invalid_definition` with the file and the place; the driver's text is not repeated, since it can hold data |
| a dimension that would repeat rows | at the run, rows without an entity too | when the exposures are built; rows without an entity match nobody and are dropped |
| a mean or ratio of a fact with a column, without `aggregation` | counts its rows | `invalid_definition` |
| `measure:` of a covariate with `window_days` | the key is ignored | `invalid_definition` |
| inference by a confidence sequence for means without `expected_decision_sample_size` | at the run | `invalid_definition` |

**Not carried**

| Today | Route | What is lost |
|---|---|---|
| The definitions catalog, offline binding, `catalog_path` (`ses`) | `spec.save(<file>)` and `incr.load`; the YAML files themselves | a copy that notices the files have changed since |
| `materialize`, `store=`, temporary tables | none: nothing is created in the warehouse | a second read of the same tables is a second query |
| `coherence="live"` | none needed: one statement is one moment of every table | |
| Percentile limits | `upper_value: <a number>` | note `winsor` §7 |
| `run(metrics=, decision_method=, exploratory_metrics=)` | `spec.replace(metrics=[...])`; a metric in the plan | trying a metric without touching the file |
| One rule for gaps per covariate of one method | one rule for all of a method | |
| `rollout_cost`, `assignment_ledger`, `factors`, `week_start`, `description` | read and checked here; used by planning, health, interactions and reports, which take them as arguments | |
| Advice when a mean or conversion has no window (ran: `load.advice`) | none | a hint that totals keep growing |
| `registration`, `adjustments`, `compliance` of `inference` | refused, with a route | note `sequential` |
| `mechanism: switchback` | `incr.switchback.Schedule` | |

## 7. The comparison

Of 905 loads and bindings, 401 are refused by both and 504 accepted by both, and the others are counted by kind in `pilot/evidence/core/reports/warehouse_defs.md`. The refusal words are not compared: today has about 60 codes for a file, here there is one, `invalid_definition`, that names the file, the place and the reason.
