# The warehouse reader: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when an experiment is read from an exposure log and tables of events in a warehouse: from raw rows to one value per unit and to the sums the estimators take. How files name those tables is the note `warehouse_defs`. What an estimator does with the sums is in the notes of its feature.

**File keys**, under `increment/`: `bld` query/builders.py · `nat` query/native_source.py · `fac` query/fact_resolution.py · `itg` query/integrity.py · `ts` query/_timestamps.py · `cs` query/cuped.py · `ses` query/session.py · `mod` semantics/models.py. "Ran" names a saved call of `pilot/cases/warehouse_reader_old.json.xz`; every rule of §2 to §5 without that word was read, and is confirmed by the comparison in §9, which runs the new code beside today's on the inputs of the saved calls and on random ones.

**Notation.** `e` a unit's first exposure (an instant), `E` its local day, `s` and `S` the instant and day its outcomes start (`e` and `E` without a trigger), `t` the instant of an event and `T` its local day, `k = T - S` in days, `H` the horizon (§2.2), `L_f` the last day on which fact `f` has a row, `w` a window in days, `[a, b)` a retention band, `v` an event's value.

**Where the documents and the code disagree**

| Document | Code | Evidence |
|---|---|---|
| "`n_pre_periods` supplies each metric's pre-period total" (`docs/guides/cuped.md:152`) | True, and for a yes/no metric easily misread: a conversion's or retention's own covariate is the *count* of its events before exposure, not 0 or 1; a ratio's is its numerator's | `nat:3401-3423`, `bld:1412` |
| `count_distinct` is listed as a reduction of a mean metric without a word on what it counts (`docs/guides/metric-types.md:82`) | After exposure it counts distinct *daily totals*; before exposure, as a covariate, distinct raw values | `bld:1075-1078`; ran: `plain.aggregations` |
| `pre_exposure` is the "latest value strictly before exposure" (`docs/reference/warehouse-definitions.md:95`) | The latest *row*, even when its value is null, so an earlier value is hidden | `bld:1583-1618`; ran: `cuped.property.missing_frame_parity` |
| `start` and `end` are an "enrollment window in local days" (same page, 273), and take a time of day | The time of day is ignored in silence | `bld:366-389`; ran: `directed.start_and_end_at_noon` |

**Behaviour that looks like a defect**

1. The horizon of an experiment without `end` is the latest event of *any* declared metric, so adding a metric can move another's result (`bld:1226-1245`, `nat:2185-2235`).
2. A table that stops being loaded on a quiet day looks loaded until its last row only; a fact without any row counts as loaded for ever, with a warning (`nat:3284-3311`, `nat:3357-3373`).
3. Whole numbers above 2**53 lose digits without a word (reference report, 1).
4. DuckDB adds floats in the order its threads deliver them: today's last digits change from run to run (the reference scripts run it on one thread), and two units with one total can differ in the last bit, which moves a quantile's interval (§3.5).
5. A baseline of a trigger whose units all have open windows fails with `StopIteration` (ran: the same case arises in 1 of 1,000 random inputs).
6. `AssertionError`, `family.evidence.incomplete` and `IbisTypeError` reach the user for ordinary inputs (§9).
7. With no unit of control enrolled some runs refuse in the estimator, with a code about groups (`estimation.engine.control_group_found`), not in the reader.
8. A text column is accepted as a fact's value and cast (`fac:530-534`).

## 1. The data

| Role | What it needs | Rows that count |
|---|---|---|
| exposure log | unit, arm, instant; the cluster when one is declared; optionally the experiment's name | rows with a unit and an instant (`bld:348-365`, `bld:392-402`) |
| events of a fact | unit, instant, and the value unless only occurrence is asked | rows with a unit and an instant whose filters are true; a null in a filter is not true |
| trait of a unit | unit, instant, column | every row of the source, not one fact's (`bld:1583`) |
| trigger | as an exposure log; its arm is not read | rows at or after `e` and not after the cutoff (`bld:437-466`) |

Instants are read as UTC when they carry a zone and as written when not (`ts:1-116`); a mix of both kinds is brought to naive UTC (`nat:1182-1200`). A *local day* is the date of the instant plus a fixed offset, `day_boundary` (`bld:304-319`).

Rows of the log that name another experiment are left out; when no row names one, all count (`nat:2676-2687`); when some do and none is this one, the run is refused with up to five of the names (`nat:2689-2709`).

## 2. From rows to one value per unit

### 2.1 Enrolment

1. Keep log rows with `start <= T <= end`; without `end`, all from `start` on (`bld:366-389`).
2. Group by unit. A unit with rows of two arms is *mixed*, one with a null arm *unassigned*. Either: refuse (`error`), or leave out with a warning (`warn`), or leave out (`exclude`) (`itg:112-156`).
3. `e` is the earliest kept row, `E` its local day. A cluster's label is that row's (`bld:417-421`).

A unit first seen before `start` and again after it is enrolled at the later row.

### 2.2 The horizon

`H` is the local day of `observation_end`, else of `end`. Without either it is the latest local day of a row that qualifies for any declared metric, uptake included (`bld:1226-1259`). With a certified snapshot it is no later than the last whole certified day (`nat:2761-2796`). Events after `H` are never read.

### 2.3 How far a table is loaded

`L_f` is the latest local day of any row of fact `f`, whatever its unit and filters; for a ratio the earlier of its two facts (`nat:3284-3311`, `nat:3054-3066`). No row at all means no limit, and a warning.

A unit is **complete** for a metric when `S + m <= min(H, L_f)`, with `m` the last day the outcome depends on: `w - 1` for a window, `b - 1` for a band, `a` for a band without an end, and 0 without a window (`bld:1843-1877`). An incomplete unit is left out of that metric, not counted as zero. In the new package the user can say `observed_through=<day>` instead, which replaces both `H` and `L_f`.

### 2.4 Values

A row belongs to an outcome when `t > s`, strictly, and `T <= H` and `k` is inside `[0, w)` or `[a, b)`, or `k >= 0` without a window (`bld:1346-1366`). Over those rows, with the null rule of §4:

| Kind | Value | Without a row |
|---|---|---|
| `sum` | `Σ v` | 0 |
| `count` | rows whose value is not null; rows, for a fact without a column | 0 |
| conversion, retention | 1 if there is any row, else 0 | 0 |
| `avg_event` | `Σ v / rows` | none: the unit is left out |
| `avg_calendar_day` | `Σ v / D`, `D = min(H - S + 1, w)` days | 0 |
| `min`, `max` | of `v` | 0 |
| `count_distinct` | number of different daily totals `Σ_{T=d} v` | 0 |

(`bld:1057-1105`.) A conversion of a fact with a column has no occurrence in a row whose value is null under `skip`.

A row at the instant of exposure itself is neither before nor after it: not an outcome, not a covariate.

### 2.5 What came before

- **A metric's own covariate**, with `n` pre-exposure days: `Σ v` (a count for occurrence facts) over rows with `E - n <= T` and `t < e` (`bld:1368-1387`); 0 without a row (`bld:1403-1417`).
- **A measure as covariate**: any aggregation of §2.4 over the same rows; none without a row, then the covariate's rule for gaps.
- **A trait**: the value in the latest row before `e`, or over all time for a property declared `static`; among rows of one instant the largest value (`bld:1583-1618`). A trait without a row is a gap as covariate and the segment `__null__` as breakout (`bld:1632-1654`).

All are anchored at `e`, also with a trigger (`nat:2953-2966`).

### 2.6 A trigger

`s` is the first trigger row with `t >= e` and not after the cutoff (`bld:437-466`). Units without one are not analysed but stay in the sample-ratio count. `S` is the local day of `s`; windows, completeness and "after" are all from `s`. An arm in which no unit fired is refused: `query.integrity.trigger_arm_missing` (ran: `trigger.nobody_triggers`).

### 2.7 Uptake

With an encouragement, `d = 1` if a row of the uptake fact has `t >= e` and `t < e + 24h·u` for an uptake window of `u` days, else 0 (`bld:2066-2104`). Hours, not local days, and the instant of exposure counts. A null value does not matter. Uptake is not limited by `H` unless a snapshot certifies a day.

### 2.8 By day

For each unit and each local day `d` from `S` to `H` (`bld:1261-1344`), with `i = d - S`:

| Series | Units on day `d` | Value |
|---|---|---|
| daily | `0 <= i < w` | the measure over the rows of day `d` alone; `count_distinct` is 0 or 1 |
| as of a day | `i >= 0`, retention `i >= a` | over all rows of the window up to `d`; `avg_calendar_day` divides by `min(i + 1, w)` |
| as of, completed | complete units with `i >= w`, retention `i >= b` | the same |

(`bld:2573-2884`, `bld:2994-3192`.) A daily retention is served by exposure day instead (`bld:2886-2964`): in the new package a segment, `by="exposed_day"`. Uptake by day is whether it had happened by the end of `d`; completed also asks `d - E >= u`.

## 3. From values to sums

Per arm, or arm and segment, or arm, segment and day (`bld:2302-2410`).

### 3.1 Sums

With `n` units and values `x_j` (outcome, denominator, covariate, uptake, and uptake times outcome):

    c_j  = min x_j when min x_j = max x_j, else the mean of x_j as the warehouse gives it
    r_j  = Σ (x_j - c_j)
    q_jl = Σ (x_j - c_j)(x_l - c_l)

`c` need not be the mean exactly: `mean = c + r/n`, `Σ(x - mean)(y - mean) = q - r_x r_y / n`. Because residuals are added, an offset of 1e8 costs no digits; adding raw squares would lose all of them (ran: `edges.large_offset`). For 0/1 outcomes the number of ones is also counted, as a whole number.

### 3.2 Limits and gaps

A cap or floor is applied to the unit's total, after §2.4, and the units it touched are counted (note `winsor`). A gap in a covariate becomes 0, or the mean over *all* analysed units with a value, both arms together (`bld:1408-1412`; with a trigger today averages over every unit whose trigger fires before the certified cutoff, also after `H`, when it is not analysed), or withholds the metric.

### 3.3 Segments

A segment's label is the text of the trait; Booleans are `true` and `false`.

### 3.4 Clusters

Values are summed within a cluster, then §3.1 runs over clusters with the pair (total, size), or (total, total of the denominator) for a ratio (`bld:2480-2540`). The size, or the denominator, always stands second; an encouragement's uptake comes after it. Refused: a unit whose rows have two labels, a null label, a cluster with units in two arms (`itg:62-81`, `itg:158-191`).

### 3.5 Order of rows

DuckDB splits a table over threads, and a plain float sum depends on the split. The new query adds residuals with `fsum` (compensated), so a sum moves in the last digit only; that is within 1e-12. A quantile ranks units, where equal totals must stay equal, so totals that are fetched per unit are rounded to 15 significant digits. Sorting inside the sum (`fsum ... ORDER BY`) would be exact and costs about 40 times as much (measured: 1.8 s for 5 million rows).

## 4. Nulls and refusals

A null value in a row that is read (inside the window, of an enrolled unit) is, by the fact's rule, a refusal (`error`, the default), a 0, or no row (`skip`) (`fac:210-318`, `nat:3109-3195`). Rows outside every window may hold nulls.

| Refused when | Kind | Today's code | Run |
|---|---|---|---|
| units with rows of two arms, or of none, under `error` | data | `query.integrity.mixed_assignment_units` | ran: `assign.mixed_units`, `assign.null_arm` |
| the log names experiments and none is this one | data | `nat:_NATIVE_EXPERIMENT_KEY_UNMATCHED` | ran: `assign.experiment_key` |
| nobody enrolled; no unit of an arm | data | `readout.arms.none_enrolled`, `.no_treatment` | ran: `assign.no_arms` |
| a null value under `error` | data | `source.native.fact_null_values` | ran: `nulls.policies` |
| a trigger silent in an arm | validity | `query.integrity.trigger_arm_missing` | ran: `trigger.nobody_triggers` |
| cluster labels null, changing, or split over arms | validity | `query.integrity.cluster_labels` | ran: `cluster.labels` |
| clusters with breakouts or by day; a trigger without a certified cutoff | not built | `facade.analysis.clustered_day_axis`, `source.native.trigger_evidence_required` | ran: `cluster.unsupported`, `trigger.without_evidence` |
| infinite or NaN values | data | in the estimator, by method | ran: `edges.near_overflow`, `directed.cuped_property_nan` |

With two faults: assignment first, then nulls, then arms.

## 5. Notes on a result

| Note | Condition | Today's code |
|---|---|---|
| units left out as conflicting | any, under `warn` | `itg:112-156` |
| units whose window is not over | more than 10% of a metric's enrolled units (`CENSOR_WARN_FRACTION`) | `frame.censoring.dropped_units`, `bld:1945-1993` |
| a fact without a row | none at all | `nat:3357-3373` |
| covariates filled | any | `nat:2546-2558` |

The new package gives the first also under `exclude`.

## 6. What the new package does otherwise, on purpose

| Here | Today |
|---|---|
| clusters by segment and by day are served, as from a dataframe | refused |
| a trigger with `observed_through` as a plain day | needs a snapshot certificate |
| whole days only: a cutoff inside a day is not offered | rows up to the instant (ran: `directed.sitewide_incomplete`) |
| retention by exposure day is a segment, at its own level | the level is divided over primaries and arms |
| a day nobody has an event is a row without an estimate | no row |
| the difference is shown where only the lift is withheld, by day and segment too | nothing |
| a text value is refused | cast |

## 7. Numerical care

- §3.1 decides all large-offset cases: raw sums of squares fail them.
- `fsum` against `sum` on one thread: at most 1e-12 on the saved calls.
- The covariate's mean for gaps is one float over all units, so the order of rows shows in its last digit only.
- Integers are added as integers (DuckDB `HUGEINT`), then read as whole numbers.

## 8. Other warehouses

Only DuckDB was run. What would differ, all in `statement.py` or the types Ibis picks: compensated sums (`fsum` is DuckDB's; elsewhere a plain `SUM`, which can cost digits when values of very different size meet); moving a zoned instant to UTC; `GREATEST` over nulls (handled: none is passed); the days of a unit are unnested from a range, which Ibis has to support for the backend; a date minus a date.

## 9. The comparison

The scripts under `/Users/kylejcaron/.local/share/increment-rebuild/core/code/warehouse/` run each saved call through both packages on the same connection, then random definitions and events. Counts of agreement and of every kind of difference are in `/Users/kylejcaron/.local/share/increment-rebuild/core/reports/warehouse_reader.md`.
