# The warehouse reader: the method

What 0.1 (tag `answer-key-2026-12-25`) computes when an experiment is read from an exposure log and tables of events in a warehouse: from raw rows to one value per unit and to the sums the estimators take. How files name those tables is the note `warehouse_defs`. What an estimator does with the sums is in the notes of its feature.

**File keys**, in 0.1 under `increment/`: `bld` query/builders.py · `nat` query/native_source.py · `fac` query/fact_resolution.py · `itg` query/integrity.py · `ts` query/_timestamps.py · `cs` query/cuped.py · `ses` query/session.py · `mod` semantics/models.py. "Ran" names a saved call; every rule of §2 to §5 without that word was read, and is confirmed by the comparison in §9, which runs the new code beside 0.1's on the inputs of the saved calls and on random ones.

**Notation.** `e` a unit's first exposure (an instant), `E` its local day, `s` and `S` the instant and day its outcomes start (`e` and `E` without a trigger), `t` the instant of an event and `T` its local day, `k = T - S` in days, `H` the horizon (§2.2), `L_f` the last day on which fact `f` has a row, `w` a window in days, `[a, b)` a retention band, `v` an event's value.

**Behaviour that looks like a defect**

1. The horizon of an experiment without `end` is the latest event of *any* declared metric, so adding a metric can move another's result (`bld:1226-1245`, `nat:2185-2235`).
2. A table that stops being loaded on a quiet day looks loaded until its last row only; a fact without any row counts as loaded for ever, with a warning (`nat:3284-3311`, `nat:3357-3373`).
3. Whole numbers above 2**53 lose digits without a word (reference report, 1).
4. DuckDB adds floats in the order its threads deliver them: 0.1's last digits change from run to run (the reference scripts run it on one thread), and two units with one total can differ in the last bit, which moves a quantile's interval (§3.5).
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

A unit first seen before `start` and again after it is enrolled by 0.1 at the later row. 0.2 takes a unit's first row of all, up to `end`, and enrols the unit if that row's day is `start` or later: whoever saw an arm earlier has been affected before the comparison began. Note `exposed_before_start` counts those left out.

### 2.2 The horizon

`H` is the local day of `observation_end`, else of `end`. Without either it is the latest local day of a row that qualifies for any declared metric, uptake included (`bld:1226-1259`). With a certified snapshot it is no later than the last whole certified day (`nat:2761-2796`). Events after `H` are never read.

### 2.3 How far a table is loaded

`L_f` is the latest local day of any row of fact `f`, whatever its unit and filters; for a ratio the earlier of its two facts (`nat:3284-3311`, `nat:3054-3066`). No row at all means no limit, and a warning.

A unit is **complete** for a metric when `S + m <= min(H, L_f)`, with `m` the last day the outcome depends on: `w - 1` for a window, `b - 1` for a band, `a` for a band without an end, and 0 without a window (`bld:1843-1877`). An incomplete unit is left out of that metric, not counted as zero. 
**In 0.2** each table `g` has its own last whole day `Q_g`, which replaces `H` and `L_f`. With `l_g` the day of its last row, of any unit and any filter:

- `observed_through=O`, a day: `Q_g = O` if `l_g >= O`, else `l_g - 1`. The day a table stops on may be a part of one; a day the user names is whole if the table reaches it. Note `events_end_early` when a table stops short.
- `observed_through="latest_event"`: `Q_g = min(l_g - 1, observation_end)`.
- No row at all: no `Q_g`, so no window is over and nobody has a value. 0.1 gives zeros and a warning.
- Rows of a day later than tomorrow on the user's clock, and than `O`, are mistakes: they are left out before `l_g` is read, with their number in the note `events_in_future`.

A measure reads rows with `T <= Q_g` of its own table, and its window is over when `S + m <= Q_g`. A ratio needs both.
A step that follows others (`after=`) is over when `S + m <= min Q_g` over every table of its chain, the step's own and those it follows. It is never over while any of those tables has no `Q_g`.

### 2.4 Values

A row belongs to an outcome when `t > s`, strictly, and `T <= H` and `k` is inside `[0, w)` or `[a, b)`, or `k >= 0` without a window (`bld:1346-1366`). Over those rows, with the null rule of §4:

| Kind | Value | Without a row |
|---|---|---|
| `sum` | `Σ v` | 0 |
| `count` | rows whose value is not null; rows, for a fact without a column | 0 |
| conversion, retention | 1 if there is any row, else 0 | 0 |
| `avg_event` | `Σ v / rows` | none: the unit is left out |
| `avg_calendar_day` | `Σ v / D`, `D = min(H - S + 1, b) - a` days, with the window `[a, b)` (`[0, w)` for `days=w`) | 0 |
| `min`, `max` | of `v` | 0 |
| `count_distinct` | 0.1: number of different daily totals `Σ_{T=d} v`; new: number of different values `v` in the window | 0 |

(`bld:1057-1105`.) A conversion of a fact with a column has no occurrence in a row whose value is null under `skip`.

A row at the instant of exposure itself is neither before nor after it: not an outcome, not a covariate.

**Times that are dates.** Without an hour no row says whether it came before or after an exposure of the same day. If the events, the exposures or the trigger are by date, the two are compared by day: the day of exposure counts whole as after it, and only earlier days are before it (note `exposure_day_whole`). A date is a day already, so `utc_offset` does not move it. 0.1 refuses a column of dates.

**A step.** A step counts the rows its table counts for any measure: those after the start, up to `Q_g`, inside its window and with a value. Of these, the earliest of the step before gives that step's day and, from a table of times, its instant. A step on a table of dates passes on the instant of the step before. A row of the next step counts when its day is at or after that day and, where its table holds times and an instant is known, its instant at or after that instant. Repeated rows need no rule, as the earliest match decides whether any order exists.

### 2.5 What came before

- **A metric's own covariate**, with `n` pre-exposure days: `Σ v` (a count for occurrence facts) over rows with `E - n <= T` and `t < e` (`bld:1368-1387`); 0 without a row (`bld:1403-1417`).
- **A measure as covariate**: any aggregation of §2.4 over the same rows; none without a row, then the covariate's rule for gaps.
- **A trait**: the value in the latest row before `e`, or over all time for a property declared `static`; among rows of one instant the largest value (`bld:1583-1618`). A trait without a row is a gap as covariate and the segment `__null__` as breakout (`bld:1632-1654`).

All are anchored at `e`, also with a trigger (`nat:2953-2966`).

### 2.6 A trigger

`s` is the first trigger row with `t >= e` and not after the cutoff (`bld:437-466`). Units without one are not analysed but stay in the sample-ratio count. `S` is the local day of `s`; windows, completeness and "after" are all from `s`. An arm in which no unit fired is refused: `query.integrity.trigger_arm_missing` (ran: `trigger.nobody_triggers`).

### 2.7 Uptake

With an encouragement, `d = 1` if a row of the uptake fact has `t >= e` and `t < e + 24h·u` for an uptake window of `u` days, else 0 (`bld:2066-2104`). Hours, not local days, and the instant of exposure counts. A null value does not matter. Uptake is not limited by `H` unless a snapshot certifies a day.

In 0.2 a row counts up to the table's last whole day, and a unit whose time to take up is not over is in no estimate: that it has not taken up yet says nothing. It is counted like other open windows. Where the exposures or the events of uptake are dates, the time is the days `0 <= T - E < u`, over when `E + u - 1 <= Q_g`, as a window of outcomes is. Where both are times it is `24h·u` from `e`, over when `E + u <= Q_g`.

### 2.8 By day

For each unit and each local day `d` from `S` to `H` (`bld:1261-1344`), with `i = d - S`:

| Series | Units on day `d` | Value |
|---|---|---|
| daily | `0 <= i < w` | the measure over the rows of day `d` alone; `count_distinct` is 0 or 1 in 0.1, the values of that day in 0.2 |
| as of a day | `i >= 0`, retention `i >= a` | over all rows of the window up to `d`; `avg_calendar_day` divides by `min(i + 1, w)` |
| as of, completed | complete units with `i >= w`, retention `i >= b` | the same |

(`bld:2573-2884`, `bld:2994-3192`.) A daily retention is served by exposure day instead (`bld:2886-2964`): in 0.2 a segment, `by="exposed_day"`. Uptake by day is whether it had happened by the end of `d`; completed also asks `d - E >= u`.

Numbers of different values by day do not add up. As of a day, `count_distinct` is the sum over days of the rows that are the first of their value in the unit's window (`row_number() = 1` by unit and value, in order of days).

## 3. From values to sums

Per arm, or arm and segment, or arm, segment and day (`bld:2302-2410`).

### 3.1 Sums

With `n` units and values `x_j` (outcome, denominator, covariate, uptake, and uptake times outcome):

    c_j  = min x_j when min x_j = max x_j, else the mean of x_j as the warehouse gives it
    r_j  = Σ (x_j - c_j)
    q_jl = Σ (x_j - c_j)(x_l - c_l)

`c` need not be the mean exactly: `mean = c + r/n`, `Σ(x - mean)(y - mean) = q - r_x r_y / n`. Because residuals are added, an offset of 1e8 costs no digits; adding raw squares would lose all of them (ran: `edges.large_offset`). For 0/1 outcomes the number of ones is also counted, as a whole number.

For the size of a coming experiment (`pilot` in `api.py`) the statement also adds up the products of any three columns' residuals. Each residual is first divided by its column's largest in the arm, and the sum multiplied back in Python: a cube of 1e120 is past every float, on which PostgreSQL ends the statement.

### 3.2 Limits and gaps

A cap or floor is applied to the unit's total, after §2.4, and the units it touched are counted (note `winsor`). A gap in a covariate becomes 0, or the mean over *all* analysed units with a value, both arms together (`bld:1408-1412`; with a trigger 0.1 averages over every unit whose trigger fires before the certified cutoff, also after `H`, when it is not analysed), or withholds the metric.

### 3.3 Segments

A segment's label is the text of the trait; Booleans are `true` and `false`.

### 3.4 Clusters

Values are summed within a cluster, then §3.1 runs over clusters with the pair (total, size), or (total, total of the denominator) for a ratio (`bld:2480-2540`). The size, or the denominator, always stands second; an encouragement's uptake comes after it. Refused: a unit whose rows have two labels, a null label, a cluster with units in two arms (`itg:62-81`, `itg:158-191`).

A summary's whole row and each row of its `by=` columns are made from a row per cluster in that grouping, so a cluster with units in two segments counts once in each row. This is the dataframe's rule. A cross-tab of clusters by segment counts such a cluster once per segment, so it is not used for a clustered summary. The warehouse adds up each grouping itself; only a metric with a covariate has its cluster rows fetched.

### 3.5 Order of rows

DuckDB splits a table over threads, and a plain float sum depends on the split. The new query adds residuals with `fsum` (compensated), so a sum moves in the last digit only; that is within 1e-12. A quantile ranks units, where equal totals must stay equal, so totals that are fetched per unit are rounded to 15 significant digits.

The rounding does not make a fetched total the same on every read. A total next to a rounding step still flips, and where a refund cancels most of a unit's purchases the last digits are a large share of what is left. A look keeps a digest of every earlier unit's value, so one flipped unit refuses it: on a log nobody changed, second looks on totals of unrounded amounts were refused in half or more of the runs at 400 units and in 50 of 50 at 4,000, and totals of two-decimal amounts with refunds in 10 of 10.

So where a row per unit is fetched (a plan with looks, a metric that needs each unit's value, the unit table), the two sums that make a unit's value, a day's rows and then the unit's days, are taken in the order of their values: `fsum(x ORDER BY x)` on DuckDB, `sum(x ORDER BY x)` on PostgreSQL. The same values then give the same float in any order of rows. This holds for whole numbers too, which are added as floats and are exact only up to 2^53. Sums that stay in the warehouse keep the plain sum: no single unit's value is read there, and their SQL is unchanged. The sort is what costs. A look over 1.9 million rows of 200,000 units took 1.1 s with it and 0.16 s without on DuckDB, and 4.3 s against 3.7 s on PostgreSQL. Every other warehouse adds a fetched total in its own order.

## 4. Nulls and refusals

A null value in a row that is read (inside the window, of an enrolled unit) is, by the fact's rule, a refusal (`error`, the default), a 0, or no row (`skip`) (`fac:210-318`, `nat:3109-3195`). Rows outside every window may hold nulls.

| Refused when | Kind | 0.1's code | Run |
|---|---|---|---|
| units with rows of two arms, or of none, under `error` | data | `query.integrity.mixed_assignment_units` | ran: `assign.mixed_units`, `assign.null_arm` |
| the log names experiments and none is this one | data | `nat:_NATIVE_EXPERIMENT_KEY_UNMATCHED` | ran: `assign.experiment_key` |
| nobody enrolled; no unit of an arm | data | `readout.arms.none_enrolled`, `.no_treatment` | ran: `assign.no_arms` |
| a null value under `error` | data | `source.native.fact_null_values` | ran: `nulls.policies` |
| a trigger silent in an arm | validity | `query.integrity.trigger_arm_missing` | ran: `trigger.nobody_triggers` |
| cluster labels null, changing, or split over arms | validity | `query.integrity.cluster_labels` | ran: `cluster.labels` |
| clusters with breakouts or by day; a trigger without a certified cutoff | not built | `facade.analysis.clustered_day_axis`, `source.native.trigger_evidence_required` | ran: `cluster.unsupported`, `trigger.without_evidence` |
| infinite or NaN values | data | in the estimator, by method | ran: `edges.near_overflow`, `directed.cuped_property_nan` |

In 0.2 NaN is a null everywhere, in events and in columns of the exposures, as a dataframe has it. Under `zero` a null in `distinct` is the value 0, and a column of words, which has no 0, refuses it. A column of the exposures that says who took up holds 0 or 1 in every row, or is refused; it is known at exposure, on every day of a series. A measure that says it is `occurred`, without days of its own: no other says when.

With two faults: assignment first, then nulls, then arms.

## 5. Notes on a result

| Note | Condition | 0.1's code |
|---|---|---|
| units left out as conflicting | any, under `warn` | `itg:112-156` |
| units whose window is not over | more than 10% of a metric's enrolled units (`CENSOR_WARN_FRACTION`) | `frame.censoring.dropped_units`, `bld:1945-1993` |
| a fact without a row | none at all | `nat:3357-3373` |
| covariates filled | any | `nat:2546-2558` |
| events without a value left out, under `skip` | any, with their number | none |
| a table that ends before `observed_through` | when a unit counts through later days | none |
| events of a day still to come | any | none |
| the day of exposure counts whole | a column of dates | none |
| units exposed before `start` | any | none |
| rows of the exposures without a unit or a time (`exposures_torn`) | any; they are left out | none |
| no event in any unit's days | a measure | none |
| a ratio of two occurrences whose numerator need not follow its denominator (`steps_unordered`) | its measures say so | none |

When a table has rows and none belongs to an enrolled unit, `no_events` says so for the table, with the number of its events: a wrong id column, a filter, or an experiment too young to have events. It is no refusal, since a daily job on the first day must not fail. Ids of types that cannot be compared are refused.

0.2 gives the first also under `exclude`.

## 6. What 0.2 does otherwise, on purpose

| Here | 0.1 |
|---|---|
| a trigger with `observed_through` as a plain day | needs a snapshot certificate |
| whole days only: a cutoff inside a day is not offered | rows up to the instant (ran: `directed.sitewide_incomplete`) |
| retention by exposure day is a segment, at its own level | the level is divided over primaries and arms |
| a day nobody has an event is a row without an estimate | no row |
| the difference is shown where only the lift is withheld, by day and segment too | nothing |
| a text value is refused, except in `distinct` | cast |
| the last day of a table is over when the table goes past it, or the user names it (§2.3) | the day of the last event counts whole |
| a unit seen before `start` is not enrolled (§2.1) | enrolled at its next row |
| `distinct` counts values (§2.4) | different daily totals |
| dates are compared by day | a column of dates is refused |
| a unit whose time to take up is not over is left out (§2.7) | counted as not having taken up |
| two names that differ only in capitals are refused: many warehouses read them as one | both kept |
| an events table that shares no unit with the exposures has a note | zeros, silently |

## 7. Numerical care

- §3.1 decides all large-offset cases: raw sums of squares fail them.
- `fsum` against `sum` on one thread: at most 1e-12 on the saved calls.
- The covariate's mean for gaps is one float over all units, so the order of rows shows in its last digit only.
- Integers are added as integers (DuckDB `HUGEINT`), then read as whole numbers.

## 8. Other warehouses

The tests run on DuckDB, and with `INCR_TEST_POSTGRES=<url>` on PostgreSQL, with the session on New York time (`tests/warehouse_support.py`). Those marked `cloud` reach every construct of the SQL in about 60 queries. With `INCR_TEST_CLOUD=snowflake` or `bigquery` they run there, each against the same data as a dataframe or in plain Python. Other warehouses that Ibis reaches are not tested.

Ibis gives an `any` over a window only the rows so far on Snowflake and BigQuery, without an error, so rows of other experiments could be counted: ask with a `count` over the window instead.

The package sends one query that reads. For SQL in definition files Ibis asks PostgreSQL for the columns through a temporary view, which it drops.

What would differ, all in `statement.py` or the types Ibis picks: a sum in the order of its values (§3.5: DuckDB and PostgreSQL take `ORDER BY` inside an aggregate); sums that lose no digits (`fsum` is DuckDB's; elsewhere each value is cut in two on a grid on which the larger parts add up exactly, and both are given to `SUM`, for squares and products of a metric with several columns, which are subtracted from each other: at a million units PostgreSQL's plain sum was off by up to 8e-12, this one by 2e-16); moving a zoned instant to UTC; `GREATEST` over nulls (handled: none is passed); the days of a unit are unnested from a range, which Ibis has to support for the backend; a date minus a date.

## 9. The comparison

Each saved call was run through both packages on the same connection (633 rows, 7,770 values), then 1,500 random definitions and events (5,930 rows, 68,091 values). They differ only on purpose, as §6 and `docs/differences.md` say; values that should agree do so to 4e-13 on the saved calls and to 6e-9 on the random ones.
