# Slice 2: the warehouse path

## Question
Does the pilot's result carry over to the warehouse path? Build that path on `incr` to the same standard, run it and today's `increment` on the same cases, and count. Under about 5,000 new source lines at equal cases passed means it carries over; over about 12,000 means this area's size is inherent.

## Scope
In, both through the existing `summarize` / `analyze`:
- **A. Reduce in the warehouse.** A warehouse table with one row per unit is reduced to moments inside the warehouse. Only aggregates leave it.
- **B. Build the per-unit table.** From an exposure log and event tables: who is enrolled and in which arm, each unit's value over a window after exposure, a pre-exposure value for a covariate, leaving out units whose window is not finished, one breakdown column.

Tables are Ibis table expressions. Tests run on in-process DuckDB. Ibis is an optional dependency, imported only when a warehouse table is passed; `import incr` must still work without it.

Out: YAML or SQL-string definitions; filters, joins and dimension tables as library features (the user's Ibis expression does them); triggers; clusters; retention bands; other aggregations (min, max, distinct count, per-event and per-day averages); winsorization; daily, as-of and calendar views; snapshots and temporary tables; saved artifacts; named time zones; inferring how far the data is loaded; running against any warehouse but DuckDB (use only portable Ibis operations, but nothing else is executed). Do not add an option, type or helper this page does not name.

Conventions follow today's package so results are comparable. Stated departures: the day the data is loaded through is declared, not inferred (today's package also censors by each event type's latest loaded date); a null value in a counted row always refuses (today's package can also skip or zero it); each call reads the tables as they are (today's package snapshots them first).

## Public names (4 new, 27 in all)
```python
Experiment(exposures, *, unit, arm, time, start, observed_through, measures, end=None, utc_offset=0)
total(events, column, *, time, days=None, pre_days=None)    # per-unit sum of a value column
count(events, *, time, days=None, pre_days=None)            # per-unit number of rows
occurred(events, *, time, days=None, pre_days=None)         # 1 if the unit has any row, else 0
experiment.units(by=None)                                    # lazy Ibis table, one row per enrolled unit
summarize(data, *, metrics, arm=None, by=None, unit=None)    # data: dataframe, Ibis table or Experiment
analyze(data, *, control, metrics, arm=None, by=None, unit=None, alpha=0.05, alternative="two-sided")
```
`measures` maps a name to a measure. Metrics refer to measures by name exactly as they refer to columns: `mean("revenue", covariate="revenue_before")`, `ratio("revenue", "orders")`, `conversion("bought")`.

```python
experiment = incr.Experiment(
    exposures,
    unit="user_id",
    arm="variant",
    time="exposed_at",
    start="2025-01-15",
    end="2025-02-15",
    observed_through="2025-03-01",
    measures={
        "revenue": incr.total(purchases, "amount", time="purchased_at", days=14),
        "revenue_before": incr.total(purchases, "amount", time="purchased_at", pre_days=14),
        "orders": incr.count(purchases, time="purchased_at", days=14),
        "bought": incr.occurred(purchases, time="purchased_at", days=14),
    },
)
summary = incr.summarize(
    experiment,
    metrics=[
        incr.mean("revenue", covariate="revenue_before"),
        incr.ratio("revenue", "orders"),
        incr.conversion("bought"),
    ],
)
summary.enrolled, summary.conflicting  # units enrolled per arm; units left out
result = incr.estimate(
    summary, control="control"
)  # incr.analyze(experiment, control=..., metrics=...) does both steps
```
`Summary` gains two fields, both `None` for dataframes and plain Ibis tables: `enrolled` (mapping `(segment, arm) -> enrolled units`) and `conflicting` (units left out because their exposures disagree). They are read from `summarize`; `Result` does not carry them. Nothing else about `Summary`, `Estimate`, `Result` or the kernel changes.

## Rules for B
**Time.** Every timestamp is an instant. A column without a time zone is read as UTC; a column with one is converted to UTC; the connection's session time zone never changes a result, including zones with daylight saving and at any time of year. The local day of an instant is the calendar date of `instant + utc_offset hours` (`utc_offset` between −12 and 14, a multiple of 0.25, default 0). `start`, `end` and `observed_through` are local days, given as `datetime.date` (not `datetime.datetime`) or exactly `"YYYY-MM-DD"`. `observed_through` is the last local day whose events are fully loaded; declaring a later day scores unfinished windows as complete.

**Enrollment.** Exposure rows with a null unit or null time are ignored. So are rows whose local day is outside `[start, last]`, where `last` is `observed_through`, or `min(end, observed_through)` when `end` is given. Among the rows that remain, a unit is *conflicting* when its rows name more than one arm or include a null arm; it is left out and counted. Every other unit is enrolled: its arm is its one arm, `exposed_at` is the instant of its earliest row and `exposure_day` is that instant's local day. Exposure in the same arm more than once changes nothing.

**Measures.** A measure reads an events table that has the experiment's unit column (same name) and its own `time` column. Event rows with a null unit or null time are ignored, as are rows of units that are not enrolled. For an enrolled unit the rows that count are:
- `days=N` (whole number, at least 1): `instant > exposed_at` and local day `≤ exposure_day + N − 1`. The exposure day is day 0. The measure is *complete* for the unit when `exposure_day + N − 1 ≤ observed_through`.
- `pre_days=N`: local day `≥ exposure_day − N` and `instant < exposed_at`. Always complete.
- neither: `instant > exposed_at` and local day `≤ observed_through`. Always complete.

`total` is the sum of `column` over those rows, `count` their number, `occurred` 1 if there is one, else 0. A unit with no such rows has value 0. A measure that is not complete for a unit is null for that unit (censored), never a partial value. Measures on different tables, or several on one table, never multiply each other's rows.

**The units table.** `experiment.units(by=None)` executes nothing. Columns, in order: the unit column and the arm column under their declared names; the `by` column if given (a column of `exposures`, taken from the unit's earliest row, the smallest non-null value if several rows share that instant); `exposed_at` (UTC timestamp); `exposure_day` (date); then one column per measure in the order declared (`total` as float64, `count` and `occurred` as int64).

**Summarizing an `Experiment`.** `arm` and `unit` are declared on the experiment and must not be passed. Each metric uses the enrolled units for which all of its columns are complete; the rest are left out of that metric only. `enrolled` and `conflicting` are filled. A null, NaN or infinite value in a `total` column refuses with `missing_values` (field: the measure's name; value: how many rows) when the row falls inside the window of an enrolled unit, censored or not, and a requested metric uses the measure; its `route` says to fill or filter the events expression. A null `by` value on an enrolled unit also refuses with `missing_values`. `units()` itself never refuses for data. A metric whose units are all censored gives rows with `too_few_units`; it is not a refusal.

## Rules for A
`summarize(table, arm=..., metrics=..., by=..., unit=...)` on an Ibis table applies the same checks and codes as on a dataframe (unknown column, not numeric, missing values including NaN and infinity, not binary, duplicate units when `unit` is given, null arm or segment, too few arms) and returns the same `Summary`. For A and B alike:
- Means and covariances agree with the dataframe path on the same per-unit values to 1e-9 relative, also when cells differ in scale by many orders of magnitude. Moments are centred in SQL on a pivot near each cell's own data (one pivot per metric column, segment and arm); never raw sums of squares about zero.
- One query per `summarize` call, however many metrics and arms, so every number comes from one reading of the tables. No table is created, changed or dropped.
- Arms and segments are ordered as on the dataframe path.

## Refusals when declaring (no query runs)
`Unsupported` `unsupported`: `exposures` or an events table that is not an Ibis table. `InvalidArgument` `unknown_column` (allowed = the table's columns): a named column that is missing, including the unit column on an events table, a metric column that names no measure (allowed = the measure names), and `by` not in `exposures`. `invalid_option`: a `time` column that is not a timestamp; `days` or `pre_days` that is not a whole number of at least 1, or both given; `start` after `end`, or `observed_through` before `start`; empty `measures`; a measure name equal to the unit, arm or `by` column, `exposed_at` or `exposure_day`; `arm` or `unit` passed with an `Experiment`, or `arm` missing without one. `InvalidData` `not_numeric`: a `total` column that is not numeric. `OutOfRange` `out_of_range`: `utc_offset` outside [−12, 14]; a `utc_offset` that is not a multiple of 0.25 or a day that is not a date is `invalid_option`. Also `invalid_option`: a column given as anything but a string (an Ibis column, for example); a boolean for `days`, `pre_days` or `utc_offset`; `by` equal to the unit or arm column, `exposed_at` or `exposure_day`; exposures and events tables that do not belong to one connection. As before, no ordinary mistake may surface as a raw Python, Ibis or DuckDB error.
Refusals that need data come from the one query, in this order for an `Experiment`: `too_few_arms` when fewer than two arms have enrolled units, a null `by` value, unusable `total` values, `not_binary`; a plain Ibis table uses the dataframe path's order. An error the warehouse itself raises while the query runs (an outage, a permission, an engine fault) is not a mistake in the call and propagates unchanged.

## Cases
`cases/warehouse.json`, same envelope as the other families. Input: `utc_offset`, `start`, `end`, `observed_through`, `exposures` (column names and rows), `events` (named tables of rows), `measures` (name → kind, table, column, `days`, `pre_days`), optional `by`, optional `session_time_zone`, and for end-to-end cases `metrics`, `control`, `alpha`, `alternative`. Timestamps are ISO strings; one with an offset makes its column time-zone-aware. Expected: `units` (unit → arm, segment, `exposed_at`, `exposure_day`, each measure's value or null), `enrolled`, `conflicting`, `arms` (measure → arm → units with a value and their mean), for end-to-end cases `rows` as in the other families, or `refusal` (class, code, field).
Expected values come from `cases/generate/warehouse.py`: plain Python over the literal rows (`datetime`, `Fraction`), following this page; it imports neither package, nor Ibis, nor DuckDB. End-to-end rows reuse the reference arithmetic already in `cases/generate/`.
Every events table in a case that today's package is compared on has one row for a unit that is never exposed, dated on `observed_through`, so that today's own latest-loaded-date rule does not censor more than this page does; one case leaves that row out and is the stated departure.
One row per behaviour, no grids: the first and last instant of `start`, `end` and `observed_through` at offsets 0, −5 and 5.5; exposure before the window and again inside it; null unit, time and arm; two arms; repeated same-arm exposure; an event at the exposure instant, one microsecond after, at the last instant of the last window day and at the first instant after it; a one-day window; no window; events after `observed_through`; the pre-period's first instant, the instant before it, and the exposure day before exposure; negative values; no events (zero); events of units not enrolled; two measures on two tables with several rows each; a window ending on `observed_through` and one day past it; a ratio whose parts have different windows; a breakdown column; integer and string unit ids; a time-zone-aware column under a non-UTC session time zone; each refusal that needs data; two end-to-end cases (an adjusted mean, a ratio).
`tests/adapters.py` gains `run_warehouse(input) -> dict`. For `IMPL=new` it returns every expected key. For `IMPL=old` it writes today's YAML definitions for the same tables (today's `end` is `min(end, observed_through)` and its `observation_end` is `observed_through`), runs `increment.from_definitions`, and returns the keys today's public API can supply; a key it cannot supply is reported as not comparable, not as a failure.

## Tests and budgets
- `tests/test_warehouse.py`, rows through public calls on in-process DuckDB: `analyze(experiment)` equals `analyze` on the executed units table with censored units filtered out, per metric, to 1e-9; a plain Ibis table equals the same data as a dataframe (rows and refusal codes); one row per declaration refusal; `enrolled` and `conflicting`; a metric with every unit censored. No SQL text, no statement counts, no private functions.
- New source: at most 1,200 lines (`incr/warehouse.py` plus the changes to `incr/frame.py` and `incr/__init__.py`). At 2,400 the lane stops and reports. New tests and adapter code: at most 500 lines.
- Measured and reported, not asserted: `analyze(experiment)` with 200,000 units, 1,000,000 events and 5 metrics on DuckDB in under 2 seconds; the number of statements one call sends.
- Nothing outside `pilot/` changes; no new scripts outside `cases/generate/`; no CI changes.

## Practicality check
| Check | Risk in ordinary use | What the design does |
|---|---|---|
| First result | Setup before anything works | An Ibis connection, two tables and about twelve lines; no YAML directory, catalog file or temporary tables |
| Real numbers | A 30-day test with a 14-day window read on day 20 leaves out everyone enrolled after day 6 | They are left out of that metric only and counted: compare `enrolled` with each row's unit counts |
| Routine noise | Running test, late data, duplicate or null exposure rows | `end` optional; `observed_through` declared; nulls and repeats ignored; conflicting units left out and counted; none of these refuses |
| Not proven vs broken | Unfinished windows | Censored, never refused; a metric with no finished unit is an unavailable row |
| Recovery | A null value refuses | The route names the fix: fill or filter the events expression. Every input is the user's own Ibis expression |
| Several people at once | Shared files, locks | None: read-only queries, no stored state |
| The usual way | tea-tasting reduces a per-unit Ibis table to aggregates in one query (part A is the same). GrowthBook has fact tables with a timestamp and ids, count and sum per user, a conversion window from first exposure or none, and removes users seen in two variations (part B is the same) | Two differences kept from today's package: an event at the exposure instant does not count, and windows are calendar days, not elapsed hours |

Run from `pilot/`: `../.venv/bin/python -m pytest`.
