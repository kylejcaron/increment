# Results by day: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when the data has one row per unit per day: daily and as-of series, windows counted from exposure, and retention; written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/days_old.json.xz` from raw inputs with a script that follows this note (`pilot/evidence/days/method/recompute.py` with `days.py`; report `pilot/evidence/days/reports/method.md`). "Ran" means today's package was run and its result is saved; "read" means the code was read. Shared rules are in `docs/development/methods/plain.md` ("plain §n"), `segments/method.md`, `encouragement/method.md` and `conversion_exact/method.md`, cited the same way.

**File keys.** Under `increment/`: `da` _day_axis.py · `fp` _frame_panel.py · `win` _window.py · `lab` _day_axis_labels.py · `fm` _frame_moments.py · `fr` frame.py · `fv` _frame_validation.py · `be` breakout/estimates.py · `pa` _policy_alpha.py · `asl` readouts/_asof.py · `dly` readouts/_daily.py · `lo` _lift_options.py · `nds` query/_native_day_source.py · `nat` query/native_source.py · `qb` query/builders.py · `enc` estimation/encouragement.py · `com` readouts/_common.py. Under `docs/`: `dmt` guides/metric-types.md · `ddm` guides/data-model.md. Under `tests/`: `tbd` breakout/test_daily.py · `tad` test_analysis_daily.py · `taa` test_analysis_asof.py · `tfp` test_frame_panel.py · `tqb` query/test_builders.py · `ttr` estimation/test_triggered_sequential_validity.py.

**Where the line is drawn.** In scope: the order and arithmetic of days, who counts on a day, windows and bands, maturity and censoring, the running total, the cohort series, values rows, the gate and the level of a day's lift, the monitoring note, the rows of days without an estimate, triggered series, and what day views refuse. A day's lift **is** the plain comparison (plain §3, §4) or the exact test on that day's units, called unchanged. Belonging to other units: the finite-sample test (`conversion-exact`), the three encouragement estimates (encouragement §2), the posterior columns (`bayes`), adjustment by several covariates (`cuped`), registered plans (`sequential`: an as-of view of one shows its last checkpoint, `asl:273-363`), caps and quantiles (day views refuse both).

**Notation.** `d` a day, `e` a unit's exposure, `t = d - e` its *elapsed days*; the exposure day is 0. `w` a metric's window, `[a, b)` a retention band, `b` none when unbounded. A *panel* is a dataframe of unit-days; the *warehouse* is event definitions.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| Missing unit-days of a represented unit are treated as zero, on every path (`ddm:205-207`, `ddm:226-233`) | On a panel, a day on which **no** unit has a row does not exist: no daily or as-of row (§1.4) | ran: `missing.empty_day` |
| The date column may be a number or a label such as `"d9"` (`ddm:238-243`) | Values views and the daily lift refuse both; the as-of lift works (defect 2) | ran: `directed.lift_on_label_axes` |
| `completion_policy=True` counts a unit once its window has elapsed and its data runs through the window's end (`ddm:120-125`) | It counts from the day **after**: elapsed `>= w`. A window that closes on the last day of data is in the whole window and never in this series (defect 16) | ran: `directed.maturity_edge` |
| An unbounded retention band "has no maturity date" (`dmt:510-518`) | The whole window gives it one: units observed for fewer than `a` days are dropped (`win:103-107`) | ran: `doc.retention_bands` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran unless marked). 1 to 15 are the reference lane's, 16 to 28 were found while writing this note.

1. One run with a values view and a lift view on ISO text days cannot be put in one frame: bare polars `SchemaError` (`doc.api_one_capture`).
2. Number and label days: values views and the daily lift refuse with `breakout.coerce_type_datetime`, the as-of lift keeps the label (`library.polars_int`).
3. Compliance by day refuses the whole view when an arm is thin on any day (`directed.compliance_thin_days`, §6.4).
4. As-of views fail on nanosecond day columns, or a millisecond day beside a date exposure: bare `InvalidOperationError` (`edge.calendar_extremes`).
5. Decimal columns fail at binding with the same error (`edge.decimals`).
6. A text exposure beside a date day column binds, then fails uncoded on the whole window (`refuse.columns`).
7. CUPED with one covariate on a panel's day views says the arm has no covariate; the truth is that a panel serves none by day (`refuse.unsupported`).
8. A day without any row is missing from a panel's series (`missing.empty_day`).
9. An exposure with a time of day silently loses the unit's exposure day: midnight lies before the exposure (`refuse.columns`).
10. Text where a list belongs is read as one metric or letter by letter (`refuse.argument_types`).
11. `View` accepts `through_day`, `day_domain`, `time_basis="cohort"` that no run serves (`option.view_coordinates`).
12. `window_days=2**63` refuses with a digest code (`option.window_days_mean`).
13. Lift rows without an estimate leave both counts empty, also when both arms have units (`missing.one_unit_arm`).
14. Values rows always carry a 95% interval, whatever the plan's `alpha` (§4.1; `option.plan_level_and_side`).
15. Uncoded errors for wrong arguments, listed in §7.4.
16. **The completed as-of series never reaches the whole-window result** when some window closes on the last day (§2.2).
17. **Filled warehouse days copy another day's row** (§6.2): a day with 0 units shows the `reference_df`, `note` and `low_reliability` of whichever day the database returned first (`directed.days_before_the_first_unit`).
18. **A day view drops a mean at or below zero even when the margin is absolute**, where the whole window tests the difference (§3.1 against plain §6.1; `directed.margins_on_poor_days`).
19. **A triggered lift view has rows of the control arm against itself** on days when control has no triggered unit (§2.5; `warehouse.triggered`).
20. **The same primary is read at two kinds of level.** Assigned rows divide `alpha` by the arms with a unit that day, triggered rows by every enrolled arm (§4.3; `directed.triggered_rosters`).
21. **Daily lifts by segment ignore the declared correction**, `"bonferroni"` and `"bh"` alike; as-of applies the first and refuses the second (§4.3; `refuse.unsupported`, `directed.levels_by_day`).
22. **A 0/1 column converted on two days refuses the whole window and is served by day.** As-of and warehouse readings count "ever", the panel's whole window adds and refuses a sum above 1 (`doc.daily_flags_become_counts`).
23. Facts that stop loading early still list the later days, with zeros: the daily lift reads `nonpositive_mean` for days nobody has loaded (`directed.stale_fact_daily_lift`).
24. In a triggered reading an outcome counts from the trigger on and uptake from the exposure on, so the effect on takers counts uptake before the trigger (`directed.triggered_rosters`).
25. `count_distinct` over days counts distinct daily **sums**, and on one day is 0 or 1 (§2.6; `directed.warehouse_aggregations`).
26. The same hazard has two codes: a window of 0 days is `model.field.range` on a panel and `definition.validation` in definitions; an unknown day is `source.panel.observation_end` or `source.panel.as_of`.
27. `readouts.asof_lift` and an as-of view answer the same question with other reasons, counts and notes (§6.5).
28. A retention metric under `daily` is indexed by exposure day, and sits in one frame with metrics indexed by calendar day; only `ds_basis` tells them apart (`warehouse.several_metrics_one_run`).

## 1. The data

### 1.1 Ways in

| Way in | One row is | Days come from | Cite |
|---|---|---|---|
| dataframe, `shape="panel"` | a unit and a day; missing rows allowed | `date=`, and `exposure_date=` for anything counted from exposure | `fr:2723-2833` |
| definitions | an event | the event's local day under `day_boundary` | `qb:304-346`, `qb:1506-1524` |
| unit-day artifact | the same unit-days, stored | the same; segments and triggers only if published with the extension | ran: `path.unit_day_artifact` |
| summary, saved moments, switchback | | none: day views refuse (§7.2) | ran: `path.*`, `doc.summary_refuses_days` |

Without `exposure_date` a panel serves only the whole window of unwindowed metrics. An artifact gives the numbers of its definitions; the one difference between a panel and definitions is the daily view of bounded retention, which only the latter serve (§2.4).

### 1.2 The order of days (`lab:63-122`)

Dates, datetimes and numbers order themselves. Text is ordered only if **one** rule fits **every** label, tried in this order:

| Rule | Example | Place |
|---|---|---|
| all ISO dates | `2025-03-03` | the date |
| all ISO timestamps at exactly midnight, no zone | `2025-03-03T00:00:00` | the date |
| all one prefix and a whole number with an optional minus | `d1`, `d-1`, `day_10` | the number |

Anything else refuses `frame.asof.day_axis_unorderable`: other shapes, a mixture, binary values, and two labels with one place (`d1` beside `d01`). The rule is applied to the panel's days and the exposures together (`fm:1113`, `fp:98-107`).

### 1.3 Elapsed days (`fp:392-455`)

| Axis | `t = d - e` |
|---|---|
| numbers | the difference; whole numbers saturate at the 64-bit ends instead of wrapping |
| calendar | the difference in microseconds over 86,400 s: a **fraction** when either side has a time of day |
| text | the difference of the places, in days |

### 1.4 The days of a panel

The series has a row for each day on which at least one analysed unit has a row, up to `observation_end` (`fp:372-376`, `fp:64-66`). A unit without a row on such a day has the value 0 (`fp:367-369`). A null is what the metric's `missing` says: refused, or 0; `"skip"` is refused on panels (§8). `densified_cells` counts, over units and listed days with `t >= 0`, the cells with no row or a null (`fp:64-77`).

### 1.5 The last day

`observation_end` is a day of the axis's own kind (§7.1). Later values are dropped, and units exposed after it are not enrolled (`fp:600-615`, `fp:80-84`). Each windowed metric has its **edge**, the last day it could have been observed (`fm:1378-1395`, `fp:684-715`):

1. `observation_end` when given;
2. else the last day with a non-null raw value of its column, a ratio the earlier of its two; a column without any value uses the panel's last day.

### 1.6 The warehouse

| Item | Rule | Cite |
|---|---|---|
| local day | the event's UTC time plus the fixed offset of `day_boundary`, as a date | `qb:304-319` |
| enrolment | exposure events with local day in `[start, end]`, both included; no upper limit without `end`; a unit's first one counts | `qb:380-389`, `qb:392-436` |
| outcome events | strictly **after** the exposure time; uptake at or after it | `qb:1511-1524` |
| days of a unit | every calendar day from its exposure day to the horizon, with 0 events where there are none | `qb:1506-1509` |
| horizon | `observation_end`, else `end`, else the last event of any declared metric | `qb:1506-1507`, `nat:2185-2215` |
| pinned snapshot | events after the cutoff are gone; the horizon is at most the last complete local day | `nat:2761-2791` |
| edge | the earlier of the horizon and the last local day any row of the metric's facts was loaded for; a fact without rows sets no limit and warns | `qb:1843-1876`, `nat:3338-3367` |

With `day_boundary` other than UTC the windows still count local calendar days, so a unit exposed ten minutes before the boundary has a ten-minute day 0.

## 2. The variants

What a unit contributes to each reading, with band `[0, w)` for windowed metrics, `[0, ∞)` for the others and `[a, b)` for retention (`win:44-108`):

| Reading | Unit counts on day `d` when | Its value |
|---|---|---|
| daily (§2.1) | `0 <= t < w` | that day's value alone |
| as-of (§2.2) | `t >= 0`; retention `t >= a` | the total over its days `<= d` inside the band |
| as-of, completed (§2.2) | `t >= w`, retention `t >= b`; and mature | the same |
| whole window (§2.3) | mature | the total over the band |
| cohort (§2.4) | mature, `d = e` | the whole-window value |

**Mature**: `edge - e >= m`, with `m` the last day the outcome depends on: `w - 1`, `b - 1`, or `a` for unbounded retention; an unwindowed metric needs only `edge - e >= 0` (`win:82-108`, `fp:618-640`, `qb:1852-1876`).

### 2.1 Daily

One independent comparison per day; units leave the day after their window closes (`fm:1077-1088`, `nds:512-519`). The value of a conversion is that day's 0 or 1. Retention has no value on one calendar day: panels refuse it, the warehouse gives §2.4.

### 2.2 As of a day (`fm:1234-1375`, `qb:2994-3075`)

- Mean, ratio parts: a running sum in day order, in plain floats from 0.0 (§11). Days outside the band add 0. After its window a unit **stays**, with its total frozen, so `n` never falls.
- Conversion, retention: 1 from the first day in the band with a non-zero value, else 0. A bounded band stops counting at `b`.
- A retention unit enters on day `a`, before its band has closed: a unit whose band closes after the data ends stays 0 for good.
- `completion_policy=True`: a unit enters on day `t = w` (retention `t = b`), not on the last day of its window, and only if it is mature on the metric's own edge (`fm:1312-1319`, `fm:1359-1364`, `qb:3078-3133`). On an unwindowed metric the option changes nothing. Under encouragement both windows must be closed: `t >= max(w, uptake window)`.

### 2.3 The whole window

- *Unwindowed*: units exposed on or before the edge, the exact sum of their values with `t >= 0` (`fp:541-572`). A panel conversion whose sum exceeds 1 refuses (`fm:1928-1942`).
- *Windowed, retention*: mature units; others are dropped, not zeroed (`fm:1865-1893`). Exact sum over `0 <= t < w`; retention is 1 when any day in the band is non-zero.

A panel sums the values for all the metrics of one kind together and adds nothing by day. The rows are plain §4, families and verdict included.

### 2.4 The cohort series (warehouse, bounded retention, `daily`)

Each mature unit appears once, on its **exposure** day, with its whole-window outcome; `ds_basis` is `cohort` (`qb:2886-2960`, `nds:491-510`). The series ends `b - 1` days before the edge.

### 2.5 Triggered (definitions and artifacts with a trigger and a pinned snapshot)

- *Who*: units with a trigger event at or after exposure, up to the cutoff; the first one is the anchor, and `e` in §2 becomes its local day. Outcome events count strictly after it (`qb:437-470`). Uptake keeps counting from the **exposure**.
- *Which rows*: every enrolled arm, on every day from `start` to the last day that has a row of the metric, and at most the pinned edge, whether or not it has a unit; by segment every assigned value too (`da:1070-1205`). Assigned views have no such rows.

### 2.6 Aggregations of events

`D` is the set of the unit's days inside the band so far; a day's sum is `s`, its events `n`.

| `aggregation` | On one day | Over `D` | A unit without events | Cite |
|---|---|---|---|---|
| `sum`, `count` | `s`, `n` | the sum | 0 | `qb:1123-1126`, `qb:3043-3046` |
| `avg_event` | `s / n` | `sum(s) / sum(n)` | left out | `qb:1127-1129`, `qb:3051-3059` |
| `avg_calendar_day` | `s` | `sum(s) / size of D` | 0 | `qb:1091-1093`, `qb:3047-3050` |
| `min`, `max` | of the events | of all events | 0 | `qb:1098-1102`, `qb:3060-3067` |
| `count_distinct` | 1 if any event | the number of different `s` among days with events | 0 | `qb:1074-1077`, `qb:1134-1135`, `qb:3068-3074` |

A ratio applies its parts' rules separately and leaves a unit out when either part does. All ran in `directed.warehouse_aggregations`; `count_distinct` counts days' sums, not values (defect 25).

### 2.7 Encouragement by day

The estimates, their notes and codes are encouragement §2 on the units of the day. What days add:

| Item | Rule | Cite |
|---|---|---|
| uptake of a unit by day `d` | 1 if any day `<= d` with `0 <= t <` uptake window is 1 | `fm:1263-1277` |
| as-of view | rows `itt`, `late`, and one `compliance` series named `uptake` that belongs to no metric | `da:219-240`, `be:5575-5610` |
| cohort of `compliance` | units exposed by `d` (completed: `t >=` uptake window), whatever the metrics' windows; at the plan's `alpha`, two-sided, no role | `da:754-795`, `da:821-906` |
| by segment | instead of that series, one `compliance` row per metric, named `<metric>_uptake`, from that metric's units and at its level | `be:2959-2965` |
| daily view | `itt` and `compliance`; the default asks for `late` too and refuses | `da:344-349` |

A windowed outcome on a panel's whole window refuses (`fr:1938-1950`).

## 3. The gate of a day

### 3.1 Which arms can be compared (`be:2337-2393`, `be:3259-3339`)

Each metric, day and segment by itself. An arm fails for the first that holds:

| Reason of an arm | When |
|---|---|
| `missing_metric_observations` | 0 units |
| none | conversion or retention with a method other than one-covariate CUPED (under a prior, one whose `conversion_inference` is `auto`), no registered plan: one unit and no success are enough (`be:2278-2315`) |
| `few_units` | 1 unit |
| `nonpositive_mean` | the mean, or a ratio's mean denominator, is `<= 0` |

Unlike the whole window, a day has no exemption for an absolute margin. A treatment arm then gets, in this order: `no_treatment_arm` when it has no units that day (`be:5525-5531`); its own `few_units`; `no_control_arm` when control is absent or has 1 unit; its own reason; control's `nonpositive_mean`.

**Which arms are asked for**: the arms of a declared allocation and every treatment arm with a unit on **any** day of the view (`da:1021`, `be:5797-5826`). A day on which no arm at all has a unit has no row, unless §6.2 fills it.

### 3.2 After the estimate (`be:5402-5467`)

A refused estimate becomes the row's reason: a constant arm `zero_variance`; a non-positive mean `nonpositive_mean`; an unusable standard error `extreme_ratio` (plain §6.1 has the guards). CUPED beside an unadjusted method on a conversion: the unadjusted one passes the gate as a conversion, the adjusted one as a mean (`be:3096-3147`, `be:5376-5401`).

### 3.3 CUPED by day

Definitions with `n_pre_periods >= 1` serve the pre-exposure total of plain §1.4 as a fixed covariate, the same on every day (`nds:67-96`, `nds:491-519`). Panels serve none.

## 4. From estimate to row

### 4.1 A value (`be:5111-5184`)

One arm on one day. `few_units` below 2 units; `nonpositive_mean` for a mean, or a ratio's denominator, `<= 0`, conversions included. Otherwise with `m = log(mean)` and `s` its standard error (plain §3, and `log(num) - log(den)` for a ratio):

    value = exp(m),   interval = exp(m -+ z s),   z = the Normal quantile at 0.975

always at 95% and always Normal, never t (`da:1566-1660` passes no level). When an end is not a finite float both are null, with `interval_unavailable_reason` = `readout.cell.interval_not_representable`; the row counts as unavailable although `value` stands.

### 4.2 A lift

Plain §4.1, or the exact test, on the day's units, for the metric's decision method and each sensitivity method (`lo:40-175`). Which conversions go to the exact test is decided for each day by its own counts and level (conversion_exact §3.2), so a series can change method on the way. `low_reliability` is true when either arm has fewer than 50 units (`be:5511-5514`).

### 4.3 The level (`pa:39-93`, `be:5648-5706`)

| Role | Level of the cell |
|---|---|
| primary | `alpha / (P x arms x K)`, one conservative division (plain §4.3); `P` primaries |
| secondary | `alpha / K`; never selected on any day, `discovery` stays null |
| guardrail | its own one-sided level (plain §4.3) `/ K` |
| no plan declared | `alpha / K` |

- `arms`: treatment arms with a unit in **this cell**. An arm that starts later does not cost the earlier days. Triggered: every enrolled treatment arm.
- `K`: the number of segments in the whole view, for an **as-of** view by segment under `"bonferroni"`; else 1. A daily view passes no correction at all.

Those Bonferroni rows show `family_procedure` `bonferroni`, `family_axes` (metric, arm) and `family_guarantee` `finite_sample`, but no size. No day view corrects for the number of days.

### 4.4 Notes (`be:5254-5285`)

As-of rows end with "monitoring readout: fixed-alpha, not valid under repeated looks", and `late` and `compliance` rows without an uptake window with "uptake unwindowed: complier definition drifts as the window grows". Parts are joined by `; `. The `uptake` series carries them on the daily view too. A daily lift and rows without a unit carry none.

### 4.5 Order of rows (`da:1469-1494`)

Day (by §1.2), metric as declared, arm, method, role, estimand, segment, the last five as text. Values: day, metric, arm, segment. The `uptake` series comes after every metric; the code sorts it first and then sorts again (`da:898-905`).

### 4.6 What is shown as the day

A calendar day becomes a date, whatever it was; values views and daily lifts refuse anything else (`be:5015-5034`). The as-of lift keeps the panel's own label.

## 5. State between calls

### 5.1 Within one run

Day views read one capture; nothing is carried to another run. Two readings of the same source give the same rows, except for what defect 17 copies.

### 5.2 A registered plan

The state is the sequential unit's. A day adds three rules: the as-of view shows one row per metric and arm, dated with the last finalized day; a daily lift refuses, because the days are different units; values views do not change (`state.*`, `directed.monitoring_day_axes`). Panels must have `exposure_date`.

## 6. Unavailable results

### 6.1 Assigned rows

`unavailable` holds the reason of §3 or §4.1; `lift`, the means, the difference **and both counts** are null; `reference_kind` is `normal`, `low_reliability` false (`be:5189-5251`). `sampling_available` is false; no code is given. `preferred_direction` is null as well.

### 6.2 Filled days (daily views of definitions and artifacts, `da:1208-1334`)

A daily series of assigned units lists every day from `start` to the horizon, and to `start + w - 1` for a windowed metric, once the metric has a row anywhere. A missing (metric, arm, method, segment) gets a row with `unavailable` = `missing_metric_observations`, `n` 0, both counts 0; the rest is copied from that cell's first row in the order the database returned (defect 17). Lift rows carry the code `readout.cell.missing_metric_observations`. A panel, an as-of view, retention and a running experiment (neither `end` nor `observation_end`) fill nothing.

### 6.3 Triggered rows (`da:399-594`)

| Units | `unavailable` | Code | Counts shown |
|---|---|---|---|
| treatment 0, or control 0 (its own row, defect 19) | `few_units` | `readout.cell.missing_arm` | both |
| treatment 1 | `few_units` | `readout.cell.missing_metric_observations` | none |
| treatment 2 or more, control 0 | `no_control_arm` | `readout.cell.missing_arm` | none |
| treatment 2 or more, control 1 | `no_control_arm` | `readout.cell.missing_metric_observations` | none |

`failure_context` holds `day` and `observed_units`, and for the first line `group_id` and `reason`. A row that could be estimated, such as a conversion with one unit, is left alone. `late` is asked twice for an empty arm, on the absolute and the relative scale. **One** cell with 0 units marks every row of the view `decision_scope_complete` = false, `readout.scope.decision_incomplete`, reason `triggered_cell_unavailable`; so it does for values.

### 6.4 Encouragement

- A weak first stage (encouragement §2.1) gives one `late` row on the absolute scale: `estimation_failed`, code `estimation.encouragement.late.weak_first_stage` with the first stage's numbers.
- The `uptake` series with an arm of fewer than 2 units on **any** day: assigned views refuse whole (`readout.serialization.identity_mismatch`), because the row made for that arm contradicts the view's own record (`da:597-667`); triggered views show it, with `no_control_arm`, `no_treatment_arm` or `few_units` and both counts.

### 6.5 The as-of rows of a source (`readouts.asof_lift`, `asl:174-270`, `asl:366-539`)

Each day is read like a whole window: failed cells keep their code and the additive difference where plain §6 keeps it, `arms` counts treatment arms with a unit that day, secondaries stay at `alpha` with "; family verdicts at run()" in the note, `compliance` comes first in the day and has no counts. Order: day, `compliance`, metric.

## 7. Refusals

Each code was recorded by the saved call named, unless marked *read*. Codes of declaring metrics and plans that have nothing to do with days are plain §7.1.

### 7.1 Binding a panel, in the order checked (`fr:2715-2850`, `fv:1340-1436`, `fv:2150-2210`)

| Fault | Code | Call |
|---|---|---|
| one of `unit`, `group`, `date`, `metrics` not given; no frame | uncoded `TypeError` | `refuse.argument_types` |
| `design` and `control` both or neither | `query.fact_resolution.pass_exactly_one` | `refuse.declarations` |
| a cluster | `evidence.cluster_unavailable` | `refuse.declarations` |
| not a dataframe | `source.frame.input_type` | `refuse.argument_types` |
| retention without a band | `frame.metric.type_retention_needs` | `doc.summary_refuses_days` |
| a band on another kind | `frame.metric.sets_threshold_days` | `doc.summary_refuses_days` |
| a window on a quantile | `frame.metric.window_days_supported` | `doc.summary_refuses_days` |
| band start negative; end not above start | `definition.retention.threshold_days_non_negative`, `definition.retention.threshold_days_lower_bound_non_negative`, `definition.retention.threshold_days_upper_exceeds_lower` | `option.threshold_days` |
| retention under encouragement | `readout.encouragement.retention` | `combo.encouragement_panel` |
| a covariate on a windowed or retention metric | `frame.validation.from_unit_panel` | `refuse.declarations` |
| a registered plan without `exposure_date` | `source.frame.sequential_exposure_date` | `directed.source_readout_edges` |
| segment column reserved, in another role, or a metric | `frame.validation.breakout_reserved_internal`, `frame.validation.breakout_overlaps_metric` | `refuse.argument_types`, `refuse.declarations` |
| a column that is not there | `source.frame.metric_missing` | `refuse.declarations` |
| metric is an identity column; numerator is denominator; metric named `ds`, `unit_id`, `group_id` | `frame.validation.metric_overlaps_column`, `source.frame.ratio_same_column`, `frame.panel.declaration_canonical_collision` | `refuse.declarations` |
| arm label reserved | `frame.validation.group_label_reserved` | `refuse.columns` |
| unit or day null; a value or number day not finite | `source.frame.null_identity`, `source.frame.non_finite` | `refuse.columns`, `refuse.values` |
| a time of day in text, a time zone, days past 2^63 | `source.panel.day_grain_columns` | `refuse.columns`, `edge.day_index_extremes` |
| numbers in one day column, dates or text in the other | `frame.validation.dtype_disagree_day` | `refuse.columns` |
| `observation_end` of another kind, unreadable, or before the first day | `source.panel.observation_end` | `option.observation_end_refused` |
| units without an arm (`on_unassigned="error"`) | `source.frame.unassigned` | `option.on_unassigned` |
| control not in the data | `source.frame.control_missing` | `directed.names_and_labels` |
| a unit twice on a day | `source.panel.duplicate_unit_days` | `refuse.columns` |
| a unit in two arms | `source.panel.multi_group_unit` | `refuse.columns` |
| window or retention without `exposure_date`, or an exposure that varies within a unit | `source.panel.exposure_date` | `doc.panel_without_exposure_date`, `refuse.columns` |
| exposure null | `source.panel.null_exposure` | `option.on_unassigned` |
| uptake not 0 or 1 | `source.frame.uptake_not_binary` | `combo.encouragement_panel` |
| `missing="skip"`; a null under `"error"` | `frame.missing_policy.panel_skip`, `frame.validation.metric_value_missing` | `option.missing_values` |
| conversion not 0 or 1 | `source.frame.conversion_not_binary` | `refuse.values` |
| segment varies within a unit | `frame.validation.breakout_unit_stable` | `refuse.declarations` |
| labels without an order, when a metric is windowed | `frame.asof.day_axis_unorderable` | `refuse.columns` |

Control is checked again after units are dropped for a null or a late exposure. Twelve pairs of faults are saved in `directed.which_day_refusal_wins`. A registered plan skips the control check.

### 7.2 Asking for a day view, before any number, in order (`da:163-216`, `da:243-397`)

| # | Fault | Code | Call |
|---|---|---|---|
| 1 | `population=` given to `run` and not on the view | `kernel.request.population_scope_only` | `refuse.unsupported` |
| 2 | `through_day`, `day_domain`, `time_basis="cohort"`, completion on `daily`; a method, prior or estimand for a values view | `kernel.run.execution_unavailable` | `option.view_coordinates`, `combo.prior` |
| 3 | unknown metric | `facade.analysis_config.unknown_metric_declared` | `refuse.unsupported` |
| 4 | triggered without a trigger | `facade.analysis.trigger_unsupported` | `option.view_coordinates` |
| 5 | clusters | `facade.analysis.clustered_day_axis` | `warehouse.refusals` |
| 6 | triggered without a pinned snapshot | `source.native.trigger_evidence_required` | `warehouse.refusals` |
| 7 | registered plan, as-of lift by segment | `sequential.route.unsupported` | `directed.segmented_refusals` |
| 8 | no exposure date, or a source without days | `evidence.grain_unavailable` | `doc.panel_without_exposure_date` |
| 9 | a cap or floor | `evidence.operation_unavailable` | `refuse.unsupported` |
| 10 | a quantile, definitions | `breakout.quantile` | `warehouse.refusals` |
| 11 | unbounded retention, daily | `breakout.retention.unbounded` | `doc.retention_bands` |
| 12 | retention, as-of lift, encouragement | `breakout.retention.encouragement` | `combo.encouragement_warehouse` |
| 13 | unbounded retention, completed | `breakout.retention.completion` | `directed.window_and_band_edges` |
| 14 | daily lift, encouragement, `late` asked for or nothing said | `facade.analysis.encouragement_daily_late` | `combo.encouragement_panel` |
| 15 | lift, observational design | `facade.analysis.observational_day_axis` | `refuse.unsupported` |
| 16 | as-of lift by segment under `"bh"` | `facade.analysis.bh_segmented_asof` | `refuse.unsupported` |
| 17 | as-of lift, encouragement, any margin | `readout.metric_declare_non` (`com:295-309`) | `directed.which_day_refusal_wins` |
| 18 | daily compliance by segment | `facade.analysis.daily_compliance_dimension_unsupported` | `directed.segmented_refusals` |
| 19 | undeclared segment | `facade.analysis.unknown_dimension` | `refuse.unsupported` |
| 20 | definitions, daily by segment, a metric added at `run` | `facade.analysis.undeclared_metric_for_dimension` | `directed.metric_declared_at_run` |
| 21 | registered plan, daily lift | `readout.inference.disjoint_slices` | `refuse.unsupported` |
| 22 | estimand unknown; not `itt` without encouragement | `readout.estimands.unknown`, `readout.assignment.estimands` | `refuse.unsupported` |
| 23 | as-of `late` without an exclusion restriction | `identification.encouragement.exclusion_required` (`enc:215-222`) | `directed.which_day_refusal_wins` |

An encouragement view that asks for `compliance` alone skips 8 to 21. Values views never meet 7, 12, 14 to 18 and 21 to 23.

### 7.3 While reading

| Fault | Code | Call |
|---|---|---|
| completed windows with an unwindowed uptake; with an unwindowed outcome | `source.compliance_summary.completed_window_required`, `frame.moments.asof_completed_requires_uptake_window` | `combo.encouragement_panel` |
| an artifact without the segment's extension | `artifact.extension.missing` | `path.unit_day_artifact` |
| a quantile on a panel, daily; as-of | `readout.metric.quantile_grain`, `frame.asof.quantile_unsupported` | `panel.quantile` |
| retention on a panel, daily | `source.frame.retention_daily` | `combo.segments_panel` |
| an exposure that has no place among the days | `frame.asof.day_axis_unorderable` | `refuse.columns` |
| a panel conversion that adds to more than 1 | `frame.moments.metric_type_conversion` | `doc.daily_flags_become_counts` |
| encouragement, windowed outcome, panel whole window | `source.frame.windowed_encouragement_total` | `combo.encouragement_panel` |
| values or daily lift on number or label days | `breakout.coerce_type_datetime` | `library.polars_int` |
| CUPED by day on a panel | `estimation.cuped.arm_no_covariate` | `refuse.unsupported` |
| CUPED without a pre-period: ratio; others | `estimation.engine.ratio.cuped`, `evidence.operation_unavailable` | `directed.warehouse_segments_and_covariates`, `combo.cuped_warehouse` |
| an uptake series with a thin arm | `readout.serialization.identity_mismatch` | `directed.compliance_thin_days` |
| sums past the float range | `estimation.armstats.arm_stats.group_summary_moment` | `edge.near_overflow` |
| a source's completed moments of unbounded retention; its unit rows of a windowed metric | `frame.frame_panel.asof_moments_completed`, `source.frame.unit_frame_panel` | `directed.maturity_edge`, `directed.label_order` |
| `readouts.asof_lift` with segments; with one covariate | `readout.asof.segment_unsupported`, `readout.scalar_method_evidence` | `readouts.asof_lift` |
| `compliance` as of something that is no day | `source.panel.as_of` | `readouts.asof_lift_encouragement` |

### 7.4 Definitions, and uncoded errors

Definitions refuse when loaded: `definition.retention.metric_window_days` (a `window_days` on retention, `doc.retention_bands`), `definition.ratio.window_mismatch` (`warehouse.refusals`), `definition.validation` (a window of 0, `warehouse.refusals`), `definition.day_boundary_accepts` (anything but `UTC` and a whole-minute offset in the form shown there, `doc.day_boundary`). A reader without its database: `kernel.run.reader_offline` (`doc.data_model_warehouse`).

Uncoded: `TypeError` (a missing role, a list as `exposure_date`, `None` as the frame), `DuplicateError` (the day column is the unit column), `AttributeError` (text for a view), pydantic `ValidationError` (a fractional window, a band of three), `InvalidOperationError` (defects 4 to 6), `SchemaError` (defect 1). *Read, not run*: `facade.window.resolve_window_days` for a metric kind no experiment accepts (`win:71`).

## 8. Missing data

| Missing | Panel | Warehouse |
|---|---|---|
| no row for a unit on a listed day | 0 | 0 events: 0, or left out for `avg_event` |
| no row for anyone on a day | the day is not listed (defect 8) | the day is listed |
| a null outcome | refused; with `missing="zero"` 0, and the metric's edge can move back (§1.5; `directed.edge_of_missing_values`) | refused, or 0 by the metric's null policy |
| `missing="skip"` | refused | not an option |
| a unit never seen | cannot be known | enrolled by its exposure event, all zeros |
| days before exposure | values ignored, never refused | events ignored |
| a unit whose window is not over | dropped, warned above 10% | the same |
| units without an arm, without an exposure | refused, or with `on_unassigned="exclude"` left out and counted as `(unassigned)` | counted, never analysed |

## 9. Random procedures

None. No simulation and no seed.

## 10. Reliability notes and diagnostics

| Note | When | Cite |
|---|---|---|
| warning `frame.censoring.dropped_units` | **more** than 10% of the enrolled units of a windowed metric were dropped as not mature: whole window, and the warehouse's cohort series; exactly 10% is silent | `fp:643-681`, `qb:1922` |
| warning `source.native.fact_no_rows` | a windowed metric's fact has no row at all | `nat:3348-3367` |
| warning `breakout.estimates.daily_partial_guarded_arms` | daily lift only: on some day one arm's estimate was refused (§3.2) and another's stands | `be:5420-5425` |
| `low_reliability` | §4.2 | |
| advisories on ratios' denominators | plain §10, for each day | |

`unavailable_cell_count` and its like count the cells of the view as plain §13 does.

## 11. Numerical care that changes outputs

Each step was replaced by its plain float version and the proof run again; the table counts the values that then differ by more than 1e-12 relative.

| Step made plain | Values that leave 1e-12 | Largest | Where |
|---|---|---|---|
| moments from raw sums, not about the mean | 13,239 | other results | 7,656 are the stored moments, another convention; conversions then fail the check of their counts against centred sums, and `edge.large_offset` loses its variance |
| the additive difference from rounded means (plain §4.1) | 60 | 0.059 | `edge.large_offset` |
| the log ratio as a difference of logs | 44 | 0.12 | `edge.large_offset` |
| the near-flat interval formula (plain §4.1) | 12 | 4.1e-12 | `missing.reliability_floor`, `option.plan_level_and_side` |
| the exact test without its outward step; without its numerical margin; with corners only (conversion_exact §11) | 742; 752; 371 | 1.6e-6; 9.8e-9; 2e-4 | exact rows of any day |
| correctly rounded sums, exact Bernoulli variances, Fieller, clamps, conservative division, the quantile by the tail | 0 | 3.7e-13 | |
| the running total by exact sums (the other way round) | 0 | 6.7e-14 | about 5,200 values change a last digit |

- *Exact sums.* Whole windows and all moments are correctly rounded sums (plain §1.4), so row order does not matter.
- *The running total is the exception*: added day by day in plain floats, starting at +0.0 (`fm:1203-1209`). The last day of an as-of series can differ from the whole window in the last digit. Exact sums there change the last digit only.
- *Warehouse sums* are DuckDB's and not correctly rounded; with one thread they repeat, and agree with exact sums to 2e-14 relative here.
- *Whole-number days* are subtracted without wrapping (`fp:435-450`; `edge.day_index_extremes`).

## 12. Published procedures

None beyond plain §12 and conversion_exact §12. The delta-method interval of §4.1 for a log mean is the textbook one.

## 13. Result fields

Values rows (`DailyMetricValue`): `ds`, `ds_basis` (`calendar`, `cohort`), `metric`, `metric_type`, `group_id`, `dimension`, `dimension_value`, `source`, `analysis_population`, `value`, `lb`, `ub`, `level` and `alpha` (0.95 and 0.05 when there is an interval), `n`, `unavailable`, `interval_unavailable_reason`, `preferred_direction`.

Lift rows (`DailyLiftEstimate`) have the fields of plain §13 with these differences:

| Field | On a day |
|---|---|
| `ds`, `ds_basis` | the day; `cohort` only for §2.4 |
| `unavailable` | the reason of §3 or §6; the whole window uses `failure_code` |
| `failure_code`, `failure_context`, `sampling_reason_code` | only on filled, triggered and `late` rows (§6.2 to §6.4) |
| `n_control`, `n_treat` | floats in the frame; null where §6 says so |
| `discovery`, `family_size`, `family_q`, `family_threshold` | always null |
| `multiplicity_status` | `declared_plan` or `undeclared_plan`; the `uptake` series is always the latter |
| `estimand` | `itt`, `late`, `compliance` |
| `low_reliability`, `note` | §4.2, §4.4 |

Both frames carry the counts of the view's cells, `decision_scope_*`, and the snapshot fields of plain §13.

Moments of a panel source (`moments(metric, grain=)`): `ds`, `experiment_id`, `metric`, `group_id`, `n`, `ref_y`, `cy1`, `cy2`, the denominator's `ref_den`, `cden1`, `cden2`, `cden3`, `cyden`, and `successes`; one row per day and arm with a unit, in no fixed order. `readouts.daily` returns the daily ones for the metrics named (`dly:38-80`).

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/days.py`. File names and line counts below are the proposal's.*

`docs/development/core.md` makes days a core file, `days.py`, that hands `reading.py` moments keyed by date. This suits the feature: after §2 a day is a plain comparison. The words are `docs/api.md`'s: `date`, `exposed`, `trend="daily" | "cumulative"`, `days=`, `incr.retention(column, band=)`.

```
days.py   axis(day, exposed) -> Days          order, elapsed days, the last day
          inside(metric) -> (first, end)      [0, days), or the band
          edge(metric, table) -> day          last day with data of its columns
          kept(units, metric, edge) -> mask   mature units, and how many were not
          totals(...)                         one value per unit: no trend, `days=`, retention
          by_day(..., trend)                  (date, units, values), one day at a time
```

| Part | Holds | Lines (estimate) |
|---|---|---|
| `days.py` | axis and labels 90; bands, edge, maturity 50; daily, running and whole totals 100; refusals and notes 60 | 300 |
| in `plan.py`, `result.py` | arms present on the day, finding `monitoring`, order | 30 |
| **Total** | | **about 330** |

Anchored on the proof: the axis, the panel's checks, windows and the three reductions take about 600 lines in `days.py`, of which 220 are the warehouse, which belongs to the warehouse unit.

**Already in the contract files**: `Slice.date`, `Key.date`, `Reading.dates`, `values(metric, date)`; `Metric.days` and `Metric.band`; `Spec.trend`, and `segment_rule`, which corrects over segments for `cumulative` only, as today; `_needed` asks for `date`, `exposed` and `unit`; clusters with `date` or `days=` are refused; a retention metric is a conversion with a band.

**What they lack.**

- **Days that are not dates.** `date` is typed `datetime.date`. Today a number or `"d9"` works for windows and for the as-of lift. Either widen the type or refuse such a column under `trend=` and keep it for windows; I propose the second.
- **Uptake by day** needs its own cohort (§2.7): cells with `metric=None` and a date, over units no metric's moments hold. `Slice(None, arm, None, date)` can carry it only if `Moments` of the uptake column are kept for it.
- **How many units were not mature**, per metric and arm: `Note.details` can hold it, but the count should be a column, since it changes `n`.
- **The count of arms in a cell's level is by date**: `plan.py` must count cells per date (§4.3). A cell for an arm without units has the reason `no_units`, which is in `NEVER_MEMBER`, so this falls out if it groups by date.
- **`trend="cumulative"` keeps units whose window is open.** Today's `completion_policy` has no word on the API page. Leaving it out loses one listed behaviour; `docs/api.md` must say so.
- `Reading.notes` has no note "not for repeated looks": the finding `monitoring` replaces it.

**Where the pages are silent or wrong for this unit.** `docs/api.md` calls every row by day `monitoring`, no verdict; today a daily row of a declared primary has a role and a decision. "In a warehouse the window is the measure's" and "in a dataframe it is the metric's": two places for one word, to be checked for agreement. The daily retention of the warehouse (§2.4) is not on the page: a cohort is a segment by exposure day, `by="exposed_on"`, and needs no word.

**Rulings to ask for**: a listed day for every calendar day between the first and the last (defect 8); a completed window counts from its last day (16); no copied fields on empty days (17); one rule for arms in the level (20); one correction for both trends (21); a conversion is "ever" on every path (22); no day after a fact's last load (23); the level of values rows (14); counts always shown (13).

**Where today's lines go** (estimated): `_day_axis.py` 2,417, `_frame_panel.py` 715, the day parts of `_frame_moments.py` about 900 and of `breakout/estimates.py` about 2,300, `_native_day_source.py` 683, `readouts/_asof.py` 539, five small files 597. Reductions and checks, about 1,500, become the 300 above; two kernels for small and large panels become one, a day at a time; triggered rosters and artifacts go to the warehouse unit; the rest is request checks, row copying, signatures and refusal texts.

## 15. Today's known-truth checks (read, not run)

A truth is a number worked out apart from the code under test.

| Check | Truth | Where |
|---|---|---|
| value and 95% interval of two arms on two days | closed form, by hand | `tbd:261` |
| lifts on two days with different control means; two segments on one day; both together | the same estimator's inputs worked by hand | `tbd:812`, `tbd:917`, `tbd:968` |
| the running total freezes when a one-day window closes | literal means 10 and 14, with large purchases afterwards | `taa:364` |
| completed retention starts at the band's close | literal days | `taa:1262` |
| each segment freezes by itself, values and lifts | literal | `taa:1595`, `taa:1634` |
| daily values and lifts per arm and day | literal purchase amounts | `tad:286`, `tad:314` |
| the cohort series: its days, its end, censoring by the fact's own last load, on the local day | literal | `tad:559`, `tad:622`, `tad:719`, `tad:842`, `tad:1270` |
| units enter on their exposure day; an uptake window counts from exposure | literal moments | `tfp:352`, `tfp:735` |
| window edges on number, unsigned and fractional days, and next to 2^63 | literal | `tfp:803`, `tfp:837`, `tfp:866`, `tfp:1136` |
| `observation_end` bounds daily and unwindowed readings | literal | `tfp:1451` |
| a sparse panel equals the same panel with its zeros written out, in both kernels, any row order | the package on another input | `tfp:1529`, `tfp:1673`, `tfp:1800` |
| panel moments by day equal the warehouse's | the other route of the package | `tfp:253` |
| dense days, events before exposure, window length, censoring at the last day | literal counts | `tqb:611`, `tqb:625`, `tqb:637`, `tqb:1344`, `tqb:1399`, `tqb:1533` |
| `count_distinct` is of daily sums | literal | `tqb:903` |
| daily looks at a cohort with three-day windows after a trigger keep their error rate | simulation, for the sequential unit | `ttr:45`, `ttr:135` |

**No test simulates a day view**: no coverage, bias or false-positive check of a daily or as-of interval, of retention, or of the as-of note's claim. `dmt:510-518` quotes a simulation of unbounded retention that is not in the repository's tests.

## 16. Saved values that are rounding noise

| Field | Calls | Size |
|---|---|---|
| `abs_diff` of equal conversion rates on definitions and artifacts, where a panel gives 0.0 | `doc.day_boundary`, `path.definitions`, `path.moments`, `path.unit_day_artifact`, `warehouse.conversion`, `warehouse.horizon`, `warehouse.retention_bounded`: 22 values | up to 1.9e-17 |
| `cy1`, `cden1` of moment rows: what rounding left of a sum that is zero in exact arithmetic | 26 calls with moments: 1,765 values | up to 3.2e-14 |

A comparison must allow for these: the first within 4e-16 of the arm means, the second within 1e-12 of `n x |ref|`. The tiny values of `edge.large_offset` and `edge.near_overflow` are not noise: they repeat and agree to 1e-12.
