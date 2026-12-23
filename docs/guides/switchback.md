# Fixed-horizon switchback contrasts

Use a switchback when treatment changes over time within a store, city or
market. The question is additive: *how many more orders per store and
retained window?* The readout also reports the same effect as a percent of the control
level where the design supports it. The example below reads the assignment log, compares
three metrics and uses the orders pilot to size a future study.

## Supported contract

Declare one control arm and one or more treatment arms, equal-duration periods and a
fixed analysis horizon. Several treatment arms need an order that names each arm: a
fixed-count order with one treated-period count per arm
(`FixedCountOrder(treated_periods={...})`), or a per-window coin flip with one probability
per arm (`BernoulliWindowOrder(probability_treated={...})`; see
[Several arms in a coin flip](#several-arms-in-a-coin-flip)). Each treatment arm is compared
with control, and the allocation follows from the counts or probabilities. A coin flip with
several arms runs on the dataframe route, on unit or shared schedules; the warehouse route
refuses it before reading any rows. A several-arm design is analysed on the same terms as a
two-arm one; see [Check the schedule before launch](#check-the-schedule-before-launch).
Several-arm schedules can be drawn with
`draw_switchback_schedule`; it draws one uniformly selected arrangement per
independent cycle for fixed counts, or each window's arm for a coin flip, and redraws until
every control–treatment pair has support.
Several arms can be sized from a pilot on the dataframe route with
`switchback_required_blocks_or_units`, by stores or by duration; see
[Size several treatment arms](#size-several-treatment-arms).
A coin-flip pilot with several arms gives a `SwitchbackWindowBaseline` with a value per
treatment arm; name the arm with `arm=` when solving.
The warehouse route has no planning baseline yet.
Pass an eager pandas, Polars or PyArrow frame to `from_switchback_frame`, or keep the
data in the warehouse and [declare the switchback in definitions](#analyze-a-switchback-from-warehouse-definitions).
The randomization determines both the arm allocation and what counts as
an independent replicate.

### Several arms: schedule draw and refusal probability

For a fixed-count schedule, each independent cycle receives one uniform
arrangement of the declared arm counts. When the draws cannot yet represent
every position in every control–treatment comparison, `draw_switchback_schedule`
redraws the complete schedule, up to its attempt limit. A shared schedule has
one draw per block, regardless of how many units share that block. Add blocks
when redraws are frequent; do not count units sharing a block as additional
independent draws.

Estimate the chance of a schedule that lacks support before drawing it:

```python
from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
from increment.power import switchback_schedule_refusal_probability

assignment = SwitchbackAssignment(
    periods_per_cycle=6,
    sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
)
chance = switchback_schedule_refusal_probability(assignment, 48)
```

With `arm=None` (the default), the result is the design-level chance that at
least one control–treatment pair lacks support. Specify `arm="B"` to get the
chance for only the control–B pair. This pair-specific value can show whether
one allocation is driving the overall risk. A pair lacks support only at a
position where one of its two arms ran in some draw and the other never did; a
position where neither arm ran, because other arms always held it, is not a gap.

The design-level calculation is exact within its deterministic work limit. If it
exceeds that limit, the function raises a coded `power.switchback.n` refusal
whose context contains rigorous `lower` and `upper` probability bounds. The lower
bound comes from evaluated pair risks; the upper bound covers the design risk.
Use fewer positions or labels, or request a named arm to evaluate one pair. A
pair calculation that exceeds its own work limit also refuses with
`power.switchback.n`, without a probability bracket. A mapping with just one
treatment arm uses the exact two-arm calculation without the multi-arm work cap.

When cycles are independently drawn for each unit, pass `n` as the number of
units and set `cycles_per_unit` to the number of cycles per unit. For a shared
schedule, `n` is the number of independent blocks and `cycles_per_unit` stays
at its default of one. This estimates schedule support only; it does not
estimate the chance of a statistically significant result.


### Choose the order law

Choose the declaration that matches how the schedule was actually drawn.
CT means control then treatment; TC means treatment then control.

- **One period per arm:** `IndependentBernoulliOrder(probability_ct=p)`
  draws an order independently for each unit-cycle;
  `SharedScheduleOrder(probability_ct=p)` draws it once for the entire
  roster in each two-period block. The allocation is 50/50 in either case.
  Even `p=0.8` means an 80% chance of CT, **not** 80% exposure to treatment.
- **A fixed number of treated periods:** `FixedCountOrder` draws exactly
  `m` of `K` positions uniformly without replacement (`K >= 3`, `0 < m < K`).
  Set treatment allocation to `m/K`. Use `independence_unit="unit_cycle"`
  for a new draw per unit-cycle, or `"shared_block"` for a common draw
  across the roster. Don't use this for a deterministic rotation, a
  calendar restriction or a scheduler that favors particular positions.
- **One coin per window:** `BernoulliWindowOrder(probability_treated=p, independence_unit=...)`
  gives each window its own coin; see [Flip a coin for each window](#flip-a-coin-for-each-window).

With independent one-period-per-arm or fixed-count orders (`IndependentBernoulliOrder`,
or `FixedCountOrder` with `independence_unit="unit_cycle"`), inference averages each
unit's cycles and uses the variation between units. With a shared order
(`SharedScheduleOrder`, or `FixedCountOrder` with `"shared_block"`), it averages the
roster in each block and uses the variation between blocks. Adding stores to the same
blocks does not add independent draws. A per-window coin schedule uses the variation
between windows instead; see [Flip a coin for each window](#flip-a-coin-for-each-window).
None of these t intervals guarantees finite-sample coverage: in one paired four-unit
study design, the nominal 95% interval covered zero on only 302 of 512 null attempts.
See the [paired measurements](../reference/switchback-inference.md#coverage-with-few-units-or-blocks);
they are not a calibration of the fixed-count design below.

### Washout and carryover

Each period (a window, for a per-window coin-flip schedule) has
`washout_steps + observation_steps + burnout_steps` scheduled steps. Discard the
washout and then `carryover_order` extra steps; the retained count is
`observation_steps - carryover_order`. Burn-out steps (`burnout_steps`, default 0)
come last in each period: they are logged, and they lengthen the calendar period
and the draw-log period, but they are never retained.
Orders 0, 1 and 2 are supported
when enough steps remain. A mean sums the retained values in each period.
A conversion is one indicator: did **any** event occur in those steps?
Lengthen the windows or the washout when carryover outlasts the discarded steps.
In the several-arm calibration, a washout too short for half of a +10 effect (period SD 10)
moved that arm's estimate by up to 1.7 on fixed counts and 3.4 on coin flips, and arms with no
effect called a change up to 6.9% of the time at alpha 0.05. More stores do not remove this bias.

Use `burnout_steps` when an outcome starts in one step and finishes in a later
one. An order placed at 9:58 is counted in the step that contains 9:58; if its
delivery arrives at 10:20, after that step has ended, the delivery falls in a
later period whose arm can differ. Burn-out steps at the end of each period
absorb that tail: they are logged but never retained. Instant outcomes need
no burn-out.

!!! warning "Discard enough time for carryover to end"
    The assumption `no_residual_carryover_after_discarded_steps` must hold
    for the retained steps. Increment checks the logged schedule, not
    whether randomization happened or treatment carryover has vanished.
    Residual carryover can bias the estimate and invalidate the interval.

## Analyze an 80% treatment schedule

Two stores share a schedule. In each of 48 blocks the scheduler chooses
one of five positions uniformly for control; the other four get treatment.
Count orders per store during the retained step. Also ask whether adjusting
orders for forecast demand changes the estimate, and how the average
refund amount differs between arms.

### 1. Declare the design and the decisions

```python
from datetime import date

import polars as pl

from increment import (
    AnalysisPlan,
    Method,
    MetricSpec,
    Randomized,
    SwitchbackObservationSchedule,
    draw_switchback_schedule,
    from_switchback_frame,
    run,
)
from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
from increment.power import switchback_profile_plan
from increment.workflows import planning_baseline

stores = ("north", "south")
n_blocks = 48
assignment = SwitchbackAssignment(
    periods_per_cycle=5,
    sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
    window=SwitchbackWindow(washout_steps=1, observation_steps=1),
)
design = Randomized(control_group="control", allocation={"control": 0.2, "treatment": 0.8})
metrics = [
    MetricSpec(name="orders", preferred_direction="increase"),
    MetricSpec(
        name="adjusted_orders",
        value_column="orders",
        decision_method=Method.cuped(covariates="forecast"),
    ),
    MetricSpec(name="refund_per_return", type="ratio", numerator="refund", denominator="returns"),
]
alpha = 0.05
plan = AnalysisPlan(primary=[m.name for m in metrics], alternative="two-sided", alpha=alpha)
```

### 2. Keep the forecasts, assignments and responses separate

CUPED needs one numeric forecast of the retained-window total per
store, block and position. Here demand varies by store and position;
the forecast is fixed before anyone knows the assigned arm. The latest
`forecast_at` must be strictly earlier than the earliest `assigned_at`.
Neither washout outcomes nor a forecast copied from the outcome table
establish that timing.
If pandas stores Python dates as `object`, convert both clock columns with
`pd.to_datetime` first. An unreadable date is not evidence the forecast was late.
Increment compares the two clock columns you supply; it cannot verify
either timestamp against the scheduler.

```python
forecasts = pl.DataFrame(
    [
        {
            "store": store,
            "block": block,
            "position": pos,
            "forecast": 40 + 3 * i + 2 * pos,
            "forecast_at": date(2025, 1, 1),
            "assigned_at": date(2025, 1, 2),
        }
        for i, store in enumerate(stores)
        for block in range(n_blocks)
        for pos in range(5)
    ]
)

schedule = draw_switchback_schedule(
    assignment,
    design,
    units=stores,
    cycles=n_blocks,
    seed=29,
    unit="store",
    cycle="block",
    period="position",
    group="arm",
    backend="polars",
)
assignments = schedule.assignments
```

For this example, generate the response table separately. Only step 1
is retained. Every retained step was measured; in treatment, there were
no returns. Those are observed zeros, not missing data.

```python
keys = ["store", "block", "position"]
records = []
for row in assignments.join(forecasts, on=keys).iter_rows(named=True):
    treated = row["arm"] == "treatment"
    noise = (row["block"] + 2 * row["position"]) % 7 - 3
    returns = int(not treated)
    records.append(
        {
            **{key: row[key] for key in keys},
            "step": 1,
            "orders": row["forecast"] + noise + 2 * treated,
            "returns": returns,
            "refund": 12 * returns,
        }
    )
observations = pl.DataFrame(records)
```

### 3. Read the three decisions and keep the orders pilot

`unit`, `cycle`, `period` and `group` default to the column names the schedule was
drawn with, so the call names only `step`, which the schedule does not have.

```python
import json

experiment, reader = from_switchback_frame(
    observations,
    step="step",
    metrics=metrics,
    identification=design,
    assignment=assignment,
    plan=plan,
    schedule=schedule,
    pre_assignment_forecasts=forecasts,
)
with reader:
    results = run(experiment, reader).readout().to_frame(backend="polars")
    pilot = planning_baseline(experiment, reader, "orders")

rows = {row["metric"]: row for row in results.to_dicts()}
assert rows["orders"]["sampling_available"] and rows["orders"]["dof"] == n_blocks - 1
assert (
    rows["adjusted_orders"]["sampling_available"] and rows["adjusted_orders"]["dof"] == n_blocks - 2
)
refund = rows["refund_per_return"]
assert refund["estimate"] is None and not refund["sampling_available"]
reason = json.loads(refund["failure_context"])
assert (reason["reason"], reason["arm"]) == ("zero_denominator", "treatment")
print(results.select("metric", "estimate", "standard_error", "dof"))
```

Read the orders row in **orders per store per retained window**. CUPED
compares outcome contrasts at zero forecast contrast, refitting when each
block is left out; it does not treat the forecast adjustment as known.
Average refund per return is undefined in treatment: no point, interval
or decision. The orders rows still use the full roster. A weak but
nonzero denominator can instead give a descriptive point without a test.

If one store has a blank demand forecast for a scheduled period,
`adjusted_orders` has no estimate and reports `missing_forecast`. `orders`
still uses every scheduled period and the same share of alpha. If instead
all blocks show exactly +2 orders, the ordinary row keeps that +2 estimate
but reports `zero_standard_error`: the significance test **did not run**.
That is different from a completed test whose interval includes zero.

For a fixed-count schedule, a reported t-test is approximate: even with
random assignment it can call a change more often than the chosen alpha.
The [48-block example](../reference/switchback-inference.md#unadjusted-means-and-conversions)
shows when that happens. More transactions per block do not fix it.
The interval gets wider with fewer stores or blocks, but that does not make the approximation exact.
Be careful with a very skewed metric, such as revenue, when arms get unequal time. In one quick
check with very skewed data, a 3:1 split of time called a change 5.8% to 6.5% of the time at an
alpha of 5%, with 14 to 112 blocks; an equal split stayed under 5%. That check is not part of the
several-arm calibration. For such a metric, give each arm equal time.

The reader keeps the pilot values measured at construction. Editing the
original dataframe later doesn't change planning or the readout; build
a new reader to use corrected measurements.

### Read the effect as a percent of control

Each contrast row also reports `lift`, the effect as a fraction of the control level:
`0.12` means 12% above control. `mean_control` is the control level it divides by, and
`lift_lb` and `lift_ub` are its bounds when the data give them. The additive effect, its
interval and its decision do not change.

A one-sided test still shows both percent bounds, at coverage 1 − 2α, because the percent interval is central. Paired and fixed-count additive intervals are also central at 1 − 2α under a one-sided test. Window, ratio and CUPED additive intervals stay open on one side.

Percent lift is reported for unadjusted means and conversions, on both the dataframe and
warehouse routes, for paired, fixed-count and per-window designs. Ratio metrics and
CUPED-adjusted rows report no percent lift yet, on any design. With several treatment arms each pair is compared with control, and its percent is computed with that pair's own control mean. A pair's percent lift is shown wherever its own interval can be computed, as with two arms. On the
dataframe route a declared variance envelope gives a row with no percent lift; the warehouse
route refuses a declared variance envelope when the design loads. A margin stated as a percent
of control is refused when the design is declared. On a row without percent lift `lift` is
empty and `relative_unavailable_reason` names the cause.

When `lift` is empty or has no bounds, read `relative_unavailable_reason`:

- `zero_denominator`: the control level is exactly zero, so a percent has no meaning.
- `nonpositive_arm_mean`: the control level is negative on a metric that can go negative.
- `zero_variance`: the control level shows no spread across stores or blocks (windows for a window design), while the effect does. Few replicates can show no spread by chance, so the point is kept and the bounds are withheld.
- `zero_standard_error` and the other additive reasons: the additive effect has no test, so the percent has no test either.
- `zero_relative_variance`, `joint_covariance_indefinite` or `joint_covariance_unrepresentable`: the effect and the control level have no usable joint spread for the percent, so the bounds are withheld. The point is kept.
- `relative_unrepresentable`: the percent point or its bounds cannot be represented, or the bounds describe no set. The row then has no point.
- `unsupported_construction`: this metric or design has no percent lift yet.
- `control_level_unrecorded`: the result has no usable control level. None was recorded, or the recorded level is not a finite number.
- `not_recorded`: the result was saved before percent lift existed. Run it again.

A row can show a point with no bounds and no reason. That happens when the control level
cannot be told apart from zero, so the data cannot rule out a control level small enough
to make the percent unbounded. The point is still the best estimate. The missing bounds
are not zero.

The calibration protocol, `calibration/protocols/switchback_percent_lift.md`, is accepted:
all 256 judged cells pass, and the weakest has relative coverage 0.9458. The table,
`calibration/protocols/switchback_percent_lift_table.md`, shows how often a row has a point
without bounds. With few stores and a noisy control level, that is common. Cells at 80%
order probability are published but not judged. For continuous outcomes with a fixed additive
effect, each unit-cycle drawn independently at 80% order probability, the planned 95% percent
interval covered the true value in 89–94% of runs. With conversions near 5%, bounds appeared
in under 1% to about 10% of runs with 4 replicates (stores or blocks), and in about 1% to 42%
with 6.

### Draw the schedule

`draw_switchback_schedule` draws the assignment log from the declared
assignment and identification, so the randomization is not hand-written.
Its result carries the seed, the attempt count and the procedure name. Pass
it as `schedule=` and `from_switchback_frame` takes the assignment and
identification from it: the frame call needs neither. On the dataframe route,
a declaration that disagrees with the drawn log is refused. The warehouse route
cannot detect a mismatch; see [the warehouse section](#or-declare-the-calendar-and-skip-the-view).

```python
print(schedule.seed, schedule.draw_attempts, schedule.procedure)
print(schedule.assignments.columns)
```

<!-- output -->
```text
29 1 increment.switchback.schedule.v1
['store', 'block', 'position', 'arm', 'draw_seed', 'draw_procedure']
```

The log gains `draw_seed` and `draw_procedure` columns. The procedure is
versioned: a design with one treatment arm is drawn by
`increment.switchback.schedule.v1`, a per-window coin flip with several treatment
arms by `increment.switchback.multi_arm_window.v1`, and any other design with several
treatment arms by `increment.switchback.multi_arm_schedule.v1`. The same seed gives the same log
in every later release of a procedure, and a different procedure gets a new
name. The draw is not an assignment service. It does not randomize live
traffic or certify that production used this log.

### Check the schedule before launch

A several-arm design is accepted on the same terms as a two-arm one: any schedule, number
of treatment arms, number of primary metrics, plan alpha, size and metric kind. Each
control–treatment pair is analysed as its own two-arm design on the periods where only those
two arms run. A pair, or one metric, is refused or reported unavailable only when its data
cannot answer, with the same codes as a two-arm design: too few stores, blocks or windows, no
window for the pair, a zero standard error, a weak ratio denominator, or too few windows to
adjust by a forecast. The other pairs and metrics are still analysed.

The [several-arm calibration](https://github.com/kylejcaron/increment/blob/main/calibration/protocols/switchback_multiple_arms.md) found no clear excess of false positives on
any design it simulated, with two to four treatment arms and at least 14 cycles, when no
carryover reaches the measured periods (see [Washout and carryover](#washout-and-carryover) for
what happens when it does). It covers totals, ratios, CUPED and percent lift on fixed-count
schedules, drawn per store or shared by all stores, and totals only on per-window coin flips.
Ratios and CUPED on a coin flip with several arms have no simulation of their own yet. They and
other designs rest on the same large-sample argument as two-arm ones.
When a comparison has fewer than 14 independent repeats (blocks on a shared schedule,
store-cycles on a unit schedule, windows on a coin flip), each of its rows says so in
the message of one of its `advisories` (the `advisories` column of `readout().to_frame()`), and the run's printout
says it once, naming the comparison: "This comparison rests on fewer
than 14 independent repeats, so a few unusual periods can sway it. Read results near the decision
line with care."

To check the chance
that one control–treatment pair lacks support before launch, pass `arm=` to
`switchback_schedule_refusal_probability`; see
[Several arms: schedule draw and refusal probability](#several-arms-schedule-draw-and-refusal-probability).

Each control–treatment pair needs both of its arms, across the independent
draws, at every position where either of them runs. A position where neither
arm of the pair runs is not a gap for that pair. Every position holds some arm
in each draw, so a schedule where every pair has support has every arm at every
position. For a shared schedule those draws are blocks, not stores. Before drawing,
check the chance of a refusal under the declared order:

```python
from increment.power import switchback_schedule_refusal_probability

print("Blocks  Refusal probability")
for blocks in (12, 24, 36, 48):
    chance = switchback_schedule_refusal_probability(assignment, blocks)
    print(f"{blocks:6d}  {chance:.9f}")
```

<!-- output -->
```text
Blocks  Refusal probability
    12  0.321997312
    24  0.023564451
    36  0.001622490
    48  0.000111504
```

After drawing, validate the actual assignment log **before collecting
responses**. The loader accepts an empty response table with declared
column types; no outcome values are needed. Here the drawn log passes,
but a log that always gives position zero to control does not:

```python
from increment.errors import InvalidRequestError

empty_responses = pl.DataFrame(
    schema={
        "store": pl.String,
        "block": pl.Int64,
        "position": pl.Int64,
        "step": pl.Int64,
        "orders": pl.Int64,
    }
)


def check_schedule(candidate):
    return from_switchback_frame(
        empty_responses,
        unit="store",
        cycle="block",
        period="position",
        step="step",
        group="arm",
        metrics=[metrics[0]],
        identification=design,
        assignment=assignment,
        schedule=candidate,
    )


_, checked_reader = check_schedule(schedule)
with checked_reader:
    print("Schedule accepted; no outcomes supplied.")

unsupported_assignments = assignments.with_columns(
    pl.when(pl.col("position") == 0)
    .then(pl.lit("control"))
    .otherwise(pl.lit("treatment"))
    .alias("arm")
)
unsupported_schedule = SwitchbackObservationSchedule(
    assignments=unsupported_assignments, units=stores, cycles=n_blocks
)
try:
    check_schedule(unsupported_schedule)
except InvalidRequestError as exc:
    print(exc.code)
```

<!-- output -->
```text
Schedule accepted; no outcomes supplied.
source.frame.switchback.schedule
```

More blocks are the primary remedy. The draw already redraws up to 100
attempts; `schedule.draw_attempts` records how many it used, and only a
draw that passes this check is analysed. A rule fixed before drawing that
redraws only when this check fails yields the same set of analysable
schedules; redrawing for any other reason does not. Passing this check says
nothing about carryover, missing responses or the eventual test's precision.

### Analyze timestamped events

An event feed needs no step column. Declare the calendar on the assignment
and pass `timestamp=` instead of `step=`. Step *k* covers the elapsed time
from `start + k * step` up to the next step; the start is inclusive, so an
order at exactly 10:00 belongs to the step that starts at 10:00.

```python
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from increment import (
    AnalysisPlan,
    MetricSpec,
    Randomized,
    draw_switchback_schedule,
    from_switchback_frame,
    run,
)
from increment.estimators import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)

pacific = ZoneInfo("America/Los_Angeles")
calendar_assignment = SwitchbackAssignment(
    periods_per_cycle=2,
    sequence=IndependentBernoulliOrder(probability_ct=0.5),
    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    calendar=SwitchbackCalendar(
        start=datetime(2026, 3, 2, 10, 0, tzinfo=pacific), step=timedelta(days=1)
    ),
)
calendar_design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
calendar_schedule = draw_switchback_schedule(
    calendar_assignment,
    calendar_design,
    units=("north", "south"),
    cycles=4,
    seed=7,
    unit="store",
    cycle="cycle",
    period="period",
    group="arm",
    backend="polars",
)
events = pl.DataFrame(
    [
        {
            "store": row["store"],
            "ordered_at": row["period_start"] + timedelta(hours=hour),
            "order_count": 3 if row["arm"] == "treatment" else 1,
        }
        for row in calendar_schedule.assignments.iter_rows(named=True)
        for hour in (1, 13, 23)
    ]
)
calendar_metrics = [
    MetricSpec(name="orders", preferred_direction="increase", value_column="order_count")
]
calendar_plan = AnalysisPlan(primary=["orders"], alternative="two-sided", alpha=0.05)
experiment, reader = from_switchback_frame(
    events,
    unit="store",
    cycle="cycle",
    period="period",
    timestamp="ordered_at",
    group="arm",
    metrics=calendar_metrics,
    plan=calendar_plan,
    schedule=calendar_schedule,
)
with reader:
    readout = run(experiment, reader).readout().to_frame(backend="polars")
print(readout.select("metric", "estimate", "dof").to_dicts())
```

Each treated period totals 9 orders and each control period 3, so the estimate
is a difference of 6.0 orders per period. The two stores are the independent
units, which leaves 1 degree of freedom.

<!-- output -->
```text
[{'metric': 'orders', 'estimate': 6.0, 'dof': 1.0}]
```

Rules that matter when reading event tables:

- Events in one step combine. A mean or total uses the sum of the values. A
  conversion is true when any value in the step is nonzero; the values are
  not checked to be 0 or 1. A null value makes that step unknown, not zero.
- Integer `step` columns keep their earlier rules: duplicate rows for one
  unit, cycle, period and step are refused, and conversions must be 0 or 1.
- To count orders, add a constant value column first, for example
  `orders.with_columns(orders=pl.lit(1))`.
- Timestamps are elapsed time. Across the clock change on 2026-03-08 a
  24-hour step can span 23 or 25 wall-clock hours. Here the calendar starts
  at local midnight on 2026-03-07, and `2026-03-09T00:30-07:00` is in step 1:

```python
from datetime import UTC, datetime, timedelta

start = datetime(2026, 3, 7, 0, 0, tzinfo=pacific)
event_time = datetime(2026, 3, 9, 0, 30, tzinfo=pacific)
print((event_time.astimezone(UTC) - start.astimezone(UTC)) // timedelta(hours=24))
```

<!-- output -->
```text
1
```

- Naive timestamps are read as UTC. A calendar `start` without a zone is
  refused with `definition.assignment.calendar` reason `naive_start`.
- A null timestamp refuses with `source.frame.switchback.calendar`, reason
  `null_timestamp`; a column that is not a timestamp refuses with `not_a_timestamp`.
- Events before the calendar start or at or after its end are not an error.
  They are counted in `assignment_diagnostic`, as `events_before_start` and
  `events_after_end`. If no event falls inside the horizon, the call refuses
  with `no_events_in_horizon`. An empty table still goes through the schedule
  check.
- A ratio metric needs a denominator in every retained step.
- The frame route works in memory. Plan for about 10 million event rows; for
  more, aggregate in the warehouse route instead.

### 4. Size a future study with the same randomization

Give the planner the pilot, the effect you want to detect and the future study's plan
and metrics. One call returns the size:

```python
from increment.power import (
    switchback_minimum_detectable_effect,
    switchback_required_blocks_or_units,
)

needed = switchback_required_blocks_or_units(6.0, pilot, plan, metrics=metrics)
print(needed)
```

<!-- output -->
```text
SwitchbackPowerResult(
  answer: 15 blocks
  power: 83% (82% to 84% allowing for simulation error)
  assumes: future blocks look like the pilot's blocks
)
```

Both stores share one schedule here, so the answer counts blocks. `needed.n` is the
number of blocks; `needed.power` is the chance the test finds +6 orders per store per
retained window at that size, with `power_lower` and `power_upper` around it.
`attained` means even `power_lower` reaches the target, 80% unless you pass
`target_power=`.

The planner runs the test the analysis will run. Orders is one of three primary
metrics, so it is tested two-sided at the plan's alpha split across the three. Each
simulated study resamples whole blocks from the pilot (both stores together), takes
out the effect the pilot measured, redraws the 4-of-5 positions and adds the effect
you asked about. Every simulated study counts, including schedules that leave a
position without control: power is **rejections / attempts**. The bounds describe
simulation error only. They say nothing about how well the pilot represents the
future, or about the real test's false-positive rate.

The answer is accurate to about ten percent. A quick pass narrows the size to a
range whose top is within ten percent of its bottom (or one block above it), and
`bracket` holds that range. The planner then simulates up to three sizes from the
top of that range to about fifteen percent above it, and reports the smallest that
clearly reaches the target. If no size up to the search's limit reaches it, the
status is `ceiling_reached`, and `limit` and `route` say where the search stopped.
That limit bounds the search only: a larger design is not refused.

To ask the question the other way round, give the size and get the smallest effect
it detects:

```python
detectable = switchback_minimum_detectable_effect(48, pilot, plan, metrics=metrics)
print(f"{detectable.mde_abs:.2f} more orders per store per retained window ({detectable.status})")
```

<!-- output -->
```text
2.17 more orders per store per retained window (attained)
```

Sizing a fixed-count mean needs a completed pilot, untreated history drawn under
the same law, or hand-built profiles; a first study without one of these relies
on the schedule check alone.

A pilot-fitted `SwitchbackBaseline` fills `mean_control` and `sd_control` when the pilot's control
level is positive and there are at least two replicates. The planner then returns `mde_relative`,
the minimum detectable total effect over the control level, not measured from the null, as a fraction, and
`relative_bounds_probability`, the chance that the percent-lift interval will have bounds. The
trajectory baseline from `planning_baseline` above has neither field, so its answers leave
`mde_relative` empty.

The example below fits such a baseline from a two-unit pilot, each unit observed in two cycles,
with an independent order drawn with `probability_ct=0.8`. Two units are too few for a real
study; the example shows the fields, not a precise spread.

```python
from increment.estimators import IndependentBernoulliOrder
from increment.power import switchback_minimum_detectable_effect

cells = {
    ("a", 0): ("CT", (10, 13)),
    ("a", 1): ("TC", (14, 11)),
    ("b", 0): ("CT", (8, 9)),
    ("b", 1): ("CT", (12, 12)),
}
pilot_rows = [
    {
        "unit": unit,
        "cycle": cycle,
        "period": period,
        "step": 0,
        "group": "treatment" if arm == "T" else "control",
        "orders": float(value),
    }
    for (unit, cycle), (arms, values) in cells.items()
    for period, (arm, value) in enumerate(zip(arms, values, strict=True))
]
pilot_experiment, pilot_reader = from_switchback_frame(
    pl.DataFrame(pilot_rows),
    unit="unit",
    cycle="cycle",
    period="period",
    step="step",
    group="group",
    metrics={"orders": "mean"},
    identification=Randomized(
        control_group="control", allocation={"control": 0.5, "treatment": 0.5}
    ),
    assignment=SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.8),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    ),
)
baseline = planning_baseline(pilot_experiment, pilot_reader, "orders")
sized = switchback_minimum_detectable_effect(
    12, baseline, AnalysisPlan(primary=["orders"]), target_power=0.8
)
print(
    f"{sized.mde_relative:.3f} of control; "
    f"relative bounds probability {sized.relative_bounds_probability:.3f}"
)
```

<!-- output -->
```text
0.269 of control; relative bounds probability 0.998
```

For the same 4-of-5 design, suppose treatment does nothing and one slot
is always busier than the others. Even with 48 blocks, the nominal 5% test
can call a difference on 7.14% of assignments. See the [calendar and exact
count](../reference/switchback-inference.md#unadjusted-means-and-conversions).
More transactions in each block don't create more independent draws.

Untreated history under the same law can size a test without a treated pilot;
see [Size a test from untreated history](#size-a-test-from-untreated-history).

#### Size by stores or duration

When each store draws its own order in every block (`independence_unit="unit_cycle"`),
you can choose both how many stores to run and how long. The pilot below has three
arms: control `A` and new fees `B` and `C`, each in two of six hourly positions per
block, on four stores for 14 blocks.

```python
import polars as pl

from increment import AnalysisPlan, MetricSpec, Randomized, from_switchback_frame
from increment.estimators import (
    FixedCountOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.power import (
    switchback_minimum_detectable_effect,
    switchback_required_blocks_or_units,
    switchback_schedule_refusal_probability,
)
from increment.workflows import planning_baseline

SEVERAL_ARMS = ("A", "A", "B", "B", "C", "C")
SEVERAL_EFFECT = {"A": 0.0, "B": 2.0, "C": 4.0}
several_rows = []
for store in range(4):
    for block in range(14):
        for position in range(6):
            arm = SEVERAL_ARMS[(position + block + store) % 6]
            for step in range(2):
                several_rows.append(
                    {
                        "store": f"store_{store}",
                        "block": block,
                        "position": position,
                        "step": step,
                        "arm": arm,
                        "orders": 10.0 + position + block + store + SEVERAL_EFFECT[arm] + step,
                    }
                )
several_observations = pl.DataFrame(several_rows)

several_assignment = SwitchbackAssignment(
    periods_per_cycle=6,
    sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
    window=SwitchbackWindow(washout_steps=1, observation_steps=1),
)
several_plan = AnalysisPlan(primary=["orders"], alpha=0.05)
several_experiment, several_reader = from_switchback_frame(
    several_observations,
    unit="store",
    cycle="block",
    period="position",
    step="step",
    group="arm",
    metrics=[MetricSpec(name="orders")],
    identification=Randomized(control_group="A"),
    assignment=several_assignment,
    plan=several_plan,
)
several_pilot = planning_baseline(several_experiment, several_reader, "orders")
```

Fix one side of the design and the planner answers the other:

| You fix | Call | The answer counts |
|---|---|---|
| Nothing | `switchback_required_blocks_or_units(delta, pilot, plan)` | stores, each running the pilot's blocks |
| The stores | `..., units=8` | blocks per store |
| The blocks per store | `..., cycles=28` | stores |
| The stores (and, optionally, blocks per store) | `switchback_minimum_detectable_effect(8, pilot, plan, cycles=28)` | the smallest effect |

```python
by_stores = switchback_required_blocks_or_units(0.5, several_pilot, several_plan)
print(by_stores)
with_eight_stores = switchback_required_blocks_or_units(0.5, several_pilot, several_plan, units=8)
with_28_blocks = switchback_required_blocks_or_units(0.5, several_pilot, several_plan, cycles=28)
print("Blocks per store with 8 stores:", with_eight_stores.n, with_eight_stores.status)
print("Stores with 28 blocks each:", with_28_blocks.n, with_28_blocks.status)
smallest = switchback_minimum_detectable_effect(8, several_pilot, several_plan, cycles=28)
print(f"Smallest effect with 8 stores and 28 blocks: {smallest.mde_abs:.2f}")
```

<!-- output -->
```text
SwitchbackPowerResult(
  answer: 14 units, each running 14 cycles
  power: 86% (85% to 88% allowing for simulation error), for the hardest arm to detect
  assumes: future units look like the pilot's units
)
Blocks per store with 8 stores: 28 attained
Stores with 28 blocks each: 8 attained
Smallest effect with 8 stores and 28 blocks: 0.51
```

The answer's `size_axis` says what `n` counts: `units` (stores), `cycles` (blocks per
store) or `blocks` (a shared schedule). The planner reads "units" and "cycles" from
the pilot: here a unit is a store and a cycle is a block.

A study longer than the pilot is built from the pilot's own blocks. Each simulated
store reuses whole blocks from that store's pilot, picked at random. This treats the
blocks within a store as interchangeable: a trend, a weekly pattern or a slow drift
across blocks is not carried into the longer study. The answer says so in
`assumption`, which reads `resampled_cycles`. If demand moves over weeks, run a pilot
long enough to show it. A shorter study is drawn the same way.

Giving both `units=` and `cycles=` refuses with `power.switchback.size`; so does
either one on a shared schedule, which is always sized in blocks. The search stops at
1,000 stores, at eight times the pilot's blocks, or where one simulated study would
hold more than 262,144 retained windows, whichever comes first.

#### Size several treatment arms

Each treatment arm is compared with control. With no `arm=`, the answer is the size at
which every arm reaches the target, so the hardest arm decides, and `power` is the
lowest across the arms. Name one arm with `arm="B"`. Give `delta` as one effect for
every arm or as one effect per arm.

```python
per_arm = switchback_required_blocks_or_units({"B": 0.5, "C": 1.0}, several_pilot, several_plan)
only_c = switchback_required_blocks_or_units(1.0, several_pilot, several_plan, arm="C")
print("Stores for +0.5 on B and +1 on C:", per_arm.n)
print("Stores for +1 on C alone:", only_c.n)
print("Level each arm is tested at:", per_arm.procedure.alpha)
for n in (4, 8, 16):
    for arm in ("B", "C"):
        refusal = switchback_schedule_refusal_probability(
            several_assignment,
            n,
            cycles_per_unit=several_pilot.cycles_per_unit,
            arm=arm,
        )
        print("Refusal at", n, "stores, arm", arm, f"{refusal:.1e}")
```

<!-- output -->
```text
Stores for +0.5 on B and +1 on C: 14
Stores for +1 on C alone: 6
Level each arm is tested at: 0.025
Refusal at 4 stores, arm B 1.7e-09
Refusal at 4 stores, arm C 1.7e-09
Refusal at 8 stores, arm B 2.3e-19
Refusal at 8 stores, arm C 2.3e-19
Refusal at 16 stores, arm B 4.3e-39
Refusal at 16 stores, arm C 4.3e-39
```

The plan's alpha is divided across the primary metrics and then across the treatment
arms once; `procedure.alpha` is the level each arm is tested at. The search starts at the
smallest size the analysis can run, two stores, cycles or blocks.

Each pair's schedule draw has a refusal probability: the chance that the control–arm pair has no support at that size. Sizes here are stores, and each store contributes `cycles_per_unit` blocks, so pass `cycles_per_unit=several_pilot.cycles_per_unit` to read the probability at the store grain. `switchback_schedule_refusal_probability(assignment, n, cycles_per_unit=..., arm="B")` gives one pair, and `arm=None` gives the chance that some pair refuses. In the example the chance is 1.7e-09 for each pair at four stores and 4.3e-39 at sixteen.

The paired-mean `SwitchbackBaseline` stays two-arm: it refuses every fixed-count schedule, and a trajectory pilot from `planning_baseline` is the route forward. The warehouse planning baseline refuses several arms, so build the pilot with `from_switchback_frame`.

#### Draw a power curve

To see power across several sizes and effects at once, simulate a grid with
`switchback_profile_plan`. It is slower than one search and answers only at the sizes
you list. `cycles=` gives every store that many blocks, built from its pilot blocks as
above; `to_frame()` returns one row per arm, stores, blocks and effect.

```python
curve = switchback_profile_plan(
    several_pilot,
    several_plan,
    sizes=(4, 8, 16),
    effects=(0.25, 0.5),
    cycles=28,
    repetitions=512,
    seed=7,
).to_frame(backend="polars")
print(curve.columns)
for row in curve.filter(pl.col("arm") == "B").iter_rows(named=True):
    print(row["units"], row["cycles"], row["effect"], round(row["power"], 3), row["status"])
```

<!-- output -->
```text
['arm', 'units', 'cycles', 'effect', 'power', 'power_lower', 'power_upper', 'status']
4 28 0.25 0.096 not_attained
4 28 0.5 0.33 not_attained
8 28 0.25 0.279 not_attained
8 28 0.5 0.855 attained
16 28 0.25 0.629 not_attained
16 28 0.5 0.998 attained
```

Read a grid point as you read an answer: power is rejections over attempts, and
`attained` means the lower bound reaches the target. `undecided` means simulation error
leaves it unresolved; it is not a recommendation to take a larger point. The bounds are
simultaneous across the whole grid, so the more points you ask for, the wider each one.
`grid_size(delta)` returns the first listed size every arm attains and `grid_mde(n)` the
first listed effect; neither says what happens between grid points. `grid_points(arm)`
lists one arm's points as objects.

Each schedule draw is redrawn across all treatment arms until every control–arm pair has support, up to 100 attempts. The whole schedule is redrawn each time; a design with no supported draw counts as a failure and stays in the power denominator. Caps count arms: a grid holds at most 4,096 cells (sizes × effects × arms), and windows are counted per arm against a cap of 262,144. A refusal carries `cap` and `requested`.

### Size a test from untreated history

Draw the history under the same law and window as the planned test, placed on a
30-minute calendar. Each cycle spans 5 hours (five periods of two 30-minute
steps), so 28 cycles cover 140 hours. The history is untreated, so every arm
difference in it is noise: the
baseline measures the variance a real test would see, not an effect. The
fitted reference is the drawn labels' chance contrast; the planner removes it
as it does for any pilot.

```python
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from increment.estimators import SwitchbackCalendar

history_assignment = SwitchbackAssignment(
    periods_per_cycle=5,
    sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
    window=SwitchbackWindow(washout_steps=1, observation_steps=1),
    calendar=SwitchbackCalendar(
        start=datetime(2026, 1, 5, 8, 0, tzinfo=ZoneInfo("America/Los_Angeles")),
        step=timedelta(minutes=30),
    ),
)
history_schedule = draw_switchback_schedule(
    history_assignment,
    design,
    units=stores,
    cycles=28,
    seed=31,
    unit="store",
    cycle="block",
    period="position",
    group="arm",
    backend="polars",
)
# One event per drawn row, 40 minutes into its period: the retained step.
history = history_schedule.assignments.select(
    "store",
    "block",
    "position",
    "arm",
    ordered_at=pl.col("period_start") + pl.duration(minutes=40),
    orders=40 + pl.col("block") % 7 + 2 * pl.col("position") % 3,
)
history_experiment, history_reader = from_switchback_frame(
    history,
    unit="store",
    cycle="block",
    period="position",
    timestamp="ordered_at",
    group="arm",
    metrics=[m for m in metrics if m.name == "orders"],
    plan=AnalysisPlan(primary="orders", alternative="two-sided", alpha=alpha),
    schedule=history_schedule,
)
with history_reader:
    history_pilot = planning_baseline(history_experiment, history_reader, "orders")
history_needed = switchback_required_blocks_or_units(6.0, history_pilot, plan, metrics=metrics)
print("Blocks for +6 orders:", history_needed.n, history_needed.status)
```

Read the answer as in section 4: power is rejections over attempts, and the
bounds describe simulation error only.

## Flip a coin for each window

`BernoulliWindowOrder(probability_treated=p, independence_unit=...)` gives each window
its own coin. The window is the randomized unit.

- `independence_unit="unit_cycle"`: one coin per store and window.
- `independence_unit="shared_block"`: one coin per window for the whole roster, so
  every store in that window gets the same arm.

The estimate is an average effect **per store per window** over the kept units below.
With one coin for the roster, each window's roster values are averaged first, so
adding stores to the same schedule does not add independent draws.

!!! warning "Units with one arm short are left out"
    A unit with fewer than two windows in an arm is dropped from the estimate. The
    count, `excluded_units`, covers the whole schedule, not each metric, and the
    readout warns with `readouts.switchback.excluded_units`. The estimate then describes
    only the kept units. A shared-roster schedule with fewer than two windows in an arm,
    or with no kept unit, refuses.

To size a coin-flip test before running it, read [plan from history first](#plan-from-history-first). It builds the window baseline from untreated history with `SwitchbackWindowBaseline.from_control_windows`.

A forecast-adjusted metric fits one forecast slope per arm, shared across stores. A store
needs no more than the two windows per arm above. The exception is an estimate with a single
series, which is one coin for the whole roster or only one kept store: it needs three windows
per arm, and otherwise the metric is unavailable (`insufficient_replicates`). See
[how forecast adjustment is computed](../reference/switchback-inference.md#per-window-forecast-adjustment).

The readout warns with `readouts.switchback.few_minority_windows` when the smaller arm has
fewer than 40 windows. The [measured interval coverage](../reference/switchback-inference.md#per-window-interval-coverage)
shows how the intervals hold up at each size.

A per-window row reports `lift` as the percent of the control mean, or of the control rate
for conversions, over the kept units. It is the ratio of the weighted effect to the weighted
control level, so it describes the kept windows as a whole, not the average of per-store
percents. Its bounds come from the joint uncertainty of the effect and the control level.
When the control level is too imprecise to rule out zero, the bounds are missing; the point is
kept. Window ratio and forecast-adjusted rows report no percent lift yet; their additive
effect and interval are unchanged.

```python
import random

import polars as pl

from increment import AnalysisPlan, MetricSpec, Randomized, from_switchback_frame, run
from increment.estimators import BernoulliWindowOrder, SwitchbackAssignment, SwitchbackWindow

assignment = SwitchbackAssignment(
    sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
)
# Ten stores by ten windows; each store-window carries its own coin.
rng = random.Random(2)
window_rows = pl.DataFrame(
    [
        {
            "store": store,
            "window": window,
            "arm": "treatment" if rng.random() < 0.5 else "control",
            "orders": round(10 + 4 * rng.random(), 2),
        }
        for store in "abcdefghij"
        for window in range(10)
    ]
)
experiment, reader = from_switchback_frame(
    window_rows,  # one row per store and window
    unit="store",
    cycle="window",  # names the column that identifies each window
    group="arm",
    metrics=[MetricSpec(name="orders", preferred_direction="increase")],
    identification=Randomized(control_group="control"),
    assignment=assignment,
    plan=AnalysisPlan(primary="orders"),
)
result = run(experiment, reader)
```

- `allocation` may be left out. It is then `{control: 1 - p, treatment: p}`, which requires
  exactly one non-control arm.
- Leave out `period` and `step`. Each window is one step, so no period column is needed.
  Pass `step` when a window has a washout, burn-out or more than one step; otherwise the frame refuses,
  naming `step`.

In a warehouse declaration, write the same design with `period: null` and `step: null` in
`columns`. An omitted column still means a column with that name.

If no unit has enough windows in each arm, `run` refuses with
`source.frame.switchback.schedule` and reason `insufficient_windows_per_arm`. On a warehouse
schedule `health_check` still returns its report: the `assigned_allocation` check is
unavailable, with the same code and the window counts of up to 20 units. A dataframe refuses
earlier, in `from_switchback_frame`.

### Several arms in a coin flip

`probability_treated` also takes a mapping from each treatment arm to its probability.
Control takes the rest, so the treatment probabilities must total less than one. A mapping
with one arm is refused; pass a number for a single treatment arm.

```python
from increment.estimators import BernoulliWindowOrder, SwitchbackAssignment, SwitchbackWindow

coin_assignment = SwitchbackAssignment(
    sequence=BernoulliWindowOrder(
        probability_treated={"B": 0.2, "C": 0.2},  # control keeps 0.6
        independence_unit="unit_cycle",
    ),
    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
)
```

Each treatment arm is compared with control on its own windows, so one arm's estimate and
interval do not borrow from another's.

A shared-roster coin flip with several treatment arms runs too, and each pair gives the same
result as its two-arm analysis on that pair's windows. The warehouse route refuses a per-arm
window law before it reads any rows; run such a design on the dataframe route.

The example below has four stores, 112 windows each, with B and C at 0.20.

```python
import polars as pl

from increment import AnalysisPlan, MetricSpec, Randomized, from_switchback_frame, run
from increment.estimators import BernoulliWindowOrder, SwitchbackAssignment, SwitchbackWindow

# Four stores by 112 windows. The arms follow a fixed five-window pattern: B and C each take
# one window in five, and control takes the other three.
PATTERN = ("A", "B", "A", "C", "A")
LIFT = {"A": 0.0, "B": 1.5, "C": -0.8}
several_rows = []
for store in range(4):
    for step in range(112):
        several_arm = PATTERN[(store + step) % len(PATTERN)]
        several_rows.append(
            {
                "store": f"store_{store}",
                "window": step,
                "arm": several_arm,
                "orders": 10.0 + store + LIFT[several_arm] + 0.25 * (step % 4),
            }
        )
several_window_rows = pl.DataFrame(several_rows)

several_assignment = SwitchbackAssignment(
    sequence=BernoulliWindowOrder(
        probability_treated={"B": 0.2, "C": 0.2},  # control keeps 0.6
        independence_unit="unit_cycle",
    ),
    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
)
several_experiment, several_reader = from_switchback_frame(
    several_window_rows,
    unit="store",
    cycle="window",
    group="arm",
    metrics=[MetricSpec(name="orders", preferred_direction="increase")],
    identification=Randomized(control_group="A"),
    assignment=several_assignment,
    plan=AnalysisPlan(primary="orders"),
)
with several_reader:
    several_results = run(several_experiment, several_reader).readout().to_frame(backend="polars")
for entry in several_results.select("treatment_group", "estimate", "standard_error").to_dicts():
    print(entry["treatment_group"], round(entry["estimate"], 3), round(entry["standard_error"], 3))
```

It prints one line per treatment arm, B and C, with the estimate against control and its standard error. The rows were built with effects of 1.5 and -0.8, so the output is about `B 1.494 0.035` and `C -0.794 0.035`.

### Plan from history first

`SwitchbackWindowBaseline.from_control_windows` plans from untreated windows you already
have: stores by windows, after washout. It plans a coin flip with one treatment arm. Planning
several arms from untreated history is not available yet: a law with several treatment arms
refuses with `power.switchback.baseline` and reason `several_arm_history`. Run a coin-flip
pilot with every arm and plan each arm from it with `planning_baseline`, as in
[then plan from a pilot](#then-plan-from-a-pilot).

```python
from increment import AnalysisPlan
from increment.power import SwitchbackWindowBaseline, switchback_minimum_detectable_effect

# Untreated history: four stores by six windows, after washout.
history_orders = [
    [10.2, 9.8, 11.1, 10.4, 9.6, 10.9],
    [12.0, 11.5, 12.3, 11.8, 12.6, 11.9],
    [8.7, 9.1, 8.4, 9.0, 8.8, 9.3],
    [10.5, 10.0, 10.9, 10.2, 10.7, 9.9],
]
baseline = SwitchbackWindowBaseline.from_control_windows(
    assignment=assignment,
    metric="orders",
    control="control",
    treatment="treatment",
    observed=history_orders,  # units by windows, after washout
)
window_plan = AnalysisPlan(primary="orders")
for stores in (20, 40):
    result = switchback_minimum_detectable_effect(stores, baseline, window_plan, target_power=0.8)
    print(stores, result.delta, result.power)
```

The count is stores at unit grain and windows at shared grain. The SDs are on the scale the
design averages over: with one coin per store, `sd_control` and `sd_treated` are the standard
deviations of one store's window values; with one coin for the roster, they are the standard
deviations of the roster-mean window value. The history plan rests on three assumptions:

- The history is at least as long as the planned study and representative of it: the same
  stores, season and traffic.
- `sd_treated` equals `sd_control` under an additive effect. The baseline sets `sd_treated`
  to `sd_control` when omitted, so this assumption is carried silently.
- Both SDs are 80% upper bounds on the pooled spread, not point estimates.

### Then plan from a pilot

`planning_baseline(experiment, reader, "orders")` builds the same kind of baseline from a
completed pilot, with the same 80% upper bound. A per-window design pools each arm's spread
separately by degrees of freedom: `sd_treated` from the treated arm's windows and `sd_control`
from the control arm's windows.

The window baseline from a non-ratio pilot with a positive control mean also fills `mean_control`:
the window-weighted control level, the same figure the readout divides by. The planner then returns
the percent figures too. A ratio pilot has no percent base, so the planner returns neither.

```python
from increment.workflows import planning_baseline

pilot_experiment, pilot_reader = from_switchback_frame(
    window_rows,
    unit="store",
    cycle="window",
    group="arm",
    metrics=[MetricSpec(name="orders", preferred_direction="increase")],
    identification=Randomized(control_group="control"),
    assignment=assignment,
    plan=AnalysisPlan(primary="orders"),
)
pilot = planning_baseline(pilot_experiment, pilot_reader, "orders")
for stores in (20, 40):
    result = switchback_minimum_detectable_effect(stores, pilot, window_plan, target_power=0.8)
    print(stores, result.delta, result.power)
```

`switchback_achieved_power`, `switchback_minimum_detectable_effect` and
`switchback_required_blocks_or_units` accept a window baseline. `switchback_profile_plan`
and `SwitchbackBaseline` refuse this schedule. `switchback_schedule_refusal_probability`
takes the window assignment and reports the chance the planned schedule has no support.

- **Carryover across windows is not in the data.** Nothing in the record shows it. When
  carryover lasts longer than the discarded steps, lengthen the windows or the washout.
- **Coverage is calibrated for at least 40 minority windows.** Skewed outcomes were not
  simulated. The shared 48-window, p = .8 cell (9.6 minority windows) is a documented
  under-coverage. Its additive interval covers .927 to .938 under Welch, and its window
  percent-lift interval covers the same .927 and .938. It is reported but not gated.
- **Planned kept units are an expectation.** Power uses the expected number of kept units,
  `K̄ = N·A / (1 − (1 − A)^N)`, where `A` is a unit's admission probability. This
  approximates the exact distribution of the kept count. The schedule refusal probability,
  `(1 − A)^N`, is exact. See
  [per-window coin-flip planning](../reference/switchback-inference.md#per-window-coin-flip-planning).
- **Ratio metrics** compare the ratio of each arm's totals across units, weighted by each
  unit's share of windows. It is not the average of the units' own ratios, so units with a
  larger denominator count for more. More units and more windows both shrink the ratio's
  bias. Interval coverage is not calibrated.
- **A ratio's denominator is judged for all units combined**, so one unit with few windows
  or no denominator does not disable the metric. An arm whose combined denominator is zero
  gives no point (`zero_denominator`); one that is too noisy gives a point but no test
  (`weak_denominator`).
- **Stores with different window counts** are planned at one common `windows_per_unit`.
- See the [capability matrix](../reference/capabilities-by-entry-point.md#per-window-coin-flip-switchback-by-method)
  for which metrics and options each route supports.

## Analyze a switchback from warehouse definitions

When the store roster, the assignment log and the raw orders live in the
warehouse, declare the switchback as the experiment's `design` and load it
with `from_definitions`. Increment reads three relations you name:

- **`roster`:** one row per unit that was eligible for the whole study.
- **`schedule`:** the assignment log, one row per unit, cycle and period
  with its arm. It has no step column.
- **`observations`:** rows keyed by unit, cycle, period and step, plus one
  column per metric fact. Rows for the same step are combined (summed, or
  for a conversion, whether any row has an event), so a view can emit one
  row per event.

Cycle, period and step columns must have an integer type. A metric reads
the `column` of the fact it names (a ratio reads its numerator and
denominator facts) from `observations`, not from the fact source's `sql`.
Fact columns must be integer, DECIMAL or (for a conversion) boolean: a
floating-point column refuses with `source.switchback.float_fact`, so cast
it in the view.

### 1. Map raw orders to declared steps

Six stores switch a delivery-fee change daily for four two-day cycles. Each
store-cycle draws its order independently: a coin flip decides whether
treatment runs on the first or the second day. A step is one whole day,
from midnight up to but not including the next midnight, so an order at
exactly midnight belongs to the day it starts. The view writes that rule
once, in SQL, and emits one row per order.

```python
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import ibis
import polars as pl

from increment import from_definitions, run

warehouse = ibis.duckdb.connect()
warehouse.raw_sql("CREATE SCHEMA analytics")
store_ids = [f"s{i}" for i in range(1, 7)]
launch = datetime(2026, 3, 2)
coin = Random(7)
log, raw_orders = [], []
for rank, store in enumerate(store_ids):
    for cycle in range(4):
        treated_period = coin.randrange(2)
        for period in range(2):
            arm = "treatment" if period == treated_period else "control"
            log.append({"store_id": store, "cycle": cycle, "period": period, "arm": arm})
            day = 2 * cycle + period
            count = 20 + 2 * rank + period + day % 3 + 3 * (arm == "treatment")
            opens = launch + timedelta(days=day)
            raw_orders += [
                {"store_id": store, "ordered_at": opens + timedelta(minutes=10 * k)}
                for k in range(count)
            ]
for name, rows in (
    ("stores", [{"store_id": store} for store in store_ids]),
    ("switchback_log", log),
    ("orders", raw_orders),
):
    warehouse.create_table(name, pl.DataFrame(rows).to_arrow(), database="analytics")

ORDER_STEPS = """
CREATE OR REPLACE VIEW analytics.order_steps AS
SELECT o.store_id, s.cycle, s.period, 0 AS step, CAST(1 AS BIGINT) AS order_count
FROM analytics.orders AS o
JOIN analytics.switchback_log AS s
  ON o.store_id = s.store_id
 AND o.ordered_at >= TIMESTAMP '2026-03-02' + INTERVAL (2 * s.cycle + s.period) DAY
 AND o.ordered_at < TIMESTAMP '2026-03-02' + INTERVAL (2 * s.cycle + s.period + 1) DAY
"""
warehouse.raw_sql(ORDER_STEPS)
```

A day with no orders has no row in this view. The next step decides what
that absence means.

### 2. Declare the design

```python
DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: orders
    sql: SELECT * FROM analytics.orders
    timestamp_column: ordered_at
    entities: [store_id]
    facts:
      - {name: fee_switch, column: null}
      - {name: order, column: order_count}
exposures:
  - {name: fee_switch, fact: fee_switch}
metrics:
  - {name: orders, type: mean, entity: store_id, fact: order, aggregation: sum}
experiments:
  - name: delivery_fee
    exposure: fee_switch
    unit: store_id
    start: 2026-03-02
    end: 2026-03-09
    control_group: control
    allocation: {control: 0.5, treatment: 0.5}
    plan: {primary: orders}
    design:
      mechanism: switchback
      assignment:
        sequence: {scheme: independent_bernoulli_order, probability_ct: 0.5}
        window: {washout_steps: 0, observation_steps: 1}
      cycles: 4
      roster: analytics.stores
      schedule: analytics.switchback_log
      observations: analytics.order_steps
      columns: {unit: store_id, group: arm}
      complete_event_metrics: [orders]
"""
```

- `assignment` is the same order law and window as in the
  [dataframe example](#choose-the-order-law), written as YAML.
- `cycles` is the planned horizon. A store missing from `schedule` for
  any cycle invalidates the study; it is not dropped.
- `columns` names the unit, cycle, period, step and arm columns. Omitted
  roles use the defaults `unit`, `cycle`, `period`, `step` and `group`.
- `complete_event_metrics` says the order feed records every order, so a
  step with no rows had zero orders. Leave a metric out of this list
  when an absent row could also mean nothing was measured.

### 3. Run and read the contrast

Each run copies the roster, schedule and observations into warehouse TEMP
tables once, together with the forecasts relation when a metric adjusts by it,
and computes every metric from that copy. The connection therefore needs TEMP
privilege.

```python
def read_orders():
    with TemporaryDirectory() as definitions:
        Path(definitions, "delivery_fee.yaml").write_text(DEFINITIONS)
        experiment, reader = from_definitions(
            definitions, warehouse, experiment_name="delivery_fee"
        )
        with reader:
            readout = run(experiment, reader).readout()
    return readout.to_frame(backend="polars").row(0, named=True)


orders = read_orders()
print(
    f"{orders['lift']:+.1%} of control [{orders['lift_lb']:.1%}, {orders['lift_ub']:.1%}]; "
    f"{orders['estimate']:+.2f} orders [{orders['lb']:.2f}, {orders['ub']:.2f}]; "
    f"{orders['n_units']} stores, {orders['n_cycles']} store-cycles, dof {orders['dof']:.0f}"
)
```

<!-- output -->
```text
+10.0% of control [6.0%, 15.5%]; +2.67 orders [1.83, 3.51]; 6 stores, 24 store-cycles, dof 5
```

A treated day had about 10% more orders than a control day, with a 95% interval of 6% to
15.5%. In orders, that is about 2.7 more per store, with a 95% interval of 1.8 to 3.5. The
24 store-cycles were drawn independently,
but the interval averages each store's cycles and uses the variation
between the 6 stores: 5 degrees of freedom. More orders per day do not add
independent draws; more stores or more cycles per store do.

### Or declare the calendar and skip the view

Section 1 wrote the day rule in SQL. A calendar moves that rule into the
design: `calendar` gives the start and the step, and `columns.timestamp`
names the order time. Increment places each order in its step, so the view
and its join are not needed. The raw orders table is the observations
relation.

The `design.assignment` block must be the assignment that drew the log. Copy it
from the same Python declaration with `assignment.model_dump(mode="json")`, which
gives the portable form. The warehouse route cannot detect a mismatch: the
declared YAML is used as written. To audit a log, read its `draw_seed` and
`draw_procedure` columns, which record which draw made it.

A fact declared `column: null` marks an occurrence only: it has no value to sum,
so its metric must use `aggregation: count`, as `orders` does below.

```python
CALENDAR_DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: orders
    sql: SELECT * FROM analytics.orders
    timestamp_column: ordered_at
    entities: [store_id]
    facts:
      - {name: fee_switch, column: null}
      - {name: order, column: null}
exposures:
  - {name: fee_switch, fact: fee_switch}
metrics:
  - {name: orders, type: mean, entity: store_id, fact: order, aggregation: count}
experiments:
  - name: delivery_fee
    exposure: fee_switch
    unit: store_id
    start: 2026-03-02
    end: 2026-03-10
    control_group: control
    allocation: {control: 0.5, treatment: 0.5}
    plan: {primary: orders}
    design:
      mechanism: switchback
      assignment:
        sequence: {scheme: independent_bernoulli_order, probability_ct: 0.5}
        window: {washout_steps: 0, observation_steps: 1}
        calendar: {start: "2026-03-02T00:00:00Z", step: P1D}
      cycles: 4
      roster: analytics.stores
      schedule: analytics.switchback_log
      observations: analytics.orders
      columns: {unit: store_id, group: arm, timestamp: ordered_at}
      complete_event_metrics: [orders]
"""

with TemporaryDirectory() as definitions:
    Path(definitions, "delivery_fee.yaml").write_text(CALENDAR_DEFINITIONS)
    experiment, reader = from_definitions(definitions, warehouse, experiment_name="delivery_fee")
    with reader:
        readout = run(experiment, reader).readout()
orders = readout.to_frame(backend="polars").row(0, named=True)
print(
    f"{orders['estimate']:+.2f} orders [{orders['lb']:.2f}, {orders['ub']:.2f}]; "
    f"{orders['n_units']} stores, {orders['n_cycles']} store-cycles, dof {orders['dof']:.0f}"
)
```

<!-- output -->
```text
+2.67 orders [1.83, 3.51]; 6 stores, 24 store-cycles, dof 5
```

The estimate matches section 3, because the same orders fall in the same
steps.

- `calendar.start` must carry a time zone, and `step` must be positive.
  Otherwise the definition refuses with `definition.assignment.calendar`
  and reason `naive_start` or `nonpositive_step`. A bare number such as
  `start: 0` or `step: 30` refuses with `numeric_start` or `numeric_step`;
  write a date and time, and a duration such as `PT30M`. YAML also reads an
  unquoted `1:30:00` as a number, so write `PT1H30M` instead.
- An order timestamp with no zone is read as UTC.
- Only orders inside the span of the planned cycles are copied into the run.
  Orders before the start or after the end are counted as
  `events_before_start` and `events_after_end` on
  `increment.workflows.assignment_diagnostic`. If no order falls inside the
  span, the call refuses with `source.frame.switchback.calendar` and reason
  `no_events_in_horizon`.
- `assignment.model_dump(mode="json")` writes the same calendar, with the step
  spelled `PT86400S`: the same one-day duration as `P1D`.

### Forecast-adjusted orders from the warehouse

A forecast reduces the variance of a mean only if it was fixed before anyone
knows each store's arm. Declare it in a `forecasts` relation with one row
per store, cycle and period, keyed by the same `unit`, `cycle` and `period`
columns as the schedule. Its columns are:

- `forecast_at` and `assigned_at`: both DATE, or both TIMESTAMP in one time
  zone. Every `forecast_at` must be strictly earlier than every
  `assigned_at`, and a NULL in either column also refuses. Increment compares the
  two columns; it cannot check them against the scheduler.
- the forecast column: the numeric column named in the metric's `covariates`. The
  example names it `forecast`. It holds a forecast of the metric's retained-window
  total for that store, cycle and period, not of a single step.

The example forecasts each store's orders from its rank in the store list and the
period of the day, on 27 February, before the study starts. The forecast misses by a
few orders at random, as real forecasts do.

```python
from datetime import date

error = Random(3)
forecast_rows = [
    {
        "store_id": store,
        "cycle": cycle,
        "period": period,
        "forecast_at": date(2026, 2, 27),
        "assigned_at": (launch + timedelta(days=2 * cycle + period)).date(),
        "forecast": 20 + 2 * rank + period + error.randrange(-3, 4),
    }
    for rank, store in enumerate(store_ids)
    for cycle in range(4)
    for period in range(2)
]
warehouse.create_table(
    "order_forecasts", pl.DataFrame(forecast_rows).to_arrow(), database="analytics"
)

ADJUSTED_DEFINITIONS = DEFINITIONS.replace(
    "    plan: {primary: orders}\n",
    """    plan:
      primary:
        metric: orders
        decision_method:
          name: cuped
          variance_reduction: cuped
          covariates: [{name: forecast, kind: continuous}]
""",
).replace(
    "      complete_event_metrics: [orders]\n",
    "      forecasts: analytics.order_forecasts\n      complete_event_metrics: [orders]\n",
)


def read_adjusted_orders():
    with TemporaryDirectory() as definitions:
        Path(definitions, "delivery_fee.yaml").write_text(ADJUSTED_DEFINITIONS)
        experiment, reader = from_definitions(
            definitions, warehouse, experiment_name="delivery_fee"
        )
        with reader:
            readout = run(experiment, reader).readout()
    return readout.to_frame(backend="polars").row(0, named=True)


adjusted = read_adjusted_orders()
print(
    f"{adjusted['estimate']:+.2f} orders [{adjusted['lb']:.2f}, {adjusted['ub']:.2f}]; "
    f"{adjusted['n_units']} stores, {adjusted['n_cycles']} store-cycles, dof {adjusted['dof']:.0f}"
)
```

<!-- output -->
```text
+2.73 orders [1.91, 3.55]; 6 stores, 24 store-cycles, dof 4
```

The adjusted estimate is +2.73 against +2.67 unadjusted, and the interval is
slightly narrower. The forecast only removes the part of each store's orders
that it predicts, and the adjustment uses one more parameter, which is why
the degrees of freedom drop from 5 to 4.

When a metric adjusts by it, the forecast relation is copied into the same run
snapshot as the other relations. Column names and types are checked before the
copy; the other checks below run on the copy before any metric is read. A
failure refuses with `source.frame.switchback.metric` and one of these reasons:

- `forecast_columns`: a required column is missing or a name repeats.
- `forecast_keys`: a key is missing, repeated or outside the schedule, a key
  column is NULL, or a store-cycle-period has no row. The unit column must be
  text, and the cycle and period columns must be integers (BOOLEAN refuses too).
- `forecast_clock_dtype`: `forecast_at` and `assigned_at` are not both DATE,
  or both TIMESTAMP in one time zone.
- `forecast_not_pre_assignment`: some `forecast_at` is not strictly before
  every `assigned_at`, or either clock is NULL.
- `nonnumeric_forecast`: the forecast column named in `covariates` is not numeric.
- `nonfinite_forecast`: a NUMERIC forecast column holds NaN, or a value is infinite.

A NULL `forecast` at a valid key makes only the metrics that use it
unavailable (`missing_forecast`); other metrics keep their results. A NaN in a
floating-point `forecast` column is read the same way. A NaN in a NUMERIC column
is not a missing value: it refuses the run with `nonfinite_forecast`.
Pre-period CUPED (`n_pre_periods`) refuses on load with
`source.frame.switchback.plan`.

### No orders or no measurement?

Suppose store `s3` sold nothing on 4 March (cycle 1, period 0). With
`complete_event_metrics`, its absent rows count as zero orders:

```python
warehouse.raw_sql(
    "DELETE FROM analytics.orders WHERE store_id = 's3' AND ordered_at::DATE = DATE '2026-03-04'"
)
orders = read_orders()
print(f"{orders['estimate']:+.2f} orders [{orders['lb']:.2f}, {orders['ub']:.2f}]")
```

<!-- output -->
```text
+1.46 orders [-1.72, 4.63]
```

That is right only if the store really had no orders. If the order feed
failed that day instead, the same zero pulls the estimate down and widens
the interval, and nothing in the data tells the two apart. Record a known
gap as a row whose value is null. A recorded null is never counted as zero:
the metric becomes unavailable and says why.

```python
warehouse.raw_sql(
    "CREATE TABLE analytics.order_feed_gaps (store_id VARCHAR, cycle INTEGER, period INTEGER)"
)
warehouse.raw_sql("INSERT INTO analytics.order_feed_gaps VALUES ('s3', 1, 0)")
warehouse.raw_sql(
    ORDER_STEPS
    + """
UNION ALL
SELECT store_id, cycle, period, 0 AS step, CAST(NULL AS BIGINT) AS order_count
FROM analytics.order_feed_gaps
"""
)
orders = read_orders()
print(orders["estimate"], orders["failure_code"])
print(orders["failure_context"])
warehouse.disconnect()
```

<!-- output -->
```text
None source.frame.switchback.response_unobserved
{"arm":"treatment","first_missing_key":["s3",1,0,0],"metric":"orders","missing_count":1,"reason":"unobserved_response"}
```

The context names the first unmeasured step (store, cycle, period, step)
and how many retained steps are unmeasured.

Without `complete_event_metrics`, every absent retained step is treated
like this null: the metric is unavailable rather than silently zero. Other
metrics in the same run keep their results. A missing row in `schedule`
is different: it invalidates the whole study
(`source.frame.switchback.assignment_unrecorded`).

### Compare several treatment arms

A fixed-count switchback can compare one control with two, three or four treatment arms in
one design; so can a per-window coin flip, described in
[Several arms in a coin flip](#several-arms-in-a-coin-flip). Give each arm's count per cycle in `treated_periods` and
leave out `allocation`: Increment derives it as each arm's count divided by the
positions per cycle. Here `B` and `C` each take 2 of the 6 positions, and the
control `A` takes the other 2, so each arm has allocation 1/3.

```python
import polars as pl

from increment import AnalysisPlan, MetricSpec, Randomized, from_switchback_frame, run
from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow

ARMS = ("A", "A", "B", "B", "C", "C")
EFFECT = {"A": 0.0, "B": 2.0, "C": 4.0}
rows = []
for store in range(4):
    for block in range(14):
        for position in range(6):
            arm = ARMS[(position + block + store) % 6]
            for step in range(2):
                rows.append(
                    {
                        "store": f"store_{store}",
                        "block": block,
                        "position": position,
                        "step": step,
                        "arm": arm,
                        "orders": 10.0 + position + block + store + EFFECT[arm] + step,
                    }
                )
observations = pl.DataFrame(rows)

assignment = SwitchbackAssignment(
    periods_per_cycle=6,
    sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
    window=SwitchbackWindow(washout_steps=1, observation_steps=1),
)
plan = AnalysisPlan(primary=["orders"], alpha=0.05)
experiment, reader = from_switchback_frame(
    observations,
    unit="store",
    cycle="block",
    period="position",
    step="step",
    group="arm",
    metrics=[MetricSpec(name="orders")],
    identification=Randomized(control_group="A"),
    assignment=assignment,
    plan=plan,
)
with reader:
    results = run(experiment, reader).readout().to_frame(backend="polars")
for row in results.select("treatment_group", "estimate", "standard_error", "alpha").to_dicts():
    print(row)
```

<!-- output -->
```text
{'treatment_group': 'B', 'estimate': 1.8571428571428572, 'standard_error': 0.12371791482634839, 'alpha': 0.025}
{'treatment_group': 'C', 'estimate': 3.9285714285714284, 'standard_error': 0.15152288168283162, 'alpha': 0.025}
```

The readout has one row per treated arm, each compared with the control. The
same design in a warehouse binds from definitions. The arm schedule and the
order steps are tables, and the experiment names the per-arm counts with the
same `AnalysisPlan`: `plan: {primary: orders, alpha: 0.05}`.

```python
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import ibis
import polars as pl

from increment import from_definitions, run

ARMS = ("A", "A", "B", "B", "C", "C")
EFFECT = {"A": 0.0, "B": 2.0, "C": 4.0}
arm_warehouse = ibis.duckdb.connect()
arm_warehouse.raw_sql("CREATE SCHEMA analytics")
schedule, steps = [], []
for store in range(4):
    for cycle in range(14):
        for period in range(6):
            arm = ARMS[(period + cycle + store) % 6]
            schedule.append(
                {"store_id": f"store_{store}", "cycle": cycle, "period": period, "arm": arm}
            )
            for step in range(2):
                steps.append(
                    {
                        "store_id": f"store_{store}",
                        "cycle": cycle,
                        "period": period,
                        "step": step,
                        "step_at": datetime(2026, 3, 2)
                        + timedelta(days=6 * cycle + period, hours=12 * step),
                        "order_count": 10 + period + cycle + store + int(EFFECT[arm]) + step,
                    }
                )
for name, table_rows in (
    ("stores", [{"store_id": f"store_{i}"} for i in range(4)]),
    ("switchback_log", schedule),
    ("order_steps", steps),
):
    arm_warehouse.create_table(name, pl.DataFrame(table_rows).to_arrow(), database="analytics")

ARM_DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: steps
    sql: SELECT * FROM analytics.order_steps
    timestamp_column: step_at
    entities: [store_id]
    facts:
      - {name: exposure, column: null}
      - {name: order, column: order_count}
exposures:
  - {name: assignment, fact: exposure}
metrics:
  - {name: orders, type: mean, entity: store_id, fact: order, aggregation: sum}
experiments:
  - name: delivery_fee
    exposure: assignment
    unit: store_id
    start: 2026-03-02
    end: 2026-05-26
    control_group: A
    plan: {primary: orders, alpha: 0.05}
    design:
      mechanism: switchback
      assignment:
        sequence:
          scheme: fixed_count
          treated_periods: {B: 2, C: 2}
          independence_unit: unit_cycle
        window: {washout_steps: 1, observation_steps: 1}
        periods_per_cycle: 6
      cycles: 14
      roster: analytics.stores
      schedule: analytics.switchback_log
      observations: analytics.order_steps
      columns: {unit: store_id, group: arm}
"""
with TemporaryDirectory() as directory:
    Path(directory, "delivery_fee.yaml").write_text(ARM_DEFINITIONS)
    experiment, reader = from_definitions(directory, arm_warehouse, experiment_name="delivery_fee")
    with reader:
        warehouse_results = run(experiment, reader).readout().to_frame(backend="polars")
arm_warehouse.disconnect()
for row in warehouse_results.select(
    "treatment_group", "estimate", "standard_error", "alpha"
).to_dicts():
    print(row)
```

<!-- output -->
```text
{'treatment_group': 'B', 'estimate': 1.8571428571428572, 'standard_error': 0.12371791482634839, 'alpha': 0.025}
{'treatment_group': 'C', 'estimate': 3.9285714285714284, 'standard_error': 0.15152288168283162, 'alpha': 0.025}
```

**Arm correction.** A primary's alpha is split over its comparisons: one
comparison per primary and treatment arm. One primary with two arms at plan
alpha 0.05 gives 0.025 per comparison, the `alpha` in the readout above. Two
primaries with two arms give 0.0125. A switchback contrast splits a primary's
alpha across its arm comparisons, as a randomized experiment does, and
supplies no plan-level family correction. Guardrail and unassigned metrics
keep the full alpha for each comparison. Any plan alpha and any number of
primary metrics work as in a two-arm design.

**Which designs run.** Every several-arm design runs on the terms in
[Check the schedule before launch](#check-the-schedule-before-launch), which also says which
of them the calibration in `calibration/protocols/switchback_multiple_arms.md` covers.

**Power (planning guidance).** Power for the `B` comparison on a total metric: two-sided,
effect +2, no carryover, sign-aware (a rejection counts only when the estimate
has the sign of the effect). The table is for `K6_A2_B2_C2`, with two positions
per arm, at alpha 0.05 and 0.05/6. Power does not refuse a design. A table for
every fixed-count schedule at alpha 0.05 is in
`calibration/protocols/switchback_multiple_arms.md`.

| Grain | Units | Cycles | 0.05, ρ = 0 | 0.05, ρ = 0.5 | 0.05/6, ρ = 0 | 0.05/6, ρ = 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| unit_cycle | 4 | 14 | 0.1764 | 0.2340 | 0.0352 | 0.0450 |
| unit_cycle | 4 | 28 | 0.3094 | 0.4050 | 0.0732 | 0.0954 |
| unit_cycle | 4 | 56 | 0.5348 | 0.6556 | 0.1490 | 0.1976 |
| unit_cycle | 10 | 14 | 0.5608 | 0.6878 | 0.2416 | 0.3480 |
| unit_cycle | 10 | 28 | 0.8418 | 0.9374 | 0.5218 | 0.6974 |
| unit_cycle | 10 | 56 | 0.9834 | 0.9980 | 0.8714 | 0.9582 |
| unit_cycle | 40 | 14 | 0.9950 | 0.9996 | 0.9670 | 0.9950 |
| unit_cycle | 40 | 28 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| unit_cycle | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| shared_block | 4 | 14 | 0.2878 | 0.3784 | 0.0890 | 0.1434 |
| shared_block | 4 | 28 | 0.5318 | 0.6666 | 0.2538 | 0.3754 |
| shared_block | 4 | 56 | 0.8434 | 0.9296 | 0.6054 | 0.7734 |
| shared_block | 10 | 14 | 0.6010 | 0.7206 | 0.2866 | 0.4102 |
| shared_block | 10 | 28 | 0.8978 | 0.9632 | 0.6894 | 0.8382 |
| shared_block | 10 | 56 | 0.9952 | 1.0000 | 0.9742 | 0.9970 |
| shared_block | 40 | 14 | 0.9910 | 0.9986 | 0.9250 | 0.9750 |
| shared_block | 40 | 28 | 1.0000 | 1.0000 | 0.9996 | 1.0000 |
| shared_block | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Three and four treatment arms.** A design with three or more treatment arms runs the same
way, for every metric kind. A ratio pair whose denominator is too variable keeps its point
estimate only, with no interval or test, and reports reason `weak_denominator`; the other pairs
still report.

Here three treatment arms `B`, `C` and `D` each take one of four positions and the control
`A` the fourth, at `unit_cycle` grain with 4 stores and 14 cycles.

```python
import polars as pl

from increment import AnalysisPlan, MetricSpec, Randomized, from_switchback_frame, run
from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow

ARMS = ("A", "B", "C", "D")
EFFECT = {"A": 0.0, "B": 2.0, "C": 4.0, "D": -1.0}
rows = []
for store in range(4):
    for block in range(14):
        for position in range(4):
            arm = ARMS[(position + block + store) % 4]
            for step in range(2):
                rows.append(
                    {
                        "store": f"store_{store}",
                        "block": block,
                        "position": position,
                        "step": step,
                        "arm": arm,
                        "orders": 10.0 + position + block + store + EFFECT[arm] + step,
                    }
                )
observations = pl.DataFrame(rows)

assignment = SwitchbackAssignment(
    periods_per_cycle=4,
    sequence=FixedCountOrder(
        treated_periods={"B": 1, "C": 1, "D": 1}, independence_unit="unit_cycle"
    ),
    window=SwitchbackWindow(washout_steps=1, observation_steps=1),
)
experiment, reader = from_switchback_frame(
    observations,
    unit="store",
    cycle="block",
    period="position",
    step="step",
    group="arm",
    metrics=[MetricSpec(name="orders")],
    identification=Randomized(control_group="A"),
    assignment=assignment,
    plan=AnalysisPlan(primary=["orders"], alpha=0.05),
)
with reader:
    results = run(experiment, reader).readout().to_frame(backend="polars")
for row in results.select("treatment_group", "estimate", "standard_error", "alpha").to_dicts():
    print(row)
```

<!-- output -->
```text
{'treatment_group': 'B', 'estimate': 2.0, 'standard_error': 0.08247860988423225, 'alpha': 0.016666666666666666}
{'treatment_group': 'C', 'estimate': 4.0, 'standard_error': 0.11664236870396086, 'alpha': 0.016666666666666666}
{'treatment_group': 'D', 'estimate': -1.0, 'standard_error': 0.08247860988423225, 'alpha': 0.016666666666666666}
```

Each treatment arm has one row against the control, at alpha 0.05/3.

**Refusals.** Each refusal below is a coded error; the code and reason are the
contract, not the message text. Data that cannot answer a pair leaves that pair or metric
unavailable with the two-arm codes, as described in
[Check the schedule before launch](#check-the-schedule-before-launch).

| Request with several arms | Code | Reason |
| --- | --- | --- |
| Order without a count or probability per arm (`FixedCountOrder(treated_periods={...})` or `BernoulliWindowOrder(probability_treated={...})`) | `source.frame.switchback.identification` | `invalid_allocation` |
| Per-window coin flip on the warehouse route, at any grain | `source.frame.switchback.assignment` | `per_arm_probabilities`, before any read; its route names `from_switchback_frame` |
| Fixed-count design with the paired-mean `SwitchbackBaseline` solvers, at any arm count | `power.switchback.baseline` | field `assignment.sequence.scheme` is `fixed_count`; route `switchback_profile_plan` |
| Per-window coin flip planned from untreated history (`SwitchbackWindowBaseline.from_control_windows`) | `power.switchback.baseline` | `several_arm_history`; plan from a coin-flip pilot with `planning_baseline` |

Several-arm schedules draw every treatment arm and redraw until every pair (control against
each arm) has support at each position it occupies. When no draw in 100 attempts qualifies,
the draw refuses with `source.frame.switchback.schedule` and `no_supported_draw`. Supply the
arm of each unit, cycle and period in the schedule table to use a realized schedule instead.

A timestamped calendar works with several arms on the frame route, including a
burn-out step, and reports the same pair estimates as the integer-column frame. A per-window coin flip with one
probability per arm refuses on the warehouse route before any read, as the table above says.
With a declared allocation of several treatment arms, an order without per-arm counts or
probabilities refuses on the warehouse route with
`facade.study.switchback_study.identification_exactly_one`. Without one, a per-window coin
with a single probability (`bernoulli_window`) refuses with `source.frame.switchback.identification` and `invalid_allocation`
unless the schedule logs exactly one treatment arm; another order without per-arm counts refuses with
`facade.study.switchback_study.identification_allocation_exactly`.

**Availability per pair.** Each control-versus-arm pair is estimated from the
positions where only those two arms run. A position where a third arm runs is
not a gap for the pair. A pair whose positions are unsupported, because a
response is unobserved or the schedule has a gap, is reported unavailable with
`source.frame.switchback.response_unobserved` or
`source.frame.switchback.schedule`. The other pairs keep their estimates.

**Unit-cycle references per pair.** Each control-versus-arm pair uses the default Student-t
interval of its two-arm analysis on the positions where only its two arms run. Declaring
`UnitCycleTApproximation` gives the same results as omitting it. Given which periods hold the
other arms, a pair's periods are arranged as its two-arm design would arrange them, so that
interval applies unchanged. A declared variance envelope refuses on several arms with
`unit_cycle.reference_mismatch` (reason `assignment_or_groups`): envelopes apply only to
independent coin-flip orders, which have one treatment arm. On the warehouse route every
contrast reference refuses before any read, for every number of arms.

### Limits of the warehouse route

- **No live reads.** `run(..., coherence="live")` refuses with
  `source.switchback.capture_required`, as does a connection that cannot
  create TEMP tables. Use a connection with TEMP privilege, or export a
  consistent extract and use `from_switchback_frame`.
- **Exact totals only.** A period total too large for the warehouse's
  DECIMAL sum type refuses with `source.frame.switchback.numeric`;
  `from_switchback_frame` computes it.
- **Default interval only.** A `contrast_references` field in the design,
  or a saved experiment carrying an envelope, refuses before any read with
  `source.switchback.contrast_reference`. The warehouse route already reports
  the default Student-t interval, so a declared t-approximation adds nothing.
  An [envelope](#optional-finite-sample-references-and-research-laws) needs a
  one-period-per-arm order (`scheme: independent_bernoulli_order`), which has
  one treatment arm: pass a consistent extract to
  `from_switchback_frame(..., contrast_references=...)`. Fixed-count orders,
  with one treatment arm or several, and shared schedules have no envelope on
  either route, so omit `contrast_references`.
- **Other methods.** Clustering, sequential monitoring, winsorization,
  breakouts and an explicit multiplicity policy refuse before any read.
  Forecast adjustment (CUPED) needs a `forecasts` relation; without one it
  refuses before any read. See
  [forecast-adjusted orders](#forecast-adjusted-orders-from-the-warehouse).
  See the [capability reference](../reference/capabilities-by-entry-point.md#switchback-contrast-by-method-dataframe-and-warehouse-definitions)
  for each code.

## When it refuses

- **No separate log?** Supply every unit × cycle × period × step with its
  arm and outcome, including discarded steps. In this dense format a gap
  cannot distinguish missing assignment from missing measurement.
- **A separate log?** A missing assignment, conflicting arm or duplicate
  key invalidates the study. With a valid log, an unobserved retained
  response leaves only its metric unavailable (`unobserved_response`).
  On `from_switchback_frame`, an absent event row counts as zero only with
  `missing="zero"` and that metric in `complete_event_metrics`; in warehouse
  definitions, listing the metric in the design's `complete_event_metrics`
  is enough. A null in a recorded row, an absent denominator or a missing
  forecast is never filled with zero.
- **No support at a position?** Fixed-count analysis requires both arms of
  each control–treatment pair, across the independent draws, at every
  position where either of them runs; a position where neither arm of the
  pair runs is not a gap. Shared paired
  schedules need both CT and TC. More roster members cannot repair either:
  [check the schedule before launch](#check-the-schedule-before-launch).
- **Event times that cannot be placed?** A timestamp column that is not a
  datetime refuses with `source.frame.switchback.calendar` and reason
  `not_a_timestamp`; a null timestamp, with `null_timestamp`. If no event
  falls inside the declared horizon, the call refuses with
  `no_events_in_horizon`. A calendar `start` without a time zone refuses with
  `definition.assignment.calendar` and reason `naive_start`; event timestamps
  without a zone are read as UTC, so a naive feed can fall outside the
  horizon. A step that is not positive refuses with
  `definition.assignment.calendar` and reason `nonpositive_step`. A bare
  number for `start` or `step` refuses with `numeric_start` or
  `numeric_step`; write a date and time with a zone, and a duration such as
  `PT30M`.
- **Several arms with an allocation that disagrees?** A written allocation
  that differs from the arms' counts refuses with `unequal_allocation`. Its
  `expected_weights` gives the exact weights to copy; omitting the allocation
  derives them. Two-arm designs keep their existing allocation rules.

`increment.workflows.assignment_diagnostic` reports schedule integrity, not
a sample-ratio test or proof the scheduler drew uniformly. For exact reasons
and result fields, see the [inference reference](../reference/switchback-inference.md).

## Optional finite-sample references and research laws

For a paired unadjusted mean with independent unit-cycle orders, a
prospective `UnitCycleVarianceEnvelope` supports a different finite-sample
interval under its declared model. A pilot variance is **not** such a bound.
See the [envelope assumptions](../reference/switchback-inference.md#optional-finite-sample-references-and-research-laws)
and the [planning guide](power-analysis.md#switchback-contrasts) for the
distinction between paired mean, trajectory and conversion pilots.

## Response meaning and independent certification

You may supply totals or pre-normalized means, including from unequal
underlying micro-observation counts. The analysis does not receive those
counts or reweight by them. Totals and means define different response
models and effect units, not interchangeable encodings; retained schedule
row counts must still be equal and complete.

The [response and certification reference](../reference/switchback-inference.md#response-meaning-and-independent-certification)
records the simulation model, known counterexample and independent checks.

### Representative release checks

The unit-cycle campaign has **not been executed**. Its coverage,
availability and power thresholds are acceptance criteria, not measured
results. See the [representative checks](../reference/switchback-inference.md#representative-release-checks).

### Bounded full research campaign

The [full campaign reference](../reference/switchback-inference.md#bounded-full-research-campaign)
defines the manifest, execution budgets and records. A smoke run or an
inconclusive, failed or timed-out campaign is not a calibration certificate.
