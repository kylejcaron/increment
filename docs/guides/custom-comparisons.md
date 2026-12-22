# Custom comparisons on unit outcomes

Use a custom comparison when you need a statistic Increment does not provide,
while Increment selects eligible units and outcomes. For a statistic that
compares one treatment with one control, subclass `PairwiseComparison` and
implement `compare(treatment, control)`. During a run, each argument is a
one-dimensional NumPy array of outcome values for that arm.

## Write a comparison

This Mann–Whitney example reports the U statistic as the estimated probability
that a randomly selected treatment value exceeds a randomly selected control
value (with ties handled by the test), plus a two-sided p-value. A p-value is a
measure of how unusual the observed result would be if the arms had the same
distribution. The guard returns an unavailable result when either arm has
fewer than two units.

```python
from scipy.stats import mannwhitneyu
from increment.estimators import (
    ComparisonResult,
    ComparisonUnavailable,
    PairwiseComparison,
)


class MannWhitney(PairwiseComparison):
    def compare(self, treatment, control):
        if min(len(treatment), len(control)) < 2:
            return ComparisonUnavailable("fewer than two units in an arm")
        u, p = mannwhitneyu(treatment, control, alternative="two-sided")
        return ComparisonResult(
            estimate=float(u / (len(treatment) * len(control))),
            p_value=float(p),
        )
```

For a difference in averages, Welch's t-test allows the two arms to have
different amounts of variation. The interval gives a range of effects
compatible with the data at the stated 95% confidence level. Its guard uses
the same minimum of two units per arm.

```python
from scipy.stats import ttest_ind
from increment.estimators import (
    ComparisonResult,
    ComparisonUnavailable,
    PairwiseComparison,
)


class WelchDifference(PairwiseComparison):
    def compare(self, treatment, control):
        if min(len(treatment), len(control)) < 2:
            return ComparisonUnavailable("fewer than two units in an arm")
        test = ttest_ind(treatment, control, equal_var=False)
        interval = test.confidence_interval(0.95)
        return ComparisonResult(
            estimate=float(treatment.mean() - control.mean()),
            p_value=float(test.pvalue),
            lower=float(interval.low),
            upper=float(interval.high),
            level=0.95,
        )
```

## Check it before a run

Call `compare` directly with small NumPy arrays to inspect a comparison. Here,
the one-unit treatment arm returns `ComparisonUnavailable` instead of trying to
calculate a test that needs more data.

```python
import numpy as np
from increment.estimators import ComparisonUnavailable

comparison = MannWhitney()
available = comparison.compare(np.array([3.0, 5.0]), np.array([1.0, 2.0]))
unavailable = comparison.compare(np.array([3.0]), np.array([1.0, 2.0]))
assert available.p_value is not None
assert isinstance(unavailable, ComparisonUnavailable)
```

`name` defaults to the class name and can distinguish configurations. `grains`
defaults to `{"total", "daily", "asof"}`; set it to the views the comparison
supports, for example `frozenset({"total"})`.

## Run it

Pass an instance under the metric name. A panel experiment can include daily
and as-of views; the comparison runs on total, daily, and as-of slices. The
same instance works with a supported warehouse experiment from
`from_definitions` or `from_unit_day_artifact`; those sources currently return
whole-window total rows. Warehouse comparisons download one row per eligible
unit for each metric and view, so account for the transfer when choosing the
warehouse and requested metrics.

```python
import pyarrow as pa
import increment as inc

experiment, reader = inc.from_frame(
    pa.table(
        {
            "unit": ["c1", "c2", "t1", "t2"],
            "arm": ["control", "control", "treatment", "treatment"],
            "day": ["2026-01-01"] * 4,
            "orders": [1.0, 2.0, 3.0, 5.0],
        }
    ),
    shape="panel",
    unit="unit",
    group="arm",
    date="day",
    control="control",
    exposure_date="day",
    metrics=[inc.MetricSpec(name="orders", missing="zero")],
)
experiment = experiment.with_views(inc.View.daily(), inc.View.asof())
result = inc.run(experiment, reader, comparisons={"orders": [MannWhitney()]})
rows = result.comparisons.to_frame()
print(rows)
```

For a single selected view, Increment records one shared run capture for the
built-in readout and comparison. Stores and decision logs receive built-in
readouts only. Save `result.comparisons.to_frame()` yourself when you want to
persist comparison rows.

The same class instance can be passed with warehouse experiments. Supply an
experiment and reader created from definitions or a unit-day artifact:

```python
import increment as inc


def compare_warehouse(warehouse_experiment, warehouse_reader, comparison):
    return inc.run(
        warehouse_experiment,
        warehouse_reader,
        comparisons={"orders": [comparison]},
    )
```

The `units` frame used by `UnitComparison` is backed by PyArrow. Use
`.to_native()` for the Arrow table or one `.to_numpy()` call per arm.
`.to_pandas()` needs pandas. To compare several metrics, build the request with
a comprehension:

```python
comparisons = {metric: [MannWhitney()] for metric in ("orders", "revenue")}
```

## Statistics that need all arms

Use `UnitComparison` when the statistic needs multiple arms at once or needs
unit identifiers. Implement `evaluate` to receive the full eager unit slice,
with `unit_id`, `group_id`, and `value` columns, and return one result for each
treatment.

```python
import narwhals.stable.v2 as nw
from increment.estimators import ComparisonResult, UnitComparison


class MeanDifferenceFromControl(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        arrays = {
            arm: units.filter(nw.col("group_id") == arm)["value"].to_numpy()
            for arm in (control, *treatments)
        }
        return {
            treatment: ComparisonResult(
                estimate=float(arrays[treatment].mean() - arrays[control].mean())
            )
            for treatment in treatments
        }
```

## Read and adjust results

Rows retain metric, comparison name, view, date, control, treatment, sample
sizes, statistic fields, and any unavailable reason. Total rows summarize the
whole observation window; daily and as-of rows describe monitoring looks.
Their p-values are *nominal*: they are reported without an adjustment for
repeated looks. Repeated daily or as-of looks do not provide a
valid stopping rule, and custom results never change Increment's decisions.
Multiplicity is left to you. For example, adjust total-row p-values across the
family you planned to report:

```python
from scipy.stats import false_discovery_control


def adjust_total_rows(comparison_rows):
    p_values = [
        row.p_value for row in comparison_rows if row.view == "total" and row.p_value is not None
    ]
    return false_discovery_control(p_values, method="bh")
```

Choose the family before looking at results; this adjustment does not make
repeated daily or as-of looks valid.

## Unavailable rows and refusals

Unavailable rows preserve the requested metric, comparison, view, and
treatment. `not_built` means the source does not produce the requested per-day
unit rows; `grain_not_requested` means the class excluded that grain.
`segment_view`, `triggered_population`, and `windowed_metric` identify views
that cannot be compared. Empty controls and treatments produce `empty_control`
and `empty_arm`; non-finite output becomes `non_finite_result`; an author may
return `ComparisonUnavailable` to produce `author_unavailable` with its detail
text. Portable moments cannot supply unit outcomes
(`evidence.unit_rows_unavailable`). Switchback designs are not supported for
independent-unit comparisons (`comparison.design_unsupported`). A windowed
metric with no runnable selected view refuses with
`comparison.no_runnable_view`; the refusal names each blocking view and the
matching route. Windowed metrics run only on whole-window views from
`from_definitions` and `from_unit_day_artifact`; dataframe experiments need an
unwindowed metric. Custom comparisons accept unwindowed `mean` and `conversion`
metrics, plus windowed `mean` and `conversion` metrics on those warehouse
sources. They do not accept `ratio`, `quantile`, `retention`, `total`, `active`,
or winsorized metrics. Ratio, quantile, retention, total, active, and
winsorized metrics refuse with `comparison.metric_unsupported`; use an
unwinsorized scalar mean or conversion. Switchback, clustered, observational,
and encouragement designs refuse with `comparison.design_unsupported`.
Sequential plans and `capture=` refuse with
`comparison.sequential_unsupported`. Use a supported randomized unit-level
source when the moments or switchback routes apply.

If `compare` (or `evaluate`) raises, Increment reports
`comparison.evaluate_failed` with the slice context and chains the original
error. The refusal lists every treatment in the slice; the chained error's
note names the treatment whose comparison raised. If constructing a
`ComparisonResult` or `ComparisonUnavailable` inside `compare` or `evaluate`
raises a value-holder refusal, Increment reports `comparison.result_invalid`
with the same slice context and chains the constructor error. Other
`CodedError` exceptions raised by `compare` or `evaluate` propagate unchanged.
Return `ComparisonUnavailable` for expected degenerate cases, such as an arm
with too few observations.
