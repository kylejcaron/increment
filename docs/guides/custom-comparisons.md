# Custom comparisons on unit outcomes

Use a custom comparison when you need a statistic Increment does not provide,
while keeping Increment responsible for selecting eligible units and outcomes.
The same `UnitComparison` class can run on supported dataframe and warehouse
experiments.

## Check a comparison class

`evaluate` receives an eager Narwhals frame with `unit_id`, `group_id`, and
`value`. Check the class directly with a small PyArrow table. Include empty
input and a one-unit arm so degenerate slices are handled explicitly.
`name` defaults to the class name and can be set on the class or instance.
`grains` defaults to `{"total", "daily", "asof"}`; set it to the views the
comparison supports, for example `frozenset({"total"})`.

```python
import narwhals.stable.v2 as nw
import pyarrow as pa
from scipy.stats import mannwhitneyu
from increment.estimators import ComparisonResult, ComparisonUnavailable, UnitComparison


class MeanDifference(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        arrays = {
            arm: units.filter(nw.col("group_id") == arm)["value"].to_numpy()
            for arm in (control, *treatments)
        }
        out = {}
        for treatment in treatments:
            c, t = arrays[control], arrays[treatment]
            if len(c) == 0 or len(t) == 0:
                out[treatment] = ComparisonUnavailable("an arm has no units")
            else:
                out[treatment] = ComparisonResult(estimate=float(t.mean() - c.mean()))
        return out


comparison = MeanDifference()
empty = nw.from_native(pa.table({"unit_id": [], "group_id": [], "value": []}), eager_only=True)
single = nw.from_native(
    pa.table({"unit_id": ["c1", "t1"], "group_id": ["control", "treatment"], "value": [2.0, 3.0]}),
    eager_only=True,
)
assert isinstance(
    comparison.evaluate(empty, control="control", treatments=("treatment",))["treatment"],
    ComparisonUnavailable,
)
assert (
    comparison.evaluate(single, control="control", treatments=("treatment",))["treatment"].estimate
    == 1.0
)
control, treatments = "control", ("treatment",)
control_values = single.filter(nw.col("group_id") == control)["value"].to_numpy()
treatment_values = single.filter(nw.col("group_id") == treatments[0])["value"].to_numpy()
assert mannwhitneyu(treatment_values, control_values).pvalue >= 0
```

To adapt an existing pairwise function `f`, convert each arm to a NumPy array
and call it once per treatment:

```python
def compare_pairwise(f, units, *, control, treatments):
    arms = {
        g: units.filter(nw.col("group_id") == g)["value"].to_numpy() for g in (control, *treatments)
    }
    return {t: ComparisonResult(p_value=float(f(arms[t], arms[control]))) for t in treatments}
```

The function must return a finite p-value in `[0, 1]`; include an estimate,
interval, or both as appropriate for your statistic.

## Run a comparison

A Mann–Whitney comparison can return its U statistic normalized to the
probability scale. The small-arm guard keeps degenerate slices explicit.

```python
import narwhals.stable.v2 as nw
from scipy.stats import mannwhitneyu
from increment.estimators import ComparisonResult, ComparisonUnavailable, UnitComparison


class MannWhitney(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        c = units.filter(nw.col("group_id") == control)["value"].to_numpy()
        out = {}
        for treatment in treatments:
            t = units.filter(nw.col("group_id") == treatment)["value"].to_numpy()
            if min(len(t), len(c)) < 2:
                out[treatment] = ComparisonUnavailable("fewer than two units in an arm")
                continue
            u, p = mannwhitneyu(t, c, alternative="two-sided")
            out[treatment] = ComparisonResult(
                estimate=float(u / (len(t) * len(c))), p_value=float(p)
            )
        return out
```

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

The `units` frame is backed by PyArrow. Use `.to_native()` for the Arrow table
or one `.to_numpy()` call per arm. `.to_pandas()` needs pandas. To compare
several metrics, build the request with a comprehension:

```python
comparisons = {metric: [MannWhitney()] for metric in ("orders", "revenue")}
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
or winsorized metrics.
Ratio, quantile, retention, total, active, and winsorized metrics refuse with
`comparison.metric_unsupported`; use an unwinsorized scalar mean or conversion.
Switchback, clustered, observational, and encouragement designs refuse with
`comparison.design_unsupported`. Sequential plans and `capture=` refuse with
`comparison.sequential_unsupported`. Use a supported randomized unit-level
source when the moments or switchback routes apply.

If `evaluate` raises, Increment reports `comparison.evaluate_failed` with the
slice context and chains the original error. If constructing a
`ComparisonResult` or `ComparisonUnavailable` inside `evaluate` raises a
value-holder refusal, Increment reports `comparison.result_invalid` with the
same slice context and chains the constructor error. Other `CodedError`
exceptions raised by `evaluate` propagate unchanged. Return
`ComparisonUnavailable` for expected degenerate cases, such as an arm with
too few observations.
