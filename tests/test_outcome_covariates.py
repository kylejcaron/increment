"""A covariate that a metric measures removes the effect itself, so every entry path refuses it."""

from __future__ import annotations

import datetime as dt
from functools import partial
from typing import Any

import numpy as np
import polars as pl
import pytest

from increment import (
    AdjustmentSet,
    AnalysisPlan,
    CupedCovariate,
    CupedCovariateBinding,
    Encouragement,
    ExperimentMetric,
    Method,
    MethodSpec,
    MetricSpec,
    Observational,
    UptakeSpec,
    from_definitions,
    from_frame,
    from_moments,
    run,
)
from increment.cate import estimate_cate
from increment.errors import CodedError
from increment.semantics import load
from increment.workflows import export_moments
from tests.analysis_factory import view_readout

CODE = "cate.covariate.is_outcome"
RATIO: dict[str, Any] = {
    "name": "aov",
    "type": "ratio",
    "numerator": "rev",
    "denominator": "orders",
}


def _frame(n: int = 4000) -> pl.DataFrame:
    """Treatment raises orders per unit and leaves revenue per unit: revenue per order falls."""
    rng = np.random.default_rng(1)
    treated = np.arange(n) % 2
    pre = rng.gamma(2, 2, n)
    orders = rng.poisson(2 + pre * (1 + 0.25 * treated) / 2) + 1.0
    return pl.DataFrame(
        {
            "unit": np.arange(n),
            "arm": np.where(treated, "t", "c"),
            "rev": 10 * (2 + pre / 2) + rng.normal(0, 3, n),
            "orders": orders,
            "pre": pre,
            "took": treated * (rng.random(n) < 0.6).astype(float),
            "day": [dt.date(2025, 1, 1)] * n,
        }
    )


def _cuped(*names: str) -> Method:
    if len(names) == 1:
        return Method.cuped(covariates=names[0])
    return Method.cuped_multicovariate(covariates=list(names))


def _build(metric: MetricSpec, *, shape: Any = "summary", **options: Any):
    axis = {"date": "day", "exposure_date": "day"} if shape == "panel" else {}
    if "design" not in options:
        options["control"] = "c"
    return from_frame(
        _frame(), shape=shape, unit="unit", group="arm", metrics=[metric], **axis, **options
    )


def _refuses(metric: str, covariate: str, action) -> None:
    with pytest.raises(CodedError) as raised:
        action()
    assert raised.value.code == CODE
    assert (raised.value.context["metric"], raised.value.context["covariate"]) == (
        metric,
        covariate,
    )


@pytest.mark.parametrize("shape", ["summary", "panel"])
@pytest.mark.parametrize(
    ("spec", "covariates", "measured"),
    [
        (RATIO, ("orders", "pre"), "orders"),
        (RATIO, ("rev",), "rev"),
        ({"name": "spend", "value_column": "rev"}, ("rev",), "rev"),
    ],
    ids=["denominator", "numerator", "value"],
)
def test_a_frame_refuses_a_covariate_the_metric_measures(shape, spec, covariates, measured):
    method = _cuped(*covariates)
    _refuses(
        spec["name"],
        measured,
        lambda: _build(MetricSpec(**spec, decision_method=method), shape=shape),
    )
    _refuses(
        spec["name"],
        measured,
        lambda: _build(MetricSpec(**spec, sensitivity_methods=(method,)), shape=shape),
    )

    experiment, reader = _build(MetricSpec(**spec), shape=shape)
    with reader:
        _refuses(spec["name"], measured, lambda: run(experiment, reader, decision_method=method))
        _refuses(
            spec["name"], measured, lambda: run(experiment, reader, sensitivity_methods=[method])
        )


def test_a_frame_refuses_a_measured_covariate_the_plan_declares():
    method = MethodSpec(
        name="cuped",
        variance_reduction="cuped",
        covariates=(CupedCovariate(name="orders", kind="continuous"),),
    )
    plan = AnalysisPlan(primary=ExperimentMetric(metric="aov", decision_method=method))
    _refuses("aov", "orders", lambda: _build(MetricSpec(**RATIO), plan=plan))


def test_a_frame_refuses_an_observational_adjustment_for_the_outcome():
    design = Observational(control_group="c", adjustment=AdjustmentSet(covariates=("pre", "rev")))
    _refuses("rev", "rev", lambda: _build(MetricSpec(name="rev"), design=design))


def test_a_frame_refuses_the_uptake_as_a_covariate():
    design = Encouragement(control_group="c", uptake=UptakeSpec(fact="took"))
    declared = MetricSpec(name="rev", decision_method=_cuped("took"))
    _refuses("rev", "took", lambda: _build(declared, design=design))
    _refuses("rev", "took", lambda: _build(declared, uptake="took"))

    experiment, reader = _build(MetricSpec(name="rev"), design=design)
    with reader:
        _refuses("rev", "took", lambda: run(experiment, reader, decision_method=_cuped("took")))


def test_a_covariate_recorded_before_the_experiment_keeps_the_effect():
    experiment, reader = _build(
        MetricSpec(**RATIO, sensitivity_methods=(_cuped("pre"),)),
    )
    with reader:
        plain, adjusted = view_readout(experiment, reader)
    assert plain.lift.ub < 0
    assert adjusted.lift.value == pytest.approx(plain.lift.value, abs=0.01)


def test_moments_refuse_a_covariate_the_metric_measures(tmp_path):
    import pyarrow.parquet as pq

    experiment, reader = _build(MetricSpec(**RATIO))
    path = tmp_path / "moments.parquet"
    with reader:
        export_moments(experiment, reader, path)
    rows = pq.read_table(path).to_pylist()

    declared = MetricSpec(**RATIO, sensitivity_methods=(_cuped("orders"),))
    _refuses("aov", "orders", lambda: from_moments(rows, metrics=[declared], control="c"))
    experiment, reader = from_moments(rows, metrics=[MetricSpec(**RATIO)], control="c")
    with reader:
        _refuses("aov", "orders", lambda: run(experiment, reader, decision_method=_cuped("orders")))


_CUPED = (
    "{name: cuped, variance_reduction: cuped, "
    "covariates: [{name: past, kind: continuous, property: amount, source: orders}]}"
)


def _definitions(
    path,
    *,
    as_of: str = "static",
    metric: str = "type: mean, fact: spend, aggregation: sum, window_days: 7",
    primary: str = "revenue",
    declared: str = "",
):
    """Orders whose value column is also declared as a property of the unit."""
    path = path / "defs.yaml"
    path.write_text(f"""
fact_sources:
  - name: assigns
    sql: SELECT * FROM assigns
    timestamp_column: ts
    entities: [user]
    facts: [{{name: assigned}}]
  - name: orders
    sql: SELECT * FROM orders
    timestamp_column: ts
    entities: [user]
    facts: [{{name: spend, column: amount}}, {{name: ordered}}]
    properties: [{{name: amount, column: amount, dtype: int, as_of: {as_of}}}]
metrics:
  - {{name: revenue, entity: user, {metric}}}
  - {{name: orders_placed, entity: user, type: mean, fact: ordered, window_days: 7}}
exposures:
  - {{name: enroll, fact: assigned}}
experiments:
  - name: spend_test
    unit: user
    exposure: enroll
    control_group: c
    start: 2024-01-01
    end: 2024-01-20
    n_pre_periods: 14
    {declared}
    plan: {{primary: {primary}}}
""")
    return path


@pytest.mark.parametrize(
    "options",
    [
        {"primary": f"{{metric: revenue, decision_method: {_CUPED}}}"},
        {"primary": f"{{metric: revenue, sensitivity_methods: [{_CUPED}]}}"},
        {
            "primary": f"{{metric: revenue, decision_method: {_CUPED}}}",
            "metric": "type: ratio, numerator: {fact: ordered, window_days: 7}, "
            "denominator: {fact: spend, aggregation: sum, window_days: 7}",
        },
        {"declared": "design: {mechanism: observational, covariates: [{property: amount}]}"},
        {"declared": "factors: [{property: amount}]"},
    ],
    ids=["decision", "sensitivity", "denominator", "observational", "factor"],
)
def test_definitions_refuse_a_property_that_reads_the_metric_value(tmp_path, options):
    """A ``static`` property takes a unit's latest value, which here is the outcome."""
    _refuses("revenue", "amount", lambda: load(_definitions(tmp_path, **options)))
    # The same column read before exposure is not what the metric measures.
    load(_definitions(tmp_path, as_of="pre_exposure", **options))


def _warehouse():
    import ibis

    n = 40
    units = [f"u{i}" for i in range(n)]
    con = ibis.duckdb.connect()
    con.create_table(
        "assigns",
        pl.DataFrame(
            {
                "user": units,
                "ts": [dt.datetime(2024, 1, 2)] * n,
                "event": ["assigned"] * n,
                "experiment_id": ["spend_test"] * n,
                "group_id": ["c", "t"] * (n // 2),
            }
        ).to_arrow(),
    )
    con.create_table(
        "orders",
        pl.DataFrame(
            {
                "user": units,
                "ts": [dt.datetime(2024, 1, 3)] * n,
                "event": ["spend"] * n,
                "amount": [10 + i % 7 for i in range(n)],
            }
        ).to_arrow(),
    )
    return con


@pytest.mark.integration
def test_definitions_refuse_a_measured_property_for_an_exploratory_metric(tmp_path):
    """The design's covariate is safe for the plan's metric and is the added metric's value."""
    path = _definitions(
        tmp_path,
        primary="orders_placed",
        declared="design: {mechanism: observational, covariates: [{property: amount}]}",
    )
    experiment, reader = from_definitions(path, _warehouse(), experiment_name="spend_test")
    with reader:
        _refuses(
            "revenue", "amount", lambda: run(experiment, reader, exploratory_metrics=["revenue"])
        )


@pytest.mark.integration
def test_definitions_refuse_a_measured_property_requested_at_run_time(tmp_path):
    experiment, reader = from_definitions(
        _definitions(tmp_path), _warehouse(), experiment_name="spend_test"
    )
    bound = CupedCovariateBinding(
        name="past", kind="continuous", property="amount", source="orders"
    )
    with reader:
        for covariate in ("amount", bound):
            methods = [Method.cuped(covariates=covariate)]
            _refuses(
                "revenue",
                "amount",
                partial(run, experiment, reader, sensitivity_methods=methods),
            )
        _refuses(
            "revenue",
            "amount",
            lambda: estimate_cate(experiment, reader, "revenue", interact=["amount"]),
        )
