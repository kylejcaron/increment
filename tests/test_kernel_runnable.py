from __future__ import annotations

import copy
import pickle
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import cache

import pandas as pd
import pytest

from increment import AnalysisPlan, InferenceSpec, Randomized, run
from increment.builders import from_frame, from_moments
from increment.errors import CodedError
from increment.estimators import Normal
from increment.evidence import BreakoutIdentity, EvidenceCapabilities
from increment.frame import MetricSpec
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior
from increment.kernel.contracts import Registration, View
from increment.kernel.experiment import Experiment, SourceReference
from increment.kernel.resolver import resolve, runnable
from increment.results import BreakoutEstimates, LiftEstimate
from increment.workflows import export_moments
from tests._override_warnings import allow_declared_overrides


def test_resolve_refuses_scope_grain_missing_from_declared_capabilities():
    capabilities = EvidenceCapabilities(
        kind="unit_summary",
        grains=frozenset({"total"}),
        breakouts=(),
        shape="unit_summary",
        operations=frozenset(),
        unit_rows=True,
        raw_outcomes=True,
        method_fit="none",
        compliance_axis="none",
        count_grains=frozenset({"unit"}),
        populations=frozenset({"assigned"}),
        sequential_capture="none",
        scalar=None,
        available_covariates=frozenset(),
    )
    experiment = Experiment(
        experiment_id="checkout",
        design={"mechanism": "randomized"},
        metrics={"orders": {"kind": "mean"}},
        registration=Registration(registration_hash="registration-hash"),
        source_refs=(
            SourceReference(name="events", uri="frame://events", capabilities=capabilities),
        ),
        views=(View(view="daily", grain="daily"),),
    )

    refusals = resolve("randomized.unadjusted", experiment, "orders")

    assert tuple(refusal.code for refusal in refusals) == ("evidence.grain_unavailable",)

    assert tuple(
        refusal.code
        for refusal in runnable(experiment, "orders")["randomized.unadjusted"].static_refusals
    ) == ("evidence.grain_unavailable",)


def test_runnable_uses_recorded_capabilities_after_json_restore():
    capabilities = EvidenceCapabilities(
        kind="unit_summary",
        grains=frozenset({"total", "daily"}),
        breakouts=(),
        shape="unit_summary",
        operations=frozenset(),
        unit_rows=True,
        raw_outcomes=True,
        method_fit="none",
        compliance_axis="none",
        count_grains=frozenset({"unit"}),
        populations=frozenset({"assigned"}),
        sequential_capture="none",
        scalar=None,
        available_covariates=frozenset(),
    )
    supported = Experiment(
        experiment_id="checkout",
        design={"mechanism": "randomized"},
        metrics={"orders": {"kind": "mean"}},
        registration=Registration(registration_hash="registration-hash"),
        source_refs=(
            SourceReference(
                name="events",
                uri="frame://events",
                schema={"orders": "float64"},
                capabilities=capabilities,
            ),
        ),
        views=(View(view="daily", grain="daily"),),
    )
    unsupported = Experiment(
        experiment_id="checkout",
        design={"mechanism": "randomized"},
        metrics={"orders": {"kind": "mean"}},
        registration=Registration(registration_hash="registration-hash"),
        source_refs=(
            SourceReference(
                name="events",
                uri="frame://events",
                schema={"orders": "float64"},
                capabilities=replace(capabilities, grains=frozenset({"total"})),
            ),
        ),
        views=(View(view="daily", grain="daily"),),
    )

    supported_loaded = Experiment.from_json(supported.to_json())
    unsupported_loaded = Experiment.from_json(unsupported.to_json())

    assert supported_loaded.source_refs[0].schema == unsupported_loaded.source_refs[0].schema
    assert runnable(supported_loaded, "orders")["randomized.unadjusted"].static_refusals == ()
    assert tuple(
        refusal.code
        for refusal in runnable(unsupported_loaded, "orders")[
            "randomized.unadjusted"
        ].static_refusals
    ) == ("evidence.grain_unavailable",)


def test_runnable_reports_unknown_without_recorded_capabilities_after_json_restore():
    experiment = Experiment(
        experiment_id="checkout",
        design={"mechanism": "randomized"},
        metrics={"orders": {"kind": "mean"}},
        registration=Registration(registration_hash="registration-hash"),
        source_refs=(
            SourceReference(
                name="events",
                uri="frame://events",
                schema={"orders": "float64"},
            ),
        ),
        views=(
            View(
                view="daily",
                grain="daily",
                segment=({"property": "country", "source": None},),
            ),
        ),
    )

    restored = Experiment.from_json(experiment.to_json())

    assert runnable(restored, "orders")["randomized.unadjusted"].unknown == ("events.capabilities",)
    assert runnable(restored, "orders")["randomized.unadjusted"].static_refusals == ()


def test_runnable_names_authored_source_and_selection_for_unavailable_breakouts():
    capabilities = EvidenceCapabilities(
        kind="unit_summary",
        grains=frozenset({"total"}),
        breakouts=("country",),
        shape="unit_summary",
        operations=frozenset(),
        unit_rows=True,
        raw_outcomes=True,
        method_fit="none",
        compliance_axis="none",
        count_grains=frozenset({"unit"}),
        populations=frozenset({"assigned"}),
        sequential_capture="none",
        scalar=None,
        available_covariates=frozenset(),
    )
    experiment = Experiment(
        experiment_id="checkout",
        design={"mechanism": "randomized"},
        metrics={"orders": {"kind": "mean"}},
        registration=Registration(registration_hash="registration-hash"),
        source_refs=(
            SourceReference(name="events", uri="frame://events", capabilities=capabilities),
        ),
        views=(
            View(
                view="breakout",
                grain="total",
                segment=({"property": "unknown", "source": None},),
            ),
        ),
    )

    for candidate in (experiment, Experiment.from_json(experiment.to_json())):
        statuses = runnable(candidate, "orders")
        assert [
            (refusal.code, dict(refusal.context))
            for refusal in statuses["randomized.unadjusted"].static_refusals
        ] == [
            (
                "evidence.breakout_unavailable",
                {
                    "constructor": "events",
                    "requested": ("unknown",),
                    "offered": ("country",),
                    "route": "use a source with the requested breakout dimensions",
                },
            )
        ]
        assert {
            refusal.context["constructor"]
            for status in statuses.values()
            for refusal in status.static_refusals
            if "constructor" in refusal.context
        } == {"events"}


def test_multicovariate_runnability_uses_alternative_evidence_routes():
    capabilities = EvidenceCapabilities(
        kind="unit_summary",
        grains=frozenset({"total"}),
        breakouts=(),
        shape="unit_summary",
        operations=frozenset(),
        unit_rows=False,
        raw_outcomes=False,
        method_fit="none",
        compliance_axis="none",
        count_grains=frozenset({"unit"}),
        populations=frozenset({"assigned"}),
        sequential_capture="none",
        scalar=None,
        available_covariates=frozenset(),
    )

    def experiment_for(declared):
        return Experiment(
            experiment_id="checkout",
            design={"mechanism": "randomized"},
            metrics={"orders": {"kind": "mean"}},
            registration=Registration(registration_hash="registration-hash"),
            source_refs=(
                SourceReference(
                    name="events",
                    uri="frame://events",
                    capabilities=declared,
                ),
            ),
            views=(View(view="run", grain="total"),),
        )

    refused = runnable(experiment_for(capabilities), "orders")[
        "randomized.cuped_multicovariate"
    ].static_refusals
    alternative = runnable(experiment_for(replace(capabilities, unit_rows=True)), "orders")[
        "randomized.cuped_multicovariate"
    ].static_refusals

    assert tuple(refusal.code for refusal in refused) == (
        "evidence.operation_unavailable",
        "evidence.unit_rows_unavailable",
    )
    assert alternative == ()


def _frame_analysis(shape):
    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(40)],
            "arm": ["control", "treatment"] * 20,
            "value": [float(i % 7) for i in range(40)],
            "day": "2025-01-01",
        }
    )
    if shape == "summary":
        return from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics={"value": "mean"},
        )
    return from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        control="control",
        metrics={"value": "mean"},
        observation_end="2025-01-02",
    )


def _moments_recording_a_trigger(tmp_path):
    """Fixed-horizon moments rows that record a trigger but carry no triggered population."""
    import pyarrow.parquet as pq

    path = tmp_path / "moments.parquet"
    summary, summary_reader = _frame_analysis("summary")
    export_moments(summary, summary_reader, path)
    rows = [{**row, "trigger_name": "fired"} for row in pq.read_table(path).to_pylist()]
    return from_moments(rows, metrics={"value": "mean"}, control="control")


def _preflight_and_run(experiment, reader):
    refusals = runnable(experiment, "value")["randomized.unadjusted"].static_refusals
    with pytest.raises(CodedError) as executed:
        run(experiment, reader)
    return [(refusal.code, dict(refusal.context)) for refusal in refusals], executed.value


@pytest.mark.parametrize("source", ["summary", "panel", "moments_with_trigger"])
def test_triggered_view_without_triggered_evidence_refuses_identically(source, tmp_path):
    experiment, reader = (
        _moments_recording_a_trigger(tmp_path)
        if source == "moments_with_trigger"
        else _frame_analysis(source)
    )
    preflight, executed = _preflight_and_run(
        experiment.with_views(View.overall(population="triggered")), reader
    )

    assert executed.code == "facade.analysis.trigger_unsupported"
    assert preflight == [(executed.code, dict(executed.context))]
    assert executed.context["experiment"] == experiment.experiment_id


@pytest.mark.parametrize("shape", ["summary", "panel"])
def test_breakout_view_without_declared_breakouts_refuses_identically(shape):
    experiment, reader = _frame_analysis(shape)
    preflight, executed = _preflight_and_run(experiment.with_views(View(view="breakout")), reader)

    assert executed.code == "evidence.breakout_unavailable"
    assert preflight == [(executed.code, dict(executed.context))]
    assert executed.context["requested"] == ()
    assert executed.context["constructor"] == "from_frame"


def test_runnable_accepts_all_breakout_for_registered_sequential_dimension():
    frame = pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(96)],
            "arm": ["control", "treatment"] * 48,
            "outcome": [0, 1, 1, 1] * 24,
            "segment": ["x", "x", "y", "y"] * 24,
            "exposure": "2025-01-01",
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5}),
        metrics={"outcome": "conversion"},
        plan=AnalysisPlan(
            primary="outcome",
            inference=InferenceSpec(kind="always_valid", segments={"segment": ("x", "y")}),
        ),
        exposure_date="exposure",
    )
    every_breakout = replace(experiment, views=(View(view="breakout", grain="total"),))

    refusals = runnable(every_breakout, "outcome")["randomized.unadjusted"].static_refusals

    assert [(refusal.code, dict(refusal.context)) for refusal in refusals] == []
    rows = run(every_breakout, reader, metrics=["outcome"]).readout()
    assert isinstance(rows, BreakoutEstimates)
    assert {(row.dimension, row.dimension_value) for row in rows} == {
        ("segment", "x"),
        ("segment", "y"),
    }


_READS = frozenset(
    {
        "moments",
        "unit_frame",
        "contrast_stats",
        "breakout_moments",
        "_ensure",
        "_bounded_day_panel",
        "_day_identity",
    }
)


@contextmanager
def _reads_fail():
    """Fail the first source read made while the block runs."""
    previous = sys.getprofile()

    def observe(frame, event, value):
        if (
            event == "call"
            and frame.f_code.co_name in _READS
            and frame.f_globals.get("__name__", "").startswith("increment.")
        ):
            raise AssertionError(f"read {frame.f_code.co_name} before refusing")
        if previous is not None:
            previous(frame, event, value)

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(previous)


@cache
def _fit():
    history = (
        ExperimentEffect("checkout-1", -0.03, 0.018),
        ExperimentEffect("checkout-2", 0.04, 0.035),
        ExperimentEffect("checkout-3", 0.105, 0.08),
    )
    return fit_treatment_effect_prior(history, prior_scale=0.12)


def _learned(**target):
    declared = {
        "experiment_id": "checkout-7",
        "metric": "value",
        "treatment": "treatment",
        "control": "control",
    }
    return _fit().as_relative_lift_prior(**(declared | target))


_ALLOCATED = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})


def _checkout_frame():
    return pd.DataFrame(
        {
            "unit": [f"u{i}" for i in range(40)],
            "arm": ["control", "treatment"] * 20,
            "value": [float(i % 7) for i in range(40)],
            "country": ["us", "us", "ca", "ca"] * 10,
            "day": "2025-01-01",
        }
    )


def _checkout(*, prior=None, shape="summary", experiment_id="checkout-7", design=_ALLOCATED):
    metrics = [MetricSpec(name="value", prior=_learned() if prior is None else prior)]
    if shape == "panel":
        return from_frame(
            _checkout_frame(),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="day",
            observation_end="2025-01-02",
            experiment_id=experiment_id,
            design=design,
            metrics=metrics,
            breakouts=["country"],
        )
    return from_frame(
        _checkout_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=experiment_id,
        design=design,
        metrics=metrics,
        breakouts=["country"],
    )


def _unnamed_checkout():
    return from_frame(
        _checkout_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        design=_ALLOCATED,
        metrics=[MetricSpec(name="value", prior=_learned())],
    )


def _refused_before_reads(experiment, reader, **options) -> CodedError:
    """The run refusal, after checking preflight reports it identically and it survives copies."""
    with _reads_fail():
        preflight = runnable(experiment, "value")["randomized.unadjusted"].static_refusals
        with pytest.raises(CodedError) as executed:
            run(experiment, reader, **options)
    error = executed.value
    if not options:
        assert [(refusal.code, dict(refusal.context)) for refusal in preflight] == [
            (error.code, dict(error.context))
        ]
    for restored in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert (type(restored), restored.code, restored.context) == (
            type(error),
            error.code,
            error.context,
        )
    return error


_MISMATCH = "plan.learned_prior.target_mismatch"


@pytest.mark.parametrize(
    ("build", "code", "context"),
    [
        (
            lambda: _checkout(prior=_learned(experiment_id="checkout-8")),
            _MISMATCH,
            {
                "metric": "value",
                "field": "experiment_id",
                "declared": "checkout-8",
                "actual": "checkout-7",
            },
        ),
        (
            lambda: _checkout(prior=_learned(metric="revenue")),
            _MISMATCH,
            {"metric": "value", "field": "metric", "declared": "revenue", "actual": "value"},
        ),
        (
            lambda: _checkout(prior=_learned(treatment="control", control="treatment")),
            _MISMATCH,
            {"metric": "value", "field": "control", "declared": "treatment", "actual": "control"},
        ),
        (
            lambda: _checkout(design=Randomized(control_group="control")),
            "plan.learned_prior.allocation_required",
            {"metric": "value", "allocation": None, "control": "control", "treatment": "treatment"},
        ),
        (
            lambda: _checkout(experiment_id="checkout-2"),
            "historical_prior.duplicate_experiment",
            {"experiment_id": "checkout-2"},
        ),
        (
            _unnamed_checkout,
            "plan.learned_prior.experiment_unnamed",
            {"metric": "value", "experiment_id": "frame", "declared": "checkout-7"},
        ),
    ],
    ids=[
        "wrong-market",
        "wrong-metric",
        "swapped-arms",
        "undeclared-allocation",
        "self-use",
        "default-id",
    ],
)
def test_learned_prior_for_another_destination_refuses_before_reads(build, code, context):
    experiment, reader = build()
    with reader:
        error = _refused_before_reads(experiment, reader)
    assert (error.code, dict(error.context)) == (code, context)


_SOURCE_READS = _READS | {"unit_counts", "missing_value_account"}


@contextmanager
def _recorded_reads():
    """Record each source read, with the metric it reads, while the block runs."""
    reads: list[tuple[str, str | None]] = []
    previous = sys.getprofile()

    def observe(frame, event, value):
        if (
            event == "call"
            and frame.f_code.co_name in _SOURCE_READS
            and frame.f_globals.get("__name__", "").startswith("increment.")
        ):
            reads.append(
                (frame.f_code.co_name, getattr(frame.f_locals.get("metric"), "name", None))
            )
        if previous is not None:
            previous(frame, event, value)

    sys.setprofile(observe)
    try:
        yield reads
    finally:
        sys.setprofile(previous)


def test_learned_prior_bound_to_this_experiment_reports_its_posterior_from_the_same_reads():
    """Binding passes before reads; the run then reads what it reads without the prior,
    keeps every sampling result and gives only the declaring metric a learned posterior."""
    from tests._learned_prior import sampling_fields

    rows, reads = {}, {}
    for declared in (True, False):
        experiment, reader = from_frame(
            _checkout_frame(),
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id="checkout-7",
            design=_ALLOCATED,
            metrics=[
                MetricSpec(name="value", prior=_learned() if declared else None),
                MetricSpec(name="sibling", value_column="value"),
            ],
        )
        with reader:
            assert runnable(experiment, "value")["randomized.unadjusted"].static_refusals == ()
            with _recorded_reads() as recorded:
                rows[declared] = {row.metric: row for row in run(experiment, reader).readout()}
        reads[declared] = recorded
    assert reads[True] == reads[False] != []
    learned, plain = rows[True]["value"], rows[False]["value"]
    assert sampling_fields(learned) == sampling_fields(plain)
    assert (learned.posterior_available, learned.posterior_model, learned.prior_spec) == (
        True,
        "historical_relative",
        _learned(),
    )
    sibling = rows[True]["sibling"]
    assert sampling_fields(sibling) == sampling_fields(rows[False]["sibling"])
    assert (sibling.posterior_available, sibling.prior_spec) == (None, None)


@pytest.mark.parametrize(
    ("shape", "view", "scope"),
    [
        (
            "summary",
            View(view="breakout", segment=(BreakoutIdentity("country", None),)),
            "breakout",
        ),
        ("panel", View(view="daily", grain="daily"), "daily"),
        ("panel", View(view="asof", grain="asof"), "asof"),
    ],
    ids=["breakout", "daily", "asof"],
)
def test_learned_prior_on_a_subgroup_or_day_view_refuses_before_reads(shape, view, scope):
    experiment, reader = _checkout(shape=shape)
    with reader:
        error = _refused_before_reads(replace(experiment, views=(view,)), reader)
    assert (error.code, dict(error.context)) == (
        "plan.learned_prior.scope",
        {"metric": "value", "scope": scope},
    )


def test_learned_prior_passed_for_every_metric_refuses_before_reads():
    experiment, reader = _checkout(prior=Normal(mu=0.0, sigma=1.0))
    expected = ("plan.learned_prior.global_override", {"metric": "value"})
    with reader:
        persisted = replace(experiment, request_options={"prior": _learned()})
        error = _refused_before_reads(persisted, reader)
        assert (error.code, dict(error.context)) == expected
        error = _refused_before_reads(experiment, reader, prior=_learned())
        assert (error.code, dict(error.context)) == expected


@allow_declared_overrides
def test_ordinary_override_replaces_a_mismatched_learned_prior_without_checking_it():
    experiment, reader = _checkout(prior=_learned(experiment_id="checkout-8"))
    declared = experiment.to_json()
    with reader:
        for override in (Normal(mu=0.0, sigma=1.0), None):
            replaced = replace(experiment, request_options={"prior": override})
            assert runnable(replaced, "value")["randomized.unadjusted"].static_refusals == ()
            (row,) = run(experiment, reader, prior=override).readout()
            assert isinstance(row, LiftEstimate)
            assert (row.posterior_estimate is None) == (override is None)
        assert experiment.to_json() == declared
        assert _refused_before_reads(experiment, reader).code == _MISMATCH


@pytest.mark.parametrize(
    ("experiment_id", "code", "context"),
    [
        (
            "checkout-8",
            _MISMATCH,
            {
                "metric": "value",
                "field": "experiment_id",
                "declared": "checkout-7",
                "actual": "checkout-8",
            },
        ),
        (
            None,
            "plan.learned_prior.experiment_unnamed",
            {"metric": "value", "experiment_id": "moments", "declared": "checkout-7"},
        ),
    ],
    ids=["other-experiment", "default-id"],
)
def test_restored_plan_bound_to_another_experiment_refuses_before_reads(
    tmp_path, experiment_id, code, context
):
    import pyarrow.parquet as pq

    path = tmp_path / "moments.parquet"
    source, source_reader = _checkout()
    with source_reader:
        export_moments(source, source_reader, path)
    options = {} if experiment_id is None else {"experiment_id": experiment_id}
    experiment, reader = from_moments(
        pq.read_table(path).to_pylist(), metrics={"value": "mean"}, design=_ALLOCATED, **options
    )
    with reader:
        error = _refused_before_reads(experiment, reader)
    assert (error.code, dict(error.context)) == (code, context)


@pytest.mark.integration
def test_learned_prior_on_the_triggered_population_refuses_before_reads():
    pytest.importorskip("ibis")
    from increment.semantics.models import AnalysisPlan, Definitions, ExperimentMetric
    from tests.analysis_factory import make_binding
    from tests.parity_harness import dataset as ds

    prior = _learned(experiment_id="exp", metric="revenue")
    plan = AnalysisPlan(
        primary=ExperimentMetric(metric="revenue", prior=prior.model_dump(mode="json"))
    )
    payload = ds.definitions_dict(plan=plan, allocation={"control": 0.5, "treatment": 0.5})
    payload["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    payload["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    payload["experiments"][0]["trigger"] = "saw_surface"
    con = ds.duckdb_connection(ds.event_rows(n_per_arm=12))
    experiment, reader = make_binding(con, Definitions.model_validate(payload), experiment="exp")
    triggered = replace(
        experiment, views=(View(view="run", grain="total", population="triggered"),)
    )
    with reader:
        preflight = runnable(triggered, "revenue")["randomized.unadjusted"].static_refusals
        with _reads_fail(), pytest.raises(CodedError) as executed:
            run(triggered, reader)
    expected = ("plan.learned_prior.scope", {"metric": "revenue", "scope": "triggered"})
    assert (executed.value.code, dict(executed.value.context)) == expected
    assert [(refusal.code, dict(refusal.context)) for refusal in preflight] == [expected]
