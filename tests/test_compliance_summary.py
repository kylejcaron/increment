"""Design-cohort compliance, independent of outcome selection and wire transport."""

import json
import math
import warnings
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any, cast

import narwhals as nw
import pyarrow as pa
import pytest

from increment import View, from_frame, from_moments, readouts, run, runnable
from increment.artifacts import SourceSnapshotEvidence
from increment.errors import CapabilityError, CodedError, IncrementRuntimeWarning, IncrementWarning
from increment.estimation.encouragement import (
    _arm_stats_from_compliance,
    estimate_compliance,
)
from increment.evidence import (
    ComplianceRequest,
    CountEvidence,
    CountsRequest,
    EvidenceScope,
    MomentsRequest,
    evidence_provider,
    request_evidence,
)
from increment.frame import MetricSpec, from_unit_panel, from_unit_summary
from increment.kernel.context import EvidenceExecutionContext
from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec
from increment.semantics.models import MeanMetric
from increment.sources import ComplianceArm, ComplianceSummary, MomentsSource
from increment.workflows import experiment_definition, export_moments
from tests.analysis_factory import bound_source, make_binding, view_readout
from tests.warning_codes import warning_codes


@pytest.mark.integration
def test_shared_capture_normalizes_compliance_estimands_for_run_and_asof(tmp_path):
    import json
    from dataclasses import replace

    from increment import run
    from increment.builders import from_definitions

    (_, warehouse), con = _warehouse_compliance_analysis(
        "retention", unusable_outcome=True, separate_outcome_source=True
    )
    definitions = warehouse._binding.definitions
    path = tmp_path / "definitions.json"
    path.write_text(json.dumps(definitions.model_dump(mode="json")), encoding="utf-8")
    experiment, resolver = from_definitions(path, con, experiment_name="exp", store="none")
    try:
        scopes = (View(view="run", grain="total"), View(view="asof", grain="asof"))
        result = run(
            replace(experiment, views=scopes),
            resolver,
            estimands=["compliance"],
        )
        assert {getattr(cell.identity.scope, "view", None) for cell in result.cells} == {
            "run",
            "asof",
        }
        assert {cell.identity.key.estimand for cell in result.cells} == {"compliance"}
    finally:
        warehouse.close()
        con.disconnect()


def _compliance(source, design, **kwargs):
    return cast(
        ComplianceSummary,
        request_evidence(evidence_provider(source), ComplianceRequest(design=design, **kwargs)),
    )


def _moments(source, metric) -> tuple[dict[str, Any], ...]:
    rows = request_evidence(evidence_provider(source), MomentsRequest(metric))
    assert isinstance(rows, tuple) and all(isinstance(row, dict) for row in rows)
    return tuple(
        {str(key): value for key, value in row.items()} for row in rows if isinstance(row, dict)
    )


def _unit_counts(source):
    evidence = cast(
        CountEvidence,
        request_evidence(evidence_provider(source), CountsRequest("unit")),
    )
    return evidence.unit_counts or evidence.counts


def design(window=None):
    return Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked", window_days=window),
        exclusion_restriction=ExclusionRestriction(justification="Only uptake changes the outcome"),
        one_sided=True,
        min_first_stage_z=0.001,
    )


def witness(order=("full", "drop")):
    rows = []
    for group in ("control", "treatment"):
        for i in range(100):
            d = float(group == "treatment" and i < 50)
            y = 2.0 + (i % 2) + 2 * d
            observed = i < 9 or i == 50
            rows.append(
                {
                    "unit": f"{group}{i}",
                    "arm": group,
                    "clicked": d,
                    "full": y,
                    "drop": y if observed else None,
                }
            )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        source = from_unit_summary(
            pa.Table.from_pylist(rows),
            unit="unit",
            group="arm",
            control="control",
            design=design(),
            metrics=[
                MetricSpec(name=name, type="mean", missing="skip" if name == "drop" else "error")
                for name in order
            ],
            experiment_id="witness",
        )
    # Missing 90/100 units in each arm: equal rates, chi-square 0, so no missing-by-arm warning.
    assert "frame.validation.metric_missing_differs_by_arm" not in warning_codes(rec)
    return source


def compliance_missingness_source(
    *, missing_treatment: bool, missing_control: bool = False, clustered: bool = False
):
    missing = {"treatment": missing_treatment, "control": missing_control}
    rows = []
    for group in ("control", "treatment"):
        for i in range(20):
            rows.append(
                {
                    "unit": f"{group}{i}",
                    "arm": group,
                    "cluster": f"{group}{i // 4}",
                    "clicked": float(group == "treatment" and i < 10),
                    "full": float(2 + (i % 2) + (group == "treatment")),
                    "drop": (
                        None if missing[group] else float(2 + (i % 2) + (group == "treatment"))
                    ),
                }
            )
    table = pa.Table.from_pylist(rows)
    return from_unit_summary(
        table.set_column(
            table.schema.get_field_index("drop"), "drop", table["drop"].cast(pa.float64())
        ),
        unit="unit",
        group="arm",
        control="control",
        design=design(),
        metrics=[
            MetricSpec(name=name, type="mean", missing="skip" if name == "drop" else "error")
            for name in ("full", "drop")
        ],
        experiment_id="compliance-missingness",
        cluster="cluster" if clustered else None,
    )


@pytest.mark.parametrize("metrics", [("drop",), ("full", "drop"), ("drop", "full")])
def test_compliance_only_readout_is_independent_of_outcome_missingness(metrics):
    # Missing 0/20 control vs 20/20 treatment: chi-square 40 on 1 df, p = 2.5e-10 < 0.001.
    with pytest.warns(IncrementWarning) as recorded:
        missing = compliance_missingness_source(missing_treatment=True)
    assert "frame.validation.metric_missing_differs_by_arm" in warning_codes(recorded)
    complete = compliance_missingness_source(missing_treatment=False)

    expected = readouts.run(complete, metrics=metrics, estimands=["compliance"])
    actual = readouts.run(missing, metrics=metrics, estimands=["compliance"])

    assert [(row.estimand, row.metric) for row in actual] == [("compliance", "uptake")]
    observed, oracle = actual[0].require_lift(), expected[0].require_lift()
    assert (observed.value, observed.lb, observed.ub) == pytest.approx(
        (oracle.value, oracle.lb, oracle.ub)
    )
    assert observed.value == pytest.approx(0.5)


@pytest.mark.parametrize("unobserved_arm", ["treatment", "control"])
def test_mixed_outcome_request_reports_unavailable_outcomes(unobserved_arm):
    """Both arms are enrolled, so an outcome no unit of the treatment arm, or of either arm,
    observes leaves its LATE cell unavailable rather than refused, naming the control arm
    first, and the compliance cell still estimates."""
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        source = compliance_missingness_source(
            missing_treatment=True, missing_control=unobserved_arm == "control"
        )
    # Missing 0/20 control vs 20/20 treatment: chi-square 40 on 1 df, p = 2.5e-10 < 0.001.
    assert ("frame.validation.metric_missing_differs_by_arm" in warning_codes(recorded)) == (
        unobserved_arm == "treatment"
    )
    rows = {
        row.estimand: row
        for row in readouts.run(source, metrics=["drop"], estimands=["compliance", "late"])
    }
    assert rows["compliance"].failure_code is None
    assert rows["late"].failure_code == "readout.cell.missing_metric_observations"
    assert (rows["late"].failure_context or {})["unobserved_arm"] == unobserved_arm


def test_compliance_only_control_source_refuses_no_treatment():
    rows = [
        {
            "unit": f"control{i}",
            "arm": "control",
            "clicked": 0.0,
            "full": float(2 + (i % 2)),
            "drop": float(2 + (i % 2)),
        }
        for i in range(20)
    ]
    source = from_unit_summary(
        pa.Table.from_pylist(rows),
        unit="unit",
        group="arm",
        control="control",
        design=design(),
        metrics=[
            MetricSpec(name="full", type="mean"),
            MetricSpec(name="drop", type="mean"),
        ],
        experiment_id="compliance-control-only",
    )

    with pytest.raises(CodedError) as error:
        readouts.run(source, metrics=["drop"], estimands=["compliance"])

    assert error.value.code == "readout.arms.no_treatment"
    assert error.value.context["control_group"] == "control"
    assert error.value.context["observed_arms"] == ("control",)


def _warehouse_compliance_analysis(
    outcome,
    *,
    clustered=False,
    breakout=False,
    unusable_outcome=False,
    triggered=False,
    separate_outcome_source=False,
):
    from increment import AnalysisPlan
    from increment.semantics.models import Definitions
    from tests.parity_harness.cases import (
        _encouragement_defs_dict,
        _encouragement_rows_for_parity,
    )
    from tests.parity_harness.dataset import duckdb_connection

    rows = _encouragement_rows_for_parity()
    for row in rows:
        row["cohort"] = row["user_id"]
    definitions = _encouragement_defs_dict(
        AnalysisPlan(secondaries=[] if outcome is None else ["revenue"])
    )
    if outcome is None:
        definitions["metrics"] = []
    if unusable_outcome:
        definitions["fact_sources"][0]["sql"] = (
            "SELECT * EXCLUDE (revenue), "
            "CASE WHEN event = 'purchase' THEN error('unexpected outcome reduction') "
            "ELSE NULL END AS revenue FROM events"
        )
    if separate_outcome_source:
        source = definitions["fact_sources"][0]
        outcome_fact = next(fact for fact in source["facts"] if fact["name"] == "purchase")
        source["facts"] = [fact for fact in source["facts"] if fact["name"] != "purchase"]
        definitions["fact_sources"].append(
            {**source, "name": "outcome_events", "facts": [outcome_fact]}
        )
    definitions["fact_sources"][0]["properties"] = [
        {"name": "cohort", "column": "cohort", "dtype": "string", "as_of": "static"}
    ]
    experiment = definitions["experiments"][0]
    if triggered:
        definitions["exposures"].append({"name": "activated", "fact": "exposure"})
        experiment["trigger"] = "activated"
    if clustered:
        experiment["cluster"] = "cohort"
    if breakout:
        experiment["breakouts"] = [{"property": "cohort"}]
    if outcome == "ratio":
        definitions["metrics"][0] = {
            "type": "ratio",
            "name": "revenue",
            "entity": "user_id",
            "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 1},
            "denominator": {"fact": "exposure", "aggregation": "count", "window_days": 1},
        }
    elif outcome == "retention":
        definitions["metrics"][0] = {
            "type": "retention",
            "name": "revenue",
            "entity": "user_id",
            "fact": "purchase",
            "threshold_days": 1,
        }
    elif outcome == "percentile":
        definitions["metrics"][0]["winsorization"] = {"upper_percentile": 0.9}
    con = duckdb_connection(rows)
    cutoff = datetime(2030, 1, 1, tzinfo=UTC)
    evidence = SourceSnapshotEvidence(cutoff, {"events": cutoff}) if triggered else None
    return (
        make_binding(
            con,
            Definitions.model_validate(definitions),
            experiment="exp",
            source_snapshot_evidence=evidence,
        ),
        con,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("outcome", "outcome_refusal"),
    [
        ("ratio", "readout.encouragement.cluster_ratio"),
        ("retention", "readout.encouragement.retention"),
        ("percentile", "readout.metric.percentile_winsorization"),
    ],
)
def test_compliance_only_ignores_outcome_configuration(outcome, outcome_refusal):
    from tests.analysis_factory import lift_rows

    if outcome == "retention":
        from tests.capability_consumers_auxiliary import assert_refusal, assert_support
    clustered = outcome == "ratio"
    (analysis_experiment, analysis_resolver), con = _warehouse_compliance_analysis(
        outcome, clustered=clustered
    )
    (oracle_experiment, oracle_resolver), oracle_con = _warehouse_compliance_analysis(
        "mean", clustered=clustered
    )
    try:
        observed = lift_rows(
            view_readout(analysis_experiment, analysis_resolver, estimands=("compliance",))
        )
        expected = lift_rows(
            view_readout(oracle_experiment, oracle_resolver, estimands=("compliance",))
        )[0].require_lift()
        assert [(row.metric, row.estimand) for row in observed] == [("uptake", "compliance")]
        actual = observed[0].require_lift()
        if outcome == "retention":
            daily = view_readout(
                analysis_experiment,
                analysis_resolver,
                View(view="daily", grain="daily"),
                estimands=("compliance",),
            )
            assert daily
            assert {(row.metric, row.estimand) for row in daily} == {("uptake", "compliance")}
            assert_support(
                "encouragement_retention_readouts",
                "compliance_only_definitions_supported",
                observed,
            )
        assert actual.value == pytest.approx(0.5)
        assert (actual.value, actual.lb, actual.ub) == pytest.approx(
            (expected.value, expected.lb, expected.ub)
        )
        with pytest.raises(CodedError) as error:
            view_readout(analysis_experiment, analysis_resolver, estimands=("itt",))
        assert error.value.code == outcome_refusal
        if outcome == "retention":
            assert_refusal(
                "encouragement_retention_readouts",
                "compliance_only_itt_still_refused",
                error.value,
                stage="read",
            )
    finally:
        analysis_resolver.close()
        oracle_resolver.close()
        con.disconnect()
        oracle_con.disconnect()


@pytest.mark.slow
def test_compliance_only_preflight_ignores_retention_configuration(tmp_path):
    import pyarrow.parquet as pq

    (warehouse_experiment, warehouse), con = _warehouse_compliance_analysis("retention")
    path = tmp_path / "retention-moments.parquet"
    try:
        export_moments(warehouse_experiment, warehouse, path)
        declared = cast(Any, experiment_definition(warehouse_experiment, warehouse).design)
        experiment, resolver = from_moments(
            pq.read_table(path).to_pylist(),
            metrics=[MetricSpec(name="revenue", type="retention", threshold_days=1)],
            design=Encouragement(
                control_group="control",
                uptake=declared.uptake,
                one_sided=declared.one_sided,
                exclusion_restriction=declared.exclusion_restriction,
            ),
        )
        requested = replace(experiment, request_options={"estimands": ("compliance",)})

        assert runnable(requested, "revenue")["randomized.unadjusted"].static_refusals == ()
        result = run(requested, resolver)
        assert result.cells
        assert {cell.identity.key.estimand for cell in result.cells} == {"compliance"}
    finally:
        warehouse.close()
        con.disconnect()


@pytest.mark.slow
@pytest.mark.parametrize("triggered", [False, True])
@pytest.mark.parametrize(("outcome", "metrics"), [("mean", None), ("mean", []), (None, None)])
def test_public_compliance_does_not_reduce_unusable_outcomes(triggered, outcome, metrics):
    from tests.analysis_factory import declare_views, lift_rows

    populations = ("assigned", "triggered") if triggered else ("assigned",)
    scopes = tuple(View(view="run", grain="total", population=item) for item in populations)

    def population_rows(experiment: Any, resolver: Any, **options: Any) -> list[Any]:
        result = run(declare_views(experiment, *scopes), resolver, **options)
        return [row for scope in scopes for row in lift_rows(result.readout(scope))]

    (analysis_experiment, analysis_resolver), con = _warehouse_compliance_analysis(
        outcome, unusable_outcome=True, triggered=triggered
    )
    (oracle_experiment, oracle_resolver), oracle_con = _warehouse_compliance_analysis(
        "mean", triggered=triggered
    )
    try:
        observed = population_rows(
            analysis_experiment, analysis_resolver, metrics=metrics, estimands=("compliance",)
        )
        expected = population_rows(oracle_experiment, oracle_resolver, estimands=("compliance",))
        assert [(row.metric, row.estimand, row.analysis_population) for row in observed] == [
            ("uptake", "compliance", population) for population in populations
        ]
        for actual_row, expected_row in zip(observed, expected, strict=True):
            actual, target = actual_row.require_lift(), expected_row.require_lift()
            assert (actual.value, actual.lb, actual.ub) == pytest.approx(
                (target.value, target.lb, target.ub)
            )
            assert actual.value == pytest.approx(0.5)
    finally:
        analysis_resolver.close()
        oracle_resolver.close()
        con.disconnect()
        oracle_con.disconnect()


@pytest.mark.slow
def test_compliance_only_ignores_unusable_outcome_in_separate_shared_sql_source():
    from tests.analysis_factory import lift_rows

    (experiment, resolver), con = _warehouse_compliance_analysis(
        "mean", unusable_outcome=True, separate_outcome_source=True
    )
    try:
        rows = lift_rows(
            view_readout(experiment, resolver, metrics=["revenue"], estimands=("compliance",))
        )
        assert [(row.metric, row.estimand) for row in rows] == [("uptake", "compliance")]
        assert rows[0].require_lift().value == pytest.approx(0.5)
        readout_rows = readouts.run(
            bound_source(resolver), metrics=["revenue"], estimands=("compliance",)
        )
        assert [(row.metric, row.estimand) for row in readout_rows] == [("uptake", "compliance")]
        day_rows = view_readout(
            experiment, resolver, View(view="daily", grain="daily"), estimands=("compliance",)
        )
        assert day_rows
        assert {(row.metric, row.estimand) for row in day_rows} == {("uptake", "compliance")}
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.slow
def test_compliance_only_refuses_declared_segmentation():
    (_, resolver), con = _warehouse_compliance_analysis("mean", breakout=True)
    try:
        with pytest.raises(CodedError) as error:
            readouts.run(bound_source(resolver), estimands=("compliance",), by=("cohort",))
        assert error.value.code == "readout.run.segment_unsupported"
        assert error.value.context["metric"] == "uptake"
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.parametrize("order", [("full", "drop"), ("drop", "full"), ("full",), ("drop",)])
def test_original_order_missingness_and_metric_count_witness(order):
    source = witness(order)
    rows = readouts.run(source, estimands=["compliance", "late"])
    compliance = [row for row in rows if row.estimand == "compliance"]
    assert len(compliance) == 1
    assert compliance[0].require_lift().value == pytest.approx(0.50)
    assert compliance[0].require_lift().lb is not None
    for metric in source.context.metrics:
        arms = {row["group_id"]: row for row in _moments(source, metric)}
        t, c = arms["treatment"], arms["control"]
        first_stage = t["sum_d"] / t["n"] - c["sum_d"] / c["n"]
        assert first_stage == pytest.approx(0.9 if metric.name == "drop" else 0.5)
        itt = t["ref_y"] + t["cy1"] / t["n"] - c["ref_y"] - c["cy1"] / c["n"]
        late = next(
            row
            for row in rows
            if row.metric == metric.name
            and row.estimand == "late"
            and row.value_scale == "absolute"
        )
        assert late.require_lift().value == pytest.approx(itt / first_stage)


def clustered_source():
    rows = []
    pairs = [(2, 0), (4, 1), (7, 5), (12, 11)] * 3
    for group in ("control", "treatment"):
        for g, (size, uptake) in enumerate(pairs):
            for i in range(size):
                d = float(group == "treatment" and i < uptake)
                rows.append(
                    {
                        "unit": f"{group}{g}_{i}",
                        "arm": group,
                        "cluster": f"{group}{g}",
                        "clicked": d,
                        "y": 2 + d + i % 2,
                    }
                )
    source = from_unit_summary(
        pa.Table.from_pylist(rows),
        unit="unit",
        group="arm",
        control="control",
        cluster="cluster",
        design=design(),
        metrics={"y": "mean"},
        experiment_id="unequal",
    )
    return source, pairs


def test_unequal_correlated_cluster_sizes_have_member_weighted_variance():
    source, pairs = clustered_source()
    summary = _compliance(source, design())
    t = summary.arm("treatment")
    assert t is not None
    k = len(pairs)
    n = sum(size for size, _ in pairs)
    rate = sum(uptake for _, uptake in pairs) / n
    scores = [uptake - rate * size for size, uptake in pairs]
    oracle = sum((score - sum(scores) / k) ** 2 for score in scores) / (k - 1) / k / (n / k) ** 2
    assert rate != pytest.approx(sum(uptake / size for size, uptake in pairs) / k)
    assert t.n_units == n
    with pytest.warns(IncrementRuntimeWarning) as rec:
        result = estimate_compliance(summary, design()).results[0]
    assert "estimation.engine.small_total_clusters" in warning_codes(rec)
    from scipy.stats import t as student_t

    # The control uptake is constant, so the reference dof is k - 1.
    critical = student_t.isf(0.025, k - 1)
    lift = result.require_lift()
    assert lift.lb is not None and lift.ub is not None
    assert lift.value == pytest.approx(rate)
    assert (lift.ub - lift.lb) / 2 == pytest.approx(critical * math.sqrt(oracle), rel=1e-12)
    assert lift.lb == pytest.approx(rate - critical * math.sqrt(oracle))
    assert lift.ub == pytest.approx(rate + critical * math.sqrt(oracle))


@pytest.mark.parametrize("clustered", [False, True])
def test_portable_compliance_is_independent_of_missing_outcomes(tmp_path, clustered):
    import pyarrow.parquet as pq

    from tests.analysis_factory import lift_rows

    # Missing 0/20 control vs 20/20 treatment. Unclustered: chi-square 40 on 1 df, p = 2.5e-10.
    # Clustered: the check is not run, so no warning, while the account keeps unit counts.
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        source = compliance_missingness_source(missing_treatment=True, clustered=clustered)
    assert warning_codes(recorded).count("frame.validation.metric_missing_differs_by_arm") == (
        0 if clustered else 1
    )
    (skipped,) = [metric for metric in source.context.metrics if metric.name == "drop"]
    account = source.missing_value_account(skipped)
    assert dict(account.observed_by_arm) == {"control": 20, "treatment": 0}
    complete = compliance_missingness_source(missing_treatment=False, clustered=clustered)
    path = tmp_path / "moments.parquet"
    source.export_moments(path)
    experiment, resolver = from_moments(
        pq.read_table(path).to_pylist(),
        metrics=[MetricSpec(name="drop", missing="skip")],
        design=design(),
    )
    try:
        with pytest.warns(IncrementRuntimeWarning) if clustered else nullcontext():
            expected = readouts.run(complete, metrics=["drop"], estimands=["compliance"])[0]
            actual = lift_rows(
                view_readout(experiment, resolver, metrics=["drop"], estimands=["compliance"])
            )[0]
        observed, oracle = actual.require_lift(), expected.require_lift()
        assert (observed.value, observed.lb, observed.ub) == pytest.approx(
            (oracle.value, oracle.lb, oracle.ub)
        )
        assert observed.value == pytest.approx(0.5)
        assert actual.reference_kind == expected.reference_kind
        assert actual.reference_df == expected.reference_df
    finally:
        resolver.close()


def test_summary_freezes_nested_callers_and_canonicalizes_arms():
    arms = [ComplianceArm("treatment", 20, 10), ComplianceArm("control", 20, 0)]
    summary = ComplianceSummary("s", "clicked", 7, True, None, None, cast(Any, arms))
    arms.clear()
    assert tuple(arm.group_id for arm in summary.arms) == ("control", "treatment")
    payload = cast(Any, summary.to_wire())
    copy = ComplianceSummary.from_wire(payload, study_id="s")
    payload["arms"][0]["uptake_total"] = 20
    assert copy == summary
    with pytest.raises(FrozenInstanceError):
        cast(Any, summary.arms[0]).uptake_total = 20
    with pytest.raises(FrozenInstanceError):
        cast(Any, summary).arms = ()


@pytest.mark.parametrize(
    "change",
    [
        {"n_units": 1.5},
        {"n_units": True},
        {"uptake_total": float("nan")},
        {"uptake_total": 21},
        {"ref_uptake": 0.0},
        {"n_clusters": 2},
    ],
)
def test_malformed_arm_state_is_coded(change):
    payload: dict[str, Any] = {"group_id": "t", "n_units": 20, "uptake_total": 10, **change}
    with pytest.raises(CodedError):
        ComplianceArm(**payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("ref_uptake", 100.0),
        ("cluster_uptake2", -1.0),
        ("cluster_cross", 1000000.0),
        ("cluster_size1", None),
        ("n_clusters", 2.5),
    ],
)
def test_inconsistent_centered_families_refuse(field, value):
    arm = _compliance(clustered_source()[0], design()).arm("treatment")
    assert arm is not None
    with pytest.raises(CodedError):
        replace(arm, **{field: value})


def test_nonzero_reference_residuals_survive_conversion_and_wire():
    # Cluster values U=(0,1,5), M=(2,4,7), references deliberately away from means.
    t = ComplianceArm("treatment", 13, 6, 3, 1.0, 3.0, 17.0, 2.0, 7.0, 29.0, 20.0)
    c = ComplianceArm("control", 13, 0, 3, 0.0, 0.0, 0.0, 2.0, 7.0, 29.0, 0.0)
    summary = ComplianceSummary("s", "clicked", None, True, "g", None, (t, c))
    restored = ComplianceSummary.from_wire(summary.to_wire(), study_id="s")
    restored_arm = restored.arm("treatment")
    assert restored_arm is not None
    stats = _arm_stats_from_compliance(restored_arm, study_id="s", cluster="g")
    assert (stats.cx1, stats.cden1, stats.cxden) == (3.0, 7.0, 20.0)
    assert stats.mean_x() == 2.0
    assert stats.mean_den() == pytest.approx(13 / 3)


def test_duplicate_arms_and_design_window_mismatch_refuse():
    arm = ComplianceArm("control", 20, 0)
    with pytest.raises(CodedError) as error:
        ComplianceSummary("s", "clicked", 7, True, None, None, (arm, arm))
    assert error.value.code == "source.compliance_summary.duplicate_arms"
    with pytest.raises(TypeError):
        cast(Any, error.value.context)["duplicates"] = ()
    summary = _compliance(witness(), design())
    with pytest.raises(CodedError) as mismatch:
        estimate_compliance(summary, design(7))
    assert mismatch.value.code == "source.compliance_summary.design_mismatch"


@pytest.mark.parametrize(
    "corruption",
    [
        "partial_rows",
        "null_payload",
        "conflict",
        "duplicate_key",
        "duplicate_arm",
        "wrong_version",
        "wrong_boolean",
    ],
)
def test_malformed_current_cube_refuses_at_construction(tmp_path, corruption):
    import pyarrow.parquet as pq

    source = witness()
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["compliance_summary"])
    if corruption == "partial_rows":
        del rows[0]["compliance_summary"]
    elif corruption == "null_payload":
        for row in rows:
            row["compliance_summary"] = None
    elif corruption == "conflict":
        payload["window_days"] = 7
        rows[0]["compliance_summary"] = payload
    elif corruption == "duplicate_key":
        rows[0]["compliance_summary"] = '{"version":1,"version":1}'
    else:
        if corruption == "duplicate_arm":
            payload["arms"].append(payload["arms"][0])
        elif corruption == "wrong_version":
            payload["version"] = 2
        else:
            payload["one_sided"] = "false"
        for row in rows:
            row["compliance_summary"] = payload
    with pytest.raises(CodedError):
        MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())


def test_legacy_cube_refusal_is_distinct_from_malformed_state(tmp_path):
    import pyarrow.parquet as pq

    source = witness()
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        del row["compliance_summary"]
    legacy = MomentsSource(
        rows, metrics=source.context.metrics, study_id="witness", design=design()
    )
    with pytest.raises(CapabilityError) as error:
        legacy.compliance_summary(design())
    assert error.value.code == "source.compliance_summary.legacy_uptake_state"


def test_panel_asof_excludes_future_enrollment_and_out_of_window_uptake():
    start = date(2025, 1, 1)
    rows = []
    for group in ("control", "treatment"):
        for i, click in enumerate((-1, 0, 6, 7)):
            for day in range(-1, 10):
                rows.append(
                    {
                        "unit": f"{group}{i}",
                        "arm": group,
                        "ds": start + timedelta(days=day),
                        "exposed": start,
                        "clicked": float(group == "treatment" and day == click),
                        "y": 1.0,
                    }
                )
    rows.extend(
        {
            "unit": "future",
            "arm": "treatment",
            "ds": start + timedelta(days=day),
            "exposed": start + timedelta(days=9),
            "clicked": 0.0,
            "y": 1.0,
        }
        for day in range(10)
    )
    source = from_unit_panel(
        pa.Table.from_pylist(rows),
        unit="unit",
        group="arm",
        control="control",
        date="ds",
        exposure_date="exposed",
        design=design(7),
        metrics={"y": "mean"},
    )
    for day, expected in [(0, 0.25), (5, 0.25), (6, 0.5), (7, 0.5)]:
        arm = _compliance(source, design(7), as_of=start + timedelta(days=day)).arm("treatment")
        assert arm is not None
        assert arm.n_units == 4
        assert arm.uptake_total / arm.n_units == expected


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_panel_compliance_invalid_as_of_has_serializable_axis_refusal(backend):
    import copy
    import pickle
    from collections.abc import MutableMapping
    from operator import setitem

    import polars as pl

    table = pa.Table.from_pylist(
        [
            {"unit": group, "arm": group, "ds": 0, "exposed": -1, "clicked": 1.0, "y": 1.0}
            for group in ("control", "treatment")
        ]
    )
    frame: Any = {"pandas": table.to_pandas(), "polars": pl.from_arrow(table), "pyarrow": table}[
        backend
    ]
    source = from_unit_panel(
        frame,
        unit="unit",
        group="arm",
        date="ds",
        exposure_date="exposed",
        control="control",
        design=design(2),
        metrics={"y": "mean"},
    )
    for as_of, issue in (
        (2**63, "out_of_range"),
        (float("nan"), "unparseable"),
        (date(2026, 1, 1), "wrong_kind"),
    ):
        with pytest.raises(CodedError) as raised:
            _compliance(source, design(2), as_of=as_of, completed_windows_only=True)
        refusal = raised.value
        assert refusal.code == "source.panel.as_of"
        assert refusal.context["axis_kind"] == "numeric"
        assert refusal.context["issue"] == issue
        expected_value = (
            "nan" if issue == "unparseable" else repr(as_of) if issue == "wrong_kind" else as_of
        )
        assert refusal.context["value"] == expected_value
        for restored in (copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
            assert (restored.code, dict(restored.context)) == (refusal.code, dict(refusal.context))
            with pytest.raises(TypeError):
                setitem(cast(MutableMapping[str, object], restored.context), "issue", "changed")
    summary = _compliance(source, design(2), as_of=2**63 - 1, completed_windows_only=True)
    assert {arm.group_id: (arm.n_units, arm.uptake_total) for arm in summary.arms} == {
        "control": (1, 1.0),
        "treatment": (1, 1.0),
    }


def test_cube_snapshots_caller_owned_nested_compliance_payload(tmp_path):
    import pyarrow.parquet as pq

    source = witness()
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["compliance_summary"])
    for row in rows:
        row["compliance_summary"] = payload
    cube = MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())
    expected = _compliance(cube, design())
    payload["arms"][1]["uptake_total"] = 90
    payload["arms"].clear()
    assert _compliance(cube, design()) == expected
    assert estimate_compliance(expected, design()).results[0].require_lift().value == pytest.approx(
        0.5
    )


@pytest.mark.parametrize(
    "as_of", [date(2025, 1, 7), datetime(2025, 1, 7), 7, 7.5, "day_7", "2025-01-07"]
)
def test_asof_identity_survives_standalone_wire(as_of):
    summary = replace(_compliance(witness(), design()), as_of=as_of)
    assert ComplianceSummary.from_wire(summary.to_wire(), study_id="witness") == summary


@pytest.mark.parametrize(
    "labels",
    [
        (datetime(2025, 1, 1), datetime(2025, 1, 2), datetime(2025, 1, 10)),
        (-1, 2, 10),
        (-1.5, 2.5, 10.5),
        ("d-1", "d2", "d10"),
        ("2025-01-01", "2025-01-02", "2025-01-10"),
    ],
)
@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("path", ["analysis", "readouts"])
@pytest.mark.integration
def test_panel_asof_compliance_preserves_day_axis_identity_and_order(labels, backend, path):
    rows = [
        {
            "unit": f"{group}{unit}",
            "arm": group,
            "exposed": labels[0],
            "ds": day,
            "clicked": float(group == "treatment" and unit < (index + 1) * 5),
            "y": 2.0 + unit % 2,
        }
        for group in ("control", "treatment")
        for unit in range(20)
        for index, day in enumerate(labels)
    ]
    frame = nw.from_native(pa.Table.from_pylist(list(reversed(rows))))
    native = frame.to_native() if backend == "pyarrow" else getattr(frame, f"to_{backend}")()
    source = from_unit_panel(
        native,
        unit="unit",
        group="arm",
        date="ds",
        control="control",
        design=design(),
        metrics={"y": "mean"},
        exposure_date="exposed",
    )
    experiment, resolver = from_frame(
        native,
        shape="panel",
        unit="unit",
        group="arm",
        date="ds",
        design=design(),
        metrics={"y": "mean"},
        exposure_date="exposed",
    )
    estimands = ["compliance", "itt"]
    results = (
        view_readout(experiment, resolver, View(view="asof", grain="asof"), estimands=estimands)
        if path == "analysis"
        else readouts.asof_lift(source, estimands=estimands)
    )
    compliance = {
        row.ds: row.require_lift().value for row in results if row.estimand == "compliance"
    }
    assert compliance == pytest.approx(dict(zip(labels, (0.25, 0.5, 0.75), strict=True)))
    assert list(compliance) == list(labels)
    for result in results:
        assert type(result).model_validate_json(result.model_dump_json()) == result
    if path == "analysis":
        exported = (
            nw.from_native(cast(Any, results).to_frame(backend=backend)).get_column("ds").to_list()
        )
        assert list(dict.fromkeys(exported)) == list(labels)
    for day in labels:
        summary = _compliance(source, design(), as_of=day)
        assert summary.as_of == day
        assert type(summary.as_of) is type(day)
        arm = summary.arm("treatment")
        assert arm is not None and arm.n_units == 20


@pytest.mark.parametrize("corruption", ["count", "missing_arm", "extra_arm"])
def test_cube_rejects_compliance_assignment_population_disagreement(tmp_path, corruption):
    import pyarrow.parquet as pq

    source = witness(("full",))
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["assignment_counts"])
    if corruption == "count":
        payload["treatment"] += 1
    elif corruption == "missing_arm":
        del payload["treatment"]
    else:
        payload["extra"] = 100
    for row in rows:
        row["assignment_counts"] = payload
    with pytest.raises(CodedError) as error:
        MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())
    assert error.value.code == "source.compliance_summary.invalid_state"


def test_uncut_clustered_cube_without_assignment_counts_reports_compliance_clusters(tmp_path):
    import pyarrow.parquet as pq

    source, _pairs = clustered_source()
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        row["assignment_counts"] = None
    cube = MomentsSource(rows, metrics=source.context.metrics, study_id="unequal", design=design())
    expected = {arm.group_id: arm.n_clusters for arm in _compliance(source, design()).arms}
    assert cube.cluster_counts() == expected


def test_cut_clustered_cube_without_assignment_counts_refuses_cluster_counts(tmp_path):
    import pyarrow.parquet as pq

    source, _pairs = clustered_source()
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["compliance_summary"])
    payload["observation_cutoff"] = "2025-01-09T00:00:00+00:00"
    for row in rows:
        row["compliance_summary"] = payload
        row["assignment_counts"] = None
    cube = MomentsSource(rows, metrics=source.context.metrics, study_id="unequal", design=design())
    with pytest.raises(CodedError) as error:
        cube.cluster_counts()
    assert error.value.code == "evidence.cluster_unavailable"


def test_cube_allows_special_assignment_counts_outside_compliance(tmp_path):
    import pyarrow.parquet as pq

    from increment.sources import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL

    source = witness(("full",))
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["assignment_counts"])
    payload.update({MIXED_ASSIGNMENT_LABEL: 2, UNASSIGNED_LABEL: 3})
    for row in rows:
        row["assignment_counts"] = payload
    cube = MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())
    assert _compliance(cube, design()) == _compliance(source, design())
    assert _unit_counts(cube) == payload


@pytest.mark.parametrize("labels", [(2, 10, 12), ("day_2", "day_10", "day_12")])
def test_panel_compliance_day_axis_respects_staggered_enrollment_and_window(labels):
    rows = [
        {
            "unit": f"{group}{unit}",
            "arm": group,
            "ds": day,
            "exposed": labels[0] if unit < 2 else labels[1],
            "clicked": float(
                group == "treatment" and index == (0 if unit == 0 else 2 if unit == 1 else 1)
            ),
            "y": 1.0,
        }
        for group in ("control", "treatment")
        for unit in range(4)
        for index, day in enumerate(labels)
        if unit < 2 or index >= 1
    ]
    source = from_unit_panel(
        pa.Table.from_pylist(rows),
        unit="unit",
        group="arm",
        date="ds",
        control="control",
        design=design(9),
        metrics={"y": "mean"},
        exposure_date="exposed",
    )
    for day, count, uptake in zip(labels, (2, 4, 4), (1, 3, 3), strict=True):
        arm = _compliance(source, design(9), as_of=day).arm("treatment")
        assert arm is not None
        assert (arm.n_units, arm.uptake_total) == (count, uptake)


def test_cube_rejects_valid_compliance_arm_with_wrong_member_count(tmp_path):
    import pyarrow.parquet as pq

    source = witness(("full",))
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["compliance_summary"])
    payload["arms"][1]["n_units"] += 1
    for row in rows:
        row["compliance_summary"] = payload
    with pytest.raises(CodedError) as error:
        MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())
    assert error.value.code == "source.compliance_summary.invalid_state"


def test_uncut_cube_rejects_compliance_cohort_below_enrolled_counts(tmp_path):
    import pyarrow.parquet as pq

    source = witness(("full",))
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["compliance_summary"])
    assert "observation_cutoff" not in payload
    payload["arms"][1]["n_units"] -= 1
    for row in rows:
        row["compliance_summary"] = payload
    with pytest.raises(CodedError) as error:
        MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())
    assert error.value.code == "source.compliance_summary.invalid_state"


@pytest.mark.parametrize("cutoff", ["2025-01-01T00:00:00", "not-a-timestamp", 1735689600])
def test_cube_rejects_malformed_compliance_observation_cutoff(tmp_path, cutoff):
    import pyarrow.parquet as pq

    source = witness(("full",))
    path = tmp_path / "cube.parquet"
    source.export_moments(path)
    rows = pq.read_table(path).to_pylist()
    payload = json.loads(rows[0]["compliance_summary"])
    payload["observation_cutoff"] = cutoff
    for row in rows:
        row["compliance_summary"] = payload
    with pytest.raises(CodedError) as error:
        MomentsSource(rows, metrics=source.context.metrics, study_id="witness", design=design())
    assert error.value.code == "source.compliance_summary.invalid_state"


@pytest.mark.parametrize("axis", ["date", "datetime", "numeric", "structured"])
@pytest.mark.parametrize("path", ["analysis", "readouts"])
@pytest.mark.parametrize("outcome_window", [3, 5])
def test_completed_compliance_excludes_open_staggered_cohorts(axis, path, outcome_window):

    def label(day):
        if axis == "structured":
            return f"day_{day}"
        if axis == "numeric":
            return day
        start = date(2025, 1, 1) if axis == "date" else datetime(2025, 1, 1)
        return start + timedelta(days=day)

    rows = [
        {
            "unit": f"{group}{cohort}{i}",
            "arm": group,
            "ds": label(day),
            "exposed": label(cohort),
            "clicked": float(group == "treatment" and day == cohort + 2 and (cohort > 0 or i < 10)),
            "y": 1.0 + i % 2,
        }
        for group in ("control", "treatment")
        for cohort in (0, 2)
        for i in range(20)
        for day in range(cohort, 7)
    ]
    table = pa.Table.from_pylist(rows)
    source = from_unit_panel(
        table,
        unit="unit",
        group="arm",
        date="ds",
        control="control",
        exposure_date="exposed",
        design=design(3),
        metrics=[MetricSpec(name="y", type="mean", window_days=outcome_window)],
    )
    if path == "analysis":
        experiment, resolver = from_frame(
            table,
            shape="panel",
            unit="unit",
            group="arm",
            date="ds",
            design=design(3),
            exposure_date="exposed",
            metrics=[MetricSpec(name="y", type="mean", window_days=outcome_window)],
        )
        results = view_readout(
            experiment,
            resolver,
            View(view="asof", grain="asof", completion_policy=True),
            estimands=["compliance"],
        )
    else:
        results = readouts.asof_lift(source, estimands=["compliance"], completed_windows_only=True)
    compliance = {row.ds: row for row in results if row.estimand == "compliance"}
    assert set(compliance) == {label(day) for day in range(3, 7)}
    for day, expected in ((3, 0.5), (4, 0.5), (5, 0.75), (6, 0.75)):
        assert compliance[label(day)].require_lift().value == pytest.approx(expected)
        assert compliance[label(day)].inference == "fixed"
        summary = _compliance(source, design(3), as_of=label(day), completed_windows_only=True)
        arm = summary.arm("treatment")
        assert arm is not None and arm.n_units == (20 if day < 5 else 40)


@pytest.mark.parametrize("window,as_of", [(None, 3), (3, None)])
def test_completed_compliance_requires_bounded_window_and_asof(window, as_of):
    source = from_unit_panel(
        pa.Table.from_pylist(
            [
                {"unit": group, "arm": group, "ds": 0, "exposed": 0, "clicked": 0.0, "y": 1.0}
                for group in ("control", "treatment")
            ]
        ),
        unit="unit",
        group="arm",
        date="ds",
        control="control",
        design=design(window),
        metrics={"y": "mean"},
        exposure_date="exposed",
    )
    with pytest.raises(CodedError) as error:
        _compliance(source, design(window), as_of=as_of, completed_windows_only=True)
    assert error.value.code == "source.compliance_summary.completed_window_required"


@pytest.mark.parametrize("strong_design", [True, False])
@pytest.mark.parametrize("estimands", [["late"], ["compliance", "late"]])
@pytest.mark.parametrize("order", [("full", "y"), ("y", "full")])
def test_late_suppression_uses_outcome_cohort(strong_design, estimands, order):
    declared = design().model_copy(update={"min_first_stage_z": 2.0})
    rows = [
        {
            "unit": f"{group}{i}",
            "arm": group,
            "clicked": float(group == "treatment" and i < (50 if strong_design else 3)),
            "y": (2.0 + i % 2 if (i >= 50 if strong_design else i < 3) else None),
            "full": 2.0 + i % 2,
        }
        for group in ("control", "treatment")
        for i in range(100)
    ]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        source = from_unit_summary(
            pa.Table.from_pylist(rows),
            unit="unit",
            group="arm",
            control="control",
            design=declared,
            metrics=[
                MetricSpec(name=name, type="mean", missing="skip" if name == "y" else "error")
                for name in order
            ],
        )
    # Both arms observe the same units (missing 50/100 or 97/100 in each), so chi-square is 0.
    assert "frame.validation.metric_missing_differs_by_arm" not in warning_codes(rec)
    results = readouts.run(source, estimands=estimands)
    # The skip metric's LATE rows state its observed population.
    assert {
        row.population is not None
        for row in results
        if row.metric == "y" and row.estimand == "late"
    } == {True}
    late = [row for row in results if row.estimand == "late"]
    estimates = [row for row in late if row.failure_code is None]
    failed = [row for row in late if row.failure_code is not None]
    expected_estimate = "full" if strong_design else "y"
    expected_weak = "y" if strong_design else "full"
    assert {row.metric for row in estimates} == {expected_estimate}
    assert {row.metric for row in failed} == {expected_weak}
    (weak_late,) = failed
    assert weak_late.failure_code == "estimation.encouragement.late.weak_first_stage"
    assert weak_late.failure_context is not None
    assert weak_late.failure_context["group_id"] == "treatment"
    assert weak_late.lift is None
    # The failure carries the weak metric's own cohort first stage, not the design-level one.
    assert weak_late.failure_context["first_stage_estimate"] == pytest.approx(
        0.0 if strong_design else 0.03
    )
    design_rows = [row for row in results if row.metric == "uptake"]
    assert len(design_rows) == int("compliance" in estimands)
    assert all("late suppressed" not in (row.note or "") for row in design_rows)


def _public_compliance_frame():
    """Two control and two treatment units; only treatment uptake differs."""
    rows = [
        {"unit": "c0", "arm": "control", "clicked": 0.0, "out": 1.0},
        {"unit": "c1", "arm": "control", "clicked": 0.0, "out": 2.0},
        {"unit": "t0", "arm": "treatment", "clicked": 0.0, "out": 3.0},
        {"unit": "t1", "arm": "treatment", "clicked": 1.0, "out": 4.0},
    ]
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(justification="only uptake moves the outcome"),
        one_sided=True,
        min_first_stage_z=0.001,
    )
    return from_frame(
        pa.Table.from_pylist(rows),
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[MetricSpec(name="out", type="mean")],
        design=design,
        uptake="clicked",
        experiment_id="compliance_selector",
    )


def test_compliance_only_refuses_unknown_explicit_metric_before_pruning():
    experiment, reader = _public_compliance_frame()
    with pytest.raises(CodedError) as caught:
        run(experiment, reader, metrics=["outt"], estimands=["compliance"])
    assert caught.value.code == "facade.analysis_config.unknown_metric_declared"


def test_compliance_only_keeps_declared_or_omitted_selector_without_outcome_reads():
    experiment, reader = _public_compliance_frame()
    for result in (
        run(experiment, reader, estimands=["compliance"]),
        run(experiment, reader, estimands=["compliance"], metrics=["out"]),
    ):
        cells = {cell.identity.key.estimand: cell for cell in result.cells}
        assert set(cells) == {"compliance"}
        assert cells["compliance"].identity.key.metric == "uptake"


def test_mixed_request_without_outcomes_refuses_before_empty_results():
    experiment, reader = _public_compliance_frame()
    with pytest.raises(CodedError) as caught:
        run(experiment, reader, metrics=[], estimands=["itt", "compliance"])
    assert caught.value.code == "readout.encouragement.outcome_required"
    assert caught.value.context["available_estimands"] == ("compliance",)


def test_asof_mixed_request_without_outcomes_refuses_before_partial_results():
    from tests.analysis_factory import held_source

    rows = [
        {
            "user_id": "c1",
            "variant": "control",
            "day": "2026-01-01",
            "exposed_on": "2026-01-01",
            "revenue": 2.0,
            "clicked": 0.0,
        },
        {
            "user_id": "c2",
            "variant": "control",
            "day": "2026-01-01",
            "exposed_on": "2026-01-01",
            "revenue": 4.0,
            "clicked": 0.0,
        },
        {
            "user_id": "t1",
            "variant": "treatment",
            "day": "2026-01-01",
            "exposed_on": "2026-01-01",
            "revenue": 6.0,
            "clicked": 1.0,
        },
        {
            "user_id": "t2",
            "variant": "treatment",
            "day": "2026-01-01",
            "exposed_on": "2026-01-01",
            "revenue": 8.0,
            "clicked": 0.0,
        },
    ]
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment only moves revenue via uptake"
        ),
    )
    experiment, reader = from_frame(
        pa.Table.from_pylist(rows),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        metrics={"revenue": "mean"},
        design=design,
        uptake="clicked",
        exposure_date="exposed_on",
    )
    source: Any = held_source(reader)
    try:
        with pytest.raises(CodedError) as caught:
            readouts.asof_lift(source, metrics=[], estimands=["itt", "compliance"])
        assert caught.value.code == "readout.encouragement.outcome_required"
        assert caught.value.context["available_estimands"] == ("compliance",)
        compliance_only = readouts.asof_lift(source, metrics=[], estimands=["compliance"])
        assert {row.estimand for row in compliance_only} == {"compliance"}
    finally:
        reader.close()


def test_day_axis_lift_identification_refuses_outcome_free_mixed_request():
    from increment.estimation.encouragement import validate_day_axis_lift_identification

    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment only moves revenue via uptake"
        ),
    )
    with pytest.raises(CodedError) as caught:
        validate_day_axis_lift_identification(design, ("itt", "compliance"), ())
    assert caught.value.code == "readout.encouragement.outcome_required"
    assert caught.value.context["available_estimands"] == ("compliance",)


@pytest.mark.integration
@pytest.mark.parametrize("coherence", ["captured", "live"])
def test_mixed_request_refuses_across_views_before_evidence_reads(coherence, monkeypatch):
    (experiment, resolver), con = _warehouse_compliance_analysis("retention")
    source = bound_source(resolver)

    def fail_on_read(*args, **kwargs):
        raise AssertionError("run() read evidence before refusing the mixed request")

    for name in (
        "moments",
        "compliance_summary",
        "validate_populations",
        "validate_scope_capture",
        "readout_snapshot",
        "evidence_scope_streams",
        "evidence_scope_breakout_streams",
        "evidence_scope_covariate_streams",
    ):
        monkeypatch.setattr(source, name, fail_on_read)
    scopes = (View(view="run", grain="total"), View(view="asof", grain="asof"))
    try:
        with pytest.raises(CodedError) as caught:
            run(
                replace(experiment, views=scopes),
                resolver,
                metrics=[],
                estimands=["itt", "compliance"],
                coherence=coherence,
            )
        assert caught.value.code == "readout.encouragement.outcome_required"
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.integration
def test_mixed_request_with_exploratory_outcome_is_not_refused_as_outcome_free(tmp_path):
    import json

    from increment.builders import from_definitions

    (_, warehouse), con = _warehouse_compliance_analysis("retention")
    try:
        payload = warehouse._binding.definitions.model_dump(mode="json")
        payload["metrics"].append(
            {
                "type": "mean",
                "name": "extra",
                "entity": "user_id",
                "fact": "purchase",
                "window_days": 1,
            }
        )
        path = tmp_path / "definitions.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        experiment, resolver = from_definitions(path, con, experiment_name="exp", store="none")
        result = run(
            experiment,
            resolver,
            metrics=[],
            exploratory_metrics=["extra"],
            estimands=["itt", "compliance"],
        )
        keys = {(cell.identity.key.estimand, cell.identity.key.metric) for cell in result.cells}
        assert ("itt", "extra") in keys
        assert {estimand for estimand, _ in keys} == {"itt", "compliance"}
    finally:
        warehouse.close()
        con.disconnect()


def test_mixed_request_with_declared_outcome_keeps_compliance_and_itt():
    experiment, reader = _public_compliance_frame()
    result = run(experiment, reader, metrics=["out"], estimands=["itt", "compliance"])
    estimands = {cell.identity.key.estimand for cell in result.cells}
    assert estimands == {"itt", "compliance"}
    compliance = next(cell for cell in result.cells if cell.identity.key.estimand == "compliance")
    assert compliance.identity.key.metric == "uptake"


def _panel_compliance_frame(views):
    """A panel where only treatment uptake moves revenue; views are set on the declaration."""
    rows = [
        {
            "user_id": unit,
            "variant": arm,
            "day": "2026-01-01",
            "exposed_on": "2026-01-01",
            "clicked": clicked,
            "revenue": revenue,
        }
        for unit, arm, clicked, revenue in (
            ("c1", "control", 0.0, 2.0),
            ("c2", "control", 0.0, 4.0),
            ("t1", "treatment", 1.0, 6.0),
            ("t2", "treatment", 0.0, 8.0),
        )
    ]
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment only moves revenue via uptake"
        ),
    )
    experiment, reader = from_frame(
        pa.Table.from_pylist(rows),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        metrics={"revenue": "mean"},
        design=design,
        uptake="clicked",
        exposure_date="exposed_on",
    )
    return replace(experiment, views=views), reader


def test_asof_compliance_only_refuses_undeclared_metric_object_on_panel():
    experiment, reader = _panel_compliance_frame((View(view="asof", grain="asof"),))
    ghost = MeanMetric(type="mean", name="ghost", entity="user_id", fact="revenue", window_days=1)
    try:
        with pytest.raises(CodedError) as caught:
            run(experiment, reader, metrics=[ghost], estimands=["compliance"])
        assert caught.value.code == "facade.analysis_config.unknown_metric_declared"
    finally:
        reader.close()


def test_asof_supplied_context_refuses_mixed_request_without_outcomes():
    experiment, reader = _panel_compliance_frame((View(view="asof", grain="asof"),))
    with reader:
        context = EvidenceExecutionContext(
            evidence_provider(reader._source),
            EvidenceScope(
                metrics=tuple(reader._source.context.metrics),
                configs=tuple(reader._source.context.configs),
                execution=True,
            ),
            run_id="asof-mixed-supplied-context",
        )
        context.open()
        try:
            with pytest.raises(CodedError) as caught:
                run(
                    experiment,
                    reader,
                    metrics=[],
                    estimands=["itt", "compliance"],
                    execution_context=context,
                )
        finally:
            context.close()
    assert caught.value.code == "readout.encouragement.outcome_required"


def test_asof_lift_without_exclusion_refuses_with_a_code_runnable_predicts():
    rows = [
        {"unit": "c0", "arm": "control", "clicked": 0.0, "out": 1.0},
        {"unit": "c1", "arm": "control", "clicked": 0.0, "out": 2.0},
        {"unit": "t0", "arm": "treatment", "clicked": 0.0, "out": 3.0},
        {"unit": "t1", "arm": "treatment", "clicked": 1.0, "out": 4.0},
    ]
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        min_first_stage_z=0.001,
    )
    experiment, reader = from_frame(
        pa.Table.from_pylist(rows),
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[MetricSpec(name="out", type="mean")],
        design=design,
        uptake="clicked",
        experiment_id="asof_exclusion_parity",
    )
    experiment = replace(experiment, views=(View(view="asof", grain="asof"),))
    try:
        predicted = {
            refusal.code
            for runnable_cell in runnable(experiment, "out").values()
            for refusal in runnable_cell.static_refusals
        }
        with pytest.raises(CodedError) as caught:
            run(experiment, reader)
    finally:
        reader.close()
    assert caught.value.code in predicted


@pytest.mark.integration
def test_mixed_request_with_exploratory_outcome_across_views_is_not_refused(tmp_path):
    import json

    from increment.builders import from_definitions

    (_, warehouse), con = _warehouse_compliance_analysis("retention")
    try:
        payload = warehouse._binding.definitions.model_dump(mode="json")
        payload["metrics"].append(
            {
                "type": "mean",
                "name": "extra",
                "entity": "user_id",
                "fact": "purchase",
                "window_days": 1,
            }
        )
        path = tmp_path / "definitions.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        experiment, resolver = from_definitions(path, con, experiment_name="exp", store="none")
        views = (View(view="run", grain="total"), View(view="asof", grain="asof"))
        result = run(
            replace(experiment, views=views),
            resolver,
            metrics=[],
            exploratory_metrics=["extra"],
            estimands=["itt", "compliance"],
        )
        keys = {(cell.identity.key.estimand, cell.identity.key.metric) for cell in result.cells}
        assert ("itt", "extra") in keys
        assert ("compliance", "uptake") in keys
    finally:
        warehouse.close()
        con.disconnect()
