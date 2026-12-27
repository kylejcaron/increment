"""A pilot some of whose units have no value plans assigned units, on every entry path."""

import warnings
from datetime import UTC, datetime
from functools import partial
from typing import Any, cast

import ibis
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from increment import MetricSpec, from_definitions, from_frame, from_moments
from increment.artifacts import SourceSnapshotEvidence
from increment.declarations import Method
from increment.errors import CodedError, IncrementWarning, InvalidRequestError
from increment.estimation.arm_contract import ArmPlanningProcedure
from increment.power import (
    Baseline,
    achieved_power,
    minimum_detectable_effect,
    required_sample_size,
    segment_pairwise_required_sample_size,
)
from increment.power.core import planned_enclosure
from increment.semantics.artifact import (
    AssignmentCountsRequest,
    ClusterIdentityRequest,
    TriggerMeasureStatsRequest,
    TriggerPopulationRequest,
)
from increment.semantics.models import InferenceSpec
from increment.workflows import export_moments, planning_baseline
from tests.test_analysis_planning_baseline import _republish

UNKNOWN = "analysis.planning_baseline.observed_rate_unknown"
UNIT = np.arange(200)
STORE = UNIT // 4
LATE = STORE >= 40  # their window is not over
BUYS = (UNIT % 2 == 0) & (STORE >= 8)  # eight stores have no unit with a value
TRIGGERED = UNIT % 4 < 2

DEFINITIONS = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - {name: revenue, column: value}
      - {name: enrolled, column: null}
      - {name: exposure, column: null}
      - {name: visit, column: null}
exposures: [{name: assignment, fact: enrolled}, {name: exposure, fact: exposure}]
metrics: [METRIC]
experiments:
  - {name: exp, exposure: assignment, unit: unit_id, start: "2024-01-01T00:00:00",
     control_group: control, plan: {primary: revenue}DESIGN}
"""
AVERAGE = "{name: revenue, type: mean, entity: unit_id, fact: revenue, aggregation: avg_event, window_days: 7}"
TOTAL = AVERAGE.replace("avg_event", "sum")
RATIO = (
    "{name: revenue, type: ratio, entity: unit_id, "
    "numerator: {fact: revenue, aggregation: avg_event, window_days: 7}, "
    "denominator: {fact: visit, aggregation: count, window_days: 7}}"
)
QUANTILE = AVERAGE.replace("mean", "quantile, quantile: 0.5")


def _frame(
    tmp_path, *, missing="skip", clustered=False, replayed=False, **metric: Any
) -> tuple[Any, Any]:
    """One row per unit, that of a unit without a value included."""
    rng = np.random.default_rng(4)
    known = pd.DataFrame(
        {
            "unit": range(400),
            "arm": np.repeat(["control", "treatment"], 200),
            "store": np.r_[STORE, STORE + 50],
            "y": np.where(np.r_[BUYS, BUYS], rng.normal(20.0, 5.0, 400), np.nan),
            "den": 1.0 + rng.integers(0, 3, 400),
            "pre": rng.normal(size=400),
        }
    )
    options: dict[str, Any] = {"name": "revenue", "type": "mean", "value_column": "y", **metric}
    if options["type"] == "ratio":
        del options["value_column"]
    if options["type"] == "conversion":
        known["y"] = known["y"].where(known["y"].isna(), known["y"] > 20.0).astype(float)
    metrics = [MetricSpec(missing=missing, **options)]
    named: dict[str, Any] = {"cluster": "store"} if clustered else {}
    pilot = from_frame(
        known,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=metrics,
        **named,
    )
    if replayed:
        export_moments(*pilot, tmp_path / "moments.parquet")
        rows = pq.read_table(tmp_path / "moments.parquet").to_pylist()
        pilot = from_moments(rows, metrics=metrics, control="control")
    return pilot


def _warehouse(
    tmp_path, *, metric=AVERAGE, design="", artifact=False, replayed=False
) -> tuple[Any, Any]:
    """A log of events, in which a unit without one has no average."""
    rows = []
    for arm in ("control", "treatment"):
        for i, store, late, buys, triggered in zip(UNIT, STORE, LATE, BUYS, TRIGGERED, strict=True):
            start = pd.Timestamp("2024-01-17" if late else "2024-01-01")
            unit = (f"{arm}{i}", arm, "exp", f"{arm}{store}")
            rows.append((*unit, start, "enrolled", None))
            rows.append((*unit, start + pd.Timedelta(days=1), "visit", None))
            if triggered:
                rows.append((*unit, start, "exposure", None))
            if buys:
                rows.append((*unit, start + pd.Timedelta(days=1), "revenue", 10.0 + i % 7))
    rows.append(("other", "control", "exp", "other", pd.Timestamp("2024-01-20"), "revenue", 0.0))
    columns = ["unit_id", "group_id", "experiment_id", "store_id", "ts", "event", "value"]
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pd.DataFrame(rows, columns=columns))
    path = tmp_path / "definitions.yml"
    path.write_text(DEFINITIONS.replace("METRIC", metric).replace("DESIGN", design))
    named: dict[str, Any] = {}
    if "trigger" in design:
        edge = datetime(2024, 1, 20, tzinfo=UTC)
        named["source_snapshot_evidence"] = SourceSnapshotEvidence(edge, {"events": edge})
    pilot = from_definitions(path, con, experiment_name="exp", **named)
    if artifact:
        extensions = []
        if "trigger" in design:
            extensions = [
                TriggerPopulationRequest(trigger_name="exposure"),
                AssignmentCountsRequest(populations=("assigned", "triggered")),
                TriggerMeasureStatsRequest(trigger_name="exposure", metric_names=("revenue",)),
            ]
        if "cluster" in design:
            extensions = [ClusterIdentityRequest(cluster_name="store_id")]
        pilot = _republish(con, path, pilot, extensions)
    if replayed:
        export_moments(*pilot, tmp_path / "moments.parquet")
        rows = pq.read_table(tmp_path / "moments.parquet").to_pylist()
        metrics = [MetricSpec(name="revenue", type="mean")]
        pilot = from_moments(rows, metrics=metrics, control="control")
    return pilot


FRAME, CLUSTERED = BUYS.mean(), {"clustered": True}
EVENTS = BUYS[~LATE].mean()
CLUSTER = ", cluster: store_id"
TRIGGER = ", trigger: exposure"
warehouse = partial(partial, _warehouse)
frame = partial(partial, _frame)

CASES = {
    "frame": (frame(), FRAME),
    "frame-cuped": (frame(decision_method=Method.cuped(covariates="pre")), FRAME),
    "frame-ratio": (frame(type="ratio", numerator="y", denominator="den"), FRAME),
    "frame-conversion": (frame(type="conversion"), FRAME),
    "frame-quantile": (frame(type="quantile", quantile=0.5), FRAME),
    "frame-clusters": (frame(clustered=True), FRAME),
    "frame-zero": (frame(missing="zero"), 1.0),
    "moments": (frame(replayed=True), FRAME),
    "definitions": (warehouse(), EVENTS),
    "definitions-ratio": (warehouse(metric=RATIO), EVENTS),
    "definitions-quantile": (warehouse(metric=QUANTILE), EVENTS),
    "definitions-clusters": (warehouse(design=CLUSTER), EVENTS),
    "definitions-trigger": (warehouse(design=TRIGGER), BUYS[~LATE & TRIGGERED].mean()),
    "definitions-total": (warehouse(metric=TOTAL), 1.0),
    "artifact": (warehouse(artifact=True), EVENTS),
    "artifact-ratio": (warehouse(metric=RATIO, artifact=True), EVENTS),
    "artifact-clusters": (warehouse(design=CLUSTER, artifact=True), EVENTS),
    "artifact-trigger": (
        warehouse(design=TRIGGER, artifact=True),
        BUYS[~LATE & TRIGGERED].mean(),
    ),
    "artifact-total": (warehouse(metric=TOTAL, artifact=True), 1.0),
}


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore::increment.errors.IncrementWarning")
@pytest.mark.parametrize("name", CASES)
def test_a_pilot_plans_the_units_that_it_was_assigned(name, tmp_path):
    build, share = CASES[name]
    pilot = build(tmp_path)
    baseline = planning_baseline(*pilot, "revenue")
    pilot[1].close()
    assert isinstance(baseline, Baseline)
    assert baseline.observed_rate == pytest.approx(share)
    assert baseline.trigger_rate == (TRIGGERED.mean() if "trigger" in name else 1.0)
    everyone = baseline.model_copy(
        update={"observed_rate": 1.0, "trigger_rate": 1.0}
        | ({"avg_cluster_size": 2.0, "cluster_participation": None} if "clusters" in name else {})
    )
    planned = required_sample_size(0.3, baseline).n_per_arm
    alone = required_sample_size(0.3, everyone).n_per_arm
    assert planned * share * baseline.trigger_rate == pytest.approx(alone, abs=2, rel=0.03)
    if "clusters" in name:  # of the stores whose windows are over, eight have no value
        stores = 50 if name.startswith("frame") else 40
        assert baseline.avg_cluster_size == pytest.approx(4.0)
        assert baseline.cluster_participation == pytest.approx(
            np.unique(STORE[BUYS & (STORE < stores)]).size / stores
        )
    if share == 1.0:
        assert "observed_rate" not in baseline.model_dump()


@pytest.mark.integration
@pytest.mark.parametrize("design", [CLUSTER, CLUSTER + TRIGGER], ids=["clusters", "both"])
def test_a_quantile_by_clusters_is_refused_as_its_readout_is(design, tmp_path):
    pilot = _warehouse(tmp_path, metric=QUANTILE, design=design)
    with pytest.raises(CodedError) as refused:
        planning_baseline(*pilot, "revenue")
    pilot[1].close()
    assert refused.value.code == "arm.metric.quantile_cluster"
    assert refused.value.context is not None and refused.value.context["metric"] == "revenue"


@pytest.mark.parametrize(
    ("code", "fields"),
    [
        ("participation_triggered", {"observed_rate": 0.4}),
        ("participation_untriggered", {"cluster_participation": 0.5}),
        ("analyzed_mean", {"observed_rate": 0.1, "cluster_participation": 1.0}),
    ],
)
def test_a_cluster_refusal_names_the_rate_that_was_given(code, fields):
    with pytest.raises(InvalidRequestError) as refused:
        Baseline(mean=20.0, var=400.0, avg_cluster_size=4.0, **fields)
    assert refused.value.code == f"power.baseline.cluster_{code}"
    assert refused.value.context is not None
    assert refused.value.context["observed_rate"] == fields.get("observed_rate", 1.0)


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore::increment.errors.IncrementWarning")
def test_a_source_that_cannot_tell_who_lacks_a_value_says_so(tmp_path):
    pilot = _warehouse(tmp_path, replayed=True)
    with pytest.warns(IncrementWarning) as told:
        baseline = planning_baseline(*pilot, "revenue")
    messages = [one.message for one in told if isinstance(one.message, IncrementWarning)]
    (warning,) = (one for one in messages if one.code == UNKNOWN)
    assert warning.context is not None
    assert isinstance(baseline, Baseline) and baseline.observed_rate == 1.0
    assert warning.context["observed_units"] == (BUYS & ~LATE).sum()
    assert warning.context["assigned_units"] == 200


def test_sources_that_count_everyone_do_not_warn(tmp_path):
    for options in ({}, {"missing": "zero"}):
        pilot = _frame(tmp_path, **options)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            planning_baseline(*pilot, "revenue")


HALF = {"observed_rate": 0.5}


@pytest.mark.parametrize(
    "fields",
    [
        {"mean": 20.0, "var": 400.0},
        {"mean": 20.0, "var": 400.0, "trigger_rate": 0.4},
        {"mean": 20.0, "var": 400.0, "cuped_rho": 0.6},
    ],
    ids=["mean", "trigger", "cuped"],
)
def test_every_solver_counts_units_with_a_value_once(fields):
    everyone, half = Baseline(**fields), Baseline(**fields, **HALF)
    size, twice = (required_sample_size(0.2, one) for one in (everyone, half))
    assert twice.n_per_arm == pytest.approx(2 * size.n_per_arm, abs=2)
    n = size.n_per_arm + size.n_per_arm % 2
    arms = (n, everyone), (2 * n, half)
    known, assigned = (achieved_power(m, 0.2, one).power for m, one in arms)
    assert assigned == pytest.approx(known, rel=1e-6)
    known, assigned = (minimum_detectable_effect(m, one).mde_relative for m, one in arms)
    assert assigned == pytest.approx(known, rel=1e-6)
    analyzed = 0.4 * 0.5 * twice.n_total if "trigger_rate" in fields else None
    assert twice.n_triggered_total == pytest.approx(analyzed, abs=1)


def test_a_conversion_is_planned_on_the_counts_of_units_with_a_value():
    everyone = Baseline.from_proportion(0.1)
    half = everyone.model_copy(update=HALF)
    counted = ArmPlanningProcedure.standard("conversion")
    known, assigned = (
        planned_enclosure(n, 0.5, one, counted).power for n, one in ((400, everyone), (800, half))
    )
    assert assigned == known


def test_looks_and_segments_count_units_with_a_value_too():
    everyone = Baseline(mean=20.0, var=400.0)
    half = everyone.model_copy(update=HALF)
    looks = ArmPlanningProcedure.standard("mean", inference=InferenceSpec(kind="asymptotic_mean"))
    size, twice = (
        required_sample_size(0.2, one, looks, planned_looks=4) for one in (everyone, half)
    )
    assert twice.n_per_arm == pytest.approx(2 * size.n_per_arm, rel=0.01)
    declared = [cast(Any, one.inference_to_declare) for one in (size, twice)]
    declared = [one.expected_decision_sample_size for one in declared]
    assert declared[1] == pytest.approx(declared[0], rel=0.01)  # what the looks will have analyzed
    plain = ArmPlanningProcedure.standard("mean")
    size, twice = (
        segment_pairwise_required_sample_size(0.3, 0.0, 0.5, 0.5, one, plain)
        for one in (everyone, half)
    )
    assert twice.n_per_arm == pytest.approx(2 * size.n_per_arm, abs=4)


def test_a_baseline_saved_before_the_field_still_loads():
    baseline = Baseline(mean=20.0, var=400.0)
    assert Baseline.model_validate_json(baseline.model_dump_json()) == baseline
    assert "observed_rate" not in baseline.model_dump_json()
    half = baseline.model_copy(update=HALF)
    assert Baseline.model_validate_json(half.model_dump_json()) == half
    for wrong in (0.0, 1.5):
        with pytest.raises(InvalidRequestError) as refused:
            Baseline(mean=20.0, var=400.0, observed_rate=wrong)
        assert refused.value.code == "power.baseline.observed_rate"
