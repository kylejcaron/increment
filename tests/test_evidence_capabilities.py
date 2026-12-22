from __future__ import annotations

import copy
import datetime as dt
import pickle
from contextlib import contextmanager
from typing import Any, cast

import pyarrow as pa
import pytest

from increment import (
    Method,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_unit_day_artifact,
    workflows,
)
from increment.artifacts import publish_unit_day_artifact
from increment.evidence import (
    ComplianceRequest,
    ComplianceSeriesRequest,
    ComplianceSummary,
    CountEvidence,
    CountsRequest,
    EvidenceScopeResult,
    MomentRows,
    MomentsRequest,
    UnitRowsRequest,
    evidence_provider,
    request_evidence,
)
from increment.workflows import export_moments, metrics
from tests.analysis_factory import bind_pair, declare_views, held_source, lift_rows, view_readout
from tests.source_conformance import (
    exposed_unit_panel_table,
    switchback_analysis,
    unit_day_artifact_analysis,
    unit_panel_table,
    unit_summary_table,
)


class _ForwardingProvider:
    def __init__(self, source, *, evidence=None):
        self.source = source
        self._evidence_override = evidence
        self.scope_calls = 0

    @property
    def evidence(self):
        return self.source.evidence if self._evidence_override is None else self._evidence_override

    @property
    def context(self):
        return self.source.context

    def moments(self, request):
        return evidence_provider(self.source).moments(request)

    def unit_rows(self, request):
        return evidence_provider(self.source).unit_rows(request)

    def method_fit(self, request):
        return evidence_provider(self.source).method_fit(request)

    def breakout_method_moments(self, request):
        return evidence_provider(self.source).breakout_method_moments(request)

    def compliance(self, request):
        return evidence_provider(self.source).compliance(request)

    def compliance_series(self, request):
        return evidence_provider(self.source).compliance_series(request)

    def counts(self, request):
        return evidence_provider(self.source).counts(request)

    def capture_sequential(self, request):
        return evidence_provider(self.source).capture_sequential(request)

    @contextmanager
    def _scoped_source(self, request):
        with evidence_provider(self.source).scope(request).source as scoped:
            yield type(self)(scoped, evidence=self._evidence_override)

    def scope(self, request):
        self.scope_calls += 1
        return EvidenceScopeResult(self._scoped_source(request), request)

    @contextmanager
    def readout_execution(self):
        yield

    @contextmanager
    def readout_snapshot(self, **_kwargs):
        yield self.source

    def close(self):
        return None


class _ReadGuardProvider(_ForwardingProvider):
    def _fail_read(self, request):
        raise AssertionError("unsupported request performed an evidence read")

    moments = _fail_read
    unit_rows = _fail_read
    method_fit = _fail_read
    breakout_method_moments = _fail_read
    compliance = _fail_read
    compliance_series = _fail_read
    counts = _fail_read
    capture_sequential = _fail_read


@pytest.mark.parametrize(
    ("constructor", "kind", "operations"),
    [
        (
            "summary",
            "unit_summary",
            {"export_moments", "unit_counts", "readout_snapshot"},
        ),
        ("panel", "unit_panel", {"export_moments", "unit_counts", "readout_snapshot"}),
    ],
)
def test_public_frame_constructors_declare_evidence(constructor, kind, operations) -> None:
    if constructor == "summary":
        analysis = from_frame(
            unit_summary_table(),
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
        )
    else:
        analysis = from_frame(
            unit_panel_table(),
            shape="panel",
            unit="user_id",
            group="variant",
            date="ds",
            control="control",
            metrics={"revenue": "mean"},
        )

    source = cast("Any", held_source(analysis[1]))
    evidence = source.evidence
    assert evidence.capture == "snapshot"
    assert evidence.operations == operations
    assert pickle.loads(pickle.dumps(evidence)) == evidence
    assert copy.deepcopy(evidence) == evidence
    analysis[1].close()


def test_switchback_declares_no_arm_moment_grains() -> None:
    analysis = switchback_analysis()
    source = cast("Any", held_source(analysis[1]))

    evidence = source.evidence
    assert evidence.kind == "switchback"
    assert evidence.grains == frozenset()
    assert evidence.breakouts == ()
    assert evidence.shape is None
    assert evidence.operations == frozenset()
    assert evidence.unit_rows is False
    assert evidence.raw_outcomes is False
    assert evidence.method_fit == "none"
    assert evidence.compliance_axis == "none"
    assert evidence.count_grains == frozenset()
    assert evidence.populations == frozenset({"assigned"})
    assert evidence.sequential_capture == "none"
    assert evidence.scalar is None
    assert evidence.available_covariates is None
    assert source.contrast_stats(source.metrics[0]) is not None
    analysis[1].close()


@pytest.mark.parametrize(
    ("constructor", "expected"),
    [
        (
            "summary",
            {
                "kind": "unit_summary",
                "capture": "snapshot",
                "grains": frozenset({"total"}),
                "breakouts": (),
                "shape": "unit_summary",
                "operations": frozenset({"export_moments", "unit_counts", "readout_snapshot"}),
                "unit_rows": True,
                "raw_outcomes": True,
                "method_fit": "local",
                "compliance_axis": "none",
                "count_grains": frozenset({"unit"}),
                "populations": frozenset({"assigned"}),
                "sequential_capture": "none",
                "scalar_covariate_grains": None,
                "available_covariates": frozenset({"user_id", "segment", "variant", "revenue"}),
            },
        ),
        (
            "panel",
            {
                "kind": "unit_panel",
                "capture": "snapshot",
                "grains": frozenset({"total", "daily", "asof"}),
                "breakouts": ("segment",),
                "shape": "unit_panel",
                "operations": frozenset({"export_moments", "unit_counts", "readout_snapshot"}),
                "unit_rows": True,
                "raw_outcomes": False,
                "method_fit": "local",
                "compliance_axis": "asof",
                "count_grains": frozenset({"unit"}),
                "populations": frozenset({"assigned"}),
                "sequential_capture": "asof",
                "scalar_covariate_grains": frozenset({"total"}),
                "available_covariates": frozenset(
                    {"user_id", "segment", "ds", "variant", "revenue", "exposed_on"}
                ),
            },
        ),
        (
            "panel_without_exposure_date",
            {
                "kind": "unit_panel",
                "capture": "snapshot",
                "grains": frozenset({"total"}),
                "breakouts": ("segment",),
                "shape": "unit_panel",
                "operations": frozenset({"export_moments", "unit_counts", "readout_snapshot"}),
                "unit_rows": True,
                "raw_outcomes": False,
                "method_fit": "local",
                "compliance_axis": "total",
                "count_grains": frozenset({"unit"}),
                "populations": frozenset({"assigned"}),
                "sequential_capture": "asof",
                "scalar_covariate_grains": frozenset({"total"}),
                "available_covariates": frozenset(
                    {"user_id", "segment", "ds", "variant", "revenue"}
                ),
            },
        ),
    ],
)
def test_frame_evidence_matches_baseline(constructor, expected) -> None:
    if constructor == "summary":
        analysis = from_frame(
            unit_summary_table(),
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
            breakouts=(),
        )
    else:
        table = unit_panel_table()
        options: dict[str, Any] = {}
        if constructor == "panel":
            table = table.append_column(
                "exposed_on", pa.array([dt.date(2026, 1, 1)] * table.num_rows)
            )
            options["exposure_date"] = "exposed_on"
        analysis = from_frame(
            table,
            shape="panel",
            unit="user_id",
            group="variant",
            date="ds",
            control="control",
            metrics={"revenue": "mean"},
            breakouts=("segment",),
            **options,
        )
    source = cast("Any", held_source(analysis[1]))
    evidence = source.evidence

    assert evidence.kind == expected["kind"]
    assert evidence.grains == expected["grains"]
    assert evidence.breakouts == expected["breakouts"]
    assert evidence.shape == expected["shape"]
    assert evidence.operations == expected["operations"]
    assert evidence.capture == expected["capture"]
    assert evidence.unit_rows == expected["unit_rows"]
    assert evidence.raw_outcomes == expected["raw_outcomes"]
    assert evidence.method_fit == expected["method_fit"]
    assert evidence.compliance_axis == expected["compliance_axis"]
    assert evidence.count_grains == expected["count_grains"]
    assert evidence.populations == expected["populations"]
    assert evidence.sequential_capture == expected["sequential_capture"]
    assert evidence.available_covariates == expected["available_covariates"]
    scalar = evidence.scalar
    assert scalar is not None
    assert scalar.bindings is None
    assert scalar.moments_only is False
    assert scalar.recipe_fixed is False
    assert scalar.recipe_configs == ()
    assert scalar.anonymous_metrics == frozenset()
    assert scalar.method_evidence is True
    assert scalar.breakout_evidence is True
    assert scalar.covariate_grains == expected["scalar_covariate_grains"]
    analysis[1].close()


def test_declared_panel_grains_match_moment_behavior() -> None:
    experiment, resolver = from_frame(
        exposed_unit_panel_table(),
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
        breakouts=("segment",),
        exposure_date="exposed_on",
    )
    source = cast("Any", held_source(resolver))
    metric = source.context.metrics[0]

    for grain in source.evidence.grains:
        rows = request_evidence(
            evidence_provider(source), MomentsRequest(metric, grain=grain, by=("segment",))
        )
        assert isinstance(cast(MomentRows, rows), tuple)
    resolver.close()


def test_restricted_summary_breakout_declaration_matches_baseline() -> None:
    experiment, resolver = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
        breakouts=["segment"],
    )
    source = cast("Any", held_source(resolver))
    breakout = source.summary_breakout_source
    assert breakout is not None
    evidence = breakout.evidence
    assert evidence.kind == "breakout"
    assert evidence.grains == frozenset({"total"})
    assert evidence.breakouts == ("segment",)
    assert evidence.shape == "unit_panel"
    assert evidence.operations == frozenset({"export_moments", "unit_counts", "readout_snapshot"})
    with breakout.readout_snapshot(metrics=(), population="assigned") as scoped:
        assert scoped.evidence.kind == "breakout"
    assert evidence.unit_rows is True
    assert evidence.raw_outcomes is False
    assert evidence.method_fit == "local"
    assert evidence.compliance_axis == "asof"
    assert evidence.count_grains == frozenset({"unit"})
    assert evidence.populations == frozenset({"assigned"})
    assert evidence.sequential_capture == "none"
    assert evidence.scalar is not None
    assert evidence.scalar.bindings is None
    assert evidence.scalar.moments_only is False
    assert evidence.scalar.recipe_fixed is False
    assert evidence.scalar.recipe_configs == ()
    assert evidence.scalar.anonymous_metrics == frozenset()
    assert evidence.scalar.method_evidence is False
    assert evidence.scalar.breakout_evidence is True
    assert evidence.scalar.covariate_grains == frozenset({"total"})
    assert evidence.available_covariates == frozenset(
        {"__summary_day__", "revenue", "segment", "user_id", "variant"}
    )
    resolver.close()


@pytest.mark.integration
def test_definitions_and_pinned_sources_match_baseline(seeded_con, seeded_defs) -> None:
    from increment.errors import CapabilityError
    from increment.overlap import InteractionHistory, InteractionTable, prepare_interactions
    from tests.capability_consumers_auxiliary import assert_refusal

    experiment, resolver = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    source = cast("Any", held_source(resolver))
    evidence = source.evidence

    assert evidence.kind == "definitions"
    assert evidence.grains == frozenset({"total", "daily", "asof"})
    assert evidence.breakouts == ("country",)
    assert evidence.shape is None
    assert evidence.operations == frozenset(
        {
            "allocation_history",
            "breakout_source",
            "breakout_sources",
            "breakout_summaries",
            "dashboard_group_data",
            "day_source",
            "exploratory_source",
            "export_moments",
            "factor_summaries",
            "materialize",
            "moments_source",
            "panel_sql",
            "readout_execution",
            "readout_snapshot",
            "sitewide_evidence",
            "summary_sql",
            "triggered_counts",
            "triggered_source",
            "unit_counts",
        }
    )
    assert evidence.unit_rows is True
    assert evidence.raw_outcomes is True
    assert evidence.method_fit == "warehouse"
    assert evidence.compliance_axis == "none"
    assert evidence.count_grains == frozenset({"unit", "assignment"})
    assert evidence.populations == frozenset({"assigned"})
    assert evidence.sequential_capture == "asof"
    assert evidence.scalar is not None
    assert evidence.scalar.bindings is None
    assert evidence.scalar.moments_only is False
    assert evidence.scalar.recipe_fixed is False
    assert evidence.scalar.recipe_configs == ()
    assert evidence.scalar.anonymous_metrics == frozenset()
    assert evidence.scalar.method_evidence is True
    assert evidence.scalar.breakout_evidence is True
    assert evidence.scalar.covariate_grains is None
    assert evidence.available_covariates is None
    assert "interaction_history" not in evidence.operations
    cutoff = dt.datetime(2026, 1, 23, tzinfo=dt.UTC)
    history = InteractionHistory(
        "shared-history",
        "user_id",
        **{
            role: InteractionTable(("missing", "main", role), cutoff - dt.timedelta(days=30))
            for role in ("eligibility", "decisions", "deliveries", "archives")
        },
    )
    with pytest.raises(CapabilityError) as public_unavailable:
        prepare_interactions(experiment, resolver, history=history, cutoff=cutoff)
    assert public_unavailable.value.code == "evidence.operation_unavailable"
    assert public_unavailable.value.context["requested"] == "interaction_history"
    assert_refusal(
        "automatic-interaction-preparation",
        "definitions-other",
        public_unavailable.value,
        stage="prepare",
    )

    metric = source.context.metrics[0]
    with source.readout_snapshot(metrics=(metric,), population="assigned") as pinned:
        assert pinned.evidence == evidence
    with pytest.raises(CapabilityError):
        source.triggered_source()
    cast(Any, resolver).close()


@pytest.mark.integration
def test_artifact_facade_evidence_matches_retained_methods(tmp_path) -> None:
    analysis = unit_day_artifact_analysis(tmp_path)
    source = cast("Any", held_source(analysis[1]))
    evidence = source.evidence
    metric = source.context.metrics[0]

    assert evidence.unit_rows is True
    assert evidence.raw_outcomes is True
    assert evidence.method_fit == "warehouse"
    assert evidence.count_grains == frozenset({"unit", "assignment", "triggered"})
    assert request_evidence(evidence_provider(source), UnitRowsRequest(metric)) is not None
    assert (
        request_evidence(evidence_provider(source), UnitRowsRequest(metric, outcome_stage="raw"))
        is not None
    )
    assert request_evidence(evidence_provider(source), CountsRequest(kind="unit"))
    assert request_evidence(evidence_provider(source), CountsRequest(kind="assignment"))
    assert request_evidence(evidence_provider(source), CountsRequest(kind="triggered"))
    triggered = source.triggered_source()
    assert triggered.evidence.populations == frozenset({"triggered"})
    analysis[1].close()


@pytest.mark.integration
def test_artifact_without_trigger_extension_declares_assigned_only(tmp_path) -> None:
    from tests.test_unit_day_artifact_facade import _published

    connection, native, context, store, reference = _published()
    experiment, resolver = from_unit_day_artifact(store, reference, expected_context=context)
    source = cast("Any", held_source(resolver))

    assert source.evidence.populations == frozenset({"assigned"})
    assert "triggered_source" not in source.evidence.operations
    resolver.close()
    native[1].close()
    connection.disconnect()


@pytest.mark.integration
def test_triggered_wrapper_capabilities_match_its_methods(tmp_path) -> None:
    from increment.errors import CapabilityError
    from tests.source_conformance import definitions_source

    source, _ = definitions_source(tmp_path, trigger=True)
    triggered = source.triggered_source()
    metric = triggered.context.metrics[0]
    evidence = triggered.evidence

    assert evidence.unit_rows is True
    assert evidence.raw_outcomes is True
    assert evidence.method_fit == "warehouse"
    assert evidence.count_grains == frozenset({"unit"})
    assert evidence.populations == frozenset({"triggered"})
    assert evidence.sequential_capture == "none"
    assert evidence.operations == frozenset({"readout_execution", "readout_snapshot"})
    assert evidence.scalar is not None
    assert evidence.scalar.method_evidence is True
    assert evidence.scalar.breakout_evidence is False
    assert (
        request_evidence(
            evidence_provider(triggered),
            UnitRowsRequest(metric, population="triggered"),
        )
        is not None
    )
    assert (
        request_evidence(
            evidence_provider(triggered),
            UnitRowsRequest(metric, outcome_stage="raw", population="triggered"),
        )
        is not None
    )
    assert request_evidence(
        evidence_provider(triggered), CountsRequest(kind="unit", population="triggered")
    )
    with pytest.raises(CapabilityError):
        request_evidence(
            evidence_provider(triggered), CountsRequest(kind="cluster", population="triggered")
        )
    source.close()


@pytest.mark.integration
def test_wrappers_refuse_undeclared_grains_before_delegating(tmp_path, monkeypatch) -> None:
    from increment.errors import CapabilityError
    from tests.source_conformance import definitions_source

    source, _ = definitions_source(tmp_path, trigger=True)
    triggered = source.triggered_source()
    metric = triggered.context.metrics[0]
    baseline_rows = cast(
        MomentRows, request_evidence(evidence_provider(source), MomentsRequest(metric))
    )
    original_moments = type(source).moments
    reads = 0

    def counted_moments(self, *args, **kwargs):
        nonlocal reads
        reads += 1
        return original_moments(self, *args, **kwargs)

    monkeypatch.setattr(type(source), "moments", counted_moments)
    try:
        for grain in ("daily", "asof"):
            with pytest.raises(CapabilityError) as raised:
                request_evidence(evidence_provider(triggered), MomentsRequest(metric, grain=grain))
            assert raised.value.code == "evidence.grain_unavailable"
            assert reads == 0

        with pytest.raises(CapabilityError) as raised:
            request_evidence(
                evidence_provider(triggered),
                MomentsRequest(metric, method=Method(name="unadjusted"), by=("not_declared",)),
            )
        assert raised.value.code == "evidence.breakout_unavailable"
        assert reads == 0
        day_source = source.day_source(metrics=(metric,))
        for malformed_source, malformed in (
            (day_source, MomentsRequest(metric, grain="asof", method=Method(name="unadjusted"))),
            (
                source,
                MomentsRequest(
                    metric, method=Method(name="unadjusted"), completed_windows_only=True
                ),
            ),
        ):
            with pytest.raises(CapabilityError) as single:
                request_evidence(evidence_provider(malformed_source), malformed)
            assert single.value.code == (
                "evidence.grain_unavailable"
                if malformed.grain == "asof"
                else "evidence.operation_unavailable"
            )
        assert reads == 0

        total_rows = cast(
            MomentRows,
            request_evidence(
                evidence_provider(triggered), MomentsRequest(metric, population="triggered")
            ),
        )
        assert total_rows == baseline_rows
        assert reads == 1
        assert triggered.evidence.sql_grains == frozenset()
        with pytest.raises(CapabilityError) as raised:
            triggered.sql(grain="daily")
        assert raised.value.code == "evidence.operation_unavailable"
    finally:
        source.close()

    experiment, resolver = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
        breakouts=("segment",),
    )
    breakout = cast("Any", held_source(resolver)).summary_breakout_source
    assert breakout is not None
    with pytest.raises(CapabilityError) as raised:
        request_evidence(
            evidence_provider(breakout),
            MomentsRequest(breakout.context.metrics[0], grain="daily", by=("segment",)),
        )
    assert raised.value.code == "evidence.grain_unavailable"
    assert request_evidence(
        evidence_provider(breakout),
        MomentsRequest(breakout.context.metrics[0], grain="total", by=("segment",)),
    )
    resolver.close()


def test_breakout_moment_source_requires_exactly_its_dimension() -> None:
    from increment.errors import CapabilityError
    from tests.source_conformance import breakout_moments_source

    source = breakout_moments_source()
    with pytest.raises(CapabilityError) as raised:
        request_evidence(
            evidence_provider(source),
            MomentsRequest(source.context.metrics[0]),
        )
    assert raised.value.code == "evidence.breakout_unavailable"
    assert raised.value.context["requested"] == ()
    source.close()


@pytest.mark.integration
def test_triggered_cluster_declaration_matches_cluster_counts(tmp_path) -> None:
    analysis = _triggered_analysis(tmp_path, cluster=True)
    source = cast("Any", held_source(analysis[1]))
    triggered = source.triggered_source()

    assert triggered.evidence.count_grains == frozenset({"unit", "cluster"})
    assert cast(
        CountEvidence,
        request_evidence(
            evidence_provider(triggered), CountsRequest(kind="cluster", population="triggered")
        ),
    ).counts == {"control": 1, "treatment": 1}
    analysis[1].close()
    from tests.source_conformance import definitions_source

    source, _ = definitions_source(tmp_path, trigger=True)
    triggered = source.triggered_source()
    metric = triggered.context.metrics[0]
    evidence = triggered.evidence

    assert evidence.unit_rows is True
    assert evidence.raw_outcomes is True
    assert evidence.method_fit == "warehouse"
    assert evidence.count_grains == frozenset({"unit"})
    assert evidence.sequential_capture == "none"
    assert evidence.operations == frozenset({"readout_execution", "readout_snapshot"})
    assert evidence.scalar is not None
    assert evidence.scalar.method_evidence is True
    assert evidence.scalar.breakout_evidence is False
    assert (
        request_evidence(
            evidence_provider(triggered), UnitRowsRequest(metric, population="triggered")
        )
        is not None
    )
    assert (
        request_evidence(
            evidence_provider(triggered),
            UnitRowsRequest(metric, outcome_stage="raw", population="triggered"),
        )
        is not None
    )
    assert request_evidence(
        evidence_provider(triggered), CountsRequest(kind="unit", population="triggered")
    )
    source.close()


@pytest.mark.parametrize("constructor", ["summary", "panel", "breakout"])
def test_call_time_covariate_preflight_keeps_its_code(constructor) -> None:
    import pyarrow as pa

    from increment.estimation.engine import Method
    from increment.estimators import InvalidRequestError

    if constructor == "summary":
        frame = unit_summary_table().append_column("pre", pa.array(["not numeric"] * 8))
        analysis = from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
            breakouts=("segment",),
        )
    else:
        table = exposed_unit_panel_table()
        frame = table.append_column("pre", pa.array(["not numeric"] * table.num_rows))
        analysis = from_frame(
            frame,
            shape="panel",
            unit="user_id",
            group="variant",
            date="ds",
            control="control",
            metrics={"revenue": "mean"},
            breakouts=("segment",),
            exposure_date="exposed_on",
        )

    method = Method.cuped(covariates="pre")
    with pytest.raises(InvalidRequestError) as raised:
        if constructor == "panel":
            view_readout(*analysis, View(view="daily", grain="daily"), decision_method=method)
        elif constructor == "breakout":
            view_readout(
                *analysis, View(view="breakout", grain="total"), sensitivity_methods=(method,)
            )
        else:
            view_readout(*analysis, decision_method=method)
    assert raised.value.code == "frame.validation.covariate_not_numeric"
    analysis[1].close()


def test_undeclared_custom_source_refuses_with_the_shared_code() -> None:
    from increment.estimators import CapabilityError
    from increment.readouts import daily, run

    experiment, resolver = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    source = cast("Any", held_source(resolver))

    legacy = cast("Any", _ForwardingProvider(source))
    try:
        assert run(legacy) == view_readout(experiment, resolver)
        assert legacy.scope_calls == 1
        with pytest.raises(CapabilityError) as raised:
            daily(legacy)
        assert raised.value.code == "evidence.grain_unavailable"
        assert set(raised.value.context) == {"constructor", "requested", "offered", "route"}
    finally:
        resolver.close()


def test_undeclared_custom_source_keeps_raw_outcomes_and_unit_rows() -> None:
    from increment.readouts import run

    experiment, resolver = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[{"name": "revenue", "winsorization": {"upper_percentile": 0.75}}],
    )
    source = cast("Any", held_source(resolver))

    legacy = cast("Any", _ForwardingProvider(source))
    try:
        baseline = view_readout(experiment, resolver)
        estimate = next(iter(baseline)).model_dump()
        assert estimate["abs_diff"] == pytest.approx(2.375)
        assert estimate["abs_lb"] == pytest.approx(0.21680716886679186)
        assert estimate["abs_ub"] == pytest.approx(4.726397841615909)
        assert estimate["winsor_upper_bound"] == pytest.approx(5.25)
        assert run(legacy) == baseline
        assert legacy.scope_calls == 1
        metric = metrics(experiment, resolver)[0]
        import pyarrow as pa

        legacy_rows = request_evidence(evidence_provider(legacy), UnitRowsRequest(metric))
        source_rows = request_evidence(evidence_provider(source), UnitRowsRequest(metric))
        assert isinstance(legacy_rows, pa.Table) and isinstance(source_rows, pa.Table)
        assert legacy_rows.to_pylist() == source_rows.to_pylist()
    finally:
        resolver.close()


def test_scalar_covariate_grain_declaration_matches_day_axis_behavior() -> None:
    import pyarrow as pa

    from increment.estimation.engine import Method
    from increment.estimators import InvalidRequestError

    rows = exposed_unit_panel_table().to_pylist()
    frame = pa.Table.from_pylist([{**row, "pre": float(int(row["user_id"][1:]))} for row in rows])
    experiment, resolver = from_frame(
        frame,
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
        exposure_date="exposed_on",
    )
    source = cast("Any", held_source(resolver))
    evidence = source.evidence
    assert evidence.scalar is not None
    assert evidence.scalar.covariate_grains == frozenset({"total"})
    method = Method.cuped(covariates="pre")

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment, resolver, View(view="daily", grain="daily"), decision_method=method
        )
    assert raised.value.code == "estimation.cuped.arm_no_covariate"
    assert view_readout(experiment, resolver, decision_method=method)
    resolver.close()


def test_moments_loader_declaration_matches_baseline(tmp_path) -> None:
    import pyarrow.parquet as pq

    from increment.errors import CapabilityError

    producer_experiment, producer_resolver = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    path = tmp_path / "moments.parquet"
    export_moments(producer_experiment, producer_resolver, path)
    rows = pq.read_table(path).to_pylist()
    producer_resolver.close()

    analysis_experiment, analysis_resolver = from_moments(
        rows, metrics={"revenue": "mean"}, control="control"
    )
    source = cast("Any", held_source(analysis_resolver))
    evidence = source.evidence
    assert evidence.kind == "moments"
    assert evidence.grains == frozenset({"total"})
    assert evidence.breakouts == ()
    assert evidence.shape is None
    assert evidence.operations == frozenset({"unit_counts"})
    assert evidence.unit_rows is False
    assert evidence.raw_outcomes is False
    assert evidence.method_fit == "none"
    assert evidence.compliance_axis == "none"
    assert evidence.count_grains == frozenset({"unit"})
    assert evidence.populations == frozenset({"assigned"})
    assert evidence.sequential_capture == "none"
    assert evidence.scalar is not None
    assert evidence.scalar.bindings is None
    assert evidence.scalar.moments_only is True
    assert evidence.scalar.recipe_fixed is False
    assert evidence.scalar.recipe_configs == ()
    assert evidence.scalar.anonymous_metrics == frozenset({"revenue"})
    assert evidence.scalar.method_evidence is True
    assert evidence.scalar.breakout_evidence is False
    assert evidence.scalar.covariate_grains is None
    assert evidence.available_covariates is None
    with pytest.raises(CapabilityError) as raised:
        request_evidence(evidence_provider(source), UnitRowsRequest(source.context.metrics[0]))
    assert getattr(raised.value, "code", None) == "evidence.unit_rows_unavailable"
    analysis_resolver.close()


@pytest.mark.parametrize("constructor", ["summary", "panel"])
def test_frame_row_and_raw_outcome_capabilities_match_methods(constructor) -> None:
    import pyarrow as pa

    from increment.errors import CapabilityError

    summary_frame = unit_summary_table().append_column("pre", pa.array([1.0] * 8))
    panel_table = unit_panel_table()
    panel_frame = panel_table.append_column("pre", pa.array([1.0] * panel_table.num_rows))
    if constructor == "summary":
        analysis = from_frame(
            summary_frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
        )
        raw_supported = True
    else:
        analysis = from_frame(
            panel_frame,
            shape="panel",
            unit="user_id",
            group="variant",
            date="ds",
            control="control",
            metrics={"revenue": "mean"},
        )
        raw_supported = False
    source = cast("Any", held_source(analysis[1]))
    metric = source.context.metrics[0]
    evidence = source.evidence
    assert evidence.unit_rows is True
    assert request_evidence(evidence_provider(source), UnitRowsRequest(metric)) is not None
    assert evidence.raw_outcomes is raw_supported
    if raw_supported:
        assert (
            request_evidence(
                evidence_provider(source), UnitRowsRequest(metric, outcome_stage="raw")
            )
            is not None
        )
    else:
        with pytest.raises(CapabilityError) as raised:
            request_evidence(
                evidence_provider(source), UnitRowsRequest(metric, outcome_stage="raw")
            )
        assert raised.value.code == "evidence.raw_outcomes_unavailable"
    analysis[1].close()


def test_frame_counts_and_compliance_axes_match_methods() -> None:
    from increment.errors import CapabilityError

    summary_experiment, summary_resolver = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    summary_source = cast("Any", held_source(summary_resolver))
    assert summary_source.evidence.count_grains == frozenset({"unit"})
    assert request_evidence(evidence_provider(summary_source), CountsRequest(kind="unit"))
    with pytest.raises(CapabilityError) as summary_cluster:
        summary_source.cluster_counts()
    assert summary_cluster.value.code == "evidence.cluster_unavailable"
    with pytest.raises(CapabilityError) as summary_dates:
        summary_source.compliance_dates()
    assert summary_dates.value.code == "source.frame.compliance_asof"
    summary_resolver.close()

    panel_experiment, panel_resolver = from_frame(
        exposed_unit_panel_table(),
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
        exposure_date="exposed_on",
    )
    panel_source = cast("Any", held_source(panel_resolver))
    assert panel_source.evidence.count_grains == frozenset({"unit"})
    assert request_evidence(evidence_provider(panel_source), CountsRequest(kind="unit"))
    with pytest.raises(CapabilityError) as panel_cluster:
        panel_source.cluster_counts()
    assert panel_cluster.value.code == "evidence.cluster_unavailable"
    assert panel_source.evidence.compliance_axis == "asof"
    assert panel_source.compliance_dates()
    panel_resolver.close()


@pytest.mark.parametrize("constructor", ["summary", "panel"])
def test_local_method_fit_uses_declared_unit_rows(constructor) -> None:
    import pyarrow as pa

    from increment.estimation.engine import Method

    rows = unit_summary_table().to_pylist()
    if constructor == "summary":
        frame = pa.Table.from_pylist(
            [{**row, "pre": float(index)} for index, row in enumerate(rows)]
        )
        analysis = from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
        )
    else:
        rows = unit_panel_table().to_pylist()
        frame = pa.Table.from_pylist(
            [{**row, "pre": float(int(row["user_id"][1:]))} for row in rows]
        )
        analysis = from_frame(
            frame,
            shape="panel",
            unit="user_id",
            group="variant",
            date="ds",
            control="control",
            metrics={"revenue": "mean"},
        )
    source = cast("Any", held_source(analysis[1]))
    assert source.evidence.method_fit == "local"
    assert view_readout(*analysis, decision_method=Method.cuped(covariates="pre"))
    analysis[1].close()


@pytest.mark.integration
def test_sql_source_declares_only_methods_it_serves() -> None:
    from increment.errors import CapabilityError
    from tests.source_conformance import sql_totals_source

    source = sql_totals_source()
    evidence = source.evidence
    metric = source.context.metrics[0]
    assert evidence.unit_rows is False
    assert evidence.raw_outcomes is False
    assert request_evidence(evidence_provider(source), CountsRequest(kind="unit"))
    assert evidence.count_grains == frozenset({"unit"})
    with pytest.raises(CapabilityError) as rows:
        request_evidence(evidence_provider(source), UnitRowsRequest(metric))
    assert rows.value.code == "evidence.unit_rows_unavailable"
    with pytest.raises(CapabilityError) as raw:
        request_evidence(evidence_provider(source), UnitRowsRequest(metric, outcome_stage="raw"))
    assert raw.value.code == "evidence.raw_outcomes_unavailable"
    assert set(raw.value.context) == {"constructor", "requested", "offered", "route"}
    source.close()


def test_breakout_moments_declares_no_unit_or_count_rows() -> None:
    from increment.errors import CapabilityError
    from tests.source_conformance import breakout_moments_source

    source = breakout_moments_source()
    metric = source.context.metrics[0]
    evidence = source.evidence
    assert evidence.unit_rows is False
    assert evidence.raw_outcomes is False
    assert evidence.count_grains == frozenset()
    with pytest.raises(CapabilityError) as rows:
        request_evidence(evidence_provider(source), UnitRowsRequest(metric))
    assert rows.value.code == "evidence.unit_rows_unavailable"
    with pytest.raises(CapabilityError) as counts:
        source.unit_counts()
    assert counts.value.code == "source.breakout.assignment_counts"
    source.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "constructor",
    [
        "summary",
        "panel",
        "panel_without_exposure_date",
        "restricted_breakout",
        "moments",
        "definitions",
        "pinned",
        "triggered",
        # Publishing and replaying an artifact is part of this capability boundary.
        pytest.param("artifact", marks=pytest.mark.slow),
        "sql_totals",
        "breakout_moments",
        "switchback",
    ],
)
def test_declared_capabilities_match_public_method_behavior(
    constructor, tmp_path, seeded_con, seeded_defs
) -> None:
    from increment.errors import CodedError

    if constructor == "summary":
        analysis = from_frame(
            unit_summary_table(),
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
        )
        source = cast("Any", held_source(analysis[1]))
    elif constructor in {"panel", "panel_without_exposure_date"}:
        analysis = _encouragement_panel_analysis(exposed=constructor == "panel")
        source = cast("Any", held_source(analysis[1]))
        if constructor == "panel_without_exposure_date":
            _assert_compliance_dates_refuse_as_declared(source, CodedError)
    elif constructor == "restricted_breakout":
        analysis = from_frame(
            unit_summary_table(),
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
            breakouts=("segment",),
        )
        source = cast("Any", held_source(analysis[1])).summary_breakout_source
    elif constructor == "moments":
        import pyarrow.parquet as pq

        experiment, resolver = from_frame(
            unit_summary_table(),
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics={"revenue": "mean"},
        )
        path = tmp_path / "capability-moments.parquet"
        export_moments(experiment, resolver, path)
        moments = pq.read_table(path).to_pylist()
        resolver.close()
        analysis = from_moments(moments, metrics={"revenue": "mean"}, control="control")
        source = cast("Any", held_source(analysis[1]))
        assert source.evidence.compliance_axis == "none"
    elif constructor in {"definitions", "pinned"}:
        analysis = cast(
            "tuple[Any, Any]",
            from_definitions(
                seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
            ),
        )
        source = cast("Any", held_source(analysis[1]))
        if constructor == "pinned":
            metric = source.context.metrics[0]
            with source.readout_snapshot(metrics=(metric,), population="assigned") as pinned:
                _assert_capability_methods_match_behavior(pinned, analysis, CodedError)
            analysis[1].close()
            return
    elif constructor == "triggered":
        analysis = _triggered_analysis(tmp_path)
        source = cast("Any", held_source(analysis[1])).triggered_source()
    elif constructor == "artifact":
        analysis = unit_day_artifact_analysis(tmp_path)
        source = cast("Any", held_source(analysis[1]))
    elif constructor in {"sql_totals", "breakout_moments"}:
        from tests.source_conformance import breakout_moments_source, sql_totals_source

        analysis = None
        source = sql_totals_source() if constructor == "sql_totals" else breakout_moments_source()
    else:
        analysis = switchback_analysis()
        source = cast("Any", held_source(analysis[1]))
        evidence = source.evidence
        assert evidence.grains == frozenset()
        assert evidence.unit_rows is False
        assert evidence.raw_outcomes is False
        assert evidence.count_grains == frozenset()
        assert evidence.compliance_axis == "none"
        assert evidence.sequential_capture == "none"
        assert not callable(getattr(source, "moments", None))
        with pytest.raises(CodedError):
            workflows.capture_sequential(*analysis, finalized=True)
        analysis[1].close()
        return

    _assert_capability_methods_match_behavior(source, analysis, CodedError)
    if analysis is None:
        source.close()
    else:
        analysis[1].close()


def _assert_compliance_dates_refuse_as_declared(source, error_type) -> None:
    """The direct dates read refuses exactly as the declared compliance series does."""
    with pytest.raises(error_type) as declared:
        request_evidence(evidence_provider(source), ComplianceSeriesRequest(source.context.design))
    with pytest.raises(error_type) as direct:
        source.compliance_dates()
    assert (direct.value.code, dict(direct.value.context)) == (
        declared.value.code,
        dict(declared.value.context),
    )


def _assert_capability_methods_match_behavior(
    source, analysis: tuple[Any, Any] | None, error_type
) -> None:
    evidence = source.evidence
    metric = source.context.metrics[0]
    by = tuple(evidence.breakouts) if evidence.kind == "breakout" else ()
    population = "triggered" if "triggered" in evidence.populations else "assigned"

    for grain in ("total", "daily", "asof"):
        request = MomentsRequest(metric, grain=grain, by=by, population=population)
        if grain in evidence.grains:
            assert request_evidence(evidence_provider(source), request) is not None
        else:
            with pytest.raises(error_type):
                request_evidence(evidence_provider(source), request)

    if evidence.unit_rows:
        assert (
            request_evidence(
                evidence_provider(source), UnitRowsRequest(metric, population=population)
            )
            is not None
        )
    else:
        with pytest.raises(error_type):
            request_evidence(
                evidence_provider(source), UnitRowsRequest(metric, population=population)
            )
    if evidence.raw_outcomes:
        assert (
            request_evidence(
                evidence_provider(source),
                UnitRowsRequest(metric, outcome_stage="raw", population=population),
            )
            is not None
        )
    else:
        with pytest.raises(error_type):
            request_evidence(
                evidence_provider(source),
                UnitRowsRequest(metric, outcome_stage="raw", population=population),
            )

    count_methods = {
        "unit": "unit_counts",
        "cluster": "cluster_counts",
        "assignment": "assignment_counts",
        "triggered": "triggered_counts",
    }
    for grain, method_name in count_methods.items():
        method = getattr(source, method_name, None)
        if not callable(method):
            assert grain not in evidence.count_grains
        elif grain in evidence.count_grains:
            request = CountsRequest(kind=cast("Any", grain), population=population)
            assert request_evidence(evidence_provider(source), request) is not None
        else:
            with pytest.raises(error_type):
                request_evidence(
                    evidence_provider(source),
                    CountsRequest(kind=cast("Any", grain), population=population),
                )

    compliance_dates = getattr(source, "compliance_dates", None)
    if evidence.compliance_axis == "asof":
        assert callable(compliance_dates)
        assert compliance_dates() is not None
    elif callable(compliance_dates):
        with pytest.raises((error_type, AttributeError)):
            compliance_dates()

    capture = getattr(source, "capture_sequential", None)
    if evidence.sequential_capture == "none":
        if analysis is not None:
            with pytest.raises(error_type):
                workflows.capture_sequential(*analysis, finalized=True)
        elif callable(capture):
            with pytest.raises(error_type):
                capture(finalized=True)
        else:
            sequential_snapshot = getattr(source, "sequential_snapshot", None)
            if callable(sequential_snapshot):
                with pytest.raises(error_type):
                    sequential_snapshot()
    else:
        assert callable(capture)


def _triggered_analysis(tmp_path, *, cluster=False):
    import datetime as dt

    import ibis
    import yaml

    from increment.artifacts import SourceSnapshotEvidence

    events = []
    for index, group in enumerate(("control", "control", "treatment", "treatment")):
        user = f"triggered-{index}"
        events.extend(
            [
                {
                    "user_id": user,
                    "ts": dt.datetime(2026, 1, 1, 9),
                    "event": "assignment",
                    "group_id": group,
                    "revenue": None,
                },
                {
                    "user_id": user,
                    "ts": dt.datetime(2026, 1, 1, 10),
                    "event": "trigger",
                    "group_id": group,
                    "revenue": None,
                },
                {
                    "user_id": user,
                    "ts": dt.datetime(2026, 1, 1, 12),
                    "event": "purchase",
                    "group_id": None,
                    "revenue": float(index + 1),
                },
            ]
        )
    if cluster:
        for event in events:
            event["store_id"] = f"store-{event['group_id'] or 'outcome'}"
    definitions = {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM raw_events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [
                    {"name": "assignment", "column": None},
                    {"name": "trigger", "column": None},
                    {"name": "purchase", "column": "revenue"},
                ],
            }
        ],
        "exposures": [
            {"name": "assignment", "fact": "assignment"},
            {"name": "trigger", "fact": "trigger"},
        ],
        "metrics": [
            {
                "type": "mean",
                "name": "revenue",
                "entity": "user_id",
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": 1,
            }
        ],
        "experiments": [
            {
                "name": "triggered",
                "exposure": "assignment",
                "trigger": "trigger",
                "unit": "user_id",
                "start": "2026-01-01",
                "end": "2026-01-03",
                "control_group": "control",
                **({"cluster": "store_id"} if cluster else {}),
                "plan": {"primary": "revenue"},
            }
        ],
    }
    definitions_path = tmp_path / "triggered-capabilities.yaml"
    definitions_path.write_text(yaml.safe_dump(definitions, sort_keys=False))
    connection = ibis.duckdb.connect()
    connection.create_table("raw_events", obj=events)
    cutoff = dt.datetime(2026, 1, 2, tzinfo=dt.UTC)
    return from_definitions(
        definitions_path,
        connection,
        experiment_name="triggered",
        store="none",
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"events": cutoff}),
    )


def _registered_unit_summary_analysis():
    import datetime as dt

    import pyarrow as pa

    from increment import AnalysisPlan, InferenceSpec, MetricSpec
    from tests.asymptotic_cases import mean_model, mean_registration
    from tests.test_sequential_public_sources import gaussian_plan

    rows = unit_summary_table().to_pylist()
    for index, row in enumerate(rows):
        row["exposure"] = dt.date(2026, 1, 1) + dt.timedelta(days=index)
    frame = pa.Table.from_pylist(rows)
    specs = [MetricSpec(name="revenue", type="mean")]
    template = gaussian_plan(
        specs,
        source_id="frame",
        unit="user_id",
        group="variant",
        exposure_date="exposure",
    )
    template_registration = template.inference.registration
    assert template_registration is not None
    registration = mean_registration(
        models=(mean_model("revenue"),),
        cells=template_registration.roster,
        source_id="frame",
        definitions_id=template_registration.definitions_id,
    )
    plan = AnalysisPlan(
        primary="revenue",
        inference=InferenceSpec(kind="asymptotic_mean", registration=registration),
    )
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=specs,
        experiment_id="frame",
        plan=plan,
        exposure_date="exposure",
    )


def test_registered_unit_summary_declares_construction_capture() -> None:
    experiment, resolver = _registered_unit_summary_analysis()
    source = cast("Any", held_source(resolver))

    assert source.evidence.sequential_capture == "construction"
    assert workflows.capture_sequential(experiment, resolver, finalized=True).records
    resolver.close()


def test_moments_with_restored_checkpoint_declares_replay_capture(tmp_path) -> None:
    import pyarrow.parquet as pq

    from increment import MetricSpec

    analysis_experiment, analysis_resolver = _registered_unit_summary_analysis()
    expected = workflows.sequential_snapshot(analysis_experiment, analysis_resolver)
    path = tmp_path / "registered-checkpoint.parquet"
    export_moments(analysis_experiment, analysis_resolver, path)
    payload = pq.read_table(path).to_pylist()
    analysis_resolver.close()

    replay_experiment, replay_resolver = from_moments(
        payload, metrics=[MetricSpec(name="revenue", type="mean")], control="control"
    )
    source = cast("Any", held_source(replay_resolver))

    assert source.evidence.sequential_capture == "replay"
    assert workflows.sequential_snapshot(replay_experiment, replay_resolver) == expected
    replay_resolver.close()


def _encouragement_summary_analysis():
    import pyarrow as pa

    from increment import Encouragement, ExclusionRestriction, UptakeSpec

    rows = unit_summary_table().to_pylist()
    for row in rows:
        row["clicked"] = int(row["variant"] == "treatment")
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment changes revenue through uptake"
        ),
    )
    analysis = from_frame(
        pa.Table.from_pylist(rows),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics={"revenue": "mean"},
        uptake="clicked",
        design=design,
    )
    return analysis, design


def _encouragement_panel_analysis(*, exposed: bool = True):
    import pyarrow as pa

    from increment import Encouragement, ExclusionRestriction, UptakeSpec

    rows = (exposed_unit_panel_table() if exposed else unit_panel_table()).to_pylist()
    frame = pa.Table.from_pylist(
        [{**row, "clicked": int(row["variant"] == "treatment")} for row in rows]
    )
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment changes revenue through uptake"
        ),
    )
    return from_frame(
        frame,
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        metrics={"revenue": "mean"},
        uptake="clicked",
        design=design,
        breakouts=("segment",),
        exposure_date="exposed_on" if exposed else None,
    )


def test_summary_and_moments_declare_retained_total_compliance(tmp_path) -> None:
    import pyarrow.parquet as pq

    (analysis_experiment, analysis_resolver), design = _encouragement_summary_analysis()
    source = cast("Any", held_source(analysis_resolver))
    summary = cast(
        ComplianceSummary,
        request_evidence(evidence_provider(source), ComplianceRequest(design)),
    )
    assert summary.as_of is None
    assert source.evidence.compliance_axis == "total"

    path = tmp_path / "encouragement-summary.parquet"
    export_moments(analysis_experiment, analysis_resolver, path)
    payload = pq.read_table(path).to_pylist()
    analysis_resolver.close()

    replay_experiment, replay_resolver = from_moments(
        payload, metrics={"revenue": "mean"}, design=design
    )
    replay_source = cast("Any", held_source(replay_resolver))
    assert replay_source.evidence.compliance_axis == "total"
    assert (
        cast(
            ComplianceSummary,
            request_evidence(evidence_provider(replay_source), ComplianceRequest(design)),
        )
        == summary
    )
    replay_resolver.close()


@pytest.mark.integration
def test_definitions_day_source_declares_only_its_day_axis(seeded_con, seeded_defs) -> None:
    from increment.errors import CapabilityError

    experiment, resolver = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    source = cast("Any", held_source(resolver))
    day = source.day_source(metrics=(source.context.metrics[0],))

    assert day.evidence.grains == frozenset({"daily", "asof"})
    assert day.evidence.unit_rows is False
    assert day.evidence.method_fit == "none"
    assert day.evidence.compliance_axis == "none"
    assert day.evidence.count_grains == frozenset()
    assert day.evidence.populations == frozenset({"assigned"})
    with pytest.raises(CapabilityError):
        request_evidence(evidence_provider(day), UnitRowsRequest(source.context.metrics[0]))
    with pytest.raises(CapabilityError):
        request_evidence(evidence_provider(day), CountsRequest(kind="unit"))
    if source.context.trigger_name is not None:
        triggered = source.day_source(metrics=(source.context.metrics[0],), population="triggered")
        assert triggered.evidence.populations == frozenset({"triggered"})
    cast(Any, resolver).close()


@pytest.mark.integration
def test_definitions_reject_randomized_value_scale_before_reads(
    tmp_path, example_definitions
) -> None:
    import json
    from dataclasses import replace

    import ibis

    from examples._seed import seed_event_log
    from increment import run, runnable
    from increment.errors import UnsupportedRequestError

    con = ibis.duckdb.connect(str(tmp_path / "warehouse.duckdb"))
    resolver = None
    try:
        seed_event_log(con)
        experiment, resolver = from_definitions(
            example_definitions, con, experiment_name="new_onboarding_v2", store="none"
        )
        requested = replace(
            experiment, request_options={"value_scale": {"purchase_rate": "absolute"}}
        )
        capabilities = requested.source_refs[0].capabilities
        assert capabilities is not None
        assert capabilities.value_scale_overrides is False
        serialized_capabilities = json.loads(experiment.to_json())["source_refs"][0]["capabilities"]
        assert "value_scale_overrides" not in serialized_capabilities

        status = runnable(requested, "purchase_rate")["randomized.unadjusted"]
        refusal = next(
            item for item in status.static_refusals if item.code == "readout.randomized.value_scale"
        )
        assert isinstance(refusal, UnsupportedRequestError)
        assert tuple(refusal.context.items()) == ()

        con.drop_table("event_log", database="analytics")
        with pytest.raises(UnsupportedRequestError) as raised:
            run(requested, resolver, value_scale={"purchase_rate": "absolute"})
        assert raised.value.code == refusal.code
        assert tuple(raised.value.context.items()) == tuple(refusal.context.items())
    finally:
        if resolver is not None:
            resolver.close()
        con.disconnect()


@pytest.mark.filterwarnings("ignore:metric .* has window_days=None")
@pytest.mark.integration
def test_artifact_count_declarations_follow_retained_extensions(tmp_path) -> None:
    import datetime as dt

    import ibis

    from increment.artifacts import SourceSnapshotEvidence
    from increment.errors import InvalidRequestError
    from increment.query.session import WarehouseArtifactStore
    from tests.test_analysis_trigger import (
        _clustered_trigger_events,
        _defs_yaml,
        _defs_yaml_clustered,
        _events,
    )
    from tests.test_unit_day_artifact_facade import _expected_context, _extensions, _published

    definitions = tmp_path / "trigger.yaml"
    definitions.write_text(_defs_yaml())
    connection = ibis.duckdb.connect()
    connection.create_table("events", obj=_events(n_per_arm=30))
    native = from_definitions(
        definitions,
        connection,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(dt.datetime(2024, 1, 31, tzinfo=dt.UTC)),
    )
    artifact_context = _expected_context(definitions, "exp")
    store = WarehouseArtifactStore(connection, schema_name="capabilities")
    reference = publish_unit_day_artifact(
        *native, store, extensions=_extensions(artifact_context, "trigger_population")
    )
    analysis = from_unit_day_artifact(store, reference, expected_context=artifact_context)
    source = cast("Any", held_source(analysis[1]))
    triggered = source.triggered_source()

    assert "unit" not in triggered.evidence.count_grains
    with pytest.raises(InvalidRequestError) as missing_counts:
        triggered.unit_counts()
    assert missing_counts.value.code == "artifact.extension.missing"
    analysis[1].close()
    cast(Any, native[1]).close()
    connection.disconnect()

    cluster_definitions = tmp_path / "cluster.yaml"
    cluster_definitions.write_text(
        _defs_yaml_clustered(trigger=None)
        .replace("    window_days: 7\n", "")
        .replace(
            "start: 2024-01-01T00:00:00",
            "start: 2024-01-01T00:00:00\n    end: 2024-01-09T00:00:00",
        )
    )
    connection = ibis.duckdb.connect()
    connection.create_table(
        "cluster_trigger_events", obj=_clustered_trigger_events(n_stores_per_arm=4)
    )
    native = from_definitions(
        cluster_definitions,
        connection,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(dt.datetime(2024, 1, 9, tzinfo=dt.UTC)),
    )
    artifact_context = _expected_context(cluster_definitions, "exp")
    store = WarehouseArtifactStore(connection, schema_name="cluster_capabilities")
    reference = publish_unit_day_artifact(*native, store)
    analysis = from_unit_day_artifact(store, reference, expected_context=artifact_context)
    source = cast("Any", held_source(analysis[1]))

    assert "assignment" not in source.evidence.count_grains
    assert "cluster" not in source.evidence.count_grains
    assert request_evidence(evidence_provider(source), CountsRequest(kind="unit"))
    with pytest.raises(InvalidRequestError) as missing_assignment_counts:
        request_evidence(evidence_provider(source), CountsRequest(kind="assignment"))
    assert missing_assignment_counts.value.code == "artifact.evidence.unavailable"
    analysis[1].close()
    cast(Any, native[1]).close()
    connection.disconnect()

    connection, native, context, store, reference = _published()
    analysis = from_unit_day_artifact(store, reference, expected_context=context)
    source = cast("Any", held_source(analysis[1]))
    assert source.evidence.count_grains == frozenset({"unit", "assignment"})
    assert (
        cast(
            CountEvidence,
            request_evidence(evidence_provider(source), CountsRequest(kind="assignment")),
        ).counts
        == cast(
            CountEvidence, request_evidence(evidence_provider(source), CountsRequest(kind="unit"))
        ).counts
    )
    analysis[1].close()
    native[1].close()
    connection.disconnect()


@pytest.mark.integration
def test_artifact_facade_keeps_warehouse_fit_declaration(tmp_path) -> None:
    analysis = unit_day_artifact_analysis(tmp_path)
    source = cast("Any", held_source(analysis[1]))

    assert source.evidence.method_fit == "warehouse"
    assert callable(source.fit_cuped_multicovariate)
    analysis[1].close()


def test_whole_window_scale_override_uses_declared_semantic_support() -> None:
    from dataclasses import replace

    from increment import AdjustmentSet, Experiment, Observational, run, runnable
    from increment.errors import UnsupportedRequestError

    values = list(range(12))
    analysis = from_frame(
        pa.table(
            {
                "user_id": [
                    f"{arm}-{index}" for arm in ("control", "treatment") for index in values
                ],
                "variant": ["control"] * 12 + ["treatment"] * 12,
                "revenue": [float(value + 1) for value in values]
                + [float(value + 4) for value in values],
                "x": values * 2,
            }
        ),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics={"revenue": "mean"},
        design=Observational(control_group="control", adjustment=AdjustmentSet(covariates=("x",))),
    )
    source = cast(Any, held_source(analysis[1]))
    try:
        for supported in (True, False):
            provider_type = _ForwardingProvider if supported else _ReadGuardProvider
            experiment, resolver = bind_pair(
                provider_type(
                    source,
                    evidence=replace(source.evidence, value_scale_overrides=supported),
                )
            )
            experiment = replace(
                experiment,
                request_options={"value_scale": {"revenue": "absolute"}},
            )
            experiment = Experiment.from_json(experiment.to_json())
            try:
                refusal = next(
                    (
                        item
                        for status in runnable(experiment, "revenue").values()
                        for item in status.static_refusals
                        if item.code == "readout.randomized.value_scale"
                    ),
                    None,
                )
                if supported:
                    assert refusal is None
                    result = run(experiment, resolver, value_scale={"revenue": "absolute"})
                    (row,) = lift_rows(result.readout(experiment.views[0]))
                    assert row.require_lift().value == pytest.approx(3.0)
                    assert row.value_scale == "absolute"
                else:
                    assert isinstance(refusal, UnsupportedRequestError)
                    with pytest.raises(UnsupportedRequestError) as raised:
                        run(experiment, resolver, value_scale={"revenue": "absolute"})
                    assert raised.value.code == refusal.code
                    assert tuple(raised.value.context.items()) == tuple(refusal.context.items())
            finally:
                resolver.close()
    finally:
        analysis[1].close()


@pytest.mark.integration
def test_whole_window_trigger_support_uses_declared_semantic_capability(tmp_path) -> None:
    from dataclasses import replace

    from increment import Experiment, run, runnable
    from increment.errors import CapabilityError
    from increment.kernel.contracts import View
    from tests.analysis_factory import replace_bound_source
    from tests.test_analysis_trigger import _analysis, _events

    events = _events(n_per_arm=20, trigger_rate=0.5)
    trigger_counts = {
        arm: sum(
            row["event"] == "saw_surface" and row["group_id"] == arm for row in events.to_pylist()
        )
        for arm in ("C", "T")
    }
    base_experiment, base_resolver = _analysis(tmp_path, events)
    source = cast(Any, held_source(base_resolver))
    triggered = View.overall(population="triggered")

    class NativeProvider(_ForwardingProvider):
        def declaration_identity(self):
            return self.source.declaration_identity()

    class GuardedNativeProvider(_ReadGuardProvider, NativeProvider):
        pass

    try:
        for supported in (True, False, None):
            provider_type = GuardedNativeProvider if supported is False else NativeProvider
            declaration = replace(source.evidence, fixed_triggered=supported)
            if supported is None:
                declaration = replace(
                    declaration,
                    kind="moments",
                    operations=frozenset({"moments_source"}),
                    populations=frozenset({"assigned", "triggered"}),
                    count_grains=source.evidence.count_grains | frozenset({"triggered"}),
                )
            provider = provider_type(source, evidence=declaration)
            replace_bound_source(base_resolver, provider)
            reference = base_experiment.source_refs[0]
            experiment = replace(
                declare_views(base_experiment, triggered),
                source_refs=(replace(reference, capabilities=provider.evidence),),
            )
            resolver = base_resolver
            experiment = Experiment.from_json(experiment.to_json())
            if supported is None:
                assert experiment.source_refs[0].capabilities is not None
                assert experiment.source_refs[0].capabilities.fixed_triggered is True
            try:
                refusal = next(
                    (
                        item
                        for item in runnable(experiment, "revenue")[
                            "randomized.unadjusted"
                        ].static_refusals
                        if item.code == "facade.analysis.trigger_unsupported"
                    ),
                    None,
                )
                if supported is not False:
                    assert refusal is None
                    result = run(experiment, resolver, views=(triggered,))
                    row = next(
                        row
                        for row in lift_rows(result.readout(triggered))
                        if row.metric == "revenue"
                    )
                    assert (row.n_control, row.n_treat) == (
                        trigger_counts["C"],
                        trigger_counts["T"],
                    )
                else:
                    assert isinstance(refusal, CapabilityError)
                    with pytest.raises(CapabilityError) as raised:
                        run(experiment, resolver, views=(triggered,))
                    assert raised.value.code == refusal.code
                    assert tuple(raised.value.context.items()) == tuple(refusal.context.items())
            finally:
                replace_bound_source(base_resolver, source)
    finally:
        base_resolver.close()


@pytest.mark.integration
def test_legacy_native_operations_preserve_clustered_temporal_refusals(tmp_path):
    from dataclasses import replace

    from increment import Experiment, run, runnable
    from increment.errors import CapabilityError
    from tests.analysis_factory import replace_bound_source
    from tests.source_conformance import definitions_source

    (experiment, resolver), (_breakout, connection) = definitions_source(
        tmp_path, cluster=True, return_binding=True, return_connection=True
    )
    source = held_source(resolver)
    semantic = workflows.experiment_definition(experiment, resolver)

    class NativeOperationProvider(_ForwardingProvider):
        artifact_experiment = semantic

        @property
        def evidence(self):
            return replace(
                self.source.evidence,
                kind="moments",
                operations=frozenset({"moments_source"}),
                value_scale_overrides=None,
                fixed_triggered=None,
                windowed_breakout_quantiles=None,
                temporal_quantiles=None,
                temporal_clusters=None,
                dimensioned_daily_metrics=None,
            )

        def declaration_identity(self):
            return self.source.declaration_identity()

    try:
        provider = NativeOperationProvider(source)
        replace_bound_source(resolver, provider)
        experiment = replace(
            experiment,
            source_refs=(replace(experiment.source_refs[0], capabilities=provider.evidence),),
        )
        experiment = Experiment.from_json(experiment.to_json())
        for grain in ("daily", "asof"):
            view = View(view=grain, grain=grain, values=True)
            declared = experiment.with_views(view)
            expected_context = {
                "method": f"run_{grain}",
                "experiment": "conformance",
                "cluster": "store_id",
            }
            refusals = runnable(declared, "revenue")["randomized.unadjusted"].static_refusals
            assert [(type(error), error.code, dict(error.context)) for error in refusals] == [
                (CapabilityError, "facade.analysis.clustered_day_axis", expected_context)
            ]
            with pytest.raises(CapabilityError) as raised:
                run(declared, resolver, views=(view,))
            assert raised.value.code == "facade.analysis.clustered_day_axis"
            assert raised.value.context == expected_context
    finally:
        replace_bound_source(resolver, source)
        resolver.close()
        connection.disconnect()


@pytest.mark.parametrize(
    ("grain", "value_view"), (("daily", True), ("asof", True), ("asof", False))
)
@pytest.mark.integration
def test_day_axis_metric_objects_do_not_require_exploratory_sibling_support(
    tmp_path, grain, value_view
):
    from dataclasses import replace

    from increment import Experiment, run, runnable
    from increment.results import DailyLiftEstimate, DailyMetricValue
    from tests.analysis_factory import replace_bound_source
    from tests.source_conformance import definitions_source

    (experiment, resolver), (_breakout, connection) = definitions_source(
        tmp_path, return_binding=True, return_connection=True
    )
    source = cast(Any, held_source(resolver))
    semantic = workflows.experiment_definition(experiment, resolver)

    class TypedMomentsProvider(_ForwardingProvider):
        artifact_experiment = semantic

        @property
        def evidence(self):
            return replace(
                self.source.evidence,
                operations=(
                    self.source.evidence.operations | frozenset({"moments_source", "day_source"})
                )
                - frozenset({"exploratory_source"}),
            )

        def declaration_identity(self):
            return self.source.declaration_identity()

        def day_source(self, *args, **kwargs):
            return self.source.day_source(*args, **kwargs)

        def exploratory_source(self, *args, **kwargs):
            raise AssertionError("temporal selection must not create an exploratory sibling")

    try:
        provider = TypedMomentsProvider(source)
        replace_bound_source(resolver, provider)
        experiment = replace(
            experiment,
            source_refs=(replace(experiment.source_refs[0], capabilities=provider.evidence),),
        )
        added = source.context.metrics[0].model_copy(update={"name": "ad_hoc_revenue"})
        scope = View(view=grain, grain=grain, values=value_view)
        experiment = replace(
            experiment,
            views=(scope,),
            request_options={
                **dict(experiment.request_options),
                "metrics": [added.model_dump(mode="json")],
            },
        )
        experiment = Experiment.from_json(experiment.to_json())
        rows = run(experiment, resolver, views=(scope,)).readout(scope)
        assert runnable(experiment, added)["randomized.unadjusted"].static_refusals == ()
        assert {row.metric for row in rows} == {"ad_hoc_revenue"}
        if value_view:
            values = {
                row.group_id: row.value.value
                for row in rows
                if isinstance(row, DailyMetricValue) and row.value is not None
            }
            assert values == pytest.approx({"control": 1.5, "treatment": 4.5})
        else:
            row = max(
                (row for row in rows if isinstance(row, DailyLiftEstimate)),
                key=lambda row: str(row.ds),
            )
            assert row.lift is not None
            assert row.lift.value == pytest.approx(2.0)
    finally:
        replace_bound_source(resolver, source)
        resolver.close()
        connection.disconnect()


@pytest.mark.integration
def test_registered_selection_precedes_unsupported_quantile_window():
    import dataclasses

    from increment import Experiment, run, runnable
    from increment.errors import CapabilityError
    from increment.estimators import AlwaysValid, SequentialCell
    from increment.evidence import BreakoutIdentity
    from tests.sequential_cases import registration
    from tests.test_experiment_spec import _restored_temporal_case

    rows = [
        {
            "unit": f"u{i}",
            "group": "control" if i < 4 else "treat",
            "ds": "2025-01-01",
            "p50": float(i),
            "country": "us",
        }
        for i in range(8)
    ]
    _, original, _, _ = _restored_temporal_case("temporal_quantiles", rows)
    source = cast(Any, held_source(original))
    try:
        metric = source.context.metrics[0].model_copy(update={"window_days": 7})
        model = registration("gaussian").models[0].model_copy(update={"metric": "p50"})
        registered = registration(
            "gaussian",
            models=(model,),
            cells=(
                SequentialCell(
                    metric="p50",
                    group_id="treat",
                    segment=(("registered", "us"),),
                ),
            ),
        )
        policy = AlwaysValid(registration=registered)
        plan = source.context.plan.model_copy(
            update={
                "inference": policy,
                "procedures": {
                    name: procedure.model_copy(update={"inference": policy})
                    for name, procedure in source.context.plan.procedures.items()
                },
            }
        )
        context = dataclasses.replace(
            source.context,
            metrics=(metric,),
            configs=tuple(
                dataclasses.replace(config, metric=metric) for config in source.context.configs
            ),
            plan=plan,
        )

        class Provider(_ReadGuardProvider):
            @property
            def context(self):
                return context

        provider = Provider(
            source,
            evidence=dataclasses.replace(source.evidence, windowed_breakout_quantiles=False),
        )
        experiment, resolver = bind_pair(provider)
        scope = View(view="breakout", segment=(BreakoutIdentity("country", None),))
        restored = Experiment.from_json(dataclasses.replace(experiment, views=(scope,)).to_json())
        try:
            expected = {
                "reason": "registered sequential inference reads only its registered breakout dimension"
            }
            with pytest.raises(CapabilityError) as runtime:
                run(restored, resolver, views=(scope,))
            assert runtime.value.code == "sequential.route.unsupported"
            assert runtime.value.context == expected
            refusals = runnable(restored, "p50")["randomized.unadjusted"].static_refusals
            assert type(refusals[0]) is CapabilityError
            assert refusals[0].code == "sequential.route.unsupported"
            assert refusals[0].context == expected
        finally:
            resolver.close()
    finally:
        original.close()


def test_unit_day_grains_declared_for_panel_with_exposure() -> None:
    """unit_day_grains returns {daily, asof} for unit_panel with exposure."""
    from increment._evidence_refusals import unit_day_grains

    table = exposed_unit_panel_table()
    analysis = from_frame(
        table,
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
        exposure_date="exposed_on",
    )
    source = held_source(analysis[1])

    grains = unit_day_grains(source)
    assert grains == frozenset({"daily", "asof"})


def test_unit_day_grains_empty_without_panel_exposure() -> None:
    """A panel without exposure cannot provide assigned day rows."""
    from increment._evidence_refusals import unit_day_grains

    analysis = from_frame(
        unit_panel_table(),
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
    )
    source = held_source(analysis[1])
    assert unit_day_grains(source) == frozenset()


def test_unit_day_grains_empty_for_custom_provider_even_when_declared() -> None:
    """Custom provider declarations do not enable built-in panel day rows."""
    from dataclasses import replace

    from increment._evidence_refusals import unit_day_grains

    source_result = from_frame(
        exposed_unit_panel_table(),
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
        exposure_date="exposed_on",
    )
    source = cast(Any, held_source(source_result[1]))
    provider = _ForwardingProvider(
        source,
        evidence=replace(
            source.evidence,
            kind="unit_panel",
            grains=frozenset({"total", "daily", "asof"}),
        ),
    )
    assert unit_day_grains(provider) == frozenset()


def test_unit_day_grains_empty_for_summary_source() -> None:
    """unit_day_grains returns empty set for unit_summary source."""
    from increment._evidence_refusals import unit_day_grains

    table = unit_summary_table()
    analysis = from_frame(
        table,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    source = held_source(analysis[1])

    grains = unit_day_grains(source)
    assert grains == frozenset()


def test_unit_day_grains_empty_for_moments_source(tmp_path) -> None:
    import pyarrow.parquet as pq

    from increment._evidence_refusals import unit_day_grains

    producer, producer_reader = from_frame(
        unit_summary_table(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    path = tmp_path / "unit-day-capability-moments.parquet"
    export_moments(producer, producer_reader, path)
    rows = pq.read_table(path).to_pylist()
    producer_reader.close()
    analysis = from_moments(rows, metrics={"revenue": "mean"}, control="control")
    source = held_source(analysis[1])
    assert unit_day_grains(source) == frozenset()
    analysis[1].close()


@pytest.mark.integration
def test_windowed_unit_rows_true_for_definitions(seeded_con, seeded_defs) -> None:
    """windowed_unit_rows returns True for definitions source."""
    from increment._evidence_refusals import windowed_unit_rows

    experiment, resolver = from_definitions(
        seeded_defs,
        seeded_con,
        experiment_name="new_onboarding_v2",
        store="none",
    )
    try:
        source = held_source(resolver)
        result = windowed_unit_rows(source)
        assert result is True
        from increment._evidence_refusals import unit_day_grains

        assert unit_day_grains(source) == frozenset()
    finally:
        resolver.close()


def test_windowed_unit_rows_false_for_frame() -> None:
    """windowed_unit_rows returns False for frame panel source."""
    from increment._evidence_refusals import windowed_unit_rows

    table = exposed_unit_panel_table()
    analysis = from_frame(
        table,
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control="control",
        metrics={"revenue": "mean"},
        exposure_date="exposed_on",
    )
    source = held_source(analysis[1])

    result = windowed_unit_rows(source)
    assert result is False
    provider = _ForwardingProvider(source)
    assert windowed_unit_rows(provider) is False


@pytest.mark.integration
def test_windowed_unit_rows_true_for_artifact(tmp_path) -> None:
    """Artifact unit rows apply their declared window construction."""
    from increment._evidence_refusals import windowed_unit_rows

    analysis = unit_day_artifact_analysis(tmp_path)
    source = held_source(analysis[1])
    assert windowed_unit_rows(source) is True
    from increment._evidence_refusals import unit_day_grains

    assert unit_day_grains(source) == frozenset()
    analysis[1].close()


@pytest.mark.integration
def test_explicit_temporal_cluster_capability_admits_clustered_daily_moments(tmp_path):
    from dataclasses import replace

    from increment._evidence_refusals import require_evidence
    from increment.evidence import MomentsRequest
    from tests.source_conformance import definitions_source

    (experiment, resolver), _ = definitions_source(tmp_path, return_binding=True)
    source = cast(Any, held_source(resolver))
    metric = source.context.metrics[0]

    class ClusteredProvider(_ForwardingProvider):
        @property
        def evidence(self):
            return replace(
                self.source.evidence,
                kind="artifact",
                temporal_clusters=True,
                count_grains=self.source.evidence.count_grains | frozenset({"cluster"}),
            )

    try:
        require_evidence(ClusteredProvider(source), request=MomentsRequest(metric, grain="daily"))
    finally:
        resolver.close()


@pytest.mark.integration
@pytest.mark.parametrize("temporal_clusters", [None, False])
def test_artifact_cluster_grain_refuses_without_explicit_temporal_capability(
    tmp_path, temporal_clusters
):
    from dataclasses import replace

    from increment._evidence_refusals import require_evidence
    from increment.errors import CodedError
    from increment.evidence import MomentsRequest
    from tests.source_conformance import definitions_source

    (_, resolver), _ = definitions_source(tmp_path, return_binding=True)
    source = cast(Any, held_source(resolver))
    metric = source.context.metrics[0]

    class UnclaimedClusterProvider(_ForwardingProvider):
        @property
        def evidence(self):
            return replace(
                self.source.evidence,
                kind="artifact",
                temporal_clusters=temporal_clusters,
                count_grains=self.source.evidence.count_grains | frozenset({"cluster"}),
            )

    try:
        with pytest.raises(CodedError) as refusal:
            require_evidence(
                UnclaimedClusterProvider(source),
                request=MomentsRequest(metric, grain="daily"),
            )
        assert refusal.value.code == "evidence.grain_unavailable"
    finally:
        resolver.close()


@pytest.mark.integration
def test_capture_requirements_merges_singular_populations(tmp_path):
    from increment._evidence_scopes import capture_requirements
    from increment._evidence_types import EvidenceScope
    from tests.source_conformance import definitions_source

    (_, resolver), _ = definitions_source(tmp_path, return_binding=True)
    source = cast(Any, held_source(resolver))

    try:
        merged = capture_requirements(
            source,
            (EvidenceScope(population="assigned"), EvidenceScope(population="triggered")),
        )
        assert merged.populations == ("assigned", "triggered")
    finally:
        resolver.close()


@pytest.mark.integration
def test_sequential_populations_follow_declared_populations_on_triggered_experiment(tmp_path):
    from dataclasses import replace

    from increment._evidence_scopes import sequential_populations
    from tests.source_conformance import definitions_source

    (_, resolver), _ = definitions_source(tmp_path, trigger=True, return_binding=True)
    source = cast(Any, held_source(resolver))
    assigned_only = cast(
        Any,
        _ForwardingProvider(
            source,
            evidence=replace(source.evidence, populations=frozenset({"assigned"})),
        ),
    )
    try:
        assert sequential_populations(assigned_only, has_trigger=True) == ("assigned",)
        assert sequential_populations(source, has_trigger=True) == ("assigned", "triggered")
    finally:
        resolver.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("case", "code"),
    (
        ("grain", "evidence.grain_unavailable"),
        ("breakout", "evidence.breakout_unavailable"),
        ("assignment", "evidence.operation_unavailable"),
    ),
)
def test_metered_provider_refuses_undeclared_scope_capability_before_scope(tmp_path, case, code):
    from dataclasses import replace

    from increment.errors import CodedError
    from increment.evidence import (
        AssignmentRequest,
        BreakoutIdentity,
        EvidenceExecutionContext,
        EvidenceScope,
    )
    from tests.source_conformance import definitions_source

    (_, resolver), _ = definitions_source(tmp_path, trigger=True, return_binding=True)
    source = cast(Any, held_source(resolver))
    declared: dict[str, Any] = {
        "grain": {"grains": frozenset({"total"}), "operations": frozenset()},
        "breakout": {"breakouts": ()},
        "assignment": {"populations": frozenset({"assigned"})},
    }[case]
    requested: dict[str, Any] = {
        "grain": {"grain": "daily"},
        "breakout": {"breakouts": (BreakoutIdentity(source.evidence.breakouts[0], None),)},
        "assignment": {
            "assignment_requests": (
                AssignmentRequest(experiment=source.context.study_id, population="triggered"),
            )
        },
    }[case]
    provider = _ForwardingProvider(source, evidence=replace(source.evidence, **declared))
    scope = EvidenceScope(
        metrics=tuple(source.context.metrics),
        configs=tuple(source.context.configs),
        **requested,
    )
    context = EvidenceExecutionContext(provider, scope, run_id=f"undeclared-{case}")
    try:
        with pytest.raises(CodedError) as refused:
            context.open()
        assert refused.value.code == code
        assert provider.scope_calls == 0
    finally:
        context.close()
        resolver.close()
