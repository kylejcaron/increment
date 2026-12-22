"""Metrics added after the plan: ``workflows.available_metrics`` and ``exploratory_metrics=``.

Real DuckDB fixtures throughout. An added metric must agree numerically with the
same metric declared in a plan of its own, preserve declared rows' identities and
decisions, and be refused before any query when it cannot be served.
"""

from __future__ import annotations

import copy
import pickle
import warnings
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import pandas as pd
import pytest

from increment import (
    CupedCovariateBinding,
    Experiment,
    View,
    _dashboard_capture,
    builders,
    from_frame,
    runnable,
    workflows,
)
from increment import run as run_views
from increment.artifacts import SourceSnapshotEvidence
from increment.errors import CapabilityError, CodedError, IncrementWarning
from increment.estimation.engine import Method
from increment.evidence import BreakoutIdentity
from increment.plan import bind_automatic_sequential_plan
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan, Definitions, MultiplicitySpec
from increment.sequential_source import native_observation_mapping
from increment.workflows import available_metrics, experiment_definition
from tests.analysis_factory import (
    bound_source,
    lift_rows,
    make_binding,
    view_readout,
)
from tests.parity_harness import dataset as ds

ADDED = ("purchase_rate", "rps", "revenue_cuped")
PLAN_ALPHAS = (0.05, 0.01)
CUPED = Method(name="cuped", variance_reduction="cuped")
UNAVAILABLE = "facade.analysis_config.exploratory_metric_unavailable"
POPULATIONS = {
    population: View(view="run", grain="total", population=population)
    for population in ("assigned", "triggered")
}


def _definitions(plan: AnalysisPlan, *, breakout: bool = False) -> Definitions:
    return Definitions.model_validate(ds.definitions_dict(plan=plan, breakout=breakout))


def _analysis(con: Any, plan: AnalysisPlan, *, breakout: bool = False) -> tuple[Any, Any]:
    return make_binding(con, _definitions(plan, breakout=breakout), experiment="exp")


def _triggered_analysis(
    con: Any,
    plan: AnalysisPlan,
    *,
    include_constant_metric: bool = False,
    delayed_trigger: bool = False,
) -> tuple[Any, Any]:
    """Run the parity data through an explicitly declared, source-backed trigger."""
    definitions = ds.definitions_dict(plan=plan)
    trigger_fact = "trigger_signal" if delayed_trigger else "purchase"
    if delayed_trigger:
        definitions["fact_sources"][0]["facts"].append({"name": "trigger_signal", "column": None})
    definitions["exposures"].append({"name": "trigger", "fact": trigger_fact})
    definitions["experiments"][0]["trigger"] = "trigger"
    if delayed_trigger:
        definitions["experiments"][0]["observation_end"] = "2025-02-16"
    if include_constant_metric:
        definitions["metrics"].append(
            {
                "type": "mean",
                "name": "constant_session",
                "entity": "user_id",
                "fact": "session_end",
                "aggregation": "sum",
                "window_days": 1,
            }
        )
    defs = Definitions.model_validate(definitions)
    return make_binding(
        con,
        defs,
        experiment="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=datetime(2025, 2, 16, tzinfo=UTC),
            complete_through_by_feed={"events": datetime(2025, 2, 16, tzinfo=UTC)},
        ),
    )


def _triggered_event_rows(*, include_triggered_sessions: bool = True) -> list[dict[str, Any]]:
    """Supply post-enrollment triggers and outcomes after the experiment end."""
    rows = ds.event_rows()
    assignments = [row for row in rows if row["event"] == "exposure"]
    for row in assignments:
        unit_index = int(row["user_id"][1:])
        events = [
            {
                **row,
                "event_at": datetime(2025, 1, 21, 10),
                "event": "trigger_signal",
                "revenue": None,
                "sess": None,
            },
            {
                **row,
                "event_at": datetime(2025, 1, 21, 11),
                "event": "purchase",
                "revenue": float(10 + unit_index % 7),
                "sess": None,
            },
        ]
        if include_triggered_sessions:
            events.append(
                {
                    **row,
                    "event_at": datetime(2025, 1, 21, 12),
                    "event": "session_end",
                    "revenue": None,
                    "sess": 1,
                }
            )
        rows.extend(events)
    return rows


def _width(row: Any) -> float:
    lift = row.require_lift()
    assert lift.lb is not None and lift.ub is not None
    return lift.ub - lift.lb


def _rows(
    rows: Any,
    *,
    drop: tuple[str, ...] = ("role", "source_snapshot_id", "family_id", "multiplicity_status"),
) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.model_dump().items() if k not in drop} for row in rows]


def _nominal_alphas(rows: Any) -> list[float]:
    """The nominal level each estimated row's interval was built at."""
    return [row.lift.alpha for row in rows if row.lift is not None]


def _by_population(experiment: Any, resolver: Any, **options: Any) -> dict[str, Any]:
    """Whole-window rows of the assigned and triggered populations, read in one run."""
    result = run_views(experiment.with_views(POPULATIONS["triggered"]), resolver, **options)
    return {
        population: lift_rows(result.readout(scope)) for population, scope in POPULATIONS.items()
    }


def _both_populations(experiment: Any, resolver: Any, **options: Any) -> list[Any]:
    return [
        row for rows in _by_population(experiment, resolver, **options).values() for row in rows
    ]


@pytest.fixture(scope="module")
def warehouse():
    con = ds.duckdb_connection()
    yield con
    con.disconnect()


@pytest.fixture
def triggered_warehouse():
    con = ds.duckdb_connection(_triggered_event_rows())
    yield con
    con.disconnect()


@pytest.fixture
def triggered_warehouse_without_followup_sessions():
    con = ds.duckdb_connection(_triggered_event_rows(include_triggered_sessions=False))
    yield con
    con.disconnect()


def test_available_metrics_are_the_undeclared_definitions_in_definitions_order(warehouse):
    experiment, resolver = _analysis(
        warehouse, AnalysisPlan(primary="purchase_rate", secondaries=["rps"])
    )
    assert [m.name for m in available_metrics(experiment, resolver)] == ["revenue", "revenue_cuped"]


@pytest.mark.parametrize("alpha", PLAN_ALPHAS)
@pytest.mark.parametrize(
    ("name", "call_wide"),
    [(name, {"decision_method": Method(name="unadjusted")}) for name in ADDED]
    + [("revenue_cuped", {"decision_method": CUPED})],
    ids=[*ADDED, "revenue_cuped-cuped"],
)
def test_added_whole_window_rows_equal_the_metric_declared_in_its_own_plan(
    warehouse, name, call_wide, alpha
):
    declared = lift_rows(
        view_readout(*_analysis(warehouse, AnalysisPlan(alpha=alpha, primary=name)), **call_wide)
    )
    added = lift_rows(
        view_readout(
            *_analysis(warehouse, AnalysisPlan(alpha=alpha, primary="revenue")),
            metrics=[],
            exploratory_metrics=[name],
            **call_wide,
        )
    )
    assert declared and {row.role for row in declared} == {"primary"}
    assert {row.role for row in added} == {"exploratory"}
    assert {row.multiplicity_status for row in added} == {"exploratory_unadjusted"}
    assert all(row.family_id is not None for row in added)
    assert added.metadata is not None
    assert added.metadata.coherence == "captured"
    assert added.metadata.effective_modes
    assert set(added.metadata.effective_modes.values()) == {"captured"}
    assert {family.name for family in added.metadata.scope.families} == {"exploratory"}
    assert {cell.metric for family in added.metadata.scope.families for cell in family.members} == {
        name
    }
    frame = added.to_frame(backend="pandas")
    assert isinstance(frame, pd.DataFrame)
    assert set(frame["multiplicity_status"]) == {"exploratory_unadjusted"}
    from increment.estimation.readout_types import ReadoutResults
    from increment.tables import estimates_to_readout

    assert {row["multiplicity_status"] for row in estimates_to_readout(added)} == {
        "exploratory_unadjusted"
    }
    restored = lift_rows(ReadoutResults.model_validate_json(added.model_dump_json()))
    assert restored.metadata == added.metadata
    assert [row.family_id for row in restored] == [row.family_id for row in added]


def test_unadjusted_exploratory_rows_can_reintervalize_above_plan_alpha(warehouse):
    plan = AnalysisPlan(alpha=0.05, primary="revenue")
    exploratory = lift_rows(
        view_readout(
            *_analysis(warehouse, plan),
            metrics=[],
            exploratory_metrics=["rps"],
            decision_method=Method(name="unadjusted"),
        )
    )
    assert len(exploratory) == 1
    row = exploratory[0]
    assert row.multiplicity_status == "exploratory_unadjusted"
    assert row.family_id is not None
    assert row.family_procedure is None
    assert row.reintervalize(0.1).lift is not None

    declared = lift_rows(
        view_readout(
            *_analysis(warehouse, AnalysisPlan(alpha=0.05, primary="rps")),
            decision_method=Method(name="unadjusted"),
        )
    )

    from increment.errors import CodedError

    with pytest.raises(CodedError) as raised:
        declared[0].reintervalize(0.1)
    assert raised.value.code == "results.operation.alpha_above_allocation"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_run_warns_for_added_metric_with_unused_preperiod_covariate():
    definitions = ds.definitions_dict(plan=AnalysisPlan(primary="revenue"))
    definitions["experiments"][0]["n_pre_periods"] = 14
    con = ds.duckdb_connection(ds.event_rows())
    analysis_experiment, analysis_resolver = make_binding(
        con, Definitions.model_validate(definitions), experiment="exp"
    )
    try:
        with pytest.warns(IncrementWarning) as caught:
            rows = view_readout(
                analysis_experiment, analysis_resolver, metrics=[], exploratory_metrics=["rps"]
            )
        assert rows and {row.metric for row in rows} == {"rps"}
        advisories = [
            warning.message
            for warning in caught
            if isinstance(warning.message, IncrementWarning)
            and warning.message.code == "analysis.cuped.covariate_unused"
        ]
        assert len(advisories) == 1
        assert advisories[0].context["metric_names"] == ("rps",)
    finally:
        analysis_resolver.close()
        con.disconnect()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(
    ("winsorization", "advised"),
    [(None, ("revenue",)), ({"upper_percentile": 0.9}, None)],
)
def test_cuped_advisory_follows_percentile_winsorization(winsorization, advised):
    # The unwinsorized control proves the same setup advises CUPED, so the winsorized
    # case's absence of an advisory is not vacuous.
    definitions = ds.definitions_dict(plan=AnalysisPlan(primary="revenue"))
    if winsorization is not None:
        definitions["metrics"][0]["winsorization"] = winsorization
    con = ds.duckdb_connection(ds.event_rows())
    analysis_experiment, analysis_resolver = make_binding(
        con, Definitions.model_validate(definitions), experiment="exp"
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows = view_readout(analysis_experiment, analysis_resolver, metrics=["revenue"])
        assert {row.metric for row in rows} == {"revenue"}
        advisories = [
            warning.message
            for warning in caught
            if isinstance(warning.message, IncrementWarning)
            and warning.message.code == "analysis.cuped.covariate_unused"
        ]
        if advised is None:
            assert advisories == []
        else:
            assert [a.context["metric_names"] for a in advisories] == [advised]
    finally:
        analysis_resolver.close()
        con.disconnect()


@pytest.mark.slow
def test_declared_whole_window_rows_are_preserved_with_added_metrics(warehouse):
    from tests.parity_harness.comparison import nested_close

    experiment, resolver = _analysis(
        warehouse, AnalysisPlan(primary="revenue", secondaries=["purchase_rate"], q=0.1)
    )
    unadjusted = Method(name="unadjusted")
    without = lift_rows(view_readout(experiment, resolver, decision_method=unadjusted))
    combined = lift_rows(
        view_readout(
            experiment,
            resolver,
            exploratory_metrics=["rps", "revenue_cuped"],
            decision_method=unadjusted,
        )
    )
    assert nested_close(
        [row.model_dump() for row in without],
        [row.model_dump() for row in combined[: len(without)]],
    )
    added = combined[len(without) :]
    assert {row.metric for row in added} == {"rps", "revenue_cuped"}
    assert {row.role for row in added} == {"exploratory"}
    assert {row.multiplicity_status for row in added} == {"exploratory_unadjusted"}
    assert all(row.discovery is None and row.family_axes is None for row in added)
    narrowed = lift_rows(
        view_readout(
            experiment,
            resolver,
            metrics=["revenue"],
            exploratory_metrics=["rps"],
            decision_method=unadjusted,
        )
    )
    assert {row.metric for row in narrowed} == {"revenue", "rps"}
    assert nested_close(
        _rows([row for row in without if row.metric == "revenue"]),
        _rows([row for row in narrowed if row.metric == "revenue"]),
    )
    assert (
        next(row for row in narrowed if row.metric == "rps").multiplicity_status
        == "exploratory_unadjusted"
    )


@pytest.mark.integration
@pytest.mark.slow
def test_triggered_added_metric_reports_both_populations_without_changing_declared_family(
    triggered_warehouse,
):
    experiment, resolver = _triggered_analysis(
        triggered_warehouse,
        AnalysisPlan(primary="revenue"),
        delayed_trigger=True,
    )
    unadjusted = Method(name="unadjusted")
    without = _by_population(experiment, resolver, decision_method=unadjusted)
    added_names = set(ADDED)
    combined = _by_population(
        experiment, resolver, exploratory_metrics=list(ADDED), decision_method=unadjusted
    )
    combined_rows = [row for rows in combined.values() for row in rows]
    assert combined_rows and {row.analysis_population for row in combined_rows} == {
        "assigned",
        "triggered",
    }
    added_rows = [row for row in combined_rows if row.metric in added_names]
    assert {(row.metric, row.analysis_population) for row in added_rows} == {
        (name, population) for name in ADDED for population in ("assigned", "triggered")
    }
    assert {row.role for row in added_rows} == {"exploratory"}
    assert {row.multiplicity_status for row in added_rows} == {"exploratory_unadjusted"}
    for population, rows in combined.items():
        declared_without = [row.model_dump() for row in without[population]]
        declared_with = [row.model_dump() for row in rows if row.metric not in added_names]
        assert declared_with == declared_without
        assert rows.metadata is not None and without[population].metadata is not None
        declared_families = [
            family for family in rows.metadata.scope.families if family.name != "exploratory"
        ]
        assert [family.model_dump() for family in declared_families] == [
            family.model_dump()
            for family in without[population].metadata.scope.families
            if family.name != "exploratory"
        ]


def test_triggered_added_cuped_metric_returns_both_populations(triggered_warehouse):
    experiment, resolver = _triggered_analysis(
        triggered_warehouse,
        AnalysisPlan(primary="revenue"),
        delayed_trigger=True,
    )
    rows = _both_populations(
        experiment,
        resolver,
        metrics=[],
        exploratory_metrics=["revenue_cuped"],
        decision_method=CUPED,
    )
    assert rows and {row.analysis_population for row in rows} == {"assigned", "triggered"}
    assert {row.metric for row in rows} == {"revenue_cuped"}
    assert {row.role for row in rows} == {"exploratory"}


@pytest.fixture
def constant_covariate_warehouse():
    rows = ds.event_rows()
    for row in rows:
        if row["event"] == "purchase" and row["event_at"] < datetime(2025, 1, 10, 9):
            row["revenue"] = 3.0
    con = ds.duckdb_connection(rows)
    yield con
    con.disconnect()


@pytest.fixture
def zero_denominator_warehouse():
    rows = [
        row
        for row in ds.event_rows()
        if not (row["event"] == "session_end" and row["event_at"] < datetime(2025, 1, 19, 9))
    ]
    con = ds.duckdb_connection(rows)
    yield con
    con.disconnect()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_all_failed_methods_return_unavailable_rows(zero_denominator_warehouse):
    experiment, resolver = _analysis(zero_denominator_warehouse, AnalysisPlan(primary="revenue"))
    with pytest.warns(IncrementWarning):
        rows = view_readout(
            experiment,
            resolver,
            metrics=[],
            exploratory_metrics=["rps"],
            sensitivity_methods=[CUPED],
        )
    assert rows
    assert {row.metric for row in rows} == {"rps"}
    assert {row.failure_code for row in rows} == {
        "estimation.variance.ratio_moments_nonpositive_denominator_mean"
    }


@pytest.mark.slow
@pytest.mark.parametrize("source_fixture", ["warehouse", "triggered_warehouse"])
def test_capability_refusal_propagates_after_a_valid_sibling(request, monkeypatch, source_fixture):
    from increment.readouts import _passes

    con = request.getfixturevalue(source_fixture)
    plan = AnalysisPlan(primary="revenue")
    experiment, resolver = (
        _triggered_analysis(con, plan, delayed_trigger=True)
        if source_fixture == "triggered_warehouse"
        else _analysis(con, plan)
    )
    estimate_lift = _passes._estimate_lift
    attempted = []

    def refuse_conversion(*args, **kwargs):
        metric = kwargs["metrics"][0]
        attempted.append(metric.name)
        if metric.name == "purchase_rate":
            raise CapabilityError(
                "Exact counts are required.",
                code="estimation.binomial.exact_counts_required",
                context={"metric": "purchase_rate"},
            )
        return estimate_lift(*args, **kwargs)

    monkeypatch.setattr(_passes, "_estimate_lift", refuse_conversion)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            view_readout(
                experiment, resolver, metrics=["revenue"], exploratory_metrics=["purchase_rate"]
            )
        except CapabilityError as raised:
            assert raised.code == "estimation.binomial.exact_counts_required"
        else:
            pytest.fail(f"capability refusal converted to a partial result; calls={attempted!r}")
    assert not any(isinstance(warning.message, IncrementWarning) for warning in caught)
    assert "revenue" in attempted
    assert "purchase_rate" in attempted
    assert attempted.index("revenue") < attempted.index("purchase_rate")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_cuped_sensitivity_guard_keeps_the_decision_cell(constant_covariate_warehouse):
    experiment, resolver = _analysis(
        constant_covariate_warehouse,
        AnalysisPlan(primary="revenue_cuped", alternative="greater"),
    )
    with pytest.warns(IncrementWarning) as warnings:
        rows = lift_rows(view_readout(experiment, resolver, sensitivity_methods=[CUPED]))

    assert {
        warning.message.code
        for warning in warnings
        if isinstance(warning.message, IncrementWarning)
    } == {"readouts.run.cell_refused"}
    decision = next(row for row in rows if row.method_role == "decision")
    sensitivity = next(row for row in rows if row.method_role == "sensitivity")
    assert decision.method == "unadjusted" and decision.lift is not None
    assert decision.alternative == sensitivity.alternative == "greater"
    assert sensitivity.method == "cuped" and sensitivity.lift is None
    assert sensitivity.failure_code == "estimation.cuped.covariate_zero_variance"
    assert sensitivity.failure_context == {
        "weighted_var_x": 0.0,
        "method": "cuped",
    }
    assert rows.metadata is not None
    cuped_cell = next(
        record
        for record in rows.metadata.cells
        if record.cell.method == "cuped" and record.cell.method_role == "sensitivity"
    )
    assert cuped_cell.failure is not None
    assert cuped_cell.failure.code == sensitivity.failure_code
    assert cuped_cell.failure.context == sensitivity.failure_context
    assert cuped_cell.cell.alternative == "greater"


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_triggered_added_bad_metric_preserves_typed_cell_identity_and_reason(
    triggered_warehouse,
):
    experiment, resolver = _triggered_analysis(
        triggered_warehouse,
        AnalysisPlan(primary="revenue"),
        include_constant_metric=True,
        delayed_trigger=True,
    )
    with pytest.warns(IncrementWarning) as warnings:
        rows = _both_populations(
            experiment,
            resolver,
            metrics=[],
            exploratory_metrics=["rps", "constant_session"],
            decision_method=Method(name="unadjusted"),
        )
    assert {
        warning.message.code
        for warning in warnings
        if isinstance(warning.message, IncrementWarning)
    } == {"readouts.run.cell_refused"}
    good = [row for row in rows if row.metric == "rps"]
    bad = [row for row in rows if row.metric == "constant_session"]
    assert {row.analysis_population for row in good} == {"assigned", "triggered"}
    assert {row.analysis_population for row in bad} == {"assigned", "triggered"}
    assert all(row.lift is not None for row in good)
    assert all(row.lift is None for row in bad)
    contexts = [row.failure_context for row in bad if row.failure_context is not None]
    assert len(contexts) == len(bad)
    assert all(context["metric"] == "constant_session" for context in contexts)
    assert {context["reason"] for context in contexts} == {"zero_variance"}


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_triggered_ratio_guard_keeps_its_failed_cell_and_good_metric_siblings(
    triggered_warehouse_without_followup_sessions,
):
    experiment, resolver = _triggered_analysis(
        triggered_warehouse_without_followup_sessions,
        AnalysisPlan(primary="revenue"),
        delayed_trigger=True,
    )
    with pytest.warns(IncrementWarning) as warnings:
        rows = _both_populations(
            experiment, resolver, metrics=[], exploratory_metrics=["rps", "revenue_cuped"]
        )
    advisory_codes = {
        warning.message.code
        for warning in warnings
        if isinstance(warning.message, IncrementWarning)
    }
    assert advisory_codes == {
        "analysis.cuped.covariate_unused",
        "readouts.run.cell_refused",
    }
    advisory = next(
        warning.message
        for warning in warnings
        if isinstance(warning.message, IncrementWarning)
        and warning.message.code == "analysis.cuped.covariate_unused"
    )
    assert advisory.context["metric_names"] == ("rps", "revenue_cuped")
    ratio_rows = [row for row in rows if row.metric == "rps"]
    assert {row.role for row in rows} == {"exploratory"}
    cuped_rows = [row for row in rows if row.metric == "revenue_cuped"]
    assert {row.analysis_population for row in ratio_rows} == {"assigned", "triggered"}
    assert {row.analysis_population for row in cuped_rows} == {"assigned", "triggered"}
    assert next(row for row in ratio_rows if row.analysis_population == "assigned").lift
    failed = next(row for row in ratio_rows if row.analysis_population == "triggered")
    assert failed.lift is None
    assert failed.failure_code == "estimation.variance.ratio_moments_nonpositive_denominator_mean"
    assert failed.sampling_reason_code == failed.failure_code
    assert failed.failure_context == {
        "group_id": "treatment",
        "metric": "rps",
        "d_bar": 0.0,
        "method": "unadjusted",
    }
    assert all(row.lift is not None for row in cuped_rows)


@pytest.mark.slow
@pytest.mark.parametrize("alpha", PLAN_ALPHAS)
@pytest.mark.parametrize("correction", ["none", "bonferroni", "bh"])
@pytest.mark.parametrize("name", ADDED)
def test_added_breakout_rows_equal_the_metric_declared_in_its_own_plan(
    warehouse, name, correction, alpha
):
    view = MultiplicitySpec(correction=correction)
    declared_plan = AnalysisPlan(alpha=alpha, primary=name, view_multiplicity=view)
    added_plan = AnalysisPlan(alpha=alpha, primary="revenue", view_multiplicity=view)
    declared = view_readout(
        *_analysis(warehouse, declared_plan, breakout=True), View(view="breakout", grain="total")
    )
    added = view_readout(
        *_analysis(warehouse, added_plan, breakout=True),
        View(view="breakout", grain="total"),
        metrics=[],
        exploratory_metrics=[name],
    )
    assert declared and {row.role for row in added} == {"exploratory"}
    expected_status = (
        "exploratory_family" if correction in ("bh", "bonferroni") else "exploratory_unadjusted"
    )
    assert {row.multiplicity_status for row in added} == {expected_status}
    frame = added.to_frame(backend="pandas")
    assert isinstance(frame, pd.DataFrame)
    assert set(frame["multiplicity_status"]) == {expected_status}
    assert _rows(added) == _rows(declared)


def test_uncorrected_secondary_breakout_has_no_family(warehouse):
    plan = AnalysisPlan(
        primary="revenue",
        secondaries=["purchase_rate"],
        view_multiplicity=MultiplicitySpec(correction="none"),
    )
    rows = view_readout(
        *_analysis(warehouse, plan, breakout=True),
        View(view="breakout", grain="total"),
        metrics=["purchase_rate"],
    )
    assert rows and rows.metadata is not None
    assert {row.role for row in rows} == {"exploratory"}
    assert {row.multiplicity_status for row in rows} == {"exploratory_unadjusted"}
    assert not rows.metadata.scope.families
    assert all(row.family_id is None for row in rows)


def test_breakout_bh_uses_one_joint_family_for_primary_and_secondary(warehouse):
    from increment.estimation.readout_types import CellKey

    plan = AnalysisPlan(
        primary="revenue",
        secondaries=["purchase_rate"],
        q=0.1,
        view_multiplicity=MultiplicitySpec(correction="bh"),
    )
    rows = view_readout(
        *_analysis(warehouse, plan, breakout=True),
        View(view="breakout", grain="total"),
        metrics=["revenue", "purchase_rate"],
    )
    assert rows and rows.metadata is not None
    (family,) = rows.metadata.scope.families
    assert family.name == "breakout"
    assert family.family is not None
    assert family.family.correction == "bh"
    assert family.family.q == pytest.approx(0.1)
    assert family.family.axes == ("metric", "arm", "segment")
    assert {cell.metric for cell in family.members} == {"revenue", "purchase_rate"}
    decision_rows = [row for row in rows if row.method_role == "decision"]
    assert set(family.members) == {CellKey.from_row(row) for row in decision_rows}
    assert {row.family_id for row in decision_rows} == {family.family_id}


def test_added_segmented_asof_bonferroni_rows_are_disclosed_as_family(warehouse):
    plan = AnalysisPlan(
        primary="revenue",
        view_multiplicity=MultiplicitySpec(correction="bonferroni"),
    )
    experiment, resolver = _analysis(warehouse, plan, breakout=True)
    rows = view_readout(
        experiment,
        resolver,
        View(view="asof", grain="asof", segment=BreakoutIdentity("store", None)),
        metrics=[],
        exploratory_metrics=["purchase_rate"],
    )
    assert rows and {row.role for row in rows} == {"exploratory"}
    assert {row.multiplicity_status for row in rows} == {"exploratory_family"}
    frame = rows.to_frame(backend="pandas")
    assert isinstance(frame, pd.DataFrame)
    assert set(frame["multiplicity_status"]) == {"exploratory_family"}


def test_asof_view_families_are_scoped_by_metric_and_look(warehouse):
    plan = AnalysisPlan(
        primary="revenue",
        view_multiplicity=MultiplicitySpec(correction="bonferroni"),
    )
    results = view_readout(
        *_analysis(warehouse, plan, breakout=True),
        View(view="asof", grain="asof", segment=BreakoutIdentity("store", None)),
        metrics=[],
        exploratory_metrics=["purchase_rate", "rps"],
    )

    assert results and results.metadata is not None
    families = results.metadata.scope.families
    assert families
    scopes = []
    for family in families:
        family_scopes = {(member.metric, member.ds) for member in family.members}
        assert len(family_scopes) == 1
        scopes.extend(family_scopes)
    assert len(scopes) == len(set(scopes))


@pytest.mark.slow
def test_declared_breakout_rows_are_identical_with_added_metrics(warehouse):
    experiment, resolver = _analysis(
        warehouse,
        AnalysisPlan(
            primary="revenue",
            secondaries=["purchase_rate"],
            view_multiplicity=MultiplicitySpec(correction="bh"),
        ),
        breakout=True,
    )
    without = view_readout(experiment, resolver, View(view="breakout", grain="total"))
    combined = view_readout(
        experiment, resolver, View(view="breakout", grain="total"), exploratory_metrics=["rps"]
    )
    assert [row.model_dump() for row in combined[: len(without)]] == [
        row.model_dump() for row in without
    ]
    assert {row.metric for row in combined[len(without) :]} == {"rps"}


@pytest.mark.parametrize("alpha", PLAN_ALPHAS)
@pytest.mark.parametrize("name", ADDED)
@pytest.mark.slow
def test_added_day_axis_rows_equal_the_metric_declared_in_its_own_plan(warehouse, name, alpha):
    declared = _analysis(warehouse, AnalysisPlan(alpha=alpha, primary=name))
    added = _analysis(warehouse, AnalysisPlan(alpha=alpha, primary="revenue"))
    lift = view_readout(
        *added, View(view="asof", grain="asof"), metrics=[], exploratory_metrics=[name]
    )
    assert lift and {row.role for row in lift} == {"exploratory"}
    assert {row.multiplicity_status for row in lift} == {"exploratory_unadjusted"}
    assert _rows(lift) == _rows(view_readout(*declared, View(view="asof", grain="asof")))
    for values_scope in (
        View(view="asof", grain="asof", values=True),
        View(view="daily", grain="daily", values=True),
    ):
        values = view_readout(*added, values_scope, metrics=[], exploratory_metrics=[name])
        assert values and _rows(values) == _rows(view_readout(*declared, values_scope))
    both = view_readout(*added, View(view="asof", grain="asof"), exploratory_metrics=[name])
    assert [row.role for row in both if row.metric == "revenue"] == [
        row.role
        for row in view_readout(*added, View(view="asof", grain="asof"))
        if row.metric == "revenue"
    ]


def test_daily_and_default_asof_views_do_not_claim_whole_window_selection(warehouse):
    experiment, resolver = _analysis(
        warehouse,
        AnalysisPlan(primary="revenue", secondaries=["purchase_rate"], q=0.1),
    )

    for rows in (
        view_readout(experiment, resolver, View(view="daily", grain="daily")),
        view_readout(experiment, resolver, View(view="asof", grain="asof")),
    ):
        assert rows
        assert rows.metadata is not None
        assert all(family.family is None for family in rows.metadata.scope.families)
        assert all(row.family_q is None for row in rows)


@pytest.mark.slow
@pytest.mark.parametrize("name", ADDED)
@pytest.mark.parametrize("alpha", [0.01, 0.1])
def test_an_added_metric_keeps_the_plan_alpha_in_every_lift_view(warehouse, name, alpha):
    experiment, resolver = _analysis(
        warehouse, AnalysisPlan(alpha=alpha, primary="revenue"), breakout=True
    )
    unadjusted = Method(name="unadjusted")
    reads = {
        "run": view_readout(
            experiment, resolver, metrics=[], exploratory_metrics=[name], decision_method=unadjusted
        ),
        "run_asof_lift": view_readout(
            experiment,
            resolver,
            View(view="asof", grain="asof"),
            metrics=[],
            exploratory_metrics=[name],
        ),
        "run_breakout": view_readout(
            experiment,
            resolver,
            View(view="breakout", grain="total"),
            metrics=[],
            exploratory_metrics=[name],
        ),
    }
    for view, rows in reads.items():
        nominal = _nominal_alphas(rows)
        assert nominal, view
        assert nominal == pytest.approx([alpha] * len(nominal), abs=1e-12), view


@pytest.mark.parametrize("alpha", [0.01, 0.1])
def test_a_day_source_over_an_added_metric_tests_it_at_the_plan_alpha(warehouse, alpha):
    experiment, resolver = _analysis(warehouse, AnalysisPlan(alpha=alpha, primary="revenue"))
    added = next(
        metric for metric in available_metrics(experiment, resolver) if metric.name == "rps"
    )
    day = bound_source(resolver).day_source(
        metrics=(*workflows.metrics(experiment, resolver), added)
    )
    procedures = day.context.plan.procedures
    assert procedures["rps"].alpha == pytest.approx(alpha, abs=1e-12)
    assert procedures["revenue"].alpha == pytest.approx(alpha, abs=1e-12)


def test_dimensioned_daily_reads_keep_their_refusal_of_undeclared_metrics(warehouse):
    experiment, resolver = _analysis(warehouse, AnalysisPlan(primary="revenue"), breakout=True)
    scope = View.daily(values=True, segment=(BreakoutIdentity("store", None),))
    with pytest.raises(CodedError) as refused:
        view_readout(
            experiment,
            resolver,
            scope,
            metrics=[],
            exploratory_metrics=["purchase_rate"],
        )
    assert refused.value.code == "facade.analysis.undeclared_metric_for_dimension"
    restored = Experiment.from_json(replace(experiment, views=(scope,)).to_json())
    status = runnable(restored, "purchase_rate")["randomized.unadjusted"]
    assert [(error.code, error.context) for error in status.static_refusals] == [
        (refused.value.code, refused.value.context)
    ]


def test_daily_lift_preflight_refuses_an_exploratory_option_the_view_cannot_run(warehouse):
    experiment, reader = _analysis(warehouse, AnalysisPlan(primary="revenue"))
    scope = View.daily()
    with reader, pytest.raises(CodedError) as executed:
        view_readout(experiment, reader, scope, exploratory_metrics=["purchase_rate"])
    assert executed.value.code == "kernel.run.execution_unavailable"

    restored = Experiment.from_json(replace(experiment, views=(scope,)).to_json())
    status = runnable(restored, "purchase_rate")["randomized.unadjusted"]
    assert [(error.code, error.context) for error in status.static_refusals] == [
        (executed.value.code, executed.value.context)
    ]


def test_dimensioned_asof_lift_serves_added_metrics_as_exploratory_rows(warehouse):
    experiment, resolver = _analysis(warehouse, AnalysisPlan(primary="revenue"), breakout=True)
    rows = view_readout(
        experiment,
        resolver,
        View(view="asof", grain="asof", segment=BreakoutIdentity("store", None)),
        metrics=[],
        exploratory_metrics=["purchase_rate"],
    )
    assert rows and {row.metric for row in rows} == {"purchase_rate"}
    assert {row.role for row in rows} == {"exploratory"}
    assert {row.dimension for row in rows} == {"store"}


CALLS: dict[str, View] = {
    "run": View(view="run", grain="total"),
    "run_breakout": View(view="breakout", grain="total"),
    "run_asof_lift": View(view="asof", grain="asof"),
    "run_asof": View(view="asof", grain="asof", values=True),
    "run_daily": View(view="daily", grain="daily", values=True),
}


@pytest.mark.parametrize("method", CALLS)
@pytest.mark.parametrize(
    ("names", "unknown", "declared"),
    [
        (["nope"], ["nope"], []),
        (["revenue"], [], ["revenue"]),
        (["rps", "nope", "revenue"], ["nope"], ["revenue"]),
    ],
)
def test_unknown_or_declared_names_are_refused_before_any_query(method, names, unknown, declared):
    con = ds.duckdb_connection()
    analysis = _analysis(con, AnalysisPlan(primary="revenue"), breakout=True)
    con.disconnect()  # any query from here on fails, so a coded refusal precedes every read
    with pytest.raises(CodedError) as refused:
        view_readout(*analysis, CALLS[method], exploratory_metrics=names)
    assert refused.value.code == UNAVAILABLE
    assert refused.value.context["unknown_names"] == tuple(unknown)
    assert refused.value.context["declared_names"] == tuple(declared)


def test_a_repeated_added_name_is_refused_with_the_duplicate_code(warehouse):
    experiment, resolver = _analysis(warehouse, AnalysisPlan(primary="revenue"))
    with pytest.raises(CodedError) as refused:
        view_readout(experiment, resolver, exploratory_metrics=["rps", "rps"])
    assert refused.value.code == "facade.analysis_config.duplicate_metric_name"


def _sequential_analysis(con: Any) -> tuple[Any, Any]:
    plan = AnalysisPlan(
        primary="revenue",
        inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
    )
    allocation = {"control": 0.5, "treatment": 0.5}
    defs = Definitions.model_validate(
        ds.definitions_dict(plan=plan, allocation=allocation, breakout=True)
    )
    experiment = defs.experiment("exp")
    assert experiment is not None
    bound = bind_automatic_sequential_plan(
        experiment.plan,
        [m for m in defs.metrics if m.name in experiment.metric_names],
        design=Randomized(control_group="control", allocation=allocation),
        source_id=experiment.name,
        source_mapping=native_observation_mapping(defs, experiment, on_mixed_assignment="error"),
        pre_period_covariate=experiment.n_pre_periods > 0,
    )
    return make_binding(con, defs, experiment="exp", plan=bound)


def test_sequential_plans_refuse_added_metrics_and_uncorrected_segments(warehouse):
    analysis = _sequential_analysis(warehouse)
    for scope in CALLS.values():
        with pytest.raises(CodedError) as refused:
            view_readout(*analysis, scope, exploratory_metrics=["purchase_rate"])
        assert refused.value.code == "facade.analysis.exploratory_metrics_sequential"
    experiment, reader = analysis
    restored = Experiment.from_json(experiment.to_json())
    with pytest.raises(CodedError) as executed:
        run_views(experiment, reader, exploratory_metrics=["purchase_rate"])
    with pytest.raises(CodedError) as preflight:
        runnable(restored, "purchase_rate")
    assert executed.value.code == "facade.analysis.exploratory_metrics_sequential"
    assert preflight.value.code == executed.value.code
    assert dict(preflight.value.context) == dict(executed.value.context) | {"method": "runnable"}
    (declared,) = experiment_definition(*analysis).breakouts
    with pytest.raises(CodedError) as refused:
        _dashboard_capture.dashboard_breakout_reads(
            analysis[1]._binding, declared
        ).uncorrected_segments(metrics=["revenue"])
    assert refused.value.code == "facade.analysis.uncorrected_segments_sequential"


def test_offline_preflight_checks_cluster_compatibility_of_added_quantile(warehouse):
    definitions = ds.definitions_dict(plan=AnalysisPlan(primary="revenue"))
    definitions["experiments"][0]["cluster"] = "store_id"
    definitions["metrics"].append(
        {
            "type": "quantile",
            "name": "p90",
            "entity": "user_id",
            "fact": "purchase",
            "quantile": 0.9,
        }
    )
    experiment, reader = make_binding(
        warehouse, Definitions.model_validate(definitions), experiment="exp"
    )
    with reader, pytest.raises(CodedError) as executed:
        run_views(experiment, reader, exploratory_metrics=["p90"])
    assert executed.value.code == "arm.metric.quantile_cluster"

    restored = Experiment.from_json(experiment.to_json())
    status = runnable(restored, "p90")["randomized.unadjusted"]
    assert [(error.code, error.context) for error in status.static_refusals] == [
        (executed.value.code, executed.value.context)
    ]
    assert not runnable(restored, "revenue")["randomized.unadjusted"].static_refusals


def test_offline_preflight_keeps_preperiod_covariates_for_added_metric(warehouse):
    experiment, reader = _analysis(warehouse, AnalysisPlan(primary="revenue"))
    method = Method(
        name="cuped",
        variance_reduction="cuped",
        covariates=(
            CupedCovariateBinding(
                name="pre_spend",
                kind="continuous",
                measure={"fact": "purchase", "aggregation": "sum", "window_days": 7},
            ),
        ),
    )
    selected = replace(
        experiment, request_options={"metrics": [], "decision_method": method.model_dump()}
    )
    with reader:
        result = run_views(selected, reader, exploratory_metrics=["revenue_cuped"])
    assert result.cells and any(cell.summary is not None for cell in result.cells)

    restored = Experiment.from_json(selected.to_json())
    assert not runnable(restored, "revenue_cuped")["randomized.cuped"].static_refusals


@pytest.mark.slow
@pytest.mark.parametrize("correction", ["none", "bonferroni", "bh"])
def test_uncorrected_segments_are_the_unadjusted_run_breakout_rows(warehouse, correction):
    names = ["revenue", "purchase_rate"]
    plan = AnalysisPlan(
        primary="revenue",
        secondaries=["purchase_rate"],
        view_multiplicity=MultiplicitySpec(correction=correction),
    )
    analysis = _analysis(warehouse, plan, breakout=True)
    (declared,) = experiment_definition(*analysis).breakouts
    reads = _dashboard_capture.dashboard_breakout_reads(analysis[1]._binding, declared)
    uncorrected = reads.uncorrected_segments(metrics=names)
    standalone = view_readout(
        *_analysis(
            warehouse,
            plan.model_copy(update={"view_multiplicity": MultiplicitySpec(correction="none")}),
            breakout=True,
        ),
        View(view="breakout", grain="total"),
        metrics=names,
    )
    assert uncorrected and _rows(uncorrected) == _rows(standalone)
    assert all(row.family_q is None and row.discovery is None for row in uncorrected)
    if correction == "none":
        assert _rows(uncorrected) == _rows(
            view_readout(*analysis, View(view="breakout", grain="total"), metrics=names)
        )
        return
    corrected = {
        (row.metric, row.group_id, row.dimension_value): row
        for row in view_readout(*analysis, View(view="breakout", grain="total"), metrics=names)
    }
    for row in uncorrected:
        wide = corrected[row.metric, row.group_id, row.dimension_value]
        assert _width(row) <= _width(wide) + 1e-12


def test_uncorrected_segments_carry_added_metrics_as_exploratory_rows(warehouse):
    analysis = _analysis(warehouse, AnalysisPlan(primary="revenue"), breakout=True)
    (declared,) = experiment_definition(*analysis).breakouts
    rows = _dashboard_capture.dashboard_breakout_reads(
        analysis[1]._binding, declared
    ).uncorrected_segments(metrics=[], exploratory_metrics=["purchase_rate"])
    assert rows and {row.metric for row in rows} == {"purchase_rate"}
    assert all(row.role == "exploratory" and row.family_q is None for row in rows)


@pytest.mark.slow
def test_dashboard_snapshot_pins_and_serves_added_metrics():
    con: Any = ds.duckdb_connection()
    try:
        experiment, resolver = _analysis(con, AnalysisPlan(primary="revenue"), breakout=True)
        (declared,) = experiment_definition(experiment, resolver).breakouts
        added = [
            metric
            for metric in available_metrics(experiment, resolver)
            if metric.name == "purchase_rate"
        ]
        names = [metric.name for metric in added]

        def read(binding: Any) -> dict[str, list[dict[str, Any]]]:
            reads = _dashboard_capture.dashboard_breakout_reads(binding, declared)
            return {
                "whole": _rows(
                    view_readout(
                        *builders.resolver_for(binding),
                        metrics=[],
                        exploratory_metrics=names,
                        decision_method=Method(name="unadjusted"),
                    )
                ),
                "segments": _rows(reads.run_breakout(metrics=[], exploratory_metrics=names)),
                "asof": _rows(reads.run_asof_lift(metrics=[], exploratory_metrics=names)),
            }

        baseline = read(resolver._binding)
        assert all(baseline.values())

        def read_after_mutation(capture: Any) -> Any:
            con.raw_sql(
                "DELETE FROM events WHERE event = 'purchase' AND user_id LIKE 't%' "
                "AND event_at >= timestamp '2025-01-10 09:00' "
                "AND event_at < timestamp '2025-01-11 09:00'"
            )
            return read(capture.binding)

        pinned = _dashboard_capture.capture_dashboard(
            resolver._binding,
            read_after_mutation,
            metrics=[*workflows.metrics(experiment, resolver), *added],
        )
        assert pinned == baseline
        assert read(resolver._binding)["whole"] != baseline["whole"], (
            "the mutation must be visible unpinned"
        )
    finally:
        con.disconnect()


def _refusals_of_every_new_code(warehouse) -> list[CodedError]:
    refusals: list[CodedError] = []
    analysis_experiment, analysis_resolver = _analysis(
        warehouse, AnalysisPlan(primary="revenue"), breakout=True
    )
    with pytest.raises(CodedError) as refused:
        view_readout(analysis_experiment, analysis_resolver, exploratory_metrics=["nope"])
    refusals.append(refused.value)
    sequential = _sequential_analysis(warehouse)
    with pytest.raises(CodedError) as refused:
        view_readout(*sequential, exploratory_metrics=["purchase_rate"])
    refusals.append(refused.value)
    (declared,) = experiment_definition(*sequential).breakouts
    with pytest.raises(CodedError) as refused:
        _dashboard_capture.dashboard_breakout_reads(
            sequential[1]._binding, declared
        ).uncorrected_segments(metrics=["revenue"])
    refusals.append(refused.value)
    seam_experiment, seam_resolver = from_frame(
        _unit_summary(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[_revenue_spec()],
    )
    with pytest.raises(CodedError) as refused:
        view_readout(seam_experiment, seam_resolver, exploratory_metrics=["purchase_rate"])
    refusals.append(refused.value)
    with pytest.raises(CodedError) as refused:
        available_metrics(seam_experiment, seam_resolver)
    refusals.append(refused.value)
    return refusals


def _unit_summary():
    con = ds.duckdb_connection()
    try:
        return ds.unit_summary_frame(con)
    finally:
        con.disconnect()


def _revenue_spec():
    from increment.frame import MetricSpec

    return MetricSpec(name="revenue", type="mean", missing="zero", preferred_direction="increase")


def test_every_new_refusal_survives_pickle_and_deepcopy(warehouse):
    refusals = _refusals_of_every_new_code(warehouse)
    assert {r.code for r in refusals} == {
        UNAVAILABLE,
        "facade.analysis.exploratory_metrics_sequential",
        "facade.analysis.uncorrected_segments_sequential",
        "facade.analysis.exploratory_metrics_source_limited",
    }
    for refusal in refusals:
        for clone in (copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
            assert type(clone) is type(refusal)
            assert clone.code == refusal.code
            assert dict(clone.context) == dict(refusal.context)
            assert str(clone) == str(refusal)


@pytest.mark.integration
def test_exploratory_metric_families_share_one_capture():
    from increment.evidence import EvidenceScope, evidence_provider
    from increment.kernel.context import EvidenceExecutionContext
    from tests.parity_harness.comparison import nested_close

    con = ds.duckdb_connection()
    experiment, resolver = _analysis(con, AnalysisPlan(primary="revenue"))
    context = None
    try:

        def run_exploratory(execution_context=None):
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                result = view_readout(
                    experiment,
                    resolver,
                    exploratory_metrics=["rps"],
                    execution_context=execution_context,
                )
            assert any(isinstance(item.message, IncrementWarning) for item in observed)
            return result

        expected = run_exploratory()
        source = bound_source(resolver)
        exploratory = source.exploratory_source(
            metrics=(
                next(
                    metric
                    for metric in available_metrics(experiment, resolver)
                    if metric.name == "rps"
                ),
            )
        )
        metrics = tuple(exploratory.context.metrics)
        context = EvidenceExecutionContext(
            evidence_provider(source),
            EvidenceScope(
                metrics=metrics,
                horizon_metrics=metrics,
                configs=(*source.context.configs, *exploratory.context.configs),
                snapshot=True,
                execution=True,
            ),
            run_id="explicit-exploratory-family",
            coherence="captured",
            shared_capture=True,
        )
        context.open()
        cast(Any, con).raw_sql("UPDATE events SET revenue = revenue * 10 WHERE user_id LIKE 't%'")
        rows = run_exploratory(context)
        assert nested_close(_rows(rows), _rows(expected))
        assert rows.metadata is not None
        assert len(rows.metadata.captures) == 1
        assert rows.metadata.captures[0].coherence == "captured"
        with context.borrow() as provider:
            assert provider is not None
        repeated = run_exploratory(context)
        assert nested_close(_rows(repeated), _rows(expected))
    finally:
        if context is not None:
            context.close()
        resolver.close()
        con.disconnect()


@pytest.mark.integration
@pytest.mark.slow
def test_declared_horizon_matches_origin_with_exploratory_metrics():
    from datetime import timedelta

    plan = AnalysisPlan(primary="revenue", secondaries=["latency"], q=0.1)
    definitions = ds.definitions_dict(plan=plan)
    revenue = next(metric for metric in definitions["metrics"] if metric["name"] == "revenue")
    revenue["aggregation"] = "avg_calendar_day"
    revenue.pop("window_days")
    definitions["fact_sources"][0]["facts"].append({"name": "latency_sample", "column": "latency"})
    definitions["metrics"].append(
        {
            "type": "mean",
            "name": "latency",
            "entity": "user_id",
            "fact": "latency_sample",
            "aggregation": "avg_calendar_day",
            "preferred_direction": "increase",
        }
    )
    definitions["experiments"][0]["end"] = None
    rows = ds.event_rows()
    for row in rows:
        if row["user_id"] in {"t0", "t1"}:
            row["event_at"] += timedelta(days=1)
    rows.extend(
        [
            {
                "user_id": "t0",
                "event_at": datetime(2025, 1, 25, 12),
                "event": "latency_sample",
                "group_id": None,
                "experiment_id": None,
                "store_id": None,
                "revenue": None,
                "sess": 0,
                "latency": 5.0,
            },
            {
                "user_id": "t0",
                "event_at": datetime(2025, 1, 26, 12),
                "event": "session_end",
                "group_id": None,
                "experiment_id": None,
                "store_id": None,
                "revenue": None,
                "sess": 1,
                "latency": None,
            },
        ]
    )
    con: Any = ds.duckdb_connection(rows)
    analysis_experiment, analysis_resolver = make_binding(
        con, Definitions.model_validate(definitions), experiment="exp"
    )
    baseline = view_readout(
        analysis_experiment,
        analysis_resolver,
        metrics=["revenue"],
        decision_method=Method(name="unadjusted"),
    )
    try:
        combined = view_readout(
            analysis_experiment,
            analysis_resolver,
            metrics=["revenue"],
            exploratory_metrics=["rps"],
            decision_method=Method(name="unadjusted"),
            coherence="captured",
        )
        assert combined.metadata is not None
        assert {
            cell.metric
            for source in combined.metadata.scope.by_source.values()
            for cell in source.cells
        } == {"revenue", "rps"}
        con.raw_sql(
            """
            UPDATE events SET revenue = revenue * 10
            WHERE revenue IS NOT NULL
              AND user_id IN (
                SELECT user_id FROM events
                WHERE event = 'exposure' AND group_id = 'treatment'
              )
            """
        )
        live_after = view_readout(
            analysis_experiment,
            analysis_resolver,
            metrics=["revenue"],
            decision_method=Method(name="unadjusted"),
        )
        combined_revenue = [row for row in combined if row.metric == "revenue"]
        assert len(combined_revenue) == len(baseline) == 1
        assert _rows(combined_revenue)[0]["lift"]["value"] == pytest.approx(
            _rows(baseline)[0]["lift"]["value"]
        )
        assert _rows(baseline)[0]["lift"]["value"] == pytest.approx(0.14452380952380658)
        assert _rows(live_after) != _rows(baseline)
        restored = type(combined.metadata).model_validate_json(combined.metadata.model_dump_json())
        assert restored.captures == combined.metadata.captures
    finally:
        analysis_resolver.close()
        con.disconnect()


@pytest.mark.integration
@pytest.mark.slow
def test_exploratory_trigger_refuses_before_shared_capture():
    con = ds.duckdb_connection()
    experiment, resolver = _analysis(con, AnalysisPlan(primary="revenue"))
    con.disconnect()
    try:
        with pytest.raises(CodedError) as refused:
            view_readout(experiment, resolver, exploratory_metrics=["rps"], population="triggered")
        assert refused.value.code == "facade.analysis.trigger_unsupported"
    finally:
        resolver.close()


@pytest.mark.integration
def test_exploratory_custom_provider_keeps_per_metric_capture_metadata():
    from increment.evidence import EvidenceProvider, evidence_provider
    from increment.frame import from_unit_summary
    from increment.readouts import run

    n_arm = 40
    frame = pd.DataFrame(
        {
            "unit": range(2 * n_arm),
            "group": ["control"] * n_arm + ["treatment"] * n_arm,
            "revenue": [float(i % 5 + 1) for i in range(2 * n_arm)],
            "purchase_rate": [float(i % 2) for i in range(n_arm)]
            + [float(i % 4 != 0) for i in range(n_arm)],
        }
    )
    source = from_unit_summary(
        frame,
        unit="unit",
        group="group",
        control="control",
        metrics={"revenue": "mean", "purchase_rate": "mean"},
        plan=AnalysisPlan(primary="revenue", secondaries=["purchase_rate"]),
    )
    adapter = evidence_provider(source)

    class Provider(EvidenceProvider):
        evidence = adapter.evidence
        context = adapter.context

        def __getattr__(self, name):
            return getattr(adapter, name)

        def scope(self, request):
            return adapter.scope(request)

    rows = run(
        Provider(),
        metrics=["revenue", "purchase_rate"],
        decision_method=Method(name="unadjusted"),
        coherence="captured",
    )
    metadata = rows.metadata
    assert metadata is not None
    assert metadata.effective_modes == {"revenue": "provider", "purchase_rate": "provider"}
    assert metadata.captures == ()
    assert len(metadata.scope.by_source) == 1
    (source_scope,) = metadata.scope.by_source.values()
    assert {cell.metric for cell in source_scope.cells} == {"revenue", "purchase_rate"}
    assert {row.source_snapshot_id for row in metadata.cells} == {source_scope.source_snapshot_id}


@pytest.mark.integration
def test_exploratory_live_results_retain_live_coherence_metadata():
    con = ds.duckdb_connection()
    experiment, resolver = _analysis(con, AnalysisPlan(primary="revenue"))
    try:
        rows = view_readout(
            experiment,
            resolver,
            exploratory_metrics=["rps"],
            decision_method=Method(name="unadjusted"),
            coherence="live",
        )
        metadata = rows.metadata
        assert metadata is not None
        assert metadata.coherence == "live"
        assert metadata.effective_modes
        assert set(metadata.effective_modes.values()) == {"live"}
        assert {capture.coherence for capture in metadata.captures} == {"live"}
        assert {
            tuple(sorted({cell.metric for cell in source.cells}))
            for source in metadata.scope.by_source.values()
        } == {("rps",), ("revenue",)}
        assert {len(source.cells) for source in metadata.scope.by_source.values()} == {1}
        # Two source scopes belong to one shared live execution context.
        assert len(metadata.captures) == 1
        import json

        from increment.tables import estimates_to_readout

        exported = estimates_to_readout(rows)
        assert all(row["coherence"] == "live" for row in exported)
        modes_cells = [row["effective_modes"] for row in exported]
        assert all(
            isinstance(cell, str) and json.loads(cell) == metadata.effective_modes
            for cell in modes_cells
        )
    finally:
        resolver.close()
        con.disconnect()


pytestmark = pytest.mark.integration
