from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from increment import (
    AdjustmentSet,
    IdentificationGate,
    MetricSpec,
    Observational,
    from_definitions,
    from_frame,
)
from increment.declarations import ADJUSTMENTS, EstimatorRef, Method, MomentsSpec, UnitRowsSpec
from increment.errors import CodedError
from increment.estimators.registry import (
    ESTIMATORS,
    estimator_id,
    load,
    observational_estimator_id,
    randomized_estimator_id,
    register,
    routes,
)
from increment.evidence import (
    CountsRequest,
    EvidenceCapabilities,
    MethodFitRequest,
    MomentsRequest,
    UnitRowsRequest,
    require_evidence,
)
from tests.analysis_factory import view_readout


def test_every_legacy_name_resolves_to_its_registered_adjustment():
    for name in ("iptw", "dml", "aipw"):
        assert load(estimator_id(Method(name=name))) is ADJUSTMENTS.get(name)


def test_custom_adjustment_registration_is_a_first_class_estimator():
    from tests.estimation.registry_helpers import registered_adjustment

    def fn(*_args, **_kwargs):
        return []

    name = "registry_test_custom_adjustment"
    estimator = f"observational.{name}"
    with registered_adjustment(name, fn):
        assert Method(name=name).is_observational
        assert estimator_id(Method(name=name)) == estimator
        assert load(estimator) is fn
    assert not Method(name=name).is_observational
    assert estimator not in ESTIMATORS
    with pytest.raises(CodedError):
        ADJUSTMENTS.get(name)


@pytest.mark.parametrize("name", ["naive", "unadjusted"])
def test_unadjusted_method_keeps_randomized_dispatch_when_name_is_registered(name):
    from tests.estimation.registry_helpers import registered_adjustment

    with registered_adjustment(name, lambda *_args, **_kwargs: []):
        method = Method.unadjusted(name=name)

        assert not method.is_observational
        assert estimator_id(method) == "randomized.unadjusted"


def test_unknown_observational_name_is_refused_instead_of_becoming_unadjusted():
    with pytest.raises(CodedError):
        observational_estimator_id(Method(name="registry_test_unknown"))


def test_same_method_resolves_differently_by_path():
    method = Method(name="registry_test_unknown")
    assert randomized_estimator_id(method) == "randomized.unadjusted"
    with pytest.raises(CodedError):
        observational_estimator_id(method)


def test_registry_routes_build_doorway_requests_with_population_and_covariates():
    metric = MetricSpec(name="outcome", type="mean", value_column="y")
    method = Method(name="iptw")
    ref = ESTIMATORS["observational.iptw"]
    ctx = {
        "metric": metric,
        "population": "triggered",
        "method": method,
        "control": "control",
        "arm_order": ("control", "treatment"),
        "design_covariates": ("age", "site"),
        "method_covariates": (),
    }
    all_routes = routes(ref, ctx)
    assert all(
        isinstance(request, (MomentsRequest, UnitRowsRequest, MethodFitRequest, CountsRequest))
        for route in all_routes
        for request in route
    )
    assert all(request.population == "triggered" for route in all_routes for request in route)
    row_requests = [
        request for route in all_routes for request in route if isinstance(request, UnitRowsRequest)
    ]
    assert row_requests and row_requests[0].covariates == ("age", "site")


def test_routes_refuse_when_design_covariates_are_absent_from_context():
    ref = ESTIMATORS["observational.iptw"]
    with pytest.raises(CodedError):
        routes(
            ref,
            {
                "metric": MetricSpec(name="outcome", type="mean", value_column="y"),
                "method": Method(name="iptw"),
            },
        )


def test_custom_needs_keep_population_and_do_not_import_implementation():
    import sys

    from increment.declarations import CountsSpec, MethodFitSpec, MomentsSpec, UnitRowsSpec

    ref = EstimatorRef(
        estimator_id="randomized.registry_population",
        module="not_imported_registry_estimator",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector=None,
        needs=(
            (
                MomentsSpec("total", method_specific=True, include_covariate=True),
                UnitRowsSpec("raw", "method"),
                CountsSpec("triggered"),
                MethodFitSpec(),
            ),
            (MomentsSpec("total"), UnitRowsSpec(covariates="design")),
        ),
    )
    register(ref)
    try:
        built = routes(ref, {**_context(), "population": "triggered"})
        assert "not_imported_registry_estimator" not in sys.modules
        assert all(request.population == "triggered" for route in built for request in route)
        assert isinstance(built[0][0], MomentsRequest)
        assert built[0][0].method is not None and built[0][0].include_covariate
        assert built[0][1].outcome_stage == "raw"
        assert built[0][1].covariates == ("pre",)
        assert isinstance(built[0][2], CountsRequest) and built[0][2].kind == "triggered"
        assert isinstance(built[0][3], MethodFitRequest)
        assert isinstance(built[1][1], UnitRowsRequest)
        assert built[1][1].covariates == ("age",)
    finally:
        from increment.declarations import unregister_estimator

        unregister_estimator(ref.estimator_id)


def test_observational_estimator_registration_requires_total_moments_and_design_rows():
    from increment.declarations import UnitRowsSpec

    invalid = EstimatorRef(
        estimator_id="observational.missing_base_route",
        module="module",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector="missing_base_route",
        needs=((UnitRowsSpec(covariates="design"),),),
    )
    with pytest.raises(CodedError) as exc:
        register(invalid)
    assert exc.value.code == "estimation.estimator.ref.observational_needs"


def test_observational_estimator_declaring_raw_rows_is_refused_at_registration():
    raw = EstimatorRef(
        estimator_id="observational.raw_rows",
        module="module",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector="raw_rows",
        needs=((MomentsSpec("total"), UnitRowsSpec(outcome_stage="raw", covariates="design")),),
    )
    with pytest.raises(CodedError) as exc:
        register(raw)
    assert exc.value.code == "estimation.estimator.ref.raw_rows_unsupported"
    assert "observational.raw_rows" not in ESTIMATORS


def test_observational_estimator_with_unrepresentable_estimand_is_refused_at_registration():
    att = EstimatorRef(
        estimator_id="observational.att_probe",
        module="module",
        attribute="estimate",
        contract="panel",
        estimand="att",
        selector="att_probe",
        needs=((MomentsSpec("total"), UnitRowsSpec(covariates="design")),),
    )
    with pytest.raises(CodedError) as exc:
        register(att)
    assert exc.value.code == "estimation.estimator.ref.estimand_unsupported"
    assert exc.value.context["estimand"] == "att"
    assert "observational.att_probe" not in ESTIMATORS


def test_unsupported_estimator_need_refuses_with_a_stable_code():
    ref = EstimatorRef(
        estimator_id="randomized.unsupported_need",
        module="module",
        attribute="estimate",
        contract="moments",
        estimand="ate",
        selector=None,
        needs=((object(),),),
    )
    with pytest.raises(CodedError) as exc:
        routes(ref, _context())
    assert exc.value.code == "estimation.estimator.need.unsupported"


def test_replacing_registered_implementation_invalidates_adjustment_cache():
    from increment.declarations import (
        MomentsSpec,
        UnitRowsSpec,
        register_implementation,
        unregister_estimator,
    )

    estimator_id = "observational.replace_cache_probe"
    selector = "replace_cache_probe"
    ref = EstimatorRef(
        estimator_id=estimator_id,
        module="module",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector=selector,
        needs=((MomentsSpec("total"), UnitRowsSpec(covariates="design")),),
    )

    def first(inputs, metric, design, **kwargs):
        return None

    def second(inputs, metric, design, **kwargs):
        return None

    register(ref)
    try:
        register_implementation(estimator_id, first)
        assert ADJUSTMENTS.get(selector) is first
        register_implementation(estimator_id, second)
        assert load(estimator_id) is second
        assert ADJUSTMENTS.get(selector) is second
    finally:
        unregister_estimator(estimator_id)


def _shared_selector_ref(estimator_id: str, selector: str) -> EstimatorRef:
    return EstimatorRef(
        estimator_id,
        "test_module",
        "estimate",
        "panel",
        "ate",
        selector,
        ((MomentsSpec("total"), UnitRowsSpec(covariates="design")),),
    )


@pytest.mark.parametrize(
    ("incumbent_id", "challenger_id"),
    [
        ("observational.shared_probe_a", "observational.shared_probe_b"),
        ("observational.shared_probe_b", "observational.shared_probe_a"),
    ],
)
def test_second_id_cannot_claim_a_selector_owned_by_another_id(incumbent_id, challenger_id):
    from increment.declarations import (
        estimator_id_for_selector,
        estimator_refs,
        unregister_estimator,
    )

    selector = "shared_selector_probe"
    register(_shared_selector_ref(incumbent_id, selector))
    try:
        register(_shared_selector_ref(incumbent_id, selector))
        with pytest.raises(CodedError) as exc_info:
            register(_shared_selector_ref(challenger_id, selector))
        assert exc_info.value.code == "estimation.estimator.ref.mapping_conflict"
        assert challenger_id not in estimator_refs()
        assert estimator_id_for_selector(selector) == incumbent_id
    finally:
        unregister_estimator(incumbent_id)
        unregister_estimator(challenger_id)


def test_convenience_registration_refuses_an_implicit_id_owned_by_another_selector():
    from increment.declarations import register_implementation, unregister_estimator

    estimator_id = "observational.pzpk_probe"
    selector = "pzpk_probe_selector"

    def incumbent(inputs, metric, design, **kwargs):
        return None

    def challenger(inputs, metric, design, **kwargs):
        return None

    register(_shared_selector_ref(estimator_id, selector))
    register_implementation(estimator_id, incumbent)
    try:
        with pytest.raises(CodedError) as exc_info:
            ADJUSTMENTS.register("pzpk_probe", challenger)
        assert exc_info.value.code == "estimation.estimator.ref.mapping_conflict"
        assert load(estimator_id) is incumbent
        assert ADJUSTMENTS.get(selector) is incumbent
        assert "pzpk_probe" not in ADJUSTMENTS
    finally:
        unregister_estimator(estimator_id)
        ADJUSTMENTS.unregister("pzpk_probe")


def test_non_colliding_convenience_registrations_coexist_and_same_key_replaces():
    def first(inputs, metric, design, **kwargs):
        return None

    def second(inputs, metric, design, **kwargs):
        return None

    def replacement(inputs, metric, design, **kwargs):
        return None

    ADJUSTMENTS.register("pzpk_control_first", first)
    ADJUSTMENTS.register("pzpk_control_second", second)
    try:
        assert ADJUSTMENTS.get("pzpk_control_first") is first
        assert ADJUSTMENTS.get("pzpk_control_second") is second
        ADJUSTMENTS.register("pzpk_control_first", replacement)
        assert ADJUSTMENTS.get("pzpk_control_first") is replacement
        assert ADJUSTMENTS.get("pzpk_control_second") is second
    finally:
        ADJUSTMENTS.unregister("pzpk_control_first")
        ADJUSTMENTS.unregister("pzpk_control_second")


def test_direct_observational_registration_validates_callback_contract():
    from increment.declarations import register_implementation, unregister_estimator

    estimator_id = "observational.invalid_callback_probe"
    register(
        EstimatorRef(
            estimator_id,
            "test_module",
            "estimate",
            "panel",
            "ate",
            "invalid_callback_probe",
            ((MomentsSpec("total"), UnitRowsSpec(covariates="design")),),
        )
    )
    try:

        def missing_shared_keywords(inputs, metric, design):
            return []

        with pytest.raises(CodedError) as exc_info:
            register_implementation(estimator_id, missing_shared_keywords)
        assert exc_info.value.code == "estimation.estimator.adjustment.callback_contract"
    finally:
        unregister_estimator(estimator_id)


def test_distinct_same_setting_sensitivity_methods_produce_distinct_rows():
    import pandas as pd

    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "unit": range(8),
                "arm": ["c"] * 4 + ["t"] * 4,
                "outcome": [1, 2, 3, 4, 2, 3, 4, 5],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="c",
        metrics={"outcome": "mean"},
    )
    rows = view_readout(
        experiment,
        resolver,
        sensitivity_methods=(
            Method.unadjusted(name="same_setting_a"),
            Method.unadjusted(name="same_setting_b"),
        ),
    )
    assert len(rows) == 3
    assert {row.method for row in rows} == {"unadjusted", "same_setting_a", "same_setting_b"}


@pytest.mark.integration
def test_observational_decision_roles_resolve_in_a_fresh_process():
    code = """\\
import sys
import pandas as pd
from increment import Method, from_frame, run
from increment.semantics.design import AdjustmentSet, IdentificationGate, Observational
assert 'increment.estimation._adjust.iptw' not in sys.modules
frame = pd.DataFrame({'unit': range(100), 'arm': ['c'] * 50 + ['t'] * 50, 'y': [float(i % 7) for i in range(100)], 'x': [i % 2 for i in range(100)]})
experiment, resolver = from_frame(frame, shape='summary', unit='unit', group='arm', metrics={'y': 'mean'}, design=Observational(control_group='c', adjustment=AdjustmentSet(covariates=('x',)), gate=IdentificationGate(overlap='trim')))
rows = run(experiment, resolver, decision_method=Method(name='iptw'), sensitivity_methods=[Method.unadjusted(name='none')]).readout()
roles = {(row.method, row.method_role) for row in rows}
assert ('iptw', 'decision') in roles and ('none', 'sensitivity') in roles
try:
    run(experiment, resolver, decision_method=Method(name='nope'))
except Exception as exc:
    assert exc.code == 'estimation.variance.registry.no_registered_available'
else:
    raise AssertionError('unknown observational estimator accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_each_observational_route_requires_total_moments_and_design_rows():
    for ref in ESTIMATORS.values():
        if ref.estimator_id.startswith("observational."):
            assert any(
                any(isinstance(spec, MomentsSpec) and spec.grain == "total" for spec in route)
                and any(
                    isinstance(spec, UnitRowsSpec) and spec.covariates == "design" for spec in route
                )
                for route in ref.needs
            )


def test_observational_routes_require_total_moments_and_unit_rows_for_acquisition():
    from increment.errors import CapabilityError

    route = routes(ESTIMATORS["observational.iptw"], _context())[0]

    def provider(grains):
        return type(
            "Provider",
            (),
            {
                "evidence": EvidenceCapabilities(
                    kind="unit_summary",
                    grains=frozenset(grains),
                    breakouts=(),
                    shape="unit_summary",
                    operations=frozenset(),
                    unit_rows=True,
                    raw_outcomes=False,
                    method_fit="none",
                    compliance_axis="none",
                    count_grains=frozenset(),
                    populations=frozenset({"assigned"}),
                    sequential_capture="none",
                    scalar=None,
                    available_covariates=frozenset({"age"}),
                )
            },
        )()

    with pytest.raises(CapabilityError):
        for request in route:
            require_evidence(provider(()), request=request)
    available = provider(("total",))
    for request in route:
        require_evidence(available, request=request)


def test_scalar_cuped_route_is_supported_by_moments_only_evidence():

    request = routes(ESTIMATORS["randomized.cuped"], _context())[0][0]
    source = type(
        "MomentsOnly",
        (),
        {
            "evidence": EvidenceCapabilities(
                kind="moments",
                grains=frozenset({"total"}),
                breakouts=(),
                shape=None,
                operations=frozenset(),
                unit_rows=False,
                raw_outcomes=False,
                method_fit="none",
                compliance_axis="none",
                count_grains=frozenset(),
                populations=frozenset({"assigned"}),
                sequential_capture="none",
                scalar=None,
                available_covariates=None,
            )
        },
    )()
    require_evidence(source, request=request)


def test_cuped_alternative_routes_match_provider_fit_and_local_capabilities():
    from dataclasses import replace

    from increment.errors import CapabilityError

    all_requests = routes(ESTIMATORS["randomized.cuped_multicovariate"], _context())
    fit_source = type(
        "FitSource",
        (),
        {
            "evidence": EvidenceCapabilities(
                kind="unit_summary",
                grains=frozenset({"total"}),
                breakouts=(),
                shape="unit_summary",
                operations=frozenset(),
                unit_rows=False,
                raw_outcomes=False,
                method_fit="warehouse",
                compliance_axis="none",
                count_grains=frozenset(),
                populations=frozenset({"assigned"}),
                sequential_capture="none",
                scalar=None,
                available_covariates=None,
            )
        },
    )()
    local_source = type(
        "LocalSource",
        (),
        {
            "evidence": EvidenceCapabilities(
                kind="unit_summary",
                grains=frozenset({"total"}),
                breakouts=(),
                shape="unit_summary",
                operations=frozenset(),
                unit_rows=True,
                raw_outcomes=False,
                method_fit="none",
                compliance_axis="none",
                count_grains=frozenset(),
                populations=frozenset({"assigned"}),
                sequential_capture="none",
                scalar=None,
                available_covariates=frozenset({"pre"}),
            )
        },
    )()
    assert isinstance(all_requests[0][0], MethodFitRequest)
    require_evidence(fit_source, request=all_requests[0][0])
    for request in all_requests[1]:
        require_evidence(local_source, request=request)
    assert all(
        request.covariates == ("pre",)
        for request in all_requests[1]
        if isinstance(request, UnitRowsRequest)
    )
    unavailable = type(
        "LocalSource",
        (),
        {
            "evidence": replace(
                local_source.evidence,
                available_covariates=frozenset({"age"}),
            )
        },
    )()
    with pytest.raises(CapabilityError):
        for request in all_requests[1]:
            require_evidence(unavailable, request=request)


def test_routes_preserve_triggered_population_as_an_acquisition_requirement():
    from increment.errors import CapabilityError

    request = routes(ESTIMATORS["randomized.cuped"], {**_context(), "population": "triggered"})[0][
        0
    ]
    source = type(
        "AssignedOnly",
        (),
        {
            "evidence": EvidenceCapabilities(
                kind="moments",
                grains=frozenset({"total"}),
                breakouts=(),
                shape=None,
                operations=frozenset(),
                unit_rows=False,
                raw_outcomes=False,
                method_fit="none",
                compliance_axis="none",
                count_grains=frozenset(),
                populations=frozenset({"assigned"}),
                sequential_capture="none",
                scalar=None,
                available_covariates=None,
            )
        },
    )()
    with pytest.raises(CapabilityError):
        require_evidence(source, request=request)


def test_route_spec_literals_build_their_matching_request_values():
    from increment.declarations import CountsSpec, MomentsSpec, UnitRowsSpec

    ref = EstimatorRef(
        estimator_id="randomized.registry_literal_specs",
        module="module",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector=None,
        needs=(
            (MomentsSpec("daily"), UnitRowsSpec("transformed", "none"), CountsSpec("unit")),
            (MomentsSpec("asof"), UnitRowsSpec("raw", "method"), CountsSpec("cluster")),
            (CountsSpec("assignment"), CountsSpec("triggered")),
        ),
    )
    built = routes(ref, _context())
    moments = [
        request for route in built for request in route if isinstance(request, MomentsRequest)
    ]
    rows = [request for route in built for request in route if isinstance(request, UnitRowsRequest)]
    counts = [request for route in built for request in route if isinstance(request, CountsRequest)]
    assert [request.grain for request in moments] == ["daily", "asof"]
    assert [(request.outcome_stage, request.covariates) for request in rows] == [
        ("transformed", ()),
        ("raw", ("pre",)),
    ]
    assert [request.kind for request in counts] == ["unit", "cluster", "assignment", "triggered"]


def _context():
    return {
        "metric": MetricSpec(name="outcome", type="mean", value_column="y"),
        "population": "assigned",
        "method": Method(name="naive"),
        "control": "control",
        "arm_order": ("control", "treatment"),
        "design_covariates": ("age",),
        "method_covariates": ("pre",),
    }


def test_cuped_declares_fit_or_local_routes_and_scalar_cuped_moments_only():
    multi = ESTIMATORS["randomized.cuped_multicovariate"]
    built = routes(multi, _context())
    assert any(any(isinstance(request, MethodFitRequest) for request in route) for route in built)
    assert any(any(isinstance(request, UnitRowsRequest) for request in route) for route in built)
    scalar = routes(ESTIMATORS["randomized.cuped"], _context())
    assert len(scalar) == 1
    assert len(scalar[0]) == 1 and isinstance(scalar[0][0], MomentsRequest)
    assert scalar[0][0].method is not None


def test_multicovariate_load_resolves_to_its_fit_callable():
    from increment.estimation.cuped import fit_cuped_multicovariate

    assert load("randomized.cuped_multicovariate") is fit_cuped_multicovariate


@pytest.mark.integration
def test_lazy_plugin_with_unsupported_variance_reduction_refuses_before_import(
    tmp_path, monkeypatch
):

    from increment.declarations import MomentsSpec, UnitRowsSpec, unregister_estimator
    from tests.covariate_cases import categorical_defs_and_con

    estimator_id = "observational.lazy_validation_probe"
    selector = "lazy_validation_probe"
    register(
        EstimatorRef(
            estimator_id=estimator_id,
            module="missing_lazy_validation_plugin",
            attribute="estimate",
            contract="panel",
            estimand="ate",
            selector=selector,
            needs=((MomentsSpec("total"), UnitRowsSpec(covariates="design")),),
        )
    )
    defs_path, connection, _ = categorical_defs_and_con(tmp_path)
    experiment, resolver = from_definitions(
        defs_path, connection, experiment_name="cat_test", store="none"
    )
    warehouse_reads = []
    original_create_table = connection.create_table
    original_to_pyarrow = connection.to_pyarrow

    def count_create_table(*args, **kwargs):
        warehouse_reads.append("create_table")
        return original_create_table(*args, **kwargs)

    def count_to_pyarrow(*args, **kwargs):
        warehouse_reads.append("to_pyarrow")
        return original_to_pyarrow(*args, **kwargs)

    monkeypatch.setattr(connection, "create_table", count_create_table)
    monkeypatch.setattr(connection, "to_pyarrow", count_to_pyarrow)
    try:
        with pytest.raises(CodedError) as exc:
            view_readout(
                experiment,
                resolver,
                decision_method=Method(name=selector, variance_reduction="cuped"),
            )
        assert exc.value.code == "adjust.variance_reduction.unsupported"
        assert warehouse_reads == []
    finally:
        cast(Any, resolver).close()
        connection.disconnect()
        unregister_estimator(estimator_id)


def test_custom_estimator_needs_flow_to_routes_and_manifest():
    from increment.declarations import CountsSpec, MomentsSpec, UnitRowsSpec
    from scripts import render_estimator_manifest

    custom_id = "observational.registry_custom_needs"
    ref = EstimatorRef(
        estimator_id=custom_id,
        module="test_module",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector=None,
        needs=((MomentsSpec("total"), UnitRowsSpec(covariates="design")), (CountsSpec("cluster"),)),
    )
    register(ref)
    try:
        generated = routes(ref, _context())
        assert isinstance(generated[0][0], MomentsRequest)
        assert isinstance(generated[0][1], UnitRowsRequest)
        assert isinstance(generated[1][0], CountsRequest)
        assert generated[1][0].kind == "cluster"
        manifest = render_estimator_manifest.render(refs=(ref,))
        assert custom_id in manifest
    finally:
        from increment.declarations import unregister_estimator

        unregister_estimator(custom_id)


def test_manifest_is_current():
    from scripts import render_estimator_manifest

    assert render_estimator_manifest.check(Path(__file__).parents[1]) == []


@pytest.mark.integration
def test_builtins_load_in_fresh_process_without_preimporting_adjust_or_engine():
    code = """\
import sys
from increment.estimators.registry import load
fn = load('observational.iptw')
from increment.declarations import ADJUSTMENTS
assert fn is ADJUSTMENTS.get('iptw')
assert 'increment.estimation.adjust' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
def test_known_and_unknown_legacy_adjustment_lookups_resolve_lazily():
    code = """\
import sys
from increment.declarations import ADJUSTMENTS
assert ADJUSTMENTS.get('iptw')
assert 'increment.estimation.adjust' not in sys.modules
try:
    ADJUSTMENTS.get('never_registered_registry_probe')
except Exception as exc:
    assert exc.code == 'estimation.variance.registry.no_registered_available'
    assert {'iptw', 'aipw', 'dml'} <= set(exc.context['available'])
else:
    raise AssertionError('unknown name accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
def test_new_observational_estimator_runs_through_analysis_in_fresh_process(tmp_path):
    module = tmp_path / "dummy_estimator.py"
    module.write_text("""\\
from increment.declarations import EstimatorRef, MomentsSpec, UnitRowsSpec, register, register_implementation
from increment.estimation.results import Estimate, LiftEstimate

ESTIMATOR_ID = 'observational.dummy'
CONTRACT = 'panel'
NEEDS = ((MomentsSpec('total'), UnitRowsSpec(covariates='design')),)
def estimate(inputs, metric, design, **kwargs):
    groups = sorted(str(group) for group in inputs.frame['group_id'].unique())
    return [LiftEstimate(metric=metric.name, group_id=group, method='dummy', method_role='decision', lift=Estimate(value=0.1), note='registry-sentinel') for group in groups if group != design.control_group]
register(EstimatorRef(ESTIMATOR_ID, __name__, 'estimate', CONTRACT, 'ate', 'dummy', NEEDS))
register_implementation(ESTIMATOR_ID, estimate)
""")
    code = """\\
import importlib.util, sys
from increment import Method, from_frame, run
from increment.semantics.design import Observational, AdjustmentSet, IdentificationGate
import pandas as pd
spec = importlib.util.spec_from_file_location('dummy_estimator', sys.argv[1])
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
frame = pd.DataFrame({'unit': range(8), 'arm': ['c'] * 4 + ['t'] * 4, 'y': [1, 2, 3, 4, 2, 3, 4, 5], 'x': [0, 1, 0, 1] * 2})
experiment, resolver = from_frame(frame, shape='summary', unit='unit', group='arm', metrics={'y': 'mean'}, design=Observational(control_group='c', adjustment=AdjustmentSet(covariates=('x',)), gate=IdentificationGate(overlap='trim')))
rows = run(experiment, resolver, decision_method=Method(name='dummy')).readout()
assert any(row.note and 'registry-sentinel' in row.note for row in rows)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(module)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_observational_dispatch_refuses_undeclared_cluster_counts_before_estimation():
    from increment.declarations import CountsSpec, register_implementation, unregister_estimator

    estimator_id = "observational.cluster_need_probe"
    selector = "cluster_need_probe"
    ref = EstimatorRef(
        estimator_id=estimator_id,
        module="test_module",
        attribute="estimate",
        contract="panel",
        estimand="ate",
        selector=selector,
        needs=(
            (
                MomentsSpec("total"),
                UnitRowsSpec(covariates="design"),
                CountsSpec("cluster"),
            ),
        ),
    )
    register(ref)
    register_implementation(estimator_id, lambda *_args, **_kwargs: [])
    try:
        experiment, resolver = from_frame(
            pd.DataFrame(
                {
                    "unit": range(8),
                    "arm": ["control"] * 4 + ["treatment"] * 4,
                    "outcome": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
                    "x": [0, 1, 0, 1, 0, 1, 0, 1],
                }
            ),
            shape="summary",
            unit="unit",
            group="arm",
            metrics={"outcome": "mean"},
            design=Observational(
                control_group="control",
                adjustment=AdjustmentSet(covariates=("x",)),
                gate=IdentificationGate(overlap="trim"),
            ),
        )
        with pytest.raises(CodedError) as exc:
            view_readout(experiment, resolver, decision_method=Method(name=selector))
        assert exc.value.code == "evidence.cluster_unavailable"
    finally:
        unregister_estimator(estimator_id)


def test_registration_refusals_use_stable_codes_and_context():
    from dataclasses import replace

    from increment.declarations import register_implementation, unregister_estimator

    invalid_id = EstimatorRef("bad", "", "", "moments", "ate", None)
    with pytest.raises(CodedError) as exc:
        register(invalid_id)
    assert exc.value.code == "estimation.estimator.ref.invalid_id"
    assert exc.value.context["estimator_id"] == "bad"

    ref = EstimatorRef("randomized.duplicate_probe", "", "", "moments", "ate", None)
    register(ref)
    try:
        with pytest.raises(CodedError) as duplicate:
            register(replace(ref, module="different"))
        assert duplicate.value.code == "estimation.estimator.ref.already_registered"
        with pytest.raises(CodedError) as missing:
            register_implementation("randomized.missing_probe", lambda: None)
        assert missing.value.code == "estimation.estimator.implementation.missing_ref"
    finally:
        unregister_estimator(ref.estimator_id)


def test_daily_readout_skips_custom_estimator_needs_but_run_checks_them():
    from dataclasses import replace

    from increment import readouts
    from increment.declarations import CountsSpec, register_implementation, unregister_estimator
    from increment.frame import from_unit_panel

    estimator_id = "observational.daily_need_probe"
    selector = "daily_need_probe"
    register(
        EstimatorRef(
            estimator_id,
            "test_module",
            "estimate",
            "panel",
            "ate",
            selector,
            (
                (
                    MomentsSpec("total"),
                    UnitRowsSpec(covariates="design"),
                    CountsSpec("cluster"),
                ),
            ),
        )
    )
    register_implementation(estimator_id, lambda *_args, **_kwargs: [])
    try:
        source = from_unit_panel(
            pd.DataFrame(
                {
                    "unit": [f"u{i}" for i in range(8) for _day in (1, 2)],
                    "arm": ["control"] * 8 + ["treatment"] * 8,
                    "day": [1, 2] * 8,
                    "exposed_on": [1] * 16,
                    "outcome": [float(i + day) for i in range(8) for day in (1, 2)],
                    "x": [float(i % 2) for i in range(8) for _day in (1, 2)],
                }
            ),
            unit="unit",
            group="arm",
            date="day",
            control="control",
            metrics={"outcome": "mean"},
            exposure_date="exposed_on",
            design=Observational(
                control_group="control",
                adjustment=AdjustmentSet(covariates=("x",)),
                gate=IdentificationGate(overlap="trim"),
            ),
        )

        source._context = replace(
            source.context,
            configs=(
                replace(
                    source.context.configs[0],
                    decision_method=Method(name=selector),
                    decision_defaulted=False,
                ),
            ),
        )
        assert readouts.daily(source)
        with pytest.raises(CodedError) as exc:
            readouts.run(source, decision_method=Method(name=selector))
        assert exc.value.code == "evidence.cluster_unavailable"
    finally:
        unregister_estimator(estimator_id)


def test_direct_estimator_preflight_uses_provider_default_population():
    from dataclasses import replace
    from typing import Any, cast

    from increment.declarations import CountsSpec, register_implementation, unregister_estimator
    from increment.estimation.adjust import estimate_ate
    from increment.frame import from_unit_panel

    class ReachedEstimator(Exception):
        pass

    def estimate(*_args, **_kwargs):
        raise ReachedEstimator

    estimator_id = "observational.triggered_need_probe"
    selector = "triggered_need_probe"
    register(
        EstimatorRef(
            estimator_id,
            "test_module",
            "estimate",
            "panel",
            "ate",
            selector,
            (
                (
                    MomentsSpec("total"),
                    UnitRowsSpec(covariates="design"),
                    CountsSpec("triggered"),
                ),
            ),
        )
    )
    register_implementation(estimator_id, estimate)
    try:
        source = from_unit_panel(
            pd.DataFrame(
                {
                    "unit": [f"u{i}" for i in range(8) for _day in (1, 2)],
                    "arm": ["control"] * 8 + ["treatment"] * 8,
                    "day": [1, 2] * 8,
                    "outcome": [float(i + day) for i in range(8) for day in (1, 2)],
                    "x": [float(i % 2) for i in range(8) for _day in (1, 2)],
                }
            ),
            unit="unit",
            group="arm",
            date="day",
            control="control",
            metrics={"outcome": "mean"},
            design=Observational(
                control_group="control",
                adjustment=AdjustmentSet(covariates=("x",)),
                gate=IdentificationGate(overlap="trim"),
            ),
        )

        def unsupported(*_args, **_kwargs):
            raise AssertionError("unexpected provider request")

        class TriggeredProvider:
            context = source.context
            cluster = None
            evidence = replace(
                source.evidence,
                count_grains=frozenset({"triggered"}),
                populations=frozenset({"triggered"}),
            )

            def moments(self, _request):
                return ()

            def unit_rows(self, _request):
                return pd.DataFrame()

            breakout_method_moments = unsupported
            method_fit = unsupported
            compliance = unsupported
            compliance_series = unsupported
            counts = unsupported
            capture_sequential = unsupported
            scope = unsupported

        provider = TriggeredProvider()
        assert not hasattr(provider, "population")
        with pytest.raises(ReachedEstimator):
            estimate_ate(
                cast(Any, provider),
                cast(Any, source.context.design),
                methods=[Method(name=selector)],
            )
    finally:
        unregister_estimator(estimator_id)
