from __future__ import annotations

import copy
import hashlib
import json
import pickle
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, date
from typing import Any, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel

from increment.declarations import Method
from increment.errors import CodedError
from increment.evidence import (
    BreakoutCell,
    BreakoutIdentity,
    BreakoutMethodMomentsRequest,
    CountsRequest,
    MethodFitRequest,
    MomentsRequest,
)
from increment.kernel.contracts import (
    AnalysisRequest,
    CellIdentity,
    ImplementationRef,
    MethodIdentity,
    Registration,
    View,
    analysis_spec_hash,
    execution_identity_hash,
    method_config_hash,
    scalar_cuped_config_hash,
)
from increment.semantics.models import CupedCovariate, CupedCovariateBinding, Measure


def test_with_views_adds_to_declared_views():
    import pandas as pd

    from increment import AnalysisPlan, from_frame

    experiment, reader = from_frame(
        pd.DataFrame(
            {
                "unit": ["c1", "c2", "t1", "t2"],
                "arm": ["control", "control", "treatment", "treatment"],
                "value": [1.0, 2.0, 3.0, 4.0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
        plan=AnalysisPlan(primary="value"),
        experiment_id="additive-views",
    )
    reader.close()

    assert experiment.views == (View.overall(),)
    assert experiment.with_views(View.daily()).views == (View.overall(), View.daily())
    for views in ((View.overall(),), ()):
        with pytest.raises(CodedError) as raised:
            experiment.with_views(*views)
        assert raised.value.code == "kernel.request.invalid"


def test_experiment_declares_distinct_values_and_lift_views_without_changing_lift_identity():
    from increment import Experiment, SourceReference
    from increment import View as PublicView

    lift = PublicView(view="daily", grain="daily")
    values = PublicView(view="daily", grain="daily", values=True)
    asof_lift = PublicView(view="asof", grain="asof")
    base = Experiment(
        experiment_id="values-and-lift",
        design={},
        metrics={},
        registration=Registration(registration_hash="registration"),
        source_refs=(SourceReference(name="source", uri="memory://source"),),
        views=(lift,),
        operations={lift.hash(): "run_daily_lift"},
    )

    declared = base.with_views(values, asof_lift)
    assert declared.views == (lift, values, asof_lift)
    assert lift.hash() == "ca8dd0beb151c78a6ca4bc73abbae0280268479e0f33cc03d3fab34fcbedd672"
    assert asof_lift.hash() == "1b21975ed8e30ebfa525e7945cae98190e2449b9da3bfd2a68cd387d9fedfff0"
    assert "values" not in lift.canonical_payload()
    assert "values" not in asof_lift.canonical_payload()

    assert declared.source_refs == base.source_refs
    assert declared.operations == base.operations == {lift.hash(): "run_daily_lift"}
    assert json.loads(declared.to_json())["operations"] == {lift.hash(): "run_daily_lift"}
    assert declared.views[0].hash() == lift.hash()
    assert declared.views[1].canonical_payload()["values"] is True
    assert declared.views[1].hash() != lift.hash()
    assert base.views == (lift,)
    assert Experiment.from_json(declared.to_json()) == declared

    legacy = json.loads(base.with_views(asof_lift).to_json())
    legacy["operations"] = {
        lift.hash(): "run_daily",
        asof_lift.hash(): "run_asof",
    }
    migrated = Experiment.from_json(json.dumps(legacy))
    assert tuple(view.values for view in migrated.views) == (True, True)
    assert migrated.operations == {}

    with pytest.raises(CodedError) as raised:
        Experiment(
            experiment_id="duplicate-values-scope",
            design={},
            metrics={},
            registration=Registration(registration_hash="registration"),
            source_refs=base.source_refs,
            views=(lift, lift),
            operations={lift.hash(): "run_daily"},
        )
    assert raised.value.code == "kernel.request.invalid"
    for view in (
        PublicView(view="run", grain="total"),
        PublicView(
            view="breakout",
            grain="total",
            segment=({"property": "country", "source": None},),
        ),
        PublicView(view="switchback", grain="total"),
    ):
        with pytest.raises(CodedError) as raised:
            PublicView.model_validate({**view.canonical_payload(), "values": True})
        assert raised.value.code == "kernel.scope.invalid"

    for views in ((), (lift,), (values, values)):
        with pytest.raises(CodedError) as raised:
            base.with_views(*views)
        assert raised.value.code == "kernel.request.invalid"


def test_scope_and_experiment_identity_hashes_are_pinned():
    from increment import Experiment, SourceReference

    scope_hashes = {
        "run": "39777d73ddc96dd3cea1e6fe28b4eeee153b983c18b50af422b33a9b1ed5161e",
        "switchback": "f343ef9b4114e868812faef62b1dbe240095498393597e83de56efc0873df1b6",
        "daily": "ca8dd0beb151c78a6ca4bc73abbae0280268479e0f33cc03d3fab34fcbedd672",
        "asof": "1b21975ed8e30ebfa525e7945cae98190e2449b9da3bfd2a68cd387d9fedfff0",
        "breakout": "45a298d52da093d44fe29946c22d7fdaea4cd16ad49b754ff343ea66c67b39df",
    }
    scopes = tuple(
        View(view=view, grain=grain)
        for view, grain in (
            ("run", "total"),
            ("switchback", "total"),
            ("daily", "daily"),
            ("asof", "asof"),
            ("breakout", "total"),
        )
    )
    assert {scope.view: scope.hash() for scope in scopes} == scope_hashes

    experiment = Experiment(
        experiment_id="contract-evolution",
        design={"mechanism": "randomized"},
        metrics={},
        registration=Registration(registration_hash="registration"),
        source_refs=(SourceReference(name="source", uri="memory://source"),),
        views=scopes,
    )
    assert experiment.hash() == "83803aa74c52fd86efbbf4821c21e87f397ba04ed158332e1bc5ccef6653814a"


def test_daily_day_and_cumulative_through_day_have_different_scope_hashes():
    day = date(2026, 1, 5)
    daily = View(view="daily", grain="daily", through_day=day)
    cumulative = View(view="asof", grain="asof", through_day=day)
    assert daily.hash() != cumulative.hash()


def test_scope_and_implementation_ref_round_trip_with_stable_hash():
    values = (
        View(view="daily", grain="daily", through_day=date(2026, 1, 5)),
        ImplementationRef(
            import_path="package.model:Estimator", version_pin="1.2", config_digest="abc"
        ),
    )
    for value in values:
        decoded = type(value).from_payload(
            json.loads(json.dumps(value.canonical_payload(), sort_keys=True).encode())
        )
        assert decoded == value
        assert (
            decoded.hash() == value.hash() == type(value).model_validate(value.model_dump()).hash()
        )


def test_inconsistent_scope_refuses_with_code():
    bad = (
        {"view": "run", "grain": "daily"},
        {"view": "run", "grain": "total", "through_day": date(2026, 1, 5)},
    )
    for fields in bad:
        with pytest.raises(CodedError) as raised:
            View.model_validate(cast(Any, fields))
        assert raised.value.code == "kernel.scope.invalid"
        assert pickle.loads(pickle.dumps(raised.value)).code == raised.value.code
        assert copy.deepcopy(raised.value).code == raised.value.code


def test_breakout_scope_selectors_expand_from_declared_source_capabilities():
    from increment import Experiment, SourceReference
    from increment.evidence import EvidenceCapabilities

    def source(name: str, breakouts: tuple[str, ...]) -> SourceReference:
        return SourceReference(
            name=name,
            uri=f"frame://{name}",
            capabilities=EvidenceCapabilities(
                kind="unit_summary",
                grains=frozenset({"total", "daily", "asof"}),
                breakouts=breakouts,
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
            ),
        )

    all_breakouts = View(view="breakout", grain="total")
    qualified = View(
        view="breakout",
        grain="total",
        segment=({"property": "country", "source": "src_b"},),
    )
    same_property = View(
        view="breakout",
        grain="total",
        segment=({"property": "country", "source": None},),
    )
    distinct_properties = View(
        view="breakout",
        grain="total",
        segment=(
            {"property": "device", "source": None},
            {"property": "country", "source": None},
        ),
    )
    experiment = Experiment(
        experiment_id="breakout-selection",
        design={},
        metrics={},
        registration=Registration(registration_hash="registration"),
        source_refs=(source("source", ("country", "device")),),
        views=(all_breakouts, qualified, same_property, distinct_properties),
        analysis_context={
            "experiment": {
                "breakouts": (
                    {"property": "country", "source": "src_a"},
                    {"property": "country", "source": "src_b"},
                    {"property": "device", "source": "src_a"},
                )
            }
        },
    )
    authored_hash = experiment.hash()

    inventory, requests = experiment.compile()

    expected = (
        ("src_a", "country"),
        ("src_b", "country"),
        ("src_a", "device"),
    )

    def request_breakouts(index: int) -> tuple[tuple[str, str], ...]:
        items = cast(
            tuple[Mapping[str, object], ...],
            requests[index].requests[0].fields["breakouts"],
        )
        return tuple((str(item["source"]), str(item["property"])) for item in items)

    assert tuple((item.source, item.property) for item in inventory.breakouts) == expected
    assert request_breakouts(0) == expected
    assert request_breakouts(1) == (("src_b", "country"),)
    assert request_breakouts(2) == (("src_a", "country"), ("src_b", "country"))
    assert request_breakouts(3) == expected
    assert experiment.hash() == authored_hash
    assert all(
        scope.hash() == request.scope.hash()
        for scope, request in zip(experiment.views, requests, strict=True)
    )

    with pytest.raises(CodedError) as raised:
        Experiment(
            experiment_id="duplicate-breakout-selection",
            design={},
            metrics={},
            registration=Registration(registration_hash="registration"),
            source_refs=experiment.source_refs,
            analysis_context=experiment.analysis_context,
            views=(
                View(
                    view="breakout",
                    grain="total",
                    segment=(
                        {"property": "country", "source": None},
                        {"property": "country", "source": "src_a"},
                    ),
                ),
            ),
        ).compile()
    assert raised.value.code == "kernel.request.invalid"
    assert raised.value.context["field"] == "duplicate breakout selection 'country'"

    *_, unknown = experiment.with_views(
        View(
            view="breakout",
            grain="total",
            segment=({"property": "unknown", "source": None},),
        )
    ).compile()[1]
    unknown_breakouts = cast(
        tuple[Mapping[str, object], ...], unknown.requests[0].fields["breakouts"]
    )
    assert tuple((item["property"], item["source"]) for item in unknown_breakouts) == (
        ("unknown", None),
    )
    with pytest.raises(CodedError) as raised:
        experiment.with_views(
            View(
                view="breakout",
                grain="total",
                segment=(
                    {"property": "unavailable", "source": None},
                    {"property": "unavailable", "source": None},
                ),
            )
        ).compile()
    assert raised.value.code == "kernel.request.invalid"


def test_compile_retains_explicit_breakouts_when_capabilities_are_missing():
    from increment import Experiment, SourceReference

    selector = View(
        view="breakout",
        grain="total",
        segment=({"property": "country", "source": None},),
    )
    experiment = Experiment(
        experiment_id="unknown-breakout",
        design={},
        metrics={},
        registration=Registration(registration_hash="registration"),
        source_refs=(SourceReference(name="events", uri="frame://events"),),
        views=(selector,),
    )

    inventory, requests = experiment.compile()

    expected = (("country", None),)
    assert tuple((item.property, item.source) for item in inventory.breakouts) == expected
    request_breakouts = cast(
        tuple[Mapping[str, object], ...], requests[0].requests[0].fields["breakouts"]
    )
    assert tuple((item["property"], item["source"]) for item in request_breakouts) == expected


def test_temporal_scopes_allow_multiple_sources_of_one_breakout_only():
    View(
        view="daily",
        grain="daily",
        segment=(
            {"property": "country", "source": "source-a"},
            {"property": "country", "source": "source-b"},
        ),
    )
    with pytest.raises(CodedError) as raised:
        View(
            view="daily",
            grain="daily",
            segment=(
                {"property": "country", "source": "source-a"},
                {"property": "device", "source": "source-a"},
            ),
        )
    assert raised.value.code == "kernel.scope.invalid"


def test_constructors_match_direct_construction():
    constructors = (
        (View.overall(), View(view="run", grain="total")),
        (View.daily(), View(view="daily", grain="daily")),
        (View.asof(), View(view="asof", grain="asof")),
        (View.breakout(()), View(view="breakout", grain="total")),
        (View.switchback(), View(view="switchback", grain="total")),
    )

    def scope_key(scope):
        return scope.model_copy(
            update={"through_day": None, "segment": (), "population": "assigned"}
        ).hash()

    for constructed, direct in constructors:
        assert constructed == direct
        assert constructed.hash() == direct.hash()
        assert scope_key(constructed) == scope_key(direct)


def test_grain_is_derived_from_view():
    assert View(view="asof").grain == "asof"


def test_a_mismatched_grain_still_refuses():
    with pytest.raises(CodedError) as raised:
        View(view="daily", grain="total")
    assert raised.value.code == "kernel.scope.invalid"


@pytest.mark.integration
def test_contracts_import_stays_inside_the_permitted_set():
    code = "import sys, increment.kernel.contracts; print('\\n'.join(sorted(m for m in sys.modules if m.startswith('increment'))))"
    loaded = subprocess.check_output([sys.executable, "-c", code], text=True).splitlines()
    assert not any(
        name.startswith(("increment.estimation", "increment.readouts", "increment.query"))
        for name in loaded
    )


def test_cell_identity_round_trips_with_stable_hash():
    from increment.declarations import CellKey

    key = CellKey(
        kind="arm",
        metric="orders",
        method="naive",
        method_role="decision",
        estimand="itt",
        analysis_population="assigned",
        group_id="treatment",
        ds=date(2026, 1, 5),
    )
    value = CellIdentity(
        key=key,
        source_snapshot_id="snap",
        experiment_id="exp",
        analysis_spec_hash="a",
        metric_hash="m",
        estimator_id="e",
        method_config_hash="c",
        method_instance_id="i",
        scope=View(view="run", grain="total"),
    )
    decoded = CellIdentity.from_payload(
        json.loads(json.dumps(value.canonical_payload(), sort_keys=True).encode())
    )
    assert decoded == value and decoded.hash() == value.hash()


def test_cell_identity_hash_is_stable_when_content_digest_is_added():
    from increment.declarations import CellKey

    identity = CellIdentity(
        key=CellKey(
            kind="arm",
            metric="orders",
            method="unadjusted",
            method_role="decision",
            estimand="itt",
            analysis_population="assigned",
            group_id="treatment",
        ),
        source_snapshot_id="snap",
    )
    with_content_digest = identity.model_copy(
        update={"source_content_digest": "sha256:" + "a" * 64}
    )
    assert with_content_digest.hash() == identity.hash()


def test_cell_identity_preserves_iso_string_day_labels_across_round_trips():
    from increment.declarations import CellKey

    payload = {
        "kind": "arm",
        "metric": "orders",
        "method": "naive",
        "method_role": "decision",
        "estimand": "itt",
        "analysis_population": "assigned",
        "group_id": "treatment",
        "ds": {"label": "2026-01-03"},
    }
    key = CellKey.model_validate(payload)
    identity = CellIdentity(key=key, source_snapshot_id="snap")
    restored = CellIdentity.from_payload(
        json.loads(json.dumps(identity.canonical_payload(), sort_keys=True))
    )
    calendar_day = CellIdentity(
        key=CellKey.model_validate({**payload, "ds": date(2026, 1, 3)}),
        source_snapshot_id="snap",
    )

    assert identity.key.ds == "2026-01-03"
    assert restored.key.ds == "2026-01-03"
    assert restored == identity
    assert restored.hash() == identity.hash()
    assert identity.hash() != calendar_day.hash()


def test_snapshot_id_is_part_of_identity():
    from increment.declarations import CellKey

    key = CellKey(
        kind="arm",
        metric="orders",
        method=None,
        method_role=None,
        estimand=None,
        analysis_population="assigned",
        group_id="treatment",
    )
    assert (
        CellIdentity(key=key, source_snapshot_id="a").hash()
        != CellIdentity(key=key, source_snapshot_id="b").hash()
    )
    assert (
        CellIdentity.from_payload(
            {"key": key.model_dump(mode="json"), "source_snapshot_id": None}
        ).source_snapshot_id
        is None
    )

    from types import SimpleNamespace

    row = SimpleNamespace(
        metric="orders",
        group_id="treatment",
        method=None,
        method_role=None,
        estimand=None,
        analysis_population="assigned",
    )
    assert CellIdentity.from_row(row).source_snapshot_id is None


def test_method_config_hash_ignores_name_and_tracks_reduction_covariate_and_folds():
    method_instance_id = "m"
    assert method_config_hash(
        Method(name="alpha"), method_instance_id=method_instance_id
    ) == method_config_hash(Method(name="beta"), method_instance_id=method_instance_id)
    base = Method(name="alpha")
    assert method_config_hash(base, method_instance_id=method_instance_id) != method_config_hash(
        Method(name="alpha", variance_reduction="cuped"), method_instance_id=method_instance_id
    )
    assert method_config_hash(
        Method(name="alpha", variance_reduction="cuped"), method_instance_id=method_instance_id
    ) != method_config_hash(
        Method(name="alpha", variance_reduction="cuped", covariates=("x",)),
        method_instance_id=method_instance_id,
    )
    assert method_config_hash(base, method_instance_id=method_instance_id) != method_config_hash(
        Method(name="alpha", folds=3), method_instance_id=method_instance_id
    )


def test_method_config_hash_tracks_implementation_reference_identity():
    method = Method(name="alpha", propensity_learner=lambda: None)
    first = ImplementationRef(import_path="models:first", version_pin="1", config_digest="same")
    swapped = ImplementationRef(import_path="models:second", version_pin="2", config_digest="same")
    assert method_config_hash(
        method, {"propensity_learner": first}, method_instance_id="m"
    ) != method_config_hash(method, {"propensity_learner": swapped}, method_instance_id="m")


def test_callable_without_implementation_ref_refuses_with_code():
    method = Method(name="dml", propensity_learner=lambda: None)
    with pytest.raises(CodedError) as raised:
        method_config_hash(method, method_instance_id="m")
    assert raised.value.code == "kernel.method.implementation_ref_missing"
    ref = ImplementationRef(import_path="x:y", version_pin="1", config_digest="a")
    assert method_config_hash(
        method, {"propensity_learner": ref}, method_instance_id="m"
    ) != method_config_hash(
        method,
        {
            "propensity_learner": ImplementationRef(
                import_path="x:y", version_pin="1", config_digest="b"
            )
        },
        method_instance_id="m",
    )


def test_registration_hash_survives_the_plan_wire_round_trip():
    from increment.decision_wire import compiled_plan_from_json, compiled_plan_to_json
    from increment.plan import compile_decision_plan
    from increment.semantics.models import MeanMetric

    plan = compile_decision_plan(None, [MeanMetric(name="orders", entity="user", fact="orders")])
    restored = compiled_plan_from_json(compiled_plan_to_json(plan))
    assert Registration.from_plan(plan) == Registration.from_plan(restored)
    from increment.plan import AnalysisPlan

    changed = compile_decision_plan(
        AnalysisPlan(alpha=0.1), [MeanMetric(name="orders", entity="user", fact="orders")]
    )
    assert (
        Registration.from_plan(plan).registration_hash
        != Registration.from_plan(changed).registration_hash
    )
    assert Registration.from_plan(plan).hash() == Registration.from_plan(plan).registration_hash
    assert Registration.from_plan(plan).matches(plan)
    assert not Registration.from_plan(plan).matches(changed)


def test_method_identity_and_registration_round_trip_with_stable_hash():
    from increment.kernel.contracts import contract_hash

    values = (
        MethodIdentity(
            estimator_id="e",
            method_config_hash="cfg",
            method_role="decision",
            method_instance_id="m",
        ),
        Registration(registration_hash="registration"),
    )
    for value in values:
        restored = type(value).from_payload(
            json.loads(json.dumps(value.canonical_payload(), sort_keys=True).encode())
        )
        assert restored == value
        assert restored.hash() == value.hash()
        if isinstance(value, MethodIdentity):
            assert isinstance(restored, MethodIdentity)
            assert restored.hash() == contract_hash("method_identity", restored.canonical_payload())
        else:
            assert isinstance(restored, Registration)
            assert restored.hash() == restored.registration_hash


def test_analysis_spec_hash_excludes_implementation_pins():
    class Design(BaseModel):
        name: str = "d"

    scope = View(view="run", grain="total")
    method = MethodIdentity(
        estimator_id="e", method_config_hash="c", method_role="decision", method_instance_id="i"
    )

    def calculate(
        *,
        current_scope: View = scope,
        registration_hash: str = "r",
        source_refs: dict[str, str] | None = None,
        methods: list[MethodIdentity] | None = None,
    ) -> str:
        return analysis_spec_hash(
            design=Design(),
            metric_hashes={"m": "h"},
            registration_hash=registration_hash,
            source_refs=source_refs or {"s": "d"},
            methods=methods or [method],
            scope=current_scope,
        )

    first = calculate()
    assert calculate() == first
    assert calculate(current_scope=View(view="daily", grain="daily")) != first
    assert calculate(registration_hash="x") != first
    assert calculate(source_refs={"s": "x"}) != first
    assert calculate(methods=[method.model_copy(update={"method_config_hash": "x"})]) != first


def test_execution_identity_hash_tracks_pins_and_portability():
    ref = ImplementationRef(import_path="x:y", version_pin="1", config_digest="a")
    other = ImplementationRef(import_path="z:y", version_pin="2", config_digest="b")

    def calculate(
        implementations: dict[tuple[str, str], ImplementationRef],
        *,
        package_version: str = "1",
        portable: bool = True,
    ) -> str:
        return execution_identity_hash(
            analysis_spec_hash="a",
            implementations=implementations,
            package_version=package_version,
            portable=portable,
        )

    implementations = {("a", "propensity_learner"): ref, ("a", "outcome_learner"): other}
    first = calculate(implementations)
    assert calculate(dict(reversed(tuple(implementations.items())))) == first
    assert calculate(implementations, portable=False) != first
    assert calculate(implementations, package_version="2") != first
    changed = ImplementationRef(import_path="x:y", version_pin="3", config_digest="a")
    assert calculate({**implementations, ("a", "propensity_learner"): changed}) != first


def test_execution_identity_hash_tracks_method_and_learner_bindings():
    propensity = ImplementationRef(
        import_path="models:propensity", version_pin="1", config_digest="same"
    )
    outcome = ImplementationRef(import_path="models:outcome", version_pin="1", config_digest="same")
    args = {"analysis_spec_hash": "analysis", "package_version": "3", "portable": True}
    first = execution_identity_hash(
        implementations={
            ("method-a", "propensity_learner"): propensity,
            ("method-b", "outcome_learner"): outcome,
        },
        **args,
    )
    swapped = execution_identity_hash(
        implementations={
            ("method-a", "outcome_learner"): propensity,
            ("method-b", "propensity_learner"): outcome,
        },
        **args,
    )
    assert first != swapped


def test_learner_version_pins_are_execution_only_and_roles_are_method_bound():
    method = Method(
        name="dml",
        propensity_learner=lambda: None,
        outcome_learner=lambda: None,
    )
    refs = {
        "propensity_learner": ImplementationRef(
            import_path="models:propensity", version_pin="v1", config_digest="p"
        ),
        "outcome_learner": ImplementationRef(
            import_path="models:outcome", version_pin="v1", config_digest="o"
        ),
    }
    pinned_refs = {role: ref.model_copy(update={"version_pin": "v2"}) for role, ref in refs.items()}
    first_config = method_config_hash(method, refs, method_instance_id="m")
    pinned_config = method_config_hash(method, pinned_refs, method_instance_id="m")

    class Design(BaseModel):
        name: str = "d"

    def analysis_spec(config_hash: str) -> str:
        return analysis_spec_hash(
            design=Design(),
            metric_hashes={},
            registration_hash="r",
            source_refs={},
            methods=[
                MethodIdentity(
                    estimator_id="e",
                    method_config_hash=config_hash,
                    method_role="decision",
                    method_instance_id="m",
                )
            ],
            scope=View(view="run", grain="total"),
        )

    def execution_identity(
        config_hash: str, implementations: Mapping[tuple[str, str], ImplementationRef]
    ) -> str:
        return execution_identity_hash(
            analysis_spec_hash=analysis_spec(config_hash),
            implementations=implementations,
            package_version="1",
            portable=True,
        )

    first_spec = analysis_spec(first_config)
    assert pinned_config == first_config
    assert analysis_spec(pinned_config) == first_spec
    assert execution_identity(first_config, {("m", role): ref for role, ref in refs.items()}) != (
        execution_identity(pinned_config, {("m", role): ref for role, ref in pinned_refs.items()})
    )

    swapped_refs = {
        "propensity_learner": refs["outcome_learner"],
        "outcome_learner": refs["propensity_learner"],
    }
    swapped_config = method_config_hash(method, swapped_refs, method_instance_id="m")
    assert swapped_config != first_config
    assert analysis_spec(swapped_config) != first_spec


def test_analysis_request_hash_is_stable_and_order_sensitive():
    from increment.evidence import CountsRequest, MomentsRequest
    from increment.semantics.models import MeanMetric

    scope = View(view="run", grain="total")
    metric = MeanMetric(name="orders", entity="user", fact="orders")
    one, two = CountsRequest(kind="unit"), MomentsRequest(metric=metric)
    value = AnalysisRequest.from_requests(
        (one, two), scope=scope, registration_hash="r", source_ref="s"
    )
    assert (
        value.hash()
        == AnalysisRequest.from_requests(
            (one, two), scope=scope, registration_hash="r", source_ref="s"
        ).hash()
    )
    assert (
        AnalysisRequest.from_requests(
            (two, one), scope=scope, registration_hash="r", source_ref="s"
        ).hash()
        != value.hash()
    )
    assert (
        AnalysisRequest.from_requests(
            (CountsRequest(kind="cluster"), two),
            scope=scope,
            registration_hash="r",
            source_ref="s",
        ).hash()
        != value.hash()
    )


def test_readout_metadata_satisfies_run_metadata():
    from increment.estimation.readout_types import ReadoutMetadata, ReadoutScope
    from increment.kernel.contracts import RunMetadata

    value = ReadoutMetadata(
        scope=ReadoutScope(
            snapshot_id="snapshot", cells=(), decision_cells=(), populations=(), by_source={}
        ),
        cells=(),
    )
    assert isinstance(value, RunMetadata)
    assert hasattr(value, "scope") and hasattr(value, "cells")
    assert isinstance(value.partial, bool) and hasattr(value, "partial_reason")


def test_analysis_request_rejects_empty_or_non_doorway_requests():
    for requests in ((), (object(),)):
        with pytest.raises(CodedError) as raised:
            AnalysisRequest.from_requests(
                requests,
                scope=View(view="run", grain="total"),
                registration_hash="r",
                source_ref="s",
            )
        assert raised.value.code == "kernel.request.invalid"


def test_population_mismatch_refuses():
    from increment.evidence import CountsRequest

    with pytest.raises(CodedError) as raised:
        AnalysisRequest.from_requests(
            (CountsRequest(kind="unit", population="triggered"),),
            scope=View(view="run", grain="total"),
            registration_hash="r",
            source_ref="s",
        )
    assert raised.value.code == "kernel.request.scope_mismatch"


def test_analysis_request_round_trips_only_portable_request_descriptors():
    from increment.evidence import CountsRequest, MomentsRequest
    from increment.kernel.contracts import AnalysisRequest
    from increment.semantics.models import MeanMetric

    metric = MeanMetric(name="orders", entity="user", fact="orders")
    value = AnalysisRequest.from_requests(
        (CountsRequest(kind="unit"), MomentsRequest(metric=metric)),
        scope=View(view="run", grain="total"),
        registration_hash="r",
        source_ref="s",
    )
    payload = json.loads(json.dumps(value.canonical_payload(), sort_keys=True))
    restored = AnalysisRequest.from_payload(payload)
    assert restored == value
    assert restored.hash() == value.hash()


def test_analysis_request_rejects_unserializable_method_with_picklable_error():
    from increment.evidence import MethodFitRequest
    from increment.semantics.models import MeanMetric

    request = MethodFitRequest(
        metric=MeanMetric(name="orders", entity="user", fact="orders"),
        method=Method(name="iptw", propensity_learner=lambda: None),
        control="control",
        arm_order=("control", "treatment"),
        population="assigned",
    )
    with pytest.raises(CodedError) as raised:
        AnalysisRequest.from_requests(
            (request,),
            scope=View(view="run", grain="total"),
            registration_hash="r",
            source_ref="s",
        )
    error = raised.value
    assert error.code == "kernel.request.unportable"
    assert error.context == {"kind": "MethodFitRequest", "field": "method"}
    assert pickle.loads(pickle.dumps(error)).code == error.code
    assert copy.deepcopy(error).context == error.context


def test_analysis_request_json_round_trips_date_request_fields():
    from increment.evidence import SequentialCaptureRequest

    value = AnalysisRequest.from_requests(
        (SequentialCaptureRequest(finalized=True, as_of=date(2026, 1, 3)),),
        scope=View(
            view="asof",
            grain="asof",
            through_day=date(2026, 1, 3),
            completion_policy=True,
        ),
        registration_hash="r",
        source_ref="s",
    )
    payload = json.loads(json.dumps(value.canonical_payload(), sort_keys=True))
    restored = AnalysisRequest.from_payload(payload)
    assert restored.canonical_payload() == payload
    assert restored.hash() == value.hash()


def test_analysis_request_hash_normalizes_equivalent_datetime_offsets():
    from datetime import datetime, timedelta, timezone

    from increment.evidence import SequentialCaptureRequest

    utc = datetime(2026, 1, 3, tzinfo=UTC)
    offset = datetime(2026, 1, 3, 1, tzinfo=timezone(timedelta(hours=1)))
    hashes = tuple(
        AnalysisRequest.from_requests(
            (SequentialCaptureRequest(finalized=True, as_of=value),),
            scope=View(view="asof", grain="asof"),
            registration_hash="r",
            source_ref="s",
        ).hash()
        for value in (utc, offset)
    )
    assert hashes[0] == hashes[1]


def test_analysis_request_rejects_naive_datetime_identity():
    from datetime import datetime

    from increment.errors import InvalidRequestError
    from increment.evidence import SequentialCaptureRequest

    with pytest.raises(InvalidRequestError) as error:
        AnalysisRequest.from_requests(
            (SequentialCaptureRequest(finalized=True, as_of=datetime(2026, 1, 3)),),
            scope=View(view="asof", grain="asof"),
            registration_hash="r",
            source_ref="s",
        )

    assert error.value.code == "kernel.request.datetime_timezone"


def test_analysis_request_json_encodes_uuid_breakout_values():
    import uuid

    from increment.evidence import BreakoutCell, BreakoutIdentity, MethodFitRequest
    from increment.semantics.models import MeanMetric

    metric = MeanMetric(name="orders", entity="user", fact="orders")
    value = uuid.UUID("caa2f392-68f8-4bdc-a8ae-55f53b8a1e51")
    request = MethodFitRequest(
        metric=metric,
        method=Method.unadjusted(),
        control="control",
        arm_order=("control", "treatment"),
        population="assigned",
        cell=BreakoutCell(BreakoutIdentity("id", None), value, False),
    )
    descriptor = AnalysisRequest.from_requests(
        (request,),
        scope=View(
            view="breakout",
            grain="total",
            segment=BreakoutIdentity("id", None),
        ),
        registration_hash="r",
        source_ref="s",
    )
    payload = json.loads(json.dumps(descriptor.canonical_payload()))
    assert payload["requests"][0]["fields"]["cell"]["value"] == str(value)


def test_analysis_request_admits_observational_breakout_and_sequential_requests():
    from increment._evidence_types import BreakoutUnitRowsRequest
    from increment.declarations import Method
    from increment.evidence import (
        BreakoutIdentity,
        MethodFitRequest,
        SequentialCaptureRequest,
        UnitRowsRequest,
    )
    from increment.semantics.models import MeanMetric

    metric = MeanMetric(name="orders", entity="user", fact="orders")
    requests = (
        MethodFitRequest(
            metric=metric,
            method=Method(name="iptw"),
            control="control",
            arm_order=("control", "treatment"),
            population="assigned",
        ),
        BreakoutUnitRowsRequest(metric=metric, breakout=BreakoutIdentity("country", None)),
        SequentialCaptureRequest(finalized=True),
        UnitRowsRequest(metric=metric),
    )
    request = AnalysisRequest.from_requests(
        requests,
        scope=View(
            view="breakout",
            grain="total",
            segment=BreakoutIdentity("country", None),
            completion_policy=True,
        ),
        registration_hash="r",
        source_ref="s",
    )
    assert [descriptor.kind for descriptor in request.requests] == [
        "MethodFitRequest",
        "BreakoutUnitRowsRequest",
        "SequentialCaptureRequest",
        "UnitRowsRequest",
    ]


@pytest.mark.parametrize("case_index", range(9))
@given(agrees=st.booleans())
def test_request_scope_a3_axes(case_index: int, agrees: bool) -> None:
    from increment._evidence_types import (
        BreakoutSlicesRequest,
        BreakoutUnitRowsRequest,
        DayAxisRequest,
    )
    from increment.semantics.models import MeanMetric

    metric = MeanMetric(name="orders", entity="user", fact="orders")
    country = BreakoutIdentity("country", "warehouse")
    device = BreakoutIdentity("device", "warehouse")
    method = Method.unadjusted()
    breakout_scope = View(view="breakout", grain="total", segment=device)
    run_scope = View(view="run", grain="total")
    daily_scope = View(view="daily", grain="daily")
    asof_scope = View(view="asof", grain="asof")
    cases = (
        (
            CountsRequest(kind="unit", population="assigned"),
            View(view="run", grain="total", population="assigned"),
            View(view="run", grain="total", population="triggered"),
            "population",
        ),
        (
            CountsRequest(kind="triggered"),
            View(view="run", grain="total", population="triggered"),
            View(view="run", grain="total", population="assigned"),
            "population",
        ),
        (
            MomentsRequest(metric=metric, grain="daily"),
            daily_scope,
            asof_scope,
            "grain",
        ),
        (
            MomentsRequest(metric=metric, completed_windows_only=True),
            View(view="run", grain="total", completion_policy=True),
            run_scope,
            "completed_windows_only",
        ),
        (
            DayAxisRequest(caller="run_asof", grain="asof", metrics=(metric,), dimension=None),
            asof_scope,
            asof_scope,
            "caller",
        ),
        (
            BreakoutSlicesRequest(breakouts=(country,)),
            breakout_scope,
            run_scope,
            "view",
        ),
        (
            BreakoutMethodMomentsRequest(metric=metric, method=method, breakout=country),
            breakout_scope,
            run_scope,
            "view",
        ),
        (
            BreakoutUnitRowsRequest(metric=metric, breakout=country),
            breakout_scope,
            run_scope,
            "view",
        ),
        (
            MethodFitRequest(
                metric=metric,
                method=method,
                control="control",
                arm_order=("control", "treatment"),
                population="assigned",
                cell=BreakoutCell(country, "US", False),
            ),
            breakout_scope,
            run_scope,
            "view",
        ),
    )
    request, matching, drifted, field = cases[case_index]
    scope = matching if agrees else drifted
    if case_index == 4:
        request = DayAxisRequest(
            caller="run_asof" if agrees else "run_daily",
            grain="asof",
            metrics=(metric,),
            dimension=None,
        )
        scope = asof_scope
    if agrees:
        AnalysisRequest.from_requests(
            (request,), scope=scope, registration_hash="r", source_ref="s"
        )
        return
    with pytest.raises(CodedError) as raised:
        AnalysisRequest.from_requests(
            (request,), scope=scope, registration_hash="r", source_ref="s"
        )
    assert raised.value.code == "kernel.request.scope_mismatch"
    assert raised.value.context == {"kind": type(request).__name__, "field": field}


def test_analysis_request_rejects_unportable_fields_with_code():
    from increment.evidence import SequentialCaptureRequest

    with pytest.raises(CodedError) as raised:
        AnalysisRequest.from_requests(
            (SequentialCaptureRequest(finalized=True, previous=cast(Any, object())),),
            scope=View(view="run", grain="total"),
            registration_hash="r",
            source_ref="s",
        )
    assert raised.value.code == "kernel.request.unportable"
    assert raised.value.context["field"] == "previous"


def test_analysis_spec_refuses_duplicate_method_instance_ids():
    class Design(BaseModel):
        name: str = "d"

    method = MethodIdentity(
        estimator_id="e",
        method_config_hash="c",
        method_role="decision",
        method_instance_id="same",
    )
    with pytest.raises(CodedError) as raised:
        analysis_spec_hash(
            design=Design(),
            metric_hashes={},
            registration_hash="r",
            source_refs={},
            methods=[method, method.model_copy()],
            scope=View(view="run", grain="total"),
        )
    assert raised.value.code == "kernel.method.duplicate_instance"


def _golden_contract_hash(kind: str, payload: object) -> str:
    from increment.kernel.contracts import canonical_json_bytes

    return hashlib.sha256(
        canonical_json_bytes({"schema": 1, "kind": kind, "payload": payload})
    ).hexdigest()


def test_method_config_hash_matches_hand_built_golden_payload():
    method = Method(
        name="ignored",
        propensity_learner=lambda: None,
        outcome_learner=lambda: None,
    )
    implementations = {
        "propensity_learner": ImplementationRef(
            import_path="models.propensity:build", version_pin="1", config_digest="p"
        ),
        "outcome_learner": ImplementationRef(
            import_path="models.outcome:build", version_pin="2", config_digest="o"
        ),
    }
    expected = {
        "variance_reduction": "none",
        "conversion_inference": "auto",
        "covariates": None,
        "procedure": None,
        "propensity_learner": {
            "method_instance_id": "method-1",
            "learner_role": "propensity_learner",
            "import_path": "models.propensity:build",
            "config_digest": "p",
        },
        "outcome_learner": {
            "method_instance_id": "method-1",
            "learner_role": "outcome_learner",
            "import_path": "models.outcome:build",
            "config_digest": "o",
        },
        "folds": None,
    }
    assert method_config_hash(
        method, implementations, method_instance_id="method-1"
    ) == _golden_contract_hash("method_config", expected)


_PRE_REVENUE = CupedCovariate(name="pre_revenue", kind="continuous")


def test_scalar_cuped_config_hash_payload_is_pinned():
    property_binding = CupedCovariateBinding(name="history_a", kind="continuous", property="tenure")
    measure = Measure(fact="purchase", aggregation="sum")
    measure_binding = CupedCovariateBinding(
        name="purchases_pre", kind="continuous", missing="zero", measure=measure
    )
    cases = [
        (
            _PRE_REVENUE,
            {"name": "pre_revenue", "kind": "continuous", "missing": "refuse"},
        ),
        (
            property_binding,
            {
                "name": "history_a",
                "kind": "continuous",
                "missing": "refuse",
                "property": "tenure",
                "source": None,
                "measure": None,
            },
        ),
        (
            measure_binding,
            {
                "name": "purchases_pre",
                "kind": "continuous",
                "missing": "zero",
                "property": None,
                "source": None,
                "measure": measure.model_dump(mode="json"),
            },
        ),
        (None, None),
    ]
    for covariate, expected in cases:
        assert scalar_cuped_config_hash(covariate) == _golden_contract_hash(
            "method_config_v2", {"variance_reduction": "cuped", "covariate": expected}
        )


class _Wider(Method):
    extra: int | None = None


def test_scalar_cuped_hash_is_stable_for_a_method_field_left_at_its_default():
    wider = method_config_hash(_Wider.cuped(covariates=_PRE_REVENUE), method_instance_id="m")
    plain = method_config_hash(Method.cuped(covariates=_PRE_REVENUE), method_instance_id="m")
    assert wider == plain == scalar_cuped_config_hash(_PRE_REVENUE)


def test_scalar_cuped_hash_folds_in_method_fields_set_away_from_their_default():
    covariate = {"name": "pre_revenue", "kind": "continuous", "missing": "refuse"}
    cases = [
        (
            _Wider(name="cuped", variance_reduction="cuped", covariates=(_PRE_REVENUE,), extra=3),
            {"extra": 3},
        ),
        (
            Method(
                name="cuped",
                variance_reduction="cuped",
                covariates=(_PRE_REVENUE,),
                procedure="unadjusted",
                folds=4,
            ),
            {"folds": 4, "procedure": "unadjusted"},
        ),
    ]
    for method, non_default in cases:
        assert method_config_hash(method, method_instance_id="m") == _golden_contract_hash(
            "method_config_v2",
            {
                "variance_reduction": "cuped",
                "covariate": covariate,
                "non_default_fields": non_default,
            },
        )


def test_scalar_cuped_method_with_a_learner_and_no_implementation_ref_refuses():
    method = Method(
        name="cuped",
        variance_reduction="cuped",
        covariates=(_PRE_REVENUE,),
        propensity_learner=lambda: None,
    )
    with pytest.raises(CodedError) as raised:
        method_config_hash(method, method_instance_id="m")
    assert raised.value.code == "kernel.method.implementation_ref_missing"


def test_observational_method_with_cuped_keeps_its_full_method_config_hash():
    for folds in (5, 3):
        method = Method(name="dml", variance_reduction="cuped", covariates="pre", folds=folds)
        assert method_config_hash(method, method_instance_id="m") == _golden_contract_hash(
            "method_config",
            {
                "variance_reduction": "cuped",
                "conversion_inference": "auto",
                "covariates": [{"name": "pre", "kind": "continuous", "missing": "refuse"}],
                "procedure": None,
                "propensity_learner": None,
                "outcome_learner": None,
                "folds": folds,
            },
        )


def test_other_methods_keep_their_hash_kind():
    unadjusted = {
        "variance_reduction": "none",
        "conversion_inference": "auto",
        "covariates": None,
        "procedure": None,
        "propensity_learner": None,
        "outcome_learner": None,
        "folds": None,
    }
    assert method_config_hash(
        Method(name="unadjusted"), method_instance_id="m"
    ) == _golden_contract_hash("method_config", unadjusted)
    second = CupedCovariate(name="sessions_pre", kind="continuous")
    multicovariate = Method.cuped_multicovariate(covariates=[_PRE_REVENUE, second])
    assert method_config_hash(multicovariate, method_instance_id="m") == _golden_contract_hash(
        "method_config",
        {
            **unadjusted,
            "variance_reduction": "cuped_multicovariate",
            "covariates": [
                {"name": "pre_revenue", "kind": "continuous", "missing": "refuse"},
                {"name": "sessions_pre", "kind": "continuous", "missing": "refuse"},
            ],
        },
    )


def test_analysis_spec_hash_matches_hand_built_golden_payload():
    class Design(BaseModel):
        name: str

    scope = View(view="run", grain="total")
    methods = [
        MethodIdentity(
            estimator_id="e2",
            method_config_hash="c2",
            method_role="sensitivity",
            method_instance_id="b",
        ),
        MethodIdentity(
            estimator_id="e1",
            method_config_hash="c1",
            method_role="decision",
            method_instance_id="a",
        ),
    ]
    expected = {
        "design": {"name": "design"},
        "metric_hashes": {"m": "metric"},
        "registration_hash": "registration",
        "source_refs": {"source": "digest"},
        "methods": [
            {
                "estimator_id": "e1",
                "method_config_hash": "c1",
                "method_role": "decision",
                "method_instance_id": "a",
            },
            {
                "estimator_id": "e2",
                "method_config_hash": "c2",
                "method_role": "sensitivity",
                "method_instance_id": "b",
            },
        ],
        "scope": scope.canonical_payload(),
    }
    assert analysis_spec_hash(
        design=Design(name="design"),
        metric_hashes={"m": "metric"},
        registration_hash="registration",
        source_refs={"source": "digest"},
        methods=methods,
        scope=scope,
    ) == _golden_contract_hash("analysis_spec", expected)


def test_execution_identity_hash_matches_hand_built_golden_payload_and_sorts_pins():
    refs = {
        ("method-a", "outcome_learner"): ImplementationRef(
            import_path="models.outcome:build", version_pin="2", config_digest="o"
        ),
        ("method-a", "propensity_learner"): ImplementationRef(
            import_path="models.propensity:build", version_pin="1", config_digest="p"
        ),
    }
    expected = {
        "analysis_spec_hash": "analysis",
        "implementations": [
            {
                "method_instance_id": "method-a",
                "learner_role": "outcome_learner",
                "implementation": {
                    "import_path": "models.outcome:build",
                    "version_pin": "2",
                    "config_digest": "o",
                },
            },
            {
                "method_instance_id": "method-a",
                "learner_role": "propensity_learner",
                "implementation": {
                    "import_path": "models.propensity:build",
                    "version_pin": "1",
                    "config_digest": "p",
                },
            },
        ],
        "package_version": "3",
        "portable": False,
    }
    assert execution_identity_hash(
        analysis_spec_hash="analysis",
        implementations=refs,
        package_version="3",
        portable=False,
    ) == _golden_contract_hash("execution_identity", expected)


def test_execution_identity_hash_sorts_all_implementation_binding_fields():
    refs = {
        ("method-b", "outcome_learner"): ImplementationRef(
            import_path="models:build", version_pin="1", config_digest="a"
        ),
        ("method-a", "propensity_learner"): ImplementationRef(
            import_path="models:build", version_pin="2", config_digest="b"
        ),
    }
    args = {
        "analysis_spec_hash": "analysis",
        "package_version": "3",
        "portable": True,
    }
    assert execution_identity_hash(implementations=refs, **args) == execution_identity_hash(
        implementations=dict(reversed(tuple(refs.items()))), **args
    )


def test_registration_hash_matches_hand_built_golden_payload():
    from increment.plan import compile_decision_plan
    from increment.semantics.models import MeanMetric

    plan = compile_decision_plan(None, [MeanMetric(name="orders", entity="user", fact="orders")])
    expected = {
        "wire_version": 4,
        "declared": False,
        "alpha": 0.05,
        "q": 0.1,
        "path": "warehouse",
        "inference": {"kind": "fixed"},
        "compliance": None,
        "procedures": {
            "orders": {
                "kind": "relative",
                "metric": "orders",
                "role": "unassigned",
                "decision_method": {
                    "name": "unadjusted",
                    "variance_reduction": "none",
                    "conversion_inference": "auto",
                    "covariates": None,
                },
                "sensitivity_methods": [],
                "methods_explicitly_empty": False,
                "alternative": "two-sided",
                "prior": None,
                "prior_is_global": True,
                "alpha": 0.05,
                "family": {"family": {"kind": "none"}, "member": False},
                "inference": {"kind": "fixed"},
                "axis": "relative",
                "scale": "relative",
                "null_lift": 0.0,
            }
        },
        "view_policies": {
            "asof": {
                "kind": "multiplicity",
                "name": "asof",
                "correction": "none",
                "q": None,
                "axes": ["metric", "arm"],
                "guarantee": "none",
            },
            "encouragement_breakout": {
                "kind": "multiplicity",
                "name": "breakout",
                "correction": "none",
                "q": None,
                "axes": ["metric", "arm", "segment"],
                "guarantee": "none",
            },
            "randomized_breakout": {
                "kind": "multiplicity",
                "name": "breakout",
                "correction": "bh",
                "q": 0.1,
                "axes": ["metric", "arm", "segment"],
                "guarantee": "fdr",
            },
        },
    }
    assert Registration.from_plan(plan).registration_hash == _golden_contract_hash(
        "registration", expected
    )
