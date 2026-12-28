from __future__ import annotations

from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from increment import (
    AnalysisPlan,
    Method,
    MetricSpec,
    MultiplicitySpec,
    View,
    from_definitions,
    from_frame,
)
from increment.errors import CodedError, IncrementWarning
from increment.estimation.priors import Normal
from increment.estimation.results import LiftEstimate
from increment.evidence import (
    EvidenceProvider,
    MomentsRequest,
    UnitRowsRequest,
    evidence_provider,
    request_evidence,
)
from increment.frame import CupedCovariate, FramePanelSource, from_unit_panel, from_unit_summary
from increment.readouts import breakout, run
from tests._frame_evidence_requests import _breakout_moments
from tests._override_warnings import allow_declared_overrides
from tests.analysis_factory import view_readout
from tests.warning_codes import warning_codes


def _moments(source, metric, **kwargs) -> tuple[dict[str, Any], ...]:
    rows = request_evidence(evidence_provider(source), MomentsRequest(metric, **kwargs))
    assert isinstance(rows, tuple) and all(isinstance(row, dict) for row in rows)
    return tuple(
        {str(key): value for key, value in row.items()} for row in rows if isinstance(row, dict)
    )


def _records() -> list[dict[str, Any]]:
    return [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "day": 1,
            "exposure": 1,
            "segment": "all",
            "outcome": 5.0 + i % 13 + 0.2 * (i % 7) + 2.0 * (arm == "treatment"),
            "history": None if i % 9 == 0 else float(i % 7 + 1),
        }
        for arm in ("control", "treatment")
        for i in range(48)
    ]


def _scalar(
    name: str,
    *,
    column: str = "history",
    missing: Literal["zero", "impute", "refuse"] = "zero",
) -> Method:
    return Method.cuped(
        name=name,
        covariates=CupedCovariate(name=column, kind="continuous", missing=missing),
    )


def _source(table: pa.Table, specs: list[MetricSpec], *, panel: bool, breakouts=()):
    kwargs = {"date": "day"} if panel else {}
    factory = from_unit_panel if panel else from_unit_summary
    return factory(
        table,
        unit="unit",
        group="arm",
        control="control",
        metrics=specs,
        breakouts=breakouts,
        **kwargs,
    )


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("role", ["decision", "sensitivity"])
def test_adjusted_frame_rechecks_every_override_column(panel, role, monkeypatch):
    with pytest.warns(IncrementWarning):
        source = _source(
            pa.Table.from_pylist(_records()),
            [MetricSpec(name="outcome", decision_method=_scalar("declared"))],
            panel=panel,
        )
    override = _scalar("override", column="nope")
    monkeypatch.setattr(
        source,
        "moments_for_method",
        lambda *args, **kwargs: pytest.fail("preflight must precede scalar acquisition"),
    )
    with pytest.raises(CodedError) as raised:
        if role == "decision":
            run(source, decision_method=override)
        else:
            run(source, sensitivity_methods=(override,))
    assert raised.value.code == "source.frame.metric_missing"


@pytest.mark.parametrize("panel", [False, True])
def test_method_specific_breakout_request_refuses_instead_of_returning_totals(panel):
    source = _source(
        pa.Table.from_pylist(_records()),
        [MetricSpec(name="outcome")],
        panel=panel,
        breakouts=("segment",),
    )
    with pytest.raises(CodedError) as raised:
        source.moments_for_method(
            source.context.metrics[0],
            _scalar("custom"),
            by=("segment",),
        )
    assert raised.value.code == "evidence.breakout_unavailable"


def test_panel_without_an_observation_mapping_serves_scalar_cuped_moments():
    """The observation mapping is sequential metadata: a panel source built without
    one validates an explicit scalar CUPED method and serves the same moments."""
    method = _scalar("declared")
    with pytest.warns(IncrementWarning):
        base = _source(
            pa.Table.from_pylist(_records()),
            [MetricSpec(name="outcome", decision_method=method)],
            panel=True,
        )
    source = FramePanelSource(
        panel=base._sparse_panel,
        metrics=list(base._specs),
        control=base._control,
        experiment_id=base._experiment_id,
        design=base.design,
        plan=base.plan,
        group_counts=dict(base._group_counts),
        n_filled=base._n_filled,
        synthesised_metrics=base.context.metrics,
        source_frame=base._source_frame,
        unit_column=base._unit_column,
    )
    metric = source.context.metrics[0]
    assert source.moments_for_method(metric, method) == base.moments_for_method(metric, method)


@pytest.mark.parametrize("by", [(), ("segment",)])
def test_panel_covariate_missing_policy_is_per_metric(by, tmp_path):
    specs = [
        MetricSpec(
            name=f"outcome_{missing}",
            value_column="outcome",
            decision_method=_scalar(missing, missing=missing),
        )
        for missing in ("impute", "zero")
    ]
    table = pa.Table.from_pylist(_records())
    with pytest.warns(IncrementWarning):
        joint = _source(table, specs, panel=True, breakouts=("segment",))
    joint_results = breakout(joint, "segment") if by else run(joint)
    if not by:
        joint.export_moments(tmp_path / "joint.parquet")
        joint_export = pq.read_table(tmp_path / "joint.parquet").to_pylist()
    for spec in specs:
        with pytest.warns(IncrementWarning):
            alone = _source(table, [spec], panel=True, breakouts=("segment",))
        joint_metric = next(metric for metric in joint.context.metrics if metric.name == spec.name)
        alone_metric = alone.context.metrics[0]
        observed = {
            row["group_id"]: row
            for row in _moments(joint, joint_metric, by=by, include_covariate=True)
        }
        expected = {
            row["group_id"]: row
            for row in _moments(alone, alone_metric, by=by, include_covariate=True)
        }
        assert observed.keys() == expected.keys()
        for arm, row in expected.items():
            for key in ("n", "ref_x", "cx1", "cx2", "cxy"):
                assert observed[arm][key] == pytest.approx(row[key], rel=1e-10)
        alone_results = breakout(alone, "segment") if by else run(alone)
        actual_fit = next(row for row in joint_results if row.metric == spec.name).require_lift()
        expected_fit = alone_results[0].require_lift()
        assert actual_fit.value == pytest.approx(expected_fit.value, rel=1e-10)
        assert actual_fit.log_se == pytest.approx(expected_fit.log_se, rel=1e-10)
        if not by:
            alone.export_moments(tmp_path / f"{spec.name}.parquet")
            exported = pq.read_table(tmp_path / f"{spec.name}.parquet").to_pylist()
            actual_rows = {
                row["group_id"]: row for row in joint_export if row["metric"] == spec.name
            }
            for row in exported:
                for key in ("n", "ref_x", "cx1", "cx2", "cxy"):
                    assert actual_rows[row["group_id"]][key] == pytest.approx(row[key], rel=1e-10)


def test_summary_breakout_imputes_before_outcome_deletion():
    table = pa.table(
        {
            "unit": ["a", "b", "c", "d"],
            "arm": ["control", "control", "treatment", "treatment"],
            "outcome": [1.0, None, 3.0, 4.0],
            "history": [0.0, 100.0, None, 10.0],
            "segment": ["all"] * 4,
        }
    )
    # Missing 1/2 control vs 0/2 treatment: chi-square 1.33 on 1 df, p = 0.25, so only the
    # covariate imputation warns.
    with pytest.warns(IncrementWarning) as recorded:
        source = _source(
            table,
            [
                MetricSpec(
                    name="outcome",
                    missing="skip",
                    decision_method=_scalar("scalar", missing="impute"),
                )
            ],
            panel=False,
            breakouts=("segment",),
        )
    assert "frame.validation.metric_missing_differs_by_arm" not in warning_codes(recorded)
    metric = source.context.metrics[0]
    headline = {row["group_id"]: row for row in _moments(source, metric, include_covariate=True)}
    breakout = {
        row["group_id"]: row
        for row in _moments(source, metric, by=("segment",), include_covariate=True)
    }
    expected_mean = ((0.0 + 100.0 + 10.0) / 3.0 + 10.0) / 2.0
    for observed in (headline, breakout):
        row = observed["treatment"]
        assert row["ref_x"] + row["cx1"] / row["n"] == pytest.approx(expected_mean)


@pytest.mark.parametrize("metric_type", ["mean", "conversion", "ratio"])
def test_segment_with_unobserved_outcomes_matches_its_own_analysis(metric_type):
    records: list[dict[str, Any]] = []
    for i in range(240):
        arm, segment = ("control", "treatment")[i % 2], ("east", "west")[i // 2 % 2]
        history, tenure = float(i * 7 % 13), float(i * 5 % 11)
        noise = float(i * 17 % 19) / 4
        value = 20 + history - tenure + noise + (arm == "treatment") * (1 + (segment == "west"))
        records.append(
            {
                "unit": f"u{i}",
                "arm": arm,
                "segment": segment,
                "history": history,
                "tenure": tenure,
                "region": ("north", "south", "coast")[i // 4 % 3],
                "outcome": float(value > 25) if metric_type == "conversion" else value,
                "orders": 2 + noise,
            }
        )
    for i in range(0, 240, 9):
        records[i]["outcome"] = None
    if metric_type == "ratio":
        for i in range(4, 240, 9):
            records[i]["orders"] = None
    region = CupedCovariate(name="region", kind="categorical")
    spec = MetricSpec(
        name="outcome",
        type=metric_type,
        missing="skip",
        decision_method=Method.cuped_multicovariate(
            name="numeric", covariates=["history", "tenure"]
        ),
        sensitivity_methods=(
            Method.cuped_multicovariate(name="categorical", covariates=region),
            Method.cuped_multicovariate(name="mixed", covariates=["history", region]),
        ),
        **({"numerator": "outcome", "denominator": "orders"} if metric_type == "ratio" else {}),
    )

    def rows(selected, **options):
        experiment, reader = from_frame(
            pa.Table.from_pylist(selected),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[spec],
            **options,
        )
        view = View(view="breakout", grain="total") if options else None
        return view_readout(experiment, reader, *([view] if view else []))

    segmented = rows(records, breakouts=["segment"])
    assert len(segmented) == 6
    for segment in ("east", "west"):
        alone = {row.method: row for row in rows([r for r in records if r["segment"] == segment])}
        for row in segmented:
            if row.dimension_value != segment:
                continue
            expected = alone[row.method]
            assert row.require_lift().value == pytest.approx(
                expected.require_lift().value, rel=1e-10
            )
            assert row.require_lift().log_se == pytest.approx(
                expected.require_lift().log_se, rel=1e-10
            )
            assert row.abs_diff == pytest.approx(expected.abs_diff, rel=1e-10)
            assert row.abs_se == pytest.approx(expected.abs_se, rel=1e-10)


def _three_armed_units(arm_outcome: str, metric_type: str) -> list[dict[str, Any]]:
    """Three arms in two segments; in ``west`` arm ``b``'s outcome is *arm_outcome*."""
    units = []
    for i in range(360):
        arm, segment = ("control", "a", "b")[i % 3], ("east", "west")[i // 3 % 2]
        history, noise = float(i * 7 % 13), float(i * 17 % 19) / 4
        value = 20 + history + noise + 2.0 * (arm == "a") + (arm == "b")
        if metric_type == "conversion":
            value = float(value > 28)
        odd = arm == "b" and segment == "west"
        if odd and arm_outcome == "one unit" and i > 5:
            continue
        units.append(
            {
                "unit": f"u{i}",
                "arm": arm,
                "segment": segment,
                "history": history,
                "tenure": float(i * 5 % 11),
                "outcome": {"zero": 0.0, "negative": -value, "constant": 5.0, "missing": None}.get(
                    arm_outcome, value
                )
                if odd
                else value,
                **({"orders": 2 + noise} if metric_type == "ratio" else {}),
            }
        )
    return units


def _three_armed_warehouse(units, *, segmented: bool, artifact: bool, tmp_path):
    """The same units as events; the covariates are properties known before exposure."""
    import ibis

    from tests.test_cuped_portable_journey import _publish
    from tests.warehouse_cuped_cases import mixed_cuped_definitions_yaml, mixed_cuped_event_rows

    source = "segmented" if segmented else "alone"
    events = mixed_cuped_event_rows(
        [
            {
                "user_id": unit["unit"],
                "variant": unit["arm"],
                "revenue": unit["outcome"],
                "orders": 1,
                "signups": 1,
                "pre_revenue": unit["history"],
                "region": unit["segment"],
                "country": ("n", "s")[int(unit["tenure"]) % 2],
                "device": "phone",
                "new_user": "old",
            }
            for unit in units
        ]
    )
    text = mixed_cuped_definitions_yaml(source, breakout=True).replace(
        "{control: 0.5, treatment: 0.5}", "{control: 0.34, a: 0.33, b: 0.33}"
    )
    if not segmented:
        text = text.replace(
            "    breakouts:\n      - property: region\n        source: events\n", ""
        )
    con = ibis.duckdb.connect()
    con.create_table(source, obj=events)
    path = tmp_path / f"{source}.yaml"
    path.write_text(text)
    bound = from_definitions(path, con, experiment_name="mixed_cuped")
    return _publish(con, bound)[0] if artifact else bound


@pytest.mark.grid("each row is another way an arm falls out: its outcome, the method that decides")
@pytest.mark.parametrize(
    ("ingress", "metric_type", "arm_outcome", "decision"),
    [
        *(
            ("summary", "mean", outcome, "mixed")
            for outcome in ("zero", "negative", "constant", "one unit", "missing")
        ),
        *(
            ("summary", "mean", outcome, "scalar")
            for outcome in ("zero", "negative", "one unit", "missing")
        ),
        ("summary", "ratio", "zero", "mixed"),
        ("summary", "ratio", "one unit", "scalar"),
        ("summary", "conversion", "one unit", "mixed"),
        ("summary", "conversion", "zero", "scalar"),
        ("summary", "conversion", "zero", "plain"),
        ("summary", "conversion", "one unit", "scalar, bonferroni with a prior"),
        ("panel", "mean", "zero", "mixed"),
        ("panel", "mean", "one unit", "scalar"),
        *(
            pytest.param(
                *(ingress, "mean", "zero", "mixed"),
                marks=[pytest.mark.integration, pytest.mark.slow],
            )
            for ingress in ("definitions", "artifact")
        ),
    ],
)
@pytest.mark.filterwarnings("ignore::increment.errors.IncrementWarning")
def test_an_arms_outcomes_do_not_move_its_siblings_in_a_segment(
    ingress, metric_type, arm_outcome, decision, tmp_path
):
    """A sibling's row equals the analysis of the segment alone, whatever one arm measured; only
    an arm with fewer than two observed units is left out of the fit all arms share, and one with
    a single unit out of the family too."""
    decision, _, bonferroni = decision.partition(", ")
    methods = {
        "mixed": Method.cuped_multicovariate(name="mixed", covariates=["history", "tenure"]),
        "scalar": _scalar("scalar"),
        "plain": Method.unadjusted(name="plain"),
    }
    units = _three_armed_units(arm_outcome, metric_type)
    spec = MetricSpec(
        name="outcome",
        type=metric_type,
        missing="error" if ingress == "panel" else "skip",
        decision_method=methods.pop(decision),
        sensitivity_methods=tuple(methods.values()),
        prior=Normal(mu=0.0, sigma=0.3) if bonferroni else None,
        **({"numerator": "outcome", "denominator": "orders"} if metric_type == "ratio" else {}),
    )

    plan = (
        AnalysisPlan(primary="outcome", view_multiplicity=MultiplicitySpec(correction="bonferroni"))
        if bonferroni
        else None
    )

    def rows(selected, *, segmented: bool):
        view = [View(view="breakout", grain="total")] if segmented else []
        if ingress in ("definitions", "artifact"):
            bound = _three_armed_warehouse(
                selected, segmented=segmented, artifact=ingress == "artifact", tmp_path=tmp_path
            )
            return view_readout(*bound, *view, metrics=["revenue"])
        panel = ingress == "panel"
        bound = from_frame(
            pa.Table.from_pylist([{**unit, "day": 1} for unit in selected] if panel else selected),
            shape=ingress,
            unit="unit",
            group="arm",
            control="control",
            metrics=[spec],
            plan=plan,
            **({"date": "day"} if panel else {}),
            **({"breakouts": ["segment"]} if segmented else {}),
        )
        return view_readout(*bound, *view)

    def of_arm(found, arm):
        return {
            row.method: row
            for row in found
            if row.group_id == arm and getattr(row, "dimension_value", "west") == "west"
        }

    def estimates(row, *, interval=False):
        lift = row.require_lift()  # an exact conversion test has no standard error of its log
        ends = [lift.lb, lift.ub] if interval else []
        return [lift.value, lift.log_se or 0.0, row.abs_diff, row.abs_se, *ends]

    few = arm_outcome in ("one unit", "missing")
    compared = [u for u in units if not (few and u["arm"] == "b" and u["segment"] == "west")]
    west = [unit for unit in compared if unit["segment"] == "west"]
    segmented = rows(units, segmented=True)
    siblings, alone = of_arm(segmented, "a"), of_arm(rows(west, segmented=False), "a")
    assert siblings.keys() == alone.keys() and siblings
    for name, row in siblings.items():
        assert estimates(row) == pytest.approx(estimates(alone[name]), rel=1e-9)
    if arm_outcome == "one unit":
        without = of_arm(rows(compared, segmented=True), "a")
        decided = [estimates(found[decision], interval=True) for found in (siblings, without)]
        assert decided[0] == pytest.approx(decided[1], rel=1e-9)
    own = of_arm(segmented, "b")
    assert own.keys() == siblings.keys()
    if arm_outcome != "constant" and metric_type != "conversion":
        assert not any(row.lift for row in own.values())


def test_panel_scalar_fixed_caps_are_applied_once():
    table = pa.Table.from_pylist(
        [{**row, "history": float(i % 7)} for i, row in enumerate(_records())]
    )
    method = _scalar("scalar")
    spec = MetricSpec(
        name="outcome",
        decision_method=method,
        winsorization={"lower_value": 6.0, "upper_value": 14.0},
    )
    panel = _source(table, [spec], panel=True)
    summary = _source(table, [spec], panel=False)
    panel_rows = {
        row["group_id"]: row for row in _moments(panel, panel.context.metrics[0], method=method)
    }
    summary_rows = {
        row["group_id"]: row for row in _moments(summary, summary.context.metrics[0], method=method)
    }
    assert sum(row["winsor_n_lower"] + row["winsor_n_upper"] for row in summary_rows.values()) > 0
    for arm, expected in summary_rows.items():
        for key in ("winsor_n_lower", "winsor_n_upper", "ref_y", "cy1", "cy2", "cxy"):
            assert panel_rows[arm][key] == pytest.approx(expected[key], rel=1e-10)
    panel_result, summary_result = run(panel)[0], run(summary)[0]
    assert isinstance(panel_result, LiftEstimate) and isinstance(summary_result, LiftEstimate)
    assert panel_result.require_lift().value == pytest.approx(
        summary_result.require_lift().value, rel=1e-10
    )
    assert panel_result.require_lift().log_se == pytest.approx(
        summary_result.require_lift().log_se, rel=1e-10
    )


@pytest.mark.parametrize("metric_type", ["mean", "retention"])
def test_panel_scalar_override_preserves_unit_reduction_refusal(metric_type):
    rows = [{**row, "history": float(i % 7)} for i, row in enumerate(_records())]
    rows += [{**row, "day": 3, "outcome": 1000.0} for row in rows]
    spec = (
        MetricSpec(name="outcome", type="retention", threshold_days=2)
        if metric_type == "retention"
        else MetricSpec(name="outcome", window_days=2)
    )
    source = from_unit_panel(
        pa.Table.from_pylist(rows),
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposure",
        observation_end=4,
        control="control",
        metrics=[spec],
    )
    with pytest.raises(CodedError) as ordinary:
        request_evidence(evidence_provider(source), UnitRowsRequest(source.context.metrics[0]))
    with pytest.raises(CodedError) as adjusted:
        run(source, decision_method=_scalar("scalar"))
    assert adjusted.value.code == ordinary.value.code == "source.frame.unit_frame_panel"


def test_sequential_frame_scalar_sensitivity_has_coded_policy_refusal():
    from increment import AnalysisPlan
    from increment.semantics.design import Randomized
    from increment.semantics.models import InferenceSpec

    spec = MetricSpec(name="outcome", sensitivity_methods=(_scalar("scalar"),))
    plan = AnalysisPlan(primary="outcome", inference=InferenceSpec(kind="asymptotic_mean"))
    rows = [{**row, "history": float(i % 7)} for i, row in enumerate(_records())]
    with pytest.raises(CodedError) as raised:
        from_frame(
            pa.Table.from_pylist(rows),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposure",
            metrics=[spec],
            plan=plan,
            design=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
        )
    assert raised.value.code == "sequential.source.invalid"


def test_mixed_breakout_collision_mapping_matches_each_standalone():
    rows = [
        {
            **row,
            "outcome": 10.0 + i % 13 + (row["arm"] == "treatment"),
            "y": float(i % 7),
            "__covariate_y": float((i * 5) % 11),
        }
        for i, row in enumerate(_records())
    ]
    methods = tuple(
        Method.cuped_multicovariate(
            name=name, covariates=CupedCovariate(name=column, kind="continuous")
        )
        for name, column in (("first", "y"), ("second", "__covariate_y"))
    )

    def estimates(selected):
        experiment, resolver = from_frame(
            pa.Table.from_pylist(rows),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            control="control",
            metrics=[
                MetricSpec(
                    name="outcome", decision_method=selected[0], sensitivity_methods=selected[1:]
                )
            ],
            breakouts=["segment"],
        )
        return {
            (row.dimension_value, row.method): row
            for row in view_readout(experiment, resolver, View(view="breakout", grain="total"))
        }

    joint = estimates(methods)
    for method in methods:
        for key, expected in estimates((method,)).items():
            assert joint[key].require_lift().value == pytest.approx(
                expected.require_lift().value, rel=1e-10
            )
            assert joint[key].require_lift().log_se == pytest.approx(
                expected.require_lift().log_se, rel=1e-10
            )


# Failure locality is readout assembly, shared by every source, so both method roles run on
# the frames; each warehouse reader runs once per missing policy to pin that it raises the
# frame's covariate code with the failed method's siblings intact.
@pytest.mark.integration
@pytest.mark.parametrize(
    ("missing", "role", "ingress"),
    [
        ("refuse", "decision", "summary"),
        ("refuse", "decision", "panel"),
        ("refuse", "sensitivity", "summary"),
        ("refuse", "sensitivity", "panel"),
        ("impute", "decision", "summary"),
        ("impute", "decision", "panel"),
        ("impute", "sensitivity", "summary"),
        ("impute", "sensitivity", "panel"),
        ("refuse", "decision", "native"),
        ("refuse", "decision", "artifact"),
        ("impute", "decision", "native"),
        ("impute", "decision", "artifact"),
    ],
)
@pytest.mark.slow
@allow_declared_overrides
def test_scalar_missing_failure_is_local_to_its_method(tmp_path, ingress, role, missing):
    treatment_group = "treatment"
    expected_code = (
        "frame.validation.metric_covariate_column"
        if missing == "refuse"
        else "frame.validation.metric_covariate_impute_all_null"
    )
    if ingress in ("summary", "panel"):
        rows = [
            {
                **row,
                "history": None if missing == "impute" or i == 0 else float(i % 7),
                "other_history": float((i * 5) % 11),
            }
            for i, row in enumerate(_records())
        ]
        bad = _scalar("bad", missing=missing)
        good = _scalar("good", column="other_history")
        mixed = Method.cuped_multicovariate(
            name="mixed", covariates=CupedCovariate(name="other_history", kind="continuous")
        )
        methods = (
            (bad, Method.unadjusted(), good, mixed)
            if role == "decision"
            else (Method.unadjusted(), bad, good, mixed)
        )
        specs = [
            MetricSpec(name="outcome", decision_method=methods[0], sensitivity_methods=methods[1:]),
            MetricSpec(name="other", value_column="outcome"),
        ]
        analysis = (
            from_frame(
                pa.Table.from_pylist(rows),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                control="control",
                metrics=specs,
            )
            if ingress == "panel"
            else from_frame(
                pa.Table.from_pylist(rows),
                shape="summary",
                unit="unit",
                group="arm",
                control="control",
                metrics=specs,
            )
        )
        metric_name = "outcome"
    else:
        import json

        import yaml

        from tests.test_artifact_covariates import _publish_and_reopen
        from tests.test_cuped_covariate_sources import _scalar_native_case

        path, con, declared, _tenure, _groups, _revenue = _scalar_native_case(tmp_path)
        scalar, good = declared
        assert scalar.covariates is not None
        bad = Method.cuped(
            name="bad",
            covariates=tuple(
                covariate.model_copy(update={"missing": missing}) for covariate in scalar.covariates
            ),
        )
        mixed = Method.cuped_multicovariate(name="mixed", covariates=good.covariates)
        methods = (
            (bad, Method.unadjusted(), good, mixed)
            if role == "decision"
            else (Method.unadjusted(), bad, good, mixed)
        )
        definitions = yaml.safe_load(path.read_text())
        definitions["experiments"][0]["plan"]["primary"] = {
            "metric": "revenue",
            "decision_method": methods[0].model_dump(mode="json", exclude_none=True),
            "sensitivity_methods": [
                method.model_dump(mode="json", exclude_none=True) for method in methods[1:]
            ],
        }
        path.write_text(json.dumps(definitions))
        con.raw_sql(
            "UPDATE cov_events SET tenure = NULL"
            + (" WHERE user_id = 'u1'" if missing == "refuse" else "")
        )
        if ingress == "artifact":
            analysis, _manifest = _publish_and_reopen(
                path, con, request_covariate=False, full_catalog=True
            )
        else:
            analysis = from_definitions(path, con, experiment_name="cov_test")
        metric_name = "revenue"
        treatment_group = next(arm for arm in _groups.values() if arm != "control")
    result = view_readout(*analysis)
    by_method = {
        row.method: row
        for row in result
        if isinstance(row, LiftEstimate) and row.metric == metric_name
    }
    assert set(by_method) == {method.name for method in methods}
    failed = by_method["bad"]
    assert failed.lift is None
    assert failed.failure_code == expected_code
    assert failed.method_role == role
    assert failed.metric == metric_name and failed.group_id == treatment_group
    assert result.metadata is not None
    record = next(
        item
        for item in result.metadata.cells
        if item.cell.metric == metric_name and item.cell.method == "bad"
    )
    assert record.failure is not None and record.failure.code == expected_code
    assert record.sampling is not None and record.sampling.available is False
    for method in methods:
        if method.name != "bad":
            assert by_method[method.name].lift is not None
            assert by_method[method.name].failure_code is None
            (standalone,) = view_readout(
                *analysis, metrics=[metric_name], decision_method=method, sensitivity_methods=()
            )
            assert isinstance(standalone, LiftEstimate)
            assert by_method[method.name].require_lift().value == pytest.approx(
                standalone.require_lift().value, rel=1e-10
            )
            assert by_method[method.name].require_lift().log_se == pytest.approx(
                standalone.require_lift().log_se, rel=1e-10
            )
    if ingress in ("summary", "panel"):
        assert any(
            isinstance(row, LiftEstimate) and row.metric == "other" and row.lift is not None
            for row in result
        )


@pytest.mark.parametrize("encouragement", [False, True])
@pytest.mark.parametrize("role", ["decision", "sensitivity"])
def test_scalar_missing_cell_retains_posterior_unavailability(encouragement, role):
    from increment.estimation.inference import Normal
    from increment.semantics.design import Encouragement, Randomized, UptakeSpec

    rows = [
        {**row, "uptake": int(row["arm"] == "treatment" and i % 4 != 0)}
        for i, row in enumerate(_records())
    ]
    bad, naive = _scalar("bad", missing="refuse"), Method.unadjusted()
    methods = (bad, naive) if role == "decision" else (naive, bad)
    design = (
        Encouragement(control_group="control", uptake=UptakeSpec(fact="uptake"))
        if encouragement
        else Randomized(control_group="control")
    )
    experiment, resolver = from_frame(
        pa.Table.from_pylist(rows),
        shape="summary",
        unit="unit",
        group="arm",
        design=design,
        uptake="uptake" if encouragement else None,
        metrics=[
            MetricSpec(
                name="outcome",
                preferred_direction="decrease",
                decision_method=methods[0],
                sensitivity_methods=methods[1:],
            )
        ],
    )
    result = view_readout(experiment, resolver, prior=Normal(mu=0.0, sigma=0.1), estimands=("itt",))
    failed = next(row for row in result if row.method == "bad")
    assert isinstance(failed, LiftEstimate)
    assert failed.preferred_direction == "decrease"
    assert failed.lift is None and failed.method_role == role
    assert failed.posterior_available is False
    assert failed.posterior_reason_code in {
        "frame.validation.metric_covariate_column",
        "estimation.results.lift.t_posterior_sufficient_statistics",
    }


def test_override_preflight_uses_public_covariate_inventory():
    with pytest.warns(IncrementWarning):
        source = _source(
            pa.Table.from_pylist(_records()),
            [MetricSpec(name="outcome", decision_method=_scalar("declared"))],
            panel=False,
        )

    class PublicSource(EvidenceProvider):
        evidence = source.evidence
        context = source.context
        capabilities = source.capabilities
        shape = source.shape
        available_covariates = source.available_covariates
        operations = source.operations
        breakouts = source.breakouts
        unit_frame = source.unit_frame
        unit_counts = source.unit_counts
        cluster_counts = source.cluster_counts
        compliance_dates = source.compliance_dates
        compliance_summary = source.compliance_summary
        sql = source.sql
        close = source.close

        def moments(self, *args, **kwargs):
            pytest.fail("preflight must precede outcome acquisition")

        def moments_for_method(self, *args, **kwargs):
            pytest.fail("preflight must precede scalar acquisition")

    with pytest.raises(CodedError) as raised:
        run(PublicSource(), decision_method=_scalar("override", column="nope"))
    assert raised.value.code == "facade.analysis_config.cuped_linear_covariates"


def _pre_table(*, null_pre: bool) -> pa.Table:
    rows = []
    for arm in ("control", "treatment"):
        for i in range(12):
            rows.append(
                {
                    "unit": f"{arm}-{i}",
                    "arm": arm,
                    "day": 1,
                    "segment": "all",
                    "outcome": 5.0 + i + 0.3 * (i % 3) + 2.0 * (arm == "treatment"),
                    "pre": None if null_pre and arm == "control" and i == 0 else float(i),
                }
            )
    return pa.Table.from_pylist(rows)


def _refusing_pre_spec() -> MetricSpec:
    scalar = Method.cuped(
        name="adjusted",
        covariates=CupedCovariate(name="pre", kind="continuous", missing="refuse"),
    )
    return MetricSpec(
        name="outcome", decision_method=Method.unadjusted(), sensitivity_methods=(scalar,)
    )


@pytest.mark.parametrize("panel", [False, True])
def test_outcome_only_moments_do_not_acquire_an_unrequested_covariate(panel):
    source = _source(_pre_table(null_pre=True), [_refusing_pre_spec()], panel=panel)
    naive = _source(
        _pre_table(null_pre=True),
        [MetricSpec(name="outcome", decision_method=Method.unadjusted())],
        panel=panel,
    )
    observed = _moments(source, source.context.metrics[0])
    expected = _moments(naive, naive.context.metrics[0])
    assert {row["group_id"]: row["n"] for row in observed} == {"control": 12, "treatment": 12}
    assert observed == expected
    for row in observed:
        assert row["ref_x"] is None and row["cx1"] is None and row["cx2"] is None


@pytest.mark.parametrize("panel", [False, True])
def test_opted_in_covariate_refuses_the_declared_missing_column(panel):
    source = _source(_pre_table(null_pre=True), [_refusing_pre_spec()], panel=panel)
    with pytest.raises(CodedError) as raised:
        _moments(source, source.context.metrics[0], include_covariate=True)
    assert raised.value.code == "frame.validation.metric_covariate_column"
    assert raised.value.context["covariate"] == "pre"
    assert raised.value.context["n_missing"] == 1


@pytest.mark.parametrize("panel", [False, True])
def test_refused_adjusted_request_does_not_poison_a_later_outcome_only_request(panel):
    source = _source(_pre_table(null_pre=True), [_refusing_pre_spec()], panel=panel)
    metric = source.context.metrics[0]
    with pytest.raises(CodedError):
        _moments(source, metric, include_covariate=True)
    rows = _moments(source, metric)
    assert {row["group_id"]: row["n"] for row in rows} == {"control": 12, "treatment": 12}
    assert all(row["ref_x"] is None for row in rows)


@pytest.mark.parametrize("panel", [False, True])
def test_outcome_only_request_does_not_strip_a_later_covariate_request(panel):
    source = _source(_pre_table(null_pre=False), [_refusing_pre_spec()], panel=panel)
    metric = source.context.metrics[0]
    _moments(source, metric)
    rows = _moments(source, metric, include_covariate=True)
    for row in rows:
        assert row["ref_x"] + row["cx1"] / row["n"] == pytest.approx(5.5, rel=1e-12)


@pytest.mark.parametrize("panel", [False, True])
def test_opted_in_covariate_moments_match_complete_data_oracle(panel):
    source = _source(_pre_table(null_pre=False), [_refusing_pre_spec()], panel=panel)
    rows = _moments(source, source.context.metrics[0], include_covariate=True)
    assert {row["group_id"] for row in rows} == {"control", "treatment"}
    for row in rows:
        # pre takes the values 0..11 in each arm: mean 5.5, sum of squared deviations 143.
        assert row["n"] == 12
        mean = row["ref_x"] + row["cx1"] / row["n"]
        centered_ss = row["cx2"] - row["cx1"] ** 2 / row["n"]
        assert mean == pytest.approx(5.5, rel=1e-12)
        assert centered_ss == pytest.approx(143.0, rel=1e-12)


def test_breakout_refusal_names_the_declared_covariate():
    table = pa.Table.from_pylist(
        [
            {"unit": "c1", "arm": "control", "day": 1, "segment": "A", "outcome": 1.0, "pre": None},
            {"unit": "c2", "arm": "control", "day": 1, "segment": "A", "outcome": 3.0, "pre": 2.0},
            {
                "unit": "t1",
                "arm": "treatment",
                "day": 1,
                "segment": "A",
                "outcome": 2.0,
                "pre": 1.0,
            },
            {
                "unit": "t2",
                "arm": "treatment",
                "day": 1,
                "segment": "A",
                "outcome": 5.0,
                "pre": 2.0,
            },
        ]
    )
    source = _source(table, [_refusing_pre_spec()], panel=True, breakouts=("segment",))
    metric = source.context.metrics[0]
    scalar = _refusing_pre_spec().sensitivity_methods[0]
    breakout_rows = _breakout_moments(source, metric, scalar, by=("segment",))
    ((dimension, segment, refusal, context),) = breakout_rows.refusals
    assert (dimension, segment) == ("segment", "A")
    assert refusal.code == "frame.validation.metric_covariate_column"
    assert context["covariate"] == "pre"
    assert context["n_missing"] == 1
