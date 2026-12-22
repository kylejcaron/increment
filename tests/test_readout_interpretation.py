"""Public readout journeys retain evidence for interpretation and replay."""

import json
import re
import warnings
from fractions import Fraction
from typing import Any, cast

import pandas as pd
import pytest

from increment import (
    AnalysisPlan,
    ExperimentMetric,
    MetricSpec,
    View,
    from_frame,
    from_moments,
    from_switchback_frame,
)
from increment._interpretation import (
    interpret_readout,
    project_effect,
    readout_evidence_columns,
    render_readout_text,
)
from increment.errors import WireFormatError
from increment.estimation.readout_types import CellKey, ReadoutResults
from increment.semantics.design import Randomized
from increment.workflows import capture_sequential
from tests.analysis_factory import view_readout


def test_low_reliability_caveat_does_not_claim_the_default_floor():
    from increment.breakout.estimates import run_breakout
    from increment.estimation.results import DEFAULT_RELIABILITY_FLOOR
    from increment.tables import estimates_to_readout
    from tests.breakout.test_estimates import _make_arm_row, _windowed_mean_metric

    # 75 units per arm clears the default floor but not the configured one.
    summary = pd.DataFrame(
        [
            _make_arm_row(n=75, mean=mean, var=4.0, country="thin", group_id=group)
            for group, mean in (("control", 10.0), ("treatment", 11.0))
        ]
    )
    (row,) = run_breakout(
        summary=summary,
        metrics=[_windowed_mean_metric()],
        control_group="control",
        dimension="country",
        reliability_floor=100,
    )
    assert row.low_reliability is True
    plain, flagged = (
        estimates_to_readout([r])[0]["effect_interpretation"]
        for r in (row.model_copy(update={"low_reliability": False}), row)
    )

    assert isinstance(plain, str) and isinstance(flagged, str)
    caveat = flagged.removeprefix(plain)
    assert caveat != flagged
    assert str(DEFAULT_RELIABILITY_FLOOR) not in caveat


def test_sequential_breakout_rejection_overrides_low_reliability_suppression():
    from increment._interpretation import render_effect_interpretation
    from increment.breakout.estimates import BreakoutEstimate
    from increment.estimators import AsymptoticMean, SequentialCell, estimate_sequential
    from tests.asymptotic_cases import mean_capture, mean_records, mean_registration

    registration = mean_registration(
        cells=(
            SequentialCell(
                metric="outcome",
                group_id="treatment",
                segment=(("country", "US"),),
                alternative="greater",
            ),
        )
    )
    snapshot = mean_capture(
        registration,
        mean_records([1, 2] * 20, [8, 10] * 20, segment={"country": "US"}),
    )
    computation = estimate_sequential(snapshot, AsymptoticMean(registration=registration))
    sequential_row = computation.results[0]
    assert sequential_row.sequential_result is not None
    assert sequential_row.sequential_result.rejects()
    assert sequential_row.stat_sig()

    fields = sequential_row.model_dump()
    fields.update(dimension="country", dimension_value="US", low_reliability=True)
    breakout = BreakoutEstimate.model_validate(fields)

    interpretation = render_effect_interpretation(breakout)

    assert interpretation is not None
    assert "effect direction supported (increase)" in interpretation


def test_brief_family_label_matches_selection_qualification():
    from increment import render
    from increment.tables import estimates_to_readout
    from tests.test_asymptotic_public_sources import _ebh_family_run

    result = _ebh_family_run()
    (selected,) = [row for row in estimates_to_readout(result.readout()) if row["discovery"]]
    label = str(selected["selection_qualification"]).split(" family selection")[0]
    assert label == "e-BH"
    (line,) = [
        line
        for line in render(result, "brief").splitlines()
        if line.startswith(f"{selected['metric']} /")
    ]
    assert f"{4}-member {label}" in line


def test_explicit_non_significance_suppresses_excluding_interval_claim():
    from types import SimpleNamespace

    from increment._interpretation import render_effect_interpretation
    from increment.estimation.results import Estimate

    row = SimpleNamespace(
        value_scale="relative",
        null_lift=0.0,
        null_abs=None,
        alternative="greater",
        lift=Estimate(value=0.2, lb=0.1, ub=0.3, level=0.95),
        stat_sig=False,
    )

    interpretation = render_effect_interpretation(row)

    assert interpretation is not None
    assert "does not reject" in interpretation.lower()
    assert "increase" not in interpretation.lower()


def test_one_sided_split_metric_side_reports_the_split_not_the_margin():
    from types import SimpleNamespace

    from increment._interpretation import render_effect_interpretation

    # Disconnected rays: one lies below the tested null and the other above it.
    components = (SimpleNamespace(lower=None, upper=0.8), SimpleNamespace(lower=1.2, upper=None))
    row = SimpleNamespace(
        value_scale="relative",
        null_lift=-0.10,
        null_abs=None,
        alternative="greater",
        stat_sig=True,
        sequential_result=SimpleNamespace(
            rejects=lambda: True,
            bounds=SimpleNamespace(
                status="available", components=components, level=0.95, alpha=0.05
            ),
        ),
        metric_rejection_side=lambda: "split",
    )

    interpretation = render_effect_interpretation(row)

    assert interpretation is not None
    assert "spans both sides of the tested null" in interpretation
    assert "margin met" not in interpretation


def _mean_frame(*, n_control=100, n_treatment=100, treatment_shift=0.2, constant_guard=False):
    rows = []
    for group, count, shift in (
        ("control", n_control, 0.0),
        ("treatment", n_treatment, treatment_shift),
    ):
        for i in range(count):
            rows.append(
                {
                    "unit": f"{group}-{i}",
                    "arm": group,
                    "value": float(i % 11 + shift),
                    "guard": 1.0 if constant_guard else float(i % 7 + 1),
                    "cluster": f"{group}-{i % 3}",
                }
            )
    return pd.DataFrame(rows)


def _run_mean(
    frame,
    *,
    allocation=True,
    allocation_scheme=True,
    guardrail=False,
    cluster=None,
    control="control",
    sensitivity_methods=None,
    prior=None,
    alpha=0.05,
):
    if control != "control":
        frame = frame.copy()
        frame["arm"] = frame["arm"].replace({"control": control})
    design = Randomized(
        control_group=control,
        allocation={control: 0.5, "treatment": 0.5} if allocation else None,
        allocation_scheme="independent" if allocation_scheme else None,
    )
    metrics = [MetricSpec(name="value", type="mean")]
    plan = AnalysisPlan(
        primary="value",
        alpha=alpha,
        guardrails=[ExperimentMetric(metric="guard", margin=0.02)] if guardrail else [],
    )
    if guardrail:
        metrics.append(MetricSpec(name="guard", type="mean", preferred_direction="decrease"))
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=design,
        metrics=metrics,
        plan=plan,
        cluster=cluster,
    )
    return (
        view_readout(experiment, resolver, prior=prior)
        if sensitivity_methods is None
        else view_readout(
            experiment, resolver, sensitivity_methods=sensitivity_methods, prior=prior
        )
    )


def _interpret(results):
    return interpret_readout(results, results.metadata)


@pytest.mark.integration
def test_directional_binomial_guardrail_projection_uses_its_set_alpha():

    from increment.estimation.results import LiftEstimate

    data = pd.DataFrame(
        [
            {
                "unit": f"{group}-{index}",
                "arm": group,
                "revenue": float(index + (group == "treatment")),
                "complaints": int(index < (20 if group == "control" else 17)),
            }
            for group in ("control", "treatment")
            for index in range(500)
        ]
    )
    results = view_readout(
        *from_frame(
            data,
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
                allocation_scheme="independent",
            ),
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(
                    name="complaints",
                    type="conversion",
                    preferred_direction="decrease",
                ),
            ],
            plan=AnalysisPlan(
                primary="revenue",
                guardrails=[ExperimentMetric(metric="complaints", margin=0.02)],
            ),
        )
    )
    guardrail = next(row for row in results if row.metric == "complaints")
    assert isinstance(guardrail, LiftEstimate)
    assert guardrail.binomial_set is not None
    assert guardrail.binomial_set.alpha == pytest.approx(0.1)
    assert guardrail.binomial_set.level == pytest.approx(0.9)
    assert guardrail.binomial_set.decision_alpha == pytest.approx(0.05)
    assert guardrail.lift is not None

    projection = project_effect(guardrail)
    assert projection.alpha == pytest.approx(0.1)
    rendered = str(results)
    guardrail_line = next(
        line
        for line in rendered.splitlines()
        if line.startswith("complaints (guardrail, relative lift):")
    )
    assert "at 90% confidence" in guardrail_line


def test_prior_backed_repr_shows_posterior_without_preferred_direction():
    from increment.estimation.inference import Normal

    results = _run_mean(_mean_frame(), prior=Normal(mu=0.0, sigma=0.1))

    rendered = repr(results)

    assert "value posterior: estimate=" in rendered
    assert "chance_to_beat=" in rendered


def test_posterior_estimate_reads_in_percent_on_the_relative_scale_only():
    from increment.estimation.inference import Normal

    results = _run_mean(_mean_frame(), prior=Normal(mu=0.0, sigma=0.1))
    row = next(row for row in results if row.posterior_available)
    assert row.posterior_estimate is not None
    absolute = row.model_copy(update={"value_scale": "absolute"})
    for candidate, percent in ((row, True), (absolute, False)):
        text = render_readout_text(interpret_readout([candidate], None))
        line = next(line for line in text.splitlines() if " posterior: " in line)
        match = re.search(r"estimate=(-?\d[\d.e+-]*)(%?);", line)
        assert match is not None
        assert (match.group(2) == "%") is percent
        scale = 100 if percent else 1
        assert float(match.group(1)) == pytest.approx(row.posterior_estimate * scale, rel=1e-5)


@pytest.mark.parametrize("row_kind", ["breakout", "daily_lift"])
def test_prior_backed_breakout_and_daily_rows_render_posterior_chance_to_beat(row_kind):
    from datetime import date

    from increment.breakout.estimates import BreakoutEstimate, DailyLiftEstimate
    from increment.estimation.results import Estimate

    fields: dict[str, Any] = {
        "metric": "value",
        "group_id": "treatment",
        "method": "unadjusted",
        "method_role": "decision",
        "posterior_available": True,
        "posterior_model": "normal",
        "posterior_scale": "log",
        "posterior_estimate": 0.020201340026755776,
        "posterior_latent_mean": 0.02,
        "posterior_latent_sd": 0.05,
        "posterior_lb": -0.075,
        "posterior_ub": 0.124,
        "posterior_level": 0.95,
        "posterior_alpha": 0.05,
        "lift": Estimate(value=0.02, lb=-0.05, ub=0.09, level=0.95),
    }
    if row_kind == "breakout":
        row = BreakoutEstimate(**fields, dimension="country", dimension_value="US")
    else:
        row = DailyLiftEstimate(**fields, ds=date(2025, 1, 1))

    rendered = render_readout_text(interpret_readout([row], None))

    assert "value posterior: estimate=" in rendered
    assert "chance_to_beat=0.6554217416103242" in rendered


def test_favorable_chance_agrees_across_outputs():
    import re

    import numpy as np

    from increment import render, run
    from increment.estimators import Normal
    from increment.results import LiftEstimate
    from increment.tables import estimates_to_readout

    rng = np.random.default_rng(11)
    n = 1500
    arm = np.array(["control"] * n + ["treatment"] * n)
    treated = arm == "treatment"
    frame = pd.DataFrame(
        {
            "u": [f"u{i}" for i in range(2 * n)],
            "arm": arm,
            "latency": 200 * np.where(treated, 0.90, 1.0) + rng.normal(0, 20, 2 * n),
            "errors": 5 * np.where(treated, 1.15, 1.0) + rng.normal(0, 1, 2 * n),
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="u",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(name="latency", preferred_direction="decrease"),
            MetricSpec(name="errors", preferred_direction="decrease"),
        ],
        plan=AnalysisPlan(primary="latency", secondaries=["errors"]),
    )
    result = run(experiment, reader, prior=Normal(mu=0.0, sigma=0.5))
    readout = result.readout()
    rows = {row.metric: cast(LiftEstimate, row) for row in readout}
    favorable = {metric: row.chance_to_beat_favorable() for metric, row in rows.items()}

    # abs=0: the default absolute tolerance would accept 0.0 for a 5e-112 tail.
    errors = rows["errors"].prob_favorable()
    assert favorable["errors"] == pytest.approx(errors, rel=1e-9, abs=0.0)
    assert 0.0 < cast(float, favorable["errors"]) == pytest.approx(5.08e-112, rel=1e-2, abs=0.0)
    assert favorable["latency"] == pytest.approx(1.0)

    def posterior_lines(text: str) -> dict[str, float]:
        pattern = r"^(\w+) posterior: .*chance_to_beat_favorable=(\S+)$"
        return {metric: float(value) for metric, value in re.findall(pattern, text, re.M)}

    frame_rows = cast(pd.DataFrame, result.to_frame(backend="pandas"))
    outputs = (
        posterior_lines(str(readout)),
        posterior_lines(render(result, "full")),
        {row["metric"]: row["posterior_chance_to_beat"] for row in estimates_to_readout(readout)},
        dict(zip(frame_rows["metric"], frame_rows["posterior_prob_favorable"], strict=True)),
    )
    for output in outputs:
        assert output.keys() == favorable.keys()
        for metric, value in favorable.items():
            assert output[metric] == pytest.approx(value, rel=1e-9, abs=0.0)


def test_failed_declared_allocation_is_integrity_first_and_not_laundered():
    results = _run_mean(_mean_frame(n_control=900, n_treatment=100))
    interpretation = _interpret(results)
    assert {group.integrity_status for group in interpretation.groups} == {"failed"}


def test_not_rejected_integrity_is_described_as_no_detected_mismatch_not_proof():
    interpretation = _interpret(_run_mean(_mean_frame()))
    assert {group.integrity_status for group in interpretation.groups} == {"not_rejected"}


def test_missing_allocation_declaration_is_not_success():
    interpretation = _interpret(_run_mean(_mean_frame(), allocation=False))
    group = interpretation.groups[0]
    assert group.integrity_status == "not_checked_missing_declaration"
    assert group.integrity_code == "integrity.allocation_missing_or_nonconstant"
    text = render_readout_text(interpretation)
    assert "allocation=" in text and "allocation_scheme=" in text
    assert "Randomized" in text and "Encouragement" in text


def test_missing_allocation_scheme_names_only_the_missing_declaration():
    interpretation = _interpret(_run_mean(_mean_frame(), allocation_scheme=False))
    group = interpretation.groups[0]
    assert group.integrity_code == "integrity.allocation_scheme_missing"
    text = render_readout_text(interpretation)
    assert "allocation_scheme=" in text
    assert "allocation=" not in text
    assert "actually assigned" in text


def test_encouragement_missing_allocation_names_its_declaration():
    from increment.semantics.design import Encouragement, UptakeSpec

    frame = _mean_frame()
    frame["takeup"] = 0
    results = view_readout(
        *from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=Encouragement(
                control_group="control",
                uptake=UptakeSpec(fact="takeup"),
                allocation_scheme="independent",
            ),
            metrics=[MetricSpec(name="value", type="mean")],
        ),
        estimands=("itt",),
    )
    interpretation = _interpret(results)
    assert interpretation.groups[0].integrity_code == "integrity.allocation_missing_or_nonconstant"
    text = render_readout_text(interpretation)
    assert "allocation=" in text and "allocation_scheme=" in text
    assert "Encouragement" in text


def test_advisory_context_is_immutable_after_construction_and_restore():
    import pickle

    from increment.estimation.advisory import ReadoutAdvisory

    original = {"nested": {"values": [1, 2]}}
    advisory = ReadoutAdvisory(code="test.advisory", context=original, message="detail")
    original["nested"]["values"][0] = 99
    assert cast(Any, advisory.context)["nested"]["values"] == (1, 2)
    restored = (
        ReadoutAdvisory.model_validate_json(advisory.model_dump_json()),
        pickle.loads(pickle.dumps(advisory)),
    )
    for value in (advisory, *restored):
        with pytest.raises(TypeError):
            cast(Any, value.context)["nested"]["values"] = (7,)


def test_roster_completeness_is_distinct_from_view_partiality():
    from tests.test_analysis_moments import _legacy_fixed10_rows

    results = view_readout(
        *from_moments(
            _legacy_fixed10_rows(),
            metrics=[MetricSpec(name="revenue", type="mean")],
            control="control",
        )
    )
    source = next(iter(results.metadata.scope.by_source.values()))
    roster = next(item for item in source.rosters if item.analysis_population == "assigned")
    assert source.decision_complete_by_population["assigned"] is False
    assert roster.complete is False
    assert results[0].sampling_available is True
    interpretation = _interpret(results)
    group = interpretation.groups[0]
    assert group.partial is False
    assert group.decision_complete is False
    assert group.roster_complete is False
    assert group.roster_source == "observed_union"
    columns = readout_evidence_columns(interpretation, results[0])
    assert columns["decision_scope_complete"] is False
    assert columns["roster_complete"] is False
    text = render_readout_text(interpretation)
    assert "Population roster completeness: incomplete." in text
    assert text.count("incomplete") >= 2


def test_required_guardrail_failure_remains_visible_when_filtered_out():
    with pytest.warns(Warning):
        results = _run_mean(_mean_frame(constant_guard=True), guardrail=True)
    filtered = results.filter(lambda row: row.metric == "value")
    interpretation = _interpret(filtered)
    assert interpretation.partial
    assert any(
        cell.key.metric == "guard" for group in interpretation.groups for cell in group.hidden_cells
    )

    columns = readout_evidence_columns(interpretation, filtered[0])
    assert columns["integrity_status"] == "not_rejected"
    assert columns["multiplicity_status"] == filtered[0].multiplicity_status
    assert isinstance(columns["hidden_cells"], str)
    hidden_cells = json.loads(columns["hidden_cells"])
    hidden = next(item for item in hidden_cells if item["cell"]["metric"] == "guard")
    assert hidden["code"]
    assert hidden["context"]["reason"] == "zero_variance"
    assert hidden["available"] is False


def test_registered_cell_failure_renders_its_spec_explanation():
    from increment.estimation.readout_types import _CELL_FAILURE_REFUSALS

    rows = []
    for group in ("control", "treatment"):
        for i in range(30):
            rows.append(
                {
                    "unit": f"{group}-{i}",
                    "arm": group,
                    "value": float(i),
                    "guard": float(i) if group == "control" else None,
                }
            )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = view_readout(
            *from_frame(
                pd.DataFrame(rows),
                shape="summary",
                unit="unit",
                group="arm",
                control="control",
                metrics=[
                    MetricSpec(name="value", type="mean"),
                    MetricSpec(
                        name="guard", type="mean", preferred_direction="decrease", missing="skip"
                    ),
                ],
                plan=AnalysisPlan(
                    primary="value",
                    guardrails=[ExperimentMetric(metric="guard", margin=0.02)],
                ),
            )
        )
    interpretation = _interpret(results)
    guard = next(
        cell
        for group in interpretation.groups
        for cell in group.source_cells
        if cell.key.metric == "guard"
    )
    assert guard.failure_code in _CELL_FAILURE_REFUSALS
    expected = guard.failure_message
    assert expected is not None and not expected.startswith(guard.failure_code)
    assert "guard" in expected and "treatment" in expected
    assert "control" in expected and "'control'" not in expected
    source_id = next(iter(results.metadata.scope.by_source))
    columns = cast(
        Any,
        readout_evidence_columns(interpretation, guard.key, source_snapshot_id=source_id),
    )
    assert columns["failure_code"] == guard.failure_code
    failure_context = json.loads(cast(str, columns["failure_context"]))
    assert failure_context["metric"] == "guard"
    assert failure_context["group_id"] == "treatment"
    assert failure_context["observed_arms"] == ["control"]
    assert columns["failure_message"] == expected
    assert expected in render_readout_text(interpretation)
    # The unavailable guardrail's row lines must name it, not read as the primary's.
    for line in str(results).splitlines():
        if any(part in line for part in ("test alternative", "result identity", "interpretation:")):
            assert line.split(" ", 1)[0] in {"value", "guard"}, line
    assert any(
        line.startswith("guard test alternative: less") for line in str(results).splitlines()
    )


def test_failure_rendering_fills_metric_and_falls_back_without_naming_an_unknown_arm():
    from increment.estimation.readout_types import render_readout_failure

    # Randomized scope records the requested arm and the observed arms: render it.
    complete = {"group_id": "treatment", "observed_arms": ["control"]}
    rendered = render_readout_failure(
        "readout.cell.missing_arm", complete, identity={"metric": "revenue"}
    )
    assert rendered is not None
    assert "revenue" in rendered and "treatment" in rendered and "control" in rendered
    # Day-axis and compliance contexts do not say which arm lacks observations: fall back.
    for context in ({"observed_units": 0}, {"group_id": "treatment", "control_group": "control"}):
        assert (
            render_readout_failure("readout.cell.missing_arm", context, identity={"metric": "m"})
            is None
        )
    # Stored context wins over identity.
    stored = render_readout_failure(
        "readout.cell.missing_arm",
        {"metric": "stored", **complete},
        identity={"metric": "identity"},
    )
    assert stored is not None and "stored" in stored and "identity" not in stored


def test_compliance_date_missing_control_does_not_blame_the_treatment_arm():
    import datetime as dt

    from increment._day_axis import _missing_compliance_rows
    from increment.evidence import ComplianceArm, ComplianceSummary

    summary = ComplianceSummary(
        "s", "clicked", 7, True, None, None, (ComplianceArm("treatment", 20, 10),)
    )
    rows = _missing_compliance_rows(
        summary,
        dt.date(2024, 1, 3),
        arm_roster=("control", "treatment"),
        control_group="control",
        population="assigned",
        inference=None,
        reason="missing_arm",
    )
    (row,) = rows
    assert row.unavailable == "no_control_arm"
    (group,) = interpret_readout(rows, None).groups
    (cell,) = group.source_cells
    assert cell.failure_message is not None
    assert "requested arm treatment" not in cell.failure_message
    assert cell.failure_message.startswith("readout.cell.missing_arm")


def test_v1_readout_envelope_refuses_with_recompute_route():
    results = _run_mean(_mean_frame())
    payload = json.loads(results.model_dump_json())
    payload["schema_version"] = 1
    with pytest.raises(WireFormatError) as caught:
        ReadoutResults.model_validate_json(json.dumps(payload))
    assert caught.value.code == "readout.serialization.unsupported_version"
    assert "recompute" in str(caught.value.context["remedy"]).lower()


def test_unscoped_plain_list_reports_unknown_scope_and_integrity():
    results = _run_mean(_mean_frame(), control="holdout")
    interpretation = interpret_readout(list(results), None)
    assert interpretation.groups
    assert {group.integrity_status for group in interpretation.groups} == {"unknown"}
    assert all(group.control_group is None for group in interpretation.groups)
    text = render_readout_text(interpretation)
    assert "control identity unknown → treatment" in text


def test_small_cluster_advisory_survives_suppressed_warning_and_json_restore():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = _run_mean(_mean_frame(), cluster="cluster")
    restored = ReadoutResults.model_validate_json(results.model_dump_json())
    interpretation = _interpret(restored)
    advisories = [
        advisory
        for record in restored.metadata.cells
        for advisory in record.advisories
        if advisory.code == "estimation.engine.small_total_clusters"
    ]
    assert len(advisories) == 1
    assert advisories[0].context["n_clusters"] == 6
    assert restored.metadata == results.metadata
    assert "estimation.engine.small_total_clusters" in {
        advisory.code for group in interpretation.groups for advisory in group.advisories
    }
    from increment.tables import readout_table

    assert "estimation.engine.small_total_clusters" in readout_table(restored).gt().as_raw_html()


def test_ratio_denominator_precision_note_is_an_interpreted_advisory():
    rows = []
    for group in ("control", "treatment"):
        for i in range(20):
            rows.append(
                {
                    "unit": f"{group}-{i}",
                    "arm": group,
                    "revenue": float((i % 13) + 1),
                    "sessions": 0.1 if i % 2 else 20.0,
                }
            )
    results = view_readout(
        *from_frame(
            pd.DataFrame(rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[
                MetricSpec(name="rps", type="ratio", numerator="revenue", denominator="sessions")
            ],
            plan=AnalysisPlan(primary="rps"),
        )
    )
    text = render_readout_text(_interpret(results))
    assert "ratio_denominator_precision" in text
    assert results.metadata is not None
    codes = {advisory.code for record in results.metadata.cells for advisory in record.advisories}
    assert "estimation.engine.ratio_denominator_precision" in codes
    from increment.tables import readout_table

    assert (
        "estimation.engine.ratio_denominator_precision" in readout_table(results).gt().as_raw_html()
    )


def test_ratio_denominator_skew_advisory_survives_saving_with_warnings_suppressed():
    import numpy as np

    rng = np.random.default_rng(20261009)
    rows = [
        {
            "unit": f"{group}-{i}",
            "arm": group,
            "revenue": float(rng.normal(2.0, 1.0)),
            "sessions": float(rng.lognormal(0.0, 1.5)),
        }
        for group in ("control", "treatment")
        for i in range(100)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = view_readout(
            *from_frame(
                pd.DataFrame(rows),
                shape="summary",
                unit="unit",
                group="arm",
                control="control",
                metrics=[
                    MetricSpec(
                        name="rps", type="ratio", numerator="revenue", denominator="sessions"
                    )
                ],
                plan=AnalysisPlan(primary="rps"),
            )
        )
    restored = ReadoutResults.model_validate_json(results.model_dump_json())
    assert restored.metadata is not None
    codes = {advisory.code for record in restored.metadata.cells for advisory in record.advisories}
    assert "estimation.engine.ratio_denominator_skew" in codes
    column_codes = readout_evidence_columns(_interpret(restored), restored[0])
    assert "estimation.engine.ratio_denominator_skew" in json.dumps(column_codes, default=str)
    from increment.tables import readout_table

    assert "estimation.engine.ratio_denominator_skew" in readout_table(restored).gt().as_raw_html()


def test_evidence_columns_use_the_row_source_when_cell_keys_repeat():
    failed = _run_mean(_mean_frame(n_control=900, n_treatment=100))
    accepted = _run_mean(_mean_frame())
    joined = failed.concat(accepted)
    interpretation = _interpret(joined)
    failed_row = next(
        row for row in joined if row.source_snapshot_id == failed[0].source_snapshot_id
    )
    accepted_row = next(
        row for row in joined if row.source_snapshot_id == accepted[0].source_snapshot_id
    )
    assert CellKey.from_row(failed_row) == CellKey.from_row(accepted_row)
    assert readout_evidence_columns(interpretation, failed_row)["integrity_status"] == "failed"
    assert (
        readout_evidence_columns(interpretation, accepted_row)["integrity_status"] == "not_rejected"
    )


def test_filtered_available_cell_stays_available_and_sensitivity_cells_keep_advisories():
    from increment.estimation.engine import Method

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = _run_mean(
            _mean_frame(),
            guardrail=True,
            cluster="cluster",
            sensitivity_methods=(Method(name="sensitivity"),),
        )
    primary_only = results.filter(lambda row: row.metric == "value")
    columns = readout_evidence_columns(_interpret(primary_only), primary_only[0])
    assert columns["available_cell_count"] == 2
    assert json.loads(cast(str, columns["hidden_cells"]))[0]["available"] is True
    sensitivity_row = next(row for row in results if row.method_role == "sensitivity")
    sensitivity_columns = readout_evidence_columns(_interpret(results), sensitivity_row)
    assert sensitivity_columns["integrity_status"] == "not_rejected"
    assert any(
        item["code"] == "estimation.engine.small_total_clusters"
        for item in json.loads(cast(str, sensitivity_columns["advisories"]))
    )


def test_switchback_contrast_is_sampling_available_and_renders_its_effect():
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    rows = []
    for unit, order in (("u1", ("control", "treatment")), ("u2", ("treatment", "control"))):
        for cycle in range(2):
            for period, group in enumerate(order):
                for step in range(2):
                    rows.append(
                        {
                            "unit": unit,
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": group,
                            "value": float(cycle + period + step + (group == "treatment")),
                        }
                    )
    results = view_readout(
        *from_switchback_frame(
            pd.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"value": "mean"},
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=1, observation_steps=1),
            ),
            contrast_references={"value": UnitCycleTApproximation()},
        )
    )
    interpretation = _interpret(results)
    assert interpretation.groups[0].available_cells
    result = results[0]
    text = render_readout_text(interpretation)
    assert f"{result.estimate.value:.6g}" in text
    assert f"{result.null_abs:.6g}" in text
    decision = next(line for line in text.splitlines() if line.startswith("value:"))
    from increment.tables import contrast_results_to_readout

    expected_verdict = contrast_results_to_readout([result])[0]["stat_sig"]
    assert f"stat_sig={expected_verdict}" in decision
    assert result.relative_unavailable_reason is None
    assert result.relative_confidence_set is not None
    assert "relative unavailable" not in text
    from increment.estimation.contrast_results import PERCENT_LIFT_UNAVAILABLE, ContrastResult

    zero_control = ContrastResult.model_validate(
        result.model_dump()
        | {
            "mean_control": 0.0,
            "lift": None,
            "relative_confidence_set": None,
            "relative_unavailable_reason": "zero_denominator",
            "relative_error_code": PERCENT_LIFT_UNAVAILABLE,
            "relative_error_context": {
                "reason": "zero_denominator",
                "metric": result.metric,
                "arm": result.control_group,
            },
        }
    )
    assert "value relative unavailable: zero_denominator." in render_readout_text(
        interpret_readout([zero_control], None)
    )


def test_switchback_point_only_and_ratio_rows_read_the_scale_each_has():
    from tests.percent_lift_rows import point_only_row, ratio_row

    point = point_only_row()
    point_text = render_readout_text(interpret_readout([point], None))
    point_line = next(
        line
        for line in point_text.splitlines()
        if line.startswith(f"{point.metric} interpretation:")
    )
    shown = [float(v) for v in re.findall(r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)%", point_line)]
    assert point.lift is not None
    assert shown == pytest.approx([point.lift.value * 100], rel=1e-5)
    assert f"{point.metric} relative unavailable" not in point_text

    ratio = ratio_row()
    ratio_text = render_readout_text(interpret_readout([ratio], None))
    reason = ratio.relative_unavailable_reason
    assert f"{ratio.metric} relative unavailable: {reason}." in ratio_text
    assert ratio.estimate is not None
    assert f"{ratio.estimate.value:.6g}" in ratio_text


def test_decision_line_uses_interpreted_control_group():
    results = _run_mean(_mean_frame(), control="holdout")
    text = render_readout_text(interpret_readout(results, results.metadata))
    decision = next(line for line in text.splitlines() if " → " in line)

    assert "holdout → treatment" in decision


def test_encouragement_headlines_identify_itt_and_late():
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    rows = [
        {
            "unit": f"{group}-{unit}",
            "arm": group,
            "clicked": int(group == "treatment" and unit < 28),
            "value": float(unit % 10 + (2 if group == "treatment" and unit < 28 else 0)),
        }
        for group in ("control", "treatment")
        for unit in range(40)
    ]
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment affects outcome through uptake"
        ),
        one_sided=True,
        min_first_stage_z=0.001,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = view_readout(
            *from_frame(
                pd.DataFrame(rows),
                shape="summary",
                unit="unit",
                group="arm",
                design=design,
                metrics=[MetricSpec(name="value", type="mean")],
            ),
            estimands=("itt", "late"),
        )
    headlines = [line for line in str(results).splitlines() if line.startswith("value: ")]

    assert any("estimand=itt" in line for line in headlines)
    assert any("estimand=late" in line for line in headlines)
    assert len(set(headlines)) == len(headlines)


def test_breakout_headline_names_dimension_value():
    frame = _mean_frame()
    frame["country"] = ["US", "CA"] * (len(frame) // 2)
    rows = view_readout(
        *from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="value", type="mean")],
            breakouts=["country"],
        ),
        View(view="breakout", grain="total"),
    )
    headlines = [line for line in str(rows).splitlines() if " → " in line]

    assert any("country=US" in line for line in headlines)
    assert any("country=CA" in line for line in headlines)
    assert len(set(headlines)) == len(headlines)


def test_daily_value_readout_skips_decision_comparison_but_lift_keeps_it():
    import datetime as dt

    from increment.breakout.estimates import run_daily, run_daily_lift
    from increment.estimation.armstats import centered_row_from_raw_sums

    summary = []
    for group, mean in (("control", 5.0), ("treatment", 6.0)):
        n = 10
        sum_y = n * mean
        summary.append(
            centered_row_from_raw_sums(
                {
                    "ds": dt.date(2025, 1, 1),
                    "experiment_id": "daily",
                    "metric": "value",
                    "group_id": group,
                    "n": float(n),
                    "sum_y": sum_y,
                    "sum_y2": 4.0 * (n - 1) + sum_y**2 / n,
                    "sum_x": None,
                    "sum_x2": None,
                    "sum_xy": None,
                    "sum_den": None,
                    "sum_den2": None,
                    "sum_yden": None,
                }
            )
        )
    from increment.semantics.models import MeanMetric

    metric = MeanMetric(name="value", entity="user", fact="value")
    values = run_daily(summary, [metric])
    daily_lifts = run_daily_lift(summary, [metric], control_group="control")

    value_text = render_readout_text(interpret_readout(values, None))
    lift_text = render_readout_text(interpret_readout(daily_lifts, None))
    assert " → " not in value_text
    assert " → " in lift_text and "stat_sig=" in lift_text


def test_effect_carriers_and_winsor_geometry_render_without_reinversion():
    binary_rows = []
    for group in ("control", "treatment"):
        for i in range(40):
            binary_rows.append(
                {
                    "unit": f"{group}-{i}",
                    "arm": group,
                    "converted": int(group == "treatment" and i % 2 == 0),
                }
            )
    binary = view_readout(
        *from_frame(
            pd.DataFrame(binary_rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="converted", type="conversion")],
            plan=AnalysisPlan(primary="converted"),
        )
    )
    binary_row = binary[0]
    assert binary_row.lift is None and binary_row.binomial_set is not None
    binary_interpretation = _interpret(binary)
    assert binary_interpretation.groups[0].available_cells
    assert "binomial" in render_readout_text(binary_interpretation)

    winsorized = view_readout(
        *from_frame(
            _mean_frame(),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[
                MetricSpec(name="value", type="mean", winsorization={"upper_percentile": 0.75})
            ],
            plan=AnalysisPlan(primary="value"),
        )
    )
    winsor_text = render_readout_text(_interpret(winsorized))
    winsor_row = winsorized[0]
    assert winsor_row.confidence_set.qualification in winsor_text
    assert f"{winsor_row.confidence_set.relative.lower.value * 100:.6g}%" in winsor_text


def test_nonpositive_mean_keeps_sampling_available_additive_interval():
    rows = []
    for i in range(40):
        rows.extend(
            (
                {"unit": f"control-{i}", "arm": "control", "value": 10.0 + (i % 2)},
                {
                    "unit": f"treatment-{i}",
                    "arm": "treatment",
                    "value": -1.0 if i % 2 == 0 else 1.0,
                },
            )
        )
    results = view_readout(
        *from_frame(
            pd.DataFrame(rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="value", type="mean")],
            plan=AnalysisPlan(primary="value"),
        )
    )
    row = results[0]
    assert row.lift is None
    assert row.abs_diff is not None and row.abs_lb is not None and row.abs_ub is not None
    interpreted = _interpret(results)
    assert interpreted.groups[0].source_cells[0].sampling_available
    assert f"{row.abs_diff:.6g}" in render_readout_text(interpreted)
    from increment.tables import readout_table

    table_html = readout_table(results).gt().as_raw_html()
    assert "Additive effect" in table_html
    assert f"{row.abs_diff:.6g}" in table_html


def test_absolute_margin_renders_tested_additive_null():
    frame = _mean_frame()
    results = view_readout(
        *from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[
                MetricSpec(name="value", type="mean"),
                MetricSpec(name="guard", type="mean", preferred_direction="decrease"),
            ],
            plan=AnalysisPlan(
                primary="value", guardrails=[ExperimentMetric(metric="guard", margin_abs=0.5)]
            ),
        )
    )
    guard = next(row for row in results if row.metric == "guard")
    assert guard.null_abs is not None
    text = render_readout_text(_interpret(results))
    assert f"{guard.null_abs:.6g}" in text


def test_constant_sensitivity_guard_does_not_create_orphan_advisory_key():
    from increment.estimation.engine import Method

    frame = _mean_frame(constant_guard=True)
    experiment, resolver = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[
            MetricSpec(name="value", type="mean"),
            MetricSpec(name="guard", type="mean", preferred_direction="decrease"),
        ],
        plan=AnalysisPlan(
            primary="value", guardrails=[ExperimentMetric(metric="guard", margin=0.02)]
        ),
    )
    with pytest.warns(Warning):
        results = view_readout(
            experiment,
            resolver,
            decision_method=Method(name="decision"),
            sensitivity_methods=(Method(name="sensitivity"),),
        )
    assert results


def test_finalized_registered_bernoulli_does_not_get_open_ended_approximation_advisory():
    from tests.test_sequential_public_sources import _analysis, _frame, _plan

    metric = MetricSpec(name="outcome", type="conversion")
    plan = _plan([metric], "bernoulli")
    experiment, resolver = _analysis(_frame([0] * 40, [1, 0] * 20), [metric], plan)
    capture_sequential(experiment, resolver, finalized=True)
    results = view_readout(experiment, resolver)
    row = results[0]
    assert row.lift is None
    assert row.sequential_result is not None
    bounds = row.sequential_result.bounds
    assert bounds.lower is not None
    advisories = [advisory for record in results.metadata.cells for advisory in record.advisories]
    assert "estimation.engine.open_ended_sequential" not in {item.code for item in advisories}
    assert f"{bounds.lower:.6g}" in render_readout_text(_interpret(results))


def test_encouragement_late_advisory_survives_suppressed_warning_and_json_restore():
    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    rows = []
    for group in ("control", "treatment"):
        for cluster in range(3):
            for unit in range(10):
                rows.append(
                    {
                        "unit": f"{group}-{cluster}-{unit}",
                        "arm": group,
                        "cluster": f"{group}-{cluster}",
                        "clicked": int(group == "treatment" and unit < 7),
                        "value": float(unit + (group == "treatment")),
                    }
                )
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment affects outcome through uptake"
        ),
        one_sided=True,
        min_first_stage_z=0.001,
    )
    experiment, resolver = from_frame(
        pd.DataFrame(rows),
        shape="summary",
        unit="unit",
        group="arm",
        design=design,
        metrics=[MetricSpec(name="value", type="mean")],
        plan=AnalysisPlan(primary="value"),
        cluster="cluster",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = view_readout(experiment, resolver, estimands=("late",))
    restored = ReadoutResults.model_validate_json(results.model_dump_json())
    late_records = [record for record in restored.metadata.cells if record.cell.estimand == "late"]
    assert late_records
    assert any(
        item.code == "estimation.engine.small_total_clusters"
        for record in late_records
        for item in record.advisories
    )


def test_posterior_unavailability_reason_is_separate_from_sampling_availability():
    from increment.estimation.inference import Normal

    rows = [
        {
            "unit": f"{group}-{i}",
            "arm": group,
            "converted": int(group == "treatment" and i % 2 == 0),
        }
        for group in ("control", "treatment")
        for i in range(40)
    ]
    results = view_readout(
        *from_frame(
            pd.DataFrame(rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="converted", type="conversion")],
            plan=AnalysisPlan(primary="converted"),
        ),
        prior=Normal(mu=0, sigma=1),
    )
    from increment.tables import readout_table

    table_html = readout_table(results).gt().as_raw_html()
    reason_code = getattr(results[0], "posterior_reason_code", None)
    assert reason_code is not None and reason_code in table_html
    interpretation = _interpret(results)
    cell = interpretation.groups[0].source_cells[0]
    assert cell.sampling_available is True
    assert cell.posterior_available is False
    assert cell.posterior_reason_code is not None


def test_unscoped_rows_keep_row_level_failure_and_posterior_facts():
    rows = list(_run_mean(_mean_frame()))
    success_columns = readout_evidence_columns(interpret_readout(rows, None), rows[0])
    assert success_columns["integrity_status"] == "unknown"
    assert success_columns["sampling_available"] is True
    assert success_columns["point_available"] is True

    failed = rows[0].model_copy(
        update={
            "lift": None,
            "failure_code": "evidence.p_value.unavailable",
            "failure_context": {"reason": "missing_sampling_statistic"},
            "posterior_available": False,
            "posterior_reason_code": "estimation.results.lift.posterior_unavailable",
            "posterior_reason_context": {"reason": "no posterior"},
        }
    )
    interpretation = interpret_readout([failed], None)
    columns = readout_evidence_columns(interpretation, failed)
    assert columns["sampling_available"] is False
    assert columns["point_available"] is False
    assert columns["failure_code"] == "evidence.p_value.unavailable"
    assert json.loads(cast(str, columns["failure_context"])) == {
        "reason": "missing_sampling_statistic"
    }
    assert columns["posterior_available"] is False
    assert columns["posterior_reason_code"] == "estimation.results.lift.posterior_unavailable"
    text = render_readout_text(interpretation)
    assert "evidence.p_value.unavailable" in text
    assert "estimation.results.lift.posterior_unavailable" in text


def test_sequential_text_labels_ratio_geometry_for_finite_unbounded_and_disconnected_sets():
    from tests.estimation.test_asymptotic_mean import _evaluate

    finite = _evaluate([1, 2, 3] * 40, [8, 10, 12] * 40)[0]
    unbounded = _evaluate([1, 2, 3] * 40, [8, 10, 12] * 40, alternative="greater")[0]
    disconnected = _evaluate([-1, 1] * 40, [10, 12] * 40)[0]
    finite_bounds = finite.require_asymptotic_sequential_result().bounds
    unbounded_bounds = unbounded.require_asymptotic_sequential_result().bounds
    disconnected_bounds = disconnected.require_asymptotic_sequential_result().bounds
    assert finite_bounds.lower is not None and finite_bounds.upper is not None
    assert unbounded_bounds.upper is None
    assert disconnected_bounds.status == "disconnected"
    decreasing = _evaluate([8, 10, 12] * 40, [1, 2, 3] * 40)[0]
    decreasing_bounds = decreasing.require_asymptotic_sequential_result().bounds
    assert decreasing_bounds.upper is not None and decreasing_bounds.upper < 1.0
    text = render_readout_text(interpret_readout([finite, unbounded, disconnected], None))
    assert text.count("sequential ratio confidence set") == 3
    assert "disconnected" in text
    assert ", ∞)" in text
    assert "effect direction supported (decrease)" in render_readout_text(
        interpret_readout([decreasing], None)
    )


@pytest.mark.parametrize("alternative", ["less", "two-sided"])
def test_negative_control_ratio_interpretation_follows_the_metric_direction(alternative):
    from tests.estimation.test_asymptotic_joint import _evaluate_ratio

    control = [(-10, 1), (-9, 1), (-11, 1)] * 40
    treatment = [(-12, 1), (-11, 1), (-13, 1)] * 40
    row = _evaluate_ratio(control, treatment, alternative=alternative)
    assert row.stat_sig() is True
    assert row.metric_rejection_side() == "less"
    text = render_readout_text(interpret_readout([row], None))
    assert "effect direction supported (decrease)" in text
    assert "increase" not in text


@pytest.mark.parametrize(
    ("treatment", "null_lift", "direction"),
    [
        ([(-8, 1), (-7, 1), (-9, 1)] * 40, Fraction(-1, 10), "increase"),
        ([(-12, 1), (-11, 1), (-13, 1)] * 40, Fraction(1, 10), "decrease"),
    ],
    ids=["metric-increase-negative-margin", "metric-decrease-positive-margin"],
)
def test_negative_control_nonzero_null_reads_the_metric_direction(treatment, null_lift, direction):
    from tests.estimation.test_asymptotic_joint import _evaluate_ratio

    control = [(-10, 1), (-9, 1), (-11, 1)] * 40
    row = _evaluate_ratio(control, treatment, null_lift=null_lift)
    assert row.stat_sig() is True
    text = render_readout_text(interpret_readout([row], None))
    assert f"effect direction supported ({direction})" in text


@pytest.mark.parametrize(
    ("alternative", "open_end"),
    [("less", "(−∞, "), ("greater", ", ∞)")],
    ids=["open-below", "open-above"],
)
def test_one_sided_sets_write_their_infinite_endpoint_open(alternative, open_end):
    from tests.estimation.test_asymptotic_mean import _evaluate

    row = _evaluate([1, 2, 3] * 40, [8, 10, 12] * 40, alternative=alternative)[0]
    text = render_readout_text(interpret_readout([row], None))
    # The decision interval, the relative set and the ratio set each reach infinity.
    assert text.count(open_end) >= 3
    assert text.count("∞") == text.count("(−∞, ") + text.count(", ∞)")


def test_relative_effects_and_their_sets_read_in_percent():
    results = _run_mean(_mean_frame(), guardrail=True)
    text = render_readout_text(_interpret(results))
    for row in results:
        line = next(line for line in text.splitlines() if line.startswith(f"{row.metric} ("))
        shown = [float(value) for value in re.findall(r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)%", line)]
        expected = [row.lift.value, row.lift.lb, row.lift.ub, 1 - row.lift.alpha]
        assert shown == pytest.approx([value * 100 for value in expected], rel=1e-5, abs=1e-9)
        null = next(line for line in text.splitlines() if line.startswith(f"{row.metric} test"))
        assert null.endswith(f"{row.null_lift * 100:.6g}%.")


def test_tiny_alpha_reports_its_confidence_without_rounding_to_one_hundred():
    # alpha=0.0001 is 99.99% confidence; one-decimal rounding reads it as 100.0%.
    from increment import render, run

    results = _run_mean(
        _mean_frame(n_control=400, n_treatment=400, treatment_shift=2.0), alpha=0.0001
    )
    text = render_readout_text(_interpret(results))
    primary = next(line for line in text.splitlines() if line.startswith("value (primary"))
    assert primary.endswith("at 99.99% confidence.")
    assert "excludes zero at 99.99% confidence" in text
    assert "100%" not in text and "100.0%" not in text

    experiment, resolver = from_frame(
        _mean_frame(n_control=400, n_treatment=400, treatment_shift=2.0),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="value", type="mean")],
        plan=AnalysisPlan(primary="value", alpha=0.0001),
    )
    brief = render(run(experiment, resolver), "brief")
    (line,) = [line for line in brief.splitlines() if line.startswith("value /")]
    assert line.count("99.99% confidence") == 2
    assert "100% confidence" not in line and "100.0%" not in line


def test_alpha_below_double_precision_keeps_a_visible_positive_budget():
    results = _run_mean(
        _mean_frame(n_control=400, n_treatment=400, treatment_shift=2.0), alpha=1e-17
    )
    text = render_readout_text(_interpret(results))
    primary = next(line for line in text.splitlines() if line.startswith("value (primary"))
    assert primary.endswith("at 100% (α=1e-17) confidence.")


def test_sub_double_precision_sequential_budget_labels_exactly_in_brief_and_full():
    # 1e-400 underflows binary64; the sequential budget must reach the labels unrounded.
    from fractions import Fraction

    from increment import render, run
    from increment.estimators import SequentialCell
    from tests.test_asymptotic_public_sources import _analysis, _frame, _plan

    metric = MetricSpec(name="outcome", type="mean")
    cells = (SequentialCell(metric="outcome", group_id="treatment", alpha=Fraction(1, 10**400)),)
    plan = _plan([metric], cells=cells)
    # Bounded set (mean^2 > k * var at this budget), so the full effect line carries a label.
    experiment, resolver = _analysis(_frame([100, 101] * 30, [108, 110] * 30), [metric], plan)
    capture_sequential(experiment, resolver, finalized=True)
    result = run(experiment, resolver)
    brief = render(result, "brief")
    (line,) = [line for line in brief.splitlines() if line.startswith("outcome /")]
    assert "100% (α=1e-400) confidence" in line
    assert "100% confidence" not in line
    full = render(result, "full")
    (effect,) = [line for line in full.splitlines() if line.startswith("outcome (primary")]
    assert effect.endswith("at 100% (α=1e-400) confidence.")


def test_finite_scientific_relative_effect_renders_without_overflowing_to_inf():
    # Means 1.45e-154 and 2.9e153: the relative lift is about 2e307, i.e. 2e309 percent.
    rows = []
    for group, base in (("control", 1e-154), ("treatment", 2e153)):
        for i in range(10):
            rows.append({"unit": f"{group}-{i}", "arm": group, "value": base * (1 + i / 10)})
    results = _run_mean(pd.DataFrame(rows))
    text = render_readout_text(_interpret(results))
    primary = next(line for line in text.splitlines() if line.startswith("value (primary"))
    assert "inf" not in primary
    assert "2e+309%" in primary


def test_ordinary_alpha_still_reads_as_ninety_five_percent_confidence():
    results = _run_mean(_mean_frame(n_control=400, n_treatment=400, treatment_shift=2.0))
    text = render_readout_text(_interpret(results))
    primary = next(line for line in text.splitlines() if line.startswith("value (primary"))
    assert primary.endswith("at 95% confidence.")


def test_point_only_lift_does_not_render_an_interval():

    from increment.estimation.results import Estimate, LiftEstimate

    row = LiftEstimate(
        metric="point_only",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        value_scale="relative",
        lift=Estimate(value=0.2),
    )
    projection = project_effect(row)
    assert projection.point == 0.2
    assert projection.lower is None and projection.upper is None
    assert not projection.intervals

    text = render_readout_text(interpret_readout([row], None))
    decision = next(line for line in text.splitlines() if " → " in line)

    assert "effect=" in decision
    assert "∞" not in decision


def test_point_backed_disconnected_lift_renders_only_its_components():
    from increment.estimation.inference import _joint_additive_bounds
    from increment.estimation.results import (
        JointContrastReference,
        LiftEstimate,
        relative_confidence_set,
    )

    region = relative_confidence_set(
        JointContrastReference(a=1, c=1, var_a=0.01, var_c=1, cov_ac=0)
    )
    assert region.geometry == "disconnected"
    lower, upper = _joint_additive_bounds(1.0, 0.1, region.alpha, "two-sided", None)
    row = LiftEstimate(
        metric="disconnected",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        scale="linear",
        reference_kind="normal",
        lift=region.estimate(),
        relative_confidence_set=region,
        abs_diff=1.0,
        abs_se=0.1,
        abs_lb=lower,
        abs_ub=upper,
        abs_reference_kind="normal",
    )
    assert row.lift is not None

    text = render_readout_text(interpret_readout([row], None))
    decision = next(line for line in text.splitlines() if " → " in line)

    assert " ∪ " in text
    assert "(−∞, ∞)" not in decision
    for interval in region.intervals:
        for endpoint in interval:
            if endpoint is not None:
                assert f"{endpoint * 100:.6g}%" in text


def test_missing_additive_interval_is_not_reported_as_an_unbounded_set():
    rows = [
        {
            "unit": f"{group}-{i}",
            "arm": group,
            "converted": int(group == "treatment"),
        }
        for group in ("control", "treatment")
        for i in range(40)
    ]
    result = view_readout(
        *from_frame(
            pd.DataFrame(rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="converted", type="conversion")],
            plan=AnalysisPlan(primary="converted"),
        )
    )[0]
    from increment.estimation.results import LiftEstimate

    assert isinstance(result, LiftEstimate)
    # Constant arms carry no Wald standard error: a row saved before exact rows cut a score
    # interval holds no additive interval.
    result = LiftEstimate.model_validate(
        {
            **result.model_dump(),
            "abs_lb": None,
            "abs_ub": None,
            "abs_alpha": None,
            "abs_reference_kind": None,
        }
    )
    assert result.abs_diff == 1.0 and result.abs_se is None
    text = render_readout_text(interpret_readout([result], None))
    assert "additive interval unavailable" in text
    assert "additive effect: 1" in text
    assert "(−∞, ∞)" not in text


def test_signed_support_rank_set_uses_correct_unbounded_endpoint_direction():
    from increment.estimation.results import estimate_winsor_lift
    from increment.winsor import RawArm, WinsorInferenceSpec, WinsorRawState, WinsorSupport

    raw = WinsorRawState(
        metric="revenue",
        study_id="signed",
        population="assigned",
        missingness="error",
        quantile=0.75,
        inference=WinsorInferenceSpec(method="joint-rank-projection-v1"),
        support=WinsorSupport(lower=-10, provenance="external signed support"),
        arms=(
            RawArm(group_id="control", values=(-2, -1, 0, 1)),
            RawArm(group_id="treatment", values=(-1, 0, 1, 2)),
        ),
    )
    result = estimate_winsor_lift(raw, "control", "treatment", alpha=0.0001)
    assert result.confidence_set is not None
    assert result.confidence_set.additive.lower.status == "unbounded"
    text = render_readout_text(interpret_readout([result], None))
    assert "additive confidence interval: (−∞, ∞)" in text
    assert "additive interval unavailable" not in text
    from increment.breakout.estimates import LiftEstimates
    from increment.tables import readout_table

    html = readout_table(LiftEstimates([result])).gt().as_raw_html()
    assert "(−∞, ∞)" in html
    assert "interval unavailable" not in html


def test_absolute_scale_null_is_not_labeled_as_relative_lift():
    row = list(_run_mean(_mean_frame()))[0].model_copy(
        update={
            "value_scale": "absolute",
            "null_abs": None,
            "null_lift": 0.0,
            "alternative": "greater",
        }
    )
    text = render_readout_text(interpret_readout([row], None))
    assert "null (absolute units): 0" in text
    assert "null (relative lift):" not in text


def test_readout_leads_with_arm_counts_means_and_relative_decision():
    results = _run_mean(_mean_frame())
    text = render_readout_text(interpret_readout(results, results.metadata))
    lines = text.splitlines()
    decision = next(line for line in lines if "control → treatment" in line)

    assert "n control=100" in decision and "n treatment=100" in decision
    assert "mean control=4.95" in decision and "mean treatment=5.15" in decision
    assert "stat_sig=" in decision
    assert lines.index(decision) < lines.index(
        next(line for line in lines if line.startswith("Integrity:"))
    )


def _methods_by_population_run(tmp_path):
    """One metric and arm under two methods, read for its assigned and triggered populations."""
    import datetime as dt

    import ibis

    from increment import from_definitions, run
    from increment.artifacts import SourceSnapshotEvidence
    from tests.test_analysis_trigger import _defs_yaml, _events, _with_preassignment_region

    definitions = tmp_path / "methods-by-population.yaml"
    definitions.write_text(
        _defs_yaml()
        .replace(
            "      - name: saw_surface\n        column: null",
            "      - name: saw_surface\n        column: null\n    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}",
        )
        .replace(
            "    plan:\n      secondaries: [revenue]",
            "    plan:\n      primary:\n        metric: revenue\n"
            "        decision_method: {name: unadjusted}\n"
            "        sensitivity_methods:\n"
            "          - {name: region_adjusted, variance_reduction: cuped_multicovariate, "
            "covariates: [{name: region, kind: categorical, property: region, source: events}]}",
        )
    )
    connection = ibis.duckdb.connect()
    connection.create_table(
        "events", obj=_with_preassignment_region(_events(n_per_arm=100, trigger_rate=0.5))
    )
    cutoff = dt.datetime(2024, 1, 16, tzinfo=dt.UTC)
    experiment, reader = from_definitions(
        definitions,
        connection,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=cutoff, complete_through_by_feed={"events": cutoff}
        ),
    )
    views = (
        View(view="run", grain="total"),
        View(view="run", grain="total", population="triggered"),
    )
    try:
        with reader:
            return run(experiment.with_views(views[1]), reader), views
    finally:
        connection.disconnect()


@pytest.mark.integration
def test_cell_labels_stay_distinct_across_methods_and_populations(tmp_path):
    from increment import Encouragement, ExclusionRestriction, UptakeSpec, run
    from tests.analysis_factory import lift_rows

    result, views = _methods_by_population_run(tmp_path)
    lines = repr(result).splitlines()
    rows = [row for view in views for row in lift_rows(result.readout(view))]
    assert len(rows) == len(result.cells) == 4
    labels = set()
    for row in rows:
        (line,) = (
            line
            for line in lines
            if f"method={row.method}" in line and f"population={row.analysis_population}" in line
        )
        labels.add(line.split(": ", 1)[0])
        assert f"{row.require_lift().value * 100:.6g}%" in line
    assert len(labels) == 4

    experiment, reader = from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i}" for i in range(8)],
                "arm": ["control"] * 4 + ["treatment"] * 4,
                "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "clicked": [0, 0, 0, 0, 0, 1, 1, 1],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(justification="Test-only encouragement"),
            one_sided=True,
        ),
        uptake="clicked",
        metrics={"value": "mean"},
        plan=AnalysisPlan(primary="value"),
    )
    with reader:
        encouragement = run(experiment, reader)
    estimands = [cell.identity.key.estimand for cell in encouragement.cells]
    labels = [
        line.split(": ", 1)[0] for line in repr(encouragement).splitlines() if "estimand=" in line
    ]
    assert {"itt", "late"} <= set(estimands)
    assert len(set(labels)) == len(labels) == len(estimands)
    for estimand in set(estimands):
        assert sum(f"estimand={estimand}" in label for label in labels) == estimands.count(estimand)


def test_plain_run_labels_omit_constant_coordinates():
    from tests.test_public_run import _two_metric_run

    text = repr(_two_metric_run())
    for coordinate in ("method=", "population=", "estimand="):
        assert coordinate not in text


def test_brief_render_formats_numbers_and_omits_empty_reasons():
    import re

    from increment import render
    from tests.test_analysis_daily import _daily_revenue_run
    from tests.test_public_run import _two_metric_run

    brief = render(_two_metric_run(), "brief")
    assert re.search(r"\d{10,}", brief) is None
    assert "reason={}" not in brief
    assert not any(line.startswith("Warning:") for line in brief.splitlines())

    result, _views = _daily_revenue_run(values=False)
    lines = render(result, "brief").splitlines()
    marked = {line for line in lines if line.startswith("Warning: ")}
    roster = {line for line in lines if "roster incomplete" in line}
    assert roster and roster <= marked
    disclosure = re.compile(r"Warning: [a-z0-9_]+(\.[a-z0-9_:]+)+( \(.*\))?")
    assert all(disclosure.fullmatch(line) for line in marked - roster)


@pytest.mark.integration
def test_unavailable_reasons_stay_identifiable_across_methods_and_populations(tmp_path):
    from increment import render
    from increment.estimation.readout_types import CellFailure, SamplingInference
    from increment.result_envelope import AnalysisEnvelope, ResultCell, result_rows

    result, _views = _methods_by_population_run(tmp_path)
    # The estimator keeps a constant triggered covariate by dropping it, so record the
    # zero-variance refusal on the triggered adjusted cell.
    code, context = "estimation.cuped.covariate_zero_variance", {"weighted_var_x": 0.0}
    (failed,) = (
        cell
        for cell in result.cells
        if cell.identity.key.method != "unadjusted"
        and cell.identity.key.analysis_population == "triggered"
    )
    key = failed.identity.key
    metadata = result.run.metadata.model_copy(
        update={
            "cells": tuple(
                record.model_copy(
                    update={
                        "failure": CellFailure(
                            hypothesis=key.hypothesis(), code=code, context=context
                        ),
                        "sampling": SamplingInference(
                            available=False, reason_code=code, reason_context=context
                        ),
                    }
                )
                if record.cell == key and record.source_snapshot_id == failed.source_snapshot_id
                else record
                for record in result.run.metadata.cells
            )
        }
    )
    cells = tuple(
        ResultCell.from_row(
            row.model_copy(
                update={
                    "lift": None,
                    "sampling_available": False,
                    "failure_code": code,
                    "failure_context": context,
                }
            )
            if cell is failed
            else row,
            metadata,
        )
        for cell, row in zip(result.cells, result_rows(result.cells, result.live_rows), strict=True)
    )

    lines = render(AnalysisEnvelope(cells, metadata), "brief").splitlines()[: len(cells)]
    assert len({line.split(": ", 1)[0] for line in lines}) == len(cells) == 4
    (failed_line,) = (line for line in lines if code in line)
    assert "method=region_adjusted" in failed_line
    assert "population=triggered" in failed_line
    for cell, line in zip(cells, lines, strict=True):
        if cell.summary is not None and cell.summary.point is not None:
            assert f"{cell.summary.point * 100:.6g}%" in line
    assert sum(cell.summary is not None for cell in cells) == 3

    readout = render_readout_text(interpret_readout(result_rows(cells), metadata))
    (unavailable,) = (line for line in readout.splitlines() if line.startswith("Unavailable "))
    assert code in unavailable
    assert "method=region_adjusted" in unavailable


_PERCENT_BOUNDED_ROWS = {
    "a": [("CT", (10, 12)), ("TC", (13, 9))],
    "b": [("CT", (8, 11)), ("TC", (9, 10))],
}
_PERCENT_POINT_ONLY_ROWS = {
    "a": [("CT", (11, 15)), ("TC", (12, 10))],
    "b": [("CT", (9, 10)), ("TC", (14, 8))],
}


def _percent_contrast_row(rows, *, null_abs=0.0, alternative="two-sided"):
    from increment.estimation.contrast import estimate_contrast
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.semantics.assignment import IndependentBernoulliOrder
    from increment.semantics.unit_cycle import UnitCycleTApproximation
    from tests.test_frame_switchback import _reduce_rows

    procedure = ContrastDecisionProcedure(
        metric="y",
        reference=UnitCycleTApproximation(),
        role="primary",
        alternative=alternative,
        null_abs=null_abs,
        alpha=0.05,
    )
    stats = _reduce_rows(IndependentBernoulliOrder(probability_ct=0.5), rows)
    return estimate_contrast(stats, procedure).results[0]


def test_bounded_percent_lift_states_its_interval():
    from increment._interpretation import render_effect_interpretation

    row = _percent_contrast_row(_PERCENT_BOUNDED_ROWS)
    assert row.lift.lb is not None and row.lift.ub is not None
    text = render_effect_interpretation(row)
    assert text is not None
    assert f"Percent lift {row.lift.value:.1%}" in text
    assert f"{row.lift.lb:.1%} to {row.lift.ub:.1%}" in text


def test_point_only_percent_lift_says_no_interval_is_retained():
    from increment._interpretation import render_effect_interpretation

    row = _percent_contrast_row(_PERCENT_POINT_ONLY_ROWS)
    assert row.lift.lb is None and row.lift.ub is None
    text = render_effect_interpretation(row)
    assert text is not None
    assert f"Percent lift {row.lift.value:.1%}; no interval retained." in text


def test_percent_lift_does_not_replace_the_additive_null():
    from increment._interpretation import render_effect_interpretation

    row = _percent_contrast_row(_PERCENT_BOUNDED_ROWS, null_abs=0.5)
    assert row.lift is not None
    text = render_effect_interpretation(row)
    assert text is not None
    assert f"Percent lift {row.lift.value:.1%}" in text
    assert f"Additive null {0.5:.6g} is tested on the additive scale." in text


@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_point_only_percent_keeps_the_additive_coverage_alpha(alternative):
    from increment.tables import estimates_to_readout

    row = _percent_contrast_row(_PERCENT_POINT_ONLY_ROWS, alternative=alternative)
    (readout,) = estimates_to_readout([row])
    assert readout["coverage_alpha"] == row.estimate.alpha


def test_point_only_percent_brief_label_uses_the_additive_confidence():
    from increment._interpretation import render_brief_qualification

    row = _percent_contrast_row(_PERCENT_POINT_ONLY_ROWS)
    assert row.lift.alpha is None
    assert row.estimate.alpha == 0.05
    text = render_brief_qualification(row)
    assert text is not None
    assert "95% confidence" in text


def _two_day_panel_views_run():
    import datetime as dt

    from increment import run

    # Each unit appears on both days, so cumulative values sum the two days per unit.
    day_one = dt.date(2026, 2, 1)
    day_two = dt.date(2026, 2, 2)
    arms = {
        day_one: {"control": [3, 4, 5], "treatment": [6, 8, 10]},
        day_two: {"control": [3, 4, 5], "treatment": [1.5, 2, 2.5]},
    }
    rows = [
        {
            "user_id": f"{arm[0]}{i}",
            "variant": arm,
            "day": day,
            "exposed": day_one,
            "revenue": float(value),
        }
        for day, by_arm in arms.items()
        for arm, values in by_arm.items()
        for i, value in enumerate(values)
    ]
    exp, reader = from_frame(
        pd.DataFrame(rows),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="revenue")],
        plan=AnalysisPlan(primary="revenue"),
    )
    return exp, reader, run


def test_daily_and_as_of_effects_on_one_date_name_their_views():
    from increment import render
    from increment.result_envelope import AnalysisEnvelope

    exp, reader, run = _two_day_panel_views_run()
    with reader:
        result = run(
            exp.with_views(View.daily(), View(view="asof", grain="asof")),
            reader,
        )
    restored = AnalysisEnvelope.from_payload(json.loads(json.dumps(result.envelope.to_payload())))

    for audience_text in (render(result, "brief"), render(restored, "brief")):
        day_two = [
            line
            for line in audience_text.splitlines()
            if "date=2026-02-02" in line and "effect=" in line
        ]
        # Daily: treatment mean 2 against control mean 4 is -50%.
        (daily,) = [line for line in day_two if "effect=-50%" in line]
        # As-of: per-unit sums over both days give 10 against 8, which is +25%.
        (as_of,) = [line for line in day_two if "effect=25%" in line]
        assert "view=daily" in daily
        assert "view=as-of" in as_of


def test_single_view_brief_omits_view_qualifiers():
    from increment import render

    exp, reader, run = _two_day_panel_views_run()
    with reader:
        result = run(exp.with_views(View.daily()), reader)

    assert "view=" not in render(result, "brief")
