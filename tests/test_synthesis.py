"""An experimenter can synthesize and replay comparable terminal runs."""

from __future__ import annotations

import json
from typing import cast

import polars as pl
import pytest

from increment.result_envelope import AnalysisEnvelope
from tests.parity_harness.matrix import REPLICATION_INGRESSES
from tests.test_replication_evidence import _member, _roster, _terminal


def test_three_native_runs_keep_losses_and_omission_points_on_replay():
    from increment.synthesis import Replication, SynthesisResult, synthesize

    roster, records = _native_inputs((1.0, 0.0, -2.0))
    result = synthesize(roster, records)
    assert result.k_declared == result.k_estimable == 3
    assert result.mean.point == pytest.approx(-1 / 3)
    assert result.heterogeneity.q == pytest.approx(5.6)
    assert [item.weight for item in result.studies] == pytest.approx([1 / 3] * 3)
    assert [item.omission_point for item in result.studies] == pytest.approx([-1, -0.5, 0.5])
    assert result.mean.lower is None and result.mean.upper is None
    assert result.mean.interval_reason is not None
    assert result.mean.interval_reason.code == "synthesis.interval_not_qualified"
    assert result.prediction.lower is None and result.prediction.upper is None
    assert result.prediction.interval_reason is not None
    assert result.prediction.interval_reason.code == "synthesis.interval_not_qualified"
    replay = tuple(Replication.from_json(record.to_json()) for record in records[::-1])
    assert synthesize(roster, replay) == result == SynthesisResult.from_json(result.to_json())


@pytest.mark.parametrize(
    "blocker", ["incomplete-population", "failed-assignment", "missing-record"]
)
def test_saved_descriptive_synthesis_refuses_point_from_blocked_roster(blocker):
    from increment.errors import WireFormatError
    from increment.synthesis import Replication, SynthesisResult, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    records = tuple(capture(m, _terminal(m.experiment_id), scale="difference") for m in (a, b))
    result = synthesize(_roster(a, b), records)
    assert result.mean.point is not None and result.mean.lower is None
    assert SynthesisResult.from_json(result.to_json()) == result
    payload = json.loads(result.to_json())
    if blocker == "incomplete-population":
        payload["records"][1]["n_treat"] = 2
    elif blocker == "failed-assignment":
        failed = capture(b, _terminal(b.experiment_id, n_control=198), scale="difference")
        payload["records"][1] = json.loads(failed.to_json())
    else:
        missing = Replication.missing(b, scale="difference", reason="report.not_archived")
        payload["records"][1] = json.loads(missing.to_json())
        payload["k_estimable"] = 1
    with pytest.raises(WireFormatError) as error:
        SynthesisResult.from_json(json.dumps(payload))
    assert error.value.code == "synthesis.invalid_wire"


def test_missing_member_blocks_aggregate_without_dropping_its_reason():
    from increment.synthesis import Replication, SynthesisResult, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    observed = capture(a, _terminal(a.experiment_id), scale="difference")
    missing = Replication.missing(b, scale="difference", reason="report.not_archived")
    result = synthesize(_roster(a, b), (missing, observed))
    assert result.k_declared == 2 and result.k_estimable == 1
    assert result.mean.point is None
    assert result.records[1].reason == missing.reason
    assert result.mean.interval_reason is not None
    assert result.mean.interval_reason.context["experiment_ids"] == (b.experiment_id,)
    assert SynthesisResult.from_json(result.to_json()) == result


@pytest.mark.parametrize(
    ("section", "field"),
    [("mean", "display_point"), ("heterogeneity", "q"), ("studies", "omission_point")],
)
def test_saved_blocked_synthesis_rejects_aggregate_numbers_on_the_display(section, field):
    from increment.errors import WireFormatError
    from increment.synthesis import Replication, SynthesisResult, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    observed = capture(a, _terminal(a.experiment_id), scale="difference")
    missing = Replication.missing(b, scale="difference", reason="report.not_archived")
    result = synthesize(_roster(a, b), (observed, missing))
    payload = json.loads(result.to_json())
    target = payload[section][0] if section == "studies" else payload[section]
    target[field] = 42.0
    with pytest.raises(WireFormatError) as error:
        SynthesisResult.from_json(json.dumps(payload))
    assert error.value.code == "synthesis.invalid_wire"


def test_failed_assigned_integrity_blocks_aggregate_but_unchecked_does_not():
    from increment.synthesis import SynthesisResult, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    valid = capture(a, _terminal(a.experiment_id), scale="difference")
    roster = _roster(a, b)
    skewed = capture(b, _terminal(b.experiment_id, n_control=198), scale="difference")
    failed = synthesize(roster, (valid, skewed))
    assert failed.mean.point is None and failed.k_estimable == 2
    assert failed.records[1].integrity is not None
    assert failed.records[1].integrity.status == "failed"
    assert SynthesisResult.from_json(failed.to_json()) == failed
    unchecked = capture(b, _terminal(b.experiment_id, effect=2.0, check=False), scale="difference")
    descriptive = synthesize(roster, (valid, unchecked))
    assert descriptive.mean.point == pytest.approx(1.5)
    assert descriptive.mean.lower is None
    assert descriptive.qualifications[0].code == "integrity.allocation_scheme_missing"


def test_unrepresentable_fractional_display_keeps_valid_log_point():
    from increment.synthesis import Replication, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    roster = _roster(a, b).model_copy(update={"scale": "log_ratio"})
    records = []
    for member, effect in ((a, 1.0), (b, 2.0)):
        record = capture(member, _terminal(member.experiment_id, effect=effect), scale="log_ratio")
        payload = json.loads(record.to_json())
        payload["y"] = 710.0
        records.append(Replication.from_json(json.dumps(payload)))
    result = synthesize(roster, records)
    assert result.mean.point == pytest.approx(710.0)
    assert result.mean.display_point is None
    assert result.mean.display_reason is not None
    assert result.mean.display_reason.code == "synthesis.transformation_range"


def test_qualified_intervals_match_for_live_and_replayed_evidence():
    from increment.synthesis import Replication, SynthesisResult, capture, synthesize

    members = tuple(_member(f"checkout-{market}") for market in ("a", "b", "c"))
    roster = _roster(*members).model_copy(
        update={
            "model": "exchangeable",
            "setting_effects": "approximately_normal",
            "setting_effects_rationale": "Independent, comparable markets on the additive scale",
            "new_setting_independent_draw": True,
        },
    )
    records = tuple(
        capture(
            member,
            _terminal(member.experiment_id, n_control=200, n_treat=200, effect=effect),
            scale="difference",
        )
        for member, effect in zip(members, (1.0, 0.0, -2.0), strict=True)
    )
    live = synthesize(roster, records)
    replay = synthesize(roster, [Replication.from_json(r.to_json()) for r in records])
    assert replay == live == SynthesisResult.from_json(live.to_json())
    # Base R qt/qnorm/qchisq from y=(1,0,-2) and the common arm sampling variance 5/398.
    assert (live.mean.lower, live.mean.upper) == pytest.approx((-4.127916367, 3.461249700))
    assert (live.prediction.lower, live.prediction.upper) == pytest.approx(
        (-25.178528070, 24.511861403)
    )
    assert live.mean.interval_reason is None and live.prediction.interval_reason is None

    without_future_assumption = roster.model_copy(update={"new_setting_independent_draw": False})
    descriptive = synthesize(without_future_assumption, records)
    assert descriptive.mean == live.mean
    assert descriptive.prediction.center == live.prediction.center
    assert descriptive.prediction.lower is None and descriptive.prediction.upper is None
    assert descriptive.prediction.interval_reason is not None
    assert descriptive.prediction.interval_reason.code == "synthesis.interval_not_qualified"


def test_common_additive_class_is_withheld_independently_of_log_ratio_class():
    from increment.synthesis import capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    envelopes = [_terminal(m.experiment_id, n_control=200, n_treat=200) for m in (a, b)]
    additive = _roster(a, b)
    log_scale = additive.model_copy(update={"scale": "log_ratio"})
    add, ratio = (
        synthesize(
            roster,
            [
                capture(m, envelope, scale=roster.scale)
                for m, envelope in zip((a, b), envelopes, strict=True)
            ],
        )
        for roster in (additive, log_scale)
    )
    assert add.mean.point == pytest.approx(1.0) and add.mean.lower is None
    assert add.mean.interval_reason is not None
    assert add.mean.interval_reason.context["reason"] == "estimated_se_not_qualified"
    assert ratio.mean.point == pytest.approx(0.09097177820572679)
    assert ratio.mean.lower is not None and ratio.mean.interval_reason is None
    assert ratio.prediction.interval_reason is not None
    assert ratio.prediction.interval_reason.code == "synthesis.not_applicable"


@pytest.mark.integration
def test_31_replications_keep_points_but_exceed_the_interval_domain():
    from increment.synthesis import capture, synthesize

    members = tuple(_member(f"checkout-{i:02}") for i in range(31))
    records = tuple(
        capture(m, _terminal(m.experiment_id, n_control=200, n_treat=200), scale="log_ratio")
        for m in members
    )
    results = [
        synthesize(_roster(*members[:k]).model_copy(update={"scale": "log_ratio"}), records[:k])
        for k in (30, 31)
    ]
    assert results[0].mean.lower is not None and results[1].mean.lower is None
    assert results[0].mean.point == results[1].mean.point
    assert results[1].mean.interval_reason is not None
    assert results[1].mean.interval_reason.context["reason"] == "study_count_outside_2_to_30"


@pytest.mark.parametrize(
    ("component", "prefix"), [("mean", ""), ("mean", "display_"), ("prediction", "display_")]
)
def test_replay_does_not_accept_uncertainty_hidden_behind_a_withheld_reason(component, prefix):
    from increment.errors import WireFormatError
    from increment.synthesis import SynthesisResult, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    records = tuple(
        capture(m, _terminal(m.experiment_id, n_control=200, n_treat=200), scale="difference")
        for m in (a, b)
    )
    payload = json.loads(synthesize(_roster(a, b), records).to_json())
    payload[component].update({f"{prefix}lower": 0.0, f"{prefix}upper": 2.0})
    with pytest.raises(WireFormatError) as caught:
        SynthesisResult.from_json(json.dumps(payload))
    assert caught.value.code == "synthesis.invalid_wire"


@pytest.mark.integration
def test_switchback_terminal_comparison_refuses_replication_capture():
    from increment import run
    from increment.errors import CapabilityError
    from increment.synthesis import capture
    from tests.capability_consumers_auxiliary import assert_refusal
    from tests.parity_harness.cases import (
        _close_parity_binding,
        _neighboring_integer_switchback_binding,
    )

    bound = _neighboring_integer_switchback_binding()
    try:
        envelope = run(*bound).envelope
        member = _member("frame").model_copy(update={"metric": "y"})
        with pytest.raises(CapabilityError) as caught:
            capture(member, envelope, scale="difference")
        assert_refusal("replication_synthesis", "switchback_refused", caught.value, stage="capture")
    finally:
        _close_parity_binding(bound)


@pytest.mark.integration
def test_replication_ingress_parity_matches_standalone_replay():
    from increment import run
    from increment.synthesis import Replication, capture, synthesize
    from tests.capability_consumers_auxiliary import assert_expected
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    members = tuple(
        _member(f"synth-{market}").model_copy(update={"metric": "revenue"})
        for market in ("a", "b", "c")
    )
    template = _roster(*members).model_copy(
        update={
            "model": "exchangeable",
            "setting_effects": "approximately_normal",
            "setting_effects_rationale": "Independent markets with comparable settings",
            "new_setting_independent_draw": True,
        }
    )
    batches = {}
    for ingress in REPLICATION_INGRESSES:
        by_scale = {"difference": [], "log_ratio": []}
        for member, shift in zip(members, (2.0, 0.0, -2.0), strict=True):
            bound = build_replication_source(ingress, member.experiment_id, shift=shift)
            try:
                terminal = run(*bound)
                by_scale["difference"].append(
                    capture(member, terminal.envelope, scale="difference")
                )
                by_scale["log_ratio"].append(capture(member, terminal.envelope, scale="log_ratio"))
            finally:
                _close_parity_binding(bound)
        batches[ingress] = by_scale

    for scale in ("difference", "log_ratio"):
        roster = template.model_copy(update={"scale": scale})
        baseline = None
        for path, sets in batches.items():
            records = sets[scale]
            result = synthesize(roster, records)
            assert result.k_declared == result.k_estimable == 3
            assert (result.mean.lower, result.mean.upper) != (None, None)
            assert (result.prediction.lower, result.prediction.upper) != (None, None)
            replay = [Replication.from_json(record.to_json()) for record in records[::-1]]
            assert synthesize(roster, replay) == result
            for record in records:
                assert record.integrity is not None and record.integrity.status == "not_rejected"
            if baseline is None:
                baseline = result
            else:
                _assert_numeric_parity(baseline, result)
            assert_expected("replication_synthesis", path, kind="supported")
    assert_expected("replication_synthesis", "record_replay", kind="supported")


def _assert_numeric_parity(reference, other):
    fields = ("y", "se", "reference_df")
    for left, right in zip(reference.records, other.records, strict=True):
        assert [getattr(right, field) for field in fields] == pytest.approx(
            [getattr(left, field) for field in fields],
            rel=1e-9,
            abs=1e-12,
        )
        assert (right.reference, right.n_control, right.n_treat) == (
            left.reference,
            left.n_control,
            left.n_treat,
        )
    for section, numeric in (
        ("mean", ("point", "se", "lower", "upper")),
        ("heterogeneity", ("q", "tau", "tau2")),
        ("prediction", ("center", "lower", "upper", "variance_upper")),
    ):
        expected, actual = getattr(reference, section), getattr(other, section)
        assert [getattr(actual, name) for name in numeric] == pytest.approx(
            [getattr(expected, name) for name in numeric],
            rel=1e-9,
            abs=1e-12,
        )
    assert other.mean.interval_reason == reference.mean.interval_reason
    assert other.prediction.interval_reason == reference.prediction.interval_reason
    for expected, actual in zip(reference.studies, other.studies, strict=True):
        assert actual.experiment_id == expected.experiment_id
        assert actual.omission_reason == expected.omission_reason
        assert actual.weight == pytest.approx(expected.weight)
        assert actual.omission_point == pytest.approx(expected.omission_point, abs=1e-12)


def test_differing_saved_metric_definitions_are_named_without_changing_the_estimate():
    from increment.errors import WireFormatError
    from increment.synthesis import Replication, SynthesisResult, capture, synthesize

    members = tuple(_member(f"checkout-{market}") for market in ("a", "b", "c"))
    roster = _roster(*members).model_copy(
        update={
            "model": "exchangeable",
            "setting_effects": "approximately_normal",
            "setting_effects_rationale": "Independent, comparable markets",
            "new_setting_independent_draw": True,
        }
    )
    records = [
        capture(
            member,
            _terminal(member.experiment_id, n_control=200, n_treat=200, effect=effect),
            scale="difference",
        )
        for member, effect in zip(members, (1.0, 0.0, -2.0), strict=True)
    ]
    uniform = synthesize(roster, records)
    assert uniform.cautions == ()
    assert uniform.mean.lower is not None and uniform.prediction.lower is not None

    other = json.loads(records[2].to_json())
    other["binding"]["identity"]["metric_hash"] = "another-definition"
    result = synthesize(roster, [*records[:2], Replication.from_json(json.dumps(other))])
    (caution,) = result.cautions
    assert caution.code == "synthesis.metric_definitions_differ"
    assert caution.context["experiment_groups"] == (
        ("checkout-a", "checkout-b"),
        ("checkout-c",),
    )
    for part in ("mean", "heterogeneity", "prediction", "studies", "qualifications", "guarantee"):
        assert getattr(result, part) == getattr(uniform, part)
    payload = result.to_json()
    assert "cautions" not in json.loads(payload)
    reopened = SynthesisResult.from_json(payload)
    assert reopened.cautions == result.cautions
    assert reopened.to_json() == payload

    injected = json.loads(payload)
    injected["cautions"] = [caution.model_dump(mode="json")]
    with pytest.raises(WireFormatError) as error:
        SynthesisResult.from_json(json.dumps(injected))
    assert error.value.code == "synthesis.invalid_wire"

    missing = Replication.missing(members[1], scale="difference", reason="report.not_archived")
    blocked = synthesize(roster, [records[0], missing, result.records[2]])
    assert blocked.mean.point is None
    assert blocked.cautions[0].context["experiment_groups"] == (("checkout-a",), ("checkout-c",))


def _native_inputs(effects):
    from increment.synthesis import capture

    members = tuple(_member(f"checkout-{index}") for index in range(len(effects)))
    roster = _roster(*members).model_copy(update={"model": "exchangeable"})
    records = tuple(
        capture(member, AnalysisEnvelope.from_arrow(native.to_arrow()), scale="difference")
        for member, effect in zip(members, effects, strict=True)
        for native in [_terminal(member.experiment_id, effect=effect)]
    )
    return roster, records


def _native_synthesis(effects):
    from increment.synthesis import synthesize

    return synthesize(*_native_inputs(effects))


def test_heterogeneity_i2_follows_the_breakout_rule_without_changing_the_saved_result():
    from increment.estimation.meta import cochran_q
    from increment.synthesis import SynthesisResult

    for effects in ((1.0, 0.0, -2.0), (1.0, 0.0, -2.0, 3.0, 0.5)):
        result = _native_synthesis(effects)
        y = [record.y for record in result.records]
        se = [record.se for record in result.records]
        ref = cochran_q(y, [s * s for s in se])
        assert result.heterogeneity.q == pytest.approx(ref.q, rel=1e-12)
        if len(effects) == 3:
            assert result.heterogeneity.i2 is None
        else:
            assert result.heterogeneity.i2 is not None
            assert result.heterogeneity.i2 == pytest.approx(ref.i2, rel=1e-12)
        assert (result.heterogeneity.i2_lb, result.heterogeneity.i2_ub) == pytest.approx(
            (ref.i2_lb, ref.i2_ub), rel=1e-12
        )
        saved = json.loads(result.to_json())["heterogeneity"]
        assert not {"i2", "i2_lb", "i2_ub"} & saved.keys()
        replay = SynthesisResult.from_json(result.to_json()).heterogeneity
        assert (replay.i2, replay.i2_lb, replay.i2_ub) == (
            result.heterogeneity.i2,
            result.heterogeneity.i2_lb,
            result.heterogeneity.i2_ub,
        )


def test_blocked_synthesis_has_no_i2():
    from increment.synthesis import Replication, capture, synthesize

    members = tuple(_member(f"checkout-{index}") for index in range(6))
    records = [
        capture(member, _terminal(member.experiment_id, effect=effect), scale="difference")
        for member, effect in zip(members[:5], (1.0, 0.0, -2.0, 3.0, 0.5), strict=True)
    ]
    missing = Replication.missing(members[5], scale="difference", reason="report.not_archived")
    heterogeneity = synthesize(_roster(*members), (*records, missing)).heterogeneity
    assert (heterogeneity.i2, heterogeneity.i2_lb, heterogeneity.i2_ub) == (None, None, None)


_QUALIFIED = {
    "model": "exchangeable",
    "setting_effects": "approximately_normal",
    "setting_effects_rationale": "Independent, comparable markets on the additive scale",
    "new_setting_independent_draw": True,
}
_STRING, _FLOAT, _COUNT = "string", "float", "count"
# Column order and types from the combined-results frame specification.
_COLUMN_TYPES = {
    "row_kind": _STRING,
    "experiment_id": _STRING,
    "setting": _STRING,
    "scale": _STRING,
    "status": _STRING,
    "estimate": _FLOAT,
    "lower": _FLOAT,
    "upper": _FLOAT,
    "display_estimate": _FLOAT,
    "display_lower": _FLOAT,
    "display_upper": _FLOAT,
    "reason_code": _STRING,
    "reason_context": _STRING,
    "interval_reason_code": _STRING,
    "interval_reason_context": _STRING,
    "display_reason_code": _STRING,
    "display_reason_context": _STRING,
    "display_interval_reason_code": _STRING,
    "display_interval_reason_context": _STRING,
    "weight": _FLOAT,
    "without_this_experiment_estimate": _FLOAT,
    "without_this_experiment_reason_code": _STRING,
    "without_this_experiment_reason_context": _STRING,
    "n_control": _COUNT,
    "n_treat": _COUNT,
    "se": _FLOAT,
    "reference": _STRING,
    "reference_df": _FLOAT,
}


def _difference_runs(update, counts, effects=(1.0, 0.0, -2.0)):
    from increment.synthesis import capture

    members = tuple(_member(f"checkout-{market}") for market in "abc")
    roster = _roster(*members).model_copy(update=update)
    records = tuple(
        capture(
            member,
            _terminal(member.experiment_id, n_control=n, n_treat=n, effect=effect),
            scale="difference",
        )
        for member, n, effect in zip(members, counts, effects, strict=True)
    )
    return roster, records


def _blocked_exchangeable():
    from increment.synthesis import Replication, capture, synthesize

    members = tuple(_member(f"checkout-{market}") for market in "abc")
    records = [
        capture(member, _terminal(member.experiment_id, effect=effect), scale="difference")
        for member, effect in zip(members[::2], (1.0, -2.0), strict=True)
    ]
    missing = Replication.missing(members[1], scale="difference", reason="report.not_archived")
    roster = _roster(*members).model_copy(update={"model": "exchangeable"})
    return synthesize(roster, (*records, missing))


def _polars(result) -> pl.DataFrame:
    return cast("pl.DataFrame", result.to_frame(backend="polars"))


def _assert_studies_align(result, rows):
    studies = {study.experiment_id: study for study in result.studies}
    for row in rows:
        if row["row_kind"] == "experiment":
            study = studies[row["experiment_id"]]
            assert (row["weight"], row["without_this_experiment_estimate"]) == (
                study.weight,
                study.omission_point,
            )


# Column order of the table in docs/reference/result-fields.md#combined-experiment-results.
_DOCUMENTED_FRAME_COLUMNS = (
    "row_kind",
    "experiment_id",
    "setting",
    "scale",
    "status",
    "estimate",
    "lower",
    "upper",
    "display_estimate",
    "display_lower",
    "display_upper",
    "reason_code",
    "reason_context",
    "interval_reason_code",
    "interval_reason_context",
    "display_reason_code",
    "display_reason_context",
    "display_interval_reason_code",
    "display_interval_reason_context",
    "weight",
    "without_this_experiment_estimate",
    "without_this_experiment_reason_code",
    "without_this_experiment_reason_context",
    "n_control",
    "n_treat",
    "se",
    "reference",
    "reference_df",
)


def test_frame_rows_follow_records_then_combined_rows():
    from increment.synthesis import synthesize

    result = synthesize(*_difference_runs(_QUALIFIED, (200, 200, 200)))
    mean, prediction = result.mean, result.prediction
    assert None not in (mean.lower, mean.upper, prediction.lower, prediction.upper)
    assert (mean.lower, mean.upper) != (prediction.lower, prediction.upper)
    frame = _polars(result)
    assert frame.columns == list(_DOCUMENTED_FRAME_COLUMNS)
    rows = frame.to_dicts()
    assert [row["row_kind"] for row in rows] == ["experiment"] * 3 + ["combined", "new_setting"]
    assert [row["experiment_id"] for row in rows] == [
        "checkout-a",
        "checkout-b",
        "checkout-c",
        None,
        None,
    ]
    combined, new_setting = rows[3], rows[4]
    bounds = ("lower", "upper", "display_lower", "display_upper")
    assert [combined[name] for name in ("estimate", "display_estimate", *bounds)] == [
        mean.point,
        mean.display_point,
        mean.lower,
        mean.upper,
        mean.display_lower,
        mean.display_upper,
    ]
    assert [new_setting[name] for name in ("estimate", *bounds)] == [
        prediction.center,
        prediction.lower,
        prediction.upper,
        prediction.display_lower,
        prediction.display_upper,
    ]
    _assert_studies_align(result, rows)

    weighted = synthesize(*_difference_runs({}, (200, 400, 800)))
    assert len({study.weight for study in weighted.studies}) == 3
    assert None not in [study.omission_point for study in weighted.studies]
    common_rows = _polars(weighted).to_dicts()
    assert [row["row_kind"] for row in common_rows] == ["experiment"] * 3 + ["combined"]
    _assert_studies_align(weighted, common_rows)


def test_frame_keeps_one_reason_per_null():
    from increment.synthesis import Replication, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    observed = capture(a, _terminal(a.experiment_id), scale="difference")
    missing = Replication.missing(b, scale="difference", reason="report.not_archived")
    frame = _polars(synthesize(_roster(a, b), (observed, missing)))
    first, absent, combined = frame.to_dicts()
    assert first["reason_code"] is None and first["interval_reason_code"] is None
    assert absent["reason_code"] == "report.not_archived"
    assert absent["interval_reason_code"] is None
    assert (absent["se"], absent["reference"], absent["reference_df"]) == (None, None, None)
    assert (first["n_control"], first["n_treat"], absent["n_control"], absent["n_treat"]) == (
        4,
        4,
        None,
        None,
    )
    assert combined["estimate"] is None
    assert combined["reason_code"] == "synthesis.incomplete_roster"
    assert combined["interval_reason_code"] is None
    for row in (first, absent):
        assert row["weight"] is None
        assert row["without_this_experiment_reason_code"] == "synthesis.incomplete_roster"
    assert frame.schema["n_control"] == frame.schema["n_treat"] == pl.Int64
    floats = [name for name, kind in _COLUMN_TYPES.items() if kind == _FLOAT]
    assert not any(frame.select(pl.col(floats).is_nan().any()).row(0))


def test_frame_sampling_inputs_are_each_records_own():
    from increment.synthesis import synthesize

    roster, records = _difference_runs({"model": "exchangeable"}, (200, 400, 800))
    result = synthesize(roster, records)
    assert result.mean.se is not None
    assert len({record.se for record in records}) == 3
    by_id = {record.member.experiment_id: record for record in records}
    rows = _polars(result).to_dicts()
    for row in rows[:3]:
        record = by_id[row["experiment_id"]]
        assert (row["se"], row["reference"], row["reference_df"]) == (
            record.se,
            record.reference,
            record.reference_df,
        )
    assert [row["row_kind"] for row in rows[3:]] == ["combined", "new_setting"]
    for row in rows[3:]:
        assert (row["se"], row["reference"], row["reference_df"]) == (None, None, None)


def test_normal_reference_row_uses_the_normal_quantile():
    from increment.synthesis import Replication, capture, synthesize

    a = _member("checkout-a")
    payload = json.loads(capture(a, _terminal(a.experiment_id), scale="difference").to_json())
    payload.update(reference="normal", reference_df=None)
    record = Replication.from_json(json.dumps(payload))
    row = _polars(synthesize(_roster(a), (record,))).row(0, named=True)
    z = 1.959963984540054  # Standard normal 0.975 quantile.
    assert record.y is not None and record.se is not None
    assert (row["lower"], row["upper"]) == pytest.approx(
        (record.y - z * record.se, record.y + z * record.se), rel=1e-12
    )
    assert (row["reference"], row["reference_df"]) == ("normal", None)


def test_two_member_frame_explains_missing_leave_one_out():
    from increment.synthesis import capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    records = [capture(m, _terminal(m.experiment_id), scale="difference") for m in (a, b)]
    rows = _polars(synthesize(_roster(a, b), records)).to_dicts()[:2]
    for row in rows:
        assert row["weight"] is not None
        assert row["without_this_experiment_estimate"] is None
        assert row["without_this_experiment_reason_code"] == "synthesis.too_few"


def test_unrepresentable_new_setting_display_keeps_its_estimate():
    from increment.synthesis import capture, synthesize

    members = tuple(_member(f"checkout-{market}") for market in "abc")
    roster = _roster(*members).model_copy(update={"model": "exchangeable", "scale": "log_ratio"})
    records = [
        capture(member, _terminal(member.experiment_id, effect=effect), scale="log_ratio")
        for member, effect in zip(members, (1.0, 0.5, 2.0), strict=True)
    ]
    result = synthesize(roster, records)
    far = result.model_copy(
        update={"prediction": result.prediction.model_copy(update={"center": 800.0})}
    )
    new_setting = _polars(far).row(-1, named=True)
    assert new_setting["row_kind"] == "new_setting"
    assert new_setting["estimate"] == 800.0
    assert new_setting["display_estimate"] is None
    assert new_setting["display_reason_code"] == "synthesis.transformation_range"


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_frame_is_the_same_on_every_backend(backend):
    import narwhals as nw

    result = _blocked_exchangeable()
    native = result.to_frame(backend=backend)
    frame = nw.from_native(native, eager_only=True)
    kinds = {_STRING: nw.String, _FLOAT: nw.Float64, _COUNT: nw.Int64}
    assert list(frame.schema) == list(_COLUMN_TYPES)
    for name, dtype in frame.schema.items():
        assert dtype == kinds[_COLUMN_TYPES[name]], name
    assert frame.to_polars().equals(_polars(result))
    if backend == "pandas":
        pandas_dtypes = {_STRING: "string", _FLOAT: "Float64", _COUNT: "Int64"}
        assert {name: str(native[name].dtype) for name in native.columns} == {
            name: pandas_dtypes[kind] for name, kind in _COLUMN_TYPES.items()
        }


def test_reloaded_result_projects_the_same_frame():
    from increment.synthesis import SynthesisResult, synthesize

    qualified = synthesize(*_difference_runs(_QUALIFIED, (200, 200, 200)))
    for result in (qualified, _blocked_exchangeable()):
        reloaded = SynthesisResult.from_json(result.to_json())
        assert _polars(reloaded).equals(_polars(result))


def test_missing_run_note_reaches_the_frame():
    from increment.synthesis import Replication, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    context = {"removed_at": "2026-03-01T00:00:00+00:00", "note": "window misconfigured"}
    removed = Replication(
        member=b,
        scale="difference",
        status="missing",
        reason={"code": "run_not_added", "context": context},
    )
    observed = capture(a, _terminal(a.experiment_id), scale="difference")
    rows = _polars(synthesize(_roster(a, b), (observed, removed))).to_dicts()
    assert rows[1]["reason_code"] == "run_not_added"
    assert json.loads(rows[1]["reason_context"]) == context


def test_frame_of_an_empty_set_gives_only_combined_rows():
    from increment.synthesis import synthesize

    result = synthesize(_roster().model_copy(update={"model": "exchangeable"}), ())
    rows = _polars(result).to_dicts()
    assert [row["row_kind"] for row in rows] == ["combined", "new_setting"]
    for row in rows:
        assert row["estimate"] is None
        assert row["reason_code"] == "synthesis.too_few"


@pytest.mark.integration
def test_frame_intervals_match_each_runs_readout():
    from increment import run
    from increment.synthesis import capture, synthesize
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    members, records, readouts = [], [], {}
    for market, shift in zip("abcd", (2.0, 0.0, -2.0, 1.0), strict=True):
        member = _member(f"synth-{market}").model_copy(update={"metric": "revenue"})
        bound = build_replication_source("from_unit_summary", member.experiment_id, shift=shift)
        try:
            terminal = run(*bound)
            records.append(capture(member, terminal.envelope, scale="difference"))
            readouts[member.experiment_id] = next(
                row for row in terminal.readout() if row.metric == "revenue"
            )
        finally:
            _close_parity_binding(bound)
        members.append(member)
    roster = _roster(*members).model_copy(update={"model": "exchangeable"})
    rows = _polars(synthesize(roster, records)).to_dicts()
    assert [row["row_kind"] for row in rows[:4]] == ["experiment"] * 4
    for row in rows[:4]:
        readout = readouts[row["experiment_id"]]
        assert (row["lower"], row["upper"], row["se"]) == pytest.approx(
            (readout.abs_lb, readout.abs_ub, readout.abs_se), rel=1e-12
        )
        assert (row["reference"], row["reference_df"]) == ("t", readout.abs_reference_df)
        assert readout.abs_reference_kind == "t"


@pytest.mark.integration
def test_log_ratio_display_bounds_match_the_readout_relative_interval():
    from increment import run
    from increment.estimation.results import LiftEstimate
    from increment.synthesis import capture, synthesize
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    member = _member("synth-a").model_copy(update={"metric": "revenue"})
    bound = build_replication_source("from_unit_summary", member.experiment_id, shift=2.0)
    try:
        terminal = run(*bound)
        record = capture(member, terminal.envelope, scale="log_ratio")
        readout = next(row for row in terminal.readout() if row.metric == "revenue")
    finally:
        _close_parity_binding(bound)
    assert isinstance(readout, LiftEstimate) and readout.lift is not None
    lift = readout.lift
    roster = _roster(member).model_copy(update={"scale": "log_ratio"})
    row = _polars(synthesize(roster, (record,))).row(0, named=True)
    assert (row["display_lower"], row["display_upper"]) == pytest.approx(
        (lift.lb, lift.ub), rel=1e-9
    )
