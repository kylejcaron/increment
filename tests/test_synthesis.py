"""An experimenter can synthesize and replay comparable terminal runs."""

from __future__ import annotations

import functools
import json
import math
import re
import statistics
from pathlib import Path
from typing import Literal, cast

import polars as pl
import pytest

from increment import CupedCovariate, CupedCovariateBinding, Method, from_frame, run
from increment.frame import MetricSpec
from increment.result_envelope import AnalysisEnvelope
from increment.semantics.design import Randomized
from tests._override_warnings import allow_declared_overrides
from tests.parity_harness.matrix import (
    CUPED_REPLICATION_ALIAS_INGRESSES,
    CUPED_REPLICATION_UNNAMED_COVARIATES,
    REPLICATION_INGRESSES,
)
from tests.test_replication_evidence import _CUPED, _member, _roster, _terminal
from tests.warning_codes import allow_warning_codes

_IMBALANCE = "estimation.cuped.covariate_imbalance"
# Interval classes with a checked interval, with or without a CUPED estimate
# (calibration/reports/replication_synthesis_v2.json.xz). Common-effect intervals are
# withheld on both scales: on the log-ratio scale, inverse-variance weights from estimated
# SEs correlate with skewed estimates and undercover.
_CLASSES = (
    ("difference", "exchangeable"),
    ("difference", "prediction"),
    ("percent", "exchangeable"),
    ("percent", "prediction"),
)
# Saved results: an unadjusted exchangeable set and the mixed set of ``_mixed_records``.
_SAVED_RESULTS = Path(__file__).parent / "fixtures" / "synthesis_results.json"


def _saved_result(kind: Literal["unadjusted", "cuped"]) -> str:
    return json.loads(_SAVED_RESULTS.read_text())[kind]


def _revenue_units(effect: float = 1.0, pre_shift: float = 0.0) -> pl.DataFrame:
    """200 units per arm; ``pre_shift`` moves the treatment arm's covariate."""
    n = 200
    arms = ["control"] * n + ["treatment"] * n
    pre = [i % 7 + (pre_shift if arm == "treatment" else 0.0) for i, arm in enumerate(arms)]
    return pl.DataFrame(
        {
            "unit": list(range(2 * n)),
            "arm": arms,
            "revenue": [
                10.0 + 0.8 * value + i % 3 + (effect if arm == "treatment" else 0.0)
                for i, (value, arm) in enumerate(zip(pre, arms, strict=True))
            ],
            "pre_revenue": pre,
        }
    )


def _revenue_record(
    experiment_id: str,
    *,
    method: Method | None = _CUPED,
    planned: tuple[int | None, int | None] = (2000, 2000),
    effect: float = 1.0,
    pre_shift: float = 0.0,
    scale: Literal["difference", "percent"] = "difference",
):
    """Capture one run of ``_revenue_units``."""
    from increment.synthesis import capture

    frame = _revenue_units(effect, pre_shift)
    spec = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=method or Method.unadjusted(),
        sensitivity_methods=(),
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=experiment_id,
        metrics=[spec],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
    )
    member = _member(experiment_id, metric="revenue", method=method).model_copy(
        update={"planned_n_control": planned[0], "planned_n_treat": planned[1]}
    )
    envelope = run(experiment, reader, run_id=f"run-{experiment_id}").envelope
    return capture(member, envelope, scale=scale)


def _exchangeable(records):
    return _roster(*(record.member for record in records)).model_copy(
        update={
            "model": "exchangeable",
            "setting_effects": "approximately_normal",
            "setting_effects_rationale": "Independent, comparable markets on the additive scale",
            "new_setting_independent_draw": True,
        }
    )


def _mixed_records():
    return (
        _revenue_record("checkout-a", effect=1.0),
        _revenue_record("checkout-b", effect=0.0),
        _revenue_record("checkout-c", method=None, effect=-2.0),
    )


def test_mixed_set_points_match_the_constructions_and_additive_common_stays_unqualified():
    from increment.estimation.replication import fit_mean, leave_one_out
    from increment.synthesis import synthesize

    records = _mixed_records()
    roster = _exchangeable(records)
    result = synthesize(roster, records)
    y = [record.y for record in result.records if record.y is not None]
    se = [record.se for record in result.records if record.se is not None]
    assert len(y) == len(se) == 3
    fit = fit_mean(y, se, model="exchangeable")
    assert result.mean.point == pytest.approx(fit.estimate, rel=1e-12)
    assert result.heterogeneity.q == pytest.approx(fit.q, rel=1e-12)
    assert result.heterogeneity.tau2 == pytest.approx(fit.tau2, rel=1e-12)
    assert [study.weight for study in result.studies] == pytest.approx(fit.weights, rel=1e-12)
    assert [study.omission_point for study in result.studies] == pytest.approx(
        leave_one_out(y, se, model="exchangeable"), rel=1e-12
    )
    common = synthesize(_roster(*roster.members), records)
    assert common.mean.interval_reason is not None
    assert common.mean.interval_reason.context["reason"] == "estimated_se_not_qualified"


def _corrected_lift(frame: pl.DataFrame) -> float:
    """The log ratio of the arms' mean revenue less its small-sample bias (Lajeunesse 2015):
    half the control arm's variance of its mean over its mean squared, less the treatment's."""
    arms = [
        frame.filter(pl.col("arm") == arm)["revenue"].to_list() for arm in ("control", "treatment")
    ]
    means = [statistics.fmean(values) for values in arms]
    relative = [
        statistics.variance(values) / (len(values) * mean**2)
        for values, mean in zip(arms, means, strict=True)
    ]
    return math.log(means[1] / means[0]) - (relative[0] - relative[1]) / 2


def test_percent_set_corrects_each_unadjusted_lift_and_keeps_cuped_ones():
    from increment.errors import WireFormatError
    from increment.synthesis import SynthesisResult, synthesize

    records = (
        _revenue_record("checkout-a", scale="percent"),
        _revenue_record("checkout-b", method=None, scale="percent"),
        _revenue_record("checkout-c", method=None, effect=-2.0, scale="percent"),
    )
    result = synthesize(_exchangeable(records).model_copy(update={"scale": "percent"}), records)
    effects = [records[0].y, *(_corrected_lift(_revenue_units(e)) for e in (1.0, -2.0))]
    assert result.mean.point == pytest.approx(statistics.fmean(effects), rel=1e-9)
    assert result.qualification_version == "replication_v5"
    # A result saved before the scale was named percent cannot be read.
    payload = json.loads(result.to_json())
    for part in (payload["roster"], *payload["records"]):
        part["scale"] = "log_ratio"
    with pytest.raises(WireFormatError) as error:
        SynthesisResult.from_json(json.dumps(payload))
    assert error.value.code == "synthesis.invalid_wire"


@allow_warning_codes(_IMBALANCE)
def test_cuped_member_checks_report_one_reason_each():
    from increment.synthesis import synthesize

    records = (
        _revenue_record("checkout-a", pre_shift=2.0),
        _revenue_record("checkout-b", planned=(3000, 1000)),
        _revenue_record("checkout-d", pre_shift=2.0, planned=(3000, 1000)),
        _revenue_record("checkout-e", method=None, planned=(3000, 1000)),
        # Without planned counts the allocation is not known to be equal.
        _revenue_record("checkout-f", planned=(None, None)),
        _revenue_record("checkout-g", method=None, planned=(None, None)),
    )
    assert [advisory.code for advisory in records[0].advisories] == [_IMBALANCE]
    result = synthesize(_exchangeable(records), records)
    assert [(item.code, dict(item.context)) for item in result.qualifications] == [
        (
            "synthesis.interval_not_qualified",
            {"reason": reason, "experiment_id": experiment_id},
        )
        for experiment_id, reason in (
            ("checkout-a", "covariate_imbalance"),
            ("checkout-b", "allocation_not_qualified"),
            ("checkout-d", "covariate_imbalance"),
            ("checkout-f", "allocation_not_qualified"),
        )
    ]
    assert result.mean.interval_reason is not None
    assert result.mean.interval_reason.context["reason"] == "member_checks_not_met"


def _filled(policy: Literal["zero", "impute"]) -> Method:
    return Method.cuped(
        covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
    )


def _class_set(records, scale: str, component: str):
    """A set that meets every interval check other than the class ``(scale, component)``."""
    if component == "common":
        roster = _roster(*(record.member for record in records))
    else:
        roster = _exchangeable(records)
    return roster.model_copy(update={"scale": scale})


def _interval(result, component: str):
    return result.prediction if component == "prediction" else result.mean


def test_cuped_set_gets_a_qualified_interval_under_v2():
    from increment.synthesis import synthesize

    for scale in ("difference", "percent"):
        cuped = (
            _revenue_record("checkout-a", scale=scale),
            _revenue_record("checkout-b", effect=0.0, scale=scale),
        )
        mixed = (*cuped, _revenue_record("checkout-c", method=None, effect=-2.0, scale=scale))
        for records in (cuped, mixed):
            for component in ("common", "exchangeable", "prediction"):
                result = synthesize(_class_set(records, scale, component), records)
                assert result.qualification_version == "replication_v5"
                interval = _interval(result, component)
                if (scale, component) in _CLASSES:
                    assert interval.lower is not None and interval.interval_reason is None
                else:
                    assert interval.lower is None and interval.interval_reason is not None
                    reason = interval.interval_reason.context["reason"]
                    assert reason == "estimated_se_not_qualified"

    for policy in ("zero", "impute"):
        records = (
            _revenue_record("checkout-a", method=_filled(policy)),
            _revenue_record("checkout-b", effect=0.0),
        )
        result = synthesize(_class_set(records, "difference", "exchangeable"), records)
        assert result.qualifications == ()
        assert result.mean.lower is not None and result.mean.interval_reason is None


def test_filled_covariate_interval_carries_a_share_caution():
    from increment.synthesis import synthesize

    observed = _revenue_record("checkout-b", effect=0.0)
    for policy in ("zero", "impute"):
        records = (_revenue_record("checkout-a", method=_filled(policy)), observed)
        result = synthesize(_class_set(records, "difference", "exchangeable"), records)
        assert result.mean.lower is not None
        (caution,) = result.cautions
        assert caution.code == "synthesis.covariate_fill_share_unmeasured"
        assert caution.context["experiment_ids"] == ("checkout-a",)
        assert caution.context["measured_share"] == 0.3

        # The additive common-effect interval is withheld, so nothing rests on the share.
        unqualified = synthesize(_class_set(records, "difference", "common"), records)
        assert unqualified.mean.lower is None and unqualified.cautions == ()

    records = (_revenue_record("checkout-a"), observed)
    assert synthesize(_class_set(records, "difference", "exchangeable"), records).cautions == ()


def test_filled_member_without_an_estimate_adds_nothing_to_the_share_caution():
    from increment.synthesis import synthesize

    records = (
        _revenue_record("checkout-a", method=_filled("zero")),
        _revenue_record("checkout-b", effect=0.0, method=_filled("impute")),
    )
    result = synthesize(_class_set(records, "difference", "exchangeable"), records)
    assert [c.context["experiment_ids"] for c in result.cautions] == [("checkout-a", "checkout-b")]
    lost = result.records[0].model_copy(update={"y": None, "se": None})
    partial = result.model_copy(update={"records": (lost, result.records[1])})
    assert [c.context["experiment_ids"] for c in partial.cautions] == [("checkout-b",)]


@pytest.mark.parametrize(
    ("kind", "version"),
    [("unadjusted", "replication_v4"), ("cuped", "replication_v5")],
)
def test_saved_result_keeps_its_bytes_and_refuses_another_version(kind, version):
    from increment.errors import WireFormatError
    from increment.synthesis import SynthesisResult, synthesize

    saved = _saved_result(kind)
    reopened = SynthesisResult.from_json(saved)
    result = synthesize(reopened.roster, reopened.records)
    assert result.qualification_version == version
    assert result.mean.lower is not None
    assert result.to_json() == saved
    for other in {f"replication_v{n}" for n in range(1, 6)} - {version}:
        payload = json.loads(saved)
        payload["qualification_version"] = other
        with pytest.raises(WireFormatError) as error:
            SynthesisResult.from_json(json.dumps(payload))
        assert error.value.code == "synthesis.invalid_wire"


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


@pytest.mark.parametrize("blocker", ["incomplete-population", "missing-record"])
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


def test_failed_assignment_check_withholds_only_the_intervals_and_names_the_experiment():
    from increment.synthesis import SynthesisResult, capture, synthesize

    roster, records = _difference_runs(_QUALIFIED, (200, 200, 200))
    b = records[1].member
    skewed = capture(b, _terminal(b.experiment_id, n_control=200, n_treat=300), scale="difference")
    assert skewed.integrity is not None and skewed.integrity.status == "failed"
    result = synthesize(roster, (records[0], skewed, records[2]))
    assert result.mean.point is not None and result.heterogeneity.q is not None
    assert result.prediction.center is not None
    assert all(s.weight is not None and s.omission_point is not None for s in result.studies)
    for interval in (result.mean, result.prediction):
        assert interval.lower is None and interval.interval_reason is not None
        assert interval.interval_reason.context["reason"] == "member_checks_not_met"
    assert [(q.context["reason"], q.context["experiment_id"]) for q in result.qualifications] == [
        ("assignment_check_failed", "checkout-b")
    ]
    assert result.cautions == ()
    assert SynthesisResult.from_json(result.to_json()) == result


def _unchecked(record, status: str | None):
    """``record`` as a saved result holds it with an assignment check that did not run."""
    from increment.synthesis import Replication

    payload = json.loads(record.to_json())
    if status is None:
        payload["integrity"] = None
    else:
        payload["integrity"] |= {"status": status, "code": "integrity.counts_missing"}
        payload["integrity"]["observed"] = None
    return Replication.from_json(json.dumps(payload))


def test_frame_includes_every_result_caution_only_on_summary_rows(large_sets):
    from increment.synthesis import synthesize

    records = list(large_sets["difference"])
    records[0] = _unchecked(records[0], None)
    roster = _roster(*(record.member for record in records)).model_copy(
        update={"model": "exchangeable"}
    )
    result = synthesize(roster, records)

    rows = _polars(result).to_dicts()
    assert [row["cautions"] for row in rows[:-2]] == [None] * len(records)
    expected = ";".join(caution.code for caution in result.cautions)
    assert [row["cautions"] for row in rows[-2:]] == [expected, expected]
    assert {
        "synthesis.assignment_not_checked",
        "synthesis.assumptions_defaulted",
        "synthesis.study_count_beyond_measured",
    } <= set(expected.split(";"))


def test_interval_applicability_names_the_model_and_the_new_setting_choice():
    from increment.synthesis import synthesize

    records = _clones(_revenue_record("base", method=None, scale="percent"), 31)
    members = tuple(record.member for record in records)
    common = synthesize(_roster(*members).model_copy(update={"scale": "percent"}), records)
    assert common.mean.interval_reason is not None
    assert common.mean.interval_reason.context["reason"] == "estimated_se_not_qualified"
    assert common.prediction.interval_reason is not None
    assert common.prediction.interval_reason.code == "synthesis.not_applicable"

    no_new_setting = _roster(*members).model_copy(
        update={
            "model": "exchangeable",
            "scale": "percent",
            "new_setting_independent_draw": False,
        }
    )
    prediction = synthesize(no_new_setting, records).prediction
    assert prediction.interval_reason is not None
    assert prediction.interval_reason.context["reason"] == "new_setting_not_an_independent_draw"


@pytest.mark.parametrize(
    "unchecked",
    ["not_checked_missing_declaration", "not_checked_missing_counts", "no_check"],
)
def test_unchecked_assignment_keeps_the_intervals_and_names_the_experiment(unchecked):
    from increment.synthesis import SynthesisResult, capture, synthesize

    roster, records = _difference_runs(_QUALIFIED, (200, 200, 200))
    b = records[1].member
    if unchecked == "not_checked_missing_declaration":
        terminal = _terminal(b.experiment_id, n_control=200, n_treat=200, effect=0.0, check=False)
        record = capture(b, terminal, scale="difference")
    else:
        status = None if unchecked == "no_check" else unchecked
        record = _unchecked(records[1], status)
    assert (record.integrity and record.integrity.status) == (
        None if unchecked == "no_check" else unchecked
    )
    result = synthesize(roster, (records[0], record, records[2]))
    assert result.qualifications == ()
    assert result.mean.lower is not None and result.prediction.lower is not None
    (caution,) = result.cautions
    assert (caution.code, caution.context["experiment_ids"]) == (
        "synthesis.assignment_not_checked",
        ("checkout-b",),
    )
    assert SynthesisResult.from_json(result.to_json()).cautions == result.cautions


def test_saved_record_with_an_unsupported_assignment_refuses():
    from increment.errors import CapabilityError
    from increment.synthesis import Replication

    _, records = _difference_runs(_QUALIFIED, (200, 200, 200))
    payload = json.loads(records[1].to_json())
    payload["integrity"] |= {"status": "unsupported_assignment", "code": None}
    with pytest.raises(CapabilityError) as error:
        Replication.from_json(json.dumps(payload))
    assert error.value.code == "synthesis.unsupported_evidence"


def test_combine_qualifications_are_unchanged():
    from increment.synthesis import capture, synthesize

    members = tuple(_member(f"checkout-{market}") for market in "abcde")
    # Smaller group 200, 199, 200 with a failed check, 200, 199 with a failed check.
    counts = ((200, 200), (199, 199), (200, 300), (200, 200), (199, 300))
    unadjusted = [
        capture(member, _terminal(member.experiment_id, n_control=c, n_treat=t), scale="difference")
        for member, (c, t) in zip(members, counts, strict=True)
    ]
    unadjusted[0] = _unchecked(unadjusted[0], None)
    cuped = (
        _revenue_record("checkout-a"),
        _revenue_record("checkout-b", planned=(3000, 1000)),
        _revenue_record("checkout-c", planned=(None, None)),
        _revenue_record("checkout-d", method=None, planned=(3000, 1000)),
    )
    results = (
        synthesize(_roster(*members).model_copy(update=_QUALIFIED), unadjusted),
        synthesize(_exchangeable(cuped), cuped),
    )
    expected = (
        (
            (
                ("assignment_check_failed", "checkout-c"),
                ("assignment_check_failed", "checkout-e"),
                ("observed_arm_below_200", "checkout-b"),
                ("observed_arm_below_200", "checkout-e"),
            ),
            [("synthesis.assignment_not_checked", {"experiment_ids": ("checkout-a",)})],
        ),
        (
            (
                ("allocation_not_qualified", "checkout-b"),
                ("allocation_not_qualified", "checkout-c"),
            ),
            [],
        ),
    )
    for result, (qualifications, cautions) in zip(results, expected, strict=True):
        assert [(item.code, dict(item.context)) for item in result.qualifications] == [
            ("synthesis.interval_not_qualified", {"reason": reason, "experiment_id": eid})
            for reason, eid in qualifications
        ]
        assert [(item.code, dict(item.context)) for item in result.cautions] == cautions
        for interval in (result.mean, result.prediction):
            assert interval.lower is None and interval.interval_reason is not None
            assert (interval.interval_reason.code, dict(interval.interval_reason.context)) == (
                "synthesis.interval_not_qualified",
                {"reason": "member_checks_not_met"},
            )


def test_unrepresentable_fractional_display_keeps_valid_log_point():
    from increment.synthesis import Replication, capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    roster = _roster(a, b).model_copy(update={"scale": "percent"})
    records = []
    for member, effect in ((a, 1.0), (b, 2.0)):
        record = capture(member, _terminal(member.experiment_id, effect=effect), scale="percent")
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


@pytest.mark.parametrize(
    ("declared", "mean", "prediction", "assumed"),
    [
        ({}, True, True, ("setting_effects", "new_setting_independent_draw")),
        ({"new_setting_independent_draw": False}, True, False, ("setting_effects",)),
        (
            {"setting_effects": "approximately_normal"},
            True,
            True,
            ("new_setting_independent_draw",),
        ),
        (
            {"setting_effects": "approximately_normal", "new_setting_independent_draw": True},
            True,
            True,
            (),
        ),
        ({"setting_effects": "unspecified"}, False, False, ()),
    ],
)
def test_unstated_setting_assumptions_are_assumed_and_named(declared, mean, prediction, assumed):
    from increment.synthesis import SynthesisResult, synthesize

    result = synthesize(*_difference_runs({"model": "exchangeable", **declared}, (200, 200, 200)))
    stated = synthesize(*_difference_runs(_QUALIFIED, (200, 200, 200)))
    assert (result.mean.lower is not None, result.prediction.lower is not None) == (
        mean,
        prediction,
    )
    if mean:
        assert result.mean == stated.mean
    if prediction:
        assert result.prediction == stated.prediction
    cautions = [
        dict(c.context) for c in result.cautions if c.code == "synthesis.assumptions_defaulted"
    ]
    assert cautions == ([{"assumptions": assumed}] if assumed else [])
    reopened = SynthesisResult.from_json(result.to_json())
    assert reopened.cautions == result.cautions
    assert reopened.roster.setting_effects == declared.get("setting_effects")


@pytest.mark.parametrize(
    ("update", "refused"),
    [
        ({}, False),
        ({"setting_effects": "unspecified", "new_setting_independent_draw": False}, False),
        ({"setting_effects": "approximately_normal"}, True),
        ({"new_setting_independent_draw": True}, True),
        ({"model": "exchangeable", "setting_effects": "approximately_normal"}, False),
    ],
)
def test_set_declarations_are_optional_and_a_common_set_refuses_a_setting_claim(update, refused):
    from increment.errors import InvalidRequestError
    from increment.synthesis import ReplicationSet

    payload = _roster(_member("checkout-a")).model_dump() | update
    if refused:
        with pytest.raises(InvalidRequestError) as error:
            ReplicationSet.model_validate(payload)
        assert error.value.code == "synthesis.target_mismatch"
    else:
        assert ReplicationSet.model_validate(payload).setting_effects == update.get(
            "setting_effects"
        )


def test_common_effect_interval_is_withheld_on_both_scales():
    from increment.synthesis import capture, synthesize

    a, b = _member("checkout-a"), _member("checkout-b")
    envelopes = [_terminal(m.experiment_id, n_control=200, n_treat=200) for m in (a, b)]
    additive = _roster(a, b)
    log_scale = additive.model_copy(update={"scale": "percent"})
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
    assert add.mean.point == pytest.approx(1.0)
    # Each arm's variance of its mean, 250 / 199 / 200, over its mean squared.
    relative = [250 / 199 / 200 / mean**2 for mean in (10.5, 11.5)]
    assert ratio.mean.point == pytest.approx(
        math.log(11.5 / 10.5) - (relative[0] - relative[1]) / 2, rel=1e-9
    )
    for result in (add, ratio):
        assert result.qualifications == ()
        assert result.mean.lower is None and result.mean.interval_reason is not None
        assert result.mean.interval_reason.context["reason"] == "estimated_se_not_qualified"
        assert result.prediction.interval_reason is not None
        assert result.prediction.interval_reason.code == "synthesis.not_applicable"


@pytest.fixture(scope="module")
def large_sets():
    """1,001 records of each kind, cloned from one run each; CUPED ones have equal groups."""
    bases = {
        "difference": _revenue_record("base", method=None),
        "percent": _revenue_record("base", method=None, scale="percent"),
        "cuped": _revenue_record("base"),
        "cuped_percent": _revenue_record("base", scale="percent"),
    }
    return {kind: _clones(base, 1001) for kind, base in bases.items()}


def _clones(record, count: int):
    """``count`` distinct experiments carrying ``record``'s run, with spread estimates."""
    from increment.synthesis import Replication

    payload = json.loads(record.to_json())
    clones = []
    for index in range(count):
        eid = f"market-{index:04}"
        member = payload["member"] | {
            "experiment_id": eid,
            "setting": eid,
            "independence_group": eid,
            "protocol_id": f"registry/{eid}/v1",
        }
        identity = payload["binding"]["identity"] | {
            "experiment_id": eid,
            "source_snapshot_id": f"snapshot-{eid}",
        }
        binding = payload["binding"] | {"identity": identity, "run_id": f"run-{eid}"}
        y = payload["y"] + (index % 7 - 3) * 0.1
        clones.append(
            Replication.model_validate(payload | {"member": member, "binding": binding, "y": y})
        )
    return tuple(clones)


@pytest.mark.parametrize(
    ("kind", "k", "beyond"),
    [
        ("difference", 31, False),
        ("difference", 1000, False),
        ("difference", 1001, True),
        ("percent", 31, False),
        ("percent", 500, False),
        ("percent", 1001, True),
        ("cuped", 31, False),
        ("cuped", 1001, True),
        ("cuped_percent", 31, False),
        ("cuped_percent", 1001, True),
    ],
)
def test_intervals_are_kept_past_the_measured_range_with_a_caution(large_sets, kind, k, beyond):
    from increment.synthesis import SynthesisResult, synthesize

    records = large_sets[kind][:k]
    scale = "percent" if kind.endswith("percent") else "difference"
    roster = _roster(*(r.member for r in records)).model_copy(update={**_QUALIFIED, "scale": scale})
    result = synthesize(roster, records)
    for part in (result.mean, result.prediction):
        assert part.lower is not None and part.interval_reason is None
    cautions = [(c.code, dict(c.context)) for c in result.cautions]
    assert cautions == (
        [("synthesis.study_count_beyond_measured", {"k": k, "k_measured": 1000})] if beyond else []
    )
    assert SynthesisResult.from_json(result.to_json()).cautions == result.cautions


@functools.cache
def _percent_base(cuped: bool):
    return _revenue_record("base", method=_CUPED if cuped else None, scale="percent")


def _percent_set(lifts, relative, cuped=0):
    """Unadjusted percent records with these lifts and (control, treatment) relative
    variances, then ``cuped`` CUPED percent records with equal planned groups."""
    from increment.synthesis import Replication

    records = [
        Replication.model_validate(json.loads(record.to_json()) | {"y": y, "relative_variances": q})
        for record, y, q in zip(
            _clones(_percent_base(False), len(lifts)), lifts, relative, strict=True
        )
    ]
    return records + list(_clones(_percent_base(True), len(lifts) + cuped)[len(lifts) :])


# Every unadjusted record has relative variances (.01, 0): Cov(y, q_c + q_t) = 0, so the
# leftover bias is (7/12) mean(q_c^2 - q_t^2) = 5.8333e-5 for each one.
_LEFTOVER = 7 / 12 * 1e-4


@pytest.mark.parametrize(
    ("ratio", "unadjusted", "cuped", "expected"),
    [
        (0.0499, 2, 0, None),
        (0.0501, 2, 0, "synthesis.percent_skew"),
        (0.1499, 2, 0, "synthesis.percent_skew"),
        (0.1501, 2, 0, "percent_skew_too_large"),
        # Half the set adjusted: half the leftover bias.
        (0.1501, 2, 2, "synthesis.percent_skew"),
        (0.0999, 2, 2, None),
        # One unadjusted record of three shows no covariance and a third of its bias.
        (0.4501, 1, 2, "percent_skew_too_large"),
        (0.4499, 1, 2, "synthesis.percent_skew"),
        (10.0, 0, 3, None),
    ],
)
def test_percent_range_reason_follows_the_leftover_bias(ratio, unadjusted, cuped, expected):
    from increment.synthesis import percent_range_reason

    lifts = [0.02 + 0.01 * i for i in range(unadjusted)]
    records = _percent_set(lifts, [(0.01, 0.0)] * unadjusted, cuped)
    reason = percent_range_reason(records, _LEFTOVER / ratio)
    if expected is None:
        assert reason is None
        return
    assert reason is not None
    share = unadjusted / (unadjusted + cuped)
    if expected == "synthesis.percent_skew":
        assert reason.code == expected
    else:
        assert reason.code == "synthesis.interval_not_qualified"
        assert reason.context["reason"] == expected
    assert reason.context["leftover_bias"] == pytest.approx(ratio * share, rel=1e-9)


@pytest.mark.parametrize(("q_control", "shown"), [(0.027, True), (0.04, False)])
def test_a_percent_mean_with_too_much_leftover_bias_keeps_its_point_only(q_control, shown):
    from increment.estimation.replication import fit_mean
    from increment.synthesis import SynthesisResult, synthesize

    lifts = [0.05 + 0.001 * (i % 3) for i in range(10)]
    records = _percent_set(lifts, [(q_control, 0.0)] * 10)
    roster = _roster(*(r.member for r in records)).model_copy(
        update={**_QUALIFIED, "scale": "percent"}
    )
    result = synthesize(roster, records)

    corrected = [y - q_control / 2 for y in lifts]
    fit = fit_mean(corrected, [r.se for r in records], model="exchangeable")
    ratio = 7 / 12 * q_control**2 / fit.interval_scale
    assert (0.05 < ratio <= 0.15) if shown else ratio > 0.15
    assert result.mean.point == pytest.approx(fit.estimate, rel=1e-12)
    assert result.prediction.lower is not None
    if shown:
        assert result.mean.lower is not None
        (caution,) = [c for c in result.cautions if c.code == "synthesis.percent_skew"]
        assert caution.context["leftover_bias"] == pytest.approx(ratio, rel=1e-9)
    else:
        assert result.mean.lower is None and result.mean.interval_reason is not None
        assert result.mean.interval_reason.context["reason"] == "percent_skew_too_large"
        assert result.mean.interval_reason.context["leftover_bias"] == pytest.approx(
            ratio, rel=1e-9
        )
        assert "synthesis.percent_skew" not in {c.code for c in result.cautions}
    assert SynthesisResult.from_json(result.to_json()) == result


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
        by_scale = {"difference": [], "percent": []}
        for member, shift in zip(members, (2.0, 0.0, -2.0), strict=True):
            bound = build_replication_source(ingress, member.experiment_id, shift=shift)
            try:
                terminal = run(*bound)
                by_scale["difference"].append(
                    capture(member, terminal.envelope, scale="difference")
                )
                by_scale["percent"].append(capture(member, terminal.envelope, scale="percent"))
            finally:
                _close_parity_binding(bound)
        batches[ingress] = by_scale

    for scale in ("difference", "percent"):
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


_HISTORY = CupedCovariateBinding(
    name="history", property="pre_revenue", source="events", kind="continuous"
)
_CUPED_HISTORY = Method.cuped(covariates=_HISTORY)
_BARE_HISTORY = Method.cuped(covariates=CupedCovariate(name="history", kind="continuous"))


def _cuped_envelope(ingress, experiment_id, *, method, run_options=None, **options):
    """Run one replication source whose revenue decision method is *method*."""
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    bound = build_replication_source(ingress, experiment_id, shift=1.0, method=method, **options)
    try:
        return run(*bound, **(run_options or {})).envelope
    finally:
        _close_parity_binding(bound)


def _cuped_capture(envelope, experiment_id, method):
    from increment.synthesis import capture

    member = _member(experiment_id, metric="revenue", method=method)
    return capture(member, envelope, scale="difference")


@pytest.mark.integration
def test_named_covariate_cuped_capture_matches_across_ingresses():
    from increment.kernel.contracts import scalar_cuped_config_hash
    from tests.capability_consumers_auxiliary import assert_expected

    records = {
        ingress: _cuped_capture(
            _cuped_envelope(ingress, "cuped-a", method=_CUPED), "cuped-a", _CUPED
        )
        for ingress in REPLICATION_INGRESSES
    }
    reference = records["from_unit_summary"]
    for ingress, record in records.items():
        assert record.binding is not None
        identity = record.binding.identity
        assert (identity.estimator_id, identity.key.method_role) == ("randomized.cuped", "decision")
        assert identity.method_config_hash == scalar_cuped_config_hash(
            CupedCovariate(name="pre_revenue", kind="continuous")
        )
        assert (record.n_control, record.n_treat) == (200, 200)
        assert [record.y, record.se] == pytest.approx([reference.y, reference.se], rel=1e-9)
        assert_expected("cuped_replication_synthesis", ingress, kind="supported", stage="capture")


@pytest.mark.integration
@allow_warning_codes(_IMBALANCE)
def test_flagged_covariate_balance_withholds_that_members_interval_on_every_ingress():
    from increment.synthesis import synthesize
    from tests.capability_consumers_auxiliary import assert_expected

    balanced = _cuped_capture(
        _cuped_envelope("from_unit_summary", "cuped-b", method=_CUPED), "cuped-b", _CUPED
    )
    for ingress in REPLICATION_INGRESSES:
        envelope = _cuped_envelope(ingress, "cuped-a", method=_CUPED, pre_shift=1.0)
        shifted = _cuped_capture(envelope, "cuped-a", _CUPED)
        assert _IMBALANCE in {advisory.code for advisory in shifted.advisories}, ingress
        records = (shifted, balanced)
        result = synthesize(_exchangeable(records), records)
        assert [(item.code, dict(item.context)) for item in result.qualifications] == [
            (
                "synthesis.interval_not_qualified",
                {"reason": "covariate_imbalance", "experiment_id": "cuped-a"},
            )
        ], ingress
        assert_expected(
            "cuped_replication_synthesis",
            f"{ingress}_imbalance",
            kind="supported",
            code=_IMBALANCE,
            stage="capture",
        )


@pytest.mark.integration
@pytest.mark.parametrize("ingress", CUPED_REPLICATION_ALIAS_INGRESSES)
def test_alias_bound_cuped_captures_under_its_binding_and_refuses_a_bare_declaration(ingress):
    from increment.errors import InvalidRequestError
    from increment.kernel.contracts import scalar_cuped_config_hash
    from tests.capability_consumers_auxiliary import assert_expected, assert_refusal

    envelope = _cuped_envelope(ingress, "cuped-a", method=_CUPED_HISTORY)
    record = _cuped_capture(envelope, "cuped-a", _CUPED_HISTORY)
    assert record.binding is not None
    assert record.binding.identity.method_config_hash == scalar_cuped_config_hash(_HISTORY)
    assert_expected("cuped_replication_synthesis", f"{ingress}_alias", kind="supported")
    with pytest.raises(InvalidRequestError) as caught:
        _cuped_capture(envelope, "cuped-a", _BARE_HISTORY)
    assert_refusal(
        "cuped_replication_synthesis", f"{ingress}_alias_bare", caught.value, stage="capture"
    )


@pytest.mark.integration
@allow_declared_overrides
def test_bare_call_wide_override_of_an_alias_runs_with_the_binding_on_definitions():
    from increment.kernel.contracts import scalar_cuped_config_hash
    from tests.capability_consumers_auxiliary import assert_expected

    envelope = _cuped_envelope(
        "from_definitions",
        "cuped-a",
        method=_CUPED_HISTORY,
        run_options={"decision_method": _BARE_HISTORY},
    )
    record = _cuped_capture(envelope, "cuped-a", _CUPED_HISTORY)
    assert record.binding is not None
    assert record.binding.identity.method_config_hash == scalar_cuped_config_hash(_HISTORY)
    assert_expected(
        "cuped_replication_synthesis", "from_definitions_alias_override", kind="supported"
    )


@pytest.mark.integration
def test_bare_call_wide_override_of_an_alias_refuses_on_artifacts():
    from increment.errors import CodedError
    from tests.capability_consumers_auxiliary import assert_refusal

    with pytest.raises(CodedError) as caught:
        _cuped_envelope(
            "from_unit_day_artifact",
            "cuped-a",
            method=_CUPED_HISTORY,
            run_options={"decision_method": _BARE_HISTORY},
        )
    assert_refusal(
        "cuped_replication_synthesis",
        "from_unit_day_artifact_alias_override",
        caught.value,
        stage="read",
    )


@pytest.mark.integration
@pytest.mark.parametrize("ingress", sorted(CUPED_REPLICATION_UNNAMED_COVARIATES))
def test_cuped_run_without_a_covariate_name_refuses_a_named_declaration(ingress):
    from increment.errors import InvalidRequestError
    from tests.capability_consumers_auxiliary import assert_expected

    if ingress == "from_definitions":
        envelope = _cuped_envelope(ingress, "cuped-a", method=Method.cuped())
    else:
        envelope = _cuped_envelope(ingress, "cuped-a", method=_CUPED, anonymous_moments=True)
    with pytest.raises(InvalidRequestError) as caught:
        _cuped_capture(envelope, "cuped-a", _CUPED)
    assert caught.value.code == "synthesis.target_mismatch"
    assert caught.value.context["reason"] == "covariate_not_named"
    assert_expected(
        "cuped_replication_synthesis",
        f"{ingress}_unnamed_covariate",
        kind=CUPED_REPLICATION_UNNAMED_COVARIATES[ingress],
        stage="capture",
    )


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
    "summary_row": _STRING,
    "cautions": _STRING,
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


def _documented_frame_columns() -> list[str]:
    """Column order of the "Combined experiment results" table in the result-fields reference."""
    reference = (Path(__file__).parents[1] / "docs/reference/result-fields.md").read_text()
    section = reference.split("\n## Combined experiment results\n", 1)[1].split("\n## ", 1)[0]
    first_cells = [line.split("|")[1] for line in section.splitlines() if line.startswith("| `")]
    return [name for cell in first_cells for name in re.findall(r"`([^`]+)`", cell)]


def test_frame_rows_follow_records_then_combined_rows():
    from increment.synthesis import synthesize

    result = synthesize(*_difference_runs(_QUALIFIED, (200, 200, 200)))
    mean, prediction = result.mean, result.prediction
    assert None not in (mean.lower, mean.upper, prediction.lower, prediction.upper)
    assert (mean.lower, mean.upper) != (prediction.lower, prediction.upper)
    frame = _polars(result)
    assert frame.columns == _documented_frame_columns()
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
    roster = _roster(*members).model_copy(update={"model": "exchangeable", "scale": "percent"})
    records = [
        capture(member, _terminal(member.experiment_id, effect=effect), scale="percent")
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
def test_percent_display_bounds_match_the_readout_relative_interval():
    from increment import run
    from increment.estimation.results import LiftEstimate
    from increment.synthesis import capture, synthesize
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    member = _member("synth-a").model_copy(update={"metric": "revenue"})
    bound = build_replication_source("from_unit_summary", member.experiment_id, shift=2.0)
    try:
        terminal = run(*bound)
        record = capture(member, terminal.envelope, scale="percent")
        readout = next(row for row in terminal.readout() if row.metric == "revenue")
    finally:
        _close_parity_binding(bound)
    assert isinstance(readout, LiftEstimate) and readout.lift is not None
    lift = readout.lift
    roster = _roster(member).model_copy(update={"scale": "percent"})
    row = _polars(synthesize(roster, (record,))).row(0, named=True)
    assert (row["display_lower"], row["display_upper"]) == pytest.approx(
        (lift.lb, lift.ub), rel=1e-9
    )


def _one_monitored_result():
    """Two experiments combined: checkout-a at one fixed look, checkout-b monitored."""
    from increment.synthesis import capture, synthesize
    from tests.test_replication_evidence import _analyzed, _units

    members = (_member("checkout-a"), _member("checkout-b"))
    monitored = _analyzed(
        _units("mean"), "mean", inference="asymptotic_mean", experiment_id="checkout-b"
    )
    records = (
        capture(members[0], _terminal("checkout-a"), scale="difference"),
        capture(members[1], monitored, scale="difference"),
    )
    return synthesize(_roster(*members), records)


def test_monitored_experiments_are_named_in_a_caution():
    result = _one_monitored_result()
    named = [caution for caution in result.cautions if caution.code == "synthesis.monitored"]
    assert [caution.context["experiment_ids"] for caution in named] == [("checkout-b",)]


def test_a_saved_result_with_a_monitored_record_round_trips():
    from increment.synthesis import SynthesisResult

    result = _one_monitored_result()
    saved = result.to_json()
    records = json.loads(saved)["records"]
    assert [record.get("monitored") for record in records] == [None, True]
    reopened = SynthesisResult.from_json(saved)
    assert reopened == result
    assert reopened.to_json() == saved
