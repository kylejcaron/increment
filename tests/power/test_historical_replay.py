"""Dated retention planning, native decisions, and the two replay laws."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Literal, cast

import numpy as np
import pytest

from increment import from_frame, run
from increment.errors import InvalidRequestError
from increment.estimation import binomial_rr
from increment.estimation.engine import Method
from increment.estimation.results import LiftEstimate
from increment.frame import MetricSpec
from increment.power import Baseline
from increment.semantics.models import AnalysisPlan
from increment.workflows import (
    RetentionCohort,
    RetentionReplayPlan,
    RetentionUnit,
    planning_baseline,
    replay_retention_plan,
)

_JAN_1 = date(2025, 1, 1)
_FEB_1 = date(2025, 2, 1)


def _units(prefix, exposure, n_control, x_control, n_treatment, x_treatment):
    return tuple(
        RetentionUnit(
            unit_id=f"{prefix}-{arm}-{i}",
            arm=arm,
            exposure_date=exposure,
            return_dates=(exposure + timedelta(days=2), exposure + timedelta(days=7))
            if i < events
            else (exposure + timedelta(days=14),),
        )
        for arm, total, events in (
            ("control", n_control, x_control),
            ("treatment", n_treatment, x_treatment),
        )
        for i in range(total)
    )


def _seal(cohort_id, units, *, start=_JAN_1, end=None, watermark=None, roster_revision="r1"):
    return RetentionCohort.seal(
        units,
        cohort_id=cohort_id,
        exposure_start=start,
        exposure_end=end or start,
        watermark=watermark or start + timedelta(days=14),
        day_boundary="UTC",
        roster_revision=roster_revision,
        metric_revision="retention-v1",
    )


def _plan(
    *,
    n_control: int = 20,
    n_treatment: int = 20,
    alternative: Literal["greater", "less", "two-sided"] = "greater",
    alpha: float = 0.05,
    draws: int = 4_000,
) -> RetentionReplayPlan:
    return RetentionReplayPlan(
        band=(7, 14),
        n_control=n_control,
        n_treatment=n_treatment,
        alternative=alternative,
        alpha=alpha,
        relative_lift=0.5,
        target_power=0.55,
        seed=532,
        draws=draws,
    )


def test_inclusive_maturity_keeps_roster_and_counts_any_in_band_return():
    jan_2, jan_3 = _JAN_1 + timedelta(days=1), _JAN_1 + timedelta(days=2)
    jan_15 = date(2025, 1, 15)
    units = (
        RetentionUnit("early-and-in-band", "control", _JAN_1, (jan_3, date(2025, 1, 8))),
        RetentionUnit("at-exclusive-end", "control", _JAN_1, (jan_15,)),
        RetentionUnit("mature-with-unknown", "control", jan_2, None),
        RetentionUnit("not-yet-mature", "treatment", jan_3, ()),
    )
    evaluation = _seal("empty", (), start=_FEB_1)
    snapshots = (
        _seal("pilot", units, end=jan_3, watermark=jan_15),
        _seal("pilot", reversed(units), end=jan_3, watermark=datetime(2025, 1, 16, tzinfo=UTC)),
        _seal(
            "pilot",
            units[:1] + units[2:],
            end=jan_3,
            watermark=datetime(2025, 1, 15, tzinfo=UTC),
        ),
    )
    for pilot in snapshots[:2]:
        report = replay_retention_plan(pilot, evaluation, plan=_plan())
        control, treatment = report.pilot.control, report.pilot.treatment
        assert (control.assigned, control.mature, control.unknown, control.returns) == (3, 3, 1, 1)
        assert (treatment.assigned, treatment.mature, treatment.returns) == (1, 0, 0)
        assert report.pilot.last_complete_day == jan_15
        assert report.evaluation.control.assigned == report.evaluation.treatment.assigned == 0
        assert report.observed.rejected is report.sharp_null is report.bernoulli_alternative is None
        assert report.unavailable_reasons == (
            "retention_replay.immature_units",
            "retention_replay.unknown_outcomes",
            "estimation.binomial.invalid_counts",
        )
    assert snapshots[0].extract_hash == snapshots[1].extract_hash
    earlier = replay_retention_plan(snapshots[2], evaluation, plan=_plan())
    assert earlier.pilot.last_complete_day == date(2025, 1, 14)
    assert earlier.pilot.control.mature == 1


def test_missing_pandas_watermark_refuses_with_cutoff_code():
    import pandas as pd

    with pytest.raises(InvalidRequestError) as raised:
        _seal("missing-watermark", (), watermark=cast("datetime", pd.NaT))
    assert raised.value.code == "retention_replay.cutoff"


def test_sharp_null_preserves_total_returns_and_arm_sizes():
    pilot = _seal("pilot", _units("pilot", _JAN_1, 5, 0, 0, 0))
    evaluation = _seal("evaluation", _units("evaluation", _FEB_1, 2, 1, 2, 1), start=_FEB_1)
    plan = _plan(n_control=2, n_treatment=2, alpha=0.1, draws=12_000)
    report = replay_retention_plan(pilot, evaluation, plan=plan)
    assert report.sharp_null is not None
    # With two returns among four units, just one of six assignments gives both
    # returns to treatment. Only that assignment rejects at alpha=0.1.
    assert report.sharp_null.draws == plan.draws
    assert report.sharp_null.rejection_rate == pytest.approx(1 / 6, abs=0.015)


def test_fixed_binary_count_decisions_equal_native_readout_on_small_lattice():
    pilot = _seal("pilot", _units("pilot", _JAN_1, 5, 0, 0, 0))
    plan = _plan(n_control=3, n_treatment=4, alpha=0.2, alternative="two-sided", draws=1)
    for x_c in range(4):
        for x_t in range(5):
            units = _units("evaluation", _FEB_1, 3, x_c, 4, x_t)
            evaluation = _seal("evaluation", units, start=_FEB_1)
            observed = replay_retention_plan(pilot, evaluation, plan=plan).observed
            interval = binomial_rr.confidence_interval(
                x_c, 3, x_t, 4, alpha=plan.alpha, alternative=plan.alternative
            )
            assert observed.rejected is (interval.p_value_null < plan.alpha)


def _panel(units, last_complete_day, plan):
    import pandas as pd

    rows = []
    for unit in units:
        events = unit.return_dates or ()
        for day in sorted({unit.exposure_date, *events}):
            rows.append(
                {
                    "user_id": unit.unit_id,
                    "variant": unit.arm,
                    "day": day,
                    "exposed": unit.exposure_date,
                    "returned": int(day in events),
                }
            )
    return from_frame(
        pd.DataFrame(rows),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed",
        control="control",
        plan=AnalysisPlan(alpha=plan.alpha, alternative=plan.alternative, primary="returned"),
        observation_end=last_complete_day,
        metrics=[
            MetricSpec(
                name="returned",
                type="retention",
                threshold_days=(7, 14),
                decision_method=Method(name="unadjusted", conversion_inference="finite_sample"),
            )
        ],
    )


@pytest.mark.slow
def test_unresolved_required_size_keeps_other_retention_results():
    pilot = _seal("pilot", _units("pilot", _JAN_1, 20, 8, 8, 8))
    evaluation = _seal("evaluation", _units("evaluation", _FEB_1, 20, 8, 20, 12), start=_FEB_1)
    # This target straddles the finite-sample solver's power enclosure at its search limit.
    plan = _plan(draws=20).model_copy(update={"target_power": 0.8})
    larger_lift = replay_retention_plan(pilot, evaluation, plan=plan)
    small_lift = replay_retention_plan(
        pilot, evaluation, plan=plan.model_copy(update={"relative_lift": 0.02})
    )

    assert small_lift.required is None
    assert small_lift.unavailable_reasons == ("power.binomial_probability_unresolved",)
    assert small_lift.observed == larger_lift.observed
    assert small_lift.observed.relative_lift == pytest.approx(0.5)
    assert small_lift.sharp_null == larger_lift.sharp_null
    assert small_lift.sharp_null is not None
    assert small_lift.achieved is not None and small_lift.achieved.n_total == 40
    assert small_lift.achieved.power == pytest.approx(0.041909864977087465)
    assert small_lift.treatment_risk == pytest.approx(0.408)
    assert small_lift.bernoulli_alternative is not None


@pytest.mark.integration
@pytest.mark.slow
def test_bounded_replay_matches_panel_baseline_native_readout_and_planning_power():
    pilot_units = _units("pilot", _JAN_1, 20, 8, 8, 8)
    evaluation_units = _units("evaluation", _FEB_1, 20, 8, 20, 12)
    pilot = _seal("pilot", pilot_units)
    evaluation = _seal("evaluation", evaluation_units, start=_FEB_1)
    plan = _plan()
    report = replay_retention_plan(pilot, evaluation, plan=plan)
    pilot_experiment, pilot_reader = _panel(pilot_units, pilot.last_complete_day, plan)
    eval_experiment, eval_reader = _panel(evaluation_units, evaluation.last_complete_day, plan)
    try:
        baseline = planning_baseline(pilot_experiment, pilot_reader, "returned")
        (row,) = run(eval_experiment, eval_reader).readout()
    finally:
        pilot_reader.close()
        eval_reader.close()

    assert report.baseline is not None and isinstance(baseline, Baseline)
    assert report.baseline.metric_type == baseline.metric_type == "retention"
    assert report.baseline.mean == pytest.approx(baseline.mean)
    assert report.baseline.var == pytest.approx(baseline.var)
    assert report.baseline.mean == pytest.approx(0.4)
    assert report.treatment_risk == pytest.approx(0.6)
    assert isinstance(row, LiftEstimate) and row.binomial_set is not None
    counts = row.binomial_set
    assert (counts.x_c, counts.n_c, counts.x_t, counts.n_t) == (8, 20, 12, 20)
    assert report.observed.relative_lift == pytest.approx(0.5)
    assert report.observed.p_value == pytest.approx(row.p_value())
    assert report.observed.rejected is row.stat_sig()
    assert (report.pilot.extract_hash, report.evaluation.extract_hash) == (
        pilot.extract_hash,
        evaluation.extract_hash,
    )
    assert report.plan == plan
    assert report.required is not None and report.required.power >= plan.target_power
    assert report.achieved is not None and report.achieved.n_total == 40
    assert report.achieved.power_basis == "exact"
    assert report.observed.attempts == 1
    assert report.sharp_null is not None and report.bernoulli_alternative is not None
    assert report.achieved.power == pytest.approx(
        report.bernoulli_alternative.rejection_rate, abs=0.02
    )
    assert report.alternative_power_agrees is True
    assert report.availability_passes is True
    for simulated in (report.sharp_null, report.bernoulli_alternative):
        assert simulated.draws == plan.draws
        assert simulated.unavailable == 0
        assert simulated.rejection_mcse == pytest.approx(
            np.sqrt(simulated.rejection_rate * (1 - simulated.rejection_rate) / plan.draws)
        )
        assert simulated.unavailable_interval.upper > 0.0


def test_replay_refuses_edit_overlap_and_revision_mismatch_before_calculation():
    pilot = _seal("pilot", _units("pilot", _JAN_1, 5, 2, 0, 0))
    units = _units("evaluation", _FEB_1, 2, 1, 2, 1)
    evaluation = _seal("evaluation", units, start=_FEB_1)
    cases = (
        (replace(evaluation, units=units[:-1]), "retention_replay.seal_mismatch"),
        (
            _seal(
                "evaluation",
                (replace(units[0], unit_id=pilot.units[0].unit_id), *units[1:]),
                start=_FEB_1,
            ),
            "retention_replay.reused_units",
        ),
        (
            _seal("evaluation", units, start=_FEB_1, roster_revision="r2"),
            "retention_replay.revision_mismatch",
        ),
        (
            _seal("early", _units("early", _JAN_1, 2, 1, 2, 1)),
            "retention_replay.period_overlap",
        ),
        (pilot, "retention_replay.reused_cohort"),
    )
    for candidate, code in cases:
        with pytest.raises(InvalidRequestError) as err:
            replay_retention_plan(pilot, candidate, plan=_plan())
        assert err.value.code == code
    with pytest.raises(InvalidRequestError) as err:
        _seal("evaluation", (*units, units[0]), start=_FEB_1)
    assert err.value.code == "retention_replay.duplicate_unit"
    with pytest.raises(InvalidRequestError) as err:
        _seal("evaluation", units, start=_FEB_1, watermark=_FEB_1 + timedelta(days=13))
    assert err.value.code == "retention_replay.post_cut_return"


def test_infeasible_alternative_refuses_but_zero_pilot_risk_preserves_actual_decision():
    evaluation = _seal("evaluation", _units("evaluation", _FEB_1, 2, 1, 2, 1), start=_FEB_1)
    plan = _plan(n_control=2, n_treatment=2, draws=100)
    infeasible = _seal("pilot", _units("pilot", _JAN_1, 5, 4, 0, 0))
    with pytest.raises(InvalidRequestError) as err:
        replay_retention_plan(infeasible, evaluation, plan=plan)
    assert err.value.code == "power.bounded_metric.rate_above_one"
    assert err.value.context["implied_rate"] == pytest.approx(1.2)
    zero = _seal("pilot", _units("pilot", _JAN_1, 5, 0, 0, 0))
    report = replay_retention_plan(zero, evaluation, plan=plan)
    assert report.observed.rejected is False
    assert report.sharp_null is not None and report.sharp_null.draws == plan.draws
    assert report.required is report.achieved is report.bernoulli_alternative is None
    assert report.unavailable_reasons == ("power.baseline.mean",)


def test_unknown_evaluation_outcome_withholds_only_its_decision_and_null_replay():
    pilot = _seal("pilot", _units("pilot", _JAN_1, 5, 2, 0, 0))
    units = _units("evaluation", _FEB_1, 2, 1, 2, 1)
    plan = _plan(n_control=2, n_treatment=2, draws=100)
    complete = replay_retention_plan(pilot, _seal("evaluation", units, start=_FEB_1), plan=plan)
    partial = _seal(
        "evaluation", (*units[:-1], replace(units[-1], return_dates=None)), start=_FEB_1
    )
    report = replay_retention_plan(pilot, partial, plan=plan)
    assert report.observed.unavailable_reason == "retention_replay.unknown_outcomes"
    assert report.sharp_null is report.availability_passes is None
    assert report.baseline is not None and report.baseline.mean == pytest.approx(0.4)
    assert report.required == complete.required and report.achieved == complete.achieved
    assert report.bernoulli_alternative is not None
    assert report.bernoulli_alternative == complete.bernoulli_alternative


def test_unknown_pilot_treatment_outcome_does_not_withhold_control_based_planning():
    units = _units("pilot", _JAN_1, 5, 2, 1, 0)
    pilot = _seal("pilot", (*units[:-1], replace(units[-1], return_dates=None)))
    evaluation = _seal("evaluation", _units("evaluation", _FEB_1, 2, 1, 2, 1), start=_FEB_1)
    report = replay_retention_plan(
        pilot, evaluation, plan=_plan(n_control=2, n_treatment=2, draws=100)
    )
    assert report.unavailable_reasons == ("retention_replay.unknown_outcomes",)
    assert report.observed.relative_lift == pytest.approx(0)
    assert report.sharp_null is not None and report.bernoulli_alternative is not None
    assert report.availability_passes is not None
