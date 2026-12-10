"""Tests for Estimate/LiftEstimate - log_mean/log_se (Estimate) and
abs_diff/abs_se (LiftEstimate) fields, plus the behavioral contracts on the
value objects themselves: ``excludes()`` boundary semantics, the symmetric
z-quantile interval width, and numeric fidelity through ``to_frame``.

The field tests pin the schema contract (defaults, settability, frozen
immutability, and - the load-bearing claim - invisibility of
`Estimate`-level fields to every `to_frame` path); ``infer_lift`` populates
log_mean/log_se and ``estimate_lift`` populates abs_diff/abs_se - see
tests/estimation/test_inference.py and test_engine.py.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from scipy.stats import norm as _norm
from scipy.stats import t as _t

from increment import from_frame
from increment.breakout.projection import to_frame
from increment.errors import CodedError, InvalidRequestError
from increment.estimation.results import (
    BINOMIAL_METHOD,
    BinomialConfidenceSet,
    Estimate,
    LiftEstimate,
)
from tests.analysis_factory import view_readout


@pytest.mark.integration
def test_private_saved_collection_decode_names_promised_route_in_fresh_process():
    import subprocess
    import sys

    payload = json.dumps(
        {
            "kind": "increment.readout",
            "schema_version": 2,
            "collection": "LiftEstimates",
            "row_model": "LiftEstimate",
            "rows": [],
            "metadata": None,
        }
    )
    script = """
import json
import sys
from increment.errors import CodedError
from increment.estimation.readout_types import ReadoutResults
try:
    ReadoutResults.model_validate_json(sys.argv[1])
except CodedError as error:
    print(json.dumps({"code": error.code, "context": dict(error.context), "reason": str(error)}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, payload],
        check=True,
        capture_output=True,
        text=True,
    )
    refusal = json.loads(result.stdout)
    assert refusal["code"] == "readout.serialization.model_mismatch"
    assert refusal["context"]["collection"] == "LiftEstimates"
    assert refusal["context"]["route"] == "increment.results.ReadoutResults"
    assert "increment.results.ReadoutResults" in refusal["reason"]


def test_result_deserialization_rejects_unknown_alternative():
    from increment.estimation.inference import infer_lift

    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.1,
        se_t=0.05,
        se_c=0.05,
        alpha=0.05,
    )
    payload = row.model_dump()
    payload["alternative"] = "typo"
    with pytest.raises(InvalidRequestError) as raised:
        LiftEstimate.model_validate(payload)
    assert raised.value.code == "estimation.binomial.unknown_alternative"
    assert raised.value.context["alternative"] == "typo"


def test_lift_model_copy_freezes_updated_reason_context():
    from increment.estimation.inference import infer_lift

    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.1,
        se_t=0.05,
        se_c=0.05,
        alpha=0.05,
    )
    copied = row.model_copy(update={"failure_context": {"nested": {"values": [1, 2]}}})
    context = cast(Any, copied.failure_context)
    assert context["nested"]["values"] == (1, 2)
    with pytest.raises(TypeError):
        context["nested"]["values"] = (3,)


def test_open_bound_conversion_greater_direction_opens_the_upper_side():
    from increment.estimation.inference import infer_lift
    from increment.estimation.results import open_bound_from_two_sided_at_target

    target_alpha = 0.6
    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.30 - 0.10,
        se_t=0.05,
        se_c=0.04,
        alpha=target_alpha / 2.0,
        alternative="greater",
    )
    assert row.require_lift().alpha == pytest.approx(target_alpha)
    assert row.require_lift().level == pytest.approx(1.0 - target_alpha)

    converted = open_bound_from_two_sided_at_target(row)

    # The converted bound is the target_alpha quantile of the sampling
    # Normal reference: 1 - target_alpha sits above it.
    lift = row.require_lift()
    converted_lift = converted.require_lift()
    assert lift.log_mean is not None and lift.log_se is not None
    assert converted_lift.lb == pytest.approx(
        math.expm1(lift.log_mean + _norm.ppf(target_alpha) * lift.log_se), abs=1e-12
    )
    assert converted.require_lift().ub is None
    assert converted.require_lift().open_side == "upper"
    assert converted.require_lift().alpha == pytest.approx(target_alpha)


def test_open_bound_conversion_less_direction_opens_the_lower_side():
    from increment.estimation.inference import infer_lift
    from increment.estimation.results import open_bound_from_two_sided_at_target

    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.10 - 0.30,
        se_t=0.05,
        se_c=0.04,
        alpha=0.025,
        alternative="less",
    )
    converted = open_bound_from_two_sided_at_target(row)
    lift = row.require_lift()
    assert lift.log_mean is not None and lift.log_se is not None
    assert converted.require_lift().lb is None
    assert converted.require_lift().open_side == "lower"
    assert converted.require_lift().ub == pytest.approx(
        math.expm1(lift.log_mean + _norm.ppf(0.95) * lift.log_se), rel=1e-14
    )


def test_open_bound_conversion_is_noop_for_two_sided():
    from increment.estimation.inference import infer_lift
    from increment.estimation.results import open_bound_from_two_sided_at_target

    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.30 - 0.10,
        se_t=0.05,
        se_c=0.04,
        alpha=0.05,
        alternative="two-sided",
    )

    assert open_bound_from_two_sided_at_target(row) == row


def test_directional_fcr_reissues_sampling_with_stored_mixture_posterior():
    from increment.estimation.inference import infer_lift
    from increment.estimation.priors import StudentTPrior
    from increment.estimation.results import open_bound_from_two_sided_at_target

    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.30,
        se_t=0.05,
        se_c=0.04,
        prior=StudentTPrior(nu=4, scale=0.1),
        alpha=0.025,
        alternative="greater",
    )
    expected_p = row.p_value()
    posterior = (row.posterior_model, row.posterior_prob_favorable, row.prior_spec)
    converted = open_bound_from_two_sided_at_target(row)

    assert converted.p_value() == expected_p
    assert converted.require_lift().ub is None
    assert converted.require_lift().open_side == "upper"
    assert (
        converted.posterior_model,
        converted.posterior_prob_favorable,
        converted.prior_spec,
    ) == posterior


def test_open_side_rejects_alternative_mismatch():
    with pytest.raises(InvalidRequestError) as exc_info:
        LiftEstimate(
            metric="m",
            group_id="t",
            estimand="itt",
            method="unadjusted",
            method_role="decision",
            inference="fixed",
            alternative="two-sided",
            scale="log",
            value_scale="relative",
            null_lift=0.0,
            lift=Estimate(
                value=0.1,
                lb=0.05,
                ub=None,
                level=0.95,
                alpha=0.05,
                open_side="upper",
            ),
        )
    assert exc_info.value.code == "estimation.results.lift.open_side_alternative_mismatch"


def test_open_side_round_trips_with_explicit_unbounded_endpoint():
    estimate = Estimate(
        value=0.1,
        lb=0.05,
        ub=None,
        level=0.95,
        alpha=0.05,
        open_side="upper",
    )

    dumped = estimate.model_dump()
    restored = Estimate.model_validate_json(estimate.model_dump_json())

    assert dumped["open_side"] == "upper"
    assert dumped["ub"] is None
    assert restored == estimate


def test_closed_interval_serialization_adds_null_open_side():
    estimate = Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95)

    assert estimate.model_dump()["open_side"] is None


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        (
            {"lb": None, "ub": None, "open_side": "upper"},
            "estimation.results.estimate.open_side_needs_calibrated_bound",
        ),
        (
            {"lb": 0.05, "ub": 0.15, "open_side": "upper"},
            "estimation.results.estimate.open_side_bound_must_be_none",
        ),
    ],
)
def test_open_side_rejects_invalid_bound_shapes(kwargs, code):
    with pytest.raises(InvalidRequestError) as exc_info:
        Estimate(value=0.1, level=0.95, **kwargs)
    assert exc_info.value.code == code


def test_open_side_excludes_uses_only_the_calibrated_bound():
    lower_open = Estimate(value=-0.1, lb=None, ub=-0.05, level=0.95, alpha=0.05, open_side="lower")
    upper_open = Estimate(value=0.1, lb=0.05, ub=None, level=0.95, alpha=0.05, open_side="upper")

    assert lower_open.excludes() is True
    assert upper_open.excludes() is True
    assert lower_open.excludes(-0.05) is False
    assert upper_open.excludes(0.05) is False


def test_open_bound_conversion_recovers_the_original_posterior():
    from increment.estimation.inference import infer_lift
    from increment.estimation.results import open_bound_from_two_sided_at_target

    row = infer_lift(
        metric="m",
        group_id="t",
        method="unadjusted",
        method_role="decision",
        log_rr=0.30 - 0.10,
        se_t=0.05,
        se_c=0.04,
        alpha=0.025,
        alternative="greater",
    )
    converted = open_bound_from_two_sided_at_target(row)

    # Conversion changes only the sampling interval shape, preserving the
    # sampling p-value and keeping the absent posterior absent.
    assert converted.prob_beyond(0.10) is None
    assert row.prob_beyond(0.10) is None
    assert converted.p_value() == pytest.approx(row.p_value(), rel=1e-14)
    assert converted.posterior_available is None


@pytest.mark.slow
def test_open_bound_conversion_preserves_always_valid_boundary():
    from fractions import Fraction

    from increment.estimation.results import open_bound_from_two_sided_at_target
    from increment.estimation.sequential_runtime import estimate_sequential
    from tests.sequential_cases import registered_bernoulli

    snapshot, policy = registered_bernoulli(alternative="greater", alpha=Fraction(1, 40))
    row = estimate_sequential(snapshot, policy).results[0]
    converted = open_bound_from_two_sided_at_target(row)
    assert converted is row
    assert converted.require_sequential_result().bounds.alpha == Fraction(1, 40)
    assert converted.require_sequential_result().bounds.alternative == "greater"
    assert converted.require_lift().open_side == "upper"


class TestEstimateLogFields:
    def test_default_none(self):
        est = Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95)
        assert est.log_mean is None
        assert est.log_se is None

    def test_settable(self):
        est = Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95, log_mean=0.0953, log_se=0.02)
        assert est.log_mean == 0.0953
        assert est.log_se == 0.02

    def test_frozen(self):
        est = Estimate(value=0.1, log_mean=0.0953)
        with pytest.raises((TypeError, ValueError)):
            est.log_mean = 0.5  # ty: ignore[invalid-assignment]  # proving frozen at runtime

    def test_no_interval_required(self):
        """log_mean/log_se are independent of the lb/ub-requires-level pairing."""
        est = Estimate(value=0.1, log_mean=0.0953, log_se=0.02)
        assert est.lb is None
        assert est.ub is None

    def test_invisible_to_to_frame(self):
        """log_mean/log_se on a nested Estimate never appear as to_frame columns;
        to_frame only ever reads value/lb/ub off the Estimate-typed field."""
        estimates = [
            LiftEstimate(
                metric="rev",
                group_id="treatment",
                method="unadjusted",
                method_role="decision",
                lift=Estimate(
                    value=0.1, lb=0.05, ub=0.15, level=0.95, log_mean=0.0953, log_se=0.02
                ),
            )
        ]
        frame = to_frame(estimates)
        assert "log_mean" not in frame.columns
        assert "log_se" not in frame.columns


class TestLiftEstimateAbsFields:
    def test_default_none(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95),
        )
        assert est.abs_diff is None
        assert est.abs_se is None
        assert est.null_abs is None
        assert est.abs_lb is None
        assert est.abs_ub is None

    def test_settable(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95),
            abs_diff=2.0,
            abs_se=0.4,
            null_abs=-0.01,
            abs_lb=1.2,
            abs_ub=2.8,
        )
        assert est.abs_diff == 2.0
        assert est.abs_se == 0.4
        assert est.null_abs == -0.01
        assert est.abs_lb == 1.2
        assert est.abs_ub == 2.8

    def test_frozen(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1),
            abs_diff=2.0,
        )
        with pytest.raises((TypeError, ValueError)):
            est.abs_diff = 9.0  # ty: ignore[invalid-assignment]  # proving frozen at runtime

    def test_visible_as_to_frame_columns(self):
        """Dataframes preserve numeric additive estimates, bounds, and nulls."""
        estimates = [
            LiftEstimate(
                metric="rev",
                group_id="treatment",
                method="unadjusted",
                method_role="decision",
                lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95),
                abs_diff=2.0,
                abs_se=0.4,
                null_abs=-0.01,
                abs_lb=1.2,
                abs_ub=2.8,
            )
        ]
        frame = to_frame(estimates)
        assert isinstance(frame, pd.DataFrame)

        assert frame["abs_diff"].iloc[0] == 2.0
        assert frame["abs_se"].iloc[0] == 0.4
        assert frame["null_abs"].iloc[0] == -0.01
        assert frame["abs_lb"].iloc[0] == 1.2
        assert frame["abs_ub"].iloc[0] == 2.8


@pytest.mark.parametrize("field", ["abs_diff", "abs_se", "null_abs", "abs_lb", "abs_ub"])
def test_nonfinite_absolute_sidecars_are_rejected(field: str) -> None:
    kwargs: dict[str, Any] = {field: math.nan}
    with pytest.raises(InvalidRequestError) as raised:
        LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1),
            **kwargs,
        )
    assert raised.value.code == "model.field.nonfinite"


@pytest.mark.parametrize("bad_null_lift", [math.nan, math.inf, -math.inf])
def test_nonfinite_null_lift_is_rejected(bad_null_lift: float) -> None:
    with pytest.raises(InvalidRequestError) as raised:
        LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1),
            null_lift=bad_null_lift,
        )
    assert raised.value.code == "model.field.nonfinite"


def test_default_null_lift_still_zero() -> None:
    """Regression: omitting null_lift= is unaffected by the new Field
    constraint - the default still constructs and reads back as 0.0."""
    estimate = LiftEstimate(
        metric="rev",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=0.1),
    )
    assert estimate.null_lift == 0.0


def test_unavailable_absolute_sidecars_remain_nullable_in_frame() -> None:
    estimate = LiftEstimate(
        metric="rev",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=0.1),
    )
    frame = cast("pd.DataFrame", to_frame([estimate]))

    for field in ("abs_diff", "abs_se", "null_abs", "abs_lb", "abs_ub"):
        assert str(frame[field].dtype) == "Float64"
        assert frame[field].iloc[0] is pd.NA

    assert frame["reference_kind"].iloc[0] == "normal"
    assert str(frame["reference_df"].dtype) == "Float64"
    assert frame["reference_df"].iloc[0] is pd.NA


class TestLiftEstimateReferenceValidation:
    def _kwargs(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "metric": "rev",
            "group_id": "treatment",
            "method": "unadjusted",
            "method_role": "decision",
            "lift": Estimate(value=0.1),
        }
        base.update(overrides)
        return base

    @pytest.mark.parametrize("reference_df", [None, 0.0, -1.0, math.inf, math.nan])
    def test_constructor_rejects_t_without_finite_positive_df(self, reference_df):
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(**self._kwargs(reference_kind="t", reference_df=reference_df))
        assert exc_info.value.code == "estimation.results.lift.reference_df_required_for_t"

    @pytest.mark.parametrize("reference_kind", ["normal", "sequential"])
    def test_rejects_reference_df_for_a_non_t_reference(self, reference_kind):
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(**self._kwargs(reference_kind=reference_kind, reference_df=5.0))
        assert exc_info.value.code == "estimation.results.lift.reference_df_set_for_normal"

    def test_model_validate_rejects_dof_reference_df_mismatch(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate.model_validate(self._kwargs(dof=5.0, reference_kind="t", reference_df=8.0))
        assert exc_info.value.code == "estimation.results.lift.dof_reference_df_mismatch"

    @pytest.mark.parametrize(
        ("inference", "reference_kind"),
        [("always_valid", "normal"), ("fixed", "sequential")],
    )
    def test_rejects_inference_reference_mismatch(self, inference, reference_kind):
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(**self._kwargs(inference=inference, reference_kind=reference_kind))
        assert exc_info.value.code == "estimation.results.lift.inference_reference_kind_mismatch"

    def test_rejects_sequential_reference_with_legacy_dof(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(
                **self._kwargs(
                    inference="always_valid",
                    dof=5.0,
                    reference_kind="sequential",
                )
            )
        assert exc_info.value.code == "estimation.results.lift.dof_reference_df_mismatch"

    def test_model_validate_infers_t_reference_from_legacy_dof(self):
        from scipy.stats import t

        se = math.hypot(0.02, 0.02)
        log_rr = 2.1 * se
        critical = t.isf(0.025, 12)
        payload = self._kwargs(
            dof=12.0,
            lift=Estimate(
                value=math.expm1(log_rr),
                lb=math.expm1(log_rr - critical * se),
                ub=math.expm1(log_rr + critical * se),
                level=0.95,
                alpha=0.05,
                log_mean=log_rr,
                log_se=se,
            ),
        )
        before = payload.copy()
        est = LiftEstimate.model_validate(payload)
        assert est.reference_kind == "t"
        assert est.reference_df == 12.0
        assert payload == before
        legacy = est.model_copy()
        del legacy.__dict__["reference_kind"]
        del legacy.__dict__["reference_df"]
        restored = pickle.loads(pickle.dumps(legacy))
        assert restored.reference_kind == "t"
        assert restored.reference_df == 12.0
        p_value = restored.p_value()
        assert p_value == pytest.approx(2 * t.sf(2.1, 12))
        assert p_value > 0.05
        assert not restored.stat_sig()

    def test_legacy_sequential_label_requires_raw_checkpoint(self):
        from increment.errors import CapabilityError

        with pytest.raises(CapabilityError) as raised:
            LiftEstimate.model_validate(self._kwargs(inference="always_valid"))
        assert raised.value.code == "sequential.continuation.legacy"

    @pytest.mark.parametrize(
        "explicit",
        [{"reference_kind": "normal"}, {"reference_df": None}],
    )
    def test_explicit_reference_keys_suppress_legacy_dof_inference(self, explicit):
        payload = self._kwargs(dof=5.0, **explicit)
        before = payload.copy()
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate.model_validate(payload)
        assert exc_info.value.code == "estimation.results.lift.dof_reference_df_mismatch"
        assert payload == before

    def test_t_reference_round_trips_through_json(self):
        est = LiftEstimate(**self._kwargs(dof=5.0, reference_kind="t", reference_df=5.0))
        again = LiftEstimate.model_validate_json(est.model_dump_json())
        assert again == est
        assert again.model_dump()["reference_kind"] == "t"
        assert again.model_dump()["reference_df"] == 5.0


class TestLiftEstimatePreferredDirection:
    """preferred_direction default/settability - the schema-contract half
    of the fix; the behavioral guards it enables (prob_favorable() etc.
    refusing when it's None) are pinned in test_decision_stats.py and
    test_inference.py, not duplicated here."""

    def test_default_none(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95),
        )
        assert est.preferred_direction is None

    def test_settable(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95),
            preferred_direction="decrease",
        )
        assert est.preferred_direction == "decrease"


class TestEstimateExcludes:
    """excludes(null) is True iff the interval lies STRICTLY on one side of
    null - a null sitting exactly on an endpoint is NOT excluded."""

    LB = 0.05
    UB = 0.15

    def _est(self):
        return Estimate(value=0.1, lb=self.LB, ub=self.UB, level=0.95)

    def test_null_exactly_on_lower_endpoint_not_excluded(self):
        assert self._est().excludes(self.LB) is False

    def test_null_exactly_on_upper_endpoint_not_excluded(self):
        assert self._est().excludes(self.UB) is False

    def test_null_just_inside_lower_endpoint_not_excluded(self):
        assert self._est().excludes(math.nextafter(self.LB, math.inf)) is False

    def test_null_just_inside_upper_endpoint_not_excluded(self):
        assert self._est().excludes(math.nextafter(self.UB, -math.inf)) is False

    def test_null_just_below_lower_endpoint_excluded(self):
        assert self._est().excludes(math.nextafter(self.LB, -math.inf)) is True

    def test_null_just_above_upper_endpoint_excluded(self):
        assert self._est().excludes(math.nextafter(self.UB, math.inf)) is True

    def test_default_null_is_zero(self):
        assert self._est().excludes() is True  # [0.05, 0.15] sits above 0

    def test_point_only_estimate_never_excludes(self):
        assert Estimate(value=0.1).excludes(0.0) is False


class TestIntervalWidth:
    """The interval infer_lift stamps onto its Estimate is the symmetric
    z-quantile of the Normal posterior on the LOG scale: log-scale width
    == 2 * z * se, with z read off the nominal level."""

    def test_infer_lift_log_scale_width_is_two_z_se(self):
        from scipy.stats import norm

        from increment.estimation.inference import infer_lift

        se_t, se_c = 0.03, 0.04
        se = math.sqrt(se_t**2 + se_c**2)  # 0.05, arms independent
        est = infer_lift(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            log_rr=0.15 - 0.05,
            se_t=se_t,
            se_c=se_c,
            alpha=0.05,
        )
        lift = est.require_lift()
        assert lift.level == pytest.approx(0.95)
        z = norm.ppf((1.0 + 0.95) / 2.0)
        assert lift.lb is not None and lift.ub is not None
        # lb/ub are expm1-transformed; the symmetric width lives on the log scale.
        width_log = math.log1p(lift.ub) - math.log1p(lift.lb)
        assert width_log == pytest.approx(2.0 * z * se, rel=1e-9)

    def test_infer_lift_interval_centered_on_log_point(self):
        from increment.estimation.inference import infer_lift

        est = infer_lift(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            log_rr=0.15 - 0.05,
            se_t=0.03,
            se_c=0.04,
        )
        lift = est.require_lift()
        assert lift.lb is not None and lift.ub is not None
        mid_log = (math.log1p(lift.lb) + math.log1p(lift.ub)) / 2.0
        assert mid_log == pytest.approx(math.log1p(lift.value), rel=1e-9)


class TestToFrameNumericRoundTrip:
    """Every numeric field survives to_frame bit-for-bit - no float
    munging, rounding, or dtype coercion on the way into the frame."""

    def test_values_unchanged_in_frame(self):
        value = 0.123456789012345
        lb = -0.0123456789012345
        ub = 0.271828182845904
        abs_diff = 2.5000000000001
        abs_se = 0.3750000000002
        null_lift = 0.0100000000003
        null_abs = -0.0100000000004
        abs_lb = 1.7650000000005
        abs_ub = 3.2350000000006
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            null_lift=null_lift,
            lift=Estimate(value=value, lb=lb, ub=ub, level=0.9),
            abs_diff=abs_diff,
            abs_se=abs_se,
            null_abs=null_abs,
            abs_lb=abs_lb,
            abs_ub=abs_ub,
        )
        frame = to_frame([est])
        assert isinstance(frame, pd.DataFrame)
        assert frame["lift"].iloc[0] == value
        assert frame["lb"].iloc[0] == lb
        assert frame["ub"].iloc[0] == ub
        assert frame["abs_diff"].iloc[0] == abs_diff
        assert frame["abs_se"].iloc[0] == abs_se
        assert frame["null_lift"].iloc[0] == null_lift
        assert frame["null_abs"].iloc[0] == null_abs
        assert frame["abs_lb"].iloc[0] == abs_lb
        assert frame["abs_ub"].iloc[0] == abs_ub


class TestEstimateAdversarialConstruction:
    """Estimate is the frozen public value object downstream consumers
    (meta-analysis, breakout, viz, serialization round-trips) trust;
    inverted or out-of-range constructions must refuse at the boundary
    instead of letting excludes() answer confidently. Estimates are
    finite-only; unavailable rows are represented by their surrounding
    result models rather than an Estimate placeholder."""

    def test_inverted_interval_refused(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.0, lb=5.0, ub=-5.0, level=0.95)
        assert exc_info.value.code == "estimation.results.estimate.interval_inverted_lb"

    def test_level_above_one_refused(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.0, lb=-1.0, ub=1.0, level=17.5)
        assert exc_info.value.code == "estimation.results.estimate.level_interval"

    def test_level_zero_refused(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.0, lb=-1.0, ub=1.0, level=0.0)
        assert exc_info.value.code == "estimation.results.estimate.level_interval"

    def test_nan_level_refused(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.0, lb=-1.0, ub=1.0, level=float("nan"))
        assert exc_info.value.code == "estimation.results.estimate.level_interval"

    def test_interval_without_level_refused_even_when_omitted(self):
        """The documented invariant is "level required iff lb/ub set".
        Pydantic field validators skip unprovided defaults, so omitting
        level entirely used to slip past the check that an explicit
        level=None tripped - two spellings of the same input must
        validate identically."""
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.0, lb=1.0, ub=2.0)
        assert exc_info.value.code == "estimation.results.estimate.level_lb_ub"
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.0, lb=1.0, ub=2.0, level=None)
        assert exc_info.value.code == "estimation.results.estimate.level_lb_ub"

    def test_nonfinite_values_refused(self):
        for bad in (float("nan"), float("inf")):
            with pytest.raises(InvalidRequestError) as raised:
                Estimate(value=bad)
            assert raised.value.code == "model.field.nonfinite"

    def test_point_only_has_no_level(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.1, level=0.95)
        assert exc_info.value.code == "estimation.results.estimate.level_none_lb"

    def test_half_nan_interval_refused(self):
        """One NaN endpoint beside a finite one is corrupt, not a placeholder."""
        for _field, bounds in (("ub", (5.0, float("nan"))), ("lb", (float("nan"), 5.0))):
            with pytest.raises(InvalidRequestError) as raised:
                Estimate(value=0.0, lb=bounds[0], ub=bounds[1], level=0.95)
            assert raised.value.code == "model.field.nonfinite"

    def test_degenerate_interval_allowed(self):
        est = Estimate(value=0.1, lb=0.1, ub=0.1, level=0.95)
        assert est.lb == est.ub == 0.1

    def test_valid_estimate_unchanged(self):
        est = Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95)
        assert est.excludes(0.0) is True

    def test_conflicting_level_and_effective_alpha_refused(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95, alpha=0.10)
        assert exc_info.value.code == "estimation.results.estimate.level_contradicts_effective"

    def test_posterior_probability_uses_stored_state_after_sampling_interval_copy(self):
        from increment.estimation.inference import infer_lift
        from increment.estimation.priors import StudentTPrior

        result = infer_lift(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            log_rr=0.1,
            se_t=0.02,
            se_c=0.02,
            prior=StudentTPrior(nu=4.0, scale=0.05),
        )
        estimate = result.require_lift()
        tampered = result.model_copy(update={"lift": estimate.model_copy(update={"alpha": 0.10})})
        assert tampered.prob_beyond(0.0) == result.prob_beyond(0.0)

    def test_legacy_prior_spec_without_persisted_posterior_returns_none(self):
        from increment.estimation.priors import StudentTPrior

        estimate = Estimate(
            value=0.1,
            lb=0.05,
            ub=0.15,
            level=0.95,
            alpha=0.05,
            log_mean=0.09531,
            log_se=0.02,
        )
        result = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=estimate,
            prior_spec=StudentTPrior(nu=4.0, scale=0.05),
        )
        tampered = result.model_copy(update={"lift": estimate.model_copy(update={"alpha": 0.10})})
        assert tampered.prob_beyond(0.0) is None
        legacy = result.model_copy()
        del legacy.__dict__["posterior_relative_model"]
        del legacy.__dict__["posterior_student_t_state"]
        restored = pickle.loads(pickle.dumps(legacy))
        assert restored.model_dump_json() == result.model_dump_json()
        assert restored.model_fields_set == result.model_fields_set
        assert restored.posterior_relative_model is None
        assert restored.posterior_student_t_state is None
        assert restored.posterior_available is None
        assert restored.prob_beyond(0.0) is None


def test_lift_estimate_carries_winsorization_diagnostics():
    est = LiftEstimate(
        metric="rev",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=0.1),
        winsor_upper_percentile=0.99,
        winsor_upper_bound=100.0,
        winsor_control_n=10,
        winsor_control_n_lower=0,
        winsor_control_n_upper=1,
        winsor_treatment_n=10,
        winsor_treatment_n_lower=0,
        winsor_treatment_n_upper=2,
    )
    assert est.winsor_control_fraction_upper == 0.1
    assert est.winsor_treatment_fraction_upper == 0.2
    assert "winsor_upper_bound" in to_frame([est]).columns


def _clustered_lift_estimate(
    *,
    log_mean: float,
    log_se: float,
    dof: float,
    alternative: str = "two-sided",
    inference: str = "fixed",
    null_lift: float = 0.0,
) -> LiftEstimate:
    """A hand-built cluster-robust row: the interval is a t_{dof} quantile
    pair, so `_posterior()` refuses it - `p_value()` must read
    lift.log_mean/lift.log_se/dof directly instead."""
    return LiftEstimate(
        metric="rev",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        inference=inference,
        alternative=alternative,
        null_lift=null_lift,
        dof=dof,
        lift=Estimate(value=math.expm1(log_mean), log_mean=log_mean, log_se=log_se),
    )


class TestPValueClusterRobust:
    """p_value() on a `dof is not None` row reads its t reference directly,
    matching scipy's own alternative= convention ("two-sided"/"greater"/
    "less") since LiftEstimate.alternative reuses those exact literals."""

    def test_two_sided_matches_scipy_t_sf(self):
        log_mean, log_se, dof = 0.15, 0.05, 8.0
        est = _clustered_lift_estimate(log_mean=log_mean, log_se=log_se, dof=dof)
        want = 2.0 * _t.sf(abs(log_mean / log_se), dof)
        assert est.p_value() == pytest.approx(want)

    def test_greater_uses_upper_tail(self):
        log_mean, log_se, dof = 0.15, 0.05, 8.0
        est = _clustered_lift_estimate(
            log_mean=log_mean, log_se=log_se, dof=dof, alternative="greater"
        )
        want = _t.sf(log_mean / log_se, dof)
        assert est.p_value() == pytest.approx(want)

    def test_less_uses_lower_tail(self):
        log_mean, log_se, dof = 0.15, 0.05, 8.0
        est = _clustered_lift_estimate(
            log_mean=log_mean, log_se=log_se, dof=dof, alternative="less"
        )
        want = _t.cdf(log_mean / log_se, dof)
        assert est.p_value() == pytest.approx(want)

    def test_greater_and_less_are_complementary_tails(self):
        # A negative z: "greater" (upper tail) is now the likely tail and
        # "less" (lower tail) the unlikely one - proves the sign is read
        # from z, not hardcoded to whichever tail happened to be small in
        # the positive-z cases above.
        log_mean, log_se, dof = -0.15, 0.05, 8.0
        est_greater = _clustered_lift_estimate(
            log_mean=log_mean, log_se=log_se, dof=dof, alternative="greater"
        )
        est_less = _clustered_lift_estimate(
            log_mean=log_mean, log_se=log_se, dof=dof, alternative="less"
        )
        p_greater = est_greater.p_value()
        p_less = est_less.p_value()
        assert p_greater is not None and p_less is not None
        assert p_greater == pytest.approx(_t.sf(log_mean / log_se, dof))
        assert p_less == pytest.approx(_t.cdf(log_mean / log_se, dof))
        assert p_greater > p_less

    def test_public_gaussian_sequential_estimate_refuses_before_row_access(self):
        from increment.errors import CapabilityError
        from increment.estimators import estimate_sequential
        from tests.sequential_cases import raw_gaussian

        snapshot, _, policy = raw_gaussian(n=4)
        with pytest.raises(CapabilityError) as raised:
            estimate_sequential(snapshot, policy)
        assert raised.value.code == "sequential.route.unsupported"

    def test_dof_none_path_without_sampling_statistics_refuses_p_value(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=0.95),
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            est.p_value()
        assert exc_info.value.code == "estimation.results.lift.p_value_missing_log_mean_or_se"

    def test_dof_none_path_without_statistics_refuses_one_sided_p_value(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            alternative="greater",
            lift=Estimate(value=math.expm1(0.10), lb=0.05, ub=0.15, level=0.95),
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            est.p_value()
        assert exc_info.value.code == "estimation.results.lift.p_value_missing_log_mean_or_se"

    def test_dof_none_path_without_statistics_refuses_shifted_null_p_value(self):
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            alternative="greater",
            null_lift=0.05,
            lift=Estimate(value=0.10, lb=0.05, ub=0.15, level=0.95),
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            est.p_value()
        assert exc_info.value.code == "estimation.results.lift.p_value_missing_log_mean_or_se"

    def test_dof_set_path_honors_null_lift(self):
        """A cluster-robust row with a declared margin must test against the
        shifted null on the t reference, not against zero."""
        from scipy.stats import t as t_dist

        est = _clustered_lift_estimate(
            log_mean=0.05, log_se=0.02, dof=24, alternative="greater", null_lift=0.04
        )
        null = math.log1p(0.04)
        expected = float(t_dist.sf((0.05 - null) / 0.02, 24))
        assert est.p_value() == pytest.approx(expected)
        # against-zero would be sf(2.5) — assert we are NOT computing that
        assert est.p_value() != pytest.approx(float(t_dist.sf(2.5, 24)))

    def test_dof_set_path_domain_guard_raises_for_null_lift_at_or_below_negative_one(self):
        """The log-scale domain guard mirrored from the dof-None branch
        must also fire on the dof-set (cluster-robust) branch - a
        null_lift <= -1 is not representable on the log scale regardless
        of which branch computes the p-value."""
        est = _clustered_lift_estimate(
            log_mean=0.05, log_se=0.02, dof=24, alternative="greater", null_lift=-1.0
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            est.p_value()
        assert (
            exc_info.value.code == "estimation.results.lift.p_value_null_lift_not_representable_dof"
        )

    def test_dof_set_path_honors_null_lift_two_sided(self):
        """The shifted null must also compose correctly with the default
        two-sided tail, not just "greater" - the two-sided formula reuses
        the same transformed `z`, but this is unverified by the
        "greater"-only case above."""
        from scipy.stats import t as t_dist

        est = _clustered_lift_estimate(log_mean=0.05, log_se=0.02, dof=24, null_lift=0.04)
        null = math.log1p(0.04)
        expected = 2.0 * float(t_dist.sf(abs((0.05 - null) / 0.02), 24))
        assert est.p_value() == pytest.approx(expected)
        assert est.p_value() != pytest.approx(2.0 * float(t_dist.sf(2.5, 24)))

    def test_missing_log_stats_raises_with_accurate_message(self):
        """A dof-set row with no log-scale sufficient statistics is the
        shape every clustered infer_ate/estimate_encouragement row actually
        has (Estimate(value, lb, ub, level) with dof forwarded, no
        log_mean/log_se) - it is a real production row, not a hand-built
        fake, so the guard message must not claim otherwise."""
        est = LiftEstimate(
            metric="rev",
            group_id="treatment",
            method="iptw",
            method_role="decision",
            dof=8.0,
            lift=Estimate(value=0.1, lb=0.02, ub=0.18, level=0.95),
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            est.p_value()
        assert exc_info.value.code == "estimation.results.lift.liftestimate_dof_set"

    def test_nonpositive_log_se_raises_value_error_not_zero_division(self):
        est = _clustered_lift_estimate(log_mean=0.15, log_se=0.0, dof=8.0)
        with pytest.raises(InvalidRequestError) as exc_info:
            est.p_value()
        assert exc_info.value.code == "estimation.results.lift.liftestimate_log_se"


class TestPValueQuantile:
    """p_value() on a row with `quantile_p_value` set returns that stored
    value directly, regardless of `null_lift`/`alternative`/`lift` -- it
    was computed once by inverting the quantile estimator's own interval
    construction and is not re-derived here."""

    def test_returns_the_stored_quantile_p_value(self):
        est = LiftEstimate(
            metric="lat",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=Estimate(value=0.1, log_mean=math.log1p(0.1), log_se=0.05),
            quantile_p_value=0.0321,
        )
        assert est.p_value() == 0.0321

    def test_quantile_p_value_wins_over_a_nonzero_null_lift(self):
        """The stored value is returned as-is -- it is not re-tested
        against this row's own `null_lift`, since the inversion already
        baked `null=0.0` into the computation (quantile rows always test
        against zero; see the module's merge-order note)."""
        est = LiftEstimate(
            metric="lat",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            null_lift=0.05,
            lift=Estimate(value=0.1, log_mean=math.log1p(0.1), log_se=0.05),
            quantile_p_value=0.0321,
        )
        assert est.p_value() == 0.0321


def test_lift_estimate_repr_formats_relative_scale_and_open_endpoint_semantically():
    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        estimand="itt",
        discovery=True,
        lift=Estimate(value=0.12, lb=0.03, ub=0.21, level=0.95),
    )

    text = repr(estimate)

    assert estimate.lift is not None
    assert estimate.lift.value == 0.12
    assert "12%" in text
    assert "[3%, 21%]" in text
    assert "discovery=True" in text
    assert "stat_sig=" not in text

    open_estimate = estimate.model_copy(
        update={"lift": estimate.lift.model_copy(update={"ub": None, "open_side": "upper"})}
    )
    assert "[3%, ∞)" in repr(open_estimate)


def test_lift_estimate_repr_keeps_absolute_values_in_metric_units():
    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        value_scale="absolute",
        lift=Estimate(value=0.12, lb=0.03, ub=0.21, level=0.95),
    )

    text = repr(estimate)

    assert "scale='absolute'" in text
    assert "value=0.12" in text
    assert "[0.03, 0.21]" in text
    assert "%" not in text


def test_lift_estimate_repr_keeps_large_finite_relative_values_finite():
    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=3e307, lb=2e307, ub=1.7e308, level=0.95),
    )

    text = repr(estimate)

    assert "value=3e+309%" in text
    assert "interval=[2e+309%, 1.7e+310%]" in text


def test_lift_estimate_repr_does_not_cross_scales_for_absolute_null():
    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        null_abs=5.0,
        lift=Estimate(value=0.12, lb=0.03, ub=0.21, level=0.95),
    )

    assert "scale='relative'" in repr(estimate)


def test_sampling_only_row_does_not_reconstruct_posterior_from_interval():
    result = LiftEstimate(
        metric="value",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=0.1, lb=0.05, ub=0.15, level=1.0, alpha=math.ulp(0.0)),
        scale="linear",
    )
    assert result.prob_beyond(0.0) is None


def test_lift_estimate_str_preserves_compact_selection_meaning():
    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        discovery=True,
        family_procedure="bh",
        family_q=0.05,
        family_size=3,
        lift=Estimate(value=0.12, lb=0.03, ub=0.21, level=0.95),
    )

    rendered = str(estimate)

    assert rendered == repr(estimate)
    assert "metric='revenue'" in rendered and "group='treatment'" in rendered
    assert "12%" in rendered and "[3%, 21%]" in rendered
    assert "method='unadjusted'" in rendered and "population='assigned'" in rendered
    assert "inference='fixed'" in rendered and "alternative='two-sided'" in rendered
    assert "Benjamini-Hochberg" in rendered and "retained family size 3" in rendered


def test_print_preserves_set_without_point_as_distinct_from_failure():
    bounds = _binomial_set(x_c=0, upper=None)
    estimate = LiftEstimate(**_binomial_row(lift=None, binomial_set=bounds))

    rendered = str(estimate)

    assert "metric='m'" in rendered and "group='g'" in rendered
    assert "unavailable" in rendered and "∞" in rendered
    assert "failure=" not in rendered
    assert estimate.reason is None


def test_print_exact_binomial_row_does_not_recompute_its_tail():

    from increment.errors import CodedError

    bounds = _binomial_set(
        alpha=1e-20,
        level=1.0,
        decision_alpha=1e-20,
        nuisance_beta=1e-20 / 32,
    )
    estimate = LiftEstimate.model_construct(
        metric="m",
        group_id="g",
        method="binomial",
        method_role="decision",
        reference_kind="binomial",
        alternative="two-sided",
        scale="linear",
        lift=None,
        binomial_set=bounds,
        null_lift=0.0,
    )

    with pytest.raises(CodedError) as refused:
        estimate.stat_sig()
    assert refused.value.code == "estimation.binomial.tail_unrepresentable"

    rendered = str(estimate)

    assert "metric='m'" in rendered and "group='g'" in rendered
    assert "interval=" in rendered and "tail_unrepresentable" not in rendered


def test_print_preserves_sequential_ratio_bounds():
    estimate = _registered_sequential_row()

    rendered = str(estimate)

    assert "metric=" in rendered and "group=" in rendered
    assert "ratio_interval=" in rendered
    assert "confidence=" in rendered and "status=" in rendered
    assert estimate.sequential_result.bounds.lower is not None


def test_rich_lift_estimate_display_is_compact_and_semantic():
    from io import StringIO

    from rich.console import Console

    estimate = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        analysis_population="triggered",
        lift=Estimate(value=0.12, lb=0.03, ub=0.21, level=0.95),
    )
    output = StringIO()
    Console(file=output, width=160).print(estimate)
    rendered = output.getvalue()

    assert "metric='revenue'" in rendered and "group='treatment'" in rendered
    assert "population='triggered'" in rendered and "12%" in rendered
    assert "[3%, 21%]" in rendered
    assert "posterior_components" not in rendered


def _binomial_set(**overrides: Any) -> BinomialConfidenceSet:
    base: dict[str, Any] = {
        "lower": -0.5,
        "upper": 0.6666666666666667,
        "alpha": 0.05,
        "decision_alpha": 0.05,
        "level": 0.95,
        "geometry": "central",
        "method": BINOMIAL_METHOD,
        "numerical_qualification": "scipy_special_function_error_model_conditional_v1",
        "x_c": 3,
        "n_c": 10,
        "x_t": 5,
        "n_t": 10,
        "nuisance_beta": 1e-6,
    }
    base.update(overrides)
    return BinomialConfidenceSet(**base)


def test_binomial_numerical_qualification_is_persisted():
    bset = _binomial_set()
    assert (
        bset.model_dump(mode="json")["numerical_qualification"]
        == "scipy_special_function_error_model_conditional_v1"
    )
    assert BinomialConfidenceSet.model_validate_json(bset.model_dump_json()) == bset


def test_legacy_binomial_payload_is_explicitly_unqualified():
    row = LiftEstimate(**_binomial_row())
    previous_shape = row.model_dump(mode="json")
    del previous_shape["binomial_set"]["numerical_qualification"]

    legacy_set = BinomialConfidenceSet.model_validate(previous_shape["binomial_set"])
    restored_row = LiftEstimate.model_validate(previous_shape)
    assert legacy_set.numerical_qualification == "legacy_unrecorded_v1"
    assert restored_row.binomial_set == legacy_set
    json_row = LiftEstimate.model_validate_json(json.dumps(previous_shape))
    assert json_row.binomial_set is not None
    assert json_row.binomial_set.numerical_qualification == "legacy_unrecorded_v1"


def test_binomial_qualification_survives_pickle_and_deepcopy():
    bset = _binomial_set()
    assert copy.deepcopy(bset) == bset
    assert pickle.loads(pickle.dumps(bset)) == bset


def _binomial_row(**overrides: Any) -> dict[str, Any]:
    bset_override = overrides.pop("binomial_set", None)
    bset: BinomialConfidenceSet = bset_override if bset_override is not None else _binomial_set()
    if "lift" in overrides:
        lift = overrides.pop("lift")
    else:
        point = (bset.n_c * bset.x_t) / (bset.n_t * bset.x_c) - 1.0
        lift = Estimate(
            value=point, lb=bset.lower, ub=bset.upper, level=bset.level, alpha=bset.alpha
        )
    base: dict[str, Any] = {
        "metric": "m",
        "group_id": "g",
        "method": "binomial",
        "method_role": "decision",
        "alternative": "two-sided",
        "reference_kind": "binomial",
        "lift": lift,
        "binomial_set": bset,
        "scale": "linear",
    }
    base.update(overrides)
    return base


class TestBinomialConfidenceSetInvariants:
    def test_zero_control_with_finite_upper_refuses(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            _binomial_set(x_c=0, upper=0.8)
        assert exc_info.value.code == "estimation.results.binomial.counts_out_of_range"

    def test_zero_control_with_none_upper_is_accepted(self):
        bset = _binomial_set(x_c=0, upper=None)
        assert bset.point_available is False


class TestLiftEstimateBinomialCrossInvariants:
    """The persisted counts, point availability, displayed bounds,
    alpha/level, and alternative/geometry must never contradict each
    other -- a `p_value()`/`stat_sig()` caller (counts-based) and a
    display consumer (bounds-based) must always agree.
    """

    def test_astra_contradictory_row_is_refused(self):
        """Zero-control counts (no finite point) paired with a finite
        lift -- every piece of this row individually looked plausible;
        only the cross-check catches the contradiction.
        """
        bset = _binomial_set(x_c=0, upper=None, geometry="central")
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(
                **_binomial_row(
                    lift=Estimate(value=0.0, lb=-0.5, ub=0.5, level=0.95, alpha=0.05),
                    binomial_set=bset,
                )
            )
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_finite_lift_with_point_unavailable_set_refuses(self):
        bset = _binomial_set(x_c=0, upper=None)
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(
                **_binomial_row(
                    lift=Estimate(value=0.0, lb=-1.0, ub=0.8, level=0.95, alpha=0.05),
                    binomial_set=bset,
                )
            )
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_none_lift_with_point_available_set_refuses(self):
        bset = _binomial_set()  # x_c=3 > 0: point available
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(**_binomial_row(lift=None, binomial_set=bset))
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_lift_value_mismatched_with_persisted_counts_refuses(self):
        bset = _binomial_set(x_c=3, n_c=10, x_t=5, n_t=10)
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(
                **_binomial_row(
                    lift=Estimate(
                        value=999.0, lb=bset.lower, ub=bset.upper, level=0.95, alpha=0.05
                    ),
                    binomial_set=bset,
                )
            )
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_lift_bounds_mismatched_with_binomial_set_bounds_refuses(self):
        bset = _binomial_set(lower=-0.5, upper=0.8)
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(
                **_binomial_row(
                    lift=Estimate(
                        value=0.6666666666666667, lb=-0.1, ub=2.0, level=0.95, alpha=0.05
                    ),
                    binomial_set=bset,
                )
            )
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_alpha_level_mismatched_with_binomial_set_refuses(self):
        bset = _binomial_set(alpha=0.05, level=0.95)
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(
                **_binomial_row(
                    lift=Estimate(
                        value=0.6666666666666667,
                        lb=bset.lower,
                        ub=bset.upper,
                        level=0.90,
                        alpha=0.10,
                    ),
                    binomial_set=bset,
                )
            )
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_geometry_alternative_mismatch_refuses(self):
        # alternative="greater" implies geometry="lower_bound"; labeling
        # a structurally-central (finite upper, x_c > 0) set "central"
        # while claiming "greater" must be refused even though every
        # OTHER field (open_side, lb/ub, alpha/level) is self-consistent.
        bset = _binomial_set(geometry="central", upper=0.8)
        lift = Estimate(
            value=0.6666666666666667,
            lb=bset.lower,
            ub=None,
            level=0.95,
            alpha=0.05,
            open_side="upper",
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate(**_binomial_row(alternative="greater", lift=lift, binomial_set=bset))
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    def test_consistent_row_round_trips_through_json(self):
        row = LiftEstimate(**_binomial_row())
        assert LiftEstimate.model_validate_json(row.model_dump_json()) == row

    def test_json_mutation_reintroducing_the_contradiction_refuses(self):
        """A valid row dumped to JSON, then mutated to independently
        change the binomial_set's bounds (as if a consumer patched only
        one representation), must fail re-validation.
        """
        row = LiftEstimate(**_binomial_row())
        payload = row.model_dump()
        payload["binomial_set"] = {**payload["binomial_set"], "upper": 999.0}
        with pytest.raises(InvalidRequestError) as exc_info:
            LiftEstimate.model_validate(payload)
        assert exc_info.value.code == "estimation.results.lift.binomial_lift_availability"

    @pytest.mark.parametrize(
        "recorded",
        [
            "binomial_bb_difference_v1",
            "binomial_bb_difference_v2",
            "binomial_bb_difference_v4",
            None,
            "absent",
        ],
    )
    def test_a_row_cut_under_another_construction_or_naming_none_is_refused(self, recorded):
        """Reject earlier, unknown and absent construction markers rather than combining
        stored endpoints with a verdict recomputed under different numerical rules."""
        persisted = {
            "metric": "conv",
            "group_id": "treatment",
            "method": "unadjusted",
            "method_role": "decision",
            "inference": "fixed",
            "alternative": "two-sided",
            "null_lift": 0.0,
            "lift": {
                "value": 0.03582554517133962,
                "lb": -0.002028787151088119,
                "ub": 0.07547967636674381,
                "open_side": None,
                "level": 0.95,
                "alpha": 0.05,
                "log_mean": None,
                "log_se": None,
            },
            "estimand": "itt",
            "analysis_population": "assigned",
            "value_scale": "relative",
            "abs_diff": 0.0035825545171339485,
            "abs_se": 0.001778960407605272,
            "abs_lb": 9.58561883049199e-05,
            "abs_ub": 0.007069252845962977,
            "reference_kind": "binomial",
            "binomial_set": {
                "lower": -0.002028787151088119,
                "upper": 0.07547967636674381,
                "alpha": 0.05,
                "level": 0.95,
                "decision_alpha": 0.05,
                "geometry": "central",
                "method": "binomial_bb_difference_v1",
                "x_c": 5778,
                "n_c": 57780,
                "x_t": 5985,
                "n_t": 57780,
                "nuisance_beta": 1e-06,
            },
            "scale": "linear",
        }
        if recorded == "absent":
            del persisted["binomial_set"]["method"]
        else:
            persisted["binomial_set"]["method"] = recorded
        with pytest.raises(InvalidRequestError) as row_error:
            LiftEstimate.model_validate_json(json.dumps(persisted))
        with pytest.raises(InvalidRequestError) as dict_error:
            LiftEstimate.model_validate(persisted)
        with pytest.raises(InvalidRequestError) as set_error:
            BinomialConfidenceSet.model_validate(persisted["binomial_set"])
        with pytest.raises(InvalidRequestError) as attribute_error:
            BinomialConfidenceSet.model_validate(
                SimpleNamespace(**persisted["binomial_set"]), from_attributes=True
            )
        for exc_info in (row_error, dict_error, set_error, attribute_error):
            assert exc_info.value.code == "estimation.results.binomial.obsolete_construction"
            assert exc_info.value.context["method"] == (None if recorded == "absent" else recorded)

    def test_a_set_built_without_a_construction_is_refused(self):
        fields = _binomial_set().model_dump()
        del fields["method"]
        with pytest.raises(InvalidRequestError) as exc_info:
            BinomialConfidenceSet(**fields)
        assert exc_info.value.code == "estimation.results.binomial.obsolete_construction"

    def test_current_construction_roundtrips_from_attributes(self):
        confidence_set = _binomial_set()
        restored = BinomialConfidenceSet.model_validate(
            SimpleNamespace(**confidence_set.model_dump()), from_attributes=True
        )
        assert restored == confidence_set

    def test_a_row_dumped_without_defaults_keeps_its_construction(self):
        """The construction is a required marker, not a default a lean dump can drop: every
        dump of a row round-trips to the same row."""
        row = LiftEstimate(**_binomial_row())
        for lean in (
            row.model_dump_json(exclude_defaults=True),
            row.model_dump_json(exclude_unset=True),
            json.dumps(row.model_dump(mode="json", exclude_defaults=True)),
        ):
            assert LiftEstimate.model_validate_json(lean) == row

    def test_those_counts_cut_by_the_current_rule_agree_with_their_interval(self):
        """The same counts cut now put the null outside the interval, as the verdict recomputed
        from the counts does, and the row reads back from its own JSON."""
        from increment.estimation import binomial_rr

        counts = (5778, 57780, 5985, 57780)
        ci = binomial_rr.confidence_interval(*counts, alpha=0.05, alternative="two-sided")
        lower, upper = binomial_rr.to_lift_bounds(ci)
        bset = _binomial_set(
            lower=lower, upper=upper, x_c=counts[0], n_c=counts[1], x_t=counts[2], n_t=counts[3]
        )
        row = LiftEstimate(**_binomial_row(binomial_set=bset))
        assert lower > row.null_lift
        assert row.stat_sig()

        p_value = row.p_value()
        assert p_value is not None
        assert p_value < 0.05
        assert LiftEstimate.model_validate_json(row.model_dump_json()) == row

    @pytest.mark.parametrize("alternative", ["two-sided", "less"])
    def test_a_row_admitted_at_a_structural_null_is_refused_when_retested_at_another(
        self, alternative
    ):
        """At a billion units per arm and ``alpha = 1e-7`` the float margin dominates the tail
        level, and a control arm of all successes rejects a null ratio of two on its
        Clopper-Pearson bound alone, so that row is cut and persisted. Its ``stat_sig()`` and
        ``p_value()`` re-read the persisted counts at the row's null: the same shifted null
        answers as it was cut, and the unshifted null, whose nuisance domain is not empty,
        refuses exactly as a fresh inversion at that null does -- not the margin-floored
        non-rejection its tails would read."""
        from increment.estimation import binomial_rr

        n, alpha = binomial_rr.FINITE_SAMPLE_MAX_ARM_SIZE, 1e-7
        alpha_eff = alpha if alternative == "two-sided" else 2.0 * alpha
        ci = binomial_rr.confidence_interval(
            n, n, 5, n, alpha=alpha, alternative=alternative, null_r=2.0
        )
        lower, upper = binomial_rr.to_lift_bounds(ci)
        bset = _binomial_set(
            lower=lower,
            upper=upper,
            alpha=alpha_eff,
            level=math.fsum((1.0, -alpha_eff)),
            decision_alpha=alpha,
            geometry=ci.geometry,
            x_c=n,
            n_c=n,
            x_t=5,
            n_t=n,
            nuisance_beta=binomial_rr.nuisance_beta(alpha),
        )
        lift = Estimate(value=5 / n - 1.0, lb=lower, ub=upper, level=bset.level, alpha=alpha_eff)
        persisted = LiftEstimate.model_validate_json(
            LiftEstimate(
                **_binomial_row(
                    alternative=alternative, null_lift=1.0, lift=lift, binomial_set=bset
                )
            ).model_dump_json()
        )
        assert persisted.stat_sig()
        assert persisted.p_value() == ci.p_value_null

        with pytest.raises(binomial_rr.BinomialDataError) as fresh:
            binomial_rr.confidence_interval(
                n, n, 5, n, alpha=alpha, alternative=alternative, null_r=1.0
            )
        retested = persisted.model_copy(update={"null_lift": 0.0})
        with pytest.raises(binomial_rr.BinomialDataError) as verdict:
            retested.stat_sig()
        with pytest.raises(binomial_rr.BinomialDataError) as p_value:
            retested.p_value()
        for refused in (verdict.value, p_value.value):
            assert refused.code == fresh.value.code == "estimation.binomial.tail_unrepresentable"
            assert dict(refused.context) == dict(fresh.value.context)
        with pytest.raises(TypeError):
            verdict.value.context["alpha"] = 0.5  # ty: ignore[invalid-assignment]
        for copied in (pickle.loads(pickle.dumps(verdict.value)), copy.deepcopy(verdict.value)):
            assert copied.code == verdict.value.code
            assert dict(copied.context) == dict(verdict.value.context)
            with pytest.raises(TypeError):
                copied.context["alpha"] = 0.5  # ty: ignore[invalid-assignment]


def _registered_sequential_row():
    from increment.estimators import estimate_sequential
    from tests.sequential_cases import registered_bernoulli

    snapshot, policy = registered_bernoulli(n=4)
    return estimate_sequential(snapshot, policy).results[0]


def test_winsor_confidence_set_cannot_carry_sequential_evidence():
    """A real winsor row must not bypass the sequential-authority invariant."""
    from increment.errors import CapabilityError
    from increment.estimation.results import estimate_winsor_lift
    from tests.estimation.test_winsor_bootstrap import _state

    raw = _state(stream=23)
    row = estimate_winsor_lift(raw, "C", "T")
    assert row.confidence_set is not None

    payload = row.model_dump()
    payload["sequential_result"] = _registered_sequential_row().sequential_result.model_dump()

    with pytest.raises(CapabilityError) as exc_info:
        LiftEstimate.model_validate(payload)
    assert exc_info.value.code == "sequential.source.invalid"


def test_joint_relative_set_cannot_carry_sequential_evidence():
    """A real joint-relative row must not bypass the sequential-authority invariant."""
    from scipy.stats import norm as _norm

    from increment.errors import CapabilityError
    from increment.estimation.results import JointContrastReference, relative_confidence_set

    relative = relative_confidence_set(
        JointContrastReference(a=2.0, c=3.0, var_a=0.04, var_c=0.09, cov_ac=0.01)
    )
    # The additive sidecar's own numbers are incidental here; they only have to
    # be the two-sided 0.05 Wald interval of (2.0, 0.2).
    half_width = _norm.isf(0.025) * 0.2
    row = LiftEstimate(
        metric="m",
        group_id="g",
        method="unadjusted",
        method_role="decision",
        inference="fixed",
        reference_kind="normal",
        value_scale="relative",
        scale="linear",
        lift=relative.estimate(),
        relative_confidence_set=relative,
        abs_diff=2.0,
        abs_se=0.2,
        abs_lb=2.0 - half_width,
        abs_ub=2.0 + half_width,
        abs_reference_kind="normal",
    )
    payload = row.model_dump()
    payload["sequential_result"] = _registered_sequential_row().sequential_result.model_dump()

    with pytest.raises(CapabilityError) as exc_info:
        LiftEstimate.model_validate(payload)
    assert exc_info.value.code == "sequential.source.invalid"


def _additive_tail(row: LiftEstimate, null: float = 0.0) -> float:
    """The tail of ``row``'s persisted additive reference against ``null``."""
    assert row.abs_diff is not None and row.abs_se is not None
    z = (row.abs_diff - null) / row.abs_se
    if row.abs_reference_kind == "t":
        assert row.abs_reference_df is not None
        lower, upper = _t.cdf(z, row.abs_reference_df), _t.sf(z, row.abs_reference_df)
    else:
        lower, upper = _norm.cdf(z), _norm.sf(z)
    if row.alternative == "greater":
        return float(upper)
    if row.alternative == "less":
        return float(lower)
    return float(2.0 * min(lower, upper))


def _nonpositive_mean_unit_summary(*, n: int = 2000, seed: int = 20261013) -> pd.DataFrame:
    """Control N(-2, 5) against treatment N(-1, 5): both arm means are negative, so
    the log-scale relative lift is undefined while the additive difference is a
    textbook Welch contrast."""
    import numpy as np

    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "delta": np.concatenate([rng.normal(-2.0, 5.0, n), rng.normal(-1.0, 5.0, n)]),
        }
    )


class TestNonpositiveArmMeanUnavailableReason:
    """A ``nonpositive_arm_mean`` row has no relative scale, but its additive
    difference is a real Wald contrast: with no declared margin and a persisted
    additive reference the row's decision evidence is the additive test against
    zero under its own alternative. Only a row with no additive reference keeps
    the conservative, never-rejecting p-value."""

    def _row(self, **overrides: Any) -> LiftEstimate:
        fields: dict[str, Any] = {
            "metric": "refunds",
            "group_id": "treatment",
            "method": "unadjusted",
            "method_role": "decision",
            "alternative": "two-sided",
            "null_lift": 0.0,
            "lift": None,
            "scale": "linear",
            "relative_confidence_set": None,
            "relative_unavailable_reason": "nonpositive_arm_mean",
            "abs_diff": -1.0,
            "abs_se": 0.05,
            "abs_lb": -1.1,
            "abs_ub": -0.9,
            "abs_reference_kind": "t",
            "abs_reference_df": 398.0,
            "reference_kind": "t",
            "reference_df": 398.0,
        }
        fields.update(overrides)
        return LiftEstimate(**fields)

    def test_additive_decision_has_no_construction_cause(self):
        row = self._row()
        assert row.stat_sig() is True
        assert row.construction_cause() is None

    def test_undecided_row_keeps_its_construction_cause(self):
        row = self._row(abs_lb=None, abs_ub=None)
        assert row.decision_available() is False
        assert row.construction_cause() == "nonpositive_arm_mean"

    def test_run_row_matches_the_welch_t_test_and_keeps_its_interval(self):
        from scipy.stats import ttest_ind

        from tests.analysis_factory import lift_rows

        frame = _nonpositive_mean_unit_summary()
        (row,) = lift_rows(
            view_readout(
                *from_frame(
                    frame,
                    shape="summary",
                    unit="user_id",
                    group="variant",
                    control="control",
                    metrics={"delta": "mean"},
                )
            )
        )
        assert row.relative_unavailable_reason == "nonpositive_arm_mean"
        assert row.null_abs is None and row.lift is None
        treatment = frame.loc[frame["variant"] == "treatment", "delta"].to_numpy()
        control = frame.loc[frame["variant"] == "control", "delta"].to_numpy()
        welch = ttest_ind(treatment, control, equal_var=False)
        p_value = row.p_value()
        assert p_value is not None
        assert p_value == pytest.approx(welch.pvalue, rel=1e-10, abs=0.0)
        assert row.stat_sig() is True
        # The interval is the same Welch-t Wald interval the row reported before
        # it carried decision evidence: the reference and its cut are untouched.
        assert row.abs_reference_kind == "t"
        assert row.abs_reference_df == pytest.approx(welch.df, rel=1e-12)
        assert row.abs_diff is not None and row.abs_se is not None
        half_width = _t.isf(0.025, row.abs_reference_df) * row.abs_se
        assert row.abs_lb == pytest.approx(row.abs_diff - half_width, rel=1e-12)
        assert row.abs_ub == pytest.approx(row.abs_diff + half_width, rel=1e-12)
        assert row.abs_alpha == pytest.approx(0.05)

    def test_cuped_adjusted_row_reads_its_own_additive_reference(self):
        from increment.estimation.armstats import ArmStats
        from increment.estimation.decision_types import PValueEvidence
        from increment.estimation.engine import Method, estimate_lift
        from increment.semantics.models import MeanMetric
        from tests.estimation.test_engine import _summary_df

        # A negative-mean metric with a moderately informative covariate: the
        # adjusted contrast stays nonpositive and its p-value is a readable tail.
        n, var_x, var_y = 1000, 1.0, 25.0
        cov_xy = 0.5 * (var_x * var_y) ** 0.5

        def arm(mean_y: float, mean_x: float, group_id: str) -> ArmStats:
            sum_y, sum_x = n * mean_y, n * mean_x
            return ArmStats.from_raw_sums(
                study_id="e",
                metric="rev",
                group_id=group_id,
                n=n,
                sum_y=sum_y,
                sum_y2=var_y * (n - 1) + sum_y**2 / n,
                sum_x=sum_x,
                sum_x2=var_x * (n - 1) + sum_x**2 / n,
                sum_xy=cov_xy * (n - 1) + sum_x * sum_y / n,
            )

        computation = estimate_lift(
            [MeanMetric(name="rev", entity="user", fact="rev")],
            _summary_df([arm(-2.0, 0.0, "control"), arm(-1.0, 0.1, "treatment")]),
            control_group="control",
            methods=[Method(name="cuped", variance_reduction="cuped")],
        )
        (row,) = computation.results
        assert row.relative_unavailable_reason == "nonpositive_arm_mean"
        assert row.abs_lb is not None and row.abs_ub is not None
        expected = _additive_tail(row)
        assert 0.0 < expected < 0.05
        assert row.p_value() == pytest.approx(expected, rel=1e-12)
        assert row.stat_sig() is (not row.abs_lb <= 0.0 <= row.abs_ub)
        (evidence,) = computation.evidence.values()
        assert isinstance(evidence, PValueEvidence)
        assert evidence.p_value == pytest.approx(expected, rel=1e-12)

    def test_normal_reference_row_uses_the_normal_tail(self):
        row = self._row(
            abs_reference_kind="normal",
            abs_reference_df=None,
            reference_kind="normal",
            reference_df=None,
        )
        assert row.p_value() == pytest.approx(_additive_tail(row), rel=1e-12)
        assert row.p_value() == pytest.approx(2.0 * _norm.sf(20.0), rel=1e-12)
        assert row.stat_sig() is True

    def test_clustered_t_reference_row_uses_its_cluster_degrees_of_freedom(self):
        row = self._row(abs_reference_df=7.0, reference_df=7.0, n_clusters=9)
        assert row.p_value() == pytest.approx(_additive_tail(row), rel=1e-12)
        assert row.p_value() == pytest.approx(2.0 * _t.sf(20.0, 7.0), rel=1e-12)
        assert row.stat_sig() is True

    @pytest.mark.parametrize("alternative", ["greater", "less"])
    def test_one_sided_alternatives_read_one_tail(self, alternative):
        row = self._row(alternative=alternative)
        p_value = row.p_value()
        assert p_value is not None
        assert p_value == pytest.approx(_additive_tail(row), rel=1e-12)
        # abs_diff=-1: a decrease is overwhelming evidence for "less", none for "greater".
        assert row.stat_sig() is (alternative == "less")
        assert (p_value < 0.05) is (alternative == "less")

    def test_row_without_an_additive_interval_keeps_the_conservative_nonrejection(self):
        row = self._row(
            abs_se=None,
            abs_lb=None,
            abs_ub=None,
            abs_reference_kind=None,
            abs_reference_df=None,
        )
        assert row.relative_unavailable_reason == "nonpositive_arm_mean"
        assert row.p_value() == 1.0
        assert row.stat_sig() is False

    def test_a_declared_margin_keeps_the_margin_test(self):
        row = self._row(
            null_abs=-0.5,
            abs_reference_kind="normal",
            abs_reference_df=None,
            reference_kind="normal",
            reference_df=None,
        )
        assert row.p_value() == pytest.approx(_additive_tail(row, null=-0.5), rel=1e-12)
        assert row.p_value() != pytest.approx(_additive_tail(row, null=0.0), rel=1e-12, abs=0.0)
        assert row.stat_sig() is True

    def test_a_declared_relative_margin_keeps_the_conservative_nonrejection(self):
        """A relative margin has no additive counterpart: the row keeps its declared
        null and never tests additive zero in its place."""
        from increment.estimation.results import row_decision_available, row_decision_scale

        row = self._row(null_lift=-0.05, alternative="greater")
        assert row.p_value() == 1.0
        assert row.stat_sig() is False
        assert row_decision_scale(row) == "relative"
        assert row_decision_available(row) is False

    def test_run_with_a_plan_bound_relative_margin_keeps_the_declared_null(self):
        from increment.frame import MetricSpec
        from increment.semantics.models import AnalysisPlan, ExperimentMetric
        from tests.analysis_factory import lift_rows

        frame = _nonpositive_mean_unit_summary()
        (row,) = lift_rows(
            view_readout(
                *from_frame(
                    frame,
                    shape="summary",
                    unit="user_id",
                    group="variant",
                    control="control",
                    metrics=[MetricSpec(name="delta", preferred_direction="increase")],
                    plan=AnalysisPlan(secondaries=[ExperimentMetric(metric="delta", margin=0.05)]),
                )
            )
        )
        assert row.relative_unavailable_reason == "nonpositive_arm_mean"
        assert row.null_lift == pytest.approx(-0.05)
        assert row.null_abs is None
        assert row.p_value() == 1.0
        assert row.stat_sig() is False
        assert row.discovery is False

    def test_decision_alpha_agrees_with_the_verdict(self):
        from increment.estimation.results import row_decision_alpha

        row = self._row()
        assert row.abs_alpha is None
        assert row_decision_alpha(row) is None
        cut = self._row(abs_alpha=0.05)
        assert row_decision_alpha(cut) == pytest.approx(0.05)
        directional = self._row(abs_alpha=0.1, alternative="less")
        assert row_decision_alpha(directional) == pytest.approx(0.05)
        directional_p = directional.p_value()
        assert directional_p is not None
        assert (directional_p <= 0.05) is directional.stat_sig()

    def test_round_trips_preserve_the_decision(self):
        row = self._row()
        expected = (row.p_value(), row.stat_sig())
        assert expected[1] is True
        for restored in (
            LiftEstimate.model_validate_json(row.model_dump_json()),
            pickle.loads(pickle.dumps(row)),
            copy.deepcopy(row),
        ):
            assert (restored.p_value(), restored.stat_sig()) == expected

    def test_existing_joint_covariance_reasons_still_raise(self):
        row = self._row(relative_unavailable_reason="joint_covariance_indefinite")
        with pytest.raises(CodedError) as exc_info:
            row.p_value()
        assert exc_info.value.code == "estimation.results.joint.unavailable"

    def test_null_abs_declared_tests_the_additive_scale_normally(self):
        """A guardrail/secondary with an absolute margin must still get
        a real additive significance test on a genuine degenerate cell --
        null_abs is checked first, unaffected by the relative scale being
        unavailable. Drives a real ``estimate_lift()`` row (not a hand-built
        row with overridden reference fields) so this exercises whatever
        reference kind engine.py actually produces for this hazard."""
        from increment.estimation.armstats import ArmStats
        from increment.estimation.decision_types import PValueEvidence
        from increment.estimation.engine import estimate_lift
        from increment.semantics.models import MeanMetric

        control = ArmStats.from_raw_sums(
            study_id="e",
            metric="refunds",
            group_id="control",
            n=200,
            sum_y=200.0,
            sum_y2=207.96,
        )
        treatment = ArmStats.from_raw_sums(
            study_id="e",
            metric="refunds",
            group_id="treatment",
            n=200,
            sum_y=0.0,
            sum_y2=0.0,
        )
        rows = [
            {
                "experiment_id": arm.study_id,
                "metric": arm.metric,
                "group_id": arm.group_id,
                "n": float(arm.n),
                "ref_y": arm.ref_y,
                "cy1": arm.cy1,
                "cy2": arm.cy2,
            }
            for arm in (control, treatment)
        ]
        computation = estimate_lift(
            [MeanMetric(name="refunds", entity="user", fact="refunds")],
            rows,
            control_group="control",
            null_abs=-0.5,
            alternative="less",
        )
        (row,) = computation.results
        assert row.relative_unavailable_reason == "nonpositive_arm_mean"
        assert row.stat_sig() is True  # abs_ub near -1.0, well below null_abs=-0.5
        (evidence,) = computation.evidence.values()
        assert isinstance(evidence, PValueEvidence)
        assert evidence.p_value < 0.05


class TestJointRelativeRowsExcludesNonpositiveArmMean:
    """readouts._common._joint_relative_rows decides whether a metric's FCR
    re-estimation forces two-sided (a genuine joint/Fieller construction
    is inherently two-sided) or keeps the declared one-sided alternative.
    A nonpositive_arm_mean row is an ordinary additive Wald result, not
    a joint construction, and must not taint its metric's OTHER arms."""

    def _row(self, **overrides: Any) -> LiftEstimate:
        from increment.estimation.results import LiftEstimate

        fields: dict[str, Any] = {
            "metric": "refunds",
            "group_id": "treatment",
            "method": "unadjusted",
            "method_role": "decision",
            "estimand": "itt",
            "alternative": "two-sided",
            "null_lift": 0.0,
            "lift": None,
            "scale": "linear",
            "relative_confidence_set": None,
            "relative_unavailable_reason": "nonpositive_arm_mean",
            "abs_diff": -1.0,
            "abs_se": 0.05,
            "abs_lb": -1.1,
            "abs_ub": -0.9,
            "abs_reference_kind": "t",
            "abs_reference_df": 398.0,
            "reference_kind": "t",
            "reference_df": 398.0,
        }
        fields.update(overrides)
        return LiftEstimate(**fields)

    def test_a_nonpositive_arm_mean_row_alone_is_not_joint(self):
        from increment.readouts._common import _joint_relative_rows

        assert _joint_relative_rows([self._row()], metric="refunds") is False

    def test_a_genuine_joint_covariance_row_is_still_joint(self):
        from increment.readouts._common import _joint_relative_rows

        row = self._row(relative_unavailable_reason="joint_covariance_indefinite")
        assert _joint_relative_rows([row], metric="refunds") is True


class TestStatSigIsUnavailableWithoutSamplingEvidence:
    """``stat_sig()`` is tri-state: ``None`` when the row carries no usable
    sampling evidence, matching the readout frame, so an unavailable verdict is
    never read as a non-rejection."""

    def test_percentile_winsorized_primary_has_no_verdict(self):
        import numpy as np
        import pyarrow as pa

        from increment.semantics.models import AnalysisPlan
        from tests.analysis_factory import lift_rows

        rng = np.random.default_rng(3)
        n = 200
        table = pa.table(
            {
                "unit": list(range(2 * n)),
                "group": ["C"] * n + ["T"] * n,
                "revenue": np.concatenate([rng.lognormal(1.0, 1.0, n), rng.lognormal(1.3, 1.0, n)]),
            }
        )
        rows = lift_rows(
            view_readout(
                *from_frame(
                    table,
                    shape="summary",
                    unit="unit",
                    group="group",
                    control="C",
                    metrics=[
                        {
                            "name": "revenue",
                            "winsorization": {
                                "upper_percentile": 0.95,
                                "support": {"lower": 0, "upper": 1000, "provenance": "fixture"},
                            },
                        }
                    ],
                    plan=AnalysisPlan(primary="revenue"),
                )
            )
        )
        (row,) = rows
        assert row.confidence_set is not None
        assert row.sampling_available is False
        assert row.stat_sig() is None
        assert row.p_value() is None
        pytest.importorskip("coeftable")
        from increment.tables import estimates_to_readout, readout_table

        (readout,) = estimates_to_readout(rows)
        assert readout["stat_sig"] is None
        assert readout["failure_code"] == row.failure_code
        table = readout_table([readout])
        rendered = table.data
        assert rendered["stat_sig"].isna().all()
        # The verdict column renders beside a confidence-set text; wherever it renders
        # for this row it must read as unavailable, and the failure code is disclosed.
        if "Significant" in rendered.columns:
            assert rendered["Significant"].tolist() == ["Unavailable"]
        assert row.failure_code is not None
        assert row.failure_code in table.gt().as_raw_html()

    def test_failed_cell_has_no_verdict(self):
        row = LiftEstimate(
            metric="revenue",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            lift=None,
            failure_code="readout.cell.missing_metric_observations",
            failure_context={"reason": "no observations"},
        )
        assert row.stat_sig() is None
        assert row.p_value() is None

    def test_available_rows_keep_their_boolean_verdict(self):
        from increment.estimation.inference import infer_lift

        row = infer_lift(
            metric="m",
            group_id="t",
            method="unadjusted",
            method_role="decision",
            log_rr=0.1,
            se_t=0.02,
            se_c=0.02,
            alpha=0.05,
        )
        assert row.stat_sig() is True
        assert row.model_copy(update={"null_lift": 0.1}).stat_sig() is False


class TestDecisionAvailability:
    """``row_decision_available`` admits only sequential bounds that decide."""

    @pytest.mark.parametrize("status", ["unresolved", "abstained", "unavailable"])
    def test_undecided_sequential_bounds_are_unavailable(self, status):
        from increment.estimation.results import (
            DECIDABLE_SEQUENTIAL_STATUSES,
            row_decision_available,
        )

        assert status not in DECIDABLE_SEQUENTIAL_STATUSES
        row = SimpleNamespace(
            failure_code=None,
            sampling_available=True,
            prior_shrunk=False,
            low_reliability=False,
            confidence_set=None,
            sequential_result=SimpleNamespace(
                rejects=lambda: False, bounds=SimpleNamespace(status=status)
            ),
        )
        assert row_decision_available(cast("Any", row)) is False
        decided = SimpleNamespace(
            **{
                **vars(row),
                "sequential_result": SimpleNamespace(
                    rejects=lambda: False, bounds=SimpleNamespace(status="interval")
                ),
            }
        )
        assert row_decision_available(cast("Any", decided)) is True

    @pytest.mark.parametrize("status", ["unresolved", "abstained", "unavailable"])
    def test_a_rejection_stands_on_undecided_sequential_bounds(self, status):
        from increment.estimation.results import row_decision_available

        row = SimpleNamespace(
            failure_code=None,
            sampling_available=True,
            prior_shrunk=False,
            low_reliability=False,
            confidence_set=None,
            sequential_result=SimpleNamespace(
                rejects=lambda: True, bounds=SimpleNamespace(status=status)
            ),
        )
        assert row_decision_available(cast("Any", row), verdict=True) is True

    @pytest.mark.parametrize("status", ["unresolved", "abstained"])
    def test_consumers_report_an_undecided_sequential_row_as_unavailable(self, status):
        pytest.importorskip("coeftable")
        from increment.tables import _decision_available

        row = {"sequential_status": status, "stat_sig": False, "lower": 0.5, "higher": 2.0}
        assert _decision_available(row) is False
        pytest.importorskip("marimo")
        from increment.dashboard._format import result_outcome

        assert result_outcome(row).verdict == "unavailable"

    def test_unresolved_endpoint_yields_a_stable_construction_cause(self):
        from increment.estimation.results import row_construction_cause

        row = SimpleNamespace(
            failure_code=None,
            sampling_available=True,
            prior_shrunk=False,
            relative_unavailable_reason=None,
            sequential_result=SimpleNamespace(
                rejects=lambda: False,
                bounds=SimpleNamespace(
                    status="unresolved",
                    lower_certificate=SimpleNamespace(
                        status="domain", reason="lower tail diagnostic text"
                    ),
                    upper_certificate=SimpleNamespace(
                        status="unresolved",
                        reason="endpoint search exhausted 32 geometric expansions per side",
                    ),
                ),
            ),
        )
        assert row_construction_cause(cast("Any", row)) == "sequential.endpoint.unresolved"

    def test_abstained_endpoint_yields_a_stable_construction_cause(self):
        from increment.estimation.results import row_construction_cause

        row = SimpleNamespace(
            failure_code=None,
            sampling_available=True,
            prior_shrunk=False,
            relative_unavailable_reason=None,
            sequential_result=SimpleNamespace(
                rejects=lambda: False,
                bounds=SimpleNamespace(
                    status="abstained",
                    lower_certificate=SimpleNamespace(status="finite", reason=None),
                    upper_certificate=SimpleNamespace(
                        status="abstained",
                        reason="temporary singular-prefix abstention: nonempty Gaussian scatter is not positive definite",
                    ),
                ),
            ),
        )
        assert row_construction_cause(cast("Any", row)) == "sequential.endpoint.abstained"

    def test_decided_one_sided_sequence_has_no_construction_cause(self):
        from increment.estimation.results import row_construction_cause

        row = SimpleNamespace(
            failure_code=None,
            sampling_available=True,
            prior_shrunk=False,
            relative_unavailable_reason=None,
            sequential_result=SimpleNamespace(
                rejects=lambda: False,
                bounds=SimpleNamespace(
                    status="interval",
                    lower_certificate=SimpleNamespace(status="finite", reason=None),
                    upper_certificate=SimpleNamespace(
                        status="unbounded", reason="upper tail not requested"
                    ),
                ),
            ),
        )
        assert row_construction_cause(cast("Any", row)) is None

    def test_native_absolute_row_decides_on_its_own_scale(self):
        pytest.importorskip("coeftable")
        from increment.estimation.armstats import ScoreStats
        from increment.estimation.inference import infer_ate
        from increment.estimation.results import row_decision_alpha, row_decision_scale
        from increment.tables import estimates_to_readout

        row = infer_ate(
            metric="m",
            group_id="t",
            method="unadjusted",
            method_role="decision",
            alpha=0.05,
            alternative="two-sided",
            point=2.0,
            scores=ScoreStats(metric="m", contrast="t", n=100, sum_psi=0.0, sum_psi2=100.0),
            value_scale="absolute",
        )
        assert row.null_abs is None and row.value_scale == "absolute"
        assert row_decision_scale(row) == "absolute"
        assert row_decision_alpha(row) == pytest.approx(0.05)
        assert row.stat_sig() is True
        (readout,) = estimates_to_readout([row])
        assert readout["decision_scale"] == "absolute"
        assert readout["decision_available"] is True and readout["stat_sig"] is True
        pytest.importorskip("marimo")
        from increment.dashboard._format import null_text, primary_tone, result_outcome

        assert result_outcome(readout).verdict == "reject"
        assert null_text(readout) == "+0 absolute"
        assert primary_tone(readout) == "detected"

    def test_relative_margin_evidence_is_labelled(self):
        from increment.estimation.decision_types import ArmHypothesisKey
        from increment.estimation.engine import _raw_stats_evidence

        row = LiftEstimate(
            metric="refunds",
            group_id="treatment",
            method="unadjusted",
            method_role="decision",
            alternative="greater",
            null_lift=-0.05,
            lift=None,
            scale="linear",
            relative_unavailable_reason="nonpositive_arm_mean",
            abs_diff=-1.0,
            abs_se=0.05,
            abs_lb=-1.1,
            abs_ub=-0.9,
            abs_reference_kind="normal",
            reference_kind="normal",
        )
        evidence, failure = _raw_stats_evidence(
            row, ArmHypothesisKey("refunds", "treatment", "itt")
        )
        assert failure is None and evidence is not None
        assert evidence.p_value == 1.0
        assert evidence.reference == "relative_margin_conservative_nonrejection"


def test_arm_facts_are_optional_and_round_trip_in_saved_rows():
    row = LiftEstimate(
        metric="revenue",
        group_id="treatment",
        method="unadjusted",
        method_role="decision",
        lift=Estimate(value=0.3, lb=0.1, ub=0.5, level=0.95),
        n_control=4,
        n_treat=3,
        mean_control=10.0,
        mean_treat=13.0,
    )

    restored = LiftEstimate.model_validate_json(row.model_dump_json())

    assert (
        restored.n_control,
        restored.n_treat,
        restored.mean_control,
        restored.mean_treat,
    ) == (4, 3, 10.0, 13.0)
    empty = LiftEstimate(
        metric="m",
        group_id="t",
        method="m",
        method_role="decision",
        lift=Estimate(value=0.1),
    )
    assert "n_control" not in empty.model_dump()
