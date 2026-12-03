import copy
import math
import pickle
from fractions import Fraction
from typing import Any, cast

import pytest
from scipy.stats import t as _t

from increment.decision import ContrastDecisionProcedure, FixedInference, NoFamily
from increment.declarations import ContrastHypothesisKey
from increment.errors import CapabilityError, CodedError, InvalidRequestError
from increment.estimation.contrast import (
    ContrastPartition,
    ContrastStats,
    SwitchbackMetricStats,
    WindowContrastStats,
    estimate_contrast,
    reduce_contrast_partitions,
    unavailable_contrast,
)
from increment.estimation.contrast_results import ContrastResult
from increment.estimation.decision_types import DecisionFailure
from increment.estimation.results import contrast_p_value, contrast_stat_sig
from increment.estimation.switchback_windows import (
    series_moments,
    window_control_moments,
    window_difference,
    window_forecast_adjusted,
    window_ratio,
)
from increment.semantics.unit_cycle import UnitCycleTApproximation
from tests.estimation.test_unit_cycle_envelope import envelope
from tests.estimation.test_unit_cycle_envelope import stats as unit_stats


@pytest.mark.parametrize(
    "code,build",
    [
        (
            "estimation.contrast.contrast_reduction_least",
            lambda: reduce_contrast_partitions([]),
        ),
        (
            "estimation.contrast.stats_contraststats",
            lambda: estimate_contrast("not-a-stats", None),  # ty: ignore[invalid-argument-type]
        ),  # estimation/contrast.py::estimate_contrast
    ],
)
def test_contrast_refusal_carries_code(code, build):
    with pytest.raises(InvalidRequestError) as exc_info:
        build()
    assert exc_info.value.code == code


def _stats(**overrides):
    values: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "probability_ct": 0.5,
        "randomization_law": "independent_bernoulli_order",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "control_group": "control",
        "treatment_group": "treatment",
        "n_units": 4,
        "n_cycles": 12,
        "ct_cycles": 7,
        "tc_cycles": 5,
        "reference_delta": 10.0,
        "mean_residual": 2.0,
        "m2_delta": 6.0,
    }
    values.update(overrides)
    return ContrastStats(**values)


def _procedure(**overrides):
    values: dict[str, Any] = {
        "metric": "orders",
        "reference": UnitCycleTApproximation(),
        "role": "primary",
        "alternative": "two-sided",
        "null_abs": 0.0,
        "alpha": 0.05,
    }
    values.update(overrides)
    return ContrastDecisionProcedure(**values)


def test_estimate_uses_shifted_mean_and_unit_t_reference():
    result = estimate_contrast(_stats(), _procedure()).results[0]
    assert result.estimate is not None

    expected_se = math.sqrt(6.0 / (4 * 3))
    critical = _t.ppf(0.975, 3)
    assert result.estimate.value == 12.0
    assert result.standard_error == pytest.approx(expected_se)
    assert result.dof == 3.0
    assert result.estimate.lb == pytest.approx(12.0 - critical * expected_se)
    assert result.estimate.ub == pytest.approx(12.0 + critical * expected_se)
    assert result.estimate.level == 0.95
    assert result.estimand == "retained_window_total_difference"
    assert result.method == "switchback_unit_t_approximation"
    assert result.method_role == "decision"
    assert result.assignment == "switchback"
    assert result.inference == "fixed"
    assert result.reference == "unit_t_approximation"


def test_one_sided_alpha_doubles_display_level_and_any_maps_estimand():
    result = estimate_contrast(
        _stats(aggregation="any", probability_ct=0.8),
        _procedure(alternative="greater", alpha=0.025, role="guardrail"),
    ).results[0]
    assert result.estimate is not None

    assert result.estimate.level == pytest.approx(0.95)
    assert result.estimand == "retained_window_conversion_difference"
    assert result.aggregation == "any"
    assert result.probability_ct == 0.8
    assert result.role == "guardrail"


def test_large_reference_is_recovered_without_unshifted_cancellation():
    stats = _stats(
        n_units=2,
        reference_delta=1e308,
        mean_residual=-1e292,
        m2_delta=0.0,
    )
    result = estimate_contrast(stats, _procedure()).results[0]
    assert result.estimate is not None

    assert result.estimate.value == math.fsum((stats.reference_delta, stats.mean_residual))
    assert math.isfinite(result.estimate.value)
    assert result.standard_error == 0.0


def test_minimum_positive_subnormal_m2_preserves_positive_standard_error():
    m2_delta = math.nextafter(0.0, 1.0)
    stats = _stats(n_units=2, m2_delta=m2_delta)

    result = estimate_contrast(stats, _procedure()).results[0]

    expected_se = math.sqrt(m2_delta) / math.sqrt(1.0) / math.sqrt(2.0)
    assert result.standard_error == pytest.approx(expected_se)
    assert result.standard_error is not None and result.standard_error > 0.0


def test_equal_group_labels_are_rejected_during_stats_revalidation():
    values = _stats().model_dump()
    values.update(control_group="same", treatment_group="same")
    stats = ContrastStats.model_construct(**values)

    with pytest.raises(InvalidRequestError) as revalidation_exc:
        estimate_contrast(stats, _procedure()).results[0]
    assert (
        revalidation_exc.value.code == "estimation.contrast.contrast_stats.control_group_treatment"
    )


def test_equal_group_labels_are_rejected_during_stats_construction():
    with pytest.raises(InvalidRequestError) as construction_exc:
        _stats(control_group="same", treatment_group="same")
    assert (
        construction_exc.value.code == "estimation.contrast.contrast_stats.control_group_treatment"
    )


def _partition(**overrides):
    values: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "probability_ct": 0.5,
        "randomization_law": "independent_bernoulli_order",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "control_group": "control",
        "treatment_group": "treatment",
        "unit_deltas": {"unit": 1.0},
        "cycles_by_unit": {"unit": 1},
    }
    values.update(overrides)
    return ContrastPartition(**values)


def test_partition_empty_unit_guards_share_one_code():
    with pytest.raises(InvalidRequestError) as via_unit_deltas:
        _partition(unit_deltas={})
    with pytest.raises(InvalidRequestError) as via_cycles:
        _partition(cycles_by_unit={})

    assert via_unit_deltas.value.code == "estimation.contrast.contrast_partition.contain_least_one"
    assert via_cycles.value.code == via_unit_deltas.value.code


def test_partition_equal_group_labels_share_stats_code():
    with pytest.raises(InvalidRequestError) as raised:
        _partition(control_group="same", treatment_group="same")
    assert raised.value.code == "estimation.contrast.contrast_stats.control_group_treatment"


def test_partition_reduction_nonfinite_centered_moments_share_one_code():
    common: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "probability_ct": 0.5,
        "randomization_law": "independent_bernoulli_order",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "control_group": "control",
        "treatment_group": "treatment",
    }
    parts = [
        ContrastPartition(**common, unit_deltas={"a": 7.5e307}, cycles_by_unit={"a": 1}),
        ContrastPartition(**common, unit_deltas={"b": -7.5e307}, cycles_by_unit={"b": 1}),
    ]
    with pytest.raises(InvalidRequestError) as raised:
        reduce_contrast_partitions(parts)
    assert raised.value.code == "estimation.contrast.contrast_reduction_delta_mean_finite"


def test_partition_reduction_produces_estimable_unit_t_stats():
    common: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "probability_ct": 0.5,
        "randomization_law": "independent_bernoulli_order",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "control_group": "control",
        "treatment_group": "treatment",
    }
    stats = reduce_contrast_partitions(
        [
            ContrastPartition(
                **common,
                unit_deltas={"a": 1.0, "b": 3.0},
                cycles_by_unit={"a": 2, "b": 2},
                ct_counts_by_unit={"a": 1, "b": 2},
            ),
            ContrastPartition(
                **common,
                unit_deltas={"c": 5.0},
                cycles_by_unit={"c": 2},
                ct_counts_by_unit={"c": 0},
            ),
        ]
    )
    result = estimate_contrast(stats, _procedure()).results[0]
    assert result.estimate is not None

    assert stats.n_units == 3
    assert stats.n_cycles == 6
    assert (stats.ct_cycles, stats.tc_cycles) == (3, 3)
    assert (result.ct_cycles, result.tc_cycles) == (3, 3)
    assert result.estimate.value == pytest.approx(3.0)
    assert result.dof == 2.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_units": 1},
        {"reference_delta": float("inf")},
        {"mean_residual": float("nan")},
        {"m2_delta": -1.0},
        {"ct_cycles": 6},
    ],
)
def test_invalid_stats_are_refused(overrides):
    # model_construct bypasses the constructor, exercising estimator-side
    # revalidation rather than pydantic's constructor validation.
    stats = ContrastStats.model_construct(**{**_stats().model_dump(), **overrides})
    with pytest.raises((TypeError, ValueError)):
        estimate_contrast(stats, _procedure()).results[0]


def test_metric_identity_and_input_types_are_defensive():
    with pytest.raises(InvalidRequestError) as metric_exc:
        estimate_contrast(_stats(), _procedure(metric="revenue")).results[0]
    assert metric_exc.value.code == "estimation.contrast.contrast_stats_metric"
    with pytest.raises(InvalidRequestError) as stats_exc:
        estimate_contrast(cast(ContrastStats, object()), _procedure()).results[0]
    assert stats_exc.value.code == "estimation.contrast.stats_contraststats"
    with pytest.raises(InvalidRequestError) as procedure_exc:
        estimate_contrast(_stats(), cast(ContrastDecisionProcedure, object())).results[0]
    assert procedure_exc.value.code == "estimation.contrast.procedure_contrastdecisionprocedure"


def test_sequential_and_multiplicity_instances_are_refused():
    sequential = _procedure().model_construct(
        metric="orders",
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
        family=NoFamily(),
        inference=FixedInference.model_construct(kind="always_valid"),
    )
    with pytest.raises(CapabilityError) as sequential_exc:
        estimate_contrast(_stats(), sequential).results[0]
    assert sequential_exc.value.code == "contrast.inference"

    multiplicity = _procedure().model_construct(
        metric="orders",
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
        family=NoFamily.model_construct(kind="bonferroni"),
        inference=FixedInference(),
    )
    with pytest.raises(CapabilityError) as multiplicity_exc:
        estimate_contrast(_stats(), multiplicity).results[0]
    assert multiplicity_exc.value.code == "contrast.decision"


def test_unsupported_metric_shape_is_refused_before_computation():
    values = _stats().model_dump()
    values["aggregation"] = "ratio"
    stats = ContrastStats.model_construct(**values)
    with pytest.raises(CapabilityError) as ratio_exc:
        estimate_contrast(stats, _procedure()).results[0]
    assert ratio_exc.value.code == "contrast.metric"


class TestTinyAlphaContrastEndToEnd:
    """A small but valid alpha (family-corrected) must produce an interval, not
    a rounding artifact: the quantile must come from the tail, and the reported
    level rounds to 1.0 so the requested rate has to be carried alongside it."""

    def test_a_tiny_alpha_contrast_reports_its_interval(self):
        result = estimate_contrast(_stats(), _procedure(alpha=1e-20)).results[0]
        estimate = result.estimate
        assert estimate is not None

        lb, ub = estimate.lb, estimate.ub
        assert lb is not None
        assert ub is not None
        assert math.isfinite(lb)
        assert math.isfinite(ub)
        assert ub > lb
        # level rounds to exactly 1.0 at this alpha; alpha carries the truth.
        assert estimate.level == 1.0
        assert estimate.alpha == pytest.approx(1e-20)

    def test_an_ordinary_alpha_is_unchanged(self):
        result = estimate_contrast(_stats(), _procedure(alpha=0.05)).results[0]
        estimate = result.estimate
        assert estimate is not None
        assert estimate.level == pytest.approx(0.95)


A = ((True, True, False, False), (10, 12, 7, 9))
B = ((True, True, True, False, False), (5, 9, 7, 4, 6))


def _make_window_stats(*units, **overrides):
    """Folds one (arms, outcomes[, denominators]) tuple per unit, as the reducer does."""
    values: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "probability_ct": None,
        "randomization_law": "bernoulli_window",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 1,
        "retained_steps": 1,
        "control_group": "control",
        "treatment_group": "treatment",
        "n_units": len(units),
        "n_cycles": sum(len(unit[0]) for unit in units),
        "periods_per_cycle": 1,
        "treatment_probability": 0.5,
        "series": tuple(series_moments(*unit) for unit in units),
    }
    values.update(overrides)
    return WindowContrastStats(**values)


def _window_procedure(**overrides):
    """The window law takes no reference; a unit reference is refused."""
    return _procedure(**{"reference": None, **overrides})


def test_window_stats_produce_welch_row_with_fractional_dof():
    (row,) = estimate_contrast(_make_window_stats(A, B), _window_procedure()).results
    assert row.method == "switchback_window_welch_t"
    assert row.reference == "window_welch_t"
    assert row.reference_qualification is not None
    assert row.dof == pytest.approx(73441 / 15233)
    assert row.estimate is not None
    assert row.estimate.value == pytest.approx(22 / 9)
    half = _t.isf(0.025, 73441 / 15233) * math.sqrt(271 / 243)
    assert row.estimate.lb == pytest.approx(22 / 9 - half, rel=1e-12)
    assert row.estimate.ub == pytest.approx(22 / 9 + half, rel=1e-12)


def test_window_result_round_trips_json_pickle_and_deepcopy():
    (row,) = estimate_contrast(_make_window_stats(A, B), _window_procedure()).results
    assert pickle.loads(pickle.dumps(row)) == row
    assert copy.deepcopy(row) == row
    assert ContrastResult.model_validate_json(row.model_dump_json()) == row


def test_window_stats_need_no_reference_and_refuse_one():
    stats = _make_window_stats(A, B)
    assert estimate_contrast(stats, _window_procedure(reference=None)).results
    with pytest.raises(CodedError) as caught:
        estimate_contrast(stats, _window_procedure(reference=UnitCycleTApproximation()))
    assert caught.value.code == "source.switchback.contrast_reference"
    assert caught.value.context["metrics"] == ("orders",)
    assert caught.value.context["reason"] == "window_law_reference"


def test_window_verdict_reads_the_reported_p_value_at_the_boundary():
    # Hand p: t = (22/9)/sqrt(271/243), dof = 73441/15233. Alpha does not move p.
    p_hand = 2 * _t.sf((22 / 9) / math.sqrt(271 / 243), 73441 / 15233)
    (row,) = estimate_contrast(_make_window_stats(A, B), _window_procedure(alpha=0.05)).results
    p = contrast_p_value(row)
    assert p == pytest.approx(p_hand, rel=1e-12)
    assert p is not None
    # alpha = p puts an interval bound on the null up to rounding; the verdict follows p < alpha.
    for alpha, rejects in ((p, False), (math.nextafter(p, 1.0), True)):
        (edge,) = estimate_contrast(
            _make_window_stats(A, B), _window_procedure(alpha=alpha)
        ).results
        assert contrast_p_value(edge) == p
        assert contrast_stat_sig(edge) is rejects


def test_zero_variance_window_mean_reports_zero_standard_error_row():
    stats = _make_window_stats(((True, True, False, False), (5, 5, 3, 3)))
    (row,) = estimate_contrast(stats, _window_procedure()).results
    assert row.failure_context is not None
    assert (row.failure_code, row.failure_context["reason"]) == (
        "evidence.p_value.unavailable",
        "zero_standard_error",
    )
    assert row.estimate is not None and row.estimate.value == 2.0
    assert row.standard_error == 0 and row.dof is None
    assert row.estimate.lb is None and row.estimate.ub is None


def test_window_stats_refuse_an_arm_with_one_window():
    with pytest.raises(CodedError) as caught:
        _make_window_stats(((True, False, False), (1, 2, 3)))
    assert caught.value.code == "estimation.contrast.metric_components"


def test_window_stats_refuse_a_series_outside_the_admission_rule():
    # One treated window of four is below the two-per-arm admission floor.
    with pytest.raises(CodedError) as caught:
        _make_window_stats(((True, False, False, False), (1, 2, 3, 4)))
    assert caught.value.code == "estimation.contrast.metric_components"


def test_window_difference_overflow_reports_an_unavailable_row():
    """Overflowing window moments are an unavailable row, not a refused contrast."""
    huge = ((True, True, False, False), (1e308, 1.7e308, -1e308, -1.7e308))
    (row,) = estimate_contrast(_make_window_stats(huge, B), _window_procedure()).results
    assert row.failure_code == "evidence.p_value.unavailable"
    assert row.failure_context is not None
    assert row.failure_context["reason"] == "numeric_range"


def _window_metric_fields(**overrides):
    values: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "ratio",
        "probability_ct": None,
        "randomization_law": "bernoulli_window",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 1,
        "retained_steps": 1,
        "control_group": "control",
        "treatment_group": "treatment",
        "n_units": 3,
        "n_cycles": 6,
        "periods_per_cycle": 1,
        "treatment_probability": 0.5,
    }
    values.update(overrides)
    return values


def test_window_law_is_refused_by_switchback_metric_stats():
    with pytest.raises(CodedError) as caught:
        SwitchbackMetricStats(**_window_metric_fields(), ratio_components=((Fraction(1),) * 4,) * 3)
    assert caught.value.code == "estimation.contrast.metric_components"


def test_window_law_is_refused_by_contrast_stats():
    with pytest.raises(CodedError) as caught:
        ContrastStats(
            **_window_metric_fields(
                aggregation="sum", reference_delta=1.0, mean_residual=0.0, m2_delta=1.0
            )
        )
    assert caught.value.code == "estimation.contrast.metric_components"


def test_window_stats_refuse_a_window_count_that_disagrees_with_the_series():
    with pytest.raises(CodedError) as caught:
        _make_window_stats(A, B, n_cycles=8)
    assert caught.value.code == "estimation.contrast.metric_components"


def test_shared_block_window_stats_count_windows_against_blocks():
    stats = _make_window_stats(
        A, independence_grain="shared_block", n_units=2, n_blocks=4, n_cycles=8
    )
    (row,) = estimate_contrast(stats, _window_procedure()).results
    assert row.method == "switchback_window_welch_t"
    assert row.estimate is not None
    fit = window_difference((series_moments(*A),))
    assert fit.point is not None
    assert row.estimate.value == pytest.approx(fit.point)


def test_window_stats_refuse_a_non_window_randomization_law():
    with pytest.raises(CodedError) as caught:
        _make_window_stats(
            A,
            B,
            randomization_law="independent_bernoulli_order",
            periods_per_cycle=None,
            treatment_probability=None,
            probability_ct=0.5,
        )
    assert caught.value.code == "estimation.contrast.metric_components"


FORECAST_UNITS = (
    ((True, True, True, False, False, False), (10, 12, 11, 7, 9, 8), (9, 11, 10, 6, 8, 7)),
    ((True, True, True, False, False, False), (5, 9, 7, 4, 6, 8), (5, 8, 6, 4, 5, 7)),
)
RATIO_UNITS = (
    ((True, True, False, False), (10, 12, 7, 9), (2, 3, 2, 3)),
    ((True, True, True, False, False), (5, 9, 7, 4, 6), (1, 2, 2, 1, 3)),
)


def test_forecast_adjusted_window_row_uses_the_forecast_route():
    stats = _make_window_stats(
        *((arms, ys) for arms, ys, _ in FORECAST_UNITS),
        forecast_column="forecast",
        window_rows=tuple(
            tuple((arm, Fraction(y), Fraction(f)) for arm, y, f in zip(arms, ys, fs, strict=True))
            for arms, ys, fs in FORECAST_UNITS
        ),
    )
    (row,) = estimate_contrast(stats, _window_procedure(forecast_column="forecast")).results
    point = window_forecast_adjusted(
        [arms for arms, _, _ in FORECAST_UNITS],
        [ys for _, ys, _ in FORECAST_UNITS],
        [fs for _, _, fs in FORECAST_UNITS],
    ).point
    unadjusted = window_difference(
        [series_moments(arms, ys) for arms, ys, _ in FORECAST_UNITS]
    ).point
    assert point is not None and unadjusted is not None
    assert row.method == "switchback_window_welch_t"
    assert row.estimate is not None
    assert row.estimate.value == pytest.approx(point)
    assert row.estimate.value != pytest.approx(unadjusted)


def test_window_ratio_row_uses_the_ratio_route():
    stats = _make_window_stats(*RATIO_UNITS, aggregation="ratio")
    (row,) = estimate_contrast(stats, _window_procedure()).results
    fit = window_ratio([series_moments(*unit) for unit in RATIO_UNITS], alpha=0.05)
    assert row.method == "switchback_window_welch_t"
    assert row.estimate is not None
    assert fit.point is not None
    assert row.estimate.value == pytest.approx(fit.point)
    assert row.dof == pytest.approx(fit.dof)


def _sample(deltas, controls, **changes):
    """Unit-cycle stats for one replicate per unit, with control moments."""
    d = [Fraction(x) for x in deltas]
    c = [Fraction(x) for x in controls]
    n = len(d)
    dbar, cbar = sum(d) / n, sum(c) / n
    values = {
        "metric": "orders",
        "n_units": n,
        "n_cycles": n,
        "ct_cycles": n,
        "tc_cycles": 0,
        "reference_delta": float(d[0]),
        "mean_residual": float(dbar - d[0]),
        "m2_delta": float(sum((x - dbar) ** 2 for x in d)),
        "reference_control": float(c[0]),
        "mean_control_residual": float(cbar - c[0]),
        "m2_control": float(sum((y - cbar) ** 2 for y in c)),
        "c2_delta_control": float(sum((x - dbar) * (y - cbar) for x, y in zip(d, c, strict=True))),
        "exact_delta_total": sum(d).as_integer_ratio(),
    }
    values.update(changes)
    return unit_stats(**values)


def _percent_row(stats, **changes):
    return estimate_contrast(stats, _procedure(**changes)).results[0]


def test_percent_lift_is_the_fieller_set_on_the_replicate_t():
    # a = 2, c = 11, var_a = var_c = 1/3, cov = 1/6, df = 2. With q = t.isf(.025, 2):
    # bounds are roots of (c² − q²/3)θ² − 2(ac − q²/6)θ + (a² − q²/3) = 0 → (−0.0498461, 0.3792842)
    row = _percent_row(_sample((2, 3, 1), (10, 12, 11)))
    q2 = _t.isf(0.025, 2) ** 2
    A, B, C = 121 - q2 / 3, 22 - q2 / 6, 4 - q2 / 3
    lo = (B - math.sqrt(B * B - A * C)) / A
    hi = (B + math.sqrt(B * B - A * C)) / A
    assert row.lift.value == 2 / 11
    assert row.mean_control == 11.0
    assert (row.lift.lb, row.lift.ub) == pytest.approx((lo, hi), rel=1e-12)
    assert row.relative_unavailable_reason is None
    assert row.estimate.value == 2.0


def test_relative_p_value_at_zero_equals_the_additive_p_value():
    # t = 2 / sqrt(1/3), df 2 → p = 2·t.sf(3.4641016, 2) = 0.0741799
    row = _percent_row(_sample((2, 3, 1), (10, 12, 11)))
    assert row.relative_confidence_set.p_value(0.0) == pytest.approx(
        contrast_p_value(row), rel=1e-12
    )
    assert contrast_p_value(row) == pytest.approx(2 * _t.sf(2 / math.sqrt(1 / 3), 2), rel=1e-12)


def test_weak_control_level_keeps_the_set_without_bounds():
    # D = (2, 3, 1), C = (2, 0, 1): a = 2, c = 1, var_a = 2/6 = 1/3, var_c = 2/6 = 1/3,
    # S_DC = 0·1 + 1·(−1) + (−1)·0 = −1 → cov = −1/6. q² = t.isf(.025, 2)² = 18.513.
    # A = c² − q²/3 = −5.171 < 0; B = ac − q²·cov = 2 + 18.513/6 = 5.0855; C = a² − q²/3 = −2.171;
    # B² − AC = 14.636 > 0 → disconnected: θ ≤ (B + √14.636)/A = −1.7233 or θ ≥ (B − √14.636)/A = −0.2436
    row = _percent_row(_sample((2, 3, 1), (2, 0, 1)))
    assert (row.lift.value, row.lift.lb, row.lift.ub) == (2.0, None, None)
    assert row.relative_unavailable_reason is None
    assert row.relative_error_code is None
    assert row.relative_confidence_set.geometry == "disconnected"
    (low, _), (_, high) = row.relative_confidence_set.intervals
    assert (low, high) == (None, None)
    assert row.estimate.lb is not None


def test_four_noisy_replicates_give_a_point_without_bounds():
    # n = 4, D = (3, 1, 2, 2), C = (6, 0, 4, 2): a = 2, c = 3, var_a = 2/12, var_c = 20/12, cov = 6/12.
    # c² = 9 ≤ t.isf(.025, 3)²·20/12 = 16.88 → disconnected: θ ≤ −0.6733 or θ ≥ 0.4358
    row = _percent_row(_sample((3, 1, 2, 2), (6, 0, 4, 2)))
    assert row.lift.value == 2 / 3
    assert row.lift.lb is None and row.lift.ub is None
    assert row.relative_unavailable_reason is None
    assert row.relative_confidence_set.geometry == "disconnected"


def test_overflowing_control_level_is_unrecorded_and_keeps_the_additive_row():
    row = _percent_row(
        _sample((2, 3, 1), (10, 12, 11), reference_control=1.5e308, mean_control_residual=1.5e308)
    )
    assert (row.lift, row.mean_control) == (None, None)
    assert row.relative_unavailable_reason == "control_level_unrecorded"
    assert row.estimate.value == 2.0


def test_negative_control_level_has_no_percent_point():
    row = _percent_row(_sample((2, 3, 1), (-10, -12, -11)))
    assert row.lift is None
    assert row.mean_control == -11.0
    assert row.relative_unavailable_reason == "nonpositive_arm_mean"
    assert row.estimate.value == 2.0
    assert row.estimate.lb is not None


def test_zero_control_level_has_no_percent_point():
    row = _percent_row(_sample((2, 3, 1), (1, -1, 0)))
    assert (row.lift, row.mean_control, row.relative_unavailable_reason) == (
        None,
        0.0,
        "zero_denominator",
    )


def test_constant_control_level_with_varying_effect_keeps_point_only():
    row = _percent_row(_sample((2, 3, 1), (11, 11, 11)))
    assert (row.lift.value, row.lift.lb, row.relative_unavailable_reason) == (
        2 / 11,
        None,
        "zero_variance",
    )


def test_proportional_replicates_have_zero_relative_variance():
    # D = 0.2·C exactly: S_DD = 2, S_CC = 50, S_DC = 10 -> determinant 0, a/c = 0.2.
    row = _percent_row(_sample((2, 3, 4), (10, 15, 20)))
    assert (row.lift.value, row.relative_unavailable_reason) == (
        0.2,
        "zero_relative_variance",
    )


def test_zero_standard_error_passes_through_with_the_percent_point():
    row = _percent_row(_sample((2, 2, 2), (10, 12, 11)))
    assert row.failure_context["reason"] == "zero_standard_error"
    assert (row.lift.value, row.lift.lb, row.relative_unavailable_reason) == (
        2 / 11,
        None,
        "zero_standard_error",
    )


def test_evidence_without_control_moments_reports_control_level_unrecorded():
    row = _percent_row(
        unit_stats(
            metric="orders",
            n_units=3,
            n_cycles=3,
            ct_cycles=3,
            tc_cycles=0,
            reference_delta=2.0,
            m2_delta=2.0,
        )
    )
    assert (row.lift, row.relative_unavailable_reason) == (None, "control_level_unrecorded")


@pytest.mark.parametrize(
    "build,construction",
    [
        (
            lambda: _make_window_stats(*RATIO_UNITS, aggregation="ratio"),
            "ratio",
        ),
        (
            lambda: _make_window_stats(
                *((arms, ys) for arms, ys, _ in FORECAST_UNITS),
                forecast_column="forecast",
                window_rows=tuple(
                    tuple(
                        (arm, Fraction(y), Fraction(f))
                        for arm, y, f in zip(arms, ys, fs, strict=True)
                    )
                    for arms, ys, fs in FORECAST_UNITS
                ),
            ),
            "forecast_adjusted",
        ),
        (lambda: unit_stats(metric="orders"), "variance_envelope"),
    ],
)
def test_unbuilt_constructions_keep_the_additive_row(build, construction):
    stats = build()
    if construction == "ratio":
        procedure = _window_procedure()
    elif construction == "forecast_adjusted":
        procedure = _window_procedure(forecast_column="forecast")
    else:
        procedure = _procedure(reference=envelope(metric="orders"))
    row = estimate_contrast(stats, procedure).results[0]
    if construction == "ratio":
        expected = window_ratio([series_moments(*unit) for unit in RATIO_UNITS], alpha=0.05).point
    elif construction == "forecast_adjusted":
        expected = window_forecast_adjusted(
            [arms for arms, _, _ in FORECAST_UNITS],
            [ys for _, ys, _ in FORECAST_UNITS],
            [fs for _, _, fs in FORECAST_UNITS],
        ).point
    else:
        expected = 1.25
    assert row.estimate is not None and row.estimate.value == pytest.approx(expected)
    assert row.relative_unavailable_reason == "unsupported_construction"
    assert row.relative_error_code == "estimation.contrast.percent_lift_unavailable"
    assert row.relative_error_context is not None
    assert row.relative_error_context["construction"] == construction
    assert row.lift is None


def test_one_sided_rows_show_the_central_percent_interval():
    row = _percent_row(_sample((2, 3, 1), (10, 12, 11)), alternative="greater")
    assert row.lift.alpha == 0.1
    assert row.lift.lb is not None
    assert row.lift.ub is not None


def test_window_row_without_point_carries_its_failure_reason():
    failure = DecisionFailure(
        ContrastHypothesisKey("orders", "control", "treatment"),
        "evidence.p_value.unavailable",
        {"reason": "insufficient_replicates", "metric": "orders"},
    )
    row = unavailable_contrast(_make_window_stats(A), _window_procedure(), failure)
    assert (row.lift, row.relative_unavailable_reason) == (None, "insufficient_replicates")


A6 = ((True, True, False, False, False, False), (10, 12, 7, 9, 8, 8))
B6 = ((True, True, True, False, False, False), (5, 9, 7, 4, 6, 5))
ROSTER6 = ((True, True, False, False, False, False), (8, 10, 7, 6.5, 7, 6.5))  # mean of A6, S6


def test_window_percent_lift_two_stores():
    # a = 5/2, c = 13/2, var_a = 17/24, var_c = 1/8, cov = -1/8, df = 867/211 (Satterthwaite)
    row = estimate_contrast(_make_window_stats(A6, B6), _window_procedure()).results[0]
    assert row.lift is not None and row.relative_confidence_set is not None
    q2 = _t.isf(0.025, 867 / 211) ** 2
    A, B, C = 169 / 4 - q2 / 8, 65 / 4 + q2 / 8, 25 / 4 - q2 * 17 / 24
    lo = (B - math.sqrt(B * B - A * C)) / A
    hi = (B + math.sqrt(B * B - A * C)) / A
    assert row.lift.value == pytest.approx(5 / 13, rel=1e-15)
    assert (row.lift.lb, row.lift.ub) == pytest.approx((lo, hi), rel=1e-12)
    assert row.relative_confidence_set.p_value(0.0) == pytest.approx(
        contrast_p_value(row), rel=1e-12
    )


def test_shared_window_series_percent_lift():
    # roster mean: control windows (7, 6.5, 7, 6.5), mean 27/4, var_c = 1/48, cov = -1/48;
    # a = 9/4 -> 1/3
    stats = _make_window_stats(
        ROSTER6, independence_grain="shared_block", n_units=2, n_blocks=6, n_cycles=12
    )
    mean_c, _, var_c, cov_ac = window_control_moments(stats.series)
    assert (mean_c, var_c, cov_ac) == (Fraction(27, 4), Fraction(1, 48), Fraction(-1, 48))
    row = estimate_contrast(stats, _window_procedure()).results[0]
    assert row.lift is not None
    assert row.lift.value == pytest.approx(1 / 3, rel=1e-15)
    assert row.mean_control == 6.75


def test_window_control_without_spread_keeps_point_only():
    # control windows both 8: var_c = 0 < var_a = 1 -> point 3 / level 8, no bounds
    stats = _make_window_stats(((True, True, False, False), (10, 12, 8, 8)))
    row = estimate_contrast(stats, _window_procedure()).results[0]
    assert row.lift is not None
    assert (row.lift.value, row.lift.lb, row.relative_unavailable_reason) == (
        0.375,
        None,
        "zero_variance",
    )


def test_zero_spread_window_percent_point_passes_zero_standard_error():
    # treated windows (5, 5), control (3, 3): point 5-3 = 2, level 3, theta = 2/3
    # s1^2 = s0^2 = 0, so var_a = 0
    row = estimate_contrast(
        _make_window_stats(((True, True, False, False), (5, 5, 3, 3))), _window_procedure()
    ).results[0]
    assert row.lift is not None
    assert (row.lift.value, row.lift.lb, row.relative_unavailable_reason) == (
        2 / 3,
        None,
        "zero_standard_error",
    )


def test_window_overflowing_spread_keeps_a_row_with_a_reason():
    # float-limit outcomes: the window spread overflows, so the additive fit is numeric_range
    # ybar1 = 0 and ybar0 = 5e306 (the level), so point = -ybar0 = -level -> -1.0
    stats = _make_window_stats(((True, True, False, False), (1.7e308, -1.7e308, 1.7e308, -1.6e308)))
    row = estimate_contrast(stats, _window_procedure()).results[0]
    assert row.lift is not None
    assert (row.lift.value, row.relative_unavailable_reason) == (-1.0, "numeric_range")
