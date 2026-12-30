"""One estimate per experiment: what a saved result gives a program, and which definitions agree."""

import dataclasses
import math
from datetime import date, datetime, timedelta

import polars as pl
import pytest

import increment as incr
from increment import measure
from increment.program.reading import agree, read
from increment.sample_ratio import SampleRatio

from .program_support import (
    CONSISTENT,
    MISMATCH,
    UNAVAILABLE,
    arms_row,
    result,
    row,
)
from .warehouse_support import connect


def arm_variance(c=10.0, se_c=0.3, t=11.0, se_t=0.4):
    """The variance of log(t / c) from the arms' errors: (se / average)^2 per arm."""
    return (se_c / c) ** 2 + (se_t / t) ** 2


def welch(se_c, n_c, se_t, n_t):
    """Welch-Satterthwaite degrees of freedom with arm degrees of freedom n - 1."""
    a, b = se_c**2, se_t**2
    return (a + b) ** 2 / (a * a / (n_c - 1) + b * b / (n_t - 1))


def want(**fields):
    return fields


# Each row names the fields it asserts on each scale.
CASES = [
    pytest.param(
        result([arms_row()]),
        "y",
        None,
        {
            "lift": want(
                y=math.log(1.1),
                v=0.04**2,
                q_control=(0.3 / 10) ** 2,
                q_treatment=(0.4 / 11) ** 2,
                plain=False,
                reason=None,
            ),
            "diff": want(y=1.0, v=0.5**2, plain=False, reason=None),
        },
        id="1-plain-mean-as-estimated",
    ),
    pytest.param(
        result([arms_row()], [incr.mean("y", covariate="x")]),
        "y",
        None,
        {
            "lift": want(
                y=math.log(1.1),
                v=0.04**2,
                q_control=(0.3 / 10) ** 2,
                q_treatment=(0.4 / 11) ** 2,
                plain=False,
                reason=None,
            ),
            "diff": want(y=1.0, v=0.5**2, plain=False, reason=None),
        },
        id="2-covariate-even-as-estimated",
    ),
    pytest.param(
        result([arms_row(n_control=9000, n_treatment=1000)], [incr.mean("y", covariate="x")]),
        "y",
        None,
        {
            "lift": want(
                y=math.log(1.1),
                v=arm_variance(),
                plain=True,
                reason=None,
                notes=("read_plain", "small_arms"),
                df=welch(0.3 / 10, 9000, 0.4 / 11, 1000),
                q_control=(0.3 / 10) ** 2,
                q_treatment=(0.4 / 11) ** 2,
            ),
            "diff": want(
                y=1.0,
                v=0.3**2 + 0.4**2,
                df=welch(0.3, 9000, 0.4, 1000),
                plain=True,
                reason=None,
                notes=("read_plain", "small_arms"),
            ),
        },
        id="3-covariate-uneven-plain",
    ),
    pytest.param(
        result(
            [arms_row(n_control=9000, n_treatment=1000, arm_errors=False)],
            [incr.mean("y", covariate="x")],
        ),
        "y",
        None,
        {
            "lift": want(reason="no_plain_estimate", plain=False),
            "diff": want(reason="no_plain_estimate", plain=False),
        },
        id="4-covariate-uneven-without-arm-errors",
    ),
    pytest.param(
        result([arms_row()], sequential=incr.Sequential(method="asymptotic")),
        "y",
        None,
        {
            "lift": want(
                y=math.log(1.1),
                v=arm_variance(),
                plain=True,
                monitored=True,
                notes=("monitored",),
                reason=None,
                df=welch(0.3 / 10, 5000, 0.4 / 11, 5000),
                q_control=(0.3 / 10) ** 2,
                q_treatment=(0.4 / 11) ** 2,
            ),
            "diff": want(
                y=1.0,
                v=0.3**2 + 0.4**2,
                df=welch(0.3, 5000, 0.4, 5000),
                plain=True,
                monitored=True,
                notes=("monitored",),
                reason=None,
            ),
        },
        id="5-looks-plain-estimate",
    ),
    pytest.param(
        result([arms_row(arm_errors=False)], sequential=incr.Sequential(method="asymptotic")),
        "y",
        None,
        {
            "lift": want(reason="no_plain_estimate", monitored=True),
            "diff": want(reason="no_plain_estimate", monitored=True),
        },
        id="6-looks-without-arm-errors",
    ),
    pytest.param(
        result(
            [arms_row(extra={"control_se": 3.1, "treatment_se": 4.4})],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="unreliable_lift", y=None),
            "diff": want(y=1.0, v=3.1**2 + 4.4**2, reason=None),
        },
        id="6b-looks-arms-too-noisy-for-a-lift",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    control=0.005, extra={"control_se": 0.2, "treatment_se": 0.4}, log_lift_se=0.3
                )
            ],
            [incr.mean("y", covariate="x")],
        ),
        "y",
        None,
        {
            "lift": want(reason="unreliable_lift", y=None),
            "diff": want(reason=None, y=1.0),
        },
        id="6c-covariate-even-arms-noisy-plain-control",
    ),
    pytest.param(
        result([arms_row(arm_errors=False, log_lift_se=0.6)]),
        "y",
        None,
        {"lift": want(reason="unreliable_lift", y=None)},
        id="6d-estimate-log-error-too-large",
    ),
    pytest.param(
        result(
            [arms_row(extra={"control_se": 3.0, "treatment_se": 4.0})],
            [incr.mean("y", covariate="x")],
        ),
        "y",
        None,
        {"lift": want(reason=None, y=math.log(1.1), q_control=0.09, q_treatment=(4.0 / 11) ** 2)},
        id="6e-covariate-even-arms-small-plain-errors",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    control=-0.01, extra={"control_se": 0.2, "treatment_se": 0.4}, log_lift_se=0.3
                )
            ],
            [incr.mean("y", covariate="x")],
        ),
        "y",
        None,
        {
            "lift": want(reason="unreliable_lift", y=None),
            "diff": want(reason=None, y=1.0),
        },
        id="6f-covariate-even-arms-nonpositive-plain-control",
    ),
    pytest.param(
        result([arms_row()], sample_ratio=MISMATCH),
        "y",
        None,
        {
            "lift": want(reason="allocation_mismatch", y=None),
            "diff": want(reason="allocation_mismatch", y=None),
        },
        id="7a-sample-ratio-mismatch",
    ),
    pytest.param(
        result([arms_row()], sample_ratio=UNAVAILABLE),
        "y",
        None,
        {
            "lift": want(y=math.log(1.1), v=0.04**2, reason=None, notes=("ratio_unchecked",)),
            "diff": want(y=1.0, v=0.5**2, reason=None, notes=("ratio_unchecked",)),
        },
        id="7b-sample-ratio-unchecked-included",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    control=0.0, lift=None, log_lift_se=None, reason="nonpositive_mean", extra={}
                )
            ]
        ),
        "y",
        None,
        {
            "lift": want(reason="nonpositive_mean", y=None),
            "diff": want(y=1.0, v=0.5**2, reason=None),
        },
        id="8-control-average-zero",
    ),
    pytest.param(
        result([arms_row(arm="b", diff=1.0), arms_row(arm="c", diff=2.0)]),
        "y",
        None,
        {"lift": want(reason="no_row", y=None), "diff": want(reason="no_row", y=None)},
        id="9a-two-treatment-arms-without-arm",
    ),
    pytest.param(
        result([arms_row(arm="b", diff=1.0), arms_row(arm="c", diff=2.0)]),
        "y",
        "b",
        {"diff": want(y=1.0, v=0.5**2, reason=None)},
        id="9b-two-treatment-arms-with-arm",
    ),
    pytest.param(
        result([arms_row()]),
        "z",
        None,
        {"lift": want(reason="no_row", y=None), "diff": want(reason="no_row", y=None)},
        id="10-metric-not-in-result",
    ),
    pytest.param(
        result(
            [
                row(
                    metric="y",
                    method="exact",
                    log_lift_se=None,
                    control=0.05,
                    treatment=0.07,
                    successes_control=50,
                    n_control=1000,
                    successes_treatment=70,
                    n_treatment=1000,
                    diff=0.02,
                    diff_se=0.005,
                )
            ],
            [incr.conversion("y")],
        ),
        "y",
        None,
        {
            "lift": want(y=math.log(70 / 50), v=1 / 70 - 1 / 1000 + 1 / 50 - 1 / 1000, reason=None),
            "diff": want(y=0.02, v=0.005**2, reason=None),
        },
        id="11-conversion-by-exact-test",
    ),
    pytest.param(
        result([arms_row(n_control=1500, n_treatment=8500)]),
        "y",
        None,
        {
            "lift": want(y=math.log(1.1), v=0.04**2, reason=None, notes=("small_arms",)),
            "diff": want(y=1.0, v=0.5**2, reason=None, notes=("small_arms",)),
        },
        id="12-small-smaller-arm",
    ),
    pytest.param(
        result(
            [arms_row(extra={"_users_diff_se": 0.6})],
            [dataclasses.replace(incr.mean("y"), kind="long_term")],
        ),
        "y",
        None,
        {"lift": want(reason="shared_index", y=None), "diff": want(reason="shared_index", y=None)},
        id="13-long-term-shared-index",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    n_control=9000,
                    n_treatment=1000,
                    lift=None,
                    log_lift_se=None,
                    reason="unreliable_lift",
                )
            ],
            [incr.mean("y", covariate="x")],
        ),
        "y",
        None,
        {
            "lift": want(reason="unreliable_lift", y=None),
            "diff": want(y=1.0, v=0.3**2 + 0.4**2, df=welch(0.3, 9000, 0.4, 1000), reason=None),
        },
        id="14-uneven-covariate-row-keeps-its-own-reason",
    ),
    pytest.param(
        result(
            [arms_row(arm_errors=False, lift=None, log_lift_se=None, reason="unreliable_lift")],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="no_plain_estimate", y=None, monitored=True),
            "diff": want(reason="no_plain_estimate", y=None, monitored=True),
        },
        id="15-look-with-a-diff-point-gets-the-plain-reason",
    ),
    pytest.param(
        result(
            [arms_row(arm_errors=False, diff=None, diff_se=None, reason="one_sided")],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="no_plain_estimate", y=None, monitored=True),
            "diff": want(reason="no_plain_estimate", y=None, monitored=True),
        },
        id="26-look-with-a-lift-point-gets-the-plain-reason",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    arm_errors=False,
                    lift=None,
                    log_lift_se=None,
                    diff=None,
                    diff_se=None,
                    reason="one_sided",
                )
            ],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="one_sided", y=None, monitored=True),
            "diff": want(reason="one_sided", y=None, monitored=True),
        },
        id="27-look-with-no-point-gets-its-own-reason",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    arm_errors=False,
                    lift=None,
                    log_lift_se=None,
                    diff=None,
                    diff_se=None,
                    reason="one_sided",
                )
            ],
            [dataclasses.replace(incr.mean("y"), kind="long_term")],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="one_sided", y=None, monitored=True),
            "diff": want(reason="one_sided", y=None, monitored=True),
        },
        id="28-long-term-look-with-no-point-gets-its-own-reason",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    n_control=9000,
                    n_treatment=1000,
                    extra={"control_se": 1e157, "treatment_se": 0.4},
                )
            ],
            [incr.mean("y", covariate="x")],
        ),
        "y",
        None,
        {
            "lift": want(reason="no_error_on_scale", y=None),
            "diff": want(reason="no_error_on_scale", y=None),
        },
        id="29-error-too-large-to-square-gets-a-reason",
    ),
    pytest.param(
        result(
            [arms_row(arm_errors=False, diff=None, diff_se=None)],
            [dataclasses.replace(incr.mean("y"), kind="long_term")],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="shared_index", y=None, monitored=True),
            "diff": want(reason="shared_index", y=None, monitored=True),
        },
        id="30-long-term-look-with-a-lift-point-is-shared-index",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    lift=None,
                    log_lift_se=None,
                    reason="unreliable_lift",
                    extra={"_users_diff_se": 0.6},
                )
            ],
            [dataclasses.replace(incr.mean("y"), kind="long_term")],
        ),
        "y",
        None,
        {
            "lift": want(reason="unreliable_lift", y=None),
            "diff": want(reason="shared_index", y=None),
        },
        id="16-long-term-row-keeps-its-own-reason-before-shared-index",
    ),
    pytest.param(
        result(
            [arms_row()],
            [dataclasses.replace(incr.mean("y"), kind="long_term")],
            sample_ratio=MISMATCH,
        ),
        "y",
        None,
        {
            "lift": want(reason="allocation_mismatch", y=None),
            "diff": want(reason="allocation_mismatch", y=None),
        },
        id="17-sample-ratio-mismatch-before-long-term",
    ),
    pytest.param(
        result(
            [arms_row(control=0.0, treatment=11.0)], sequential=incr.Sequential(method="asymptotic")
        ),
        "y",
        None,
        {
            "lift": want(reason="nonpositive_mean", y=None, monitored=True),
            "diff": want(
                y=11.0,
                v=0.3**2 + 0.4**2,
                df=welch(0.3, 5000, 0.4, 5000),
                plain=True,
                monitored=True,
                reason=None,
            ),
        },
        id="18-look-with-control-average-zero",
    ),
    pytest.param(
        result(
            [arms_row(control=0.0, treatment=0.0, extra={"control_se": 0.0, "treatment_se": 0.0})],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="nonpositive_mean", y=None, monitored=True),
            "diff": want(reason="no_error_on_scale", y=None, monitored=True),
        },
        id="19-look-where-nobody-converted",
    ),
    pytest.param(
        result(
            [arms_row(extra={"control_se": 0.0, "treatment_se": 0.0})],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="no_error_on_scale", y=None, monitored=True),
            "diff": want(reason="no_error_on_scale", y=None, monitored=True),
        },
        id="20-look-with-no-error-on-either-scale",
    ),
    pytest.param(
        result([arms_row(df=30.0, scale="lift")]),
        "y",
        None,
        {
            "lift": want(y=math.log(1.1), df=30.0, reason=None),
            "diff": want(y=1.0, df=welch(0.3, 5000, 0.4, 5000), reason=None),
        },
        id="21-shown-lift-degrees-of-freedom-and-diff-from-arm-errors",
    ),
    pytest.param(
        result(
            [
                arms_row(
                    n_control=20,
                    n_treatment=20,
                    control=1.0,
                    treatment=10.0,
                    diff=9.0,
                    lift=9.0,
                    log_lift_se=0.05,
                    scale="diff",
                    df=welch(0.3, 20, 0.4, 20),
                )
            ]
        ),
        "y",
        None,
        {
            "diff": want(y=9.0, df=welch(0.3, 20, 0.4, 20), reason=None),
            "lift": want(
                y=math.log(10.0),
                v=0.05**2,
                df=welch(0.3 / 1.0, 20, 0.4 / 10.0, 20),
                reason=None,
            ),
        },
        id="22-shown-diff-degrees-of-freedom-and-lift-from-relative-errors",
    ),
    pytest.param(
        result(
            [arms_row(arm_errors=False, reason="one_sided")],
            sequential=incr.Sequential(method="asymptotic"),
        ),
        "y",
        None,
        {
            "lift": want(reason="no_plain_estimate", y=None, monitored=True),
            "diff": want(reason="no_plain_estimate", y=None, monitored=True),
        },
        id="23-row-reason-not-shown-where-the-row-has-its-point",
    ),
    pytest.param(
        result([arms_row(log_lift_se=None, reason="one_sided")]),
        "y",
        None,
        {
            "lift": want(reason="no_error_on_scale", y=None),
            "diff": want(y=1.0, reason=None),
        },
        id="24-row-reason-not-shown-without-an-error-on-the-scale",
    ),
    pytest.param(
        result([arms_row(arm_errors=False, scale="lift", df=9.0)]),
        "y",
        None,
        {
            "lift": want(df=9.0),
            "diff": want(df=9.0, y=1.0),
        },
        id="25-other-scale-keeps-the-row-df-without-arm-errors",
    ),
]


@pytest.mark.parametrize(("source", "metric", "arm", "expected"), CASES)
def test_an_experiment_is_read_as_one_estimate(source, metric, arm, expected):
    got = read(source, metric, arm)
    for scale, fields in expected.items():
        estimate = got.estimates[scale]
        for name, value in fields.items():
            actual = getattr(estimate, name)
            if isinstance(value, float):
                assert actual == pytest.approx(value, rel=1e-12), (scale, name)
            else:
                assert actual == value, (scale, name)


def mean_result(*, days=None, created="2026-01-01", sample_ratio=CONSISTENT, measures=None):
    return result(
        [arms_row()],
        [incr.mean("y", days=days)],
        created=created,
        sample_ratio=sample_ratio,
        measures=measures,
    )


def warehouse_days(days):
    return {"y": {"kind": "total", "days": days}}


def left_out(out, name, reason):
    estimates = out[name].estimates
    return all(e.y is None and e.reason == reason for e in estimates.values())


def included(out, name):
    return all(e.y is not None and e.reason is None for e in out[name].estimates.values())


def test_an_experiment_measured_otherwise_is_left_out():
    reads = {
        "d14a": read(mean_result(days=14, created="2026-01-01"), "y"),
        "d14b": read(mean_result(days=14, created="2026-01-01"), "y"),
        "d14c": read(mean_result(days=14, created="2026-01-01"), "y"),
        "d7": read(mean_result(days=7, created="2026-01-01"), "y"),
    }
    out = agree(reads)
    assert left_out(out, "d7", "other_definition")
    assert included(out, "d14a") and included(out, "d14b") and included(out, "d14c")


def test_a_days_count_in_a_warehouse_measure_is_read_as_its_days():
    reads = {
        "dataframe": read(mean_result(days=14), "y"),
        "warehouse": read(mean_result(measures=warehouse_days(14)), "y"),
        "unmeasured": read(mean_result(), "y"),
    }
    out = agree(reads)
    assert all(included(out, name) for name in reads)


def test_a_warehouse_measure_with_no_end_is_left_out_against_fourteen_days():
    reads = {
        "w14a": read(mean_result(measures=warehouse_days(14)), "y"),
        "w14b": read(mean_result(measures=warehouse_days(14)), "y"),
        "w14c": read(mean_result(measures=warehouse_days(14)), "y"),
        "all": read(mean_result(measures=warehouse_days(None)), "y"),
    }
    out = agree(reads)
    assert left_out(out, "all", "other_definition")
    assert included(out, "w14a") and included(out, "w14b") and included(out, "w14c")


def test_two_against_two_the_pair_made_last_stands():
    reads = {
        "14a": read(mean_result(days=14, created="2026-01-01"), "y"),
        "14b": read(mean_result(days=14, created="2026-01-02"), "y"),
        "7a": read(mean_result(days=7, created="2026-01-03"), "y"),
        "7b": read(mean_result(days=7, created="2026-01-04"), "y"),
    }
    out = agree(reads)
    assert left_out(out, "14a", "other_definition")
    assert left_out(out, "14b", "other_definition")
    assert included(out, "7a") and included(out, "7b")


def test_mismatched_reads_do_not_vote():
    reads = {
        "bad7a": read(mean_result(days=7, sample_ratio=MISMATCH), "y"),
        "bad7b": read(mean_result(days=7, sample_ratio=MISMATCH), "y"),
        "bad7c": read(mean_result(days=7, sample_ratio=MISMATCH), "y"),
        "ok14a": read(mean_result(days=14), "y"),
        "ok14b": read(mean_result(days=14), "y"),
    }
    out = agree(reads)
    assert included(out, "ok14a") and included(out, "ok14b")
    assert all(left_out(out, name, "allocation_mismatch") for name in ("bad7a", "bad7b", "bad7c"))


def test_a_row_without_arm_counts_is_read_without_them():
    rows = [arms_row(n_control=None, n_treatment=None)]
    out = read(result(rows, [incr.mean("y", covariate="x")]), "y")
    assert out.estimates["diff"].y == 1.0 and out.estimates["diff"].v == 0.5**2
    assert out.estimates["lift"].y == pytest.approx(math.log(1.1), rel=1e-12)
    assert out.estimates["diff"].notes == ()


def test_an_empty_arm_under_a_covariate_gives_a_reason_on_both_scales():
    rows = [arms_row(n_control=0)]
    out = read(result(rows, [incr.mean("y", covariate="x")]), "y")
    assert out.estimates["diff"].y is None
    assert out.estimates["diff"].reason == "no_plain_estimate"
    assert out.estimates["lift"].y is None
    assert out.estimates["lift"].reason == "no_plain_estimate"


def test_a_scale_without_a_log_error_says_why():
    out = read(result([arms_row(log_lift_se=None)]), "y")
    assert out.estimates["lift"].y is None
    assert out.estimates["lift"].reason == "no_error_on_scale"
    assert out.estimates["diff"].y == 1.0


def test_an_uncapped_metric_and_one_capped_at_100_are_different_definitions():
    reads = {
        "uncapped_a": read(result([arms_row()], [incr.mean("y")]), "y"),
        "uncapped_b": read(result([arms_row()], [incr.mean("y")]), "y"),
        "uncapped_c": read(result([arms_row()], [incr.mean("y")]), "y"),
        "capped": read(result([arms_row()], [incr.mean("y", cap=100.0)]), "y"),
    }
    out = agree(reads)
    assert left_out(out, "capped", "other_definition")
    assert included(out, "uncapped_a") and included(out, "uncapped_b")
    assert included(out, "uncapped_c")


def windowed_result(measures, created):
    return result([arms_row()], [incr.mean("y")], created=created, measures=measures)


def windowed_ratio(denominator_days, created):
    measures = {
        "y": {"kind": "total", "days": 7},
        "n": {"kind": "total", "days": denominator_days},
    }
    return result(
        [arms_row()], [incr.ratio("y", "n", name="y")], created=created, measures=measures
    )


def test_a_total_and_a_daily_average_of_the_same_days_are_not_averaged_together():
    reads = {
        "total_a": read(windowed_result({"y": {"kind": "total", "days": 7}}, "2026-01-01"), "y"),
        "total_b": read(windowed_result({"y": {"kind": "total", "days": 7}}, "2026-01-02"), "y"),
        "average": read(
            windowed_result({"y": {"kind": "daily_average", "days": 7}}, "2026-01-03"), "y"
        ),
    }
    out = agree(reads)
    assert left_out(out, "average", "other_definition")
    assert included(out, "total_a") and included(out, "total_b")


def test_ratios_whose_denominators_count_other_days_are_not_averaged_together():
    reads = {
        "seven_a": read(windowed_ratio(7, "2026-01-01"), "y"),
        "seven_b": read(windowed_ratio(7, "2026-01-02"), "y"),
        "three": read(windowed_ratio(3, "2026-01-03"), "y"),
    }
    out = agree(reads)
    assert left_out(out, "three", "other_definition")
    assert included(out, "seven_a") and included(out, "seven_b")


def test_a_ratio_whose_columns_count_other_days_says_no_days():
    assert "days" not in read(windowed_ratio(3, "2026-01-03"), "y").definition
    assert read(windowed_ratio(7, "2026-01-03"), "y").definition["days"] == 7


def test_a_column_with_no_saved_window_is_unknown_and_differs_from_nothing():
    reads = {
        "total_a": read(windowed_result({"y": {"kind": "total", "days": 7}}, "2026-01-01"), "y"),
        "total_b": read(windowed_result({"y": {"kind": "total", "days": 7}}, "2026-01-02"), "y"),
        "unsaved": read(
            windowed_result({"z": {"kind": "daily_average", "days": 7}}, "2026-01-03"), "y"
        ),
    }
    out = agree(reads)
    assert included(out, "unsaved")


def test_a_dataframe_result_without_measures_is_not_left_out_by_warehouse_windows():
    reads = {
        "total_a": read(windowed_result({"y": {"kind": "total", "days": 7}}, "2026-01-01"), "y"),
        "total_b": read(windowed_result({"y": {"kind": "total", "days": 7}}, "2026-01-02"), "y"),
        "frame": read(mean_result(), "y"),
    }
    out = agree(reads)
    assert included(out, "frame")


def test_an_observational_result_is_left_out_as_not_randomized():
    reads = {
        "observed": read(
            result([arms_row()], [incr.mean("y")], design=incr.Observational(adjust=["x"])), "y"
        ),
        "first": read(mean_result(), "y"),
        "second": read(mean_result(), "y"),
    }
    out = agree(reads)
    assert left_out(out, "observed", "not_randomized")
    assert included(out, "first") and included(out, "second")


def test_an_arm_split_skewed_by_a_trigger_says_trigger_mismatch():
    triggered = SampleRatio({"a": 1, "b": 2}, {"a": 0.5, "b": 0.5}, "mismatch", reason="triggered")
    out = read(result([arms_row()], [incr.mean("y")], sample_ratio=triggered), "y")
    assert {out.estimates[scale].reason for scale in ("lift", "diff")} == {"trigger_mismatch"}


def band_result(measure, created):
    return result([arms_row()], [incr.mean("y")], created=created, measures={"y": measure})


def test_a_retention_band_is_compared_as_its_own_window():
    reads = {
        "b1_8a": read(band_result({"kind": "occurred", "band": [1, 8]}, "2026-01-01"), "y"),
        "b1_8b": read(band_result({"kind": "occurred", "band": [1, 8]}, "2026-01-02"), "y"),
        "b1_15": read(band_result({"kind": "occurred", "band": [1, 15]}, "2026-01-03"), "y"),
    }
    out = agree(reads)
    assert left_out(out, "b1_15", "other_definition")
    assert included(out, "b1_8a") and included(out, "b1_8b")


def test_a_band_is_not_a_number_of_days():
    reads = {
        "band_a": read(band_result({"kind": "occurred", "band": [1, 8]}, "2026-01-01"), "y"),
        "band_b": read(band_result({"kind": "occurred", "band": [1, 8]}, "2026-01-02"), "y"),
        "days_8": read(mean_result(days=8, created="2026-01-03"), "y"),
    }
    out = agree(reads)
    assert left_out(out, "days_8", "other_definition")
    assert included(out, "band_a") and included(out, "band_b")


def test_a_measure_with_only_pre_days_says_nothing_of_days():
    out = read(band_result({"kind": "total", "pre_days": 7}, "2026-01-01"), "y")
    assert "days" not in out.definition


def test_a_metric_read_by_day_has_all_days():
    assert read(result([arms_row()], date="day"), "y").definition["days"] == "all"


def test_a_saved_measure_window_is_read_back_as_its_days(tmp_path, con):
    units = [f"u{i:03d}" for i in range(200)]
    at = [datetime(2025, 3, 3, 9) + timedelta(hours=i) for i in range(200)]
    log = pl.DataFrame(
        {"user": units, "arm": ["a" if i % 2 else "b" for i in range(200)], "at": at}
    )
    events = pl.DataFrame(
        {
            "user": [u for u in units for _ in range(2)],
            "ts": [t + offset for t in at for offset in (timedelta(days=1), timedelta(days=20))],
            "amount": [v for i in range(200) for v in (float(i % 5 + 1), 100.0)],
        }
    )
    con.create_table("log", log.to_arrow())
    con.create_table("events", events.to_arrow())
    window = measure.total(
        measure.Events(con.table("events"), time="ts"), column="amount", days=14, missing="skip"
    )
    data = incr.Exposures(
        con.table("log"),
        unit="user",
        arm="arm",
        exposed="at",
        measures={"spend": window},
        start=date(2025, 3, 3),
        end=date(2025, 3, 8),
        observed_through=date(2025, 3, 31),
    )
    result_ = incr.analyze(data, control="a", metrics=[incr.mean("spend", missing="skip")])
    result_.save(tmp_path / "saved.json")
    loaded = incr.load(tmp_path / "saved.json")
    assert read(loaded, "spend").definition["days"] == 14


@pytest.fixture
def con():
    return connect()
