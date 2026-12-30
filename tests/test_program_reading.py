"""One estimate per experiment: what a saved result gives a program, and which definitions agree."""

import dataclasses
import json
import math

import pytest

import increment as incr
from increment.cells import Decision
from increment.program.reading import agree, read
from increment.result import Result, ResultRow
from increment.sample_ratio import SampleRatio

HALVES = incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent")
CONSISTENT = SampleRatio({}, None, "consistent")
UNAVAILABLE = SampleRatio({}, None, "unavailable")
MISMATCH = SampleRatio({"a": 1, "b": 2}, {"a": 0.5, "b": 0.5}, "mismatch")


def row(arm="b", *, metric="y", **fields):
    return ResultRow(metric=metric, arm=arm, **fields)


def result(
    rows,
    metrics=None,
    *,
    sequential=None,
    date=None,
    sample_ratio=CONSISTENT,
    created=None,
    measures=None,
):
    design = HALVES if sequential is not None else None
    spec = incr.Spec(
        metrics=metrics or [incr.mean("y")], date=date, sequential=sequential, design=design
    )
    provenance = {}
    if created is not None:
        provenance["created"] = created
    if measures is not None:
        provenance["measures"] = json.dumps(measures)
    return Result(
        rows=tuple(rows),
        spec=spec,
        decision=Decision("not_evaluated"),
        sample_ratio=sample_ratio,
        provenance=provenance,
    )


def arms_row(*, n_control=5000, n_treatment=5000, arm_errors=True, **fields):
    """A plain mean with control 10, treatment 11, errors 0.3 and 0.4 on the arms' averages."""
    extra = {"control_se": 0.3, "treatment_se": 0.4} if arm_errors else {}
    base = {
        "control": 10.0,
        "treatment": 11.0,
        "n_control": n_control,
        "n_treatment": n_treatment,
        "diff": 1.0,
        "diff_se": 0.5,
        "lift": 0.1,
        "log_lift_se": 0.04,
        "extra": extra,
    }
    return row(**{**base, **fields})


def arm_variance(c=10.0, se_c=0.3, t=11.0, se_t=0.4):
    """The variance of log(t / c) from the arms' errors: (se / average)^2 per arm."""
    return (se_c / c) ** 2 + (se_t / t) ** 2


def welch(se_c, n_c, se_t, n_t):
    """Welch-Satterthwaite degrees of freedom with arm degrees of freedom n - 1."""
    a, b = se_c**2, se_t**2
    return (a + b) ** 2 / (a * a / (n_c - 1) + b * b / (n_t - 1))


def want(**fields):
    return fields


# Rows 1 to 13 of the brief. Each scale asserts the fields the brief names for it.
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
            ),
            "diff": want(
                y=1.0,
                v=0.3**2 + 0.4**2,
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
        result([arms_row()], sample_ratio=MISMATCH),
        "y",
        None,
        {
            "lift": want(reason="sample_ratio_mismatch", y=None),
            "diff": want(reason="sample_ratio_mismatch", y=None),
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
    return {"y": {"kind": "days", "days": days}}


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
    assert all(left_out(out, name, "sample_ratio_mismatch") for name in ("bad7a", "bad7b", "bad7c"))


def test_a_row_without_arm_counts_is_read_without_them():
    rows = [arms_row(n_control=None, n_treatment=None)]
    out = read(result(rows, [incr.mean("y", covariate="x")]), "y")
    assert out.estimates["diff"].y == 1.0 and out.estimates["diff"].v == 0.5**2
    assert out.estimates["lift"].y == pytest.approx(math.log(1.1), rel=1e-12)
    assert out.estimates["diff"].notes == ()


def test_an_empty_arm_under_a_covariate_gives_a_reason_for_the_difference():
    rows = [arms_row(n_control=0)]
    out = read(result(rows, [incr.mean("y", covariate="x")]), "y")
    assert out.estimates["diff"].y is None
    assert out.estimates["diff"].reason == "no_plain_estimate"
    assert out.estimates["lift"].y == pytest.approx(math.log(1.1), rel=1e-12)


def test_a_scale_without_a_log_error_says_why():
    out = read(result([arms_row(log_lift_se=None)]), "y")
    assert out.estimates["lift"].y is None
    assert out.estimates["lift"].reason == "no_error_on_scale"
    assert out.estimates["diff"].y == 1.0
