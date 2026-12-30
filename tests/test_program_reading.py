"""One estimate per experiment: what a saved result gives a program, and which definitions agree."""

import dataclasses
import math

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
    warehouse,
)
from .warehouse_support import connect


def arm_variance(c=10.0, se_c=0.3, t=11.0, se_t=0.4):
    """The variance of log(t / c) from the arms' errors: (se / average)^2 per arm."""
    return (se_c / c) ** 2 + (se_t / t) ** 2


def welch(se_c, n_c, se_t, n_t):
    """Welch-Satterthwaite degrees of freedom with arm degrees of freedom n - 1."""
    a, b = se_c**2, se_t**2
    return (a + b) ** 2 / (a * a / (n_c - 1) + b * b / (n_t - 1))


LOOKS = incr.Sequential(method="asymptotic")
COVARIATE = [incr.mean("y", covariate="x")]
LONG_TERM = [dataclasses.replace(incr.mean("y"), kind="long_term")]
UNEVEN = {"n_control": 9000, "n_treatment": 1000}
NO_LIFT = {"lift": None, "log_lift_se": None}
NO_DIFF = {"diff": None, "diff_se": None}


def case(name, source, *, metric="y", arm=None, both=None, **scales):
    """What a result gives: the fields named, on each scale or on both."""
    return pytest.param(source, metric, arm, scales or {"lift": both, "diff": both}, id=name)


CASES = [
    case(
        "plain-mean-as-estimated",
        result([arms_row()]),
        lift={
            "y": math.log(1.1),
            "v": 0.04**2,
            "q": ((0.3 / 10) ** 2, (0.4 / 11) ** 2),
            "plain": False,
            "reason": None,
        },
        diff={"y": 1.0, "v": 0.5**2, "plain": False, "reason": None},
    ),
    case(
        "covariate-even-as-estimated",
        result([arms_row()], COVARIATE),
        lift={
            "y": math.log(1.1),
            "v": 0.04**2,
            "q": ((0.3 / 10) ** 2, (0.4 / 11) ** 2),
            "plain": False,
            "reason": None,
        },
        diff={"y": 1.0, "v": 0.5**2, "plain": False, "reason": None},
    ),
    case(
        "covariate-uneven-plain",
        result([arms_row(**UNEVEN)], COVARIATE),
        lift={
            "y": math.log(1.1),
            "v": arm_variance(),
            "plain": True,
            "reason": None,
            "notes": ("read_plain", "small_arms"),
            "df": welch(0.3 / 10, 9000, 0.4 / 11, 1000),
            "q": ((0.3 / 10) ** 2, (0.4 / 11) ** 2),
        },
        diff={
            "y": 1.0,
            "v": 0.3**2 + 0.4**2,
            "df": welch(0.3, 9000, 0.4, 1000),
            "plain": True,
            "reason": None,
            "notes": ("read_plain", "small_arms"),
        },
    ),
    case(
        "covariate-uneven-without-arm-errors",
        result([arms_row(**UNEVEN, arm_errors=False)], COVARIATE),
        both={"reason": "no_plain_estimate", "plain": False},
    ),
    case(
        "looks-plain-estimate",
        result([arms_row()], sequential=LOOKS),
        lift={
            "y": math.log(1.1),
            "v": arm_variance(),
            "plain": True,
            "monitored": True,
            "notes": ("monitored",),
            "reason": None,
            "df": welch(0.3 / 10, 5000, 0.4 / 11, 5000),
            "q": ((0.3 / 10) ** 2, (0.4 / 11) ** 2),
        },
        diff={
            "y": 1.0,
            "v": 0.3**2 + 0.4**2,
            "df": welch(0.3, 5000, 0.4, 5000),
            "plain": True,
            "monitored": True,
            "notes": ("monitored",),
            "reason": None,
        },
    ),
    case(
        "looks-without-arm-errors",
        result([arms_row(arm_errors=False)], sequential=LOOKS),
        both={"reason": "no_plain_estimate", "monitored": True},
    ),
    case(
        "looks-arms-too-noisy-for-a-lift",
        result([arms_row(extra={"control_se": 3.1, "treatment_se": 4.4})], sequential=LOOKS),
        lift={"reason": "unreliable_lift", "y": None},
        diff={"y": 1.0, "v": 3.1**2 + 4.4**2, "reason": None},
    ),
    case(
        "covariate-even-arms-noisy-plain-control",
        result(
            [
                arms_row(
                    control=0.005, extra={"control_se": 0.2, "treatment_se": 0.4}, log_lift_se=0.3
                )
            ],
            COVARIATE,
        ),
        lift={"reason": "unreliable_lift", "y": None},
        diff={"reason": None, "y": 1.0},
    ),
    case(
        "estimate-log-error-too-large",
        result([arms_row(arm_errors=False, log_lift_se=0.6)]),
        lift={"reason": "unreliable_lift", "y": None},
    ),
    case(
        "covariate-even-arms-small-plain-errors",
        result([arms_row(extra={"control_se": 3.0, "treatment_se": 4.0})], COVARIATE),
        lift={"reason": None, "y": math.log(1.1), "q": (0.09, (4.0 / 11) ** 2)},
    ),
    case(
        "covariate-even-arms-nonpositive-plain-control",
        result(
            [
                arms_row(
                    control=-0.01, extra={"control_se": 0.2, "treatment_se": 0.4}, log_lift_se=0.3
                )
            ],
            COVARIATE,
        ),
        lift={"reason": "unreliable_lift", "y": None},
        diff={"reason": None, "y": 1.0},
    ),
    case(
        "sample-ratio-mismatch",
        result([arms_row()], sample_ratio=MISMATCH),
        both={"reason": "allocation_mismatch", "y": None},
    ),
    case(
        "sample-ratio-unchecked-included",
        result([arms_row()], sample_ratio=UNAVAILABLE),
        lift={"y": math.log(1.1), "v": 0.04**2, "reason": None, "notes": ("ratio_unchecked",)},
        diff={"y": 1.0, "v": 0.5**2, "reason": None, "notes": ("ratio_unchecked",)},
    ),
    case(
        "control-average-zero",
        result([arms_row(control=0.0, **NO_LIFT, reason="nonpositive_mean", extra={})]),
        lift={"reason": "nonpositive_mean", "y": None},
        diff={"y": 1.0, "v": 0.5**2, "reason": None},
    ),
    case(
        "two-treatment-arms-without-arm",
        result([arms_row(arm="b", diff=1.0), arms_row(arm="c", diff=2.0)]),
        both={"reason": "no_row", "y": None},
    ),
    case(
        "two-treatment-arms-with-arm",
        result([arms_row(arm="b", diff=1.0), arms_row(arm="c", diff=2.0)]),
        diff={"y": 1.0, "v": 0.5**2, "reason": None},
        arm="b",
    ),
    case(
        "metric-not-in-result",
        result([arms_row()]),
        both={"reason": "no_row", "y": None},
        metric="z",
    ),
    case(
        "conversion-by-exact-test",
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
        lift={"y": math.log(70 / 50), "v": 1 / 70 - 1 / 1000 + 1 / 50 - 1 / 1000, "reason": None},
        diff={"y": 0.02, "v": 0.005**2, "reason": None},
    ),
    case(
        "small-smaller-arm",
        result([arms_row(n_control=1500, n_treatment=8500)]),
        lift={"y": math.log(1.1), "v": 0.04**2, "reason": None, "notes": ("small_arms",)},
        diff={"y": 1.0, "v": 0.5**2, "reason": None, "notes": ("small_arms",)},
    ),
    case(
        "long-term-shared-index",
        result([arms_row(extra={"_users_diff_se": 0.6})], LONG_TERM),
        both={"reason": "shared_index", "y": None},
    ),
    case(
        "uneven-covariate-row-keeps-its-own-reason",
        result([arms_row(**UNEVEN, **NO_LIFT, reason="unreliable_lift")], COVARIATE),
        lift={"reason": "unreliable_lift", "y": None},
        diff={"y": 1.0, "v": 0.3**2 + 0.4**2, "df": welch(0.3, 9000, 0.4, 1000), "reason": None},
    ),
    case(
        "look-with-a-diff-point-gets-the-plain-reason",
        result([arms_row(arm_errors=False, **NO_LIFT, reason="unreliable_lift")], sequential=LOOKS),
        both={"reason": "no_plain_estimate", "y": None, "monitored": True},
    ),
    case(
        "look-with-a-lift-point-gets-the-plain-reason",
        result([arms_row(arm_errors=False, **NO_DIFF, reason="one_sided")], sequential=LOOKS),
        both={"reason": "no_plain_estimate", "y": None, "monitored": True},
    ),
    case(
        "look-with-no-point-gets-its-own-reason",
        result(
            [arms_row(arm_errors=False, **NO_LIFT, **NO_DIFF, reason="one_sided")], sequential=LOOKS
        ),
        both={"reason": "one_sided", "y": None, "monitored": True},
    ),
    case(
        "long-term-look-with-no-point-gets-its-own-reason",
        result(
            [arms_row(arm_errors=False, **NO_LIFT, **NO_DIFF, reason="one_sided")],
            LONG_TERM,
            sequential=LOOKS,
        ),
        both={"reason": "one_sided", "y": None, "monitored": True},
    ),
    case(
        "error-too-large-to-square-gets-a-reason",
        result([arms_row(**UNEVEN, extra={"control_se": 1e157, "treatment_se": 0.4})], COVARIATE),
        both={"reason": "no_error_on_scale", "y": None},
    ),
    case(
        "long-term-look-with-a-lift-point-is-shared-index",
        result([arms_row(arm_errors=False, **NO_DIFF)], LONG_TERM, sequential=LOOKS),
        both={"reason": "shared_index", "y": None, "monitored": True},
    ),
    case(
        "long-term-row-keeps-its-own-reason-before-shared-index",
        result(
            [arms_row(**NO_LIFT, reason="unreliable_lift", extra={"_users_diff_se": 0.6})],
            LONG_TERM,
        ),
        lift={"reason": "unreliable_lift", "y": None},
        diff={"reason": "shared_index", "y": None},
    ),
    case(
        "sample-ratio-mismatch-before-long-term",
        result([arms_row()], LONG_TERM, sample_ratio=MISMATCH),
        both={"reason": "allocation_mismatch", "y": None},
    ),
    case(
        "look-with-control-average-zero",
        result([arms_row(control=0.0, treatment=11.0)], sequential=LOOKS),
        lift={"reason": "nonpositive_mean", "y": None, "monitored": True},
        diff={
            "y": 11.0,
            "v": 0.3**2 + 0.4**2,
            "df": welch(0.3, 5000, 0.4, 5000),
            "plain": True,
            "monitored": True,
            "reason": None,
        },
    ),
    case(
        "look-where-nobody-converted",
        result(
            [arms_row(control=0.0, treatment=0.0, extra={"control_se": 0.0, "treatment_se": 0.0})],
            sequential=LOOKS,
        ),
        lift={"reason": "nonpositive_mean", "y": None, "monitored": True},
        diff={"reason": "no_error_on_scale", "y": None, "monitored": True},
    ),
    case(
        "look-with-no-error-on-either-scale",
        result([arms_row(extra={"control_se": 0.0, "treatment_se": 0.0})], sequential=LOOKS),
        both={"reason": "no_error_on_scale", "y": None, "monitored": True},
    ),
    case(
        "shown-lift-degrees-of-freedom-and-diff-from-arm-errors",
        result([arms_row(df=30.0, scale="lift")]),
        lift={"y": math.log(1.1), "df": 30.0, "reason": None},
        diff={"y": 1.0, "df": welch(0.3, 5000, 0.4, 5000), "reason": None},
    ),
    case(
        "shown-diff-degrees-of-freedom-and-lift-from-relative-errors",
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
        diff={"y": 9.0, "df": welch(0.3, 20, 0.4, 20), "reason": None},
        lift={
            "y": math.log(10.0),
            "v": 0.05**2,
            "df": welch(0.3 / 1.0, 20, 0.4 / 10.0, 20),
            "reason": None,
        },
    ),
    case(
        "row-reason-not-shown-without-an-error-on-the-scale",
        result([arms_row(log_lift_se=None, reason="one_sided")]),
        lift={"reason": "no_error_on_scale", "y": None},
        diff={"y": 1.0, "reason": None},
    ),
    case(
        "other-scale-keeps-the-row-df-without-arm-errors",
        result([arms_row(arm_errors=False, scale="lift", df=9.0)]),
        lift={"df": 9.0},
        diff={"df": 9.0, "y": 1.0},
    ),
    case(
        "no-arm-counts",
        result([arms_row(n_control=None, n_treatment=None)], COVARIATE),
        lift={"y": math.log(1.1), "reason": None},
        diff={"y": 1.0, "v": 0.5**2, "notes": ()},
    ),
    case(
        "an-empty-arm-under-a-covariate",
        result([arms_row(n_control=0)], COVARIATE),
        both={"y": None, "reason": "no_plain_estimate"},
    ),
    case(
        "a-split-skewed-by-a-trigger",
        result(
            [arms_row()],
            sample_ratio=SampleRatio(
                {"a": 1, "b": 2}, {"a": 0.5, "b": 0.5}, "mismatch", reason="triggered"
            ),
        ),
        both={"reason": "trigger_mismatch"},
    ),
]


@pytest.mark.parametrize(("source", "metric", "arm", "expected"), CASES)
def test_an_experiment_is_read_as_one_estimate(source, metric, arm, expected):
    got = read(source, metric, arm)
    for scale, fields in expected.items():
        estimate = got.estimates[scale]
        for name, value in fields.items():
            actual = getattr(estimate, name)
            if isinstance(value, float) or name == "q":
                assert actual == pytest.approx(value, rel=1e-12), (scale, name)
            else:
                assert actual == value, (scale, name)


def measured(days=None, *, cap=None, metric=None, sample_ratio=CONSISTENT, design=None, **measures):
    """A read of one metric: its days and cap in the plan, or what each column counts in a
    warehouse."""
    made = measures.pop("made", "2026-01-01")
    counted = {column: {"kind": "total", **window} for column, window in measures.items()}
    return read(
        result(
            [arms_row()],
            [metric or incr.mean("y", days=days, cap=cap)],
            created=made,
            sample_ratio=sample_ratio,
            measures=counted or None,
            design=design,
        ),
        "y",
    )


LAST = "2026-01-09"  # an outvoted read is made last, so that only its few votes leave it out
PER_N = incr.ratio("y", "n", name="y")
WEEK = {"days": 7}
FOURTEEN, SEVEN = measured(14), measured(7)
TOTAL, BAND = measured(y=WEEK), measured(y={"band": [1, 8]})
RATIO, OTHER_RATIO = (measured(metric=PER_N, y=WEEK, n=n, made=LAST) for n in (WEEK, {"days": 3}))
DAILY = {"kind": "daily_average", "days": 7}


@pytest.mark.parametrize(
    ("reads", "out"),
    [
        pytest.param([FOURTEEN] * 3 + [measured(7, made=LAST)], [3], id="days"),
        pytest.param([measured()] * 3 + [measured(cap=100.0)], [3], id="cap"),
        pytest.param([FOURTEEN, measured(y={"days": 14}), measured()], [], id="same_days"),
        pytest.param([TOTAL] * 3 + [measured(y={"days": None})], [3], id="no_end"),
        pytest.param([BAND] * 2 + [measured(y={"band": [1, 15]}, made=LAST)], [2], id="bands"),
        pytest.param([BAND] * 2 + [measured(8, made=LAST)], [2], id="a_band_is_not_days"),
        pytest.param([TOTAL] * 2 + [measured(y=DAILY, made=LAST)], [2], id="total_or_average"),
        pytest.param([RATIO] * 2 + [OTHER_RATIO], [2], id="denominators_of_other_days"),
        pytest.param([TOTAL] * 2 + [measured(z=DAILY, made=LAST)], [], id="no_saved_window"),
        pytest.param([TOTAL] * 2 + [measured(made=LAST)], [], id="no_warehouse"),
        pytest.param(
            [measured(14, made="2026-01-02"), FOURTEEN, measured(7, made="2026-01-03"), SEVEN],
            [0, 1],
            id="a_tie_goes_to_the_one_made_last",
        ),
    ],
)
def test_experiments_measured_otherwise_than_most_are_left_out(reads, out):
    for k, one in agree(dict(enumerate(reads))).items():
        for estimate in one.estimates.values():
            assert estimate.reason == ("other_definition" if k in out else None)
            assert (estimate.y is None) == (k in out)


def test_a_ratio_whose_columns_count_other_days_says_no_days():
    assert "days" not in OTHER_RATIO.definition
    assert RATIO.definition["days"] == 7


@pytest.mark.parametrize(
    ("reason", "given"),
    [
        ("allocation_mismatch", {"sample_ratio": MISMATCH}),
        ("not_randomized", {"design": incr.Observational(adjust=["x"])}),
    ],
)
def test_results_that_are_not_read_do_not_vote(reason, given):
    bad = measured(7, **given)
    out = agree(dict(enumerate([bad, bad, bad, FOURTEEN, FOURTEEN])))
    for scale in ("lift", "diff"):
        said = [one.estimates[scale] for one in out.values()]
        assert [one.reason for one in said] == [reason] * 3 + [None] * 2
        assert [one.y is None for one in said] == [True] * 3 + [False] * 2


def test_a_measure_with_only_pre_days_says_nothing_of_days():
    assert "days" not in measured(y={"pre_days": 7}).definition


def test_a_metric_read_by_day_has_all_days():
    assert read(result([arms_row()], date="day"), "y").definition["days"] == "all"


def test_a_saved_measure_window_is_read_back_as_its_days(tmp_path, con):
    events, exposures = warehouse(con)
    window = measure.total(events, column="amount", days=14, missing="skip")
    data = exposures(measures={"spend": window})
    result_ = incr.analyze(data, control="a", metrics=[incr.mean("spend", missing="skip")])
    result_.save(tmp_path / "saved.json")
    loaded = incr.load(tmp_path / "saved.json")
    assert read(loaded, "spend").definition["days"] == 14


@pytest.fixture
def con():
    return connect()
