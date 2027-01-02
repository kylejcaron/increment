"""One estimate per experiment: what a saved result gives a program, or why not."""

import dataclasses
import math

import polars as pl
import pytest

import increment as incr
from increment.cells import USERS_DIFF_SE
from increment.program.reading import read
from increment.sample_ratio import SampleRatio
from increment.switchback import Coin, draw

from .program_support import MISMATCH, UNAVAILABLE, arms_row, result, row


def welch(se_c, n_c, se_t, n_t):
    """Welch-Satterthwaite degrees of freedom with arm degrees of freedom n - 1."""
    a, b = se_c**2, se_t**2
    return (a + b) ** 2 / (a * a / (n_c - 1) + b * b / (n_t - 1))


LOOKS = incr.Sequential(method="asymptotic")
COVARIATE = [incr.mean("y", covariate="x")]
SWITCHBACK = draw(
    Coin(probability={"b": 0.4}, shared=False, washout=0, observe=1),
    units=["n", "s", "e", "w"],
    cycles=30,
    seed=3,
    control="a",
)
LONG_TERM = [dataclasses.replace(incr.mean("y"), kind="long_term")]
UNEVEN = {"n_control": 9000, "n_treatment": 1000}
NO_LIFT = {"lift": None, "log_lift_se": None}
NO_DIFF = {"diff": None, "diff_se": None}
Q = ((0.3 / 10) ** 2, (0.4 / 11) ** 2)
# What the usual row gives as estimated, and what its arms' plain averages and errors give.
OWN_LIFT = {"y": math.log(1.1), "v": 0.04**2, "q": Q, "plain": False, "reason": None}
OWN_DIFF = {"y": 1.0, "v": 0.5**2, "plain": False, "reason": None}
PLAIN_LIFT = {"y": math.log(1.1), "v": sum(Q), "q": Q, "plain": True, "reason": None}
PLAIN_DIFF = {"y": 1.0, "v": 0.3**2 + 0.4**2, "plain": True, "reason": None}


def case(name, source, *, metric="y", arm=None, both=None, **scales):
    """What a result gives: the fields named, on each scale or on both."""
    return pytest.param(source, metric, arm, scales or {"lift": both, "diff": both}, id=name)


def no_control_conversions(**options):
    """200 users an arm; nobody in control converts and 9 in treatment do. Analysed with options."""
    frame = pl.DataFrame(
        {
            "user": [f"u{i}" for i in range(400)],
            "day": [1] * 400,
            "variant": ["a"] * 200 + ["t"] * 200,
            "bought": [False] * 200 + [i < 9 for i in range(200)],
        }
    )
    return incr.analyze(
        frame,
        metrics=[incr.conversion("bought")],
        unit="user",
        arm="variant",
        control="a",
        **options,
    )


CASES = [
    case("plain-mean-as-estimated", result([arms_row()]), lift=OWN_LIFT, diff=OWN_DIFF),
    case(
        "switchback-is-randomized-as-estimated",
        result([arms_row()], design=SWITCHBACK),
        lift=OWN_LIFT,
        diff=OWN_DIFF,
    ),
    case(
        "observational-not-randomized",
        result([arms_row()], design=incr.Observational(adjust=["x"])),
        both={"reason": "not_randomized", "y": None},
    ),
    case(
        "covariate-even-as-estimated",
        result([arms_row()], COVARIATE),
        lift=OWN_LIFT,
        diff=OWN_DIFF,
    ),
    case(
        "covariate-uneven-plain",
        result([arms_row(**UNEVEN)], COVARIATE),
        lift=PLAIN_LIFT
        | {"notes": ("read_plain", "small_arms"), "df": welch(0.3 / 10, 9000, 0.4 / 11, 1000)},
        diff=PLAIN_DIFF
        | {"notes": ("read_plain", "small_arms"), "df": welch(0.3, 9000, 0.4, 1000)},
    ),
    case(
        "covariate-uneven-without-arm-errors",
        result([arms_row(**UNEVEN, arm_errors=False)], COVARIATE),
        both={"reason": "no_plain_estimate", "plain": False},
    ),
    case(
        "looks-plain-estimate",
        result([arms_row()], sequential=LOOKS),
        lift=PLAIN_LIFT
        | {"monitored": True, "notes": ("monitored",), "df": welch(0.3 / 10, 5000, 0.4 / 11, 5000)},
        diff=PLAIN_DIFF
        | {"monitored": True, "notes": ("monitored",), "df": welch(0.3, 5000, 0.4, 5000)},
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
        "sample-ratio-unchecked-included",
        result([arms_row()], sample_ratio=UNAVAILABLE),
        lift=OWN_LIFT | {"notes": ("ratio_unchecked",)},
        diff=OWN_DIFF | {"notes": ("ratio_unchecked",)},
    ),
    case(
        "control-average-zero",
        result([arms_row(control=0.0, **NO_LIFT, reason="nonpositive_mean", extra={})]),
        lift={"reason": "nonpositive_mean", "y": None},
        diff={"y": 1.0, "v": 0.5**2, "reason": None},
    ),
    case(
        "conversion-nobody-in-control",
        no_control_conversions(),
        metric="bought",
        lift={"y": None, "reason": "nonpositive_mean"},
        diff={"y": 9 / 200, "v": 0.045 * 0.955 / 199, "df": 199, "reason": None},
    ),
    case(
        "conversion-nobody-in-control-at-a-look",
        no_control_conversions(
            sequential=incr.Sequential(method="exact"),
            design=incr.Randomized(allocation={"a": 0.5, "t": 0.5}, scheme="independent"),
            exposed="day",
        ),
        metric="bought",
        lift={"y": None, "reason": "nonpositive_mean"},
        diff={
            "y": 9 / 200,
            "v": 0.045 * 0.955 / 199,
            "df": 199,
            "plain": True,
            "monitored": True,
            "reason": None,
        },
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
        "a-result-by-segment-has-no-row",
        result([arms_row(segment="US")]),
        both={"reason": "no_row", "y": None},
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
        lift=OWN_LIFT | {"notes": ("small_arms",)},
        diff=OWN_DIFF | {"notes": ("small_arms",)},
    ),
    case(
        "long-term-shared-index",
        result([arms_row(extra={USERS_DIFF_SE: 0.6})], LONG_TERM),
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
            [arms_row(arm_errors=False, **NO_LIFT, **NO_DIFF, reason="nonpositive_mean")],
            sequential=LOOKS,
        ),
        both={"reason": "nonpositive_mean", "y": None, "monitored": True},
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
            [arms_row(**NO_LIFT, reason="unreliable_lift", extra={USERS_DIFF_SE: 0.6})],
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
        diff=PLAIN_DIFF | {"y": 11.0, "monitored": True, "df": welch(0.3, 5000, 0.4, 5000)},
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


def interleaved_result():
    frame = pl.DataFrame(
        {
            "user": [f"u{i}" for i in range(40)] * 2,
            "ranker": ["current"] * 40 + ["new"] * 40,
            "clicks": [i % 3 for i in range(40)] + [(i + 1) % 3 for i in range(40)],
        }
    )
    return incr.analyze(
        frame,
        design=incr.Interleaved(),
        metrics=[incr.mean("clicks")],
        unit="user",
        arm="ranker",
        control="current",
    )


def encouragement_result():
    frame = pl.DataFrame(
        {
            "user": list(range(40)),
            "variant": ["a", "t"] * 20,
            "clicked": [i % 4 == 0 for i in range(40)],
            "spend": [5.0 + i % 7 for i in range(40)],
        }
    )
    design = incr.Encouragement(uptake="clicked", exclusion="an unopened email changes nothing")
    return incr.analyze(
        frame,
        design=design,
        metrics=[incr.mean("spend")],
        control="a",
        unit="user",
        arm="variant",
    )


@pytest.mark.parametrize(
    ("source", "metric"),
    [
        pytest.param(interleaved_result, "clicks", id="interleaved"),
        pytest.param(encouragement_result, "spend", id="encouragement"),
    ],
)
def test_a_design_that_measures_another_effect_is_left_out_on_both_scales(source, metric):
    got = read(source(), metric, None)
    assert {scale: (one.reason, one.y) for scale, one in got.estimates.items()} == {
        "lift": ("other_design", None),
        "diff": ("other_design", None),
    }
