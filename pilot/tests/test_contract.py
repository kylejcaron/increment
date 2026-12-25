"""What users and other files rely on in the declarations, the refusals, moments and numerics."""

import copy
import itertools
import json
import math
import pickle
import random
import sys
from dataclasses import dataclass
from fractions import Fraction
from types import ModuleType

import incr
import numpy as np
import pytest
from incr import (
    Encouragement,
    Observational,
    Randomized,
    Sequential,
    _units,
    conversion,
    custom,
    mean,
    numerics,
    quantile,
    ratio,
    retention,
)
from incr.errors import CODES, check_alpha, hidden, refuse

HALVES = {"control": 0.5, "treatment": 0.5}
DRAWN = Randomized(allocation=HALVES, scheme="independent")
EXACT = Sequential(method="exact")
GUARD = {"role": "guardrail", "better": "lower", "margin_diff": 0.01}


@dataclass(frozen=True)
class Toy:
    """A value of a unit, as a schedule or a prior is: a kind, what it declares, and plain data."""

    size: int = 1
    kind = "toy"
    declares = {"arm": "arm", "control": "off", "unit": "store"}

    def to_dict(self):
        return {"size": self.size}


@pytest.fixture
def toy(monkeypatch):
    """The unit behind Toy: it reads its values back, and refuses a call split by segment."""
    unit = ModuleType("toy_unit")
    unit.load = lambda saved: Toy(saved["size"])
    unit.check = lambda spec: (
        spec.by and refuse("unsupported", field="by", value=spec.by, route="the call without by=")
    )
    monkeypatch.setitem(sys.modules, "toy_unit", unit)
    monkeypatch.setitem(_units.UNITS, "toy", "toy_unit")


def spec(*metrics, **given):
    return incr.Spec(metrics=list(metrics) or [mean("y")], **given)


def clustered(*metrics, **given):
    return spec(*metrics, design=Randomized(cluster="store"), **given)


# What is refused: code, field, value, the call, and the call its route leads to.
REFUSALS = [
    ("invalid_option", "column", 5, lambda: mean(5), lambda: mean("y")),
    (
        "invalid_option",
        "covariate",
        ("x", "x"),
        lambda: mean("y", covariate=["x", "x"]),
        lambda: mean("y", covariate=["x"]),
    ),
    (
        "invalid_option",
        "missing",
        "drop",
        lambda: mean("y", missing="drop"),
        lambda: mean("y", missing="skip"),
    ),
    (
        "conflicting_option",
        "covariate_missing",
        "zero",
        lambda: mean("y", covariate_missing="zero"),
        lambda: mean("y", covariate="x", covariate_missing="zero"),
    ),
    (
        "conflicting_option",
        "floor",
        9,
        lambda: mean("y", cap=5, floor=9),
        lambda: mean("y", cap=5, floor=4),
    ),
    ("out_of_range", "cap", math.inf, lambda: mean("y", cap=math.inf), lambda: mean("y", cap=1.0)),
    ("out_of_range", "days", 0, lambda: mean("y", days=0), lambda: mean("y", days=1)),
    (
        "invalid_option",
        "band",
        (7, 7),
        lambda: retention("y", (7, 7)),
        lambda: retention("y", (7, 8)),
    ),
    ("invalid_option", "band", None, lambda: retention("y", None), lambda: retention("y", 7)),
    ("out_of_range", "q", 1, lambda: quantile("y", 1), lambda: quantile("y", 0.9)),
    ("invalid_option", "prior", 0.1, lambda: mean("y", prior=0.1), lambda: mean("y", prior=Toy())),
    ("invalid_option", "fn", "mean", lambda: custom("y", "mean"), lambda: custom("y", max)),
    (
        "missing_option",
        "better",
        None,
        lambda: mean("y", role="guardrail"),
        lambda: mean("y", **GUARD),
    ),
    (
        "missing_option",
        "margin_lift",
        None,
        lambda: mean("y", role="guardrail", better="lower"),
        lambda: mean("y", role="guardrail", better="lower", margin_lift=0.1),
    ),
    (
        "conflicting_option",
        "margin_lift",
        0.1,
        lambda: mean("y", margin_lift=0.1, **GUARD),
        lambda: mean("y", **GUARD),
    ),
    (
        "conflicting_option",
        "margin_diff",
        0.1,
        lambda: mean("y", margin_diff=0.1),
        lambda: mean("y", **GUARD),
    ),
    (
        "out_of_range",
        "margin_lift",
        1.0,
        lambda: mean("y", role="guardrail", better="higher", margin_lift=1.0),
        lambda: mean("y", role="guardrail", better="higher", margin_diff=1.0),
    ),
    (
        "unsupported",
        "covariate",
        "x",
        lambda: quantile("y", 0.9, covariate="x"),
        lambda: quantile("y", 0.9),
    ),
    (
        "unsupported",
        "role",
        "guardrail",
        lambda: quantile("y", 0.9, role="guardrail", better="lower"),
        lambda: conversion("y_over_limit", **GUARD),
    ),
    ("unsupported", "cap", 5, lambda: ratio("y", "w", cap=5), lambda: ratio("y", "w")),
    (
        "unsupported",
        "covariate",
        ("x",),
        lambda: conversion("y", method="exact", covariate="x"),
        lambda: conversion("y", method="exact"),
    ),
    ("invalid_option", "colour", 1, lambda: ratio("y", "w", colour=1), lambda: ratio("y", "w")),
    (
        "invalid_option",
        "allocation",
        {"True": 1, "true": 1},
        lambda: Randomized(allocation={True: 1, "true": 1}),
        lambda: Randomized(allocation={True: 1, False: 1}),
    ),
    (
        "out_of_range",
        "allocation",
        0,
        lambda: Randomized(allocation={"a": 0, "b": 1}),
        lambda: Randomized(allocation={"a": 1, "b": 1}),
    ),
    (
        "invalid_option",
        "adjust",
        "age",
        lambda: Observational(adjust="age"),
        lambda: Observational(adjust=["age"]),
    ),
    (
        "conflicting_option",
        "folds",
        5,
        lambda: Observational(adjust=["age"], folds=5),
        lambda: Observational(adjust=["age"], folds=5, method="aipw"),
    ),
    (
        "invalid_option",
        "segments",
        {"country": "us"},
        lambda: Sequential(method="exact", segments={"country": "us"}),
        lambda: Sequential(method="exact", segments={"country": ["us"]}),
    ),
    (
        "conflicting_option",
        "expected_units",
        9,
        lambda: Sequential(method="exact", expected_units=9),
        lambda: Sequential(method="asymptotic", expected_units=9),
    ),
    ("out_of_range", "alpha", 1.0, lambda: spec(alpha=1.0), lambda: spec(alpha=0.05)),
    ("invalid_option", "design", "blocked", lambda: spec(design="blocked"), lambda: spec()),
    (
        "conflicting_option",
        "unit",
        "id",
        lambda: spec(design=Toy(), unit="id"),
        lambda: spec(design=Toy()),
    ),
    (
        "unknown_control",
        "control",
        "ctrl",
        lambda: spec(design=DRAWN, control="ctrl"),
        lambda: spec(design=DRAWN, control="control"),
    ),
    ("invalid_option", "metrics", ("y",), lambda: incr.Spec(metrics=["y"]), lambda: spec()),
    (
        "duplicate_metric_name",
        "metrics",
        "y",
        lambda: spec(mean("y"), mean("y")),
        lambda: spec(mean("y"), mean("y", name="again")),
    ),
    (
        "conflicting_option",
        "alternative",
        "less",
        lambda: spec(mean("y", role="primary", better="higher"), alternative="less"),
        lambda: spec(mean("y", role="primary", better="higher"), alternative="greater"),
    ),
    (
        "out_of_range",
        "alpha",
        0.5,
        lambda: spec(mean("y", **GUARD), alpha=0.5),
        lambda: spec(mean("y", **GUARD), alpha=0.05),
    ),
    ("unsupported", "by", "c", lambda: clustered(by="c"), lambda: clustered()),
    (
        "unsupported",
        "covariate",
        ("x",),
        lambda: clustered(mean("y", covariate="x")),
        lambda: clustered(),
    ),
    (
        "conflicting_option",
        "metrics",
        "arm",
        lambda: spec(mean("arm"), arm="arm"),
        lambda: spec(mean("y"), arm="arm"),
    ),
    (
        "conflicting_option",
        "segment_fdr",
        0.2,
        lambda: spec(segment_fdr=0.2, segment_correction="none"),
        lambda: spec(segment_fdr=0.2, segment_correction="fdr"),
    ),
    (
        "missing_option",
        "allocation",
        None,
        lambda: spec(sequential=EXACT),
        lambda: spec(sequential=EXACT, design=DRAWN),
    ),
    (
        "missing_option",
        "segments",
        None,
        lambda: spec(sequential=EXACT, design=DRAWN, by="c"),
        lambda: spec(
            sequential=Sequential(method="exact", segments={"c": ["x"]}), design=DRAWN, by="c"
        ),
    ),
    (
        "conflicting_option",
        "alpha",
        0.1,
        lambda: spec(alpha=0.05).adding(alpha=0.1),
        lambda: spec(alpha=0.05).replace(alpha=0.1),
    ),
    (
        "invalid_option",
        "level",
        0.1,
        lambda: spec().replace(level=0.1),
        lambda: spec().replace(alpha=0.1),
    ),
    (
        "missing_option",
        "exposed",
        None,
        lambda: spec(mean("y", days=7), arm="a", control="c", unit="u", date="d").names(),
        lambda: spec(
            mean("y", days=7), arm="a", control="c", unit="u", date="d", exposed="e"
        ).names(),
    ),
    (
        "unsupported",
        "fn",
        "<builtin_function_or_method>",
        lambda: spec(custom("y", max)).to_dict(),
        lambda: spec().to_dict(),
    ),
    (
        "not_representable",
        "tail",
        1e-320,
        lambda: numerics.critical(1e-320, 1.0),
        lambda: numerics.critical(1e-10, 1.0),
    ),
]


@pytest.mark.parametrize(("code", "field", "value", "call", "route"), REFUSALS)
def test_a_refusal_names_the_fault_and_a_way_that_works(code, field, value, call, route):
    with pytest.raises(incr.IncrError) as raised:
        call()
    error = raised.value
    assert (error.code, error.field, error.value) == (code, field, value)
    assert type(error) is CODES[code][0]
    assert error.route
    route()
    for same in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert type(same) is type(error) and vars(same) == vars(error)
        assert str(same) == str(error)


def test_a_refusal_carries_several_values_and_never_a_unit_id():
    with pytest.raises(incr.InvalidData) as raised:
        unit, seen = hidden("user-42"), {"rows": 3, "frame": object()}
        refuse("duplicate_units", field="unit", value=unit, route="one row a unit", details=seen)
    error = pickle.loads(pickle.dumps(raised.value))
    assert error.details == {"rows": 3, "frame": "<object>"}
    assert "3" in str(error) and "<str>" in str(error) and "user-42" not in str(error)


@pytest.mark.parametrize("alpha", [5e-324, 1e-12, 0.05, 0.999999, np.float64(0.1)])
def test_every_level_between_zero_and_one_is_accepted(alpha):
    assert check_alpha(alpha) == alpha


SPECS = [
    incr.Spec(),
    spec(
        mean("y", covariate=["x", "plan"], covariate_missing="mean", cap=np.int64(9), days=7),
        ratio("y", "w", role="primary", better="higher"),
        conversion("bought", method="exact", **GUARD),
        retention("active", (7, 14), missing="zero"),
        retention("active", 7, name="ever"),
        quantile("ms", 0.9),
        control=True,
        alpha=0.01,
        trend="daily",
        design=Randomized(allocation={True: 3, False: 1}),
    ),
    spec(design=Encouragement(uptake="clicked", exclusion="only by the click", scheme="quota")),
    spec(design=Observational(adjust=["age"], method="dml", seed=7, folds=3)),
    spec(
        design=DRAWN,
        by="country",
        sequential=Sequential(method="asymptotic", segments={"country": ["us", "eu"]}),
    ),
]


@pytest.mark.parametrize("declared", SPECS)
def test_a_saved_spec_is_the_same_spec(declared, tmp_path):
    declared.save(tmp_path / "plan")
    for same in (incr.load(tmp_path / "plan"), incr.Spec.from_dict(declared.to_dict())):
        assert same == declared
        assert same.replace(fdr=0.2) == declared.replace(fdr=0.2)


def test_a_saved_spec_still_knows_what_was_declared(tmp_path):
    spec(alpha=0.05).save(tmp_path / "plan")
    loaded = incr.load(tmp_path / "plan")
    assert loaded.adding(fdr=0.2).fdr == 0.2
    with pytest.raises(incr.InvalidArgument):
        loaded.adding(alpha=0.1)


def test_a_units_values_and_rules_reach_a_spec(toy, tmp_path):
    declared = spec(mean("y", prior=Toy(2)), design=Toy(3))
    declared.save(tmp_path / "plan")
    assert incr.load(tmp_path / "plan") == declared
    assert declared.names()["unit"] == "store"
    with pytest.raises(incr.Unsupported):
        declared.replace(by="country")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"format": 0}, incr.StaleArtifact),
        ({"holds": "result"}, incr.InvalidData),
        ({"body": {"colour": 1}}, incr.InvalidData),
        (
            {"body": {"declared": [], "design": {"kind": "randomized", "colour": 1}}},
            incr.InvalidData,
        ),
        ({"body": {"declared": [], "design": {"kind": "unheard of"}}}, incr.Unsupported),
        ({"body": {"declared": ["alpha"], "alpha": 7}}, incr.OutOfRange),
        (None, incr.InvalidData),
    ],
)
def test_a_file_that_is_not_a_spec_of_this_release_is_refused(change, error, tmp_path):
    path = tmp_path / "plan"
    spec().save(path)
    path.write_text("{" if change is None else json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(error) as raised:
        incr.load(path)
    assert raised.value.route


def test_a_name_is_taken_from_wherever_it_is_declared_once():
    exposures = {"arm": "variant", "unit": "user", "exposed": "at", "date": "day"}
    found = spec(mean("y", days=7), control="c").names(exposures)
    assert (found["arm"], found["control"], found["exposed"], found["by"]) == (
        "variant",
        "c",
        "at",
        None,
    )
    with pytest.raises(incr.InvalidArgument) as raised:
        spec(control="c", arm="variant").names(exposures)
    assert raised.value.code == "conflicting_option"


@pytest.mark.parametrize(
    ("given", "rule"),
    [
        ({}, ("fdr", 0.10)),
        ({"segment_fdr": 0.2}, ("fdr", 0.2)),
        ({"design": Encouragement(uptake="d")}, ("none", 0.10)),
        ({"design": DRAWN, "sequential": Sequential(method="asymptotic")}, ("bonferroni", 0.10)),
        ({"design": DRAWN, "sequential": EXACT}, ("fdr", 0.10)),
    ],
)
def test_segments_are_selected_as_the_design_calls_for(given, rule):
    assert spec(**given).segment_rule == rule


# Moments


def moments(rows, **counts):
    columns = dict(zip(("y", "w", "x"), rows.T, strict=True))
    ones = int((rows[:, 0] > 0).sum())
    return numerics.centred(columns, third=True, successes=ones, units=2 * len(rows), **counts)


@pytest.mark.parametrize("offset", [0.0, 1e9])
def test_moments_add_up_in_any_order_and_split(offset):
    rows = np.random.default_rng(3).normal(size=(60, 3)) * [1.0, 5.0, 0.01] + offset
    whole = moments(rows, clipped=(3, 6))
    parts = [moments(part, clipped=(1, 2)) for part in (rows[:1], rows[1:20], rows[20:])]
    for order in itertools.permutations([*parts, moments(rows[:0])]):
        total = sum(order[1:], order[0])
        assert (total.n, total.successes, total.units, total.clipped) == (
            60,
            whole.successes,
            120,
            (3, 6),
        )
        assert total.ref == pytest.approx(whole.ref, rel=1e-15)
        assert np.array(total.c2) == pytest.approx(
            np.array(whole.c2), rel=1e-7 if offset else 1e-12
        )
        assert total.c3 == pytest.approx(whole.c3, rel=1e-6 if offset else 1e-10)
    assert parts[1] + parts[2] == parts[2] + parts[1]
    shuffled = moments(np.random.default_rng(1).permutation(rows), clipped=(3, 6))
    assert shuffled == whole


def test_moments_that_lack_a_sum_lack_it_in_total():
    rows = np.arange(12.0).reshape(4, 3)
    bare = numerics.centred(dict(zip("ywx", rows.T, strict=True)))
    total = bare + moments(rows)
    assert (total.n, total.c3, total.successes, total.units, total.clipped) == (
        8,
        None,
        None,
        None,
        None,
    )


def test_counts_give_the_moments_of_their_zeros_and_ones():
    counted = numerics.bernoulli("y", 7, 3)
    listed = numerics.centred({"y": np.array([1.0] * 3 + [0.0] * 4)})
    assert numerics.exact_mean(counted) == Fraction(3, 7)
    assert numerics.covariance(counted) == pytest.approx(numerics.covariance(listed), rel=1e-15)
    assert counted.successes == 3


# Numerics: the edge cases of pilot/features/plain/method.md, against closed forms


@pytest.mark.parametrize(
    ("values", "total"),
    [
        ([1e100, 1.0, -1e100], 1.0),
        ([1.7e308, 1.7e308, -1.7e308], 1.7e308),
        ([1.7e308, 1.7e308], math.inf),
        ([math.inf, 1.0], math.inf),
        ([math.inf, -math.inf], math.nan),
        ([], 0.0),
    ],
)
def test_sums_are_correctly_rounded(values, total):
    found = numerics.exact_sum(np.array(values, dtype=float))
    assert found == total or (math.isnan(found) and math.isnan(total))


@pytest.mark.parametrize("tail", [0.4, 0.025, 1e-9, 1e-16, 1e-300, 1e-320, 5e-324])
def test_t_quantile_with_two_degrees_of_freedom_has_a_closed_form(tail):
    want = (1 - 2 * tail) / math.sqrt(2 * (1 - tail)) / math.sqrt(tail)
    assert numerics.t_quantile(tail, 2.0) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize(
    ("tail", "df", "want"),
    [
        (0.5, 3.0, 0.0),
        (0.975, 7.0, -numerics.t_quantile(0.025, 7.0)),
        (0.025, math.inf, 1.959963984540054),
        (0.025, 1e20, 1.959963984540054),
        (0.25, 1.0, 1.0),
        (1e-320, 1.0, math.inf),
        (1e-320, 500.0, 94.2130598478493),  # today's package
        (0.0, 3.0, math.nan),
        (0.1, 0.0, math.nan),
    ],
)
def test_t_quantile_at_its_edges(tail, df, want):
    assert numerics.t_quantile(tail, df) == pytest.approx(want, rel=1e-14, nan_ok=True)


@pytest.mark.parametrize(
    ("coefficients", "pieces"),
    [
        ((1, 0, -4), ((-2.0, 2.0),)),
        ((-1, 0, 4), ((None, -2.0), (2.0, None))),
        ((-1, 0, -1), ((None, None),)),
        ((1, 0, 1), ()),
        ((0, 2, -4), ((None, 2.0),)),
        ((0, -2, 4), ((2.0, None),)),
        ((0, 0, 1), ()),
        ((0, 0, 0), ((None, None),)),
        ((1, -2, 1), ((1.0, 1.0),)),
    ],
)
def test_a_quadratic_set_has_the_right_shape(coefficients, pieces):
    assert numerics.quadratic_set(*map(Fraction, coefficients)) == pieces


def test_the_ends_of_a_set_are_the_nearest_floats_outside_it():
    lower, upper = numerics.quadratic_set(Fraction(1), Fraction(0), Fraction(-2))[0]
    for end, inward in ((lower, 0.0), (upper, 0.0)):
        assert Fraction(end) ** 2 > 2 > Fraction(math.nextafter(end, inward)) ** 2


def test_a_ratio_is_rejected_exactly_when_it_lies_outside_its_set():
    draw = random.Random(5)
    for _ in range(300):
        a, c = Fraction(draw.gauss(0, 1)), Fraction(draw.gauss(1, 1))
        own, shared = Fraction(draw.random()), Fraction(draw.random())
        joint = (a, c, own + shared, shared, -shared)
        quantile = numerics.critical(0.05, 9.0)
        pieces = numerics.fieller_set(*joint, quantile)
        null = draw.gauss(0, 1)
        inside = any((lo is None or lo <= null) and (hi is None or null <= hi) for lo, hi in pieces)
        p = numerics.fieller_p_value(*joint, 9.0, null, "two-sided")
        assert inside == (p > 0.10)
        ends = (numerics.fieller_p_value(*joint, 9.0, null, side) for side in ("greater", "less"))
        assert min(ends) >= p / 2 * (1 - 1e-12)


def test_a_ratio_far_from_its_null_keeps_a_p_value():
    apart = Fraction(200), Fraction(1), Fraction(1), Fraction(0), Fraction(0)
    p = numerics.fieller_p_value(*apart, 5.0, 0.0, "greater")
    assert p == pytest.approx(numerics.p_value(200.0, 5.0, "greater"), rel=1e-12)


def test_a_lift_and_its_interval():
    lift, lower, upper = numerics.lift_interval(math.log(1.25), 0.1, None, 0.025)
    assert lift == pytest.approx(0.25, rel=1e-15)
    assert (1 + lower) * (1 + upper) == pytest.approx(1.25**2, rel=1e-14)
    flat = numerics.near_flat(math.log(1.25), 0.1)
    assert flat == pytest.approx((math.log(1.25), 0.1), rel=1e-12)
    for log in (800.0, -800.0):
        with pytest.raises(incr.OutOfRange):
            numerics.lift_interval(log, 0.1, None, 0.025)


def test_a_split_level_never_adds_up_to_more():
    for parts in range(1, 60):
        assert parts * Fraction(numerics.share(0.05, parts)) <= Fraction(0.05)
    assert numerics.down(Fraction(1, 3)) < numerics.up(Fraction(1, 3))
    assert numerics.welch_df(1.0, 9, 1.0, 9) == pytest.approx(18.0)
    assert numerics.welch_df(1.0, 9, 0.0, 4) == pytest.approx(9.0)
