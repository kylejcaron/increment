"""Sizing: the frozen cases of cases/planning.json, what the solvers promise, and refusals."""

import json
import math
import pickle
from pathlib import Path

import incr
import pytest
from incr.errors import InvalidArgument, OutOfRange
from incr.planning import Baseline, mde, power, sample_size

CASES = json.loads((Path(__file__).parents[1] / "cases/planning.json").read_text())


def approx(expected):
    return pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: case["id"])
def test_a_plan_is_that_of_the_formulas_at_fifty_digits(case):
    given = dict(case["input"])
    baseline = dict(given.pop("baseline"))
    made = getattr(Baseline, baseline.pop("kind"))(**baseline)
    plan = getattr(incr, given.pop("solve"))(made, **given)
    for name, value in case["expected"].items():
        limit = CASES["tolerance"][name]
        want = pytest.approx(value, rel=limit.get("rel", 0), abs=limit.get("abs", 0))
        assert getattr(plan, name) == want, name
    assert plan.n_total == plan.n_control + plan.n_treatment


BASELINES = {
    "mean": lambda: Baseline.mean(10.0, 4.0),
    "cuped": lambda: Baseline.mean(10.0, 4.0, rho=0.6),
    "conversion": lambda: Baseline.conversion(0.1),
    "ratio": lambda: Baseline.ratio(6.0, 3.0, 4.0, 1.5, 0.4),
}


@pytest.mark.parametrize(
    ("baseline", "alternative", "allocation", "odds", "lift"),
    [
        ("mean", "two-sided", 0.5, 1.0, -0.05),
        ("cuped", "greater", 0.75, 3.0, 0.05),
        ("conversion", "less", 0.2, 0.25, -1e-3),
        ("ratio", "two-sided", 0.75, 3.0, 1e-3),
    ],
)
def test_sample_size_is_smallest_reaching_target(baseline, alternative, allocation, odds, lift):
    base, test = BASELINES[baseline](), {"lift": lift, "alternative": alternative}
    plan = sample_size(base, power=0.9, allocation=allocation, **test)
    smaller = plan.n_control - 1
    below = power(base, n_control=smaller, n_treatment=math.ceil(smaller * odds), **test)
    assert plan.n_treatment == math.ceil(plan.n_control * odds)
    assert plan.power >= 0.9 > below.power
    at = power(base, n_control=plan.n_control, n_treatment=plan.n_treatment, **test)
    assert at.power == approx(plan.power)


@pytest.mark.parametrize(
    ("baseline", "alternative", "n_control", "n_treatment"),
    [
        ("mean", "two-sided", 2000, None),
        ("cuped", "greater", 800, 3000),
        ("conversion", "less", 2000, None),
        ("ratio", "less", 800, 3000),
    ],
)
def test_mde_returns_the_target_power(baseline, alternative, n_control, n_treatment):
    base = BASELINES[baseline]()
    design = {"n_control": n_control, "n_treatment": n_treatment, "alternative": alternative}
    plan = mde(base, power=0.85, **design)
    assert (plan.lift < 0) == (alternative == "less")
    assert plan.n_treatment == (n_treatment or n_control)
    assert power(base, lift=plan.lift, **design).power == pytest.approx(0.85, abs=1e-6)
    assert power(base, lift=plan.lift * 0.999, **design).power < 0.85


@pytest.mark.parametrize(
    ("call", "error", "field"),
    [
        (lambda b: sample_size(b, lift=0.1, alpha=0.0), OutOfRange, "alpha"),
        (lambda b: sample_size(b, lift=0.1, alternative="both"), InvalidArgument, "alternative"),
        (lambda b: sample_size(b, lift=0.1, power=0.99999), OutOfRange, "power"),
        (lambda b: sample_size(b, lift=0.1, allocation=0.999), OutOfRange, "allocation"),
        (lambda b: sample_size(b, lift=-1.0), OutOfRange, "lift"),
        (lambda b: sample_size(b, lift=-0.1, alternative="greater"), OutOfRange, "lift"),
        (lambda b: sample_size(b, lift=1e-6), OutOfRange, "lift"),
        (lambda b: power(Baseline.conversion(0.6), lift=1.0, n_control=100), OutOfRange, "lift"),
        (lambda b: power(b, lift=0.1, n_control=10, n_treatment=2e9), OutOfRange, "n_treatment"),
        (lambda b: mde(Baseline.mean(1.0, 1e6), n_control=2), OutOfRange, "power"),
        (lambda b: mde(Baseline.conversion(0.9), n_control=5), OutOfRange, "power"),
        (lambda b: power(b, lift=0.1, n_control=100.5), InvalidArgument, "n_control"),
        (lambda b: power(b, lift=0.1, n_control=100, alpha="0.05"), InvalidArgument, "alpha"),
        (lambda b: sample_size(b, lift="5%"), InvalidArgument, "lift"),
        (lambda b: Baseline.mean(0.5, None), InvalidArgument, "sd"),
        (lambda b: Baseline(-10.0, 4.0, 0.0), OutOfRange, "mean"),
        (lambda b: Baseline.mean(1.0, 0.0), OutOfRange, "sd"),
        (lambda b: Baseline.mean(1.0, 1.0, rho=1.0), OutOfRange, "rho"),
        (lambda b: Baseline.conversion(1.0), OutOfRange, "rate"),
        (lambda b: Baseline.ratio(1.0, 1.0, 0.0, 0.0, 0.0), OutOfRange, "sd"),
        (lambda b: Baseline.ratio(1.0, 1.0, 1.0, 1.0, 1.5), OutOfRange, "correlation"),
    ],
)
def test_refusals_name_the_field_and_survive_pickling(call, error, field):
    with pytest.raises(error) as raised:
        call(Baseline.mean(10.0, 4.0))
    copy = pickle.loads(pickle.dumps(raised.value))
    code = "invalid_option" if error is InvalidArgument else "out_of_range"
    assert type(copy) is error
    assert (copy.code, copy.field, copy.route) == (code, field, raised.value.route)
    assert copy.route
