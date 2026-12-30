"""The programme model matches brute-force integration and stays stable."""

from __future__ import annotations

import json
from functools import cache
from math import isfinite, sqrt
from pathlib import Path

import pytest

from increment.program import effects

_ORACLE = json.loads((Path(__file__).parent / "program_effects.json").read_text())["cases"]


def _fit(y, se):
    from increment.program.effects import fit

    return fit(y, se)


@cache
def _oracle_fit(case):
    return _fit(_ORACLE[case]["y"], _ORACLE[case]["se"])


@pytest.mark.parametrize("case", ["ten", "mixed_sizes", "big_winners"])
def test_the_next_effect_matches_a_dense_grid(case):
    expected = _ORACLE[case]["next_effect"]
    got = _oracle_fit(case).next_effect()
    width = expected["upper"] - expected["lower"]
    assert got.chance_above_zero == pytest.approx(expected["probability_increase"], abs=3e-4)
    assert (got.lower, got.upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=1e-3 * width
    )


@pytest.mark.parametrize("case", ["ten", "mixed_sizes", "big_winners"])
def test_the_average_effect_matches_a_dense_grid(case):
    expected = _ORACLE[case]["average_effect"]
    width = expected["upper"] - expected["lower"]
    fit = _oracle_fit(case)
    k = len(_ORACLE[case]["y"])
    # Equal weights give the mean of the effects, through the weighted total.
    mean = fit.weighted_total([1.0] * k)
    assert (mean.total / k, mean.lower / k, mean.upper / k) == pytest.approx(
        (expected["estimate"], expected["lower"], expected["upper"]), abs=1e-3 * width
    )
    estimate, se, _, _ = fit.average_with_monitored([True] * k)
    assert estimate == pytest.approx(expected["estimate"], abs=1e-3 * width)
    assert 0 < se < width


@pytest.mark.parametrize("name", ["one", "two", "all"])
def test_a_weighted_total_matches_a_dense_grid(name):
    expected = _ORACLE["mixed_sizes"]["weighted_total"][name]
    got = _oracle_fit("mixed_sizes").weighted_total(expected["weights"])
    width = expected["upper"] - expected["lower"]
    assert got.total == pytest.approx(expected["total"], rel=1e-3)
    assert (got.lower, got.upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=3e-3 * width
    )


def test_with_nothing_monitored_the_average_is_the_plain_mean():
    case = _ORACLE["mixed_sizes"]
    k = len(case["y"])
    estimate, se, lower, upper = _oracle_fit("mixed_sizes").average_with_monitored([False] * k)
    assert estimate == pytest.approx(sum(case["y"]) / k, rel=1e-12)
    assert se == pytest.approx(sqrt(sum(s * s for s in case["se"])) / k, rel=1e-12)
    assert (lower, upper) == pytest.approx(
        (estimate - 1.959963984540054 * se, estimate + 1.959963984540054 * se), rel=1e-12
    )


def test_one_monitored_experiment_enters_at_its_posterior_over_k():
    # The fixture's "one" total puts weight 25 on one experiment, so per unit it is that
    # experiment's posterior mean; the average takes it at 1/k, not at full weight.
    case = _ORACLE["mixed_sizes"]
    k = len(case["y"])
    one = case["weighted_total"]["one"]
    target = one["weights"].index(25)
    unit = one["total"] / 25
    flags = [i == target for i in range(k)]
    estimate, se, _, _ = _oracle_fit("mixed_sizes").average_with_monitored(flags)
    unmonitored = [i for i in range(k) if not flags[i]]
    expected = (sum(case["y"][i] for i in unmonitored) + unit) / k
    assert estimate == pytest.approx(expected, abs=1e-3 * unit / k)
    assert se >= sqrt(sum(case["se"][i] ** 2 for i in unmonitored)) / k


def test_a_weighted_total_is_unchanged_by_rerun_and_sums_its_effects():
    fit = _oracle_fit("mixed_sizes")
    weights = _ORACLE["mixed_sizes"]["weighted_total"]["all"]["weights"]
    base = fit.weighted_total(weights)
    assert fit.weighted_total(weights) == base
    assert sum(w * e for w, e in zip(weights, base.effects, strict=True)) == pytest.approx(
        base.total, rel=1e-9
    )


def test_a_total_scales_with_its_units():
    fit = _oracle_fit("mixed_sizes")
    weights = _ORACLE["mixed_sizes"]["weighted_total"]["all"]["weights"]
    base = fit.weighted_total(weights)
    # Unit counts up to a billion.
    factor = 1e9 / max(weights)
    big = fit.weighted_total([w * factor for w in weights])
    assert (big.total, big.lower, big.upper) == pytest.approx(
        (base.total * factor, base.lower * factor, base.upper * factor), rel=1e-9
    )
    assert big.effects == pytest.approx(base.effects, rel=1e-12)


@pytest.mark.parametrize(
    ("weights", "code"),
    [
        ([0.0] * 8, "out_of_range"),
        ([1.0] * 7, "invalid_option"),
        ([1.0] * 7 + [-1.0], "out_of_range"),
        ([1.0] * 7 + [float("inf")], "out_of_range"),
        ([float("nan")] * 8, "out_of_range"),
        ([1.0] * 7 + ["x"], "invalid_option"),
    ],
    ids=["all-zero", "one-short", "negative", "infinite", "not-a-number", "text"],
)
def test_unusable_weights_are_refused(weights, code):
    from increment.errors import IncrementError

    with pytest.raises(IncrementError) as raised:
        _oracle_fit("mixed_sizes").weighted_total(weights)
    assert raised.value.code == code


def test_a_bad_standard_error_is_named_as_se():
    from increment.errors import IncrementError

    with pytest.raises(IncrementError) as raised:
        _fit([1.0, 2.0], [1.0, float("inf")])
    assert (raised.value.code, raised.value.field) == ("out_of_range", "se")


@pytest.mark.slow
def test_a_line_too_long_to_lay_out_is_refused(monkeypatch):
    y, se = [-1, -1], [0.48, 0.01]
    monkeypatch.setattr(effects, "_LINE_NODES", 129)
    with pytest.raises(ArithmeticError):
        _fit(y, se)
    monkeypatch.undo()
    nxt = _fit(y, se).next_effect()
    assert isfinite(nxt.lower) and isfinite(nxt.upper)


def _summary(fit):
    nxt = fit.next_effect()
    estimate, se, lower, upper = fit.average_with_monitored([True] * 8)
    return nxt.chance_above_zero, nxt.lower, nxt.upper, estimate, lower, upper


@pytest.mark.slow
def test_a_fit_does_not_depend_on_the_order_of_experiments():
    y, se = _ORACLE["mixed_sizes"]["y"], _ORACLE["mixed_sizes"]["se"]
    base = _summary(_fit(y, se))
    width = base[2] - base[1]
    for factor in (1e-6, 1e6):
        scaled = _summary(_fit([v * factor for v in y], [s * factor for s in se]))
        assert scaled[0] == pytest.approx(base[0], abs=1e-9)
        assert tuple(v / factor for v in scaled[1:]) == pytest.approx(base[1:], abs=1e-9 * width)
    # Entry j of a shuffled input is experiment order[j]; every output must follow it.
    order = [3, 7, 0, 5, 1, 6, 2, 4]
    shuffled = _fit([y[i] for i in order], [se[i] for i in order])
    assert _summary(shuffled) == pytest.approx(base, abs=1e-9)
    assert _summary(_fit(y, se)) == base
    two = _ORACLE["mixed_sizes"]["weighted_total"]["two"]
    got = shuffled.weighted_total([two["weights"][i] for i in order])
    two_width = two["upper"] - two["lower"]
    assert got.total == pytest.approx(two["total"], rel=1e-3)
    assert (got.lower, got.upper) == pytest.approx(
        (two["lower"], two["upper"]), abs=3e-3 * two_width
    )
    unshuffled = _oracle_fit("mixed_sizes").weighted_total(two["weights"]).effects
    assert got.effects == pytest.approx(tuple(unshuffled[i] for i in order), rel=1e-9)
    flags = [i % 2 == 0 for i in range(8)]
    assert shuffled.average_with_monitored([flags[i] for i in order]) == pytest.approx(
        _oracle_fit("mixed_sizes").average_with_monitored(flags), rel=1e-9
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("y", "se"),
    [
        ([0.3] * 8, [1.0] * 8),
        ([0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 1e6], [1.0] * 8),
        (
            [0.002, -0.01, 0.03, 0.2, -0.5, 2.0, -8.0, 40.0],
            [1e-3, 1e-2, 0.03, 0.3, 1, 10, 1e2, 1e3],
        ),
    ],
    ids=["all-equal", "one-enormous", "se-across-six-decades"],
)
def test_extreme_programmes_stay_finite(y, se):
    fit = _fit(y, se)
    nxt = fit.next_effect()
    estimate, se_mean, lower, upper = fit.average_with_monitored([True] * len(y))
    assert 0.0 <= nxt.chance_above_zero <= 1.0
    assert all(map(isfinite, (nxt.lower, nxt.upper, estimate, se_mean, lower, upper)))
    assert nxt.lower < nxt.upper
    assert lower < estimate < upper
