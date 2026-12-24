"""The two-group program model matches brute-force integration and stays stable."""

from __future__ import annotations

import json
from functools import cache
from math import isfinite
from pathlib import Path

import pytest

_ORACLE = json.loads(
    (Path(__file__).parents[1] / "oracles" / "fixtures" / "program_effects.json").read_text()
)["cases"]


def _fit(y, se):
    from increment.estimation.program_effects import fit_program_effects

    return fit_program_effects(y, se)


@cache
def _oracle_fit(case):
    return _fit(_ORACLE[case]["y"], _ORACLE[case]["se"])


@pytest.mark.parametrize("case", ["ten", "mixed_sizes", "big_winners"])
def test_next_effect_matches_brute_force(case):
    expected = _ORACLE[case]["next_effect"]
    got = _oracle_fit(case).next_effect()
    width = expected["upper"] - expected["lower"]
    assert got.probability_increase == pytest.approx(expected["probability_increase"], abs=3e-4)
    assert (got.lower, got.upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=1e-3 * width
    )


@pytest.mark.parametrize("case", ["ten", "mixed_sizes", "big_winners"])
def test_average_effect_matches_brute_force(case):
    expected = _ORACLE[case]["average_effect"]
    got = _oracle_fit(case).average_effect()
    width = expected["upper"] - expected["lower"]
    assert (got.estimate, got.lower, got.upper) == pytest.approx(
        (expected["estimate"], expected["lower"], expected["upper"]), abs=1e-3 * width
    )
    assert 0 < got.sd < width


def _summary(fit):
    nxt, avg = fit.next_effect(), fit.average_effect()
    return nxt.probability_increase, nxt.lower, nxt.upper, avg.estimate, avg.lower, avg.upper


@pytest.mark.slow
def test_fit_is_unchanged_by_units_order_and_rerun():
    y, se = _ORACLE["mixed_sizes"]["y"], _ORACLE["mixed_sizes"]["se"]
    base = _summary(_fit(y, se))
    width = base[2] - base[1]
    for factor in (1e-6, 1e6):
        scaled = _summary(_fit([v * factor for v in y], [s * factor for s in se]))
        assert scaled[0] == pytest.approx(base[0], abs=1e-9)
        assert tuple(v / factor for v in scaled[1:]) == pytest.approx(base[1:], abs=1e-9 * width)
    order = [3, 7, 0, 5, 1, 6, 2, 4]
    shuffled = _summary(_fit([y[i] for i in order], [se[i] for i in order]))
    assert shuffled == pytest.approx(base, abs=1e-9)
    assert _summary(_fit(y, se)) == base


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
def test_extreme_programs_stay_finite(y, se):
    fit = _fit(y, se)
    nxt, avg = fit.next_effect(), fit.average_effect()
    assert 0.0 <= nxt.probability_increase <= 1.0
    assert all(map(isfinite, (nxt.lower, nxt.upper, avg.estimate, avg.sd, avg.lower, avg.upper)))
    assert nxt.lower < nxt.upper
    assert avg.lower < avg.estimate < avg.upper
