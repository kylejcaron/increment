"""Independent common-effect, equal-experiment and Paule–Mandel references."""

from __future__ import annotations

import json
from math import fsum
from pathlib import Path

import pytest


@pytest.mark.integration
def test_replication_models_match_frozen_oracles():
    from increment.estimation.replication import fit_mean, leave_one_out

    fixture = Path(__file__).with_name("fixtures") / "replication_means.json"
    for case in json.loads(fixture.read_text())["cases"]:
        y, se = case["y"], case["se"]
        common = fit_mean(y, se, model="common")
        exchangeable = fit_mean(y, se, model="exchangeable")
        for model, fit in [("common", common), ("exchangeable", exchangeable)]:
            ref = case[model]
            assert (fit.estimate, fit.se, fit.lower, fit.upper) == pytest.approx(
                (ref["point"], ref["se"], ref["lower"], ref["upper"]), abs=1e-12
            ), case["id"]
            assert fit.q == pytest.approx(case["q"], abs=1e-12)
            assert fit.df == len(y) - 1
        assert common.weights == pytest.approx(case["common"]["weights"])
        assert common.tau2 is None and common.heterogeneity_reason == "not_applicable"
        assert exchangeable.weights == pytest.approx([1 / len(y)] * len(y))
        assert exchangeable.interval_scale == pytest.approx(case["exchangeable"]["interval_scale"])
        if case["exchangeable"]["omissions"][0] is None:
            assert leave_one_out(y, se, model="exchangeable") == (None, None)
        else:
            assert leave_one_out(y, se, model="exchangeable") == pytest.approx(
                case["exchangeable"]["omissions"]
            )
        assert exchangeable.tau2 == pytest.approx(case["tau2"], abs=1e-12)
        if exchangeable.tau2:
            weights = [1 / (error**2 + exchangeable.tau2) for error in se]
            center = fsum(w * value for w, value in zip(weights, y, strict=True)) / fsum(weights)
            q = fsum(w * (value - center) ** 2 for w, value in zip(weights, y, strict=True))
            assert abs(q - exchangeable.df) < 1e-9
