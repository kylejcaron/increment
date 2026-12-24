"""The committed shipped-impact report passes the rule of its protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scipy.stats import beta

_REPORT = Path(__file__).parents[2] / "calibration/reports/shipped_impact.json"


@pytest.mark.slow
def test_model_drawn_programs_cover_the_shipped_total():
    report = json.loads(_REPORT.read_text())
    cells = report["cells"]
    assert len(cells) == 96
    # calibration/protocols/shipped_impact.md: at each K the four model cells, pooled over
    # programs that launched something, have an exact two-sided 95% interval above .90.
    for k in (10, 30, 500):
        model = [c for c in cells if c["k"] == k and c["law"] == "model"]
        assert (len(model), sum(c["programs"] for c in model)) == (4, 600)
        covered, n = sum(c["covered"] for c in model), sum(c["launched"] for c in model)
        assert beta.ppf(0.025, covered, n - covered + 1) > 0.90
    low = [c for c in cells if c["launched"] and c["covered"] / c["launched"] < 0.75]
    assert report["below_warning"] == low
