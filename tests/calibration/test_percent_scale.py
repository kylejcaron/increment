"""The committed percent-scale report passes the rules of its protocol."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from scipy.stats import beta

_REPORT = Path(__file__).parents[2] / "calibration/reports/percent_scale.json.gz"
_K = (10, 30, 100, 300, 1000)
_TAIL = 0.05 / 15


def _lower(groups: list[dict]) -> float:
    n, covered = sum(g["sets"] for g in groups), sum(g["covered"] for g in groups)
    return beta.ppf(_TAIL, covered, n - covered + 1)


@pytest.mark.slow
def test_percent_ranges_meet_the_data_based_rule():
    # calibration/protocols/percent_scale.md.
    report = json.loads(gzip.decompress(_REPORT.read_bytes()))
    cells, cuped = report["cells"], report["cuped"]
    fixed = {(c["kind"], c["smaller"], c["allocation"]) for c in cells if c["design"] == "fixed"}
    assert len(fixed) + len(report["not_drawn"]) == 120
    assert len(cells) == (len(fixed) + 18) * len(_K) * 2
    assert all(c["sets"] == (300 if c["design"] == "fixed" else 600) for c in cells)
    # 1. Sets with S at most .05 cover above .94, by range and K.
    for name in ("average", "combine"):
        for k in _K:
            mine = [c["bands"]["show"] for c in cells if c["range"] == name and c["k"] == k]
            assert _lower(mine) > 0.94, (name, k)
    # 2. A cell clearly covering under .90 is flagged in at least 95% of its sets.
    for c in cells:
        if beta.ppf(0.975, c["covered"] + 1, c["sets"] - c["covered"]) < 0.90:
            assert c["flagged"] >= 0.95 * c["sets"], c
    # 3. CUPED at equal groups covers above .94 at every K.
    for k in _K:
        mine = [c for c in cuped if c["k"] == k]
        assert [c["sets"] for c in mine] == [1500] * 16
        assert _lower(mine) > 0.94, k
