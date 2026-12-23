"""The committed new-effect report passes the rule of its protocol."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from scipy.stats import beta

_REPORT = Path(__file__).parents[2] / "calibration/reports/percent_new_effect.json.gz"
_K = (30, 100, 300, 1000)
_CLASSES = ("percent", "cuped_percent", "cuped_difference")
_ASSUMED = {"combine": {"normal"}, "track_record": {"normal", "model"}}


def _bound(sets: int, covered: int) -> float:
    return float(beta.ppf(0.001, covered, sets - covered + 1))


@pytest.mark.slow
def test_new_effect_ranges_meet_the_rule():
    # calibration/protocols/percent_new_effect.md.
    report = json.loads(gzip.decompress(_REPORT.read_bytes()))
    cells = report["cells"]
    designs = {"percent": 120 - len(report["not_drawn"]) + 6}
    designs |= dict.fromkeys(_CLASSES[1:], 16)
    combine = {"percent": 10, "cuped_percent": 64, "cuped_difference": 64}
    for name, laws in _ASSUMED.items():
        for cls in _CLASSES:
            counts = []
            for k in _K:
                mine = [
                    c
                    for c in cells
                    if (c["range"], c["class"], c["k"]) == (name, cls, k) and c["law"] in laws
                ]
                n, covered = sum(c["sets"] for c in mine), sum(c["covered"] for c in mine)
                expected = 3 * designs[cls] * combine[cls] if name == "combine" else 320
                assert n == expected, (name, cls, k)
                counts.append((n, covered))
            if name == "combine":
                assert all(_bound(n, covered) > 0.93 for n, covered in counts), (cls, counts)
            else:
                sets, covered = map(sum, zip(*counts, strict=True))
                assert _bound(sets, covered) > 0.92, (cls, counts)
                assert all(covered > 287 for _, covered in counts), (cls, counts)
