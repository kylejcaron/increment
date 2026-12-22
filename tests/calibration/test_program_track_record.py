"""The committed track-record campaign passes every gate check its protocol sets."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from scipy.stats import beta

_REPORT = Path(__file__).parents[2] / "calibration/reports/program_track_record.json.gz"
# calibration/protocols/program_track_record.md: each part spends its error rate equally
# across its checks; a gate check passes when its one-sided Clopper-Pearson lower bound
# at tail alpha / N is above .94.
_ALPHA = {"average": 0.02, "model": 0.03}
_CHECKS = {"average": 1000, "model": 12}
_REPS = {"average": 200_000, "model": 16_000}
_GATE = 0.94


def _lower_bound(covered: int, reps: int, tail: float) -> float:
    return 0.0 if covered == 0 else float(beta.ppf(tail, covered, reps - covered + 1))


@pytest.mark.slow
def test_every_gate_check_passes_in_the_committed_report():
    report = json.loads(gzip.decompress(_REPORT.read_bytes()))
    checks = report["checks"]
    assert {part: sum(c["part"] == part for c in checks) for part in _CHECKS} == _CHECKS
    assert {(c["part"], c["reps"]) for c in checks} == set(_REPS.items())
    failing = [
        {key: c.get(key) for key in ("part", "class", "family", "allocation", "smaller_arm", "k")}
        for c in checks
        if c["kind"] == "gate"
        and _lower_bound(c["covered"], c["reps"], _ALPHA[c["part"]] / _CHECKS[c["part"]]) <= _GATE
    ]
    assert not failing
