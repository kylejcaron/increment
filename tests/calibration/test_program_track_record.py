"""The committed track-record reports fail only the checks accepted by name below."""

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
# Accepted: coverage .9416 for ten experiments of very skewed, mostly zero outcomes, 1:9.
_ACCEPTED = [
    {
        "part": "average",
        "class": "plain",
        "family": "zero_inflated_cv3",
        "allocation": "1:9",
        "smaller_arm": 2000,
        "k": 10,
    }
]
_CHECK = _REPORT.with_name("program_track_record_check.json")
# Accepted: coverage .9193 and .9216, where unadjusted ranges are about 1.7 times as wide.
_ACCEPTED_UNEQUAL = {
    ("lognormal_cv3", 0.9, "1:9", 1000, 300),
    ("lognormal_cv3", 0.9, "1:9", 1000, 1000),
}


def _lower_bound(covered: int, reps: int, tail: float) -> float:
    return 0.0 if covered == 0 else float(beta.ppf(tail, covered, reps - covered + 1))


@pytest.mark.slow
def test_only_the_accepted_gate_check_fails_in_the_committed_report():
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
    assert failing == _ACCEPTED


@pytest.mark.slow
def test_only_the_accepted_unequal_cuped_checks_fail_in_the_short_report():
    report = json.loads(_CHECK.read_text())
    pools = report["pools"]
    assert len(pools) == 128
    failing = {
        (c["family"], c["correlation"], c["allocation"], c["smaller_arm"], c["k"])
        for c in pools
        if _lower_bound(c["covered"], c["reps"], 0.01 / 128)
        <= (0.92 if c["part"] == "unequal_cuped" else 0.935)
    }
    assert failing == _ACCEPTED_UNEQUAL
    for k in (30, 500):
        cells = [c for c in report["monitored"]["cells"] if c["k"] == k]
        covered, reps = sum(c["covered"] for c in cells), sum(c["reps"] for c in cells)
        assert (len(cells), reps) == (8, 800)
        assert _lower_bound(covered, reps, 0.025) > 0.90
        assert min(c["covered"] for c in cells) >= 83
