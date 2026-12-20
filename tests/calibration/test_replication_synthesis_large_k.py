"""Combined intervals keep the study-count limit the committed large-K campaign supports."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Literal

import pytest
from scipy.stats import beta

_REPORT = Path(__file__).parents[2] / "calibration/reports/replication_synthesis_large_k.json.gz"
# calibration/protocols/replication_synthesis_large_k.md: a check passes when its one-sided
# Clopper-Pearson lower bound at tail .05 / N is above .94. A class passing everywhere is
# measured to the grid's largest K and kept past it; one failing at K <= 30 is withdrawn;
# otherwise it is limited to the largest K below its first failure.
_GATE = 0.94
_WITHDRAW_AT_OR_BELOW = 30
_Class = Literal["exchangeable", "prediction"]
_CLASSES: tuple[_Class, ...] = ("exchangeable", "prediction")


def _passes(check: dict, tail: float) -> bool:
    covered, reps = check["covered"], check["reps"]
    lower = 0.0 if covered == 0 else float(beta.ppf(tail, covered, reps - covered + 1))
    return lower > _GATE


def _protocol_limits(checks: list[dict]) -> dict[_Class, tuple[int, str] | None]:
    """Each class's (measured K, what a larger set gets), or ``None`` when withdrawn."""
    tail = 0.05 / len(checks)
    grid = sorted({check["k"] for check in checks})
    limits: dict[_Class, tuple[int, str] | None] = {}
    for name in _CLASSES:
        failing = [c["k"] for c in checks if c["class"] == name and not _passes(c, tail)]
        if not failing:
            limits[name] = (grid[-1], "caution")
        elif min(failing) <= _WITHDRAW_AT_OR_BELOW:
            limits[name] = None
        else:
            limits[name] = (max(k for k in grid if k < min(failing)), "refuse")
    return limits


@pytest.mark.slow
def test_study_count_limit_is_the_protocol_rule_applied_to_the_committed_report():
    from increment.synthesis import _study_count_limit
    from tests.test_replication_evidence import _roster
    from tests.test_synthesis import _revenue_record

    report = json.loads(gzip.decompress(_REPORT.read_bytes()))
    checks = report["checks"]
    assert len(checks) == report["primary_checks"]
    assert {check["reps"] for check in checks} == {20_000}
    limits = _protocol_limits(checks)

    unadjusted = (_revenue_record("a", method=None), _revenue_record("b", method=None))
    cuped = (_revenue_record("c"), unadjusted[1])
    for records, adjusted in ((unadjusted, False), (cuped, True)):
        roster = _roster(*(record.member for record in records)).model_copy(
            update={"model": "exchangeable"}
        )
        for name, expected in limits.items():
            # A CUPED estimate keeps the range its own campaign measured.
            want = (30, "refuse") if adjusted else expected
            assert _study_count_limit(roster, records, name) == want, (name, adjusted)
