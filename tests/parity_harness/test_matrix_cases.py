"""Golden outputs of the three-arm switchback request builders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tests.parity_harness.matrix_cases import (
    _three_arm_calendar_declaration,
    _three_arm_declaration,
    _three_arm_rows,
)

_THREE_ARM_CYCLES = 56

_GOLDEN = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "three_arm_builders_golden.json").read_text(
        encoding="utf-8"
    )
)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def test_three_arm_builders_golden_json():
    for schedule in ("A1", "A2"):
        for unit in ("unit_cycle", "shared_block"):
            key = f"{schedule}/{unit}/{_THREE_ARM_CYCLES}"
            declaration = json.loads(
                _canonical(_three_arm_declaration(schedule, unit, _THREE_ARM_CYCLES))
            )
            assert declaration == _GOLDEN["declarations"][key]
            rows = _three_arm_rows(schedule, unit, _THREE_ARM_CYCLES)
            assert len(rows) == _GOLDEN["rows"][key]["count"]
            digest = hashlib.sha256(_canonical(rows).encode()).hexdigest()
            assert digest == _GOLDEN["rows"][key]["sha256"]
    calendar = json.loads(_canonical(_three_arm_calendar_declaration(_THREE_ARM_CYCLES)))
    assert calendar == _GOLDEN["declarations"][f"calendar/{_THREE_ARM_CYCLES}"]
