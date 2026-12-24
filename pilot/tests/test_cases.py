"""Every portable case in cases/*.json, through the implementation named by IMPL."""

import json
from pathlib import Path

import pytest

from . import adapters

CASES = [
    pytest.param(document["family"], document["tolerance"], case, id=f"{path.stem}/{case['id']}")
    for path in sorted(Path(__file__).parents[1].glob("cases/*.json"))
    for document in [json.loads(path.read_text())]
    for case in document["cases"]
]


@pytest.mark.parametrize("family, tolerance, case", CASES)
def test_case(family, tolerance, case):
    if family == "planning":
        expected, actual = (
            {"plan": case["expected"]},
            {"plan": adapters.run_planning(case["input"])},
        )
    else:
        expected, actual = case["expected"], adapters.run_runtime(case["input"])
    failures = []
    for row, fields in expected.items():
        for field, want in fields.items():
            got, note = actual[row][field], actual[row].get("reason")
            if field == "reason":
                ok = adapters.IMPL != "new" or got == want
            elif want is None or got is None:
                ok = got is want
            else:
                want, limit = float(want), tolerance.get(field, tolerance)
                ok = got == pytest.approx(want, rel=limit.get("rel", 0), abs=limit.get("abs", 0))
                note = f"relative difference {abs(got - want) / abs(want or 1):.2g}"
            if not ok:
                failures.append(f"{row}.{field}: got {got!r}, want {want!r} ({note})")
    assert not failures, "\n".join(failures)
