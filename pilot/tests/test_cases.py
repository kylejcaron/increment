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


def leaves(tree, path=()):
    """Every (path, value) below a nested mapping."""
    if not isinstance(tree, dict):
        yield path, tree
        return
    for key, value in tree.items():
        yield from leaves(value, (*path, key))


@pytest.mark.parametrize("family, tolerance, case", CASES)
def test_case(family, tolerance, case):
    expected = case["expected"]
    if family == "planning":
        expected, actual = {"plan": expected}, {"plan": adapters.run_planning(case["input"])}
    elif family == "warehouse":
        actual = adapters.run_warehouse(case["input"])
    else:
        actual = adapters.run_runtime(case["input"])
    skipped = actual.pop("not_comparable", ())
    assert adapters.IMPL != "new" or not skipped
    wanted = {path: want for path, want in leaves(expected) if path[0] not in skipped}
    found = dict(leaves(actual))
    failures = [
        f"{'.'.join(path)}: unexpected {got!r}"
        for path, got in found.items()
        if family == "warehouse" and path[0] in expected and path[0] not in skipped
        if path not in wanted
    ]
    for path, want in wanted.items():
        field, note = path[-1], found.get((*path[:-1], "reason"), actual.get("refusal"))
        got = found.get(path, "missing")
        if field == "reason" or path[0] == "refusal":
            ok = got == want or (adapters.IMPL != "new" and got != "missing")
        elif want is None or got is None or isinstance(want, str) and want.strip("-") != "inf":
            ok = got == want
        else:
            want, limit = float(want), tolerance.get(field, tolerance)
            ok = got == pytest.approx(want, rel=limit.get("rel", 0), abs=limit.get("abs", 0))
            if isinstance(got, (int, float)):
                note = f"relative difference {abs(got - want) / abs(want or 1):.2g}"
        if not ok:
            failures.append(f"{'.'.join(path)}: got {got!r}, want {want!r} ({note})")
    assert not failures, "\n".join(failures)
