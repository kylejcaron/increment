"""The script that holds the Python wheel to the assignment vectors in CI."""

import json
import runpy
import sys
from pathlib import Path

import pytest

import increment as incr

pytestmark = [pytest.mark.integration, pytest.mark.tooling]
ROOT = Path(__file__).parents[1]


def test_a_valid_case_that_is_refused_fails_the_check(tmp_path, monkeypatch):
    """Also when the protocol has no code for that refusal."""
    vectors = json.loads((ROOT / "docs/reference/assignment-v1-vectors.json").read_text("utf-8"))
    vectors["cases"] = [case for case in vectors["cases"] if case.get("op") == "decide"][:1]
    (tmp_path / "vectors.json").write_text(json.dumps(vectors))

    def refuse(config: object) -> None:
        raise incr.Unsupported(code="unsupported", field="config", value=config, reason="")

    monkeypatch.setattr(incr.assignment, "compile", refuse)
    monkeypatch.setattr(sys, "prefix", str(ROOT))  # the package of the checkout is under test here
    monkeypatch.setattr(sys, "argv", ["check_python.py", str(tmp_path / "vectors.json")])
    with pytest.raises(AssertionError, match=vectors["cases"][0]["id"]):
        runpy.run_path(
            str(ROOT / "integration/assignment_sdks/check_python.py"), run_name="__main__"
        )
