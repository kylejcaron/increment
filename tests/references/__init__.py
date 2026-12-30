"""Numbers that another tool computed, written by the generators in `validation/references/`."""

import json
from pathlib import Path

import pytest


def cases(name: str) -> list:
    """The cases of one file, for `parametrize`."""
    text = (Path(__file__).parent / f"{name}.json").read_text("utf-8")
    return [pytest.param(case, id=case["name"]) for case in json.loads(text)["cases"]]
