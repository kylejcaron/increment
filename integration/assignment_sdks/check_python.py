"""Run the protocol's vectors against an installed wheel, outside the checkout."""

import inspect
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import increment as incr

# A refusal of the protocol, by the code and the field of Python's. A faulty configuration
# names the place of the fault, which is not part of the protocol.
ARGUMENTS = {
    "target": "allocation.invalid_target",
    "holdout": "allocation.invalid_target",
    "experiment": "allocation.invalid_target",
    "unit": "allocation.invalid_unit",
    "request": "allocation.invalid_request",
    "lists": "allocation.invalid_request",
}


def protocol_code(refused: incr.IncrementError) -> str | None:
    """The protocol's code for what Python raised."""
    if refused.code == "invalid_definition":
        return "allocation.invalid_config"
    return ARGUMENTS.get(refused.field) if refused.code == "invalid_option" else None


def main() -> None:
    """Compare each record, or the kind of refusal."""
    module = Path(inspect.getfile(incr.assignment)).resolve()
    assert module.is_relative_to(Path(sys.prefix).resolve()), module
    vectors = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for case in vectors["cases"]:
        try:
            if case["op"] == "interleave":
                record = incr.assignment.interleave(
                    case["target"], case["unit_id"], case["request"], case["lists"]
                ).rows()
            else:
                compiled = incr.assignment.compile(vectors["configs"][case["config"]])
                match case["op"]:
                    case "decide":
                        record = compiled.assign(case["target"], case["unit_id"]).to_dict()
                    case "membership":
                        record = compiled.holdout(case["target"], case["unit_id"]).to_dict()
                    case other:
                        raise AssertionError(
                            f"Unexpected successful operation {other!r}: {case['id']}"
                        )
        except incr.IncrementError as refused:
            assert "error" in case, (case["id"], refused)
            code = protocol_code(refused)
            assert code == case["error"], (case["id"], code, refused)
        else:
            assert "expected" in case, (case["id"], case["error"], record)
            actual = json.dumps(record, sort_keys=True)
            expected = json.dumps(case["expected"], sort_keys=True)
            assert actual == expected, (case["id"], actual, expected)
    print(
        f"increment {version('increment')}, Python {platform.python_version()}: "
        f"{len(vectors['cases'])} cases"
    )


if __name__ == "__main__":
    main()
