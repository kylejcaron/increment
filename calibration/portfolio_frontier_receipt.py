"""Check retained frontier campaign results and publish their compact disposition."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from math import isclose
from pathlib import Path
from typing import Any

from calibration.portfolio_frontier import _PROFILES, _digest, _implementation, band


def _payload(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    digest = value.pop("sha256")
    if _digest(value) != digest:
        raise ValueError(f"Campaign digest mismatch: {path}")
    return {**value, "sha256": digest}


def _same_value(left: object, right: object) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        return isclose(left, right, rel_tol=1e-12, abs_tol=1e-15)
    return left == right


def _check_event(
    event: dict[str, Any],
    spec: dict[str, Any] | None,
    expected: float | None,
    trials: int,
    family: int,
) -> bool:
    if spec is None:
        mismatches = event["mismatches"]
        if event["expected"] != expected or not 0 <= mismatches <= trials:
            raise ValueError("Invalid deterministic event receipt")
        return mismatches == 0
    bins = event["bins"]
    if len(bins) != len(spec["boundaries"]) + 1 or sum(item["count"] for item in bins) != trials:
        raise ValueError("Bin receipts do not cover the frozen trial budget")
    accepted = []
    for item in bins:
        count = item["count"]
        mean = item["residual"]
        if count < 0 or (count > 0 and (mean is None or not -1 <= mean <= 1)):
            raise ValueError("Invalid calibration bin size or residual")
        scored = band(0.0 if mean is None else mean * count, count, family)
        if item.keys() != scored.keys() or any(
            not _same_value(value, scored[key]) for key, value in item.items()
        ):
            raise ValueError("Recorded bin does not agree with the frozen equivalence rule")
        accepted.append(scored["qualified"])
    return all(accepted)


def pack(frozen_path: Path, receipt_path: Path) -> dict[str, object]:
    frozen, receipt = _payload(frozen_path), _payload(receipt_path)
    if (
        receipt["freeze_sha256"] != frozen["sha256"]
        or receipt["implementation"] != frozen["implementation"]
        or receipt["implementation"] != _implementation()
        or receipt["family"] != frozen["family"]
    ):
        raise ValueError("Campaign receipt does not bind the frozen implementation and family")
    by_profile = defaultdict(list)
    for profile, plan, result in zip(_PROFILES, frozen["plans"], receipt["profiles"], strict=True):
        if (
            result["profile"] != plan["profile"]
            or result["profile"] != asdict(profile)
            or result["trials"] != plan["trials"]
        ):
            raise ValueError("Experiment profile or trial budget changed after the pilot")
        approved = []
        for outcome, spec, expected in zip(
            result["events"], plan["bins"], profile.deterministic, strict=True
        ):
            qualified = _check_event(outcome, spec, expected, result["trials"], frozen["family"])
            if outcome["qualified"] != qualified:
                raise ValueError("Event disposition does not agree with the frozen rule")
            approved.append(qualified)
        if all(approved) != result["qualified"]:
            raise ValueError("Experiment disposition does not agree with its event results")
        key = profile.minimum, profile.ratio, profile.margin, profile.alternatives
        by_profile[key].append(all(approved))
    return {
        "receipt_sha256": "sha256:" + receipt["sha256"],
        "method": receipt["implementation"]["method"],
        "seed": receipt["implementation"]["seed"],
        "draws": receipt["implementation"]["draws"],
        "qualified": [
            key for key, approved in by_profile.items() if len(approved) == 3 and all(approved)
        ],
    }


def main() -> None:
    """Write a compact receipt or verify that the bundled one is current."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("validated", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    encoded = json.dumps(pack(options.frozen, options.validated), indent=2, sort_keys=True) + "\n"
    if options.check:
        if options.output.read_text(encoding="utf-8") != encoded:
            raise SystemExit("Bundled qualification does not match the validated campaign")
    else:
        with options.output.open("x", encoding="utf-8") as file:
            file.write(encoded)


if __name__ == "__main__":
    main()
