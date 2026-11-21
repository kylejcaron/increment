"""Read the bundled disposition of the independent frontier campaign."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from increment.estimation.pareto import PARETO_DRAWS, PARETO_METHOD, PARETO_SEED


@dataclass(frozen=True, slots=True)
class _Calibration:
    receipt_sha256: str
    qualified: frozenset[tuple[int, int, float | None, int]]


@cache
def _calibration() -> _Calibration | None:
    path = files("increment.portfolio").joinpath("_frontier_calibration.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (payload["method"], payload["draws"], payload["seed"]) != (
        PARETO_METHOD,
        PARETO_DRAWS,
        PARETO_SEED,
    ):
        return None
    return _Calibration(
        payload["receipt_sha256"],
        frozenset(tuple(profile) for profile in payload["qualified"]),
    )
