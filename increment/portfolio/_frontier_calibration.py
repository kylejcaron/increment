"""Read the bundled disposition of the independent frontier campaign."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING

import numpy as np

from increment.estimation.pareto import PARETO_DRAWS, PARETO_METHOD, PARETO_SEED
from increment.estimation.pareto_nd import PARETO_ND_METHOD

if TYPE_CHECKING:
    from numpy.typing import NDArray

_ND_PROFILE = "three_objectives_balanced_1000_no_bound"
_ND_ANCHORS = (
    ("independent", (0.0, 0.0, 0.0)),
    ("positive", (0.8, 0.8, 0.8)),
    ("mixed", (-0.6, 0.0, 0.3)),
)
_ND_RUNTIME_SOURCES = (
    "estimation/pareto.py",
    "estimation/pareto_nd.py",
    "estimation/portfolio_joint.py",
    "estimation/portfolio_joint_nd.py",
    "portfolio/_frontier_calibration.py",
    "portfolio/frontier.py",
)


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


def _matches_nd_covariance(covariance: NDArray[np.float64]) -> bool:
    variance = covariance.diagonal()
    if not np.all(variance > 0):
        return False
    scale = np.sqrt(variance)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        correlation = (covariance / scale[:, None]) / scale[None, :]
    if not np.all(np.abs(correlation) <= 1 + 1e-12):
        return False
    correlation = (correlation + correlation.T) * 0.5
    np.fill_diagonal(correlation, 1.0)
    if np.linalg.eigvalsh(correlation)[0] < 0.10:
        return False
    # Each permutation of the three edges is a permutation of the three axes.
    edges = sorted((correlation[0, 1], correlation[0, 2], correlation[1, 2]))
    return any(
        all(abs(edge - target) <= 0.10 for edge, target in zip(edges, anchor, strict=True))
        for _, anchor in _ND_ANCHORS
    )


@dataclass(frozen=True, slots=True)
class _CalibrationND:
    receipt_sha256: str
    qualified: bool


def _nd_runtime() -> dict[str, object]:
    package = files("increment")
    return {
        "method": PARETO_ND_METHOD,
        "draws": PARETO_DRAWS,
        "seed": PARETO_SEED,
        "profile": _ND_PROFILE,
        "sources": {
            path: hashlib.sha256(package.joinpath(*path.split("/")).read_bytes()).hexdigest()
            for path in _ND_RUNTIME_SOURCES
        },
    }


def _receipt_digest(record: dict[str, object]) -> str:
    content = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


@cache
def _calibration_nd() -> _CalibrationND | None:
    path = files("increment.portfolio").joinpath("_frontier_calibration_nd.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {
            "version",
            "runtime",
            "pilot_sha256",
            "validation_sha256",
            "qualified",
            "receipt_sha256",
        }:
            return None
        receipt = payload.pop("receipt_sha256")
        pilot, validation = payload["pilot_sha256"], payload["validation_sha256"]
        if (
            type(payload["version"]) is not int
            or payload["version"] != 1
            or type(payload["qualified"]) is not bool
            or not isinstance(pilot, str)
            or not isinstance(validation, str)
            or re.fullmatch(r"[a-f0-9]{64}", pilot) is None
            or re.fullmatch(r"[a-f0-9]{64}", validation) is None
            or pilot == validation
            or receipt != _receipt_digest(payload)
            or payload["runtime"] != _nd_runtime()
        ):
            return None
    except (OSError, ValueError):
        return None
    return _CalibrationND("sha256:" + receipt, payload["qualified"])
