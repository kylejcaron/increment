"""Validate three-objective Pareto forecasts against independent Gaussian experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from math import asin, ceil, erf, log, pi, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from calibration import portfolio_frontier as v1
from calibration.portfolio_frontier_receipt import _check_event
from increment.estimation.pareto_nd import pareto_probabilities_nd
from increment.estimation.portfolio_joint_nd import _PairedArmND, joint_contrasts_nd
from increment.portfolio._frontier_calibration import (
    _ND_ANCHORS,
    _nd_runtime,
    _receipt_digest,
)
from increment.portfolio.frontier import _forecast_inputs_nd

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    _Array = NDArray[np.float64]
    _Prediction = tuple[tuple[float, ...], tuple[bool, ...]]

_ROOT = Path(__file__).resolve().parents[1]
_PILOT_SEED = 2026112201
_VALIDATION_SEED = 2026112202
_SIZES = (1000, 1000)
_ARMS = ("control", "alternative")
_COLUMNS = (2, 0, 1)
_SIGNS = (-1.0, 1.0, 1.0)
_DETERMINISTIC = (1.0, 1.0, None, None)
_UPPER = np.triu_indices(3)


def _basis() -> _Array:
    # A row vector in reporting order is multiplied by this matrix to get capture order.
    basis = np.zeros((3, 3))
    basis[np.arange(3), _COLUMNS] = _SIGNS
    return basis


def _correlation(edges: tuple[float, float, float]) -> _Array:
    xy, xz, yz = edges
    return np.array(((1.0, xy, xz), (xy, 1.0, yz), (xz, yz, 1.0)))


def _admitted(points: _Array, covariance: _Array) -> tuple[_Array, _Array] | None:
    return _forecast_inputs_nd(
        points,
        covariance,
        columns=_COLUMNS,
        signs=_SIGNS,
        observed=_SIZES,
        planned=_SIZES,
        approximately_normal=True,
        has_guardrail=False,
    )


def _truth(effect: _Array) -> tuple[bool, ...]:
    # Continuous Gaussian truth has no ties with positive probability.
    return True, True, not bool(np.all(effect > 0)), not bool(np.all(effect < 0))


def _predictions(index: int, rng: np.random.Generator, trials: int) -> Iterator[_Prediction | None]:
    basis = _basis()
    oriented = _correlation(_ND_ANCHORS[index][1])
    root = np.linalg.cholesky(basis.T @ oriented @ basis)
    typical_se = sqrt(sum(1 / n for n in _SIZES))
    truth = rng.normal(scale=10 * typical_se, size=(trials, 3))
    means = rng.standard_normal((trials, 2, 3)) @ root.T
    means[:, 1, :] /= sqrt(_SIZES[1])
    means[:, 0, :] /= sqrt(_SIZES[0])
    means[:, 1, :] += truth @ basis

    # For Gaussian units, the sample mean is independent of the Bartlett scatter.
    bartlett = np.zeros((trials, 2, 3, 3))
    for arm, n in enumerate(_SIZES):
        for i in range(3):
            bartlett[:, arm, i, i] = np.sqrt(rng.chisquare(n - 1 - i, size=trials))
            for j in range(i):
                bartlett[:, arm, i, j] = rng.standard_normal(trials)
    factor = root @ bartlett
    scatters = (factor @ factor.swapaxes(-1, -2))[..., _UPPER[0], _UPPER[1]]
    for effect, sample, scatter in zip(truth, means, scatters, strict=True):
        arms = {
            arm: _PairedArmND(n, (0.0, 0.0, 0.0), tuple(map(float, mean)), tuple(map(float, s)))
            for arm, n, mean, s in zip(_ARMS, _SIZES, sample, scatter, strict=True)
        }
        points, covariance = joint_contrasts_nd(arms, control=_ARMS[0], alternatives=_ARMS[1:])
        admitted = _admitted(points, covariance)
        if admitted is None:
            yield None
        else:
            forecast = pareto_probabilities_nd(*admitted, guardrail=None)
            yield (*forecast.feasible, *forecast.feasible_and_nondominated), _truth(effect)


def witness() -> None:
    """Compare forecasts with analytic orthant and guardrail probabilities."""
    basis = _basis()
    mean = np.zeros((1, 3))
    scale = np.array((2.0, 0.5, 4.0))
    for name, edges in _ND_ANCHORS:
        permuted = edges[2], edges[0], edges[1]
        covariance = _correlation(permuted) * np.outer(scale, scale)
        admitted = _admitted(mean, basis.T @ covariance @ basis)
        if admitted is None:
            raise ValueError(f"The {name} population anchor was not admitted")
        forecast = pareto_probabilities_nd(*admitted, guardrail=None)
        orthant = 1 / 8 + sum(map(asin, edges)) / (4 * pi)
        np.testing.assert_equal(forecast.feasible, (1.0, 1.0))
        np.testing.assert_allclose(
            forecast.feasible_and_nondominated, (1 - orthant,) * 2, rtol=0, atol=0.006
        )
    translated = _admitted(np.array(((70.0, 80.0, -90.0),)), np.eye(3))
    if translated is None:
        raise ValueError("The independent covariance was not admitted")
    forecast = pareto_probabilities_nd(*translated, guardrail=None)
    np.testing.assert_equal(forecast.feasible_and_nondominated, (0.0, 1.0))
    outside = (
        np.diag((1.0, 0.0, 1.0)),
        _correlation((0.11, 0.0, 0.0)),
        _correlation((0.89, 0.89, 0.72)),
    )
    for covariance in outside:
        if _admitted(mean, basis.T @ covariance @ basis) is not None:
            raise ValueError("An out-of-profile covariance was admitted")

    # The fourth axis is independent and its floor is one half of a standard deviation below zero.
    guarded = pareto_probabilities_nd(np.zeros((1, 4)), np.eye(4), guardrail=(3, -0.5))
    feasible = (1 + erf(0.5 / sqrt(2))) / 2
    visible = feasible - (feasible - 0.5) / 8
    np.testing.assert_allclose(guarded.feasible, (1.0, feasible), rtol=0, atol=0.006)
    np.testing.assert_allclose(
        guarded.feasible_and_nondominated, (15 / 16, visible), rtol=0, atol=0.006
    )


def _implementation() -> dict[str, object]:
    paths = (
        "calibration/portfolio_frontier.py",
        "calibration/portfolio_frontier_receipt.py",
        "calibration/portfolio_frontier_nd.py",
        "calibration/protocols/portfolio_frontier_nd.md",
    )
    return {
        "runtime": _nd_runtime(),
        "sources": {
            path: hashlib.sha256((_ROOT / path).read_bytes()).hexdigest() for path in paths
        },
    }


def _seal(record: dict[str, Any]) -> dict[str, Any]:
    return {**record, "sha256": _receipt_digest(record)}


def _check_digest(record: dict[str, Any]) -> None:
    if _receipt_digest(
        {key: value for key, value in record.items() if key != "sha256"}
    ) != record.get("sha256"):
        raise ValueError("The campaign record has changed")


def _pilot(index: int) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence([_PILOT_SEED, index]))
    admitted = [pair for pair in _predictions(index, rng, v1._PILOT_COUNT) if pair is not None]
    if not admitted:
        raise ValueError("No pilot experiments matched the covariance profile")
    predicted, truth = (np.asarray(rows).T for rows in zip(*admitted, strict=True))
    bins = []
    for expected, probability, event in zip(_DETERMINISTIC, predicted, truth, strict=True):
        if expected is not None:
            if np.any((probability != expected) | (event != expected)):
                raise ValueError("The pilot forecast disagrees with a deterministic event")
            bins.append(None)
        else:
            cuts = np.quantile(probability, (0.2, 0.4, 0.6, 0.8), method="inverted_cdf")
            boundaries = sorted({float(cut) for cut in cuts if cut < 1.0})
            indices = np.searchsorted(boundaries, probability, side="left")
            counts = np.bincount(indices, minlength=len(boundaries) + 1)
            bins.append({"boundaries": boundaries, "pilot_counts": counts.tolist()})
    return {"anchor": _ND_ANCHORS[index][0], "matched": len(admitted), "bins": bins}


def _budget(plan: dict[str, Any], family: int) -> int:
    target_count = ceil(2 * log(2 * family / v1._ALPHA) / v1._TARGET_RADIUS**2)
    least = min(
        count for spec in plan["bins"] if spec is not None for count in spec["pilot_counts"]
    )
    if least == 0:
        return v1._VALIDATION_CAP
    # The denominator is per attempt, not per match; nonmatches are never scored.
    return min(v1._VALIDATION_CAP, ceil(target_count * v1._PILOT_COUNT / (0.9 * least)))


def _family(plans: list[dict[str, Any]]) -> int:
    return sum(
        len(spec["pilot_counts"]) for plan in plans for spec in plan["bins"] if spec is not None
    )


def freeze(jobs: int) -> dict[str, Any]:
    """Set bins and budgets before drawing any validation experiments."""
    witness()
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        plans = list(executor.map(_pilot, range(len(_ND_ANCHORS))))
    family = _family(plans)
    for plan in plans:
        plan["trials"] = _budget(plan, family)
    return _seal(
        {
            "implementation": _implementation(),
            "pilot_seed": _PILOT_SEED,
            "pilot_count": v1._PILOT_COUNT,
            "validation_seed": _VALIDATION_SEED,
            "family": family,
            "alpha": v1._ALPHA,
            "equivalence_margin": v1._TARGET,
            "plans": plans,
        }
    )


def _check_frozen(frozen: dict[str, Any]) -> None:
    _check_digest(frozen)
    if (
        frozen["implementation"] != _implementation()
        or frozen["pilot_seed"] != _PILOT_SEED
        or frozen["pilot_count"] != v1._PILOT_COUNT
        or frozen["validation_seed"] != _VALIDATION_SEED
        or frozen["alpha"] != v1._ALPHA
        or frozen["equivalence_margin"] != v1._TARGET
        or frozen["family"] != _family(frozen["plans"])
        or [plan["anchor"] for plan in frozen["plans"]] != [name for name, _ in _ND_ANCHORS]
    ):
        raise ValueError("The frozen design or its implementation changed")
    for plan in frozen["plans"]:
        matched = plan["matched"]
        if not 0 < matched <= v1._PILOT_COUNT or plan["trials"] != _budget(plan, frozen["family"]):
            raise ValueError("Invalid frozen sample size")
        for expected, spec in zip(_DETERMINISTIC, plan["bins"], strict=True):
            if expected is not None and spec is None:
                continue
            if expected is not None or spec is None:
                raise ValueError("Invalid frozen event")
            cuts, counts = spec["boundaries"], spec["pilot_counts"]
            if (
                cuts != sorted(set(cuts))
                or any(not 0 <= cut < 1 for cut in cuts)
                or len(counts) != len(cuts) + 1
                or any(count < 0 for count in counts)
                or sum(counts) != matched
            ):
                raise ValueError("Invalid frozen bins")


def _validate(job: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    index, plan, family = job
    rng = np.random.default_rng(np.random.SeedSequence([_VALIDATION_SEED, index]))
    matched = 0
    mismatches = [0, 0]
    specs = plan["bins"][2:]
    counts = [np.zeros(len(spec["pilot_counts"]), dtype=np.int64) for spec in specs]
    sums = [np.zeros(len(count)) for count in counts]
    for start in range(0, plan["trials"], v1._BATCH):
        size = min(v1._BATCH, plan["trials"] - start)
        pairs = [pair for pair in _predictions(index, rng, size) if pair is not None]
        if not pairs:
            continue
        matched += len(pairs)
        predicted, truth = (np.asarray(rows).T for rows in zip(*pairs, strict=True))
        for i in range(2):
            mismatches[i] += int(np.count_nonzero((predicted[i] != 1) | (truth[i] != 1)))
        for spec, count, total, p, observed in zip(
            specs, counts, sums, predicted[2:], truth[2:], strict=True
        ):
            bins = np.searchsorted(spec["boundaries"], p, side="left")
            count += np.bincount(bins, minlength=len(count))
            total += np.bincount(bins, weights=observed - p, minlength=len(total))
    events: list[dict[str, Any]] = [
        {"expected": 1.0, "mismatches": n, "qualified": n == 0} for n in mismatches
    ]
    for count, total in zip(counts, sums, strict=True):
        bins = [
            v1.band(float(value), int(n), family) for value, n in zip(total, count, strict=True)
        ]
        events.append({"bins": bins, "qualified": all(item["qualified"] for item in bins)})
    return {
        "anchor": plan["anchor"],
        "trials": plan["trials"],
        "matched": matched,
        "events": events,
    }


def validate(frozen: dict[str, Any], jobs: int) -> dict[str, Any]:
    """Score fresh experiments under the frozen design."""
    _check_frozen(frozen)
    work = [(index, plan, frozen["family"]) for index, plan in enumerate(frozen["plans"])]
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        results = list(executor.map(_validate, work))
    return _seal(
        {
            "pilot_sha256": frozen["sha256"],
            "implementation": frozen["implementation"],
            "validation_seed": _VALIDATION_SEED,
            "family": frozen["family"],
            "results": results,
        }
    )


def pack(frozen: dict[str, Any], validation: dict[str, Any]) -> dict[str, object]:
    """Build the small runtime record from both complete campaign records."""
    _check_frozen(frozen)
    _check_digest(validation)
    if (
        validation["pilot_sha256"] != frozen["sha256"]
        or validation["implementation"] != frozen["implementation"]
        or validation["validation_seed"] != _VALIDATION_SEED
        or validation["family"] != frozen["family"]
    ):
        raise ValueError("The validation does not bind the frozen campaign")
    approved = []
    for plan, result in zip(frozen["plans"], validation["results"], strict=True):
        if (
            result["anchor"] != plan["anchor"]
            or result["trials"] != plan["trials"]
            or not 0 <= result["matched"] <= result["trials"]
        ):
            raise ValueError("Validation changed a frozen anchor or trial budget")
        for event, spec, expected in zip(
            result["events"], plan["bins"], _DETERMINISTIC, strict=True
        ):
            accepted = _check_event(event, spec, expected, result["matched"], frozen["family"])
            if event["qualified"] != accepted:
                raise ValueError("The validation disposition disagrees with the scores")
            approved.append(accepted)
    record = {
        "version": 1,
        "runtime": frozen["implementation"]["runtime"],
        "pilot_sha256": frozen["sha256"],
        "validation_sha256": validation["sha256"],
        "qualified": all(approved),
    }
    return {**record, "receipt_sha256": _receipt_digest(record)}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Run the arithmetic witness, freeze, validate, or pack the campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("witness")
    for phase in ("freeze", "validate"):
        step = commands.add_parser(phase)
        step.add_argument("--jobs", type=int, default=3)
        step.add_argument("--output", type=Path, required=True)
        if phase == "validate":
            step.add_argument("--frozen", type=Path, required=True)
    receipt = commands.add_parser("pack")
    receipt.add_argument("--frozen", type=Path, required=True)
    receipt.add_argument("--validation", type=Path, required=True)
    receipt.add_argument("--output", type=Path, required=True)
    receipt.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.command == "witness":
        witness()
    elif args.command == "freeze":
        v1._write(args.output, freeze(args.jobs))
    elif args.command == "validate":
        v1._write(args.output, validate(_read(args.frozen), args.jobs))
    else:
        compact = pack(_read(args.frozen), _read(args.validation))
        if not args.check:
            v1._write(args.output, compact)
        elif compact != _read(args.output):
            parser.error("The bundled receipt differs from the retained campaign records")


if __name__ == "__main__":
    main()
