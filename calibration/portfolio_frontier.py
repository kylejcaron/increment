"""Freeze and score joint Pareto forecasts against independent Gaussian experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil, log, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from increment.estimation.pareto import (
    PARETO_DRAWS,
    PARETO_METHOD,
    PARETO_SEED,
    pareto_probabilities,
)
from increment.estimation.portfolio_joint import (
    _PairedArm,
    joint_contrasts,
    paired_arm_from_observations,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

_PILOT_COUNT = 1536
_VALIDATION_CAP = 200_000
_TARGET_RADIUS = 0.0375
_ALPHA = 0.05
_TARGET = 0.05
_PILOT_SEED = 2026112001
_VALIDATION_SEED = 2026112002
_STRESS_SEED = 2026112003
_ROOT = Path(__file__).resolve().parents[1]
_BATCH = 512


@dataclass(frozen=True, slots=True)
class Profile:
    minimum: int
    ratio: int
    rho: float
    margin: float | None
    alternatives: int

    @property
    def sizes(self) -> tuple[int, ...]:
        return (self.minimum * self.ratio, *((self.minimum,) * self.alternatives))

    @property
    def typical_se(self) -> float:
        return sqrt(1 / self.sizes[0] + 1 / self.minimum)

    @property
    def bound(self) -> float | None:
        return None if self.margin is None else self.margin * self.typical_se

    @property
    def deterministic(self) -> tuple[float | None, ...]:
        k = self.alternatives
        if self.margin is None:
            return (1.0,) * (k + 1) + (None,) * (k + 1)
        incumbent = float(self.margin <= 0)
        return (incumbent, *((None,) * k), None if incumbent else 0.0, *((None,) * k))


_PROFILES = tuple(
    Profile(*row)
    for row in product((200, 1000), (1, 4), (-0.8, 0.0, 0.8), (None, 0.0, 1.0), (1, 2))
)


def _truth(effects: NDArray[np.float64], bound: float | None) -> NDArray[np.bool_]:
    points = np.vstack((np.zeros(2), effects))
    feasible = np.ones(len(points), dtype=bool) if bound is None else points[:, 0] >= bound
    visible = []
    for arm, point in enumerate(points):
        visible.append(
            bool(feasible[arm])
            and not any(
                bool(is_feasible) and bool(np.all(peer >= point)) and bool(np.any(peer > point))
                for is_feasible, peer in zip(feasible, points, strict=True)
            )
        )
    return np.concatenate((feasible, visible))


def _gaussian_arms(
    profile: Profile, rng: np.random.Generator, trials: int
) -> Iterator[tuple[Any, ...]]:
    """Independently sample the exact sufficient statistics of Gaussian units.

    The sample mean is independent of the centered scatter; for two outcomes the
    scatter is a Bartlett Wishart factor with n-1 and n-2 chi-square degrees of freedom.
    """
    root = np.array([[1.0, 0.0], [profile.rho, sqrt(1 - profile.rho**2)]])
    truth = rng.normal(scale=10 * profile.typical_se, size=(trials, profile.alternatives, 2))
    mean = rng.standard_normal((trials, len(profile.sizes), 2)) @ root.T
    scatter = np.empty((trials, len(profile.sizes), 3))
    for arm, n in enumerate(profile.sizes):
        mean[:, arm, :] /= sqrt(n)
        xx = np.sqrt(rng.chisquare(n - 1, size=trials))
        xy = rng.standard_normal(trials)
        yy = np.sqrt(rng.chisquare(n - 2, size=trials))
        first = profile.rho * xx + root[1, 1] * xy
        second = root[1, 1] * yy
        scatter[:, arm, 0] = xx**2
        scatter[:, arm, 1] = xx * first
        scatter[:, arm, 2] = first**2 + second**2
    mean[:, 1:, :] += truth
    return zip(truth, mean, scatter, strict=True)


def _gaussian_predictions(
    profile: Profile, rng: np.random.Generator, trials: int
) -> Iterator[tuple[tuple[float, ...], NDArray[np.bool_]]]:
    names = ("C", "A", "B")[: len(profile.sizes)]
    bound = profile.bound
    guard = None if bound is None else (0, bound)
    for truth, means, scatter in _gaussian_arms(profile, rng, trials):
        arms = {
            arm: _PairedArm(
                count,
                (0.0, 0.0),
                (float(mean[0]), float(mean[1])),
                (float(cov[0]), float(cov[1]), float(cov[2])),
            )
            for arm, count, mean, cov in zip(names, profile.sizes, means, scatter, strict=True)
        }
        points, covariance = joint_contrasts(arms, control="C", alternatives=names[1:])
        forecast = pareto_probabilities(points, covariance, guardrail=guard)
        yield (*forecast.feasible, *forecast.feasible_and_nondominated), _truth(truth, bound)


def _pilot(index: int) -> dict[str, Any]:
    profile = _PROFILES[index]
    rng = np.random.default_rng(np.random.SeedSequence([_PILOT_SEED, index]))
    predicted = np.asarray([p for p, _ in _gaussian_predictions(profile, rng, _PILOT_COUNT)])
    bins = []
    for expected, probability in zip(profile.deterministic, predicted.T, strict=True):
        if expected is not None:
            if not (probability == expected).all():
                raise ValueError(
                    "The estimator disagrees with a deterministic event during the pilot"
                )
            bins.append(None)
        else:
            cuts = np.quantile(probability, (0.2, 0.4, 0.6, 0.8), method="inverted_cdf")
            boundaries = sorted({float(value) for value in cuts if value < 1.0})
            counts = np.bincount(
                np.searchsorted(boundaries, probability, side="left"), minlength=len(boundaries) + 1
            )
            bins.append({"boundaries": boundaries, "pilot_counts": counts.tolist()})
    return {"profile": asdict(profile), "bins": bins}


def _write(path: Path, content: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(content, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def _digest(value: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _implementation() -> dict[str, object]:
    paths = (
        "increment/estimation/pareto.py",
        "increment/estimation/portfolio_joint.py",
        "calibration/portfolio_frontier.py",
    )
    return {
        "method": PARETO_METHOD,
        "draws": PARETO_DRAWS,
        "seed": PARETO_SEED,
        "sources": {
            path: hashlib.sha256((_ROOT / path).read_bytes()).hexdigest() for path in paths
        },
    }


def freeze(jobs: int) -> dict[str, Any]:
    if jobs == 1:
        plans = list(map(_pilot, range(len(_PROFILES))))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            plans = list(executor.map(_pilot, range(len(_PROFILES))))
    family = sum(
        len(spec["pilot_counts"]) for plan in plans for spec in plan["bins"] if spec is not None
    )
    target_count = ceil(2 * log(2 * family / _ALPHA) / _TARGET_RADIUS**2)
    for plan in plans:
        min_count = min(
            count for spec in plan["bins"] if spec is not None for count in spec["pilot_counts"]
        )
        # Budget includes a 10% buffer on pilot bin frequency, with a fixed absolute cap.
        budget = (
            _VALIDATION_CAP
            if min_count == 0
            else ceil(target_count * _PILOT_COUNT / (0.9 * min_count))
        )
        plan["trials"] = min(budget, _VALIDATION_CAP)
    manifest = {
        "implementation": _implementation(),
        "pilot_seed": _PILOT_SEED,
        "pilot_count": _PILOT_COUNT,
        "validation_seed": _VALIDATION_SEED,
        "family": family,
        "alpha": _ALPHA,
        "equivalence_margin": _TARGET,
        "plans": plans,
    }
    return {**manifest, "sha256": _digest(manifest)}


def band(total: float, count: int, family: int) -> dict[str, object]:
    if not count:
        return {"count": 0, "residual": None, "lower": None, "upper": None, "qualified": False}
    center = total / count
    radius = sqrt(2 * log(2 * family / _ALPHA) / count)
    return {
        "count": count,
        "residual": center,
        "lower": center - radius,
        "upper": center + radius,
        "qualified": abs(center) + radius <= _TARGET,
    }


def _validate(job: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    index, plan, family = job
    profile = Profile(**plan["profile"])
    specs = plan["bins"]
    trials = plan["trials"]
    rng = np.random.default_rng(np.random.SeedSequence([_VALIDATION_SEED, index]))
    counts = [
        None if spec is None else np.zeros(len(spec["boundaries"]) + 1, dtype=np.int64)
        for spec in specs
    ]
    totals = [None if count is None else np.zeros(len(count), dtype=np.float64) for count in counts]
    mismatches = [0] * len(specs)
    for start in range(0, trials, _BATCH):
        pairs = list(_gaussian_predictions(profile, rng, min(_BATCH, trials - start)))
        forecasts = np.asarray([forecast for forecast, _ in pairs]).T
        truths = np.asarray([truth for _, truth in pairs]).T
        for idx, (spec, count, total, p, truth, expected) in enumerate(
            zip(specs, counts, totals, forecasts, truths, profile.deterministic, strict=True)
        ):
            if spec is None:
                mismatches[idx] += int(np.count_nonzero((p != expected) | (truth != expected)))
            else:
                assert count is not None and total is not None
                index_by_bin = np.searchsorted(spec["boundaries"], p, side="left")
                count += np.bincount(index_by_bin, minlength=len(count))
                total += np.bincount(index_by_bin, weights=truth - p, minlength=len(total))
    events = []
    for expected, count, total, failure in zip(
        profile.deterministic, counts, totals, mismatches, strict=True
    ):
        if expected is None:
            assert count is not None and total is not None
            bins = [
                band(float(value), int(n), family) for value, n in zip(total, count, strict=True)
            ]
            events.append({"bins": bins, "qualified": all(item["qualified"] for item in bins)})
        else:
            events.append({"expected": expected, "mismatches": failure, "qualified": not failure})
    return {
        "profile": plan["profile"],
        "trials": trials,
        "events": events,
        "qualified": all(event["qualified"] for event in events),
    }


def validate(manifest: dict[str, Any], jobs: int) -> dict[str, Any]:
    frozen = {name: value for name, value in manifest.items() if name != "sha256"}
    if _digest(frozen) != manifest.get("sha256") or manifest["implementation"] != _implementation():
        raise ValueError("The frozen campaign or its implementation changed")
    if [plan["profile"] for plan in manifest["plans"]] != [
        asdict(profile) for profile in _PROFILES
    ]:
        raise ValueError("The frozen campaign must cover every declared profile")
    work = [(index, plan, manifest["family"]) for index, plan in enumerate(manifest["plans"])]
    if jobs == 1:
        results = list(map(_validate, work))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            results = list(executor.map(_validate, work))
    receipt = {
        "freeze_sha256": manifest["sha256"],
        "implementation": manifest["implementation"],
        "family": manifest["family"],
        "profiles": results,
    }
    return {**receipt, "sha256": _digest(receipt)}


def stress() -> dict[str, object]:
    """Probe heavy tails using actual paired units; this does not certify forecasts."""
    profile = Profile(200, 4, 0.8, 1.0, 2)
    rng = np.random.default_rng(_STRESS_SEED)
    names = ("C", "A", "B")
    residuals = np.zeros(6)
    bound = profile.bound
    assert bound is not None
    for _ in range(256):
        effects = rng.normal(scale=10 * profile.typical_se, size=(2, 2))
        shifts = np.vstack((np.zeros(2), effects))
        arms = {}
        for arm, n, shift in zip(names, profile.sizes, shifts, strict=True):
            values = rng.multivariate_normal(np.zeros(2), [[1, 0.8], [0.8, 1]], size=n)
            values /= np.sqrt(rng.chisquare(3, size=(n, 1)))
            values += shift
            arms[arm] = paired_arm_from_observations(values.tolist())
        means, covariance = joint_contrasts(arms, control="C", alternatives=names[1:])
        forecast = pareto_probabilities(means, covariance, guardrail=(0, bound))
        residuals += _truth(effects, bound) - (
            *forecast.feasible,
            *forecast.feasible_and_nondominated,
        )
    return {"profile": asdict(profile), "trials": 256, "mean_residuals": (residuals / 256).tolist()}


def main() -> None:
    """Run one explicit campaign phase, without overwriting a previous receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "validate", "stress"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    options = parser.parse_args()
    if options.jobs < 1:
        parser.error("--jobs must be positive")
    if options.phase == "freeze":
        receipt = freeze(options.jobs)
    elif options.phase == "stress":
        receipt = stress()
    else:
        if options.frozen is None:
            parser.error("validation needs a frozen pilot")
        receipt = validate(json.loads(options.frozen.read_text(encoding="utf-8")), options.jobs)
    _write(options.output, receipt)
    print(options.output, receipt.get("sha256", "stress only"), flush=True)


if __name__ == "__main__":
    main()
