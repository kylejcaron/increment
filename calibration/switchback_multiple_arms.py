"""Simulate three-arm fixed-count switchback decisions for calibration.

A vectorised float64 copy of the shipped fixed-count contrast, restricted to one
treatment arm's positions against the control's. Parity with the runtime route
is pinned in ``tests/simulate/test_switchback_multiple_arms_campaign.py``.

Full campaign across worker processes (``--workers N`` runs cells in N spawned
processes; every record matches the serial run except ``wall_seconds``):

    agent-slots -j <N> -- uv run python -m calibration.switchback_multiple_arms --out DIR --workers <N>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import stdtr
from scipy.stats import beta, binom

from increment._literals import Alternative
from increment.compatibility import _conservative_divide

UNIT_MEAN = 100.0
UNIT_SD = 15.0
NOISE_SD = 10.0


@dataclass(frozen=True)
class ArmContrast:
    """Fixed-count contrast of one arm against the control, per Monte Carlo draw."""

    point: np.ndarray
    se: np.ndarray
    dof: np.ndarray
    p: np.ndarray
    available: np.ndarray


def draw_schedule(
    rng: np.random.Generator,
    *,
    reps: int,
    units: int,
    cycles: int,
    counts: Mapping[str, int],
    shared: bool,
) -> np.ndarray:
    """Draw arm labels with shape ``(reps, units, cycles, K)``.

    Each unit-cycle gets an independent uniform permutation of the base multiset.
    With ``shared`` every unit in a cycle receives one common permutation.
    """
    if reps < 1 or units < 1 or cycles < 1:
        raise ValueError("reps, units and cycles must be positive")
    if not counts or any(isinstance(c, bool) or c < 1 for c in counts.values()):
        raise ValueError("every arm needs a positive integer count")
    base = np.repeat(np.array(list(counts)), list(counts.values()))
    width = base.shape[0]
    if shared:
        order = np.argsort(rng.random((reps, 1, cycles, width)), axis=-1)
        labels = base[np.broadcast_to(order, (reps, units, cycles, width))]
        return labels.copy()
    order = np.argsort(rng.random((reps, units, cycles, width)), axis=-1)
    return base[order]


def arm_effects(labels: np.ndarray, effects: Mapping[str, float]) -> np.ndarray:
    """Per-position effect of each label, with shape ``labels.shape``.

    A label with no declared effect raises ``KeyError``.
    """
    labels = np.asarray(labels)
    effect = np.zeros(labels.shape, dtype=float)
    covered = 0
    for arm, value in effects.items():
        in_arm = labels == arm
        effect = np.where(in_arm, value, effect)
        covered += int(np.count_nonzero(in_arm))
    if covered != labels.size:
        undeclared = set(labels.ravel().tolist()) - set(effects)
        raise KeyError(sorted(undeclared)[0])
    return effect


def simulate_outcomes(
    rng: np.random.Generator,
    labels: np.ndarray,
    *,
    effects: Mapping[str, float],
    rho: float,
    carryover: float,
) -> np.ndarray:
    """Simulate outcomes for labels with shape ``(reps, units, cycles, K)``.

    Each unit has a normal level. Period noise is AR(1) with stationary SD
    ``NOISE_SD`` over the unit's cycle-major time. A period's effect spills
    ``carryover`` times into the next position of the same cycle only.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    if carryover < 0.0:
        raise ValueError("carryover must be non-negative")
    reps, units, cycles, width = labels.shape
    effect = arm_effects(labels, effects)
    innovations = rng.standard_normal((reps, units, cycles * width))
    scaled = NOISE_SD * math.sqrt(1.0 - rho * rho) * innovations
    scaled[..., 0] = NOISE_SD * innovations[..., 0]
    noise = lfilter([1.0], [1.0, -rho], scaled, axis=-1).reshape(labels.shape)
    spill = np.zeros(labels.shape, dtype=float)
    spill[..., 1:] = carryover * effect[..., :-1]
    level = UNIT_MEAN + UNIT_SD * rng.standard_normal((reps, units))
    return level[:, :, None, None] + noise + effect + spill


def arm_contrasts(
    labels: np.ndarray,
    totals: np.ndarray,
    arms: Sequence[str],
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
) -> dict[str, ArmContrast]:
    """Fixed-count contrast of each arm in ``arms`` against ``control``, from positions alone.

    Each entry equals ``arm_contrast`` for that arm, bit for bit; the control's positions
    are summed once for all arms. The arm and control must occupy the same number of
    positions in every unit-cycle. Replicates are cycles when ``shared`` (roster sums over
    units) and units otherwise (unit sums over cycles), mirroring the shipped route's
    grouping.
    """
    if control in arms:
        raise ValueError("arm and control must differ")
    labels = np.asarray(labels)
    totals = np.asarray(totals, dtype=float)
    if labels.ndim != 4 or labels.shape != totals.shape:
        raise ValueError("labels and totals must share shape (reps, units, cycles, K)")
    in_control = labels == control
    control_count = in_control.sum(axis=-1)
    control_sum = np.where(in_control, totals, 0.0).sum(axis=-1)
    contrasts: dict[str, ArmContrast] = {}
    for arm in arms:
        in_arm = labels == arm
        treated = in_arm.sum(axis=-1)
        subset = treated + control_count
        m = int(treated.flat[0])
        k = int(subset.flat[0])
        if m < 1 or k - m < 1 or np.any(treated != m) or np.any(subset != k):
            raise ValueError("arm and control must hold a fixed count of positions per unit-cycle")
        arm_sum = np.where(in_arm, totals, 0.0).sum(axis=-1)
        numerator = (k - m) * arm_sum - m * control_sum
        contrasts[arm] = _contrast_from_numerator(
            numerator, m=m, k=k, shared=shared, alternative=alternative
        )
    return contrasts


def _contrast_from_numerator(
    numerator: np.ndarray, *, m: int, k: int, shared: bool, alternative: Alternative
) -> ArmContrast:
    """Replicate means, standard errors and p-values of ``numerator`` (reps, units, cycles)."""
    if shared:
        replicate = numerator.sum(axis=1)
        per_replicate = numerator.shape[1]
    else:
        replicate = numerator.sum(axis=2)
        per_replicate = numerator.shape[2]
    x = replicate / (per_replicate * m * (k - m))
    n = x.shape[-1]
    if n < 2:
        raise ValueError("at least two replicates are needed for a standard error")
    point = x.mean(axis=-1)
    centred = ((x - point[:, None]) ** 2).sum(axis=-1)
    se = np.sqrt(centred) / math.sqrt(n - 1) / math.sqrt(n)
    available = np.isfinite(se) & (se > 0.0)
    dof = np.full(point.shape, float(n - 1))
    t = point / np.where(available, se, 1.0)
    if alternative == "two-sided":
        p = 2.0 * stdtr(dof, -np.abs(t))
    elif alternative == "greater":
        p = stdtr(dof, -t)
    else:
        p = stdtr(dof, t)
    p = np.where(available, p, 1.0)
    return ArmContrast(point=point, se=se, dof=dof, p=p, available=available)


def arm_contrast(
    labels: np.ndarray,
    totals: np.ndarray,
    arm: str,
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
) -> ArmContrast:
    """Fixed-count contrast of ``arm`` against ``control`` from positions alone.

    A Monte Carlo draw whose standard error is zero or non-finite is unavailable:
    its ``p`` is 1, a non-rejection, and ``available`` is False.
    """
    contrast = arm_contrasts(
        labels, totals, (arm,), control, shared=shared, alternative=alternative
    )
    return contrast[arm]


def familywise_error(rejected: np.ndarray, null_arms: np.ndarray) -> np.ndarray:
    """Per Monte Carlo draw, whether any null-arm comparison rejected.

    Any rejected null-arm comparison counts, whatever the sign of its point.
    """
    rejected = np.asarray(rejected, dtype=bool)
    null_arms = np.asarray(null_arms, dtype=bool)
    if null_arms.shape != rejected.shape[-1:]:
        raise ValueError("null_arms must align with the comparison axis")
    return np.any(rejected & null_arms, axis=-1)


NULL_REPS = 20_000
ALTERNATIVE_REPS = 5_000
CHUNK_ELEMENTS = 2_000_000
CONFIDENCE = 0.99
CONFIDENCE_TAIL = (1.0 - CONFIDENCE) / 2.0
SCHEDULES: dict[str, dict[str, int]] = {
    "K6_A2_B2_C2": {"A": 2, "B": 2, "C": 2},
    "K4_A2_B1_C1": {"A": 2, "B": 1, "C": 1},
    "K3_A1_B1_C1": {"A": 1, "B": 1, "C": 1},
}
GRAINS = {"unit": "unit_cycle", "shared": "shared_block"}
ALTERNATIVES: tuple[Alternative, ...] = ("two-sided", "greater", "less")
RHOS = (0.0, 0.5)
CARRYOVERS = (0.0, 0.5)
UNITS = (4, 10, 40)
CYCLES = (14, 28, 56)
ANCHOR_UNITS = 60
ANCHOR_CYCLES = 112
ALPHAS = ("0.01", "0.05", "0.10")
SPLITS = (1, 2, 4, 6)
LEVEL_KEYS = tuple(
    f"{alpha}" if split == 1 else f"{alpha}/{split}" for alpha in ALPHAS for split in SPLITS
)


@dataclass(frozen=True)
class Cell:
    """One simulated design: arm layout, grain, alternative and draw settings."""

    kind: str
    schedule: str
    units: int
    cycles: int
    grain: str
    alternative: Alternative
    rho: float
    carryover: float
    effects: Mapping[str, float]

    @property
    def cell_id(self) -> str:
        return (
            f"{self.kind}/{self.schedule}/U{self.units}/C{self.cycles}/{self.grain}"
            f"/{self.alternative}/rho{self.rho}/carry{self.carryover}"
        )


def make_cell(
    kind: str,
    schedule: str,
    units: int,
    cycles: int,
    grain: str,
    alternative: Alternative,
    rho: float,
    carryover: float,
) -> Cell:
    """Build a cell with its frozen effects.

    The null has no effect and no carryover. An alternative puts effect 2 on
    arm B (10 with carryover 0.5), negative for ``less``, and none on arm C.
    """
    if kind == "null":
        if carryover != 0.0:
            raise ValueError("the null has no effect to carry over")
        effects = {"A": 0.0, "B": 0.0, "C": 0.0}
    elif kind == "alternative":
        size = 2.0 if carryover == 0.0 else 10.0
        sign = -1.0 if alternative == "less" else 1.0
        effects = {"A": 0.0, "B": sign * size, "C": 0.0}
    else:
        raise ValueError(f"unknown cell kind {kind!r}")
    return Cell(kind, schedule, units, cycles, grain, alternative, rho, carryover, effects)


def _design_cells(units_sizes: Sequence[int], cycles_sizes: Sequence[int]) -> tuple[Cell, ...]:
    cells: list[Cell] = []
    for units, cycles, schedule, grain, alternative, rho in product(
        units_sizes, cycles_sizes, SCHEDULES, GRAINS.values(), ALTERNATIVES, RHOS
    ):
        cells.append(make_cell("null", schedule, units, cycles, grain, alternative, rho, 0.0))
        cells.extend(
            make_cell("alternative", schedule, units, cycles, grain, alternative, rho, carryover)
            for carryover in CARRYOVERS
        )
    return tuple(cells)


GRID = _design_cells(UNITS, CYCLES)
ANCHORS = _design_cells((ANCHOR_UNITS,), (ANCHOR_CYCLES,))


def level_for(key: str) -> float:
    """Return the level a key names: ``"<alpha>"`` or ``"<alpha>/<n>"``, rounded down."""
    alpha, _, split = key.partition("/")
    if not split:
        return float(alpha)
    return _conservative_divide(float(alpha), int(split))


def reps_for(cell: Cell) -> int:
    return NULL_REPS if cell.kind == "null" else ALTERNATIVE_REPS


def seed_for(cell_id: str) -> int:
    """First eight bytes of sha256(cell_id), read as a big-endian unsigned integer."""
    return int.from_bytes(hashlib.sha256(cell_id.encode()).digest()[:8], "big")


def clopper_pearson(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact two-sided binomial interval for ``k`` successes in ``n`` trials."""
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n >= 1")
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return lower, upper


def detectable_inflation(level: float, *, reps: int = NULL_REPS) -> float:
    """Smallest true rejection rate at which the rule fails a cell w.p. at least 1/2.

    A null cell fails when the 99% Clopper-Pearson lower bound over ``reps``
    Monte Carlo draws exceeds ``level``; the failing count is the smallest such count.
    """
    counts = np.arange(1, reps + 1)
    lower = beta.ppf(CONFIDENCE_TAIL, counts, reps - counts + 1)
    failing = counts[lower > level]
    if failing.size == 0:
        raise ValueError("no count fails the rule at this level")
    k = int(failing[0])
    return float(brentq(lambda q: binom.sf(k - 1, reps, q) - 0.5, 1e-9, 1.0 - 1e-9))


def counted_rejections(
    p: np.ndarray, point: np.ndarray, level: float, effects: np.ndarray
) -> np.ndarray:
    """Rejections that count toward each comparison's rate, shape (reps, comparisons).

    A null comparison (effect 0) counts any rejection. A non-null comparison counts
    only a rejection whose point estimate has the sign of its effect: a significant
    estimate in the wrong direction is not power.
    """
    correct_sign = np.sign(point) == np.sign(effects)
    return (p <= level) & (correct_sign | (effects == 0.0))


EXPECTED_SETS = {("null", rho, 0.0) for rho in RHOS} | {
    ("alternative", rho, carryover) for rho in RHOS for carryover in CARRYOVERS
}


def passes(records: Sequence[Mapping[str, Any]], *, alpha: str) -> bool:
    """Validity verdict for one design cell at one level key.

    Null records: the 99% lower bound of each comparison's ``type_one_by_comparison``
    is at most the level. Alternative records: the lower bound of the null arm's
    ``partial_null_by_comparison`` is at most the level. Familywise and power are
    reported and never judged. The records must come from one design cell, and no
    Monte Carlo draw may lack a standard error: such a draw is counted as a
    non-rejection, which would quietly lower the rates.
    """
    found = {(record["kind"], record["rho"], record["carryover"]) for record in records}
    if found != EXPECTED_SETS or len(found) != len(records):
        raise ValueError("passes needs one null and one alternative record per rho and carryover")
    fields = ("schedule", "units", "cycles", "grain", "alternative")
    if len({tuple(record[name] for name in fields) for record in records}) != 1:
        raise ValueError("passes needs records from one design cell")
    if any(count for record in records for count in record["unavailable"].values()):
        raise ValueError("a Monte Carlo draw had no standard error; its rate would be lowered")
    level = level_for(alpha)
    for record in records:
        entry = record[alpha]
        if record["kind"] == "null":
            blocks = entry["type_one_by_comparison"].values()
        else:
            blocks = entry["partial_null_by_comparison"].values()
        if any(block["ci99"][0] > level for block in blocks):
            return False
    return True


def run_cell(cell: Cell, *, reps: int) -> dict[str, Any]:
    """Simulate ``reps`` Monte Carlo draws of ``cell``, tabulating every level on each."""
    started = time.perf_counter()
    cell_id = cell.cell_id
    seed = seed_for(cell_id)
    rng = np.random.default_rng(seed)
    counts = SCHEDULES[cell.schedule]
    shared = cell.grain == "shared_block"
    comparisons = [arm for arm in counts if arm != "A"]
    null_arms = np.array([cell.effects[arm] == 0.0 for arm in comparisons])
    effect_values = np.array([cell.effects[arm] for arm in comparisons])
    chunk = max(1, CHUNK_ELEMENTS // (cell.units * cell.cycles * sum(counts.values())))
    levels = {key: level_for(key) for key in LEVEL_KEYS}
    rejections = {key: np.zeros(len(comparisons), dtype=np.int64) for key in LEVEL_KEYS}
    familywise = dict.fromkeys(LEVEL_KEYS, 0)
    unavailable = np.zeros(len(comparisons), dtype=np.int64)
    point_total = np.zeros(len(comparisons))
    done = 0
    while done < reps:
        size = min(chunk, reps - done)
        labels = draw_schedule(
            rng, reps=size, units=cell.units, cycles=cell.cycles, counts=counts, shared=shared
        )
        outcomes = simulate_outcomes(
            rng, labels, effects=cell.effects, rho=cell.rho, carryover=cell.carryover
        )
        contrasts = arm_contrasts(
            labels, outcomes, comparisons, "A", shared=shared, alternative=cell.alternative
        )
        point = np.stack([contrasts[arm].point for arm in comparisons], axis=-1)
        p = np.stack([contrasts[arm].p for arm in comparisons], axis=-1)
        unavailable += np.stack([~contrasts[arm].available for arm in comparisons], axis=-1).sum(
            axis=0
        )
        point_total += point.sum(axis=0)
        for key, level in levels.items():
            counted = counted_rejections(p, point, level, effect_values)
            rejections[key] += counted.sum(axis=0)
            familywise[key] += int(familywise_error(counted, null_arms).sum())
        done += size

    def block(count: int) -> dict[str, object]:
        lower, upper = clopper_pearson(count, reps, CONFIDENCE)
        return {"k": count, "n": reps, "rate": count / reps, "ci99": [lower, upper]}

    record: dict[str, object] = {
        "cell": cell_id,
        "kind": cell.kind,
        "schedule": cell.schedule,
        "units": cell.units,
        "cycles": cell.cycles,
        "grain": cell.grain,
        "alternative": cell.alternative,
        "rho": cell.rho,
        "carryover": cell.carryover,
        "effects": dict(cell.effects),
        "seed": seed,
        "reps": reps,
        "chunk": chunk,
        "bias_b_vs_a": float(point_total[comparisons.index("B")] / reps - cell.effects["B"]),
        "unavailable": {arm: int(unavailable[i]) for i, arm in enumerate(comparisons)},
    }
    for key, level in levels.items():
        entry: dict[str, object] = {"level": level, "familywise": block(familywise[key])}
        by_comparison = {arm: block(int(rejections[key][i])) for i, arm in enumerate(comparisons)}
        if cell.kind == "null":
            entry["type_one_by_comparison"] = by_comparison
        else:
            entry["partial_null_by_comparison"] = {
                arm: by_comparison[arm] for arm in comparisons if cell.effects[arm] == 0.0
            }
            entry["power_by_comparison"] = {
                arm: by_comparison[arm] for arm in comparisons if cell.effects[arm] != 0.0
            }
        record[key] = entry
    record["wall_seconds"] = time.perf_counter() - started
    return record


def _token_matches(token: str, cell: Cell) -> bool:
    if token in ("null", "alternative"):
        return cell.kind == token
    if token in ALTERNATIVES:
        return cell.alternative == token
    if token in GRAINS:
        return cell.grain == GRAINS[token]
    if token.startswith("K"):
        return cell.schedule.split("_")[0] == token
    if token.startswith("U") and token[1:].isdigit():
        return cell.units == int(token[1:])
    if token.startswith("C") and token[1:].isdigit():
        return cell.cycles == int(token[1:])
    if token.startswith("rho="):
        return cell.rho == float(token[len("rho=") :])
    if token.startswith("carry="):
        return cell.carryover == float(token[len("carry=") :])
    raise ValueError(f"unknown cell token {token!r}")


def select_cells(selector: str) -> list[Cell]:
    """Cells of the grid and anchors matching every space-separated token of ``selector``."""
    matched = list(GRID + ANCHORS)
    for token in selector.split():
        matched = [cell for cell in matched if _token_matches(token, cell)]
    if not matched:
        raise ValueError(f"no cell matches {selector!r}")
    return matched


def selected_cells(argument: str | None) -> list[Cell]:
    """Grid and anchor cells named by comma-separated ``argument``, each cell once."""
    if argument is None:
        selected = GRID + ANCHORS
    else:
        selected = [cell for selector in argument.split(",") for cell in select_cells(selector)]
    return list({cell.cell_id: cell for cell in selected}.values())


def run_cells(cells: Sequence[Cell], *, workers: int) -> Iterator[dict[str, Any]]:
    """Yield the record of each cell, in the order of ``cells``.

    With ``workers > 1`` cells are submitted in order and each record is yielded as soon
    as it and every cell before it have finished, so the output order never depends on
    completion order and a failed run keeps the finished prefix, as a serial run does.
    """
    if workers == 1:
        for cell in cells:
            yield run_cell(cell, reps=reps_for(cell))
        return
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    try:
        futures = [executor.submit(run_cell, cell, reps=reps_for(cell)) for cell in cells]
        for future in futures:
            yield future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the three-arm switchback familywise campaign."
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="directory for records.jsonl (must not contain one)"
    )
    parser.add_argument(
        "--cells",
        help="comma-separated selectors, e.g. 'null K6 U40 C56 unit two-sided rho=0.0'; default runs grid and anchors",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes; 1 runs serially. Heavy runs: agent-slots -j N -- uv run python -m calibration.switchback_multiple_arms --out DIR --workers N",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    cells = selected_cells(args.cells)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "records.jsonl").open("x") as handle:
        for record in run_cells(cells, workers=args.workers):
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
