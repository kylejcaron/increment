"""Planner power for longer switchbacks against fresh simulation of the same outcome law.

The profile planner runs a unit for more cycles than its pilot by drawing each extra cycle whole,
with replacement, from that unit's own pilot cycles. This gate draws a pilot from the several-arm
calibration law (``calibration.switchback_multiple_arms``: a normal level per unit and AR(1)
period noise with autocorrelation rho over the unit's cycle-major time, totals rounded to whole
counts), plans from it at two and four times the pilot's cycles, and compares each arm's planner
power with fresh experiments of that length drawn from the same law. A point is gated when its
fresh power lies in [0.3, 0.95] and passes when the two differ by at most 0.05.

The recorded run is in ``calibration/protocols/switchback_duration_validation.md``.

Invoke with ``python -m calibration.switchback_duration_validation --out <file> [--rho 0 0.5]``.
Existing output files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from calibration.switchback_multiple_arms import (
    arm_contrasts,
    arm_effects,
    draw_schedule,
    simulate_outcomes,
)
from increment.power._planning_rule import planning_procedure
from increment.power.switchback_profiles import (
    SwitchbackTrajectoryBaseline,
    _simulate_power,
    _trajectory_table,
)
from increment.semantics.assignment import SwitchbackAssignment
from increment.semantics.models import AnalysisPlan

CONTROL = "C"
ARMS = ("T1", "T2", "T3")
COUNTS = {CONTROL: 1, **dict.fromkeys(ARMS, 1)}
PILOT_UNITS = 200
PILOT_CYCLES = 14
UNITS = 40
MULTIPLES = (2, 4)
# Fresh power each effect aims at, placed from a null run of the fresh law.
TARGETS = (0.45, 0.65, 0.85)
REPS = 4096
NULL_REPS = 2048
BATCH = 256
TOLERANCE = 0.05
GATED = (0.3, 0.95)
RHOS = (0.0, 0.5)
SEED = 20261221
ASSIGNMENT = SwitchbackAssignment.model_validate(
    {
        "periods_per_cycle": len(COUNTS),
        "sequence": {
            "scheme": "fixed_count",
            "treated_periods": dict.fromkeys(ARMS, 1),
            "independence_unit": "unit_cycle",
        },
        "window": {"washout_steps": 1, "observation_steps": 1},
    }
)
PLAN = AnalysisPlan(primary=("y",))


def _untreated(rng: np.random.Generator, labels: np.ndarray, rho: float) -> np.ndarray:
    """Whole-count untreated totals for ``labels`` shaped ``(reps, units, cycles, K)``."""
    null = dict.fromkeys(COUNTS, 0.0)
    return np.rint(simulate_outcomes(rng, labels, effects=null, rho=rho, carryover=0.0))


def pilot_baseline(rng: np.random.Generator, rho: float) -> SwitchbackTrajectoryBaseline:
    """A pilot of ``PILOT_UNITS`` units by ``PILOT_CYCLES`` cycles with no treatment effect."""
    labels = draw_schedule(
        rng, reps=1, units=PILOT_UNITS, cycles=PILOT_CYCLES, counts=COUNTS, shared=False
    )
    observed = _untreated(rng, labels, rho)[0].astype(np.int64)
    return SwitchbackTrajectoryBaseline.from_pilot(
        assignment=ASSIGNMENT,
        metric="y",
        control_group=CONTROL,
        treatment_group="T",
        roster=tuple(f"u{i:03d}" for i in range(PILOT_UNITS)),
        observed=observed,
        treated={arm: (labels[0] == arm).astype(np.int64) for arm in ARMS},
        delta_ref=dict.fromkeys(ARMS, 0.0),
    )


def fresh_rejections(
    rng: np.random.Generator, rho: float, cycles: int, effect: float, alpha: float, reps: int
) -> tuple[dict[str, int], np.ndarray]:
    """Each arm's rejections over ``reps`` fresh experiments, and every arm's point estimates."""
    rejected = dict.fromkeys(ARMS, 0)
    points = []
    effects = {CONTROL: 0.0, **dict.fromkeys(ARMS, effect)}
    for start in range(0, reps, BATCH):
        batch = min(BATCH, reps - start)
        labels = draw_schedule(
            rng, reps=batch, units=UNITS, cycles=cycles, counts=COUNTS, shared=False
        )
        totals = _untreated(rng, labels, rho) + arm_effects(labels, effects)
        contrasts = arm_contrasts(
            labels, totals, ARMS, CONTROL, shared=False, alternative="two-sided"
        )
        for arm, contrast in contrasts.items():
            rejected[arm] += int(np.count_nonzero(contrast.available & (contrast.p < alpha)))
            points.append(contrast.point)
    return rejected, np.concatenate(points)


def run_rho(rho: float) -> list[dict[str, object]]:
    """Planner and fresh power at every cycle multiple, effect and arm for one autocorrelation."""
    pilot_stream, null_stream, fresh_stream, planner_stream = np.random.SeedSequence(
        [SEED, round(rho * 100)]
    ).spawn(4)
    baseline = pilot_baseline(np.random.default_rng(pilot_stream), rho)
    rule = planning_procedure(baseline, PLAN, metrics=None)
    table = _trajectory_table(baseline)
    critical = float(student_t.isf(rule.alpha / 2, UNITS - 1))
    null_rng = np.random.default_rng(null_stream)
    fresh_rng = np.random.default_rng(fresh_stream)
    planner_rng = np.random.default_rng(planner_stream)
    records: list[dict[str, object]] = []
    for multiple in MULTIPLES:
        cycles = multiple * PILOT_CYCLES
        _, null_points = fresh_rejections(null_rng, rho, cycles, 0.0, rule.alpha, NULL_REPS)
        spread = float(np.std(null_points, ddof=1))
        for target in TARGETS:
            effect = round(spread * (critical + float(norm.isf(1 - target))), 4)
            started = time.perf_counter()
            fresh, _ = fresh_rejections(fresh_rng, rho, cycles, effect, rule.alpha, REPS)
            planned = _simulate_power(
                baseline,
                rule,
                units=UNITS,
                cycles=cycles,
                delta=effect,
                repetitions=REPS,
                rng=planner_rng,
                table=table,
            )
            seconds = round(time.perf_counter() - started, 1)
            for arm in ARMS:
                fresh_power = fresh[arm] / REPS
                planner_power = planned.arms[arm].rejected / REPS
                gated = GATED[0] <= fresh_power <= GATED[1]
                records.append(
                    {
                        "rho": rho,
                        "units": UNITS,
                        "pilot_cycles": PILOT_CYCLES,
                        "cycles": cycles,
                        "assumption": planned.assumption,
                        "alpha": rule.alpha,
                        "target": target,
                        "effect": effect,
                        "arm": arm,
                        "fresh_power": fresh_power,
                        "planner_power": planner_power,
                        "difference": planner_power - fresh_power,
                        "gated": gated,
                        "passed": not gated or abs(planner_power - fresh_power) <= TOLERANCE,
                        "repetitions": REPS,
                        "wall_seconds": seconds,
                    }
                )
            print(
                f"rho {rho} cycles {cycles} effect {effect}: "
                + ", ".join(
                    f"{r['arm']} {r['planner_power']:.3f}/{r['fresh_power']:.3f}"
                    for r in records[-3:]
                ),
                file=sys.stderr,
                flush=True,
            )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rho", type=float, nargs="+", default=list(RHOS))
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("output file already exists; use a new path to preserve prior evidence")
    records = [record for rho in args.rho for record in run_rho(rho)]
    verdicts = {str(rho): all(r["passed"] for r in records if r["rho"] == rho) for rho in args.rho}
    args.out.write_text(
        json.dumps({"passed": verdicts, "records": records}, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(verdicts), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
