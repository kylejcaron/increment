"""Numeric snapshot of the public behaviour of switchback sizing by simulation in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/sbplan_sim_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. The feature is sizing a switchback from a pilot alone: the two pilot baselines
(``SwitchbackTrajectoryBaseline``, ``SwitchbackConversionBaseline``), the simulated grid
(``switchback_profile_plan``) and the two-stage searches that
``switchback_required_blocks_or_units`` and ``switchback_minimum_detectable_effect`` run for a
pilot baseline. The closed forms, the schedule checks and the unit-cycle bounds are recorded
by another script. Recording, comparing and the command line are shared with the other
reference scripts: ``_record.py`` beside this file.

    python sbplan_sim_old.py write <path.json>      record every call's public output
    python sbplan_sim_old.py compare <path>         recompute and print every difference; exit 1 if any
    python sbplan_sim_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests.

Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.frame``, ``increment.power`` and ``increment.workflows``. Inputs are literal or
derived from ``jitter``, a pure function of integers; nothing touches the network, a clock or
a warehouse. Every simulated number depends on a seed: the grid's is its public ``seed``
argument, the searches' is fixed inside the package and has no public argument.

Where a result carries the baseline it was given, ``told`` records that as a marker
instead of repeating the baseline; the baselines themselves are recorded in the
``baseline.*`` calls. Each immediately-called lambda in a loop is marked for the linter.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from increment import (
    AnalysisPlan,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    Randomized,
    draw_switchback_schedule,
    from_switchback_frame,
    run,
)
from increment.estimators import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)
from increment.frame import from_switchback_panel
from increment.power import (
    SwitchbackBaseline,
    SwitchbackConversionBaseline,
    SwitchbackPowerResult,
    SwitchbackProfilePlan,
    SwitchbackTrajectoryBaseline,
    switchback_achieved_power,
    switchback_minimum_detectable_effect,
    switchback_profile_plan,
    switchback_required_blocks_or_units,
    switchback_schedule_refusal_probability,
)
from increment.workflows import planning_baseline

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

size = switchback_required_blocks_or_units
smallest = switchback_minimum_detectable_effect
grid = switchback_profile_plan

GIVEN = "<the baseline given>"


# --------------------------------------------------------------------------------------
# Recording helpers
# --------------------------------------------------------------------------------------


def told(thunk: Callable[[], Any], baseline: Any = None) -> Any:
    """A result with every field; a baseline equal to the one given is recorded as ``GIVEN``."""

    def run_it() -> Any:
        result = thunk()
        out = norm(result)
        if isinstance(out, dict) and "baseline" in out and result.baseline == baseline:
            out["baseline"] = GIVEN
        return out

    return attempt(run_it)


def each(thunks: Mapping[str, Callable[[], Any]], baseline: Any = None) -> dict[str, Any]:
    """Named sub-results of one call, each recorded on its own."""
    return {name: told(thunk, baseline) for name, thunk in thunks.items()}


def selections(plan: Any) -> dict[str, Any]:
    """What a grid answers: the first size per effect and the first effect per size."""
    arms = [None, *plan.arms] if len(plan.arms) > 1 else [None]
    label = {None: "<every arm>"}
    return {
        "grid_size": {
            f"{d!r}:{label.get(a, a)}": attempt(lambda d=d, a=a: plan.grid_size(d, arm=a))
            for d in plan.effects
            for a in arms
        },
        "grid_mde": {
            f"{n}:{label.get(a, a)}": attempt(lambda n=n, a=a: plan.grid_mde(n, arm=a))
            for n in plan.sizes
            for a in arms
        },
    }


def curve(baseline: Any, plan: Any = None, *, points: bool = False, **options: Any) -> Any:
    """A simulated grid as recorded: its fields, its rows as a frame and its selections."""

    def read() -> Any:
        result = grid(baseline, plan, **options)
        out = norm(result)
        if result.baseline == baseline:
            out["baseline"] = GIVEN
        out["arms"] = norm(result.arms)
        out["frame"] = norm(result.to_frame(backend="polars"))
        out.update(selections(result))
        if points:
            out["grid_points"] = {
                arm: attempt(lambda arm=arm: result.grid_points(arm)) for arm in result.arms
            }
        return out

    return attempt(read)


# --------------------------------------------------------------------------------------
# Inputs: designs, and pilots as reduced arrays (unit by cycle by position)
# --------------------------------------------------------------------------------------


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def window(washout: int = 1, observation: int = 1) -> Any:
    return SwitchbackWindow(washout_steps=washout, observation_steps=observation)


def fixed(periods: int, treated: Any, grain: str) -> Any:
    """``treated`` of ``periods`` positions per cycle: an integer, or a count per treatment arm."""
    return SwitchbackAssignment(
        periods_per_cycle=periods,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        window=window(),
    )


def paired(p_ct: float, *, shared: bool) -> Any:
    """A CT or TC order per unit-cycle, or one per block for the whole roster."""
    order = SharedScheduleOrder if shared else IndependentBernoulliOrder
    return SwitchbackAssignment(sequence=order(probability_ct=p_ct), window=window())


def coin(grain: str) -> Any:
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit=grain),
        window=window(0, 1),
    )


def roster(units: int) -> tuple[str, ...]:
    """Sorted unit names; two digits unless the roster needs more."""
    width = max(2, len(str(units - 1)))
    return tuple(f"u{unit:0{width}d}" for unit in range(units))


def several(assignment: Any) -> bool:
    counts = getattr(getattr(assignment, "sequence", None), "treated_periods", None)
    return isinstance(counts, dict) and len(counts) > 1


def labels(
    assignment: Any,
    units: int,
    cycles: int,
    *,
    control: str = "control",
    treatment: str = "treatment",
    salt: int = 0,
) -> list[list[tuple[str, ...]]]:
    """The arm at each unit, cycle and position: one arrangement per unit-cycle, or per cycle
    for the whole roster on a shared schedule."""
    seq = assignment.sequence
    shared = seq.independence_unit == "shared_block"
    k = assignment.periods_per_cycle
    out = []
    for unit in range(units):
        rows = []
        for cycle in range(cycles):
            who = 0 if shared else unit + 1
            if seq.scheme == "fixed_count":
                counts = seq.treated_periods
                counts = counts if isinstance(counts, dict) else {treatment: counts}
                pattern = [arm for arm, m in sorted(counts.items()) for _ in range(m)]
                pattern = [control] * (k - len(pattern)) + pattern
                order = sorted(range(k), key=lambda pos: jitter(salt, who, cycle, pos))
                row = [control] * k
                for slot, arm in zip(order, pattern, strict=True):
                    row[slot] = arm
            else:
                ct = jitter(salt, who, cycle) < seq.probability_ct
                row = [control, treatment] if ct else [treatment, control]
            rows.append(tuple(row))
        out.append(rows)
    return out


def level(unit: int, cycle: int, position: int, salt: int = 0) -> int:
    """An untreated retained-window total: store, cycle and position levels plus noise."""
    return (
        10 + 3 * unit + cycle % 5 + 2 * position + round(8 * jitter(salt, 7, unit, cycle, position))
    )


def totals(
    arms: list[list[tuple[str, ...]]],
    shifts: Mapping[str, Any],
    *,
    salt: int = 0,
    scale: Any = 1,
    offset: Any = 0,
) -> list[list[list[Any]]]:
    return [
        [
            [
                offset + scale * (level(u, c, p, salt) + shifts.get(arm, 0))
                for p, arm in enumerate(row)
            ]
            for c, row in enumerate(rows)
        ]
        for u, rows in enumerate(arms)
    ]


def events(
    arms: list[list[tuple[str, ...]]], risks: Mapping[str, float], *, salt: int = 0
) -> list[list[list[int]]]:
    return [
        [
            [int(jitter(salt, 9, u, c, p) < risks[arm]) for p, arm in enumerate(row)]
            for c, row in enumerate(rows)
        ]
        for u, rows in enumerate(arms)
    ]


def masks(arms: list[list[tuple[str, ...]]], assignment: Any, treatment: str = "treatment") -> Any:
    """Zero/one indicators of the treated positions: one array, or one per treatment arm."""

    def mask(name: str) -> list[list[list[int]]]:
        return [[[int(arm == name) for arm in row] for row in rows] for rows in arms]

    if several(assignment):
        return {name: mask(name) for name in sorted(assignment.sequence.treated_periods)}
    return mask(treatment)


def reference(assignment: Any, shifts: Mapping[str, Any], treatment: str) -> Any:
    """The fitted shift handed to ``from_pilot``: the true shift, per arm for several arms."""
    if several(assignment):
        return {
            arm: float(shifts.get(arm, 0)) for arm in sorted(assignment.sequence.treated_periods)
        }
    return float(shifts.get(treatment, 0))


def trajectory(
    assignment: Any,
    units: int,
    cycles: int,
    shifts: Mapping[str, Any] | None = None,
    *,
    control: str = "control",
    treatment: str = "treatment",
    salt: int = 0,
    **scaling: Any,
) -> Any:
    """A mean pilot through ``SwitchbackTrajectoryBaseline.from_pilot``."""
    shifts = {treatment: 2} if shifts is None else shifts
    arms = labels(assignment, units, cycles, control=control, treatment=treatment, salt=salt)
    return SwitchbackTrajectoryBaseline.from_pilot(
        assignment=assignment,
        metric="orders",
        control_group=control,
        treatment_group=treatment,
        roster=roster(units),
        observed=totals(arms, shifts, salt=salt, **scaling),
        treated=masks(arms, assignment, treatment),
        delta_ref=reference(assignment, shifts, treatment),
    )


def conversion(
    assignment: Any,
    units: int,
    cycles: int,
    risks: Mapping[str, float] | None = None,
    *,
    control: str = "control",
    treatment: str = "treatment",
    salt: int = 0,
) -> Any:
    """A conversion pilot through ``SwitchbackConversionBaseline.from_pilot``."""
    risks = {control: 0.4, treatment: 0.6} if risks is None else risks
    arms = labels(assignment, units, cycles, control=control, treatment=treatment, salt=salt)
    return SwitchbackConversionBaseline.from_pilot(
        assignment=assignment,
        metric="converted",
        control_group=control,
        treatment_group=treatment,
        roster=roster(units),
        observed=events(arms, risks, salt=salt),
        treated=masks(arms, assignment, treatment),
        delta_ref=reference(assignment, {}, treatment),
    )


def specified(assignment: Any, units: int, cycles: int, *, salt: int = 0, **fields: Any) -> Any:
    """Hand-built untreated profiles: unit by cycle by position, or block by roster by position."""
    shared = assignment.sequence.independence_unit == "shared_block"
    outer, inner = (cycles, units) if shared else (units, cycles)
    options = {
        "assignment": assignment,
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "roster": roster(units),
        "cycles_per_unit": cycles,
        "profiles": [
            [
                [level(i, j, p, salt) for p in range(assignment.periods_per_cycle)]
                for j in range(inner)
            ]
            for i in range(outer)
        ],
        **fields,
    }
    return SwitchbackTrajectoryBaseline(**options)


def declared_risk(assignment: Any, units: int, cycles: int, risk: float, **fields: Any) -> Any:
    """A conversion baseline with the untreated risk stated, not estimated."""
    options = {
        "assignment": assignment,
        "metric": "converted",
        "control_group": "control",
        "treatment_group": "treatment",
        "roster": roster(units),
        "cycles_per_unit": cycles,
        "untreated_risk": risk,
        **fields,
    }
    return SwitchbackConversionBaseline(**options)


ORDERS = AnalysisPlan(primary=["orders"])
CONVERTED = AnalysisPlan(primary=["converted"])
CONVERSION = [MetricSpec(name="converted", type="conversion")]
ABC = {"control": "A", "treatment": "B"}


def unit_pilot() -> Any:
    """Six stores by five cycles, two of four positions treated, a draw per store-cycle."""
    return trajectory(fixed(4, 2, "unit_cycle"), 6, 5)


def shared_pilot() -> Any:
    """Three stores sharing twelve blocks, one of three positions treated."""
    return trajectory(fixed(3, 1, "shared_block"), 3, 12)


def several_unit_pilot() -> Any:
    """Control A and arms B and C, one position each of four, five stores by six cycles."""
    return trajectory(fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 5, 6, {"B": 2, "C": -1}, **ABC)


def several_shared_pilot() -> Any:
    """Control A, arm B twice and arm C once in five positions, three stores sharing 14 blocks."""
    return trajectory(fixed(5, {"B": 2, "C": 1}, "shared_block"), 3, 14, {"B": 2, "C": 3}, **ABC)


def conversion_fixed_shared() -> Any:
    return conversion(fixed(4, 2, "shared_block"), 3, 12)


def conversion_fixed_unit() -> Any:
    return conversion(fixed(4, 2, "unit_cycle"), 6, 5)


def conversion_paired_shared() -> Any:
    return conversion(paired(0.8, shared=True), 2, 30)


def conversion_paired_unit() -> Any:
    return conversion(paired(0.7, shared=False), 12, 3)


def conversion_several_unit() -> Any:
    risks = {"A": 0.3, "B": 0.5, "C": 0.6}
    return conversion(fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 5, 6, risks, **ABC)


def conversion_several_shared() -> Any:
    risks = {"A": 0.3, "B": 0.5, "C": 0.6}
    return conversion(fixed(5, {"B": 2, "C": 1}, "shared_block"), 3, 14, risks, **ABC)


def short_shared() -> Any:
    """Two hand-built shared blocks: the block search stops at sixteen."""
    return specified(fixed(3, 1, "shared_block"), 3, 2)


# --------------------------------------------------------------------------------------
# Inputs: pilots as dataframes, read back with planning_baseline
# --------------------------------------------------------------------------------------

ROLES = {"unit": "unit", "cycle": "cycle", "period": "period", "step": "step", "group": "group"}


def frame_rows(
    arms: list[list[tuple[str, ...]]],
    shifts: Mapping[str, Any],
    risks: Mapping[str, float],
    *,
    salt: int = 0,
) -> list[dict[str, Any]]:
    """Two steps per period: a washout step that must not count, then the retained step."""
    orders, converted = totals(arms, shifts, salt=salt), events(arms, risks, salt=salt)
    return [
        {
            "unit": f"u{u:02d}",
            "cycle": c,
            "period": p,
            "step": step,
            "group": arm,
            "orders": orders[u][c][p] if step else 999,
            "converted": bool(converted[u][c][p]) if step else True,
        }
        for u, rows in enumerate(arms)
        for c, row in enumerate(rows)
        for p, arm in enumerate(row)
        for step in range(2)
    ]


BOTH = [MetricSpec(name="orders"), MetricSpec(name="converted", type="conversion")]


def bind(rows: Any, assignment: Any, design: Any, **binding: Any) -> tuple[Any, Any]:
    return from_switchback_frame(
        rows,
        **ROLES,
        metrics=BOTH,
        identification=design,
        assignment=assignment,
        plan=AnalysisPlan(primary=["orders", "converted"]),
        **binding,
    )


def pilots_from(rows: Any, assignment: Any, design: Any) -> dict[str, Any]:
    """Both metrics' planning baselines from one bound frame."""
    experiment, reader = bind(rows, assignment, design)
    with reader:
        return {
            name: attempt(lambda name=name: planning_baseline(experiment, reader, name))
            for name in ("orders", "converted")
        }


def allocation(treated: float, control: str = "control", treatment: str = "treatment") -> Any:
    return Randomized(control_group=control, allocation={control: 1 - treated, treatment: treated})


UNIT_SHIFTS, UNIT_RISKS = {"treatment": 2}, {"control": 0.4, "treatment": 0.6}


def unit_frame_case() -> tuple[Any, list[list[tuple[str, ...]]], Any]:
    assignment = fixed(4, 2, "unit_cycle")
    return assignment, labels(assignment, 6, 5), allocation(0.5)


# --------------------------------------------------------------------------------------
# Documented examples (docs/guides/switchback.md, docs/guides/power-analysis.md,
# docs/reference/planning-methods.md)
# --------------------------------------------------------------------------------------

STORES = ("north", "south")
DOC_BLOCKS = 48
DOC_ASSIGNMENT = fixed(5, 4, "shared_block")
DOC_DESIGN = Randomized(control_group="control", allocation={"control": 0.2, "treatment": 0.8})
DOC_METRICS = [
    MetricSpec(name="orders", preferred_direction="increase"),
    MetricSpec(
        name="adjusted_orders",
        value_column="orders",
        decision_method=Method.cuped(covariates="forecast"),
    ),
    MetricSpec(name="refund_per_return", type="ratio", numerator="refund", denominator="returns"),
]
DOC_PLAN = AnalysisPlan(primary=[m.name for m in DOC_METRICS], alternative="two-sided", alpha=0.05)
STORE_COLUMNS = {"unit": "store", "cycle": "block", "period": "position", "group": "arm"}


def doc_binding() -> tuple[Any, Any]:
    """The guide's 80% treatment pilot: two stores sharing 48 drawn blocks, three metrics."""
    schedule = draw_switchback_schedule(
        DOC_ASSIGNMENT, DOC_DESIGN, units=STORES, cycles=DOC_BLOCKS, seed=29, **STORE_COLUMNS,
        backend="polars",
    )  # fmt: skip
    forecasts = pl.DataFrame(
        [
            {
                "store": store,
                "block": block,
                "position": pos,
                "forecast": 40 + 3 * i + 2 * pos,
                "forecast_at": date(2025, 1, 1),
                "assigned_at": date(2025, 1, 2),
            }
            for i, store in enumerate(STORES)
            for block in range(DOC_BLOCKS)
            for pos in range(5)
        ]
    )
    keys = ["store", "block", "position"]
    records = []
    for row in schedule.assignments.join(forecasts, on=keys).iter_rows(named=True):
        treated = row["arm"] == "treatment"
        noise = (row["block"] + 2 * row["position"]) % 7 - 3
        returns = int(not treated)
        records.append(
            {
                **{key: row[key] for key in keys},
                "step": 1,
                "orders": row["forecast"] + noise + 2 * treated,
                "returns": returns,
                "refund": 12 * returns,
            }
        )
    return from_switchback_frame(
        pl.DataFrame(records),
        step="step",
        metrics=DOC_METRICS,
        identification=DOC_DESIGN,
        assignment=DOC_ASSIGNMENT,
        plan=DOC_PLAN,
        schedule=schedule,
        pre_assignment_forecasts=forecasts,
    )


def doc_pilot() -> Any:
    experiment, reader = doc_binding()
    with reader:
        return planning_baseline(experiment, reader, "orders")


SEVERAL = fixed(6, {"B": 2, "C": 2}, "unit_cycle")
SEVERAL_PLAN = AnalysisPlan(primary=["orders"], alpha=0.05)


def doc_several_pilot() -> Any:
    """The guide's three-arm pilot: four stores by 14 blocks, two of six positions per arm."""
    arms, effect = ("A", "A", "B", "B", "C", "C"), {"A": 0.0, "B": 2.0, "C": 4.0}
    rows = [
        {
            "store": f"store_{store}",
            "block": block,
            "position": position,
            "step": step,
            "arm": arms[(position + block + store) % 6],
            "orders": 10.0
            + position
            + block
            + store
            + effect[arms[(position + block + store) % 6]]
            + step,
        }
        for store in range(4)
        for block in range(14)
        for position in range(6)
        for step in range(2)
    ]
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        **STORE_COLUMNS,
        step="step",
        metrics=[MetricSpec(name="orders")],
        identification=Randomized(control_group="A"),
        assignment=SEVERAL,
        plan=SEVERAL_PLAN,
    )
    with reader:
        return planning_baseline(experiment, reader, "orders")


def doc_history_pilot() -> Any:
    """The guide's untreated history on a 30-minute calendar, drawn under the planned law."""
    assignment = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
        window=window(),
        calendar=SwitchbackCalendar(
            start=datetime(2026, 1, 5, 8, 0, tzinfo=ZoneInfo("America/Los_Angeles")),
            step=timedelta(minutes=30),
        ),
    )
    schedule = draw_switchback_schedule(
        assignment, DOC_DESIGN, units=STORES, cycles=28, seed=31, **STORE_COLUMNS, backend="polars"
    )
    history = schedule.assignments.select(
        "store",
        "block",
        "position",
        "arm",
        ordered_at=pl.col("period_start") + pl.duration(minutes=40),
        orders=40 + pl.col("block") % 7 + 2 * pl.col("position") % 3,
    )
    experiment, reader = from_switchback_frame(
        history,
        **STORE_COLUMNS,
        timestamp="ordered_at",
        metrics=[DOC_METRICS[0]],
        plan=AnalysisPlan(primary="orders", alternative="two-sided", alpha=0.05),
        schedule=schedule,
    )
    with reader:
        return planning_baseline(experiment, reader, "orders")


def doc_delivery() -> Any:
    """The power guide's depots: on-time delivery in 60% of control windows, CT at 80%."""
    return SwitchbackConversionBaseline(
        assignment=SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.8),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3),
        ),
        metric="on_time",
        control_group="control",
        treatment_group="treatment",
        roster=("east", "west"),
        cycles_per_unit=1,
        untreated_risk=0.60,
    )


@call("doc.size_from_pilot", "Guide: blocks needed and detectable effect from the orders pilot")
def _() -> Any:
    experiment, reader = doc_binding()
    with reader:
        results = attempt(lambda: run(experiment, reader).readout().to_frame(backend="polars"))
        pilot = planning_baseline(experiment, reader, "orders")
    needed = size(6.0, pilot, DOC_PLAN, metrics=DOC_METRICS)
    detectable = smallest(48, pilot, DOC_PLAN, metrics=DOC_METRICS)
    return {
        "readout": results,
        "pilot": norm(pilot),
        "needed": told(lambda: needed, pilot),
        "needed_printed": str(needed),
        "detectable": told(lambda: detectable, pilot),
        "detectable_printed": str(detectable),
    }


@call("doc.size_by_stores_or_duration", "Guide: three arms sized by stores, by blocks, by effect")
def _() -> Any:
    pilot = doc_several_pilot()
    by_stores = size(0.5, pilot, SEVERAL_PLAN)
    return {
        "pilot": norm(pilot),
        "by_stores_printed": str(by_stores),
        **each(
            {
                "by_stores": lambda: by_stores,
                "with_eight_stores": lambda: size(0.5, pilot, SEVERAL_PLAN, units=8),
                "with_28_blocks": lambda: size(0.5, pilot, SEVERAL_PLAN, cycles=28),
                "smallest": lambda: smallest(8, pilot, SEVERAL_PLAN, cycles=28),
            },
            pilot,
        ),
    }


@call("doc.size_several_arms", "Guide: an effect per arm, one named arm, each pair's refusal")
def _() -> Any:
    pilot = doc_several_pilot()
    return {
        **each(
            {
                "per_arm": lambda: size({"B": 0.5, "C": 1.0}, pilot, SEVERAL_PLAN),
                "only_c": lambda: size(1.0, pilot, SEVERAL_PLAN, arm="C"),
            },
            pilot,
        ),
        # The guide reads each pair's schedule refusal at the pilot's own cycle count.
        "refusal": {
            f"{n}:{arm}": attempt(
                lambda n=n, arm=arm: switchback_schedule_refusal_probability(
                    SEVERAL, n, cycles_per_unit=pilot.cycles_per_unit, arm=arm
                )
            )
            for n in (4, 8, 16)
            for arm in ("B", "C")
        },
    }


@call("doc.power_curve", "Guide: a simulated grid for three arms, 28 blocks per store")
def _() -> Any:
    pilot = doc_several_pilot()
    return curve(
        pilot,
        SEVERAL_PLAN,
        points=True,
        sizes=(4, 8, 16),
        effects=(0.25, 0.5),
        cycles=28,
        repetitions=512,
        seed=7,
    )


@call("doc.size_from_history", "Guide: blocks needed from untreated history on a calendar")
def _() -> Any:
    pilot = doc_history_pilot()
    return {
        "pilot": norm(pilot),
        "needed": told(lambda: size(6.0, pilot, DOC_PLAN, metrics=DOC_METRICS), pilot),
    }


@call("doc.delivery_conversion", "Power guide: depots' on-time rate, +10 points, CT at 80%")
def _() -> Any:
    return curve(
        doc_delivery(),
        AnalysisPlan(primary=["on_time"], alternative="greater", alpha=0.05),
        metrics=[MetricSpec(name="on_time", type="conversion", preferred_direction="increase")],
        sizes=(32, 96, 192),
        effects=(0.10,),
        target_power=0.8,
        repetitions=512,
        seed=37,
    )


@call("doc.five_blocks_one_control", "Reference: five blocks with one control position of five")
def _() -> Any:
    """Position support needs five distinct control positions, 120 / 3125 of the draws."""
    pilot = doc_pilot()
    return curve(
        pilot, DOC_PLAN, metrics=DOC_METRICS, sizes=(5,), effects=(6.0, 60.0), repetitions=3125
    )


# --------------------------------------------------------------------------------------
# Baselines: every way a pilot comes in
# --------------------------------------------------------------------------------------


@call("baseline.trajectory_from_pilot", "from_pilot for a mean: each fixed-count law and grain")
def _() -> Any:
    return {
        "unit": attempt(unit_pilot),
        "shared": attempt(shared_pilot),
        "several_unit": attempt(several_unit_pilot),
        "several_shared": attempt(several_shared_pilot),
        "one_named_arm": attempt(
            lambda: trajectory(fixed(4, {"B": 2}, "unit_cycle"), 4, 3, {"B": 2}, **ABC)
        ),
        "grains": {
            name: attempt(lambda pilot=pilot: pilot().planning_grain)
            for name, pilot in (("unit", unit_pilot), ("shared", shared_pilot))
        },
    }


@call("baseline.conversion_from_pilot", "from_pilot for a conversion: fixed-count and paired laws")
def _() -> Any:
    return {
        "fixed_shared": attempt(conversion_fixed_shared),
        "fixed_unit": attempt(conversion_fixed_unit),
        "paired_shared_p80": attempt(conversion_paired_shared),
        "paired_unit_p70": attempt(conversion_paired_unit),
        "paired_unit_p50": attempt(lambda: conversion(paired(0.5, shared=False), 12, 3)),
        "several_unit": attempt(conversion_several_unit),
        "several_shared": attempt(conversion_several_shared),
        "no_control_events": attempt(
            lambda: conversion(fixed(4, 2, "unit_cycle"), 6, 5, {"control": 0.0, "treatment": 1.0})
        ),
        "every_control_event": attempt(
            lambda: conversion(fixed(4, 2, "unit_cycle"), 6, 5, {"control": 1.0, "treatment": 0.0})
        ),
    }


@call("baseline.specified", "Hand-built baselines: profiles and risks stated, not estimated")
def _() -> Any:
    unit, shared = fixed(4, 2, "unit_cycle"), fixed(3, 1, "shared_block")
    return {
        "trajectory_unit": attempt(lambda: specified(unit, 3, 2)),
        "trajectory_shared": attempt(lambda: specified(shared, 3, 2)),
        "trajectory_several": attempt(
            lambda: specified(
                fixed(4, {"B": 1, "C": 1}, "unit_cycle"),
                3,
                2,
                control_group="A",
                treatment_group="B",
                delta_ref={"B": 1.0, "C": 2.0},
            )
        ),
        "profile_value_kinds": attempt(
            lambda: SwitchbackTrajectoryBaseline(
                assignment=fixed(3, 1, "unit_cycle"),
                metric="orders",
                control_group="control",
                treatment_group="treatment",
                roster=("a", "b"),
                cycles_per_unit=1,
                profiles=[[[1, 2.5, "7/3"]], [[Fraction(1, 3), Decimal("0.1"), 2**70]]],
                delta_ref=1,
            )
        ),
        "conversion_each_law": {
            name: attempt(lambda design=design: declared_risk(design, 2, 3, 0.25))
            for name, design in (
                ("fixed_unit", unit),
                ("fixed_shared", shared),
                ("paired_unit", paired(0.5, shared=False)),
                ("paired_shared", paired(0.3, shared=True)),
                ("several", fixed(4, {"B": 1, "C": 1}, "unit_cycle")),
                ("coin_unit", coin("unit_cycle")),
                ("coin_shared", coin("shared_block")),
            )
        },
        "risk_ends": {
            repr(risk): attempt(lambda risk=risk: declared_risk(unit, 2, 3, risk).untreated_risk)
            for risk in (0, 1, 0.0, 1.0, 5e-324)
        },
    }


@call("baseline.frame_paths", "One pilot through the frame, the panel source and from_pilot")
def _() -> Any:
    """Supported ingress for a pilot: ``from_switchback_frame`` with ``planning_baseline``, and
    ``increment.frame.from_switchback_panel``; ``from_pilot`` takes the same reduced arrays."""
    assignment, arms, design = unit_frame_case()
    rows = frame_rows(arms, UNIT_SHIFTS, UNIT_RISKS)
    frame = pilots_from(pl.DataFrame(rows), assignment, design)
    source = from_switchback_panel(
        pl.DataFrame(rows), **ROLES, metrics=BOTH, identification=design, assignment=assignment
    )
    panel = {
        spec.name: attempt(lambda spec=spec: source.planning_baseline(spec))
        for spec in source.metrics
    }
    orders = source.metrics[0]
    fitted = {
        name: planning_baseline(*bind(pl.DataFrame(rows), assignment, design), name).delta_ref
        for name in ("orders", "converted")
    }
    arrays = {
        "orders": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=assignment,
                metric="orders",
                control_group="control",
                treatment_group="treatment",
                roster=roster(6),
                observed=totals(arms, UNIT_SHIFTS),
                treated=masks(arms, assignment),
                delta_ref=fitted["orders"],
            )
        ),
        "converted": attempt(
            lambda: SwitchbackConversionBaseline.from_pilot(
                assignment=assignment,
                metric="converted",
                control_group="control",
                treatment_group="treatment",
                roster=roster(6),
                observed=events(arms, UNIT_RISKS),
                treated=masks(arms, assignment),
                delta_ref=fitted["converted"],
            )
        ),
    }
    return {
        "frame": frame,
        "panel_equals_frame": {name: panel[name] == frame[name] for name in frame},
        "arrays_equal_frame": {name: arrays[name] == frame[name] for name in frame},
        "panel_delta_ref": {
            repr(shift): attempt(
                lambda shift=shift: source.planning_baseline(orders, delta_ref=shift)
            )
            for shift in (0.0, 3.5)
        },
        "panel_delta_ref_non_finite": attempt(
            lambda: source.planning_baseline(orders, delta_ref=math.inf)
        ),
    }


@call("baseline.frame_laws", "planning_baseline on frames: shared, paired and several-arm pilots")
def _() -> Any:
    out: dict[str, Any] = {}
    cases = {
        "fixed_shared": (fixed(4, 2, "shared_block"), 3, 12, allocation(0.5), {}),
        "paired_unit_p70": (paired(0.7, shared=False), 12, 3, allocation(0.5), {}),
        "paired_shared_p80": (paired(0.8, shared=True), 2, 30, allocation(0.5), {}),
        "several_unit": (
            fixed(4, {"B": 1, "C": 1}, "unit_cycle"),
            5,
            6,
            Randomized(control_group="A"),
            ABC,
        ),
        "several_shared": (
            fixed(5, {"B": 2, "C": 1}, "shared_block"),
            3,
            14,
            Randomized(control_group="A"),
            ABC,
        ),
    }
    for name, (assignment, units, cycles, design, names) in cases.items():
        arms = labels(assignment, units, cycles, **names)
        shifts = {"B": 2, "C": -1} if names else UNIT_SHIFTS
        risks = {"A": 0.3, "B": 0.5, "C": 0.6} if names else UNIT_RISKS
        out[name] = pilots_from(pl.DataFrame(frame_rows(arms, shifts, risks)), assignment, design)
    return out


@call("path.several_arms_panel", "Several arms sized from a dataframe pilot, frame and panel")
def _() -> Any:
    """The entry-point table's supported cell: a several-arm dataframe pilot, one grid per arm."""
    assignment = fixed(4, {"B": 1, "C": 1}, "unit_cycle")
    design = Randomized(control_group="A")
    rows = frame_rows(
        labels(assignment, 5, 6, **ABC), {"B": 2, "C": -1}, {"A": 0.3, "B": 0.5, "C": 0.6}
    )
    source = from_switchback_panel(
        pl.DataFrame(rows), **ROLES, metrics=BOTH, identification=design, assignment=assignment
    )
    panel = {spec.name: source.planning_baseline(spec) for spec in source.metrics}
    frame = pilots_from(pl.DataFrame(rows), assignment, design)
    options = {"sizes": (6, 12), "repetitions": 128, "seed": 3}
    return {
        "panel_equals_frame": {name: norm(panel[name]) == frame[name] for name in frame},
        "orders": curve(panel["orders"], ORDERS, points=True, effects=(1.0, 2.0), **options),
        "converted": curve(
            panel["converted"], CONVERTED, metrics=CONVERSION, effects=(0.2,), **options
        ),
        "orders_size": told(lambda: size(2.0, panel["orders"], ORDERS), panel["orders"]),
        "panel_delta_ref": attempt(
            lambda: source.planning_baseline(source.metrics[0], delta_ref=0.5).delta_ref
        ),
    }


@call("baseline.frame_unsupported", "Pilots with no simulation model: ratio, adjusted, one unit")
def _() -> Any:
    assignment, arms, design = unit_frame_case()
    rows = [
        {**row, "visits": 3 + row["period"], "forecast": row["orders"] - 1}
        for row in frame_rows(arms, UNIT_SHIFTS, UNIT_RISKS)
    ]
    forecasts = pl.DataFrame(
        [
            {
                "unit": row["unit"],
                "cycle": row["cycle"],
                "period": row["period"],
                "forecast": 10 + row["period"],
                "forecast_at": date(2025, 1, 1),
                "assigned_at": date(2025, 1, 2),
            }
            for row in rows
            if row["step"]
        ]
    )
    metrics = [
        MetricSpec(name="per_visit", type="ratio", numerator="orders", denominator="visits"),
        MetricSpec(
            name="adjusted",
            value_column="orders",
            decision_method=Method.cuped(covariates="forecast"),
        ),
    ]
    experiment, reader = from_switchback_frame(
        pl.DataFrame([{k: v for k, v in row.items() if k != "forecast"} for row in rows]),
        **ROLES,
        metrics=metrics,
        identification=design,
        assignment=assignment,
        pre_assignment_forecasts=forecasts,
    )
    one_unit = [row for row in frame_rows(arms, UNIT_SHIFTS, UNIT_RISKS) if row["unit"] == "u00"]
    missing = [
        {**row, "orders": None if (row["unit"], row["cycle"], row["period"]) == ("u01", 2, 1) else row["orders"]}
        for row in frame_rows(arms, UNIT_SHIFTS, UNIT_RISKS)
    ]  # fmt: skip
    with reader:
        out = {
            name: attempt(lambda name=name: planning_baseline(experiment, reader, name))
            for name in ("per_visit", "adjusted", "undeclared")
        }
    out["one_unit"] = attempt(lambda: pilots_from(pl.DataFrame(one_unit), assignment, design))
    out["missing_response"] = attempt(
        lambda: pilots_from(pl.DataFrame(missing), assignment, design)
    )
    return out


@call("backend.pilot_frames", "The same pilot bound from polars, pandas and pyarrow frames")
def _() -> Any:
    assignment, arms, design = unit_frame_case()
    rows = frame_rows(arms, UNIT_SHIFTS, UNIT_RISKS)
    read = {
        "polars": pilots_from(pl.DataFrame(rows), assignment, design),
        "pandas": pilots_from(pd.DataFrame(rows), assignment, design),
        "pyarrow": pilots_from(pa.Table.from_pylist(rows), assignment, design),
    }
    return {
        "polars": read["polars"],
        "pandas_equal": read["pandas"] == read["polars"],
        "pyarrow_equal": read["pyarrow"] == read["polars"],
    }


@call("backend.grid_frames", "A grid's rows returned as polars, pandas, pyarrow and the default")
def _() -> Any:
    pilot = several_unit_pilot()
    plan = grid(pilot, sizes=(4, 8), effects=(1.0, 2.0), repetitions=128, seed=3)
    out: dict[str, Any] = {}
    for backend in ("polars", "pandas", "pyarrow", None):
        name = "default" if backend is None else backend
        out[name] = attempt(lambda backend=backend: plan.to_frame(backend=backend))
        out[f"{name}_type"] = attempt(
            lambda backend=backend: (
                type(plan.to_frame(backend=backend)).__module__.split(".")[0]
                + "."
                + type(plan.to_frame(backend=backend)).__name__
            )
        )
    out["no_argument"] = attempt(lambda: plan.to_frame())
    out["lazy_only_backend"] = attempt(lambda: plan.to_frame(backend="duckdb"))
    out["unknown_backend"] = attempt(lambda: plan.to_frame(backend="spreadsheet"))
    return out


@call("order.roster_and_rows", "A reordered roster and reordered rows give the same baseline")
def _() -> Any:
    assignment, arms, design = unit_frame_case()
    rows = frame_rows(arms, UNIT_SHIFTS, UNIT_RISKS)
    shuffled = sorted(rows, key=lambda row: jitter(5, row["cycle"], row["period"], row["step"]))
    turned = [5, 2, 0, 4, 1, 3]
    observed, treated = totals(arms, UNIT_SHIFTS), masks(arms, assignment)
    names = roster(6)

    def build(order: Sequence[int]) -> Any:
        return SwitchbackTrajectoryBaseline.from_pilot(
            assignment=assignment,
            metric="orders",
            control_group="control",
            treatment_group="treatment",
            roster=[names[i] for i in order],
            observed=[observed[i] for i in order],
            treated=[treated[i] for i in order],
            delta_ref=2.0,
        )

    straight, reordered = build(range(6)), build(turned)
    block = fixed(3, 1, "shared_block")
    block_arms = labels(block, 3, 12)

    def shared(order: Sequence[int]) -> Any:
        return SwitchbackTrajectoryBaseline.from_pilot(
            assignment=block,
            metric="orders",
            control_group="control",
            treatment_group="treatment",
            roster=[roster(3)[i] for i in order],
            observed=[totals(block_arms, UNIT_SHIFTS)[i] for i in order],
            treated=[masks(block_arms, block)[i] for i in order],
            delta_ref=2.0,
        )

    return {
        "roster_as_given": [names[i] for i in turned],
        "roster_kept": norm(reordered.roster),
        "reordered_equals_sorted": reordered == straight,
        "shared_reordered_equals_sorted": shared([2, 0, 1]) == shared(range(3)),
        "shuffled_rows_equal": pilots_from(pl.DataFrame(shuffled), assignment, design)
        == pilots_from(pl.DataFrame(rows), assignment, design),
        "same_answer": told(lambda: size(1.0, reordered, ORDERS), reordered)
        == told(lambda: size(1.0, straight, ORDERS), straight),
    }


# --------------------------------------------------------------------------------------
# The simulated grid: each design, law and metric kind
# --------------------------------------------------------------------------------------


@call("grid.trajectory_unit", "Mean, a draw per store-cycle, at the pilot's cycles")
def _() -> Any:
    return curve(
        unit_pilot(), ORDERS, points=True, sizes=(4, 8, 22), effects=(0.5, 1.0, 2.0),
        repetitions=512, seed=11,
    )  # fmt: skip


@call("grid.trajectory_unit_cycles", "Mean per store-cycle with more, fewer and the same cycles")
def _() -> Any:
    pilot = unit_pilot()
    options = {"sizes": (6, 12), "effects": (1.0,), "repetitions": 256, "seed": 11}
    return {
        f"cycles={cycles}": curve(pilot, ORDERS, cycles=cycles, **options)
        for cycles in (None, 5, 1, 2, 10, 40)
    }


@call("grid.trajectory_shared", "Mean on a shared schedule: sizes are blocks")
def _() -> Any:
    return curve(
        shared_pilot(), ORDERS, points=True, sizes=(4, 8, 20, 76), effects=(1.0, 2.0, 8.0),
        repetitions=512, seed=11,
    )  # fmt: skip


@call("grid.trajectory_several_unit", "Mean, three arms per store-cycle; one effect list for all")
def _() -> Any:
    pilot = several_unit_pilot()
    return {
        "pilot_cycles": curve(
            pilot,
            ORDERS,
            points=True,
            sizes=(4, 10, 24),
            effects=(1.0, 2.0),
            repetitions=256,
            seed=5,
        ),  # fmt: skip
        "resampled": curve(
            pilot, ORDERS, sizes=(4, 10), effects=(1.0, 2.0), cycles=12, repetitions=256, seed=5
        ),
    }


@call("grid.trajectory_several_shared", "Mean, three arms on a shared schedule, unequal counts")
def _() -> Any:
    return curve(
        several_shared_pilot(), ORDERS, points=True, sizes=(4, 10, 24), effects=(1.0, 3.0),
        repetitions=256, seed=5,
    )  # fmt: skip


@call("grid.effects_per_arm", "Several arms with a separate effect list for each arm")
def _() -> Any:
    pilot = several_unit_pilot()
    options = {"sizes": (6, 12), "repetitions": 256, "seed": 9}
    return {
        "disjoint": curve(pilot, ORDERS, points=True, effects={"B": (1.0,), "C": (-2.0,)}, **options),
        "overlapping": curve(
            pilot, ORDERS, points=True, effects={"B": (2.0, 1.0), "C": (1.0, 3.0)}, **options
        ),
        "same_as_sequence": curve(pilot, ORDERS, effects={"B": (1.0, 2.0), "C": (1.0, 2.0)}, **options)
        == curve(pilot, ORDERS, effects=(1.0, 2.0), **options),
    }  # fmt: skip


@call("grid.many_arrangements", "Four arms in nine positions: schedules drawn one at a time")
def _() -> Any:
    """7,560 arrangements exceed the 4,096 the simulator tabulates."""
    design = fixed(9, {"B": 2, "C": 2, "D": 2}, "unit_cycle")
    names = {"control_group": "A", "treatment_group": "B"}
    shifts = {"B": 1.0, "C": 2.0, "D": 3.0}
    mean = specified(design, 4, 3, delta_ref=shifts, **names)
    rate = declared_risk(design, 4, 3, 0.3, **names)
    options = {"sizes": (3, 6), "repetitions": 64, "seed": 2}
    return {
        "trajectory": curve(mean, ORDERS, effects=(2.0,), **options),
        "conversion": curve(rate, CONVERTED, metrics=CONVERSION, effects=(0.3,), **options),
        "tabulated_2520": curve(
            specified(
                fixed(8, {"B": 2, "C": 2, "D": 2}, "unit_cycle"), 4, 3, delta_ref=shifts, **names
            ),
            ORDERS,
            effects=(2.0,),
            **options,
        ),
        "shared_blocks": curve(
            specified(
                fixed(9, {"B": 2, "C": 2, "D": 2}, "shared_block"), 2, 3, delta_ref=shifts, **names
            ),
            ORDERS,
            effects=(2.0,),
            **options,
        ),
    }


@call("grid.conversion_fixed", "Conversion on fixed-count schedules, per store-cycle and shared")
def _() -> Any:
    options = {"effects": (0.1, 0.2, -0.2), "repetitions": 512, "seed": 13, "metrics": CONVERSION}
    return {
        "unit": curve(conversion_fixed_unit(), CONVERTED, points=True, sizes=(4, 12, 30), **options),
        "shared": curve(conversion_fixed_shared(), CONVERTED, sizes=(4, 20, 40), **options),
        "unit_cycles": curve(
            conversion_fixed_unit(), CONVERTED, sizes=(4, 12), cycles=12, **options
        ),
    }  # fmt: skip


@call("grid.conversion_paired", "Conversion on CT/TC orders: independent at 70%, shared at 80%")
def _() -> Any:
    options = {"effects": (0.2, 0.3), "repetitions": 512, "seed": 13, "metrics": CONVERSION}
    return {
        "unit_p70": curve(conversion_paired_unit(), CONVERTED, points=True, sizes=(4, 30, 60), **options),
        "shared_p80": curve(conversion_paired_shared(), CONVERTED, sizes=(4, 30, 68), **options),
        "unit_p50": curve(
            conversion(paired(0.5, shared=False), 12, 3), CONVERTED, sizes=(4, 30), **options
        ),
        "unit_p70_cycles": curve(
            conversion_paired_unit(), CONVERTED, sizes=(4, 30), cycles=1, **options
        ),
    }  # fmt: skip


@call("grid.conversion_several", "Conversion with three arms: shared effect and one per arm")
def _() -> Any:
    options = {"repetitions": 256, "seed": 13, "metrics": CONVERSION}
    return {
        "unit": curve(
            conversion_several_unit(), CONVERTED, points=True, sizes=(6, 20), effects=(0.2, 0.4),
            **options,
        ),
        "shared": curve(
            conversion_several_shared(), CONVERTED, sizes=(6, 20), effects=(0.2, 0.4), **options
        ),
        "per_arm": curve(
            conversion_several_unit(), CONVERTED, sizes=(6, 20),
            effects={"B": (0.2,), "C": (0.4, -0.2)}, **options,
        ),
    }  # fmt: skip


@call("grid.conversion_risk_ends", "Conversion at risk 0 and 1, and effects that reach 0 or 1")
def _() -> Any:
    unit = fixed(4, 2, "unit_cycle")
    options = {"sizes": (4, 12), "repetitions": 128, "seed": 1, "metrics": CONVERSION}
    return {
        "risk_0_up": curve(declared_risk(unit, 2, 3, 0.0), CONVERTED, effects=(0.0, 0.5, 1.0), **options),
        "risk_1_down": curve(declared_risk(unit, 2, 3, 1.0), CONVERTED, effects=(0.0, -0.5, -1.0), **options),
        "risk_quarter_to_ends": curve(
            declared_risk(unit, 2, 3, 0.25), CONVERTED, effects=(-0.25, 0.75), **options
        ),
        "paired_risk_0": curve(
            declared_risk(paired(0.5, shared=False), 2, 3, 0.0), CONVERTED, effects=(0.0, 1.0),
            **options,
        ),
        "decimal_risk_sum": curve(declared_risk(unit, 2, 3, 0.1), CONVERTED, effects=(0.2, 0.9), **options),
    }  # fmt: skip


# --------------------------------------------------------------------------------------
# The grid's options
# --------------------------------------------------------------------------------------


def one_cell(**options: Any) -> Any:
    """One size and one effect on the per-store-cycle mean pilot."""
    settings = {"sizes": (8,), "effects": (1.0,), "repetitions": 64, **options}
    return curve(unit_pilot(), ORDERS, **settings)


@call("option.target_power", "Grid target power: default, typical, both ends, just outside")
def _() -> Any:
    values = (0.8, 0.9, 5e-324, math.nextafter(1.0, 0.0), 0.0, 1.0, -0.1, 1.5, math.nan, math.inf)
    return {
        "default": one_cell(),
        **{repr(value): one_cell(target_power=value) for value in values},
        "integer_1": one_cell(target_power=1),
        "numpy_half": one_cell(target_power=np.float64(0.5)),
    }


@call("option.mc_error", "Grid Monte Carlo error: alone on one cell, split over a grid, ends")
def _() -> Any:
    values = (
        0.05,
        0.01,
        5e-324,
        1e-300,
        1e-17,
        math.nextafter(1.0, 0.0),
        0.0,
        1.0,
        -0.05,
        math.nan,
    )
    pilot = unit_pilot()
    return {
        **{repr(value): one_cell(mc_error=value) for value in values},
        "split_over_six_cells": curve(
            pilot, ORDERS, sizes=(8, 12, 16), effects=(1.0, 2.0), repetitions=64
        ),
        "split_over_cells_and_arms": curve(
            several_unit_pilot(), ORDERS, sizes=(8, 12), effects=(1.0,), repetitions=64
        ),
    }  # fmt: skip


@call("option.repetitions", "Grid repetitions: default 4,096, typical, one, and outside")
def _() -> Any:
    values = (512, 1, 0, -1, 2**53 + 1, 2.0, True, "64")
    return {
        "default": curve(unit_pilot(), ORDERS, sizes=(8,), effects=(1.0,)),
        **{repr(value): one_cell(repetitions=value) for value in values},
        "numpy_integer": one_cell(repetitions=np.int64(64)),
        # More than one 512-experiment batch, with a last batch that is not full.
        "three_batches": one_cell(repetitions=1100),
    }


@call("option.seed", "Grid seed: the draws for each seed; repeats; outside the range")
def _() -> Any:
    values = (0, 7, 8, 2**63, 2**64 - 1, 2**64, 2**200, -1, True, 1.0, None)
    return {
        **{repr(value): one_cell(seed=value) for value in values},
        "numpy_seed_equals_7": one_cell(seed=np.int64(7)) == one_cell(seed=7),
        "repeat_equal": one_cell(seed=7) == one_cell(seed=7),
        "default_is_0": one_cell() == one_cell(seed=0),
    }


@call("option.seed_stream", "One stream per grid: effects in order given, sizes ascending within")
def _() -> Any:
    pilot = unit_pilot()
    options = {"repetitions": 128, "seed": 21}
    return {
        "grid": curve(pilot, ORDERS, sizes=(12, 6), effects=(2.0, 1.0), **options),
        "first_cell_alone": curve(pilot, ORDERS, sizes=(6,), effects=(2.0,), **options),
        "effects_reversed": curve(pilot, ORDERS, sizes=(6, 12), effects=(1.0, 2.0), **options),
        "conversion_grid": curve(
            conversion_fixed_unit(), CONVERTED, metrics=CONVERSION, sizes=(12, 6),
            effects=(0.2, 0.1), **options,
        ),
    }  # fmt: skip


@call("option.cycles", "Grid cycles: default, the pilot's own, one, many, and outside")
def _() -> Any:
    values = (None, 5, 1, 7, 0, -1, True, 2.0, "5")
    return {
        **{repr(value): one_cell(cycles=value) for value in values},
        "numpy_integer": one_cell(cycles=np.int64(7)) == one_cell(cycles=7),
        "at_window_budget": one_cell(cycles=8192, repetitions=2),
        "past_window_budget": one_cell(cycles=8193, repetitions=2),
        "shared_schedule": curve(shared_pilot(), ORDERS, sizes=(8,), effects=(1.0,), cycles=12),
        "conversion": curve(
            conversion_fixed_unit(), CONVERTED, metrics=CONVERSION, sizes=(8,), effects=(0.2,),
            cycles=3, repetitions=64,
        ),
    }  # fmt: skip


@call("option.sizes", "Grid sizes: order, smallest, numpy integers, and the window budget")
def _() -> Any:
    rate = declared_risk(fixed(4, 2, "unit_cycle"), 2, 1, 0.4)
    block = declared_risk(fixed(4, 2, "shared_block"), 8, 1, 0.4)
    quick = {"metrics": CONVERSION, "effects": (0.1,), "repetitions": 2}
    return {
        "unsorted": one_cell(sizes=(16, 2, 8)),
        "smallest_2": one_cell(sizes=(2,)),
        "numpy_integers": one_cell(sizes=np.array([8, 4])),
        "a_list": one_cell(sizes=[8]),
        "a_range": one_cell(sizes=range(2, 5)),
        "unit_at_budget": curve(rate, CONVERTED, sizes=(65536,), **quick),
        "unit_past_budget": curve(rate, CONVERTED, sizes=(65537,), **quick),
        # A shared conversion block holds roster by positions windows; a trajectory block
        # is its roster average and holds positions only.
        "shared_conversion_at_budget": curve(block, CONVERTED, sizes=(8192,), **quick),
        "shared_conversion_past_budget": curve(block, CONVERTED, sizes=(8193,), **quick),
        "shared_trajectory_at_budget": curve(
            short_shared(), ORDERS, sizes=(87381,), effects=(1.0,), repetitions=2
        ),
        "shared_trajectory_past_budget": curve(
            short_shared(), ORDERS, sizes=(87382,), effects=(1.0,), repetitions=2
        ),
        "several_arms_at_budget": curve(
            declared_risk(fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 2, 1, 0.4,
                          control_group="A", treatment_group="B"),
            CONVERTED, sizes=(32768,), **quick,
        ),
        "several_arms_past_budget": curve(
            declared_risk(fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 2, 1, 0.4,
                          control_group="A", treatment_group="B"),
            CONVERTED, sizes=(32769,), **quick,
        ),
    }  # fmt: skip


@call("option.grid_cells", "Grid cells: 4,096 at most, counting each treatment arm")
def _() -> Any:
    rate = declared_risk(fixed(4, 2, "unit_cycle"), 2, 1, 0.4)
    arms = declared_risk(
        fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 2, 1, 0.4, control_group="A", treatment_group="B"
    )
    quick = {"metrics": CONVERSION, "repetitions": 1}

    def counts(baseline: Any, sizes: Sequence[int], effects: int) -> Any:
        def read() -> Any:
            plan = grid(
                baseline,
                CONVERTED,
                sizes=sizes,
                effects=[i / 10000 for i in range(effects)],
                **quick,
            )
            rejected = sum(
                sum(arm.rejected for arm in p.arms.values()) if hasattr(p, "arms") else p.rejected
                for p in plan.points
            )
            return {
                "points": len(plan.points),
                "rejected": rejected,
                "admission_failures": sum(p.admission_failures for p in plan.points),
                "first": plan.points[0],
                "last": plan.points[-1],
            }

        return attempt(read)

    return {
        "effects_4096": counts(rate, (2,), 4096),
        "effects_4097": counts(rate, (2,), 4097),
        "cells_2x2049": counts(rate, (2, 3), 2049),
        "two_arms_2048": counts(arms, (8,), 2048),
        "two_arms_2049": counts(arms, (8,), 2049),
    }  # fmt: skip


@call("option.effects", "Grid effects: sign, zero, order kept, numeric kinds")
def _() -> Any:
    return {
        "signed_in_order_given": one_cell(effects=(2.0, -2.0, 0.0, 0.5)),
        "integers": one_cell(effects=(1, 2)),
        "numpy_values": one_cell(effects=np.array([1.0, 2.0])),
        "numpy_integer": one_cell(effects=(np.int64(1),)),
        "a_list": one_cell(effects=[1.0]),
        "huge": one_cell(effects=(1e300, -1e300)),
        "tiny": one_cell(effects=(5e-324,)),
        "fraction": one_cell(effects=(Fraction(1, 2),)),
        "decimal": one_cell(effects=(Decimal("0.5"),)),
    }


# --------------------------------------------------------------------------------------
# Thresholds and selections on a grid
# --------------------------------------------------------------------------------------


@call("threshold.grid_status", "Attained needs the lower bound at the target; each side of both")
def _() -> Any:
    pilot = unit_pilot()
    options = {"sizes": (12,), "effects": (1.0,), "repetitions": 256, "seed": 4}
    point = grid(pilot, ORDERS, **options).grid_points()[0]
    lower, upper = point.power_lower, point.power_upper

    def status(target: float) -> Any:
        return attempt(
            lambda: grid(pilot, ORDERS, target_power=target, **options).grid_points()[0].status
        )

    return {
        "bounds": norm((lower, upper)),
        "target_at_lower": status(lower),
        "target_above_lower": status(math.nextafter(lower, 1.0)),
        "target_at_upper": status(upper),
        "target_above_upper": status(math.nextafter(upper, 1.0)),
    }


@call("select.grid_size_and_mde", "First size and first effect: attained, undecided, not attained")
def _() -> Any:
    pilot = unit_pilot()
    plan = grid(
        pilot, ORDERS, sizes=(4, 8, 12, 22, 40), effects=(-2.0, -1.0, 0.0, 0.5, 1.0, 2.0),
        repetitions=256, seed=4,
    )  # fmt: skip
    less = grid(
        pilot, AnalysisPlan(primary=["orders"], alternative="less"), sizes=(8, 22),
        effects=(-2.0, -1.0, 1.0), repetitions=256, seed=4,
    )  # fmt: skip
    decrease = grid(
        pilot, ORDERS, metrics=[MetricSpec(name="orders", preferred_direction="decrease")],
        sizes=(8, 22), effects=(-2.0, -1.0, 1.0, 2.0), repetitions=256, seed=4,
    )  # fmt: skip
    return {
        "two_sided": {"statuses": plan.to_frame(backend="polars"), **selections(plan)},
        "less": {"statuses": less.to_frame(backend="polars"), **selections(less)},
        "two_sided_decrease": {
            "statuses": decrease.to_frame(backend="polars"),
            **selections(decrease),
        },
        "arm_named_on_two_arms": attempt(lambda: plan.grid_size(1.0, arm="treatment")),
        "grid_points_named": attempt(lambda: len(plan.grid_points("treatment"))),
    }


@call("select.several_arms", "Joint and per-arm selections when the arms differ")
def _() -> Any:
    pilot = several_unit_pilot()
    plan = grid(
        pilot, ORDERS, sizes=(6, 12, 30), effects={"B": (1.0, 2.0, 4.0), "C": (2.0, 4.0)},
        repetitions=256, seed=4,
    )  # fmt: skip
    return {
        "frame": plan.to_frame(backend="polars"),
        **selections(plan),
        "effect_on_one_arm_only": {
            "joint": attempt(lambda: plan.grid_size(1.0)),
            "B": attempt(lambda: plan.grid_size(1.0, arm="B")),
            "C": attempt(lambda: plan.grid_size(1.0, arm="C")),
        },
        "grid_points_without_arm": attempt(lambda: plan.grid_points()),
        "grid_points_unknown_arm": attempt(lambda: plan.grid_points("D")),
        "grid_points_control": attempt(lambda: plan.grid_points("A")),
        "grid_size_unknown_arm": attempt(lambda: plan.grid_size(2.0, arm="D")),
        "grid_mde_unknown_arm": attempt(lambda: plan.grid_mde(6, arm="D")),
        "grid_size_off_grid": attempt(lambda: plan.grid_size(3.0)),
        "grid_mde_off_grid": attempt(lambda: plan.grid_mde(7)),
        "grid_size_integer_effect": attempt(lambda: plan.grid_size(2)),
    }


# --------------------------------------------------------------------------------------
# The rule the planner judges by: plan and metric declarations
# --------------------------------------------------------------------------------------


def judged(baseline: Any, plan: Any = None, metrics: Any = None, **options: Any) -> Any:
    """The compiled rule and a small grid simulated under it."""

    def read() -> Any:
        settings = {"sizes": (12,), "effects": (-1.0, 0.0, 1.0), "repetitions": 256, "seed": 6}
        result = grid(baseline, plan, metrics=metrics, **{**settings, **options})
        return {
            "procedure": result.procedure,
            "reference": result.reference,
            "points": result.points,
            **selections(result),
        }

    return attempt(read)


OTHER = MetricSpec(name="visits")
THIRD = MetricSpec(name="basket")


@call("rule.plan_and_level", "Level, alternative and role: alone and split over metrics")
def _() -> Any:
    pilot = unit_pilot()
    orders = MetricSpec(name="orders")
    return {
        "no_plan": judged(pilot),
        "no_plan_two_metrics": judged(pilot, None, [orders, OTHER]),
        "one_primary": judged(pilot, ORDERS),
        "two_primaries": judged(pilot, AnalysisPlan(primary=["orders", "visits"]), [orders, OTHER]),
        "three_primaries": judged(
            pilot, AnalysisPlan(primary=["orders", "visits", "basket"]), [orders, OTHER, THIRD]
        ),
        "primary_as_string": judged(pilot, AnalysisPlan(primary="orders")),
        "greater_alpha_10": judged(pilot, AnalysisPlan(primary=["orders"], alpha=0.1, alternative="greater")),
        "less": judged(pilot, AnalysisPlan(primary=["orders"], alternative="less")),
        "alpha_tiny": judged(pilot, AnalysisPlan(primary=["orders"], alpha=1e-12)),
        "alpha_near_one": judged(pilot, AnalysisPlan(primary=["orders"], alpha=0.999)),
        "preferred_increase": judged(
            pilot, ORDERS, [MetricSpec(name="orders", preferred_direction="increase")]
        ),
        "preferred_decrease": judged(
            pilot, ORDERS, [MetricSpec(name="orders", preferred_direction="decrease")]
        ),
        "not_in_any_role": judged(pilot, AnalysisPlan(primary=["visits"]), [orders, OTHER]),
    }  # fmt: skip


@call("rule.guardrail_margin", "A guardrail with an absolute margin: a shifted null")
def _() -> Any:
    pilot = unit_pilot()

    def plan(margin: float) -> Any:
        return AnalysisPlan(
            primary=["visits"], guardrails=[ExperimentMetric(metric="orders", margin_abs=margin)]
        )

    up = [MetricSpec(name="orders", preferred_direction="increase"), OTHER]
    down = [MetricSpec(name="orders", preferred_direction="decrease"), OTHER]
    return {
        "increase_margin_1.5": judged(pilot, plan(1.5), up, effects=(-1.5, -1.0, 0.0, 1.0)),
        "decrease_margin_1.5": judged(pilot, plan(1.5), down, effects=(1.5, 1.0, 0.0, -1.0)),
        "size_at_zero_effect": told(lambda: size(0.0, pilot, plan(1.5), metrics=up), pilot),
        "size_at_the_null": told(lambda: size(-1.5, pilot, plan(1.5), metrics=up), pilot),
        "size_below_the_null": told(lambda: size(-2.0, pilot, plan(1.5), metrics=up), pilot),
        "smallest": told(lambda: smallest(12, pilot, plan(1.5), metrics=up), pilot),
        "smallest_decrease": told(lambda: smallest(12, pilot, plan(1.5), metrics=down), pilot),
    }


@call("rule.several_arms_level", "Level split over treatment arms, and over arms and metrics")
def _() -> Any:
    pilot = several_unit_pilot()
    orders = MetricSpec(name="orders")
    return {
        "no_plan": judged(pilot),
        "one_primary": judged(pilot, ORDERS),
        "two_primaries": judged(pilot, AnalysisPlan(primary=["orders", "visits"]), [orders, OTHER]),
        "greater": judged(pilot, AnalysisPlan(primary=["orders"], alternative="greater")),
        # One treatment arm given as a per-arm count: built by hand, since from_pilot refuses it.
        "one_named_arm_dict": attempt(
            lambda: judged(
                specified(
                    fixed(4, {"B": 2}, "unit_cycle"), 6, 5, control_group="A", treatment_group="B"
                ),
                ORDERS,
            )
        ),
    }


@call("rule.metric_declarations", "Metrics as specs, a mapping, a name; an adjusted declaration")
def _() -> Any:
    pilot, block = unit_pilot(), shared_pilot()
    adjusted = MetricSpec(name="orders", decision_method=Method.cuped(covariates="forecast"))
    other_adjusted = MetricSpec(
        name="adjusted", value_column="orders", decision_method=Method.cuped(covariates="forecast")
    )
    return {
        "mapping": judged(pilot, ORDERS, {"orders": "mean"}),
        "mapping_two": judged(
            pilot, AnalysisPlan(primary=["orders", "visits"]), {"orders": "mean", "visits": "mean"}
        ),
        "bare_name": judged(pilot, ORDERS, "orders"),
        "bare_name_in_list": judged(pilot, ORDERS, ["orders"]),
        "mapping_in_list": judged(pilot, ORDERS, [{"name": "orders", "type": "mean"}]),
        "name_to_type_mapping_in_list": judged(pilot, ORDERS, [{"orders": "mean"}]),
        "bare_name_beside_spec": judged(
            pilot, AnalysisPlan(primary=["orders", "visits"]), ["orders", OTHER]
        ),
        "declared_conversion_on_totals": judged(
            pilot, ORDERS, [MetricSpec(name="orders", type="conversion")]
        ),
        "declared_mean_on_conversion": judged(
            conversion_fixed_unit(), CONVERTED, [MetricSpec(name="converted")],
            effects=(0.0, 0.2),
        ),
        "planned_metric_adjusted_unit": judged(pilot, ORDERS, [adjusted]),
        "planned_metric_adjusted_shared": judged(block, ORDERS, [adjusted]),
        "another_metric_adjusted": judged(
            pilot, AnalysisPlan(primary=["orders", "adjusted"]),
            [MetricSpec(name="orders"), other_adjusted],
        ),
        "a_ratio_beside": judged(
            pilot, AnalysisPlan(primary=["orders", "per_visit"]),
            [
                MetricSpec(name="orders"),
                MetricSpec(name="per_visit", type="ratio", numerator="orders", denominator="visits"),
            ],
        ),
        "shared_reference": judged(block, ORDERS, effects=(-2.0, 0.0, 2.0)),
    }  # fmt: skip


@call("refuse.rule", "Plans and metric declarations the planner cannot follow")
def _() -> Any:
    pilot = unit_pilot()
    orders = MetricSpec(name="orders")
    ratio = MetricSpec(name="orders", type="ratio", numerator="a", denominator="b")
    cases: dict[str, tuple[Any, Any]] = {
        "plan_is_a_mapping": ({"primary": ["orders"]}, None),
        "plan_is_a_string": ("orders", None),
        "plan_is_a_rule": (grid(pilot, sizes=(4,), effects=(1.0,), repetitions=1).procedure, None),
        "other_bare_name": (ORDERS, ["orders", "visits"]),
        "only_other_bare_name": (ORDERS, "visits"),
        "baseline_metric_undeclared": (ORDERS, [OTHER]),
        "baseline_metric_undeclared_mapping": (ORDERS, {"visits": "mean"}),
        "declared_ratio": (ORDERS, [ratio]),
        "declared_ratio_mapping": (ORDERS, {"orders": "ratio"}),
        "plan_names_metric_not_given": (AnalysisPlan(primary=["orders", "visits"]), None),
        "plan_names_metric_missing_from_metrics": (
            AnalysisPlan(primary=["orders", "visits"]),
            [orders],
        ),
        "secondary": (AnalysisPlan(primary=["visits"], secondaries=["orders"]), [orders, OTHER]),
        "relative_margin": (
            AnalysisPlan(
                primary=["visits"], guardrails=[ExperimentMetric(metric="orders", margin=0.1)]
            ),
            [MetricSpec(name="orders", preferred_direction="increase"), OTHER],
        ),
        "guardrail_without_margin": (
            AnalysisPlan(primary=["visits"], guardrails=["orders"]),
            [MetricSpec(name="orders", preferred_direction="increase"), OTHER],
        ),
        "guardrail_without_direction": (
            AnalysisPlan(
                primary=["visits"], guardrails=[ExperimentMetric(metric="orders", margin_abs=1.0)]
            ),
            [orders, OTHER],
        ),
        "sequential_inference": (
            AnalysisPlan(primary=["orders"], inference=InferenceSpec(kind="asymptotic_mean")),
            None,
        ),
        "duplicate_metric": (ORDERS, [orders, orders]),
        "metrics_is_a_number": (ORDERS, 5),
        "quantile_declared": (ORDERS, [MetricSpec(name="orders", type="quantile", quantile=0.5)]),
        "empty_metrics": (ORDERS, []),
    }
    out: dict[str, Any] = {}
    for name, (plan, metrics) in cases.items():
        out[name] = {
            "grid": attempt(
                lambda plan=plan, metrics=metrics: (
                    grid(
                        pilot, plan, metrics=metrics, sizes=(4,), effects=(1.0,), repetitions=1
                    ).procedure
                )
            ),
            "size": attempt(
                lambda plan=plan, metrics=metrics: size(0.0, pilot, plan, metrics=metrics).procedure
            ),
            "smallest": attempt(
                lambda plan=plan, metrics=metrics: (
                    smallest(
                        2, specified(fixed(4, 2, "unit_cycle"), 2, 1), plan, metrics=metrics
                    ).procedure
                )
            ),
        }
    return out


# --------------------------------------------------------------------------------------
# The search for a size
# --------------------------------------------------------------------------------------


@call("size.trajectory_unit", "Stores needed at the pilot's cycles: a ladder of effects")
def _() -> Any:
    pilot = unit_pilot()
    return each(
        {repr(d): (lambda d=d: size(d, pilot, ORDERS)) for d in (0.5, 1.0, 2.0, 4.0, -1.0, 40.0)},
        pilot,
    )


@call("size.trajectory_axes", "Fix the stores, fix the cycles, or neither: the answer's axis")
def _() -> Any:
    pilot = unit_pilot()
    return each(
        {
            "neither": lambda: size(1.0, pilot, ORDERS),
            "units=6": lambda: size(1.0, pilot, ORDERS, units=6),
            "units=2": lambda: size(4.0, pilot, ORDERS, units=2),
            "units=40": lambda: size(1.0, pilot, ORDERS, units=40),
            "cycles=10": lambda: size(1.0, pilot, ORDERS, cycles=10),
            "cycles=5_the_pilots": lambda: size(1.0, pilot, ORDERS, cycles=5),
            "cycles=1": lambda: size(2.0, pilot, ORDERS, cycles=1),
            "numpy_units": lambda: size(1.0, pilot, ORDERS, units=np.int64(6)),
        },
        pilot,
    )


@call("size.trajectory_shared", "Blocks needed on a shared schedule, with admission failures")
def _() -> Any:
    pilot = shared_pilot()
    return each(
        {repr(d): (lambda d=d: size(d, pilot, ORDERS)) for d in (1.0, 2.0, 4.0, 8.0, -4.0)}, pilot
    )


@call("size.several_arms", "Several arms: every arm, one arm, an effect per arm; each grain")
def _() -> Any:
    unit, block = several_unit_pilot(), several_shared_pilot()
    return {
        **each(
            {
                "unit_every_arm": lambda: size(2.0, unit, ORDERS),
                "unit_arm_B": lambda: size(2.0, unit, ORDERS, arm="B"),
                "unit_arm_C": lambda: size(2.0, unit, ORDERS, arm="C"),
                "unit_per_arm": lambda: size({"B": 2.0, "C": -3.0}, unit, ORDERS),
                "unit_per_arm_arm_C": lambda: size({"B": 2.0, "C": -3.0}, unit, ORDERS, arm="C"),
                "unit_units=10": lambda: size(2.0, unit, ORDERS, units=10),
                "unit_one_arm_at_null": lambda: size({"B": 2.0, "C": 0.0}, unit, ORDERS),
                "unit_one_arm_at_null_other_named": lambda: size(
                    {"B": 2.0, "C": 0.0}, unit, ORDERS, arm="B"
                ),
            },
            unit,
        ),
        **each(
            {
                "shared_every_arm": lambda: size(3.0, block, ORDERS),
                "shared_arm_C": lambda: size(3.0, block, ORDERS, arm="C"),
                "shared_per_arm": lambda: size({"B": 2.0, "C": 4.0}, block, ORDERS),
            },
            block,
        ),
    }


@call("size.conversion", "Size for a conversion: each law; windows drawn independently")
def _() -> Any:
    out: dict[str, Any] = {}
    pilots = {
        "fixed_shared": conversion_fixed_shared,
        "fixed_unit": conversion_fixed_unit,
        "paired_shared_p80": conversion_paired_shared,
        "paired_unit_p70": conversion_paired_unit,
        "several_unit": conversion_several_unit,
        "several_shared": conversion_several_shared,
    }
    for name, build in pilots.items():
        pilot = build()
        out[name] = told(lambda pilot=pilot: size(0.2, pilot, CONVERTED, metrics=CONVERSION), pilot)
    unit = conversion_fixed_unit()
    out.update(
        each(
            {
                "fixed_unit_units=8": lambda: size(0.2, unit, CONVERTED, metrics=CONVERSION, units=8),
                "fixed_unit_cycles=12": lambda: size(
                    0.2, unit, CONVERTED, metrics=CONVERSION, cycles=12
                ),
                "fixed_unit_down": lambda: size(-0.3, unit, CONVERTED, metrics=CONVERSION),
                "fixed_unit_past_one": lambda: size(0.6, unit, CONVERTED, metrics=CONVERSION),
                "fixed_unit_to_zero": lambda: size(
                    -unit.untreated_risk, unit, CONVERTED, metrics=CONVERSION
                ),
            },
            unit,
        )
    )  # fmt: skip
    return out


@call("size.not_favorable", "An effect at the null or on the side the test does not look at")
def _() -> Any:
    pilot = unit_pilot()
    greater = AnalysisPlan(primary=["orders"], alternative="greater")
    less = AnalysisPlan(primary=["orders"], alternative="less")
    return each(
        {
            "two_sided_zero": lambda: size(0.0, pilot, ORDERS),
            "two_sided_negative_zero": lambda: size(-0.0, pilot, ORDERS),
            "two_sided_negative": lambda: size(-2.0, pilot, ORDERS),
            "greater_negative": lambda: size(-2.0, pilot, greater),
            "greater_positive": lambda: size(2.0, pilot, greater),
            "less_positive": lambda: size(2.0, pilot, less),
            "less_negative": lambda: size(-2.0, pilot, less),
            "units_axis": lambda: size(0.0, pilot, ORDERS, units=6),
            "cycles_fixed": lambda: size(0.0, pilot, ORDERS, cycles=10),
            "smallest_step": lambda: size(5e-324, pilot, greater),
        },
        pilot,
    )


@call("size.ceilings", "No size reaches the target: 1,000 stores, 8x the pilot, the window budget")
def _() -> Any:
    unit, block = unit_pilot(), shared_pilot()
    rate = declared_risk(fixed(4, 2, "shared_block"), 30000, 3, 0.4)
    return {
        **each(
            {
                "stores_1000": lambda: size(0.01, unit, ORDERS),
                "cycles_8x_pilot": lambda: size(0.01, unit, ORDERS, units=4),
                # 30,000 cycles of four windows leave room for two stores and not three.
                "window_budget_stores": lambda: size(0.0001, unit, ORDERS, cycles=30000),
                "window_budget_cycles": lambda: size(0.0001, unit, ORDERS, units=30000),
                "past_budget_at_two_stores": lambda: size(1.0, unit, ORDERS, cycles=40000),
                "past_budget_at_two_cycles": lambda: size(1.0, unit, ORDERS, units=40000),
            },
            unit,
        ),
        "blocks_8x_pilot": told(lambda: size(0.01, block, ORDERS), block),
        "short_pilot_reports_two_sizes": told(lambda: size(3.0, short_shared(), ORDERS), short_shared()),
        "short_pilot_reports_one_size": told(
            lambda: size(2.4, short_shared(), ORDERS, target_power=0.7), short_shared()
        ),
        "shared_window_budget": told(
            lambda: size(0.0001, rate, CONVERTED, metrics=CONVERSION), rate
        ),
    }  # fmt: skip


@call("size.target_power", "Size target power: default, typical, ends, exact fractions of 256")
def _() -> Any:
    pilot = unit_pilot()
    values = (0.8, 0.9, 0.75, 0.875, 5e-324, math.nextafter(1.0, 0.0))
    return each(
        {repr(v): (lambda v=v: size(1.0, pilot, ORDERS, target_power=v)) for v in values}, pilot
    )


@call(
    "size.no_answer", "No size answers: the ceiling at targets power nears, and an undecided best"
)
def _() -> Any:
    block = short_shared()
    pilot = unit_pilot()
    return {
        **each(
            {
                f"short_shared_target_{t!r}": (lambda t=t: size(2.4, block, ORDERS, target_power=t))
                for t in (0.74, 0.75, 0.76, 0.77)
            },
            block,
        ),
        **each(
            {
                "target_near_one": lambda: size(
                    1.0, pilot, ORDERS, target_power=math.nextafter(1.0, 0.0)
                )
            },
            pilot,
        ),
    }


# --------------------------------------------------------------------------------------
# The search for the smallest effect
# --------------------------------------------------------------------------------------


@call("smallest.trajectory", "Smallest effect for a mean: stores, cycles, blocks, direction")
def _() -> Any:
    unit, block = unit_pilot(), shared_pilot()
    less = AnalysisPlan(primary=["orders"], alternative="less")
    greater = AnalysisPlan(primary=["orders"], alternative="greater")
    down = [MetricSpec(name="orders", preferred_direction="decrease")]
    return {
        **each(
            {
                "unit_12": lambda: smallest(12, unit, ORDERS),
                "unit_2": lambda: smallest(2, unit, ORDERS),
                "unit_3": lambda: smallest(3, unit, ORDERS),
                "unit_60": lambda: smallest(60, unit, ORDERS),
                "unit_12_cycles=10": lambda: smallest(12, unit, ORDERS, cycles=10),
                "unit_12_cycles=1": lambda: smallest(12, unit, ORDERS, cycles=1),
                "unit_12_cycles=5_the_pilots": lambda: smallest(12, unit, ORDERS, cycles=5),
                "unit_12_less": lambda: smallest(12, unit, less),
                "unit_12_greater": lambda: smallest(12, unit, greater),
                "unit_12_two_sided_decrease": lambda: smallest(12, unit, ORDERS, metrics=down),
                "unit_12_no_plan": lambda: smallest(12, unit),
                "numpy_n": lambda: smallest(np.int64(12), unit, ORDERS),
            },
            unit,
        ),
        **each(
            {
                "shared_24": lambda: smallest(24, block, ORDERS),
                "shared_8": lambda: smallest(8, block, ORDERS),
                "shared_2": lambda: smallest(2, block, ORDERS),
            },
            block,
        ),
    }


@call("smallest.several_arms", "Smallest effect every arm detects, or one named arm")
def _() -> Any:
    unit, block = several_unit_pilot(), several_shared_pilot()
    return {
        **each(
            {
                "unit_every_arm": lambda: smallest(10, unit, ORDERS),
                "unit_arm_B": lambda: smallest(10, unit, ORDERS, arm="B"),
                "unit_arm_C": lambda: smallest(10, unit, ORDERS, arm="C"),
                "unit_cycles=12": lambda: smallest(10, unit, ORDERS, cycles=12),
            },
            unit,
        ),
        **each(
            {
                "shared_every_arm": lambda: smallest(24, block, ORDERS),
                "shared_arm_B": lambda: smallest(24, block, ORDERS, arm="B"),
            },
            block,
        ),
    }


@call("smallest.conversion", "Smallest conversion difference: each law, and the [0, 1] domain")
def _() -> Any:
    out: dict[str, Any] = {}
    pilots = {
        "fixed_shared": conversion_fixed_shared,
        "fixed_unit": conversion_fixed_unit,
        "paired_shared_p80": conversion_paired_shared,
        "paired_unit_p70": conversion_paired_unit,
        "several_unit": conversion_several_unit,
        "several_shared": conversion_several_shared,
    }
    for name, build in pilots.items():
        pilot = build()
        for n in (30, 4):
            out[f"{name}_{n}"] = told(
                lambda pilot=pilot, n=n: smallest(n, pilot, CONVERTED, metrics=CONVERSION), pilot
            )
    unit = fixed(4, 2, "unit_cycle")
    less = AnalysisPlan(primary=["converted"], alternative="less")
    for name, risk, plan in (
        ("risk_1_increase", 1.0, CONVERTED),
        ("risk_0_decrease", 0.0, less),
        ("risk_0_increase", 0.0, CONVERTED),
        ("risk_1_decrease", 1.0, less),
        ("risk_0.9_increase", 0.9, CONVERTED),
        ("risk_0.1_decrease", 0.1, less),
        ("risk_0.5_decrease", 0.5, less),
    ):
        pilot = declared_risk(unit, 6, 5, risk)
        out[name] = told(
            lambda pilot=pilot, plan=plan: smallest(30, pilot, plan, metrics=CONVERSION), pilot
        )
    return out


@call("smallest.no_answer", "No smallest effect: never rejects, undecided, not attained")
def _() -> Any:
    block = short_shared()
    flat = SwitchbackTrajectoryBaseline(
        assignment=fixed(4, 2, "unit_cycle"),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        roster=roster(3),
        cycles_per_unit=2,
        profiles=[[[7, 7, 7, 7]] * 2] * 3,
    )
    return {
        **each(
            {
                "short_shared_4_target_0.5": lambda: smallest(4, block, ORDERS, target_power=0.5),
                "short_shared_4_target_0.6": lambda: smallest(4, block, ORDERS, target_power=0.6),
                "short_shared_6_target_0.5": lambda: smallest(6, block, ORDERS, target_power=0.5),
                "short_shared_8_target_0.9": lambda: smallest(8, block, ORDERS, target_power=0.9),
            },
            block,
        ),
        **each(
            {
                "no_variance": lambda: smallest(8, flat, ORDERS),
                "no_variance_size": lambda: size(1.0, flat, ORDERS),
            },
            flat,
        ),
    }


@call("smallest.target_power", "Smallest-effect target power: default, typical, ends")
def _() -> Any:
    pilot = unit_pilot()
    values = (0.8, 0.9, 0.5, 0.75, 5e-324, math.nextafter(1.0, 0.0))
    return each(
        {repr(v): (lambda v=v: smallest(8, pilot, ORDERS, target_power=v)) for v in values}, pilot
    )


# --------------------------------------------------------------------------------------
# Printed answers (this group pins wording)
# --------------------------------------------------------------------------------------


@call("print.answers", "How each kind of search answer prints: the answer, power, assumption")
def _() -> Any:
    unit, block, arms = unit_pilot(), shared_pilot(), several_unit_pilot()
    rate = conversion_fixed_unit()
    short = short_shared()
    cases = {
        "stores": lambda: size(1.0, unit, ORDERS),
        "cycles_per_store": lambda: size(1.0, unit, ORDERS, units=6),
        "blocks": lambda: size(2.0, block, ORDERS),
        "several_arms": lambda: size(2.0, arms, ORDERS),
        "conversion": lambda: size(0.2, rate, CONVERTED, metrics=CONVERSION),
        "smallest_effect": lambda: smallest(12, unit, ORDERS),
        "smallest_effect_blocks": lambda: smallest(24, block, ORDERS),
        "size_ceiling": lambda: size(0.01, unit, ORDERS),
        "size_ceiling_blocks": lambda: size(0.01, block, ORDERS),
        "effect_ceiling": lambda: smallest(2, block, ORDERS),
        "effect_domain": lambda: smallest(4, conversion_fixed_shared(), CONVERTED, metrics=CONVERSION),
        "not_favorable": lambda: size(0.0, unit, ORDERS),
        "outside_domain": lambda: smallest(
            30, declared_risk(fixed(4, 2, "unit_cycle"), 6, 5, 1.0), CONVERTED, metrics=CONVERSION
        ),
        "size_undecided": lambda: size(1.0, unit, ORDERS, target_power=math.nextafter(1.0, 0.0)),
        "effect_undecided": lambda: smallest(8, short, ORDERS, target_power=0.9),
        "effect_not_attained": lambda: smallest(4, short, ORDERS, target_power=0.5),
    }  # fmt: skip

    def printed(thunk: Callable[[], Any]) -> Any:
        result = thunk()
        return {"text": str(result), "repr_equal": repr(result) == str(result)}

    return {name: attempt(lambda thunk=thunk: printed(thunk)) for name, thunk in cases.items()}


# --------------------------------------------------------------------------------------
# Numbers at the edges
# --------------------------------------------------------------------------------------


def with_totals(observed: Any, assignment: Any, arms: Any, delta_ref: Any = 2.0) -> Any:
    return SwitchbackTrajectoryBaseline.from_pilot(
        assignment=assignment,
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        roster=roster(len(arms)),
        observed=observed,
        treated=masks(arms, assignment),
        delta_ref=delta_ref,
    )


def edge_case(
    build: Callable[[], Any], effect: Any, n: int = 12, *, search: bool = True
) -> dict[str, Any]:
    """A baseline at a numeric edge with a grid, a size and a smallest effect from it."""
    pilot = attempt(build)
    if "$raised" in pilot:
        return {"pilot": pilot}
    made = build()
    out = {
        "pilot": pilot,
        "grid": curve(made, ORDERS, sizes=(4, n), effects=(effect,), repetitions=128, seed=8),
        "smallest": told(lambda: smallest(n, made, ORDERS), made),
    }
    if search:
        out["size"] = told(lambda: size(effect, made, ORDERS), made)
    return out


@call("edge.no_variance", "Flat untreated profiles: no standard error, never a rejection")
def _() -> Any:
    unit, block = fixed(4, 2, "unit_cycle"), fixed(3, 1, "shared_block")
    flat_unit = [[[7] * 4] * 3] * 4
    flat_block = [[[5] * 3] * 3] * 6
    by_position = [[[1, 2, 3, 4]] * 3] * 4
    common = {"metric": "orders", "control_group": "control", "treatment_group": "treatment"}
    return {
        "unit": curve(
            SwitchbackTrajectoryBaseline(
                assignment=unit, roster=roster(4), cycles_per_unit=3, profiles=flat_unit, **common
            ),
            ORDERS, sizes=(2, 8), effects=(0.0, 1.0), repetitions=64,
        ),
        "shared": curve(
            SwitchbackTrajectoryBaseline(
                assignment=block, roster=roster(3), cycles_per_unit=6, profiles=flat_block, **common
            ),
            ORDERS, sizes=(2, 8), effects=(0.0, 1.0), repetitions=64,
        ),
        # Every store has the same positions: spread between positions, none between stores.
        "same_profile_every_store": curve(
            SwitchbackTrajectoryBaseline(
                assignment=unit, roster=roster(4), cycles_per_unit=3, profiles=by_position, **common
            ),
            ORDERS, sizes=(2, 8), effects=(0.0, 1.0), repetitions=64,
        ),
        "conversion_risk_0": curve(
            declared_risk(unit, 2, 3, 0.0), CONVERTED, metrics=CONVERSION, sizes=(8,),
            effects=(0.0,), repetitions=64,
        ),
        "conversion_always_differs": curve(
            declared_risk(unit, 2, 3, 0.0), CONVERTED, metrics=CONVERSION, sizes=(8,),
            effects=(1.0,), repetitions=64,
        ),
        "paired_conversion_always_differs": curve(
            declared_risk(paired(0.5, shared=False), 2, 3, 0.0), CONVERTED, metrics=CONVERSION,
            sizes=(8, 30), effects=(1.0,), repetitions=64,
        ),
        # Stores that draw the same positions agree exactly; the common value is past float range.
        "same_huge_profile_every_store": curve(
            SwitchbackTrajectoryBaseline(
                assignment=unit, roster=roster(4), cycles_per_unit=3,
                profiles=[[[0, 10**400, 0, 0]] * 3] * 4, **common,
            ),
            ORDERS, sizes=(2, 3), effects=(0.0, 1.0), repetitions=256,
        ),
    }  # fmt: skip


@call("edge.large_integers", "Neighbouring integers above 2**53 keep exact totals")
def _() -> Any:
    assignment = fixed(4, 2, "unit_cycle")
    arms = labels(assignment, 6, 5)
    big = 2**53
    return {
        "python_integers": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, offset=big), assignment, arms), 1.0
        ),
        "equals_small_offset_answer": told(
            lambda: size(1.0, with_totals(totals(arms, UNIT_SHIFTS, offset=big), assignment, arms), ORDERS).n
        )
        == told(lambda: size(1.0, unit_pilot(), ORDERS).n),
        "numpy_int64": attempt(
            lambda: with_totals(
                np.array(totals(arms, UNIT_SHIFTS, offset=big), dtype=np.int64), assignment, arms
            ).profiles[0][0]
        ),
        "floats_lose_the_neighbours": attempt(
            lambda: with_totals(
                np.array(totals(arms, UNIT_SHIFTS, offset=big), dtype=np.float64), assignment, arms
            ).profiles[0][0]
        ),
        "beyond_int64": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, offset=2**70), assignment, arms), 1.0
        ),
    }  # fmt: skip


@call("edge.decimals_and_fractions", "Decimal, Fraction and float totals; a fractional shift")
def _() -> Any:
    assignment = fixed(4, 2, "unit_cycle")
    arms = labels(assignment, 6, 5)
    return {
        "decimals": edge_case(
            lambda: with_totals(
                totals(arms, UNIT_SHIFTS, scale=Decimal("0.1"), offset=Decimal("0.05")),
                assignment, arms, 0.2,
            ),
            0.1,
        ),
        "fractions": edge_case(
            lambda: with_totals(
                totals(arms, UNIT_SHIFTS, scale=Fraction(1, 3)), assignment, arms, Fraction(2, 3)
            ),
            0.3,
        ),
        "floats": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, scale=0.1), assignment, arms, 0.2),
            0.1,
            search=False,
        ),
        "float_shift_from_integers": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS), assignment, arms, 1.7),
            1.0,
            search=False,
        ),
        "fraction_strings": attempt(
            lambda: with_totals([[["1/3", "2/3", "1", "4/3"]] * 2] * 2, assignment,
                                [[("control", "treatment", "control", "treatment"),
                                  ("treatment", "control", "treatment", "control")]] * 2, 0.0)
        ),
        "booleans": attempt(
            lambda: with_totals([[[True, False, True, False]] * 2] * 2, assignment,
                                [[("control", "treatment", "control", "treatment"),
                                  ("treatment", "control", "treatment", "control")]] * 2, 0.0)
        ),
    }  # fmt: skip


@call("edge.large_offsets", "A large common offset does not change an answer")
def _() -> Any:
    assignment = fixed(4, 2, "unit_cycle")
    arms = labels(assignment, 6, 5)
    plain = size(1.0, unit_pilot(), ORDERS)
    least = smallest(12, unit_pilot(), ORDERS).mde_abs
    out: dict[str, Any] = {}
    for name, offset in (("1e30", 10**30), ("float_1e15", 1e15)):
        pilot = with_totals(totals(arms, UNIT_SHIFTS, offset=offset), assignment, arms)
        shifted = size(1.0, pilot, ORDERS)
        out[name] = {
            "same_n_power_points": (shifted.n, shifted.power, shifted.points)
            == (plain.n, plain.power, plain.points),
            "same_smallest": smallest(12, pilot, ORDERS).mde_abs == least,
        }
    return out


@call("edge.near_overflow", "Totals near the largest float, and beyond it")
def _() -> Any:
    assignment = fixed(4, 2, "unit_cycle")
    arms = labels(assignment, 4, 3)
    return {
        "1e300": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, scale=1e300), assignment, arms, 2e300),
            1e300,
        ),
        "1e306": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, scale=1e306), assignment, arms, 2e306),
            1e306,
            search=False,
        ),
        "integers_past_float_range": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, scale=10**320), assignment, arms, 0.0),
            1e300,
            search=False,
        ),
        "tiny_1e-320": edge_case(
            lambda: with_totals(totals(arms, UNIT_SHIFTS, scale=1e-320), assignment, arms, 2e-320),
            1e-320,
            search=False,
        ),
        "effect_overflows_shift": curve(
            unit_pilot(), ORDERS, sizes=(8,), effects=(1.7976931348623157e308,), repetitions=64
        ),
    }


@call("edge.rule_extremes", "Levels and order probabilities at the edge of what can be computed")
def _() -> Any:
    pilot = unit_pilot()
    rare = declared_risk(paired(1e-300, shared=False), 2, 3, 0.4)
    lopsided = declared_risk(paired(0.999, shared=False), 2, 3, 0.4)
    shared_lopsided = declared_risk(paired(0.999, shared=True), 2, 3, 0.4)
    quick = {"metrics": CONVERSION, "sizes": (4, 40), "effects": (0.3,), "repetitions": 128}
    return {
        "alpha_1e-300": judged(pilot, AnalysisPlan(primary=["orders"], alpha=1e-300)),
        "alpha_5e-324": judged(pilot, AnalysisPlan(primary=["orders"], alpha=5e-324)),
        "probability_ct_1e-300": curve(rare, CONVERTED, **quick),
        "probability_ct_0.999": curve(lopsided, CONVERTED, **quick),
        "shared_probability_ct_0.999": curve(shared_lopsided, CONVERTED, **quick),
        "probability_ct_5e-324": curve(
            declared_risk(paired(5e-324, shared=False), 2, 3, 0.4), CONVERTED, **quick
        ),
        "shared_probability_ct_5e-324": curve(
            declared_risk(paired(5e-324, shared=True), 2, 3, 0.4), CONVERTED, **quick
        ),
        "probability_ct_below_one": curve(
            declared_risk(paired(math.nextafter(1.0, 0.0), shared=False), 2, 3, 0.4),
            CONVERTED,
            **quick,
        ),
        "paired_alpha_5e-324": curve(
            declared_risk(paired(0.5, shared=False), 2, 3, 0.4),
            AnalysisPlan(primary=["converted"], alpha=5e-324),
            **quick,
        ),
        "shared_paired_alpha_5e-324": curve(
            declared_risk(paired(0.5, shared=True), 2, 3, 0.4),
            AnalysisPlan(primary=["converted"], alpha=5e-324),
            **quick,
        ),
    }


# --------------------------------------------------------------------------------------
# Saved results read back
# --------------------------------------------------------------------------------------


@call("state.saved_grid", "Baseline to JSON, grid to JSON, read back, queried; edits refused")
def _() -> Any:
    pilot = several_unit_pilot()
    saved_pilot = pilot.model_dump_json()
    restored_pilot = SwitchbackTrajectoryBaseline.model_validate_json(saved_pilot)
    plan = grid(restored_pilot, ORDERS, sizes=(6, 12), effects=(1.0, 2.0), repetitions=128, seed=3)
    saved = plan.model_dump_json()
    restored = SwitchbackProfilePlan.model_validate_json(saved)
    data = json.loads(saved)

    def edited(change: Callable[[dict[str, Any]], None]) -> Any:
        def read() -> Any:
            copy_ = json.loads(saved)
            change(copy_)
            return SwitchbackProfilePlan.model_validate(copy_).grid_size(2.0)

        return attempt(read)

    def bump(field: str) -> Callable[[dict[str, Any]], None]:
        def change(d: dict[str, Any]) -> None:
            d["points"][0]["arms"]["B"][field] += 1

        return change

    return {
        "pilot_restored_equal": restored_pilot == pilot,
        "pilot_keys": sorted(json.loads(saved_pilot)),
        "plan_keys": sorted(data),
        "point_keys": sorted(data["points"][0]),
        "plan_restored_equal": restored == plan,
        "restored_selections": selections(restored),
        "restored_frame_equal": restored.to_frame(backend="polars").equals(
            plan.to_frame(backend="polars")
        ),
        "python_dump_restored_equal": SwitchbackProfilePlan.model_validate(plan.model_dump())
        == plan,
        "deep_copy_equal": copy.deepcopy(plan) == plan,
        "pickle_equal": pickle.loads(pickle.dumps(plan)) == plan,
        "edited_rejected_count": edited(bump("rejected")),
        "edited_zero_se_past_attempts": edited(
            lambda d: d["points"][0]["arms"]["B"].update(zero_se=1000)
        ),
        "edited_power": edited(lambda d: d["points"][0]["arms"]["B"].update(power=0.5)),
        "edited_lower_bound": edited(lambda d: d["points"][0]["arms"]["B"].update(power_lower=0.0)),
        "edited_mc_error": edited(lambda d: d.update(mc_error=0.01)),
        "edited_repetitions": edited(lambda d: d.update(repetitions=129)),
        "edited_sizes": edited(lambda d: d.update(sizes=[6, 13])),
        "edited_sizes_order": edited(lambda d: d.update(sizes=[12, 6])),
        "edited_effect": edited(lambda d: d.update(effects=[1.0, 2.5])),
        "edited_point_dropped": edited(lambda d: d.update(points=d["points"][:-1])),
        "edited_arm_dropped": edited(lambda d: d["points"][0]["arms"].pop("C")),
        "edited_reference": edited(lambda d: d.update(reference="block_t")),
        "edited_metric": edited(lambda d: d["procedure"].update(metric="visits")),
        "edited_target_power": edited(lambda d: d.update(target_power=0.5)),
        "edited_cycles": edited(lambda d: d.update(cycles=9)),
        "edited_seed": edited(lambda d: d.update(seed=4)),
        "edited_unknown_field": edited(lambda d: d.update(note="x")),
        "edited_baseline_profile": edited(
            lambda d: d["baseline"]["profiles"][0][0].__setitem__(0, "999")
        ),
        "edited_unit_reference_removed": edited(lambda d: d["procedure"].update(reference=None)),
        "edited_forecast_column": edited(lambda d: d["procedure"].update(forecast_column="f")),
    }


@call("state.saved_answers", "Search answers to JSON and back; a shared plan refuses cycles")
def _() -> Any:
    unit, block, rate = unit_pilot(), shared_pilot(), conversion_paired_unit()
    cases = {
        "size": lambda: size(1.0, unit, ORDERS, units=6),
        "smallest": lambda: smallest(12, unit, ORDERS),
        "ceiling": lambda: size(0.01, block, ORDERS),
        "not_favorable": lambda: size(0.0, unit, ORDERS),
        "conversion": lambda: size(0.2, rate, CONVERTED, metrics=CONVERSION),
        "several_arms": lambda: size({"B": 2.0, "C": -3.0}, several_unit_pilot(), ORDERS),
    }
    out: dict[str, Any] = {}
    for name, thunk in cases.items():
        result = thunk()
        saved = result.model_dump_json()
        out[name] = {
            "keys": sorted(json.loads(saved)),
            "restored_equal": attempt(
                lambda saved=saved, result=result: (
                    SwitchbackPowerResult.model_validate_json(saved) == result
                )
            ),
            "restored_baseline_type": attempt(
                lambda saved=saved: (
                    type(SwitchbackPowerResult.model_validate_json(saved).baseline).__name__
                )
            ),
            "pickle_equal": attempt(
                lambda result=result: pickle.loads(pickle.dumps(result)) == result
            ),
        }
    plan = grid(block, ORDERS, sizes=(8,), effects=(2.0,), repetitions=64)
    data = plan.model_dump()
    out["shared_plan_with_cycles"] = attempt(
        lambda: SwitchbackProfilePlan.model_validate({**data, "cycles": 12})
    )
    conversion_plan = grid(
        rate, CONVERTED, metrics=CONVERSION, sizes=(8,), effects=(0.2,), repetitions=64
    )
    out["conversion_plan_effect_outside_domain"] = attempt(
        lambda: SwitchbackProfilePlan.model_validate(
            {
                **conversion_plan.model_dump(),
                "effects": (0.9,),
                "points": [{**conversion_plan.points[0].model_dump(), "delta": 0.9}],
            }
        )
    )
    out["shared_plan_with_unit_reference"] = attempt(
        lambda: SwitchbackProfilePlan.model_validate(
            {
                **data,
                "procedure": {**data["procedure"], "reference": {"kind": "unit_t_approximation"}},
            }
        )
    )
    point = data["points"][0]
    out["two_arm_plan_edited_count"] = attempt(
        lambda: SwitchbackProfilePlan.model_validate(
            {**data, "points": [{**point, "rejected": point["rejected"] + 1}]}
        )
    )
    out["two_arm_plan_counts_past_attempts"] = attempt(
        lambda: SwitchbackProfilePlan.model_validate(
            {**data, "points": [{**point, "admission_failures": 64}]}
        )
    )
    out["two_arm_plan_admission_failures_edited"] = attempt(
        lambda: (
            type(
                SwitchbackProfilePlan.model_validate(
                    {**data, "points": [{**point, "admission_failures": 1}]}
                )
            ).__name__
        )
    )

    def edited(result: Any, **changes: Any) -> Any:
        """A saved answer read back after an edit: the refusal, or what was accepted."""
        return attempt(
            lambda: (
                type(
                    SwitchbackPowerResult.model_validate({**result.model_dump(), **changes})
                ).__name__
            )
        )

    by_stores, by_cycles = size(1.0, unit, ORDERS), size(1.0, unit, ORDERS, units=6)
    least, ceiling = smallest(12, unit, ORDERS), size(0.01, block, ORDERS)
    out["edited_answers"] = {
        "unchanged": edited(by_stores),
        "df_on_stores_axis": edited(by_stores, df=by_stores.df + 1),
        "df_on_cycles_axis": edited(by_cycles, df=by_cycles.df + 1),
        "n_without_df": edited(by_stores, df=None, df_unavailable_reason="unattained"),
        "n_removed_without_reason": edited(by_stores, n=None, df=None),
        "n_below_two": edited(by_stores, n=1, df=1),
        "mde_differs_from_delta": edited(least, mde_abs=least.mde_abs + 1),
        "mde_relative_on_a_pilot": edited(
            least, mde_relative=0.1, mde_relative_unavailable_reason=None
        ),
        "power_above_one": edited(by_stores, power=1.5),
        "status_on_a_ceiling": edited(ceiling, status="attained"),
        "points_dropped": edited(by_stores, points=()),
        "size_axis_unknown": edited(by_stores, size_axis="stores"),
        "unknown_field": edited(by_stores, note="x"),
    }
    return out  # fmt: skip


@call("state.refusals_survive_copies", "A refusal keeps its code and context through pickle")
def _() -> Any:
    def caught() -> Any:
        try:
            size(1.0, unit_pilot(), ORDERS, units=6, cycles=10)
        except Exception as error:  # the refusal itself is the value recorded
            return error
        return None

    error = caught()
    return {
        "raised": {"$raised": raised(error)},
        "pickled": {"$raised": raised(pickle.loads(pickle.dumps(error)))},
        "deep_copied": {"$raised": raised(copy.deepcopy(error))},
    }


# --------------------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------------------


@call(
    "refuse.baseline_declarations",
    "Baselines declared with a law, roster or shape they cannot hold",
)
def _() -> Any:
    unit, block = fixed(4, 2, "unit_cycle"), fixed(3, 1, "shared_block")

    def mean(assignment: Any = unit, units: int = 3, cycles: int = 2, **fields: Any) -> Any:
        return attempt(lambda: specified(assignment, units, cycles, **fields))

    def rate(**fields: Any) -> Any:
        return attempt(lambda: declared_risk(unit, 3, 2, 0.4, **fields))

    profiles = specified(unit, 3, 2).profiles
    return {
        "trajectory_paired_unit": mean(paired(0.5, shared=False)),
        "trajectory_paired_shared": mean(paired(0.5, shared=True)),
        "trajectory_coin_unit": mean(coin("unit_cycle")),
        "trajectory_coin_shared": mean(coin("shared_block")),
        "same_control_and_treatment": mean(treatment_group="control"),
        "roster_unsorted": mean(roster=("b", "a", "c")),
        "roster_duplicate": mean(roster=("a", "a", "b")),
        "roster_blank_name": mean(roster=(" ", "a", "b")),
        "roster_empty": mean(roster=()),
        "roster_shorter_than_profiles": mean(roster=("a", "b")),
        "cycles_zero": mean(cycles_per_unit=0),
        "cycles_boolean": mean(cycles_per_unit=True),
        "cycles_differ_from_profiles": mean(cycles_per_unit=3),
        "positions_differ": mean(profiles=[[[1, 2, 3]] * 2] * 3),
        "ragged_profiles": mean(profiles=[[[1, 2, 3, 4], [1, 2, 3]]] * 3),
        "shared_shape_as_unit": attempt(
            lambda: specified(block, 3, 2, profiles=[[[1, 2, 3]] * 2] * 3)
        ),
        "profile_not_a_number": mean(profiles=[[["x", 2, 3, 4]] * 2] * 3),
        "profile_non_finite": mean(profiles=[[[math.inf, 2, 3, 4]] * 2] * 3),
        "profile_nan": mean(profiles=[[[math.nan, 2, 3, 4]] * 2] * 3),
        "profile_none": mean(profiles=[[[None, 2, 3, 4]] * 2] * 3),
        "profiles_missing": attempt(
            lambda: SwitchbackTrajectoryBaseline(
                assignment=unit, metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(3), cycles_per_unit=2,
            )
        ),
        "delta_ref_nan": mean(delta_ref=math.nan),
        "delta_ref_infinite": mean(delta_ref=math.inf),
        "delta_ref_string": mean(delta_ref="2"),
        "delta_ref_boolean": mean(delta_ref=True),
        "delta_ref_mapping_one_arm": mean(delta_ref={"treatment": 1.0}),
        "delta_ref_scalar_several_arms": mean(fixed(4, {"B": 1, "C": 1}, "unit_cycle"), delta_ref=1.0),
        "delta_ref_missing_arm": mean(fixed(4, {"B": 1, "C": 1}, "unit_cycle"), delta_ref={"B": 1.0}),
        "delta_ref_extra_arm": mean(
            fixed(4, {"B": 1, "C": 1}, "unit_cycle"), delta_ref={"B": 1.0, "C": 1.0, "D": 1.0}
        ),
        "delta_ref_arm_non_finite": mean(
            fixed(4, {"B": 1, "C": 1}, "unit_cycle"), delta_ref={"B": 1.0, "C": math.nan}
        ),
        "metric_empty": mean(metric=""),
        "unknown_field": mean(note="x"),
        "aggregation_any_on_trajectory": mean(aggregation="any"),
        "estimand_renamed": mean(estimand="retained_window_conversion_difference"),
        "profile_source_unknown": mean(profile_source="guessed"),
        "assignment_not_a_switchback": attempt(
            lambda: SwitchbackTrajectoryBaseline(
                assignment="fixed", metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(3), cycles_per_unit=2, profiles=profiles,
            )
        ),
        "assignment_as_mapping": attempt(
            lambda: SwitchbackTrajectoryBaseline(
                assignment=unit.model_dump(), metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(3), cycles_per_unit=2, profiles=profiles,
            ).assignment
            == unit
        ),
        "risk_below_zero": rate(untreated_risk=-0.1),
        "risk_above_one": rate(untreated_risk=1.1),
        "risk_nan": rate(untreated_risk=math.nan),
        "risk_string": rate(untreated_risk="0.4"),
        "risk_missing": attempt(
            lambda: SwitchbackConversionBaseline(
                assignment=unit, metric="converted", control_group="control",
                treatment_group="treatment", roster=roster(3), cycles_per_unit=2,
            )
        ),
        "conversion_profiles_given": rate(profiles=profiles),
        "conversion_aggregation_sum": rate(aggregation="sum"),
        "conversion_same_groups": rate(treatment_group="control"),
        "conversion_roster_unsorted": rate(roster=("b", "a", "c")),
        "conversion_cycles_zero": rate(cycles_per_unit=0),
    }  # fmt: skip


@call("refuse.pilot_arrays", "from_pilot arrays that do not form a complete, supported pilot")
def _() -> Any:
    unit, block = fixed(4, 2, "unit_cycle"), fixed(3, 1, "shared_block")
    arms = labels(unit, 4, 3)
    good = {"observed": totals(arms, UNIT_SHIFTS), "treated": masks(arms, unit)}
    three = fixed(4, {"B": 1, "C": 1}, "unit_cycle")
    three_arms = labels(three, 4, 3, **ABC)
    three_good = {"observed": totals(three_arms, {"B": 2}), "treated": masks(three_arms, three)}

    def mean(assignment: Any = unit, units: int = 4, delta_ref: Any = 2.0, **arrays: Any) -> Any:
        options = {
            "assignment": assignment,
            "metric": "orders",
            "control_group": "A" if several(assignment) else "control",
            "treatment_group": "B" if several(assignment) else "treatment",
            "roster": roster(units),
            "delta_ref": delta_ref,
            **(three_good if several(assignment) else good),
            **arrays,
        }
        return attempt(lambda: SwitchbackTrajectoryBaseline.from_pilot(**options))

    def rate(assignment: Any, units: int, cycles: int, change: Callable[[Any, Any], Any]) -> Any:
        def build() -> Any:
            drawn = labels(assignment, units, cycles)
            observed, treated = change(events(drawn, UNIT_RISKS), masks(drawn, assignment))
            return SwitchbackConversionBaseline.from_pilot(
                assignment=assignment, metric="converted", control_group="control",
                treatment_group="treatment", roster=roster(units), observed=observed,
                treated=treated, delta_ref=0.0,
            )  # fmt: skip

        return attempt(build)

    def put(values: Any, where: tuple[int, int, int], value: Any) -> Any:
        copied = copy.deepcopy(values)
        copied[where[0]][where[1]][where[2]] = value
        return copied

    def orders(units: int, cycles: int, ct: Callable[[int, int], bool]) -> Any:
        """A paired pilot with the CT orders chosen outright."""
        treated = [[[0, 1] if ct(u, c) else [1, 0] for c in range(cycles)] for u in range(units)]
        observed = [[[0, 1] for _ in range(cycles)] for _ in range(units)]
        return observed, treated

    def paired_pilot(
        assignment: Any, units: int, cycles: int, ct: Callable[[int, int], bool]
    ) -> Any:
        return rate(assignment, units, cycles, lambda *_: orders(units, cycles, ct))

    always_treated_first = [[[1, 1, 0, 0] for _ in range(3)] for _ in range(4)]
    shared_arms = labels(block, 3, 12)
    shared_observed, shared_treated = totals(shared_arms, UNIT_SHIFTS), masks(shared_arms, block)
    other_schedule = copy.deepcopy(shared_treated)
    other_schedule[1][0] = other_schedule[1][0][1:] + other_schedule[1][0][:1]
    half, shared_half = paired(0.5, shared=False), paired(0.5, shared=True)
    return {
        "assignment_is_a_mapping": mean(unit.model_dump()),
        "assignment_is_none": mean(None),
        "coin_law": mean(coin("unit_cycle"), observed=[[[1]] * 3] * 4, treated=[[[1]] * 3] * 4),
        "treated_mapping_for_one_arm": mean(treated={"treatment": good["treated"]}),
        "treated_array_for_several_arms": mean(three, treated=three_good["treated"]["B"]),
        "treated_mapping_missing_arm": mean(three, treated={"B": three_good["treated"]["B"]}),
        "treated_mapping_extra_arm": mean(
            three, treated={**three_good["treated"], "D": three_good["treated"]["B"]}
        ),
        "arms_share_a_position": mean(
            three, treated={"B": three_good["treated"]["B"], "C": three_good["treated"]["B"]}
        ),
        "ragged_observed": mean(observed=[row[:-1] if i else row for i, row in enumerate(good["observed"])]),
        "two_dimensions": mean(observed=[row[0] for row in good["observed"]]),
        "positions_differ_from_design": mean(
            observed=[[row[:3] for row in rows] for rows in good["observed"]]
        ),
        "treated_shape_differs": mean(treated=[rows[:-1] for rows in good["treated"]]),
        "ragged_treated": mean(
            treated=[rows[:-1] if i else rows for i, rows in enumerate(good["treated"])]
        ),
        "empty": mean(observed=[], treated=[], units=0),
        "roster_is_a_string": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=unit, metric="orders", control_group="control",
                treatment_group="treatment", roster="abcd", delta_ref=2.0, **good,
            )
        ),
        "roster_too_short": mean(units=3),
        "roster_not_strings": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=unit, metric="orders", control_group="control",
                treatment_group="treatment", roster=[1, 2, 3, 4], delta_ref=2.0, **good,
            )
        ),
        "roster_duplicate_names": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=unit, metric="orders", control_group="control",
                treatment_group="treatment", roster=["a", "a", "b", "c"], delta_ref=2.0, **good,
            )
        ),
        "indicator_two": mean(treated=put(good["treated"], (0, 0, 0), 2)),
        "indicator_half": mean(treated=put(good["treated"], (0, 0, 0), 0.5)),
        "indicator_none": mean(treated=put(good["treated"], (0, 0, 0), None)),
        "indicator_booleans": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=unit, metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(4), delta_ref=2.0,
                observed=good["observed"], treated=np.array(good["treated"], dtype=bool),
            )
            == SwitchbackTrajectoryBaseline.from_pilot(
                assignment=unit, metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(4), delta_ref=2.0, **good,
            )
        ),
        "treated_count_differs": mean(treated=put(good["treated"], (0, 0, good["treated"][0][0].index(0)), 1)),
        "shared_members_differ": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=block, metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(3), delta_ref=2.0,
                observed=shared_observed, treated=other_schedule,
            )
        ),
        "one_unit": mean(observed=good["observed"][:1], treated=good["treated"][:1], units=1),
        "one_shared_block": attempt(
            lambda: SwitchbackTrajectoryBaseline.from_pilot(
                assignment=block, metric="orders", control_group="control",
                treatment_group="treatment", roster=roster(3), delta_ref=2.0,
                observed=[rows[:1] for rows in shared_observed],
                treated=[rows[:1] for rows in shared_treated],
            )
        ),
        "position_never_control": mean(treated=always_treated_first),
        "total_nan": mean(observed=put(good["observed"], (0, 0, 0), math.nan)),
        "total_infinite": mean(observed=put(good["observed"], (0, 0, 0), math.inf)),
        "total_none": mean(observed=put(good["observed"], (0, 0, 0), None)),
        "total_text": mean(observed=put(good["observed"], (0, 0, 0), "many")),
        "delta_ref_nan": mean(delta_ref=math.nan),
        "delta_ref_none": mean(delta_ref=None),
        "delta_ref_mapping_one_arm": mean(delta_ref={"treatment": 2.0}),
        "delta_ref_scalar_several_arms": mean(three, delta_ref=2.0),
        "conversion_not_binary": rate(unit, 4, 3, lambda y, z: (put(y, (0, 0, 0), 2), z)),
        "conversion_fraction": rate(unit, 4, 3, lambda y, z: (put(y, (0, 0, 0), 0.5), z)),
        "conversion_booleans": rate(
            unit, 4, 3, lambda y, z: (np.array(y, dtype=bool), z)
        ),
        "conversion_coin_law": attempt(
            lambda: SwitchbackConversionBaseline.from_pilot(
                assignment=coin("unit_cycle"), metric="converted", control_group="control",
                treatment_group="treatment", roster=roster(4), observed=[[[1]] * 3] * 4,
                treated=[[[1]] * 3] * 4, delta_ref=0.0,
            )
        ),
        "paired_unit_all_ct": paired_pilot(half, 12, 3, lambda u, c: True),
        "paired_unit_one_tc_of_36": paired_pilot(half, 12, 3, lambda u, c: (u, c) != (0, 0)),
        "paired_unit_balanced": paired_pilot(half, 12, 3, lambda u, c: (u + c) % 2 == 0),
        "paired_shared_all_ct": paired_pilot(shared_half, 2, 12, lambda u, c: True),
        # One CT block of n at probability one half: the two-sided p-value is (n + 1) / 2**(n - 1),
        # above 1e-6 at 24 blocks and below it at 26.
        "paired_shared_one_ct_of_24": paired_pilot(shared_half, 2, 24, lambda u, c: c == 0),
        "paired_shared_one_ct_of_26": paired_pilot(shared_half, 2, 26, lambda u, c: c == 0),
        "paired_shared_members_differ": paired_pilot(shared_half, 2, 12, lambda u, c: (u + c) % 2 == 0),
        "paired_one_unit": paired_pilot(half, 1, 12, lambda u, c: c % 2 == 0),
    }  # fmt: skip


def refused(baseline: Any, plan: Any = ORDERS, **options: Any) -> Any:
    """A grid request expected to refuse: records the refusal, or what was accepted."""
    settings = {"sizes": (8,), "effects": (1.0,), "repetitions": 8, **options}
    return attempt(lambda: type(grid(baseline, plan, **settings)).__name__)


@call("refuse.grid_requests", "Grid requests refused before any simulation")
def _() -> Any:
    unit, block, rate = unit_pilot(), shared_pilot(), conversion_fixed_unit()
    arms = several_unit_pilot()
    control_as_arm = specified(
        fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 3, 2, control_group="B", treatment_group="C",
        delta_ref={"B": 1.0, "C": 1.0},
    )  # fmt: skip
    return {
        "sizes_missing": attempt(lambda: grid(unit, ORDERS, effects=(1.0,))),
        "effects_missing": attempt(lambda: grid(unit, ORDERS, sizes=(8,))),
        "sizes_empty": refused(unit, sizes=()),
        "effects_empty": refused(unit, effects=()),
        "sizes_a_number": refused(unit, sizes=8),
        "sizes_a_generator": refused(unit, sizes=(n for n in (8, 12))),
        "sizes_a_string": refused(unit, sizes="8"),
        "size_one": refused(unit, sizes=(1, 8)),
        "size_zero": refused(unit, sizes=(0,)),
        "size_negative": refused(unit, sizes=(-8,)),
        "size_float": refused(unit, sizes=(8.0,)),
        "size_boolean": refused(unit, sizes=(True, 8)),
        "size_none": refused(unit, sizes=(None,)),
        "sizes_duplicate": refused(unit, sizes=(8, 8)),
        "effects_a_number": refused(unit, effects=1.0),
        "effects_a_string": refused(unit, effects="1.0"),
        "effects_bytes": refused(unit, effects=b"1"),
        "effects_a_generator": refused(unit, effects=(d for d in (1.0, 2.0))),
        "effects_mapping_one_arm": refused(unit, effects={"treatment": (1.0,)}),
        "effects_duplicate": refused(unit, effects=(1.0, 1.0)),
        "effects_duplicate_as_integer": refused(unit, effects=(1.0, 1)),
        "effect_nan": refused(unit, effects=(math.nan,)),
        "effect_infinite": refused(unit, effects=(math.inf,)),
        "effect_string": refused(unit, effects=("1.0",)),
        "effect_boolean": refused(unit, effects=(True,)),
        "effect_none": refused(unit, effects=(None,)),
        "effect_too_large_integer": refused(unit, effects=(10**400,)),
        "several_effects_missing_arm": refused(arms, effects={"B": (1.0,)}),
        "several_effects_extra_arm": refused(arms, effects={"B": (1.0,), "C": (1.0,), "D": (1.0,)}),
        "several_effects_control_named": refused(arms, effects={"A": (1.0,), "B": (1.0,), "C": (1.0,)}),
        "several_effects_empty_arm": refused(arms, effects={"B": (1.0,), "C": ()}),
        "several_effects_duplicate_in_arm": refused(arms, effects={"B": (1.0, 1.0), "C": (1.0,)}),
        "several_effects_arm_scalar": refused(arms, effects={"B": 1.0, "C": 1.0}),
        "control_named_as_arm": refused(control_as_arm),
        "cycles_on_shared": refused(block, cycles=12),
        "cycles_on_shared_conversion": refused(
            conversion_fixed_shared(), CONVERTED, metrics=CONVERSION, effects=(0.1,), cycles=3
        ),
        "cycles_zero": refused(unit, cycles=0),
        "target_power_string": refused(unit, target_power="0.8"),
        "target_power_none": refused(unit, target_power=None),
        "mc_error_string": refused(unit, mc_error="0.05"),
        "repetitions_none": refused(unit, repetitions=None),
        "seed_string": refused(unit, seed="7"),
        "conversion_effect_above_one": refused(
            rate, CONVERTED, metrics=CONVERSION, effects=(0.1, 0.7)
        ),
        "conversion_effect_below_zero": refused(
            rate, CONVERTED, metrics=CONVERSION, effects=(-0.6,)
        ),
        "conversion_effect_one_ulp_past": refused(
            declared_risk(fixed(4, 2, "unit_cycle"), 2, 3, 0.25), CONVERTED, metrics=CONVERSION,
            effects=(math.nextafter(0.75, 1.0),),
        ),
        "coin_conversion_unit": refused(
            declared_risk(coin("unit_cycle"), 2, 3, 0.4), CONVERTED, metrics=CONVERSION,
            effects=(0.1,),
        ),
        "coin_conversion_shared": refused(
            declared_risk(coin("shared_block"), 2, 3, 0.4), CONVERTED, metrics=CONVERSION,
            effects=(0.1,),
        ),
        "metric_differs_from_plan": refused(unit, CONVERTED, metrics=CONVERSION),
    }  # fmt: skip


@call("refuse.search_requests", "Search requests refused: axes, counts, arms, effects, targets")
def _() -> Any:
    unit, block, arms = unit_pilot(), shared_pilot(), several_unit_pilot()
    rate = conversion_fixed_unit()

    def sized(*args: Any, **options: Any) -> Any:
        return attempt(lambda: size(*args, **options).status)

    def least(*args: Any, **options: Any) -> Any:
        return attempt(lambda: smallest(*args, **options).status)

    return {
        "size_both_axes": sized(1.0, unit, ORDERS, units=6, cycles=10),
        "size_shared_units": sized(2.0, block, ORDERS, units=3),
        "size_shared_cycles": sized(2.0, block, ORDERS, cycles=12),
        "size_shared_both": sized(2.0, block, ORDERS, units=3, cycles=12),
        "size_units_one": sized(1.0, unit, ORDERS, units=1),
        "size_units_zero": sized(1.0, unit, ORDERS, units=0),
        "size_units_float": sized(1.0, unit, ORDERS, units=6.0),
        "size_units_boolean": sized(1.0, unit, ORDERS, units=True),
        "size_cycles_zero": sized(1.0, unit, ORDERS, cycles=0),
        "size_cycles_float": sized(1.0, unit, ORDERS, cycles=10.0),
        "size_unknown_arm": sized(2.0, arms, ORDERS, arm="D"),
        "size_control_as_arm": sized(2.0, arms, ORDERS, arm="A"),
        "size_arm_on_two_arms": sized(1.0, unit, ORDERS, arm="treatment"),
        "size_other_arm_on_two_arms": sized(1.0, unit, ORDERS, arm="B"),
        "size_effect_mapping_missing_arm": sized({"B": 2.0}, arms, ORDERS),
        "size_effect_mapping_extra_arm": sized({"B": 2.0, "C": 2.0, "D": 2.0}, arms, ORDERS),
        "size_effect_mapping_on_two_arms": sized({"treatment": 1.0}, unit, ORDERS),
        "size_effect_mapping_wrong_name": sized({"B": 1.0}, unit, ORDERS),
        "size_effect_nan": sized(math.nan, unit, ORDERS),
        "size_effect_infinite": sized(math.inf, unit, ORDERS),
        "size_effect_string": sized("1.0", unit, ORDERS),
        "size_effect_none": sized(None, unit, ORDERS),
        "size_effect_boolean": sized(True, unit, ORDERS),
        "size_effect_in_arm_non_finite": sized({"B": 2.0, "C": math.nan}, arms, ORDERS),
        "size_conversion_effect_past_one": sized(0.7, rate, CONVERTED, metrics=CONVERSION),
        "size_conversion_effect_below_zero": sized(-0.7, rate, CONVERTED, metrics=CONVERSION),
        "size_target_zero": sized(1.0, unit, ORDERS, target_power=0.0),
        "size_target_one": sized(1.0, unit, ORDERS, target_power=1.0),
        "size_target_nan": sized(1.0, unit, ORDERS, target_power=math.nan),
        "size_target_above_one": sized(1.0, unit, ORDERS, target_power=1.5),
        "size_target_string": sized(1.0, unit, ORDERS, target_power="0.8"),
        "size_target_none": sized(1.0, unit, ORDERS, target_power=None),
        "size_coin_conversion_unit": sized(
            0.1, declared_risk(coin("unit_cycle"), 2, 3, 0.4), CONVERTED, metrics=CONVERSION
        ),
        "size_coin_conversion_shared": sized(
            0.1, declared_risk(coin("shared_block"), 2, 3, 0.4), CONVERTED, metrics=CONVERSION
        ),
        "smallest_shared_cycles": least(24, block, ORDERS, cycles=12),
        "smallest_n_one": least(1, unit, ORDERS),
        "smallest_n_zero": least(0, unit, ORDERS),
        "smallest_n_float": least(12.0, unit, ORDERS),
        "smallest_n_boolean": least(True, unit, ORDERS),
        "smallest_n_none": least(None, unit, ORDERS),
        "smallest_cycles_zero": least(12, unit, ORDERS, cycles=0),
        "smallest_cycles_float": least(12, unit, ORDERS, cycles=5.0),
        "smallest_n_past_window_budget": least(70000, unit, ORDERS),
        "smallest_cycles_past_window_budget": least(12, unit, ORDERS, cycles=6000),
        "smallest_unknown_arm": least(10, arms, ORDERS, arm="D"),
        "smallest_arm_on_two_arms": least(12, unit, ORDERS, arm="treatment"),
        "smallest_target_zero": least(12, unit, ORDERS, target_power=0.0),
        "smallest_target_one": least(12, unit, ORDERS, target_power=1.0),
        "smallest_target_string": least(12, unit, ORDERS, target_power="0.8"),
        "smallest_coin_conversion_unit": least(
            8, declared_risk(coin("unit_cycle"), 2, 3, 0.4), CONVERTED, metrics=CONVERSION
        ),
    }


@call("refuse.other_planners", "Planners and baselines that the pilot route does not reach")
def _() -> Any:
    unit = unit_pilot()
    moments = SwitchbackBaseline(
        assignment=paired(0.5, shared=False),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        aggregation="sum",
        estimand="retained_window_total_difference",
        cycles_per_unit=2,
        delta_ref=0.0,
        sd_a=2.0,
        sd_g=0.0,
        rho=0.0,
    )
    return {
        "achieved_power_with_trajectory": attempt(
            lambda: switchback_achieved_power(8, 1.0, unit, ORDERS)
        ),
        "achieved_power_with_conversion": attempt(
            lambda: switchback_achieved_power(8, 0.2, conversion_fixed_unit(), CONVERTED)
        ),
        "moments_units": attempt(lambda: size(1.0, moments, ORDERS, units=6).status),
        "moments_cycles": attempt(lambda: size(1.0, moments, ORDERS, cycles=4).status),
        "moments_smallest_cycles": attempt(lambda: smallest(12, moments, ORDERS, cycles=4).status),
        "moments_into_grid": refused(moments),
        "fixed_count_moments": attempt(
            lambda: SwitchbackBaseline(
                assignment=fixed(4, 2, "unit_cycle"), metric="orders", control_group="control",
                treatment_group="treatment", aggregation="sum",
                estimand="retained_window_total_difference", cycles_per_unit=2, delta_ref=0.0,
                sd_a=2.0, sd_g=0.0, rho=0.0,
            )
        ),
        "several_arm_fixed_count_moments": attempt(
            lambda: SwitchbackBaseline(
                assignment=fixed(4, {"B": 1, "C": 1}, "unit_cycle"), metric="orders",
                control_group="A", treatment_group="B", aggregation="sum",
                estimand="retained_window_total_difference", cycles_per_unit=2, delta_ref=0.0,
                sd_a=2.0, sd_g=0.0, rho=0.0,
            )
        ),
    }  # fmt: skip


@call("refuse.argument_types", "Baselines of the wrong type in each entry point")
def _() -> Any:
    unit = unit_pilot()
    out: dict[str, Any] = {}
    for name, baseline in (
        ("none", None),
        ("mapping", unit.model_dump()),
        ("json", unit.model_dump_json()),
        ("rule", grid(unit, sizes=(4,), effects=(1.0,), repetitions=1).procedure),
        ("a_grid", grid(unit, sizes=(4,), effects=(1.0,), repetitions=1)),
    ):
        out[name] = {
            "grid": refused(baseline),
            "size": attempt(lambda baseline=baseline: size(1.0, baseline, ORDERS).status),
            "smallest": attempt(lambda baseline=baseline: smallest(8, baseline, ORDERS).status),
        }
    return out


# --------------------------------------------------------------------------------------
# Draws: what the fixed seeds give
# --------------------------------------------------------------------------------------


@call("random.search_is_fixed", "The searches have no public seed: repeats are identical")
def _() -> Any:
    unit, rate = unit_pilot(), conversion_paired_unit()
    first, least = size(1.0, unit, ORDERS), smallest(12, unit, ORDERS)
    converted = size(0.2, rate, CONVERTED, metrics=CONVERSION)
    return {
        "after_other_searches_equal": size(1.0, unit, ORDERS) == first,
        "smallest_repeat_equal": smallest(12, unit, ORDERS) == least,
        "conversion_repeat_equal": size(0.2, rate, CONVERTED, metrics=CONVERSION) == converted,
        # Each search starts both of its streams afresh; stage two has a stream of its own.
        "reported_points": {"size": norm(first.points), "smallest": norm(least.points)},
    }


@call("random.draws_by_law", "Counts drawn at fixed seeds for each law: one cell, small sizes")
def _() -> Any:
    """Small sizes expose admission failures, zero standard errors and decision failures."""
    out: dict[str, Any] = {}
    means = {
        "trajectory_unit": unit_pilot,
        "trajectory_shared": shared_pilot,
        "trajectory_several_unit": several_unit_pilot,
        "trajectory_several_shared": several_shared_pilot,
        "doc_shared_4_of_5": doc_pilot,
    }
    rates = {
        "conversion_fixed_unit": conversion_fixed_unit,
        "conversion_fixed_shared": conversion_fixed_shared,
        "conversion_paired_unit": conversion_paired_unit,
        "conversion_paired_shared": conversion_paired_shared,
        "conversion_several_unit": conversion_several_unit,
        "conversion_several_shared": conversion_several_shared,
    }
    for seed in (0, 1):
        for name, build in means.items():
            out[f"{name}:seed={seed}"] = attempt(
                lambda build=build, seed=seed: (
                    grid(
                        build(), sizes=(2, 3, 5), effects=(3.0,), repetitions=200, seed=seed
                    ).points
                )
            )
        for name, build in rates.items():
            out[f"{name}:seed={seed}"] = attempt(
                lambda build=build, seed=seed: grid(
                    build(), None, metrics=CONVERSION, sizes=(2, 3, 5), effects=(0.3,),
                    repetitions=200, seed=seed,
                ).points
            )  # fmt: skip
    return out


# --------------------------------------------------------------------------------------
# Directed cases: one behaviour each, added where the calls above were thin
# --------------------------------------------------------------------------------------


@call("directed.conversion_shifted_null", "A conversion guardrail: the null moves the [0, 1] cap")
def _() -> Any:
    """The largest admissible effect is measured from the shifted null, on either side."""
    unit = fixed(4, 2, "unit_cycle")

    def plan(margin: float) -> Any:
        return AnalysisPlan(
            primary=["visits"],
            guardrails=[ExperimentMetric(metric="converted", margin_abs=margin)],
        )

    def metrics(direction: str) -> list[Any]:
        return [
            MetricSpec(name="converted", type="conversion", preferred_direction=direction),
            OTHER,
        ]

    out: dict[str, Any] = {}
    for name, risk, direction, n in (
        ("increase_risk_0.4", 0.4, "increase", 30),
        ("increase_risk_0.97", 0.97, "increase", 30),
        ("increase_risk_0.97_few", 0.97, "increase", 4),
        ("decrease_risk_0.4", 0.4, "decrease", 30),
        ("decrease_risk_0.03", 0.03, "decrease", 30),
        ("increase_risk_1", 1.0, "increase", 30),
        ("decrease_risk_0", 0.0, "decrease", 30),
    ):
        pilot = declared_risk(unit, 6, 5, risk)
        out[name] = told(
            lambda pilot=pilot, direction=direction, n=n: smallest(
                n, pilot, plan(0.05), metrics=metrics(direction)
            ),
            pilot,
        )
    pilot = declared_risk(unit, 6, 5, 0.4)
    out["size_above_the_null"] = told(
        lambda: size(0.1, pilot, plan(0.05), metrics=metrics("increase")), pilot
    )
    out["size_at_the_null"] = told(
        lambda: size(-0.05, pilot, plan(0.05), metrics=metrics("increase")), pilot
    )
    out["grid"] = curve(
        pilot,
        plan(0.05),
        metrics=metrics("increase"),
        sizes=(12, 30),
        effects=(-0.05, 0.0, 0.1),
        repetitions=256,
        seed=6,
    )
    return out


@call("directed.placement_at_target", "A first rung whose placement power equals the target")
def _() -> Any:
    """Two stores reject 62 of the 256 placement studies at +4: a target of 62/256 is met
    by the first rung, and one of 63/256 is not."""
    pilot = unit_pilot()
    return each(
        {
            "target_62_of_256": lambda: size(4.0, pilot, ORDERS, target_power=62 / 256),
            "target_63_of_256": lambda: size(4.0, pilot, ORDERS, target_power=63 / 256),
        },
        pilot,
    )


@call("directed.joint_mde_over_arms", "The joint smallest effect is the arm farthest from the null")
def _() -> Any:
    """Each arm attains at its own first effect; the joint answer takes the farther one."""
    pilot = several_unit_pilot()
    options = {"sizes": (30, 60), "repetitions": 256, "seed": 4}
    up = grid(pilot, ORDERS, effects={"B": (2.0, 4.0), "C": (3.0, 6.0)}, **options)
    down = grid(
        pilot,
        AnalysisPlan(primary=["orders"], alternative="less"),
        effects={"B": (-2.0, -4.0), "C": (-3.0, -6.0)},
        **options,
    )
    decrease = grid(
        pilot,
        ORDERS,
        metrics=[MetricSpec(name="orders", preferred_direction="decrease")],
        effects={"B": (-2.0, -4.0, 2.0), "C": (-3.0, -6.0, 3.0)},
        **options,
    )
    return {
        "increase": {"statuses": up.to_frame(backend="polars"), **selections(up)},
        "less": {"statuses": down.to_frame(backend="polars"), **selections(down)},
        "two_sided_decrease": {
            "statuses": decrease.to_frame(backend="polars"),
            **selections(decrease),
        },
    }


@call("directed.size_not_attained", "A size search whose one reported size clearly falls short")
def _() -> Any:
    """Stage one places the crossing at the sixteen-block ceiling by luck; at full precision
    the upper bound there is below the target, so no size is returned."""
    pilot = specified(fixed(3, 1, "shared_block"), 2, 2, salt=2)
    return told(lambda: size(2.0, pilot, ORDERS, target_power=171 / 256), pilot)


@call("directed.bisection_at_target", "A bisected size whose power equals the target")
def _() -> Any:
    """At +1, 24 stores reject 857 of the 1,024 bisection studies: a target of 857/1024 is met
    there, and one of 858/1024 is not."""
    pilot = unit_pilot()
    return each(
        {
            f"target_{hits}_of_1024": (
                lambda hits=hits: size(1.0, pilot, ORDERS, target_power=hits / 1024)
            )
            for hits in (857, 858)
        },
        pilot,
    )


@call("directed.effect_step_at_target", "A first effect step whose power equals the target")
def _() -> Any:
    """At an offset of 1e30 the pilot's spread rounds away and the first step is 1.0 whatever
    the target. It rejects 155 of 256 studies: the search goes down from there at a target of
    155/256 and up at 156/256."""
    assignment = fixed(4, 2, "unit_cycle")
    arms = labels(assignment, 6, 5)
    pilot = with_totals(totals(arms, UNIT_SHIFTS, offset=10**30), assignment, arms)
    return each(
        {
            f"target_{hits}_of_256": (
                lambda hits=hits: smallest(12, pilot, ORDERS, target_power=hits / 256)
            )
            for hits in (155, 156)
        },
        pilot,
    )


@call("directed.conversion_effect_per_arm", "Conversion arms with different treated risks")
def _() -> Any:
    """Arms that share a treated risk draw their windows together; other arms draw in turn."""
    unit, block = conversion_several_unit(), conversion_several_shared()
    options = {"metrics": CONVERSION}
    return {
        **each(
            {
                "unit_different": lambda: size({"B": 0.2, "C": 0.3}, unit, CONVERTED, **options),
                "unit_equal": lambda: size({"B": 0.2, "C": 0.2}, unit, CONVERTED, **options),
                "unit_one_number": lambda: size(0.2, unit, CONVERTED, **options),
                "unit_opposite_arm_C": lambda: size(
                    {"B": 0.3, "C": -0.2}, unit, CONVERTED, arm="C", **options
                ),
                "unit_other_arm_past_one": lambda: size(
                    {"B": 0.2, "C": 0.9}, unit, CONVERTED, arm="B", **options
                ),
            },
            unit,
        ),
        "shared_different": told(
            lambda: size({"B": 0.3, "C": 0.2}, block, CONVERTED, **options), block
        ),
    }


@call("directed.paired_sides", "Paired orders judged on one side, and against a shifted null")
def _() -> Any:
    unit, block = conversion_paired_unit(), conversion_paired_shared()

    def plan(side: str) -> Any:
        return AnalysisPlan(primary=["converted"], alternative=side, alpha=0.1)

    guard = AnalysisPlan(
        primary=["visits"], guardrails=[ExperimentMetric(metric="converted", margin_abs=0.1)]
    )

    def declared(direction: str) -> list[Any]:
        metric = MetricSpec(name="converted", type="conversion", preferred_direction=direction)
        return [metric, OTHER]

    settings = {"sizes": (6, 30), "effects": (-0.2, 0.0, 0.2), "repetitions": 256, "seed": 3}
    out: dict[str, Any] = {}
    for name, pilot in (("unit", unit), ("shared", block)):
        for side in ("greater", "less"):
            out[f"{name}_{side}"] = curve(pilot, plan(side), metrics=CONVERSION, **settings)
        for direction in ("increase", "decrease"):
            out[f"{name}_guardrail_{direction}"] = curve(
                pilot, guard, metrics=declared(direction), **settings
            )
    out["smallest_guardrail"] = told(
        lambda: smallest(40, unit, guard, metrics=declared("increase")), unit
    )
    return out


@call("directed.one_replicate_pilots", "Hand-built pilots of one store, one cycle or one block")
def _() -> Any:
    """``from_pilot`` needs two replicates; a hand-built pilot does not. A choice among one
    draws nothing from the stream."""
    unit, block = fixed(4, 2, "unit_cycle"), fixed(3, 1, "shared_block")
    options = {"sizes": (3, 12), "effects": (1.0, 3.0), "repetitions": 128, "seed": 5}
    names = {"control_group": "A", "treatment_group": "B", "delta_ref": {"B": 0.0, "C": 0.0}}
    several_arms = fixed(4, {"B": 1, "C": 1}, "unit_cycle")
    one_store = specified(unit, 1, 4)
    return {
        "one_store": curve(one_store, ORDERS, **options),
        "one_store_other_cycles": curve(one_store, ORDERS, cycles=3, **options),
        "one_cycle_run_for_three": curve(specified(unit, 5, 1), ORDERS, cycles=3, **options),
        "one_store_one_cycle": curve(specified(unit, 1, 1), ORDERS, cycles=6, **options),
        "one_store_several_arms": curve(specified(several_arms, 1, 3, **names), ORDERS, **options),
        "one_block": curve(specified(block, 2, 1), ORDERS, **options),
        "one_store_size": told(lambda: size(3.0, one_store, ORDERS), one_store),
    }


@call("directed.guardrail_over_arms", "A guardrail keeps the plan's whole level on every arm")
def _() -> Any:
    pilot = several_unit_pilot()
    plan = AnalysisPlan(
        primary=["visits"], guardrails=[ExperimentMetric(metric="orders", margin_abs=1.0)]
    )
    metrics = [MetricSpec(name="orders", preferred_direction="increase"), OTHER]
    return {
        "grid": judged(pilot, plan, metrics, sizes=(8, 20)),
        **each(
            {
                "size": lambda: size(0.5, pilot, plan, metrics=metrics),
                "smallest": lambda: smallest(10, pilot, plan, metrics=metrics),
            },
            pilot,
        ),
        "split_over_three_primaries_and_two_arms": judged(
            pilot,
            AnalysisPlan(primary=["orders", "visits", "basket"], alpha=0.1),
            [MetricSpec(name="orders"), OTHER, THIRD],
        ),
    }


@call("directed.small_levels", "Levels near the end of what each step can hold")
def _() -> Any:
    """The first effect step takes a normal quantile at one minus the tail, which reads 1.0
    once the tail is at or below 2**-54; the sizes need no such quantile."""
    unit, rate = unit_pilot(), conversion_paired_unit()

    def level(alpha: float, side: str = "two-sided", metric: str = "orders") -> Any:
        return AnalysisPlan(primary=[metric], alpha=alpha, alternative=side)

    out: dict[str, Any] = {
        f"smallest_{alpha!r}": told(lambda alpha=alpha: smallest(30, unit, level(alpha)), unit)
        for alpha in (1e-12, 3e-16, 1e-16)
    }
    out["smallest_one_sided_1e-16"] = told(
        lambda: smallest(30, unit, level(1e-16, "greater")), unit
    )
    out["size_1e-16"] = told(lambda: size(4.0, unit, level(1e-16)), unit)
    grid_options = {"sizes": (12, 60), "repetitions": 128, "seed": 2}
    for alpha in (0.499, 1e-310, 5e-324):
        for side in ("greater", "less"):
            effects = (4.0,) if side == "greater" else (-4.0,)
            out[f"mean_{side}_{alpha!r}"] = curve(
                unit, level(alpha, side), effects=effects, **grid_options
            )
            out[f"paired_{side}_{alpha!r}"] = curve(
                rate,
                level(alpha, side, "converted"),
                metrics=CONVERSION,
                effects=(0.4,) if side == "greater" else (-0.4,),
                **grid_options,
            )
    out["one_sided_half"] = refused(unit, level(0.5, "greater"))
    return out


@call("directed.named_single_arm", "A one-arm count given by name fails only when a study is drawn")
def _() -> Any:
    names = {"control_group": "A", "treatment_group": "B"}
    design = fixed(4, {"B": 2}, "unit_cycle")
    mean, rate = specified(design, 6, 5, **names), declared_risk(design, 6, 5, 0.4, **names)
    converted = {"metrics": CONVERSION}
    return {
        "size": told(lambda: size(1.0, mean, ORDERS), mean),
        "size_not_favorable": told(lambda: size(0.0, mean, ORDERS), mean),
        "smallest": told(lambda: smallest(12, mean, ORDERS), mean),
        "conversion_size": told(lambda: size(0.2, rate, CONVERTED, **converted), rate),
        "conversion_grid": refused(rate, CONVERTED, effects=(0.1,), **converted),
    }


@call("directed.arm_order", "Arms listed in another order give the same plan")
def _() -> Any:
    shift = {"B": 0.0, "C": 0.0}
    names = {"control_group": "A", "treatment_group": "B", "delta_ref": shift}
    one, other = (
        specified(fixed(5, counts, "unit_cycle"), 5, 4, **names)
        for counts in ({"B": 2, "C": 1}, {"C": 1, "B": 2})
    )
    late = {"control_group": "Z", "treatment_group": "B", "delta_ref": shift}
    options = {"sizes": (6, 12), "effects": (1.0, 3.0), "repetitions": 128, "seed": 5}
    first, second = (curve(b, ORDERS, **options) for b in (one, other))
    return {
        "as_listed": first,
        "same_points": first["points"] == second["points"],
        # The control's name sorts last here and first above: the draw does not read it.
        "control_sorts_last": curve(
            specified(fixed(5, {"B": 2, "C": 1}, "unit_cycle"), 5, 4, **late), ORDERS, **options
        ),
        "effects_listed_by_arm": curve(
            one,
            ORDERS,
            sizes=(6,),
            effects={"C": (3.0, 1.0), "B": (2.0,)},
            repetitions=128,
            seed=5,
        ),
    }


@call("directed.ceilings_by_design", "The window budget counts arms and, for a rate, the roster")
def _() -> Any:
    unit, block = several_unit_pilot(), several_shared_pilot()
    wide = declared_risk(fixed(4, 2, "shared_block"), 2000, 6, 0.4)
    return {
        "several_arms_stores": told(lambda: size(0.0001, unit, ORDERS, cycles=8000), unit),
        "several_arms_cycles": told(lambda: size(0.0001, unit, ORDERS, units=1000), unit),
        "several_arms_blocks": told(lambda: size(0.0001, block, ORDERS), block),
        "shared_rate": {
            key: value
            for key, value in told(
                lambda: size(0.0001, wide, CONVERTED, metrics=CONVERSION), wide
            ).items()
            if key != "baseline"
        },
    }


@call("directed.effect_lost_in_a_large_null", "A margin so large that small steps vanish into it")
def _() -> Any:
    """At a margin of 1e17 neighbouring effects are 16 apart, so distinct steps can name one
    effect."""
    pilot = unit_pilot()
    plan = AnalysisPlan(
        primary=["visits"], guardrails=[ExperimentMetric(metric="orders", margin_abs=1e17)]
    )
    metrics = [MetricSpec(name="orders", preferred_direction="increase"), OTHER]
    return told(lambda: smallest(12, pilot, plan, metrics=metrics), pilot)


@call("directed.plans_refused", "Plan options the compiled rule cannot follow, and a neutral side")
def _() -> Any:
    pilot = unit_pilot()
    orders = MetricSpec(name="orders")
    up = MetricSpec(name="orders", preferred_direction="increase")
    neutral = MetricSpec(name="orders", preferred_direction="neutral")
    guard = AnalysisPlan(
        primary=["visits"], guardrails=[ExperimentMetric(metric="orders", margin_abs=1.0)]
    )
    override = ExperimentMetric(metric="orders", decision_method={"name": "unadjusted"})
    return {
        "q": refused(pilot, AnalysisPlan(primary=["orders"], q=0.2)),
        "override": refused(pilot, AnalysisPlan(primary=[override])),
        "against_the_direction": refused(
            pilot, AnalysisPlan(primary=["orders"], alternative="less"), metrics=[up]
        ),
        "neutral_primary_less": judged(
            pilot, AnalysisPlan(primary=["orders"], alternative="less"), [neutral]
        ),
        "neutral_guardrail": refused(pilot, guard, metrics=[neutral, OTHER]),
        "another_metric_unassigned": refused(pilot, ORDERS, metrics=[orders, OTHER]),
        "no_plan_duplicate": refused(pilot, None, metrics=[orders, orders]),
    }


@call("directed.which_refusal_wins", "Requests with two faults: the one reported")
def _() -> Any:
    unit, block = unit_pilot(), shared_pilot()
    rate = declared_risk(fixed(4, 2, "unit_cycle"), 6, 5, 0.4)
    coin_unit = declared_risk(coin("unit_cycle"), 2, 3, 0.4)
    coin_shared = declared_risk(coin("shared_block"), 2, 3, 0.4)
    control_as_arm = specified(
        fixed(4, {"B": 1, "C": 1}, "unit_cycle"), 3, 2, control_group="B", treatment_group="C",
        delta_ref={"B": 1.0, "C": 1.0},
    )  # fmt: skip
    converted = {"metrics": CONVERSION}
    nan = math.nan

    def sized(*args: Any, **options: Any) -> Any:
        return attempt(lambda: size(*args, **options).status)

    def least(*args: Any, **options: Any) -> Any:
        return attempt(lambda: smallest(*args, **options).status)

    def pilot(**changes: Any) -> Any:
        """A four-store pilot with named faults, as a mean or a conversion."""
        design = changes.pop("assignment", fixed(4, 2, "unit_cycle"))
        kind = changes.pop("kind", SwitchbackTrajectoryBaseline)
        drawn = labels(fixed(4, 2, "unit_cycle"), 4, 3)
        options = {
            "assignment": design,
            "metric": "orders",
            "control_group": "control",
            "treatment_group": "treatment",
            "roster": roster(4),
            "observed": totals(drawn, UNIT_SHIFTS),
            "treated": masks(drawn, fixed(4, 2, "unit_cycle")),
            "delta_ref": 2.0,
            **changes,
        }
        return attempt(lambda: kind.from_pilot(**options))

    drawn = labels(fixed(4, 2, "unit_cycle"), 4, 3)
    marks, values = masks(drawn, fixed(4, 2, "unit_cycle")), totals(drawn, UNIT_SHIFTS)
    two = copy.deepcopy(marks)
    two[0][0][0] = 2
    three = copy.deepcopy(marks)
    three[0][0] = [1, 1, 1, 0]
    text = copy.deepcopy(values)
    text[0][0][0] = "many"
    never = [[[1, 1, 0, 0] for _ in range(3)] for _ in range(4)]
    return {
        "grid": {
            "baseline_and_plan": refused(None, "orders"),
            "plan_and_metrics": refused(unit, "orders", metrics=["visits"]),
            "metrics_and_cycles_on_shared": refused(block, ORDERS, metrics=["visits"], cycles=3),
            "coin_and_cycles": refused(coin_unit, CONVERTED, cycles=0, **converted),
            "coin_shared_and_target": refused(
                coin_shared, CONVERTED, effects=(0.1,), target_power=2.0, **converted
            ),
            "cycles_on_shared_and_target": refused(block, cycles=3, target_power=nan),
            "cycles_and_control_as_arm": refused(control_as_arm, cycles=0),
            "control_as_arm_and_target": refused(control_as_arm, target_power=2.0),
            "target_and_mc_error": refused(unit, target_power=nan, mc_error=nan),
            "target_range_and_mc_error": refused(unit, target_power=2.0, mc_error=nan),
            "target_and_repetitions": refused(unit, target_power=2.0, repetitions=0),
            "repetitions_and_seed": refused(unit, repetitions=0, seed=-1),
            "seed_and_sizes": refused(unit, seed=-1, sizes=8),
            "sizes_and_effects": refused(unit, sizes=8, effects=1.0),
            "effects_and_empty_sizes": refused(unit, sizes=(), effects=(nan,)),
            "empty_effects_and_size_one": refused(unit, sizes=(1,), effects=()),
            "size_one_and_budget": refused(unit, sizes=(1, 70000)),
            "budget_and_repetitions": refused(unit, sizes=(70000,), repetitions=2**53 + 1),
            "repetitions_and_duplicates": refused(unit, sizes=(8, 8), repetitions=2**53 + 1),
            "duplicates_and_domain": refused(
                rate, CONVERTED, sizes=(8, 8), effects=(0.9,), **converted
            ),
            "domain_and_mc_error": refused(
                rate, CONVERTED, effects=(0.9,), mc_error=5e-324, **converted
            ),
        },
        "size": {
            "plan_and_target": sized(1.0, unit, "orders", target_power=2.0),
            "target_and_arm": sized(1.0, unit, ORDERS, target_power=2.0, arm="B"),
            "arm_and_axes": sized(1.0, unit, ORDERS, arm="B", units=6, cycles=4),
            "axes_and_effect": sized(nan, unit, ORDERS, units=6, cycles=4),
            "units_and_effect": sized(nan, unit, ORDERS, units=1),
            "zero_effect_past_budget": sized(0.0, unit, ORDERS, units=40000),
            "zero_effect_on_a_coin": sized(0.0, coin_unit, CONVERTED, **converted),
            "wrong_side_outside_domain": sized(
                0.9, rate, AnalysisPlan(primary=["converted"], alternative="less"), **converted
            ),
            "budget_and_domain": sized(0.9, rate, CONVERTED, units=40000, **converted),
        },
        "smallest": {
            "target_and_arm": least(12, unit, ORDERS, target_power=2.0, arm="B"),
            "arm_and_n": least(1, unit, ORDERS, arm="B"),
            "n_and_cycles_on_shared": least(1, block, ORDERS, cycles=3),
            "n_and_cycles": least(1, unit, ORDERS, cycles=0),
            "budget_outside_domain": least(
                70000, declared_risk(fixed(4, 2, "unit_cycle"), 6, 5, 1.0), CONVERTED, **converted
            ),
        },
        "from_pilot": {
            "assignment_and_treated": pilot(assignment=None, treated={"treatment": marks}),
            "treated_and_named_arm": pilot(
                assignment=fixed(4, {"B": 2}, "unit_cycle"), treated={"B": marks}
            ),
            "ragged_treated_and_coin": pilot(
                assignment=coin("unit_cycle"), treated=[marks[0], marks[1][:1]]
            ),
            "coin_and_shape": pilot(assignment=coin("unit_cycle"), observed=values[:2]),
            "shape_and_roster": pilot(observed=values[:2], roster="ab"),
            "roster_and_indicator": pilot(roster="abcd", treated=two),
            "indicator_and_shift": pilot(treated=two, delta_ref=nan),
            "counts_and_support": pilot(treated=[three[0], *never[1:]]),
            "support_and_shift": pilot(treated=never, delta_ref=nan),
            "shift_and_totals": pilot(observed=text, delta_ref=nan),
            "totals_and_groups": pilot(observed=text, treatment_group="control"),
            "groups_and_metric": pilot(treatment_group="control", metric=""),
            "groups_and_roster": pilot(treatment_group="control", roster=["a", "a", "b", "c"]),
            "not_binary_and_groups": pilot(
                kind=SwitchbackConversionBaseline, treatment_group="control"
            ),
            "shift_and_not_binary": pilot(kind=SwitchbackConversionBaseline, delta_ref=nan),
        },
        "hand_built": {
            "shift_and_unknown_field": attempt(
                lambda: specified(fixed(4, 2, "unit_cycle"), 3, 2, delta_ref=nan, note="x")
            ),
            "groups_and_roster": attempt(
                lambda: specified(
                    fixed(4, 2, "unit_cycle"), 3, 2, treatment_group="control",
                    roster=("b", "a", "c"),
                )
            ),
            "roster_and_shape": attempt(
                lambda: specified(fixed(4, 2, "unit_cycle"), 3, 2, roster=("b", "a"))
            ),
            "coin_and_shape": attempt(lambda: specified(coin("unit_cycle"), 3, 2, roster=("a",))),
        },
    }  # fmt: skip


@call("directed.effect_bisection_at_target", "A bisected effect whose power equals the target")
def _() -> Any:
    """At an offset of 1e30 the first steps are 1.0 and 2.0 whatever the target. Halfway, 871 of
    1,024 studies reject: a target of 871/1024 is met there, and one of 872/1024 is not."""
    assignment = fixed(4, 2, "unit_cycle")
    arms = labels(assignment, 6, 5)
    pilot = with_totals(totals(arms, UNIT_SHIFTS, offset=10**30), assignment, arms)
    return each(
        {
            f"target_{hits}_of_1024": (
                lambda hits=hits: smallest(12, pilot, ORDERS, target_power=hits / 1024)
            )
            for hits in (871, 872)
        },
        pilot,
    )


@call("directed.ceiling_by_luck", "A ceiling reported although the largest size reaches the target")
def _() -> Any:
    """One pass of 256 studies at the sixteen-block limit falls short of 0.72; a grid at the
    same design clears it."""
    pilot = short_shared()
    return {
        "search": told(lambda: size(2.4, pilot, ORDERS, target_power=0.72), pilot),
        "grid": curve(
            pilot,
            ORDERS,
            sizes=(16,),
            effects=(2.4,),
            target_power=0.72,
            repetitions=16384,
            seed=1,
        ),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
