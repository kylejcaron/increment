"""Numeric snapshot of the public behaviour of switchback planning in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/sbplan_old.json.xz``.
This lane holds the closed forms, the schedule checks and the unit-cycle bounds: the moment-t
solvers over a ``SwitchbackBaseline``, the per-window closed form over a
``SwitchbackWindowBaseline``, ``switchback_schedule_refusal_probability`` and
``increment.power.unit_cycle``. Sizing by simulation from a pilot is the ``sbplan_sim`` script;
the three ``doc.*`` calls here that simulate are the ones the switchback analysis script already
held. Recording, comparing and the command line are shared with the other reference scripts:
``_record.py`` beside this file.

    python sbplan_old.py write <path.json>      record every call's public output
    python sbplan_old.py compare <path>         recompute and print every difference; exit 1 if any
    python sbplan_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.frame``, ``increment.power``, ``increment.power.unit_cycle``,
``increment.semantics.unit_cycle`` and ``increment.workflows``.
Inputs are literal or seeded; nothing touches the network or a warehouse. The unit-cycle
simulations take their seed through the public ``seed`` argument.

Call ids by group: ``doc`` (guide and reference examples), ``moment`` (paired-order solvers),
``window`` (coin per window), ``schedule`` (refusal probability), ``unitcycle`` (declared laws
and envelopes), ``pilot`` (baselines fitted by ``planning_baseline``), ``refuse``, ``state``
(results saved and read back), ``surface`` and ``directed`` (one behaviour each).
``moment.search_budget_exhausted`` is the slow call: about half the run.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import json
import pickle
import random
import sys
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from increment import (
    AnalysisPlan,
    ExperimentMetric,
    Method,
    MetricSpec,
    Randomized,
    SwitchbackObservationSchedule,
    draw_switchback_schedule,
    from_switchback_frame,
)
from increment.estimators import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
    UnitCycleVarianceEnvelope,
)
from increment.frame import from_switchback_panel
from increment.power import (
    ContrastDecisionProcedure,
    SwitchbackBaseline,
    SwitchbackPowerResult,
    SwitchbackWindowBaseline,
    SwitchbackWindowPowerResult,
    UnitCyclePowerLowerBoundResult,
    switchback_achieved_power,
    switchback_minimum_detectable_effect,
    switchback_profile_plan,
    switchback_required_blocks_or_units,
    switchback_schedule_refusal_probability,
    unit_cycle_power_lower_bound,
)
from increment.power.unit_cycle import (
    UnitCycleLawMoments,
    UnitCycleModelMdeResult,
    UnitCycleModelPowerResult,
    UnitCycleModelRequiredUnitsResult,
    unit_cycle_law_moments,
    unit_cycle_model_mde,
    unit_cycle_model_power,
    unit_cycle_model_required_units,
    unit_cycle_variance_envelope,
)
from increment.semantics.unit_cycle import (
    CenteredGammaInnovation,
    CenteredLognormalInnovation,
    NormalInnovation,
    ProspectiveAssumptionProvenance,
    UnitCycleCycleLaw,
    UnitCycleJointLaw,
    UnitCycleTypeLaw,
)
from increment.workflows import planning_baseline

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

Thunks = Mapping[str, Callable[[], Any]]


def each(cases: Thunks) -> dict[str, Any]:
    """Every named sub-result, each recorded or refused on its own."""
    return {name: attempt(thunk) for name, thunk in cases.items()}


# --------------------------------------------------------------------------------------
# Declarations: windows, order laws, plans
# --------------------------------------------------------------------------------------


def window(washout: int = 0, observation: int = 1, carryover: int = 0, burnout: int = 0) -> Any:
    return SwitchbackWindow(
        washout_steps=washout,
        observation_steps=observation,
        carryover_order=carryover,
        burnout_steps=burnout,
    )


def independent(p_ct: float = 0.5, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=p_ct), window=window(**win)
    )


def shared_order(p_ct: float = 0.5, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=p_ct), window=window(**win)
    )


def fixed_count(periods: int, treated: Any, grain: str, **win: int) -> Any:
    return SwitchbackAssignment(
        periods_per_cycle=periods,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        window=window(**win),
    )


def coin(probability: Any, grain: str = "unit_cycle", **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=probability, independence_unit=grain),
        window=window(**win),
    )


ORDERS = MetricSpec(name="orders")
OTHER = MetricSpec(name="other")
PLAN = AnalysisPlan(primary=["orders"])
HALF = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
ROLES = {"unit": "unit", "cycle": "cycle", "period": "period", "step": "step", "group": "group"}


def directed(direction: str | None) -> Any:
    return MetricSpec(name="orders", preferred_direction=direction)


def guardrail(margin: float, direction: str) -> tuple[Any, list[Any]]:
    """A plan that judges ``orders`` as a guardrail against a margin: the null moves off zero."""
    plan = AnalysisPlan(
        primary="other", guardrails=[ExperimentMetric(metric="orders", margin_abs=margin)]
    )
    return plan, [OTHER, directed(direction)]


def plans() -> dict[str, tuple[Any, Any]]:
    """Every plan and metric-declaration form the planners compile a rule from."""
    return {
        "no_plan": (None, None),
        "no_plan_two_metrics": (None, [ORDERS, OTHER]),
        "primary": (PLAN, None),
        "primary_as_name": (AnalysisPlan(primary="orders"), None),
        "greater_alpha_10": (
            AnalysisPlan(primary=["orders"], alternative="greater", alpha=0.1),
            None,
        ),
        "less": (AnalysisPlan(primary=["orders"], alternative="less"), None),
        "two_primaries": (AnalysisPlan(primary=["orders", "other"]), [ORDERS, OTHER]),
        "three_primaries_alpha_01": (
            AnalysisPlan(primary=["orders", "other", "third"], alpha=0.01),
            [ORDERS, OTHER, MetricSpec(name="third")],
        ),
        "prefers_decrease": (PLAN, [directed("decrease")]),
        "prefers_increase": (PLAN, [directed("increase")]),
        "prefers_neutral": (PLAN, [directed("neutral")]),
        "guardrail_increase": guardrail(0.5, "increase"),
        "guardrail_decrease": guardrail(0.5, "decrease"),
        "primary_margin": (
            AnalysisPlan(primary=ExperimentMetric(metric="orders", margin_abs=0.5)),
            [directed("increase")],
        ),
        "metrics_mapping": (PLAN, {"orders": "mean"}),
        "metrics_bare_name": (PLAN, "orders"),
        "metrics_bare_list": (PLAN, ["orders"]),
        "metrics_dict_entry": (PLAN, [{"name": "orders", "type": "mean"}]),
        "planned_as_conversion": (PLAN, [MetricSpec(name="orders", type="conversion")]),
        "planned_with_cuped": (
            PLAN,
            [MetricSpec(name="orders", decision_method=Method.cuped(covariates="forecast"))],
        ),
        "other_metric_with_cuped": (
            AnalysisPlan(primary=["orders", "other"]),
            [ORDERS, MetricSpec(name="other", decision_method=Method.cuped(covariates="forecast"))],
        ),
    }


def refused_plans() -> dict[str, tuple[Any, Any]]:
    """Plans and metric declarations a switchback planner cannot compile a rule from."""
    return {
        "plan_is_a_mapping": ({"primary": ["orders"]}, None),
        "plan_is_a_metric": (ORDERS, None),
        "plan_names_undeclared_metric": (AnalysisPlan(primary=["orders", "other"]), None),
        "metric_not_in_metrics": (AnalysisPlan(primary=["other"]), [OTHER]),
        "metric_not_in_plan": (AnalysisPlan(primary=["other"]), [ORDERS, OTHER]),
        "bare_name_of_another_metric": (PLAN, ["orders", "other"]),
        "planned_as_ratio": (
            PLAN,
            [MetricSpec(name="orders", type="ratio", numerator="refund", denominator="returns")],
        ),
        "guardrail_without_direction": (
            AnalysisPlan(
                primary="other", guardrails=[ExperimentMetric(metric="orders", margin_abs=0.5)]
            ),
            [OTHER, ORDERS],
        ),
        "relative_margin": (
            AnalysisPlan(primary=ExperimentMetric(metric="orders", margin=0.1)),
            None,
        ),
        "secondary": (AnalysisPlan(primary=["other"], secondaries=["orders"]), [ORDERS, OTHER]),
        "explicit_q": (AnalysisPlan(q=0.2, primary="orders"), None),
        "one_sided_alpha_half": (
            AnalysisPlan(primary=["orders"], alternative="greater", alpha=0.5),
            None,
        ),
        "empty_metrics": (PLAN, []),
        "metrics_is_a_number": (PLAN, 3),
    }


def solve(
    baseline: Any, plan: Any = None, *, n: Any = 20, delta: Any = 2.0, **options: Any
) -> dict[str, Any]:
    """The three solvers at one design: power at ``(n, delta)``, the effect at ``n``, the size."""
    shared = {k: v for k, v in options.items() if k != "target_power"}
    return {
        "power": attempt(lambda: switchback_achieved_power(n, delta, baseline, plan, **shared)),
        "mde": attempt(lambda: switchback_minimum_detectable_effect(n, baseline, plan, **options)),
        "required": attempt(
            lambda: switchback_required_blocks_or_units(delta, baseline, plan, **options)
        ),
    }


def answers(result: Any) -> Any:
    """A result without the echo of its baseline and rule: what the solver itself computed."""
    if not hasattr(result, "baseline"):
        return result
    return {
        key: value for key, value in norm(result).items() if key not in ("baseline", "procedure")
    } | {"rule": (result.procedure.alternative, result.procedure.alpha, result.procedure.null_abs)}


def brief(thunk: Callable[[], Any]) -> Any:
    """``attempt`` on a solver call, keeping its answers only (used inside sweeps)."""
    return attempt(lambda: answers(thunk()))


# --------------------------------------------------------------------------------------
# Paired-order baselines (independent orders, shared schedules): the moment-t model
# --------------------------------------------------------------------------------------


def paired_baseline(*, shared: bool = False, p_ct: float = 0.5, **fields: Any) -> Any:
    """A hand-built ``SwitchbackBaseline``; ``fields`` override the summary below."""
    summary: dict[str, Any] = {
        "assignment": shared_order(p_ct) if shared else independent(p_ct),
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "aggregation": "sum",
        "estimand": "retained_window_total_difference",
        "delta_ref": 1.0,
        "sd_a": 4.0,
        "sd_g": 0.5,
        "rho": 0.3,
    }
    summary |= {"shared_roster": ("north", "south")} if shared else {"cycles_per_unit": 4}
    return SwitchbackBaseline(**(summary | fields))


def with_control(**fields: Any) -> Any:
    return paired_baseline(mean_control=20.0, sd_control=3.0, **fields)


# --------------------------------------------------------------------------------------
# Per-window baselines: the closed form
# --------------------------------------------------------------------------------------

COIN = coin(0.5)
SEVERAL_COIN = coin({"B": 0.25, "C": 0.15})


def window_baseline(assignment: Any = COIN, **fields: Any) -> Any:
    """A hand-built two-arm ``SwitchbackWindowBaseline``; unit grain plans 24 windows per unit."""
    summary: dict[str, Any] = {
        "assignment": assignment,
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "sd_control": 2.0,
    }
    if assignment.sequence.independence_unit != "shared_block":
        summary["windows_per_unit"] = 24
    return SwitchbackWindowBaseline(**(summary | fields))


def several_baseline(assignment: Any = SEVERAL_COIN, **fields: Any) -> Any:
    """A hand-built several-arm window baseline, one value per treated arm."""
    summary: dict[str, Any] = {
        "assignment": assignment,
        "metric": "orders",
        "control_group": "A",
        "sd_control": {"B": 2.0, "C": 2.5},
        "sd_treated": {"B": 3.0, "C": 1.5},
        "mean_control": {"B": 20.0, "C": 21.0},
    }
    if assignment.sequence.independence_unit != "shared_block":
        summary["windows_per_unit"] = 40
    return SwitchbackWindowBaseline(**(summary | fields))


# --------------------------------------------------------------------------------------
# Pilot panels: literal, deterministic rows for each order law
# --------------------------------------------------------------------------------------


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def paired_orders(
    units: int, cycles: int, *, shared: bool, flip: int = 3
) -> dict[tuple[str, int], tuple[str, ...]]:
    """A fixed mix of CT and TC orders: per unit-cycle, or one order per cycle when shared."""
    ct, tc = ("control", "treatment"), ("treatment", "control")
    return {
        (f"u{unit:02d}", cycle): (
            ct if ((cycle if shared else unit * 5 + cycle * 2 + unit * cycle) % flip) else tc
        )
        for unit in range(units)
        for cycle in range(cycles)
    }


def flips(
    units: int, windows: int, labels: Mapping[str, float], *, control: str, shared: bool
) -> dict[tuple[str, int], tuple[str, ...]]:
    """A fixed per-window arm for each unit (or for the roster): thresholds on ``jitter``."""

    def arm(unit: int, index: int) -> str:
        draw, edge = jitter(0 if shared else unit + 1, index, 77), 0.0
        for label, share in labels.items():
            edge += share
            if draw < edge:
                return label
        return control

    return {(f"u{unit:02d}", w): (arm(unit, w),) for unit in range(units) for w in range(windows)}


def panel(
    assignment: Any,
    arms: Mapping[tuple[str, int], tuple[str, ...]],
    effects: Mapping[str, float] | None = None,
    *,
    level: float = 10.0,
) -> list[dict[str, Any]]:
    """Dense rows, one per unit, cycle, period and step; discarded steps carry values that must not count."""
    spec = assignment.window
    retained = range(
        spec.washout_steps + spec.carryover_order, spec.washout_steps + spec.observation_steps
    )
    shifts = {"treatment": 2.0} if effects is None else effects
    units = sorted({unit for unit, _ in arms})
    rows = []
    for (unit, cycle), order in arms.items():
        for period, arm in enumerate(order):
            for step in range(spec.steps_per_period):
                u, noise = units.index(unit), jitter(units.index(unit), cycle, period, step)
                kept, shift = step in retained, shifts.get(arm, 0.0)
                visits = 3 + (u + cycle + 2 * period + step) % 4
                rows.append(
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": step,
                        "group": arm,
                        "orders": round(
                            level + u + 0.5 * cycle + 0.25 * period + 3.0 * noise + shift, 3
                        )
                        if kept
                        else 999.0,
                        "converted": bool(noise + 0.1 * shift > 0.55) if kept else True,
                        "visits": visits if kept else 1000,
                        "revenue": round(visits * (2.0 + 0.2 * shift) + noise, 3)
                        if kept
                        else -5000.0,
                        "forecast": round(
                            10.0 + u + 0.5 * cycle + 2.0 * jitter(u, cycle, period), 3
                        ),
                    }
                )
    return rows


PILOT_METRICS = [
    MetricSpec(name="orders", preferred_direction="increase"),
    MetricSpec(name="converted", type="conversion"),
    MetricSpec(name="revenue_per_visit", type="ratio", numerator="revenue", denominator="visits"),
    MetricSpec(
        name="adjusted_orders",
        value_column="orders",
        decision_method=Method.cuped(covariates="forecast"),
    ),
]
PILOT_NAMES = tuple(spec.name for spec in PILOT_METRICS)


def forecasts_of(rows: list[dict[str, Any]]) -> pl.DataFrame:
    keys = ("unit", "cycle", "period")
    return pl.DataFrame(
        [
            {
                **{key: row[key] for key in keys},
                "forecast": row["forecast"],
                "forecast_at": date(2025, 1, 1),
                "assigned_at": date(2025, 1, 2),
            }
            for row in rows
            if row["step"] == 0
        ]
    )


def observations_of(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame([{k: v for k, v in row.items() if k != "forecast"} for row in rows])


def bind(
    rows: list[dict[str, Any]],
    assignment: Any,
    *,
    design: Any = HALF,
    metrics: Any = None,
    frame: Callable[[pl.DataFrame], Any] = lambda data: data,
    **binding: Any,
) -> tuple[Any, Any]:
    """``from_switchback_frame`` over ``rows`` with every metric kind declared, or ``metrics``."""
    declared = PILOT_METRICS if metrics is None else metrics
    options: dict[str, Any] = {**ROLES, "metrics": declared, "identification": design}
    if metrics is None:
        options["pre_assignment_forecasts"] = frame(forecasts_of(rows))
    return from_switchback_frame(
        frame(observations_of(rows)), assignment=assignment, **(options | binding)
    )


def pilots(
    rows: list[dict[str, Any]],
    assignment: Any,
    *,
    names: tuple[str, ...] = PILOT_NAMES,
    **binding: Any,
) -> dict[str, Any]:
    """The planning baseline of each named metric from one bound pilot, as live objects."""
    out: dict[str, Any] = {}
    experiment, reader = bind(rows, assignment, **binding)
    with reader:
        for name in names:
            try:
                out[name] = planning_baseline(experiment, reader, name)
            except Exception as error:
                out[name] = error
    return out


def recorded(found: Mapping[str, Any]) -> dict[str, Any]:
    """Live pilot baselines (or the errors raised for them) as recorded values."""
    return {
        name: {"$raised": raised(value)}
        if isinstance(value, Exception)
        else {"class": type(value).__name__, "baseline": norm(value)}
        for name, value in found.items()
    }


# --------------------------------------------------------------------------------------
# Documented examples; the first six repeat the analysis script's planning-only calls
# --------------------------------------------------------------------------------------

STORES = ("north", "south")
DOC_BLOCKS = 48
DOC_ASSIGNMENT = fixed_count(5, 4, "shared_block", washout=1, observation=1)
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


def _doc_schedule() -> Any:
    return draw_switchback_schedule(
        DOC_ASSIGNMENT,
        DOC_DESIGN,
        units=STORES,
        cycles=DOC_BLOCKS,
        seed=29,
        unit="store",
        cycle="block",
        period="position",
        group="arm",
        backend="polars",
    )


def _doc_forecasts() -> pl.DataFrame:
    return pl.DataFrame(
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


def _doc_observations(schedule: Any, forecasts: pl.DataFrame) -> pl.DataFrame:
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
    return pl.DataFrame(records)


def _doc_binding() -> tuple[Any, Any]:
    schedule, forecasts = _doc_schedule(), _doc_forecasts()
    return from_switchback_frame(
        _doc_observations(schedule, forecasts),
        step="step",
        metrics=DOC_METRICS,
        identification=DOC_DESIGN,
        assignment=DOC_ASSIGNMENT,
        plan=DOC_PLAN,
        schedule=schedule,
        pre_assignment_forecasts=forecasts,
    )


@call("doc.refusal_probability_two_arm", "Guide: schedule refusal probability at 12-48 blocks")
def _() -> Any:
    return {
        str(blocks): switchback_schedule_refusal_probability(DOC_ASSIGNMENT, blocks)
        for blocks in (12, 24, 36, 48)
    }


@call("doc.size_from_pilot", "Guide: blocks needed and detectable effect from the orders pilot")
def _() -> Any:
    experiment, reader = _doc_binding()
    with reader:
        pilot = planning_baseline(experiment, reader, "orders")
    return {
        "needed": attempt(
            lambda: switchback_required_blocks_or_units(6.0, pilot, DOC_PLAN, metrics=DOC_METRICS)
        ),
        "detectable": attempt(
            lambda: switchback_minimum_detectable_effect(48, pilot, DOC_PLAN, metrics=DOC_METRICS)
        ),
    }


def _several_rows(arms: tuple[str, ...], effect: Mapping[str, float]) -> pl.DataFrame:
    rows = []
    for store in range(4):
        for block in range(14):
            for position in range(len(arms)):
                arm = arms[(position + block + store) % len(arms)]
                for step in range(2):
                    rows.append(
                        {
                            "store": f"store_{store}",
                            "block": block,
                            "position": position,
                            "step": step,
                            "arm": arm,
                            "orders": 10.0 + position + block + store + effect[arm] + step,
                        }
                    )
    return pl.DataFrame(rows)


STORE_ROLES = {
    "unit": "store",
    "cycle": "block",
    "period": "position",
    "step": "step",
    "group": "arm",
}
SEVERAL = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle", washout=1, observation=1)
SEVERAL_PLAN = AnalysisPlan(primary=["orders"], alpha=0.05)


def _several_binding() -> tuple[Any, Any]:
    return from_switchback_frame(
        _several_rows(("A", "A", "B", "B", "C", "C"), {"A": 0.0, "B": 2.0, "C": 4.0}),
        **STORE_ROLES,
        metrics=[MetricSpec(name="orders")],
        identification=Randomized(control_group="A"),
        assignment=SEVERAL,
        plan=SEVERAL_PLAN,
    )


@call("doc.several_arms_sizing", "Guide: size several arms by stores, blocks, per-arm effects")
def _() -> Any:
    experiment, reader = _several_binding()
    pilot = planning_baseline(experiment, reader, "orders")
    sizing = switchback_required_blocks_or_units
    return {
        "by_stores": attempt(lambda: sizing(0.5, pilot, SEVERAL_PLAN)),
        "eight_stores": attempt(lambda: sizing(0.5, pilot, SEVERAL_PLAN, units=8)),
        "28_blocks": attempt(lambda: sizing(0.5, pilot, SEVERAL_PLAN, cycles=28)),
        "smallest": attempt(
            lambda: switchback_minimum_detectable_effect(8, pilot, SEVERAL_PLAN, cycles=28)
        ),
        "per_arm": attempt(lambda: sizing({"B": 0.5, "C": 1.0}, pilot, SEVERAL_PLAN)),
        "only_c": attempt(lambda: sizing(1.0, pilot, SEVERAL_PLAN, arm="C")),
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


def _curve(pilot: Any, plan: Any, **options: Any) -> Any:
    def summary() -> Any:
        curve = switchback_profile_plan(pilot, plan, **options)
        return {
            "frame": curve.to_frame(backend="polars"),
            "power_kind": curve.power_kind,
            "interval_method": curve.interval_method,
            "procedure": curve.procedure,
            "reference": curve.reference,
        }

    return attempt(summary)


SALES = MetricSpec(name="sales", preferred_direction="increase")
CONVERTED = MetricSpec(name="converted", type="conversion")


def _two_metric_binding() -> tuple[Any, Any]:
    """The paired panel of the analysis script: six units by four cycles, a washout step."""
    assignment = independent(0.5, washout=1, observation=2)
    rows = [
        {("sales" if key == "orders" else key): value for key, value in row.items()}
        for row in panel(assignment, paired_orders(6, 4, shared=False))
    ]
    return from_switchback_frame(
        observations_of(rows),
        **ROLES,
        metrics=[SALES, CONVERTED],
        identification=HALF,
        assignment=assignment,
        plan=AnalysisPlan(primary=["sales", "converted"]),
    )


@call("doc.power_curve", "Guide: simulated power curves from several-arm and two-arm pilots")
def _() -> Any:
    experiment, reader = _several_binding()
    several = planning_baseline(experiment, reader, "orders")
    reader.close()
    experiment, reader = _doc_binding()
    with reader:
        two_arm = planning_baseline(experiment, reader, "orders")
    experiment, reader = _two_metric_binding()
    with reader:
        conversion = planning_baseline(experiment, reader, "converted")
    return {
        "several_arms": _curve(
            several,
            SEVERAL_PLAN,
            sizes=(4, 8, 16),
            effects=(0.25, 0.5),
            cycles=28,
            repetitions=512,
            seed=7,
        ),
        "shared_fixed_count": _curve(
            two_arm,
            DOC_PLAN,
            metrics=DOC_METRICS,
            sizes=(24, 48),
            effects=(2.0, 6.0),
            repetitions=256,
            seed=7,
        ),
        "conversion": _curve(
            conversion,
            AnalysisPlan(primary=["sales", "converted"]),
            metrics=[SALES, CONVERTED],
            sizes=(6, 12),
            effects=(0.05, 0.2),
            repetitions=256,
            seed=7,
        ),
    }


@call("doc.refusal_probability_several_arms", "Guide: design-level refusal chance, 48 units")
def _() -> Any:
    assignment = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle", washout=0, observation=1)
    return {
        "design": switchback_schedule_refusal_probability(assignment, 48),
        "B": switchback_schedule_refusal_probability(assignment, 48, arm="B"),
    }


HISTORY = [
    [10.2, 9.8, 11.1, 10.4, 9.6, 10.9],
    [12.0, 11.5, 12.3, 11.8, 12.6, 11.9],
    [8.7, 9.1, 8.4, 9.0, 8.8, 9.3],
    [10.5, 10.0, 10.9, 10.2, 10.7, 9.9],
]


def history_baseline(assignment: Any = COIN, **options: Any) -> Any:
    return SwitchbackWindowBaseline.from_control_windows(
        **(
            {
                "assignment": assignment,
                "metric": "orders",
                "control": "control",
                "treatment": "treatment",
                "observed": HISTORY,
            }
            | options
        )
    )


@call("doc.window_baseline_from_history", "Guide: window baseline from untreated history; MDE")
def _() -> Any:
    baseline = history_baseline()
    plan = AnalysisPlan(primary="orders")
    return {
        "baseline": baseline,
        **{
            str(stores): attempt(
                lambda stores=stores: switchback_minimum_detectable_effect(
                    stores, baseline, plan, target_power=0.8
                )
            )
            for stores in (20, 40)
        },
    }


def _unequal_order_pilot() -> tuple[Any, Any]:
    cells = {
        ("a", 0): ("CT", (10, 13)),
        ("a", 1): ("TC", (14, 11)),
        ("b", 0): ("CT", (8, 9)),
        ("b", 1): ("CT", (12, 12)),
    }
    rows = [
        {
            "unit": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": "treatment" if arm == "T" else "control",
            "orders": float(value),
        }
        for (unit, cycle), (arms, values) in cells.items()
        for period, (arm, value) in enumerate(zip(arms, values, strict=True))
    ]
    return from_switchback_frame(
        pl.DataFrame(rows),
        **ROLES,
        metrics={"orders": "mean"},
        identification=HALF,
        assignment=independent(0.8),
    )


@call("doc.relative_mde_from_pilot", "Guide: 80% CT pilot fills the control level; relative MDE")
def _() -> Any:
    experiment, reader = _unequal_order_pilot()
    with reader:
        baseline = planning_baseline(experiment, reader, "orders")
    return {
        "baseline": baseline,
        "sized": attempt(
            lambda: switchback_minimum_detectable_effect(
                12, baseline, AnalysisPlan(primary=["orders"]), target_power=0.8
            )
        ),
    }


def _doc_window_binding() -> tuple[Any, Any]:
    rng = random.Random(2)
    rows = pl.DataFrame(
        [
            {
                "store": store,
                "window": index,
                "arm": "treatment" if rng.random() < 0.5 else "control",
                "orders": round(10 + 4 * rng.random(), 2),
            }
            for store in "abcdefghij"
            for index in range(10)
        ]
    )
    return from_switchback_frame(
        rows,
        unit="store",
        cycle="window",
        group="arm",
        metrics=[MetricSpec(name="orders", preferred_direction="increase")],
        identification=Randomized(control_group="control"),
        assignment=COIN,
        plan=AnalysisPlan(primary="orders"),
    )


@call("doc.position_support_five_blocks", "Reference: 4-of-5 at five blocks has support 120/3125")
def _() -> Any:
    # Support needs the five control positions all distinct: 5! / 5**5 of the draws.
    refused = switchback_schedule_refusal_probability(DOC_ASSIGNMENT, 5)
    return {"refused": refused, "supported": 1.0 - refused, "stated": Fraction(120, 3125)}


@call("doc.window_baseline_from_pilot", "Guide: coin-flip pilot, ten stores by ten windows; MDE")
def _() -> Any:
    experiment, reader = _doc_window_binding()
    with reader:
        pilot = planning_baseline(experiment, reader, "orders")
    return {
        "baseline": pilot,
        **{
            str(stores): attempt(
                lambda stores=stores: switchback_minimum_detectable_effect(
                    stores, pilot, AnalysisPlan(primary="orders"), target_power=0.8
                )
            )
            for stores in (20, 40)
        },
    }


# --------------------------------------------------------------------------------------
# Moment-t solvers over a paired-order baseline: power, smallest effect, required size
# --------------------------------------------------------------------------------------


def power_at(baseline: Any, n: Any = 20, delta: Any = 2.0, plan: Any = None, **options: Any) -> Any:
    return brief(lambda: switchback_achieved_power(n, delta, baseline, plan, **options))


def mde_at(baseline: Any, n: Any = 20, plan: Any = None, **options: Any) -> Any:
    return brief(lambda: switchback_minimum_detectable_effect(n, baseline, plan, **options))


def size_at(baseline: Any, delta: Any = 2.0, plan: Any = None, **options: Any) -> Any:
    return brief(lambda: switchback_required_blocks_or_units(delta, baseline, plan, **options))


@call("moment.independent_orders", "Independent orders: the three solvers, whole results")
def _() -> Any:
    return {
        "p50_no_plan": solve(paired_baseline()),
        "p80_one_cycle": solve(paired_baseline(p_ct=0.8, cycles_per_unit=1), PLAN),
        "with_control": solve(with_control(), PLAN, n=12, delta=3.0, target_power=0.9),
        "pilot_estimated": solve(
            with_control(moment_source="pilot_estimated", effect_bounds=(-10.0, 10.0)), PLAN
        ),
    }


@call("moment.shared_schedule", "Shared schedule: block grain, admission times conditional power")
def _() -> Any:
    return {
        "p50": solve(paired_baseline(shared=True), PLAN),
        "p80_with_control": solve(with_control(shared=True, p_ct=0.8), PLAN, n=30),
        "one_store_no_plan": solve(paired_baseline(shared=True, shared_roster=("only",)), n=12),
        "carryover_window": solve(
            paired_baseline(
                shared=True, assignment=shared_order(0.4, washout=1, observation=3, carryover=1)
            ),
            PLAN,
        ),
    }


@call("moment.plans", "Each plan and metric form: the compiled rule and the answers under it")
def _() -> Any:
    baseline, blocks = with_control(), with_control(shared=True)
    return {
        "independent": {
            name: solve(baseline, plan, metrics=metrics)
            for name, (plan, metrics) in plans().items()
        },
        "shared": {
            name: power_at(blocks, plan=plan, metrics=metrics)
            for name, (plan, metrics) in plans().items()
        },
    }


@call("moment.alpha", "Plan alpha: default, typical, both ends of (0, 1), one- and two-sided")
def _() -> Any:
    baseline = with_control()
    levels = {
        "two-sided": (0.05, 0.01, 0.2, 1e-10, 1e-300, 5e-324, 0.999, 1 - 2**-53),
        "greater": (0.05, 1e-300, 5e-324, 0.4999, 0.5 - 2**-54),
        "less": (0.05, 0.4999),
    }
    return {
        f"{side}:{alpha!r}": attempt(
            lambda side=side, alpha=alpha: {
                key: answers(found) if hasattr(found, "baseline") else found
                for key, found in (
                    (
                        "power",
                        switchback_achieved_power(
                            20,
                            -2.0 if side == "less" else 2.0,
                            baseline,
                            AnalysisPlan(primary=["orders"], alternative=side, alpha=alpha),
                        ),
                    ),
                    (
                        "mde",
                        switchback_minimum_detectable_effect(
                            20,
                            baseline,
                            AnalysisPlan(primary=["orders"], alternative=side, alpha=alpha),
                        ),
                    ),
                )
            }
        )
        for side, alphas in levels.items()
        for alpha in alphas
    }


@call("moment.n", "Units or blocks: 2, typical, 2**53; just outside; values that are not counts")
def _() -> Any:
    baseline, blocks = with_control(), with_control(shared=True)
    counts = {
        "2": 2,
        "3": 3,
        "20": 20,
        "1000": 1000,
        "2**53-1": 2**53 - 1,
        "2**53": 2**53,
        "numpy_int64": np.int64(20),
        "numpy_uint8": np.uint8(20),
        "1": 1,
        "0": 0,
        "-3": -3,
        "2**53+1": 2**53 + 1,
        "true": True,
        "float_20": 20.0,
        "float_2.5": 2.5,
        "text": "20",
        "none": None,
        "decimal": Decimal(20),
        "fraction": Fraction(20),
    }
    return {
        name: {
            "power": power_at(baseline, n),
            "mde": mde_at(baseline, n),
            "shared_power": power_at(blocks, n) if name not in ("2**53-1", "2**53") else None,
        }
        for name, n in counts.items()
    }


@call("moment.delta", "Effects: at, below and above the null, tiny, huge, not finite, not numbers")
def _() -> Any:
    baseline = with_control()
    plan, metrics = guardrail(0.5, "increase")
    effects = {
        "zero": 0.0,
        "negative_zero": -0.0,
        "reference": 1.0,
        "negative": -2.0,
        "integer": 2,
        "tiny": 5e-324,
        "huge": 1e308,
        "largest": sys.float_info.max,
        "above_2**53": 2**53 + 1,
        "neighbour_above_2**53": 2**53 + 2,
        "integer_beyond_float": 10**400,
        "decimal": Decimal("2.5"),
        "fraction": Fraction(5, 2),
        "numpy": np.float32(2.5),
        "true": True,
        "text_number": "2.5",
        "text": "two",
        "none": None,
        "nan": float("nan"),
        "infinity": float("inf"),
        "mapping": {"treatment": 2.0},
        "list": [2.0],
    }
    return {
        name: {
            "power": power_at(baseline, 20, delta),
            "required": size_at(baseline, delta),
            "required_guardrail": size_at(baseline, delta, plan, metrics=metrics),
        }
        for name, delta in effects.items()
    }


@call("moment.target_power", "Target power: default, typical, both ends of (0, 1), just outside")
def _() -> Any:
    baseline, blocks = with_control(), with_control(shared=True)
    targets = {
        "default": {},
        "0.5": {"target_power": 0.5},
        "0.9": {"target_power": 0.9},
        "below_alpha": {"target_power": 0.01},
        "at_alpha": {"target_power": 0.05},
        "smallest": {"target_power": 5e-324},
        "largest": {"target_power": 1 - 2**-53},
        "0.999999": {"target_power": 0.999999},
        "zero": {"target_power": 0.0},
        "one": {"target_power": 1.0},
        "negative": {"target_power": -0.1},
        "above_one": {"target_power": 1.5},
        "nan": {"target_power": float("nan")},
        "infinity": {"target_power": float("inf")},
        "integer_one": {"target_power": 1},
        "text": {"target_power": "0.8"},
        "none": {"target_power": None},
        "true": {"target_power": True},
    }
    return {
        name: {
            "mde": mde_at(baseline, 20, **option),
            "required": size_at(baseline, 2.0, **option),
            "shared_mde": mde_at(blocks, 20, **option),
            # The largest target scans the whole shared search budget: directed.shared_largest_target.
            "shared_required": None if name == "largest" else size_at(blocks, 2.0, **option),
        }
        for name, option in targets.items()
    }


@call(
    "moment.effect_bounds", "A declared effect domain: inside, at its ends, outside; the MDE in it"
)
def _() -> Any:
    def bounded(low: float, high: float, **fields: Any) -> Any:
        return with_control(effect_bounds=(low, high), **fields)

    wide = bounded(-5.0, 5.0)
    return {
        "power": {
            str(delta): power_at(wide, 20, delta)
            for delta in (-5.0, 5.0, 2.0, 5.000000000000001, -5.000000000000001, 6.0)
        },
        "required_outside": size_at(wide, 6.0),
        "mde_inside": mde_at(wide),
        "mde_beyond_upper_end": mde_at(bounded(-1.0, 1.5)),
        "mde_decrease_only": mde_at(bounded(-5.0, 1.0), plan=PLAN, metrics=[directed("decrease")]),
        "mde_increase_on_decrease_only_domain": mde_at(bounded(-5.0, -1.0, delta_ref=-2.0)),
        "mde_less_on_increase_only_domain": mde_at(
            bounded(1.0, 5.0), plan=AnalysisPlan(primary=["orders"], alternative="less")
        ),
        "mde_domain_starts_above_null": mde_at(bounded(0.5, 5.0)),
        "mde_domain_starts_where_power_is_met": mde_at(bounded(3.5, 9.0, delta_ref=4.0)),
        "mde_domain_ends_at_null": mde_at(bounded(-5.0, 0.0, delta_ref=-1.0)),
    }


def mde_shapes() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Baseline fields and query options for each shape of the variance quadratic in the effect."""
    return {
        "constant_variance": ({"sd_g": 0.0, "rho": 0.0}, {}),
        "rising_to_asymptote": ({"delta_ref": 0.0, "sd_g": 1.0}, {}),
        "asymptote_below_target": ({"delta_ref": 0.0, "sd_g": 5.0}, {"n": 4}),
        "asymptote_just_reached": ({"delta_ref": 0.0, "sd_g": 2.0}, {"n": 40}),
        "peak_then_falling": ({"delta_ref": 0.0, "sd_g": 1.0, "rho": -0.9}, {}),
        "peak_below_target": ({"delta_ref": 0.0, "sd_g": 1.0, "rho": -0.9}, {"n": 2}),
        "peak_far_below_target": ({"delta_ref": 0.0, "sd_g": 3.0, "rho": -0.2}, {"n": 5}),
        "zero_variance_ahead": ({"delta_ref": 10.0, "sd_g": 1.0, "rho": 1.0}, {}),
        "zero_variance_behind": ({"delta_ref": 10.0, "sd_g": 1.0, "rho": -1.0}, {}),
        "zero_variance_at_null": ({"delta_ref": 0.0, "sd_a": 0.0, "sd_g": 1.0, "rho": 0.0}, {}),
        "zero_variance_at_null_weak": (
            {"delta_ref": 0.0, "sd_a": 0.0, "sd_g": 1.0, "rho": 0.0},
            {"n": 4},
        ),
        "zero_variance_at_null_no_room": (
            {
                "delta_ref": 0.0,
                "sd_a": 0.0,
                "sd_g": 1.0,
                "rho": 0.0,
                "effect_bounds": (-1.0, 0.0),
            },
            {},
        ),
        "zero_variance_everywhere": ({"sd_a": 0.0, "sd_g": 0.0, "rho": 0.0}, {}),
        "domain_starts_at_zero_variance": (
            {"delta_ref": 10.0, "sd_g": 1.0, "rho": 1.0, "effect_bounds": (6.0, 20.0)},
            {},
        ),
        "domain_starts_past_zero_variance": (
            {"delta_ref": 10.0, "sd_g": 1.0, "rho": 1.0, "effect_bounds": (8.0, 20.0)},
            {},
        ),
        "perfect_correlation": ({"rho": 1.0}, {}),
        "perfect_negative_correlation": ({"rho": -1.0}, {}),
    }


@call("moment.mde_shapes", "Smallest effect on each shape of the effect-dependent variance")
def _() -> Any:
    out: dict[str, Any] = {}
    for name, (fields, options) in mde_shapes().items():
        baseline = paired_baseline(**fields)
        n = options.get("n", 20)
        out[name] = {
            "mde": attempt(
                lambda n=n, baseline=baseline: switchback_minimum_detectable_effect(
                    n, baseline, PLAN
                )
            ),
            "mde_decrease": mde_at(baseline, n, PLAN, metrics=[directed("decrease")]),
            "mde_less": mde_at(baseline, n, AnalysisPlan(primary=["orders"], alternative="less")),
            "mde_shared": mde_at(paired_baseline(shared=True, **fields), n, PLAN),
            "power_at_reference": power_at(baseline, n, baseline.delta_ref),
            "required_at_6": size_at(baseline, 6.0),
        }
    return out


@call("moment.shifted_null", "A guardrail margin moves the null: power, effect and size around it")
def _() -> Any:
    baseline = with_control()
    out: dict[str, Any] = {}
    for direction in ("increase", "decrease"):
        for margin in (0.5, 3.0):
            plan, metrics = guardrail(margin, direction)
            sign = 1.0 if direction == "increase" else -1.0
            out[f"{direction}:{margin}"] = {
                "whole": solve(baseline, plan, metrics=metrics, delta=sign * 2.0),
                "at_null": power_at(baseline, 20, -sign * margin, plan, metrics=metrics),
                "inside_null": size_at(baseline, -sign * (margin + 1.0), plan, metrics=metrics),
                "at_zero": size_at(baseline, 0.0, plan, metrics=metrics),
                "shared": mde_at(with_control(shared=True), 20, plan, metrics=metrics),
            }
    return out


@call("moment.required_size", "Required units or blocks: each way the search ends")
def _() -> Any:
    units, blocks = with_control(), with_control(shared=True)
    greater = AnalysisPlan(primary=["orders"], alternative="greater")
    less = AnalysisPlan(primary=["orders"], alternative="less")
    return {
        "typical": {str(delta): size_at(units, delta) for delta in (0.5, 1.0, 2.0, 4.0, -2.0)},
        "already_met_at_two": size_at(units, 400.0),
        "at_null": size_at(units, 0.0),
        "greater_below_null": size_at(units, -2.0, greater),
        "less_above_null": size_at(units, 2.0, less),
        "less_below_null": size_at(units, -2.0, less),
        "beyond_2**53": size_at(paired_baseline(sd_a=1e200), 1.0),
        "zero_variance_at_effect": size_at(paired_baseline(delta_ref=0.0, sd_g=1.0, rho=-1.0), 4.0),
        "shared_typical": {str(delta): size_at(blocks, delta) for delta in (1.0, 2.0, 4.0)},
        "shared_p90": size_at(with_control(shared=True, p_ct=0.9), 4.0),
        "shared_p999": size_at(with_control(shared=True, p_ct=0.999), 4.0),
        "shared_already_met_at_two": size_at(blocks, 400.0, target_power=0.4),
        "shared_at_null": size_at(blocks, 0.0),
        "shared_beyond_2**53": size_at(paired_baseline(shared=True, sd_a=1e200), 1.0),
        "shared_high_target": size_at(blocks, 400.0, target_power=1 - 1e-7),
        "high_target": size_at(units, 2.0, target_power=0.999999),
    }


@call("moment.shared_admission", "Chance both orders occur and the split is plausible, by blocks")
def _() -> Any:
    out: dict[str, Any] = {}
    for p_ct in (0.5, 0.8, 0.99, 1e-9, 0.2):
        baseline = with_control(shared=True, p_ct=p_ct)
        for blocks in (2, 3, 5, 10, 30, 100, 1000, 100_000):
            out[f"{p_ct!r}:{blocks}"] = {
                "power": power_at(baseline, blocks, 4.0),
                "mde": mde_at(baseline, blocks),
            }
    return out


@call(
    "moment.relative",
    "Percent-of-control fields: control level and spread present, absent, extreme",
)
def _() -> Any:
    controls = {
        "absent": {},
        "typical": {"mean_control": 20.0, "sd_control": 3.0},
        "no_spread": {"mean_control": 20.0, "sd_control": 0.0},
        "noisy": {"mean_control": 1.0, "sd_control": 8.0},
        "tiny_level": {"mean_control": 5e-324, "sd_control": 3.0},
        "huge_level_tiny_spread": {"mean_control": 1e308, "sd_control": 1e-308},
        "huge_spread": {"mean_control": 1.0, "sd_control": 1e308},
    }
    out: dict[str, Any] = {}
    for name, control in controls.items():
        units = paired_baseline(**control)
        out[name] = {
            "whole": solve(units, PLAN),
            "one_sided": mde_at(units, 20, AnalysisPlan(primary=["orders"], alternative="greater")),
            "few_units": power_at(units, 2),
            "shared": mde_at(paired_baseline(shared=True, **control), 6),
            "zero_variance": power_at(paired_baseline(sd_a=0.0, sd_g=0.0, rho=0.0, **control)),
            "outside_domain": power_at(paired_baseline(effect_bounds=(0.0, 1.5), **control)),
        }
    return out


@call(
    "moment.numeric_edges", "Large offsets, values near overflow and underflow, exact cancellation"
)
def _() -> Any:
    cases = {
        "large_offset": {"delta_ref": 1e15, "sd_a": 1e-3, "sd_g": 1e-3},
        "offset_above_2**53": {"delta_ref": float(2**53 + 2), "sd_a": 1.0, "sd_g": 1e-12},
        "near_overflow": {"delta_ref": 0.0, "sd_a": 1e154, "sd_g": 1e154, "rho": 0.5},
        "largest_sds": {"delta_ref": 0.0, "sd_a": sys.float_info.max, "sd_g": 0.0, "rho": 0.0},
        "largest_slope_sd": {"delta_ref": 0.0, "sd_a": 1.0, "sd_g": sys.float_info.max},
        "smallest_sds": {"delta_ref": 0.0, "sd_a": 5e-324, "sd_g": 0.0, "rho": 0.0},
        "smallest_slope_sd": {"delta_ref": 0.0, "sd_a": 1.0, "sd_g": 5e-324, "rho": 0.0},
        "near_cancellation": {
            "delta_ref": 0.0,
            "sd_a": 3.0,
            "sd_g": 1.0,
            "rho": -0.9999999999999999,
        },
        "tiny_rho": {"rho": 5e-324},
        "integer_fields": {"delta_ref": 1, "sd_a": 4, "sd_g": 1, "rho": 0},
    }
    out: dict[str, Any] = {}
    for name, fields in cases.items():
        offset = fields.get("delta_ref", 1.0)
        try:
            units, blocks = paired_baseline(**fields), paired_baseline(shared=True, **fields)
        except Exception as error:
            out[name] = {"$raised": raised(error)}
            continue
        out[name] = {
            "at_offset_plus_2": power_at(units, 20, offset + 2.0, PLAN),
            "at_3": power_at(units, 20, 3.0, PLAN),
            "mde": mde_at(units, 20, PLAN),
            "required_at_3": size_at(units, 3.0, PLAN),
            "shared_power": power_at(blocks, 20, 3.0, PLAN),
            "shared_mde": mde_at(blocks, 20, PLAN),
        }
    return out


@call(
    "moment.search_budget_exhausted", "Shared schedule, 99.9% CT: 4,096 sizes scanned, none found"
)
def _() -> Any:
    # The slow call of this script: every candidate is an exact admission enclosure.
    blocks = with_control(shared=True, p_ct=0.999)
    return attempt(
        lambda: switchback_required_blocks_or_units(4e6, blocks, PLAN, target_power=1 - 1e-7)
    )


# --------------------------------------------------------------------------------------
# Per-window closed form over a window baseline: power, smallest effect, required size
# --------------------------------------------------------------------------------------


@call("window.unit_grain", "Coin per window per unit: the three solvers, whole results")
def _() -> Any:
    return {
        "p50_no_plan": solve(window_baseline(), n=10, delta=1.0),
        "p30_plan_control_level": solve(
            window_baseline(coin(0.3), sd_treated=3.0, mean_control=20.0),
            PLAN,
            n=12,
            delta=1.5,
            target_power=0.9,
        ),
        "p80_multi_step_window": solve(
            window_baseline(coin(0.8, washout=1, observation=2, burnout=1), windows_per_unit=60),
            PLAN,
            n=6,
            delta=1.0,
        ),
    }


@call("window.shared_grain", "One coin per window for the roster: n counts windows")
def _() -> Any:
    return {
        "p50": solve(window_baseline(coin(0.5, "shared_block")), PLAN, n=48, delta=1.5),
        "p80_control_level": solve(
            window_baseline(coin(0.8, "shared_block"), sd_treated=1.0, mean_control=9.5),
            PLAN,
            n=120,
            delta=1.0,
        ),
        "p20_no_plan": solve(window_baseline(coin(0.2, "shared_block")), n=200, delta=-1.0),
    }


@call("window.several_arms", "A probability per arm: one arm by name, every arm, effect per arm")
def _() -> Any:
    units = several_baseline()
    windows = several_baseline(coin({"B": 0.3, "C": 0.2}, "shared_block"))
    out: dict[str, Any] = {}
    for grain, baseline, n in (("unit", units, 12), ("shared", windows, 160)):
        out[grain] = {
            "arm_B": solve(baseline, PLAN, n=n, delta=1.0, arm="B"),
            "arm_C": solve(baseline, PLAN, n=n, delta=1.0, arm="C"),
            "every_arm": solve(baseline, PLAN, n=n, delta=1.0),
            "effect_per_arm": size_at(baseline, {"B": 1.0, "C": 2.0}, PLAN),
            "effect_per_arm_one_named": size_at(baseline, {"B": 1.0, "C": 2.0}, PLAN, arm="B"),
            "effect_for_one_arm_only": size_at(baseline, {"B": 1.0}, PLAN),
            "effect_for_unknown_arm": size_at(baseline, {"B": 1.0, "C": 2.0, "D": 1.0}, PLAN),
            "no_plan": mde_at(baseline, n),
            "one_arm_has_no_answer": {
                "required": size_at(baseline, {"B": 1.0, "C": 0.0}, PLAN),
                "mde": mde_at(
                    several_baseline(
                        baseline.assignment,
                        sd_control={"B": 2.0, "C": 0.0},
                        sd_treated={"B": 3.0, "C": 0.0},
                    ),
                    n,
                    PLAN,
                ),
            },
        }
    out["one_arm_mapping"] = solve(
        window_baseline(coin({"treatment": 0.4})), PLAN, n=10, delta=1.0, arm="treatment"
    )
    out["without_control_levels"] = solve(
        several_baseline(mean_control=None), PLAN, n=12, delta=1.0, arm="B"
    )
    return out


@call("window.plans", "Each plan and metric form over window baselines, and a ratio pilot's kind")
def _() -> Any:
    two_arm = window_baseline(mean_control=20.0)
    ratio = several_baseline(metric_kind="ratio", mean_control=None)
    total = several_baseline(metric_kind="total")
    as_ratio = [MetricSpec(name="orders", type="ratio", numerator="refund", denominator="returns")]
    return {
        "two_arm": {
            name: solve(two_arm, plan, metrics=metrics, n=10, delta=1.0)
            for name, (plan, metrics) in plans().items()
        },
        "several_arm_B": {
            name: power_at(total, 12, 1.0, plan, metrics=metrics, arm="B")
            for name, (plan, metrics) in plans().items()
        },
        "two_arm_planned_as_ratio": power_at(two_arm, 10, 1.0, PLAN, metrics=as_ratio),
        "ratio_pilot_planned_as_ratio": power_at(ratio, 12, 0.1, PLAN, metrics=as_ratio, arm="B"),
        "ratio_pilot_no_metrics": power_at(ratio, 12, 0.1, PLAN, arm="B"),
        "ratio_pilot_planned_as_mean": power_at(ratio, 12, 0.1, PLAN, metrics=[ORDERS], arm="B"),
        "total_pilot_planned_as_ratio": power_at(total, 12, 0.1, PLAN, metrics=as_ratio, arm="B"),
        "kind_not_recorded_planned_as_ratio": power_at(
            several_baseline(), 12, 0.1, PLAN, metrics=as_ratio, arm="B"
        ),
    }


@call("window.n", "Units (from 1) or shared windows (from 4): ends, just outside, not counts")
def _() -> Any:
    units, windows = window_baseline(mean_control=20.0), window_baseline(coin(0.5, "shared_block"))
    counts = {
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "40": 40,
        "2**20": 2**20,
        "2**53": 2**53,
        "numpy_int64": np.int64(40),
        "0": 0,
        "-1": -1,
        "2**53+1": 2**53 + 1,
        "true": True,
        "float_40": 40.0,
        "text": "40",
        "none": None,
    }
    return {
        name: {
            "unit_power": power_at(units, n, 1.0),
            "unit_mde": mde_at(units, n),
            "shared_power": power_at(windows, n, 1.0),
            "shared_mde": mde_at(windows, n),
        }
        for name, n in counts.items()
    }


@call("window.windows_and_probability", "Windows per unit and the coin: expected windows per arm")
def _() -> Any:
    out: dict[str, Any] = {}
    for probability in (0.5, 0.1, 0.9, 0.01, 1e-9, 1 - 1e-9):
        for windows in (4, 5, 19, 20, 21, 24, 200, 10_000):
            out[f"{probability!r}:{windows}"] = attempt(
                lambda probability=probability, windows=windows: {
                    side: answers(found)
                    for side, found in solve(
                        window_baseline(coin(probability), windows_per_unit=windows),
                        PLAN,
                        n=10,
                        delta=1.0,
                    ).items()
                }
            )
    return out


@call("window.delta_and_target", "Effects around the null and target powers on the closed form")
def _() -> Any:
    units = window_baseline(mean_control=20.0)
    windows = window_baseline(coin(0.5, "shared_block"))
    greater = AnalysisPlan(primary=["orders"], alternative="greater")
    less = AnalysisPlan(primary=["orders"], alternative="less")
    plan, metrics = guardrail(0.5, "increase")
    effects = (0.0, -0.0, 1.0, -1.0, 5e-324, 1e308, "1.5", True, None, float("nan"), float("inf"))
    targets = (0.5, 0.9, 0.01, 0.05, 5e-324, 1 - 2**-53, 0.0, 1.0, -0.1, float("nan"), "0.8", None)
    return {
        "delta": {
            repr(delta): {
                "power": power_at(units, 10, delta),
                "required": size_at(units, delta),
                "required_greater": size_at(units, delta, greater),
                "required_less": size_at(units, delta, less),
                "required_guardrail": size_at(units, delta, plan, metrics=metrics),
                "shared_required": size_at(windows, delta),
            }
            for delta in effects
        },
        "target": {
            repr(target): {
                "mde": mde_at(units, 10, target_power=target),
                "required": size_at(units, 1.0, target_power=target),
                "shared_mde": mde_at(windows, 48, target_power=target),
                "shared_required": size_at(windows, 1.0, target_power=target),
            }
            for target in targets
        },
        "guardrail_mde": mde_at(units, 10, plan, metrics=metrics),
        "decrease_mde": mde_at(units, 10, PLAN, metrics=[directed("decrease")]),
        "less_mde": mde_at(units, 10, less),
    }


@call("window.unavailable", "Every way a window answer comes back without a number")
def _() -> Any:
    flat = window_baseline(sd_control=0.0)
    return {
        "zero_variance": solve(flat, PLAN, n=10, delta=1.0),
        "zero_variance_shared": solve(
            window_baseline(coin(0.5, "shared_block"), sd_control=0.0), PLAN, n=48, delta=1.0
        ),
        "one_arm_without_spread": solve(
            window_baseline(sd_control=0.0, sd_treated=2.0, mean_control=20.0),
            PLAN,
            n=10,
            delta=1.0,
        ),
        "squares_underflow": solve(window_baseline(sd_control=1e-200), PLAN, n=10, delta=1.0),
        "few_expected_windows": solve(
            window_baseline(coin(0.05), mean_control=20.0), PLAN, n=10, delta=1.0
        ),
        "few_expected_windows_shared": solve(
            window_baseline(coin(0.05, "shared_block")), PLAN, n=30, delta=1.0
        ),
        "admission_below_target": solve(
            window_baseline(coin(0.5), windows_per_unit=4, mean_control=20.0),
            PLAN,
            n=1,
            delta=1.0,
        ),
        "size_cap": size_at(window_baseline(sd_control=1e6), 1e-3, PLAN),
        "size_cap_shared": size_at(
            window_baseline(coin(0.5, "shared_block"), sd_control=1e6), 1e-3, PLAN
        ),
        "admission_underflows": solve(
            window_baseline(coin(1e-300), windows_per_unit=4), PLAN, n=1, delta=1.0
        ),
        "effect_overflows": mde_at(window_baseline(sd_control=1e308), 1, PLAN),
    }


@call("window.relative", "Percent-of-control fields of a window plan: control level and spread")
def _() -> Any:
    levels = {
        "absent": {},
        "typical": {"mean_control": 20.0},
        "integer": {"mean_control": 20},
        "no_control_spread": {"mean_control": 20.0, "sd_control": 0.0, "sd_treated": 2.0},
        "tiny_level": {"mean_control": 5e-324},
        "huge_level": {"mean_control": 1e308},
        "huge_level_tiny_spread": {"mean_control": 1e308, "sd_control": 1e-300},
    }
    out: dict[str, Any] = {}
    for name, fields in levels.items():
        out[name] = {
            "unit": solve(window_baseline(**fields), PLAN, n=10, delta=1.0),
            "shared": mde_at(window_baseline(coin(0.5, "shared_block"), **fields), 48, PLAN),
            "one_sided": power_at(
                window_baseline(**fields),
                10,
                1.0,
                AnalysisPlan(primary=["orders"], alternative="greater"),
            ),
        }
    return out


def ratio_history() -> tuple[list[list[float]], list[list[int]]]:
    """Recorded numerators and denominators: four stores by eight untreated windows."""
    denominators = [[3 + (store + index) % 4 for index in range(8)] for store in range(4)]
    numerators = [
        [round(d * (2.0 + 0.1 * store) + jitter(store, index), 3) for index, d in enumerate(row)]
        for store, row in enumerate(denominators)
    ]
    return numerators, denominators


@call("window.from_control_windows", "Baseline from untreated history: every option and shape")
def _() -> Any:
    numerators, denominators = ratio_history()
    long = [[10.0 + store + jitter(store, index) for index in range(25)] for store in range(3)]
    shared = coin(0.5, "shared_block")
    cases: Thunks = {
        "default": history_baseline,
        "stretches_of_four": lambda: history_baseline(windows_per_unit=4),
        "stretches_of_five_drop_remainder": lambda: history_baseline(
            observed=long, windows_per_unit=5
        ),
        "whole_history": lambda: history_baseline(observed=long),
        "shared_roster_mean": lambda: history_baseline(shared),
        "shared_stretches": lambda: history_baseline(shared, observed=long, windows_per_unit=6),
        "ratio": lambda: history_baseline(observed=numerators, denominators=denominators),
        "ratio_stretches": lambda: history_baseline(
            observed=numerators, denominators=denominators, windows_per_unit=4
        ),
        "ratio_shared": lambda: history_baseline(
            shared, observed=numerators, denominators=denominators
        ),
        "one_store": lambda: history_baseline(observed=[HISTORY[0]]),
        "constant_history": lambda: history_baseline(observed=[[5.0] * 6, [7.0] * 6]),
        "skewed_coin": lambda: history_baseline(coin(0.2, washout=1, observation=2)),
        "one_arm_mapping": lambda: history_baseline(coin({"treatment": 0.4})),
        "numpy_array": lambda: history_baseline(observed=np.array(HISTORY)),
        "numpy_integers": lambda: history_baseline(
            observed=np.array([[2**53 + 2 * i for i in range(6)], [2**53] * 6], dtype=np.int64)
        ),
        "tuples_of_integers": lambda: history_baseline(observed=((10, 12, 9, 11), (7, 8, 6, 9))),
        "decimals_and_fractions": lambda: history_baseline(
            observed=[
                [Decimal("10.2"), Fraction(49, 5), Decimal("11.1"), Fraction(52, 5)],
                [Decimal("12.0"), Fraction(23, 2), Decimal("12.3"), Fraction(59, 5)],
            ]
        ),
        "polars_rows": lambda: history_baseline(
            observed=pl.DataFrame(HISTORY, orient="row").rows()
        ),
        "pandas_values": lambda: history_baseline(observed=pd.DataFrame(HISTORY).to_numpy()),
        "large_offset": lambda: history_baseline(
            observed=[[1e15 + value for value in row] for row in HISTORY]
        ),
        "near_overflow": lambda: history_baseline(observed=[[1e308, -1e308, 1e308, -1e308]] * 2),
        "beyond_sd_range": lambda: history_baseline(
            observed=[[10**400, -(10**400), 10**400, -(10**400)]] * 2
        ),
        "other_labels": lambda: history_baseline(control="off", treatment="on", metric="trips"),
    }
    out = each(cases)
    out["solved"] = {}
    for name, thunk in cases.items():
        if name in ("other_labels", "beyond_sd_range"):
            continue
        n = 48 if name.startswith(("shared", "ratio_shared")) else 20
        out["solved"][name] = attempt(
            lambda thunk=thunk, n=n: answers(
                switchback_minimum_detectable_effect(n, thunk(), AnalysisPlan(primary="orders"))
            )
        )
    return out


@call("window.numeric_edges", "Window SDs and levels near overflow, underflow and exact halves")
def _() -> Any:
    cases = {
        "largest_sd": {"sd_control": sys.float_info.max},
        "large_sd": {"sd_control": 1e154, "sd_treated": 1e153},
        "smallest_sd": {"sd_control": 5e-324},
        "small_sd": {"sd_control": 1e-150, "sd_treated": 1e-160},
        "unequal_sds": {"sd_control": 1e-3, "sd_treated": 1e3},
        "integer_sds": {"sd_control": 2, "sd_treated": 3},
        "many_windows": {"windows_per_unit": 2**53},
    }
    out: dict[str, Any] = {
        name: {
            "power": brief(
                lambda f=fields: switchback_achieved_power(10, 1.0, window_baseline(**f), PLAN)
            ),
            "mde": brief(
                lambda f=fields: switchback_minimum_detectable_effect(
                    10, window_baseline(**f), PLAN
                )
            ),
            "required": brief(
                lambda f=fields: switchback_required_blocks_or_units(
                    1.0, window_baseline(**f), PLAN
                )
            ),
        }
        for name, fields in cases.items()
    }
    for probability in (5e-324, 1e-17, 1 - 2**-53):
        out[f"coin_at_{probability!r}"] = brief(
            lambda p=probability: switchback_achieved_power(10, 1.0, window_baseline(coin(p)), PLAN)
        )
    return out


# --------------------------------------------------------------------------------------
# Schedule checks: the chance a drawn schedule cannot be analysed
# --------------------------------------------------------------------------------------


def refusal(assignment: Any, n: Any, **options: Any) -> Any:
    return attempt(lambda: switchback_schedule_refusal_probability(assignment, n, **options))


@call("schedule.paired_orders", "CT/TC orders: independent per unit-cycle and shared per block")
def _() -> Any:
    out: dict[str, Any] = {}
    for p_ct in (0.5, 0.8, 0.99, 1e-12):
        for n in (2, 3, 10, 30, 100, 10_000, 2**40, 2**53):
            out[f"{p_ct!r}:{n}"] = {
                "independent": refusal(independent(p_ct), n),
                "independent_4_cycles": refusal(independent(p_ct), n, cycles_per_unit=4),
                "shared": refusal(shared_order(p_ct), n),
            }
    out["window_ignored"] = refusal(independent(0.5, washout=2, observation=3, carryover=1), 100)
    return out


@call("schedule.fixed_count_two_arm", "Fixed count, one treatment: positions, treated count, draws")
def _() -> Any:
    out: dict[str, Any] = {}
    for periods, treated in ((3, 1), (3, 2), (4, 2), (5, 1), (5, 4), (12, 6), (64, 32), (512, 1)):
        for n in (2, 12, 48, 1000):
            out[f"{periods}:{treated}:{n}"] = {
                "shared": refusal(fixed_count(periods, treated, "shared_block"), n),
                "unit_cycles_3": refusal(
                    fixed_count(periods, treated, "unit_cycle"), n, cycles_per_unit=3
                ),
            }
    out["512_positions_half_treated"] = refusal(fixed_count(512, 256, "shared_block"), 4)
    out["one_arm_mapping"] = refusal(fixed_count(5, {"B": 2}, "unit_cycle"), 6, cycles_per_unit=4)
    out["one_arm_mapping_named"] = refusal(
        fixed_count(5, {"B": 2}, "unit_cycle"), 6, cycles_per_unit=4, arm="B"
    )
    out["same_as_integer"] = refusal(fixed_count(5, 2, "unit_cycle"), 6, cycles_per_unit=4)
    out["many_draws"] = refusal(fixed_count(5, 2, "unit_cycle"), 2**26, cycles_per_unit=2**26)
    return out


@call("schedule.fixed_count_several_arms", "Fixed count per arm: one pair, the design, work limits")
def _() -> Any:
    designs = {
        "1+1 of 4": (4, {"B": 1, "C": 1}),
        "2+2 of 6": (6, {"B": 2, "C": 2}),
        "1+3 of 6": (6, {"B": 1, "C": 3}),
        "1+1+1 of 5": (5, {"B": 1, "C": 1, "D": 1}),
        "1+1+1+1 of 5": (5, {"B": 1, "C": 1, "D": 1, "E": 1}),
        "1+1+1+1 of 6": (6, {"B": 1, "C": 1, "D": 1, "E": 1}),
        "five treatment arms": (7, {"B": 1, "C": 1, "D": 1, "E": 1, "F": 1}),
        "3+3+3+3 of 14": (14, {"B": 3, "C": 3, "D": 3, "E": 3}),
        "10+10+10 of 40": (40, {"B": 10, "C": 10, "D": 10}),
        "60+60 of 200": (200, {"B": 60, "C": 60}),
        "200+200 of 512": (512, {"B": 200, "C": 200}),
    }
    out: dict[str, Any] = {}
    for name, (periods, counts) in designs.items():
        unit = fixed_count(periods, counts, "unit_cycle")
        block = fixed_count(periods, counts, "shared_block")
        # Five labels on five positions is the largest design computed exactly: two seconds.
        light = name != "1+1+1+1 of 5"
        out[name] = {
            "design": refusal(unit, 10, cycles_per_unit=3),
            "design_shared_blocks": refusal(block, 30) if light else None,
            **{f"pair_{arm}": refusal(unit, 10, cycles_per_unit=3, arm=arm) for arm in ("B", "C")},
            "design_two_draws": refusal(unit, 2) if light else None,
        }
    return out


@call("schedule.window_coin", "Coin per window: one probability or one per arm, unit and shared")
def _() -> Any:
    out: dict[str, Any] = {}
    for probability in (0.5, 0.2, 0.95, 1e-9):
        for windows in (4, 5, 12, 48, 1000):
            out[f"{probability!r}:{windows}"] = {
                "one_unit": refusal(coin(probability), 1, cycles_per_unit=windows),
                "ten_units": refusal(coin(probability), 10, cycles_per_unit=windows),
                "shared": refusal(coin(probability, "shared_block"), windows),
            }
    several = {"B": 0.25, "C": 0.15}
    for windows in (4, 12, 48, 400):
        out[f"several:{windows}"] = {
            "design_unit": refusal(coin(several), 6, cycles_per_unit=windows),
            "pair_B_unit": refusal(coin(several), 6, cycles_per_unit=windows, arm="B"),
            "pair_C_unit": refusal(coin(several), 6, cycles_per_unit=windows, arm="C"),
            "design_shared": refusal(coin(several, "shared_block"), windows),
            "pair_C_shared": refusal(coin(several, "shared_block"), windows, arm="C"),
        }
    ten = {f"arm{i}": 0.05 for i in range(10)}
    eleven = {f"arm{i}": 0.05 for i in range(11)}
    out["ten_arms_design"] = refusal(coin(ten), 4, cycles_per_unit=200)
    out["eleven_arms_design"] = refusal(coin(eleven), 4, cycles_per_unit=200)
    out["eleven_arms_design_shared"] = refusal(coin(eleven, "shared_block"), 800)
    out["eleven_arms_one_pair"] = refusal(coin(eleven), 4, cycles_per_unit=200, arm="arm3")
    out["one_arm_mapping"] = refusal(coin({"treatment": 0.4}), 6, cycles_per_unit=12)
    out["one_arm_mapping_named"] = refusal(
        coin({"treatment": 0.4}), 6, cycles_per_unit=12, arm="treatment"
    )
    return out


@call("schedule.ranges", "Positions, draws and cycles per unit at both ends and just outside")
def _() -> Any:
    block, unit = fixed_count(5, 4, "shared_block"), fixed_count(5, 2, "unit_cycle")
    cases: Thunks = {
        "n_2": lambda: switchback_schedule_refusal_probability(block, 2),
        "n_1": lambda: switchback_schedule_refusal_probability(block, 1),
        "n_0": lambda: switchback_schedule_refusal_probability(block, 0),
        "n_2**53": lambda: switchback_schedule_refusal_probability(block, 2**53),
        "n_2**53+1": lambda: switchback_schedule_refusal_probability(block, 2**53 + 1),
        "n_2**40": lambda: switchback_schedule_refusal_probability(block, 2**40),
        "n_true": lambda: switchback_schedule_refusal_probability(block, True),
        "n_float": lambda: switchback_schedule_refusal_probability(block, 12.0),
        "n_text": lambda: switchback_schedule_refusal_probability(block, "12"),
        "n_none": lambda: switchback_schedule_refusal_probability(block, None),
        "n_numpy": lambda: switchback_schedule_refusal_probability(block, np.int64(12)),
        "cycles_default": lambda: switchback_schedule_refusal_probability(unit, 6),
        "cycles_1": lambda: switchback_schedule_refusal_probability(unit, 6, cycles_per_unit=1),
        "cycles_0": lambda: switchback_schedule_refusal_probability(unit, 6, cycles_per_unit=0),
        "cycles_float": lambda: switchback_schedule_refusal_probability(
            unit, 6, cycles_per_unit=4.0
        ),
        "cycles_true": lambda: switchback_schedule_refusal_probability(
            unit, 6, cycles_per_unit=True
        ),
        "cycles_2**53": lambda: switchback_schedule_refusal_probability(
            unit, 2, cycles_per_unit=2**53
        ),
        "draws_2**53": lambda: switchback_schedule_refusal_probability(
            unit, 2**27, cycles_per_unit=2**26
        ),
        "shared_cycles_2": lambda: switchback_schedule_refusal_probability(
            block, 12, cycles_per_unit=2
        ),
        "shared_order_cycles_2": lambda: switchback_schedule_refusal_probability(
            shared_order(0.5), 12, cycles_per_unit=2
        ),
        "positions_3": lambda: switchback_schedule_refusal_probability(
            fixed_count(3, 1, "shared_block"), 12
        ),
        "positions_512": lambda: switchback_schedule_refusal_probability(
            fixed_count(512, 511, "shared_block"), 12
        ),
        "positions_513": lambda: switchback_schedule_refusal_probability(
            fixed_count(513, 1, "shared_block"), 12
        ),
        "positions_513_per_arm": lambda: switchback_schedule_refusal_probability(
            fixed_count(513, {"B": 1, "C": 1}, "shared_block"), 12
        ),
        "window_units_0": lambda: switchback_schedule_refusal_probability(
            COIN, 0, cycles_per_unit=12
        ),
        "window_units_2**53": lambda: switchback_schedule_refusal_probability(
            COIN, 2**53, cycles_per_unit=12
        ),
        "window_3_windows": lambda: switchback_schedule_refusal_probability(
            COIN, 6, cycles_per_unit=3
        ),
        "window_default_cycles": lambda: switchback_schedule_refusal_probability(COIN, 6),
        "window_2**53_windows": lambda: switchback_schedule_refusal_probability(
            COIN, 6, cycles_per_unit=2**53
        ),
        "window_shared_3": lambda: switchback_schedule_refusal_probability(
            coin(0.5, "shared_block"), 3
        ),
        "window_shared_cycles_2": lambda: switchback_schedule_refusal_probability(
            coin(0.5, "shared_block"), 12, cycles_per_unit=2
        ),
        "window_shared_cycles_float": lambda: switchback_schedule_refusal_probability(
            coin(0.5, "shared_block"), 12, cycles_per_unit=1.0
        ),
    }
    return each(cases)


@call("refuse.schedule", "Schedule checks refused: not an assignment, arms that do not exist")
def _() -> Any:
    per_arm = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle")
    cases: Thunks = {
        "not_an_assignment": lambda: switchback_schedule_refusal_probability(
            IndependentBernoulliOrder(probability_ct=0.5), 12
        ),
        "assignment_is_a_mapping": lambda: switchback_schedule_refusal_probability(
            {"sequence": {"scheme": "shared_schedule", "probability_ct": 0.5}}, 12
        ),
        "assignment_is_none": lambda: switchback_schedule_refusal_probability(None, 12),
        "arm_on_independent_order": lambda: switchback_schedule_refusal_probability(
            independent(0.5), 12, arm="treatment"
        ),
        "arm_on_shared_order": lambda: switchback_schedule_refusal_probability(
            shared_order(0.5), 12, arm="treatment"
        ),
        "arm_on_integer_count": lambda: switchback_schedule_refusal_probability(
            fixed_count(5, 2, "unit_cycle"), 12, arm="treatment"
        ),
        "arm_on_scalar_coin": lambda: switchback_schedule_refusal_probability(
            COIN, 6, cycles_per_unit=12, arm="treatment"
        ),
        "unknown_arm_fixed_count": lambda: switchback_schedule_refusal_probability(
            per_arm, 12, arm="D"
        ),
        "control_as_arm_fixed_count": lambda: switchback_schedule_refusal_probability(
            per_arm, 12, arm="A"
        ),
        "unknown_arm_one_arm_mapping": lambda: switchback_schedule_refusal_probability(
            fixed_count(5, {"B": 2}, "unit_cycle"), 12, arm="C"
        ),
        "unknown_arm_coin": lambda: switchback_schedule_refusal_probability(
            SEVERAL_COIN, 6, cycles_per_unit=12, arm="D"
        ),
        "arm_not_text": lambda: switchback_schedule_refusal_probability(per_arm, 12, arm=1),
        "no_control_period": lambda: switchback_schedule_refusal_probability(
            fixed_count(4, {"B": 2, "C": 2}, "unit_cycle"), 12
        ),
        "zero_count_for_an_arm": lambda: switchback_schedule_refusal_probability(
            fixed_count(6, {"B": 0, "C": 2}, "unit_cycle"), 12
        ),
        "no_treated_period": lambda: switchback_schedule_refusal_probability(
            fixed_count(5, 0, "shared_block"), 12
        ),
        "all_treated": lambda: switchback_schedule_refusal_probability(
            fixed_count(5, 5, "shared_block"), 12
        ),
        "two_positions": lambda: switchback_schedule_refusal_probability(
            fixed_count(2, 1, "shared_block"), 12
        ),
        "coin_probabilities_sum_to_one": lambda: switchback_schedule_refusal_probability(
            coin({"B": 0.5, "C": 0.5}), 6, cycles_per_unit=12
        ),
        "coin_probability_zero": lambda: switchback_schedule_refusal_probability(
            coin(0.0), 6, cycles_per_unit=12
        ),
        "order_probability_one": lambda: switchback_schedule_refusal_probability(
            independent(1.0), 12
        ),
        "unknown_option": lambda: switchback_schedule_refusal_probability(
            independent(0.5), 12, units=3
        ),
    }
    return each(cases)


# --------------------------------------------------------------------------------------
# Unit-cycle bounds: a declared population law, its envelope, and the planners over them
# (increment.power.unit_cycle; declarations in increment.semantics.unit_cycle)
# --------------------------------------------------------------------------------------

PROVENANCE = ProspectiveAssumptionProvenance(
    assumption_id="store-week-noise",
    assumption_version="1",
    justification="bound taken from the 2024 pricing study",
    declaration_id="plan-2025-01",
)


def cycle(
    ct_mean: float = 1.0,
    tc_mean: float = 1.0,
    loads: tuple[float, float] = (1.0, 1.0),
    counts: tuple[int, int] = (1, 1),
) -> Any:
    return UnitCycleCycleLaw(
        ct_mean=ct_mean,
        tc_mean=tc_mean,
        ct_noise_load=loads[0],
        tc_noise_load=loads[1],
        ct_innovation_count=counts[0],
        tc_innovation_count=counts[1],
    )


def two_types() -> tuple[Any, ...]:
    """Two store types of two cycles each: one balanced, one whose orders differ."""
    return (
        UnitCycleTypeLaw(weight=1.0, cycles=(cycle(), cycle(1.2, 0.8))),
        UnitCycleTypeLaw(
            weight=3.0,
            cycles=(cycle(1.5, 0.5, (0.5, 2.0), (2, 3)), cycle(0.9, 1.1, (1.5, 0.5), (4, 1))),
        ),
    )


def joint_law(*, p_ct: float = 0.5, **fields: Any) -> Any:
    """A declared ``UnitCycleJointLaw``; ``fields`` override the two-type population below."""
    declared: dict[str, Any] = {
        "assignment": independent(p_ct),
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "response_meaning": "retained_total",
        "types": two_types(),
        "innovation": NormalInnovation(),
        "reuse_probability": 0.25,
        "provenance": PROVENANCE,
    }
    return UnitCycleJointLaw(**(declared | fields))


def envelope(*, p_ct: float = 0.5, **fields: Any) -> Any:
    """A hand-declared ``UnitCycleVarianceEnvelope``: a bound stated without a full law."""
    declared: dict[str, Any] = {
        "assignment": independent(p_ct),
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "response_meaning": "retained_total",
        "cycles_per_unit": 2,
        "residual_variance_upper": 1.5,
        "provenance": PROVENANCE,
    }
    return UnitCycleVarianceEnvelope(**(declared | fields))


def rule(reference: Any, **fields: Any) -> Any:
    """The decision rule that carries ``reference`` (an envelope) for the unit-cycle planners."""
    declared: dict[str, Any] = {
        "metric": "orders",
        "role": "primary",
        "alternative": "two-sided",
        "null_abs": 0.0,
        "alpha": 0.05,
        "reference": reference,
    }
    return ContrastDecisionProcedure(**(declared | fields))


def law_rule(law: Any, **fields: Any) -> Any:
    return rule(unit_cycle_variance_envelope(law), **fields)


def laws() -> dict[str, Callable[[], Any]]:
    """Declared laws by what they vary: order probability, reuse, types, cycles, noise."""
    one_type = (UnitCycleTypeLaw(weight=1.0, cycles=(cycle(2.0, 2.0),)),)
    silent = (UnitCycleTypeLaw(weight=1.0, cycles=(cycle(2.0, 2.0, (0.0, 0.0)),)),)
    return {
        "two_types": joint_law,
        "p80": lambda: joint_law(p_ct=0.8),
        "p01": lambda: joint_law(p_ct=0.01),
        "no_reuse": lambda: joint_law(reuse_probability=0.0),
        "always_reuse": lambda: joint_law(reuse_probability=1.0),
        "one_type_one_cycle": lambda: joint_law(types=one_type),
        "no_noise": lambda: joint_law(types=silent),
        "no_noise_p80": lambda: joint_law(types=silent, p_ct=0.8),
        "order_effect_only": lambda: joint_law(
            types=(UnitCycleTypeLaw(weight=1.0, cycles=(cycle(3.0, 1.0, (0.0, 0.0)),)),)
        ),
        "pre_normalized_mean": lambda: joint_law(response_meaning="pre_normalized_retained_mean"),
        "tiny_weight": lambda: joint_law(
            types=(
                UnitCycleTypeLaw(weight=5e-324, cycles=(cycle(100.0, 100.0),)),
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(),)),
            )
        ),
        "weights_not_normalized": lambda: joint_law(
            types=tuple(
                UnitCycleTypeLaw(weight=item.weight * 7.0, cycles=item.cycles)
                for item in two_types()
            )
        ),
        "negative_loads": lambda: joint_law(
            types=(UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1.0, -1.0, (-2.0, 0.5), (3, 7)),)),)
        ),
        "huge_means": lambda: joint_law(
            types=(
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1e200, -1e200),)),
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1e200, 1e200),)),
            )
        ),
        "largest_means": lambda: joint_law(
            types=(
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(sys.float_info.max, 0.0),)),
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(sys.float_info.max, 0.0),)),
            )
        ),
        "tiny_everything": lambda: joint_law(
            types=(UnitCycleTypeLaw(weight=1.0, cycles=(cycle(5e-324, 0.0, (5e-324, 0.0)),)),)
        ),
        "offset_above_2**53": lambda: joint_law(
            types=(
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(float(2**53), float(2**53 + 2)),)),
                UnitCycleTypeLaw(weight=1.0, cycles=(cycle(float(2**53 + 2), float(2**53)),)),
            )
        ),
    }


@call("unitcycle.law_moments", "Population moments and the matching envelope of each declared law")
def _() -> Any:
    return {
        name: {
            "moments": brief_law(lambda build=build: unit_cycle_law_moments(build())),
            "envelope": attempt(
                lambda build=build: unit_cycle_variance_envelope(build()).residual_variance_upper
            ),
        }
        for name, build in laws().items()
    } | {
        "whole_moments": attempt(lambda: unit_cycle_law_moments(joint_law())),
        "whole_envelope": attempt(lambda: unit_cycle_variance_envelope(joint_law(p_ct=0.8))),
        "innovation_does_not_matter": attempt(
            lambda: unit_cycle_law_moments(
                joint_law(innovation=CenteredGammaInnovation(shape=2.0))
            ).model_dump(exclude={"law"})
        ),
    }


def brief_law(thunk: Callable[[], Any]) -> Any:
    """``attempt`` on a unit-cycle result without the echo of its law, envelope and rule."""

    def trimmed() -> Any:
        return {
            key: value
            for key, value in norm(thunk()).items()
            if key not in ("law", "envelope", "procedure")
        }

    return attempt(trimmed)


def bound(reference: Any, n: Any = 30, effect: Any = 3.0, **fields: Any) -> Any:
    return brief_law(
        lambda: unit_cycle_power_lower_bound(
            reference, rule(reference, **fields), n=n, effect_delta=effect
        )
    )


@call(
    "unitcycle.lower_bound", "Certified power lower bound under an envelope: sizes, effects, rules"
)
def _() -> Any:
    declared, skewed = envelope(), envelope(p_ct=0.8)
    from_law = unit_cycle_variance_envelope(joint_law())
    out: dict[str, Any] = {
        "whole": attempt(
            lambda: unit_cycle_power_lower_bound(declared, rule(declared), n=30, effect_delta=3.0)
        ),
        "whole_from_law": attempt(
            lambda: unit_cycle_power_lower_bound(
                from_law, rule(from_law, alternative="greater"), n=30, effect_delta=3.0
            )
        ),
    }
    out["n"] = {
        str(n): bound(declared, n) for n in (1, 2, 3, 10, 30, 200, 10_000, 2**40, np.int64(30))
    }
    out["effect"] = {
        repr(effect): bound(declared, 30, effect)
        for effect in (0.0, -0.0, 1e-300, 0.5, 1.0, 3.0, -3.0, 1e150, 1e200, 1e308, 2**53 + 2, "3")
    }
    out["rules"] = {
        "greater": bound(declared, alternative="greater"),
        "greater_wrong_side": bound(declared, 30, -3.0, alternative="greater"),
        "less": bound(declared, 30, -3.0, alternative="less"),
        "less_wrong_side": bound(declared, alternative="less"),
        "two_sided_prefers_decrease": bound(declared, 30, -3.0, preferred_direction="decrease"),
        "two_sided_prefers_decrease_wrong_side": bound(declared, preferred_direction="decrease"),
        "shifted_null": bound(declared, 30, 3.0, null_abs=1.0),
        "shifted_null_inside": bound(declared, 30, 0.5, null_abs=1.0),
        "guardrail_role": bound(declared, role="guardrail", alternative="greater", null_abs=-0.5),
        "one_sided_alpha_above_half": bound(declared, alternative="greater", alpha=0.75),
    }
    out["alpha"] = {
        repr(alpha): bound(declared, alpha=alpha)
        for alpha in (0.05, 0.01, 0.5, 0.999, 1e-6, 1e-12, 1e-300, 5e-324)
    }
    out["skewed_order"] = {str(n): bound(skewed, n) for n in (1, 2, 5, 30, 200)}
    out["envelopes"] = {
        "no_variance": bound(envelope(residual_variance_upper=0.0)),
        "no_variance_skewed": bound(envelope(p_ct=0.8, residual_variance_upper=0.0)),
        "no_variance_one_unit": bound(envelope(residual_variance_upper=0.0), 1),
        "tiny_variance": bound(envelope(residual_variance_upper=5e-324)),
        "huge_variance": bound(envelope(residual_variance_upper=1e300)),
        "largest_variance": bound(envelope(residual_variance_upper=sys.float_info.max), 1),
        "one_cycle": bound(envelope(cycles_per_unit=1)),
        "many_cycles": bound(envelope(cycles_per_unit=500)),
        "pre_normalized_mean": bound(envelope(response_meaning="pre_normalized_retained_mean")),
        "extreme_order": bound(envelope(p_ct=1e-9), 2),
        "extreme_order_many_units": bound(envelope(p_ct=1e-9, cycles_per_unit=1), 10**10, 1e12),
    }
    return out


def simulate(
    law: Any, n: Any = 12, effect: Any = 2.0, *, whole: bool = False, **options: Any
) -> Any:
    """``unit_cycle_model_power`` at fixed seed 11, 120 repetitions, unless ``options`` say."""
    settings = {"repetitions": 120, "seed": 11, "mc_error": 0.05}
    procedure = options.pop("procedure", None)
    rule_fields = options.pop("rule", {})

    def run() -> Any:
        return unit_cycle_model_power(
            law,
            law_rule(law, **rule_fields) if procedure is None else procedure,
            n=n,
            effect_delta=effect,
            **(settings | options),
        )

    return attempt(run) if whole else brief_law(run)


@call("unitcycle.model_power", "Monte Carlo power under a declared law: seeded draws and bounds")
def _() -> Any:
    law = joint_law()
    out: dict[str, Any] = {
        "whole": simulate(law, whole=True),
        "laws": {name: simulate(build(), 12, 2.0) for name, build in laws().items()},
        "seeds": {str(seed): simulate(law, seed=seed) for seed in (0, 1, 11, 2**63, 2**64)},
        "repetitions": {str(count): simulate(law, repetitions=count) for count in (1, 2, 50, 300)},
        "batch_size": {str(size): simulate(law, batch_size=size) for size in (1, 7, 512, 10**9)},
        "mc_error": {
            repr(error): simulate(law, mc_error=error)
            for error in (0.05, 0.2, 1e-9, 5e-324, 1e-322, 1 - 2**-53)
        },
        "n": {str(n): simulate(law, n) for n in (1, 2, 3, 40)},
        "effect": {
            repr(effect): simulate(law, 12, effect)
            for effect in (0.0, 0.5, 1.0, -2.0, 1e150, 1e160, 1e308, "2")
        },
    }
    out["rules"] = {
        "greater": simulate(law, rule={"alternative": "greater"}),
        "greater_wrong_side": simulate(law, 12, -2.0, rule={"alternative": "greater"}),
        "less": simulate(law, 12, -2.0, rule={"alternative": "less"}),
        "shifted_null": simulate(law, 12, 2.0, rule={"null_abs": 1.0}),
        "alpha_01": simulate(law, rule={"alpha": 0.01}),
        "alpha_one_sided_75": simulate(law, rule={"alternative": "greater", "alpha": 0.75}),
        "alpha_tiny": simulate(law, rule={"alpha": 1e-300}),
    }
    out["simultaneous"] = {
        "two_sided": simulate(law, simultaneous_effects=True),
        "greater": simulate(law, simultaneous_effects=True, rule={"alternative": "greater"}),
        "less": simulate(law, 12, -2.0, simultaneous_effects=True, rule={"alternative": "less"}),
        "two_sided_loose_budget": simulate(law, mc_error=0.999, simultaneous_effects=True),
        "tight_budget": simulate(law, mc_error=1e-30, simultaneous_effects=True),
        "tiny_budget": simulate(law, mc_error=1e-320, simultaneous_effects=True),
    }
    return out


def innovations() -> dict[str, Any]:
    return {
        "normal": NormalInnovation(),
        "lognormal_0.5": CenteredLognormalInnovation(shape=0.5),
        "lognormal_1": CenteredLognormalInnovation(shape=1.0),
        "lognormal_2": CenteredLognormalInnovation(shape=2.0),
        "lognormal_40": CenteredLognormalInnovation(shape=40.0),
        "lognormal_1e-200": CenteredLognormalInnovation(shape=1e-200),
        "lognormal_1e200": CenteredLognormalInnovation(shape=1e200),
        "gamma_2": CenteredGammaInnovation(shape=2.0),
        "gamma_0.01": CenteredGammaInnovation(shape=0.01),
        "gamma_1e-300": CenteredGammaInnovation(shape=1e-300),
        "gamma_1e40": CenteredGammaInnovation(shape=1e40),
    }


@call(
    "unitcycle.innovations", "Each innovation law and shape, with and without reuse; failed draws"
)
def _() -> Any:
    out: dict[str, Any] = {}
    for name, innovation in innovations().items():
        out[name] = {
            f"reuse_{reuse!r}": simulate(
                joint_law(innovation=innovation, reuse_probability=reuse), 8, 2.0, repetitions=80
            )
            for reuse in (0.0, 0.25, 1.0)
        }
    failing = joint_law(innovation=CenteredGammaInnovation(shape=1e-300))
    out["failed_draws_whole"] = simulate(failing, 8, 2.0, repetitions=40, whole=True)
    out["failed_draws_simultaneous"] = simulate(
        failing, 8, 2.0, repetitions=40, simultaneous_effects=True
    )
    return out


@call("unitcycle.availability", "Draws that cannot be reported or certified: counts and bounds")
def _() -> Any:
    skewed = joint_law(p_ct=0.8)
    quiet = joint_law(types=(UnitCycleTypeLaw(weight=1.0, cycles=(cycle(2.0, 2.0, (0.0, 0.0)),)),))
    return {
        "point_overflows": simulate(skewed, 6, 1.5e308, whole=True),
        "point_overflows_less": simulate(skewed, 6, -1.5e308, rule={"alternative": "less"}),
        "effect_outside_certificate": simulate(joint_law(), 6, 1e160),
        "effect_outside_certificate_simultaneous": simulate(
            joint_law(), 6, 1e160, simultaneous_effects=True
        ),
        "no_variance_at_null": simulate(quiet, 6, 0.0),
        "no_variance_at_effect": simulate(quiet, 6, 1.0),
        "no_variance_one_sided": simulate(quiet, 6, 1.0, rule={"alternative": "greater"}),
        "no_variance_wrong_side": simulate(quiet, 6, -1.0, rule={"alternative": "greater"}),
        "no_variance_skewed": simulate(
            joint_law(
                p_ct=0.8,
                types=(UnitCycleTypeLaw(weight=1.0, cycles=(cycle(2.0, 2.0, (0.0, 0.0)),)),),
            ),
            6,
            1.0,
        ),
        "one_unit": simulate(joint_law(), 1, 50.0),
        "budget_exhausted": simulate(joint_law(p_ct=0.99), 3, 2.0, rule={"alpha": 1e-7}),
        "budget_just_enough": simulate(joint_law(p_ct=0.99), 3, 2.0, rule={"alpha": 1e-5}),
        "huge_variance": simulate(
            joint_law(
                types=(
                    UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1e150, -1e150),)),
                    UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1e150, 1e150),)),
                )
            ),
            6,
            1e150,
        ),
    }


def grid_search(law: Any, grid: Any, *, whole: bool = False, **options: Any) -> Any:
    """``unit_cycle_model_mde`` at n 12, target 0.5, seed 11, 120 repetitions, unless told."""
    settings = {"n": 12, "target_power": 0.5, "repetitions": 120, "seed": 11, "mc_error": 0.05}
    rule_fields = options.pop("rule", {})

    def run() -> Any:
        return unit_cycle_model_mde(
            law, law_rule(law, **rule_fields), effect_grid=grid, **(settings | options)
        )

    return attempt(run) if whole else brief_law(run)


@call("unitcycle.model_mde", "Smallest certified effect on a declared grid, under a declared law")
def _() -> Any:
    law = joint_law()
    return {
        "whole": grid_search(law, (0.0, 0.5, 1.0, 2.0, 4.0), whole=True),
        "grid_exhausted": grid_search(law, (0.0, 0.25, 0.5), whole=True),
        "plausible_not_feasible": grid_search(law, (0.0, 0.5, 1.0, 1.4), repetitions=30),
        "one_point": grid_search(law, [4.0]),
        "null_only": grid_search(law, [0.0]),
        "list_grid": grid_search(law, [1.0, 2.0, 4.0]),
        "numpy_grid": grid_search(law, np.array([1.0, 2.0, 4.0])),
        "generator_grid": grid_search(law, (x for x in (1.0, 2.0, 4.0))),
        "integer_grid": grid_search(law, (1, 2, 4)),
        "fine_grid": grid_search(law, tuple(i / 10 for i in range(41))),
        "less": grid_search(law, (0.0, -1.0, -2.0, -4.0), rule={"alternative": "less"}),
        "prefers_decrease": grid_search(
            law, (0.0, -1.0, -2.0, -4.0), rule={"preferred_direction": "decrease"}
        ),
        "greater": grid_search(law, (0.0, 1.0, 2.0, 4.0), rule={"alternative": "greater"}),
        "shifted_null": grid_search(law, (1.0, 2.0, 4.0), rule={"null_abs": 1.0}),
        "targets": {
            repr(target): grid_search(law, (0.0, 1.0, 2.0, 4.0), target_power=target)
            for target in (0.05, 0.8, 0.99, 5e-324, 1 - 2**-53)
        },
        "n": {str(n): grid_search(law, (0.0, 1.0, 2.0, 4.0, 40.0), n=n) for n in (1, 2, 40)},
        "seeds": {str(seed): grid_search(law, (0.0, 1.0, 2.0, 4.0), seed=seed) for seed in (0, 5)},
        "batch_size_1": grid_search(law, (0.0, 0.5, 1.0, 2.0, 4.0), batch_size=1),
        "skewed_order": grid_search(joint_law(p_ct=0.8), (0.0, 1.0, 2.0, 4.0)),
        "failed_draws": grid_search(
            joint_law(innovation=CenteredGammaInnovation(shape=1e-300)),
            (0.0, 2.0, 40.0),
            repetitions=40,
            whole=True,
        ),
        "beyond_certificate": grid_search(law, (0.0, 4.0, 1e160)),
        "tiny_budget_over_grid": grid_search(law, (0.0, 4.0), mc_error=1e-323),
    }


def size_search(law: Any, effect: Any = 2.0, *, whole: bool = False, **options: Any) -> Any:
    """``unit_cycle_model_required_units`` to 14 units, target 0.5, seed 11, 60 repetitions."""
    settings = {"target_power": 0.5, "max_n": 14, "repetitions": 60, "seed": 11, "mc_error": 0.05}
    rule_fields = options.pop("rule", {})

    def run() -> Any:
        return unit_cycle_model_required_units(
            law, law_rule(law, **rule_fields), effect_delta=effect, **(settings | options)
        )

    return attempt(run) if whole else brief_law(run)


@call("unitcycle.required_units", "Smallest certified number of units to a limit, under a law")
def _() -> Any:
    law = joint_law()
    return {
        "whole": size_search(law, whole=True),
        "search_limit": size_search(law, 0.2, whole=True),
        "plausible_not_feasible": size_search(law, 1.2, repetitions=20),
        "max_n_1": size_search(law, 50.0, max_n=1),
        "max_n_3": size_search(law, max_n=3),
        "at_null": size_search(law, 0.0),
        "wrong_side": size_search(law, -2.0, rule={"alternative": "greater"}),
        "less": size_search(law, -2.0, rule={"alternative": "less"}),
        "greater": size_search(law, rule={"alternative": "greater"}),
        "shifted_null": size_search(law, 3.0, rule={"null_abs": 1.0}),
        "targets": {
            repr(target): size_search(law, target_power=target)
            for target in (0.05, 0.8, 5e-324, 1 - 2**-53)
        },
        "seeds": {str(seed): size_search(law, seed=seed) for seed in (0, 5)},
        "batch_size_1": size_search(law, batch_size=1),
        "skewed_order": size_search(joint_law(p_ct=0.8)),
        "some_sizes_exhaust_alpha": size_search(
            joint_law(p_ct=0.99), 4.0, whole=True, rule={"alpha": 1e-4}, max_n=10
        ),
        "every_size_exhausts_alpha": size_search(
            joint_law(p_ct=0.99), 4.0, rule={"alpha": 1e-9}, max_n=6
        ),
        "failed_draws": size_search(
            joint_law(innovation=CenteredGammaInnovation(shape=1e-300)),
            40.0,
            max_n=4,
            repetitions=20,
            whole=True,
        ),
        "cutoff_unrepresentable": size_search(
            joint_law(
                types=(
                    UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1e150, -1e150),)),
                    UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1e150, 1e150),)),
                )
            ),
            1e150,
            max_n=3,
            rule={"alpha": 1e-300},
        ),
        "beyond_certificate": size_search(law, 1e160, max_n=4),
        "tiny_budget_over_sizes": size_search(law, mc_error=1e-323, max_n=4),
    }


# --------------------------------------------------------------------------------------
# Baselines fitted from a pilot (increment.workflows.planning_baseline), then solved
# --------------------------------------------------------------------------------------


def solved(found: Mapping[str, Any], plan: Any = None, **options: Any) -> dict[str, Any]:
    """Each pilot baseline of this lane's two kinds, recorded and put through the solvers."""
    out = recorded(found)
    for name, baseline in found.items():
        if isinstance(baseline, (SwitchbackBaseline, SwitchbackWindowBaseline)):
            out[name]["solved"] = {
                side: attempt(lambda live=live: answers(live))
                for side, live in live_solve(baseline, plan, **options).items()
            }
        elif not isinstance(baseline, Exception):
            # A trajectory or conversion pilot is sized by simulation: the other script's part.
            del out[name]["baseline"]
    return out


def live_solve(baseline: Any, plan: Any, **options: Any) -> dict[str, Any]:
    """The three solvers as live results or the errors they raised."""
    n, delta = options.pop("n", 20), options.pop("delta", 2.0)
    queries = {
        "power": lambda: switchback_achieved_power(n, delta, baseline, plan, **options),
        "mde": lambda: switchback_minimum_detectable_effect(n, baseline, plan, **options),
        "required": lambda: switchback_required_blocks_or_units(delta, baseline, plan, **options),
    }
    out: dict[str, Any] = {}
    for side, query in queries.items():
        try:
            out[side] = query()
        except Exception as error:
            out[side] = {"$raised": raised(error)}
    return out


def paired_pilots() -> dict[str, tuple[Any, list[dict[str, Any]]]]:
    """Paired-order pilots: the assignment and its dense rows."""
    laws_ = {
        "independent_p50": (independent(0.5, washout=1, observation=2), (6, 4, False, 3)),
        "independent_p75": (independent(0.75), (8, 3, False, 4)),
        "independent_carryover": (
            independent(0.5, washout=1, observation=3, carryover=1),
            (5, 4, False, 3),
        ),
        "independent_one_cycle": (independent(0.5), (9, 1, False, 3)),
        "shared_p50": (shared_order(0.5, washout=1, observation=1), (3, 10, True, 2)),
        "shared_p75_carryover": (
            shared_order(0.75, washout=0, observation=2, carryover=1),
            (4, 12, True, 4),
        ),
        "shared_one_store": (shared_order(0.5), (1, 12, True, 2)),
    }
    return {
        name: (
            assignment,
            panel(assignment, paired_orders(units, cycles, shared=shared, flip=flip)),
        )
        for name, (assignment, (units, cycles, shared, flip)) in laws_.items()
    }


@call(
    "pilot.paired_orders",
    "Pilot baselines of paired orders, every metric kind; only orders has one to solve here",
)
def _() -> Any:
    # The converted pilot is sized by simulation and the other two are refused as baselines.
    plan = AnalysisPlan(primary=["orders"])
    return {
        name: solved(pilots(rows, assignment), plan, metrics=[PILOT_METRICS[0]])
        for name, (assignment, rows) in paired_pilots().items()
    }


def window_pilots() -> dict[str, tuple[Any, list[dict[str, Any]], Any]]:
    """Coin-per-window pilots: the assignment, its dense rows and the design."""
    one = Randomized(control_group="control")
    several = Randomized(control_group="A")
    unit = coin(0.4, washout=1, observation=2, burnout=1)
    shared = coin(0.5, "shared_block")
    unit_arms = coin({"B": 0.25, "C": 0.25})
    shared_arms = coin({"B": 0.3, "C": 0.2}, "shared_block", washout=1, observation=1)
    return {
        "unit": (
            unit,
            panel(unit, flips(6, 12, {"treatment": 0.4}, control="control", shared=False)),
            one,
        ),
        "shared": (
            shared,
            panel(shared, flips(3, 20, {"treatment": 0.5}, control="control", shared=True)),
            one,
        ),
        "unit_several_arms": (
            unit_arms,
            panel(
                unit_arms,
                flips(5, 40, {"B": 0.25, "C": 0.25}, control="A", shared=False),
                {"B": 1.5, "C": -1.0},
            ),
            several,
        ),
        "shared_several_arms": (
            shared_arms,
            panel(
                shared_arms,
                flips(3, 48, {"B": 0.3, "C": 0.2}, control="A", shared=True),
                {"B": 1.5, "C": -1.0},
            ),
            several,
        ),
    }


@call("pilot.window_coin", "Pilot baselines of a coin per window, every metric kind, then solved")
def _() -> Any:
    out: dict[str, Any] = {}
    for name, (assignment, rows, design) in window_pilots().items():
        found = pilots(rows, assignment, design=design)
        shared = "shared" in name
        options = {"n": 48 if shared else 12, "delta": 1.0}
        out[name] = {
            metric: solved(
                {metric: baseline},
                AnalysisPlan(primary=[metric]),
                metrics=[spec for spec in PILOT_METRICS if spec.name == metric],
                **(options | ({"arm": "B"} if "several" in name else {})),
            )[metric]
            for metric, baseline in found.items()
        }
        if "several" in name:
            out[name]["every_arm"] = solved(
                {"orders": found["orders"]}, AnalysisPlan(primary=["orders"]), **options
            )["orders"]["solved"]
    return out


def _as_pandas(data: pl.DataFrame) -> Any:
    return data.to_pandas()


def _as_arrow(data: pl.DataFrame) -> Any:
    return data.to_arrow()


def _shuffled(data: pl.DataFrame) -> Any:
    return data.sample(fraction=1.0, shuffle=True, seed=5)


@call(
    "pilot.paths", "One pilot through polars, pandas, pyarrow, shuffled rows and the panel source"
)
def _() -> Any:
    out: dict[str, Any] = {}
    cases = {
        "independent": paired_pilots()["independent_p75"],
        "shared": paired_pilots()["shared_p50"],
        "window": window_pilots()["unit"][:2],
        "window_several": window_pilots()["unit_several_arms"][:2],
    }
    for name, (assignment, rows) in cases.items():
        design = Randomized(control_group="A") if "several" in name else HALF
        if name == "window":
            design = Randomized(control_group="control")
        found = {
            "polars": pilots(rows, assignment, design=design, names=("orders",)),
            "pandas": pilots(rows, assignment, design=design, names=("orders",), frame=_as_pandas),
            "pyarrow": pilots(rows, assignment, design=design, names=("orders",), frame=_as_arrow),
            "shuffled": pilots(rows, assignment, design=design, names=("orders",), frame=_shuffled),
        }
        source = None
        try:
            source = from_switchback_panel(
                observations_of(rows),
                **ROLES,
                metrics=PILOT_METRICS,
                identification=design,
                assignment=assignment,
                pre_assignment_forecasts=forecasts_of(rows),
            )
            found["panel"] = {"orders": source.planning_baseline(source.metrics[0])}
        except Exception as error:
            found["panel"] = {"orders": error}
        first = norm(found["polars"]["orders"])
        out[name] = {
            "baseline": recorded(found["polars"])["orders"],
            "same_as_polars": {
                path: {"$raised": raised(baselines["orders"])}
                if isinstance(baselines["orders"], Exception)
                else norm(baselines["orders"]) == first
                for path, baselines in found.items()
            },
            "panel_reference_effect_given": None
            if source is None
            else attempt(
                lambda source=source: source.planning_baseline(source.metrics[0], delta_ref=1.5)
            ),
            "solved_from_pandas": attempt(
                lambda found=found, arm={"arm": "B"} if "several" in name else {}: answers(
                    switchback_minimum_detectable_effect(
                        20, found["pandas"]["orders"], AnalysisPlan(primary=["orders"]), **arm
                    )
                )
            ),
        }
    return out


def _value_rows(
    orders: Mapping[tuple[str, int], tuple[str, ...]], value: Callable[[int, int, int, str], Any]
) -> pl.DataFrame:
    units = sorted({unit for unit, _ in orders})
    return pl.DataFrame(
        [
            {
                "unit": unit,
                "cycle": cycle,
                "period": period,
                "step": 0,
                "group": arm,
                "orders": value(units.index(unit), cycle, period, arm),
            }
            for (unit, cycle), order in orders.items()
            for period, arm in enumerate(order)
        ]
    )


def _value_pilot(frame: Any, assignment: Any, **binding: Any) -> Any:
    """The ``orders`` pilot baseline of a one-metric frame, solved; or the refusal."""
    options = {**ROLES, "metrics": {"orders": "mean"}, "identification": HALF, **binding}
    try:
        experiment, reader = from_switchback_frame(frame, assignment=assignment, **options)
        with reader:
            baseline = planning_baseline(experiment, reader, "orders")
    except Exception as error:
        return {"$raised": raised(error)}
    return solved({"orders": baseline}, AnalysisPlan(primary=["orders"]))["orders"]


@call(
    "pilot.numeric_edges", "Pilots with no variance, huge integers, decimals, offsets, tiny rosters"
)
def _() -> Any:
    def spread(u: int, c: int, p: int, arm: str) -> float:
        return 3.0 * jitter(u, c, p) + (2.0 if arm == "treatment" else 0.0)

    values: dict[str, Callable[[int, int, int, str], Any]] = {
        "constant_effect": lambda u, c, p, arm: 10.0 if arm == "treatment" else 5.0,
        "all_equal": lambda u, c, p, arm: 7.0,
        "integers_above_2**53": lambda u, c, p, arm: (
            2**53 + u + 2 * c + p + 3 * (arm == "treatment")
        ),
        "decimals": lambda u, c, p, arm: Decimal("10.10") + Decimal(u) / 4 + (arm == "treatment"),
        "large_offset": lambda u, c, p, arm: 1e15 + round(spread(u, c, p, arm), 3),
        "near_overflow": lambda u, c, p, arm: 1e307 * (1.0 + spread(u, c, p, arm)),
        "negative_control_level": lambda u, c, p, arm: -50.0 + spread(u, c, p, arm),
        "zero_control_level": lambda u, c, p, arm: 2.0 if arm == "treatment" else 0.0,
        "tiny_values": lambda u, c, p, arm: 1e-300 * spread(u, c, p, arm),
    }
    out: dict[str, Any] = {}
    for name, value in values.items():
        out[name] = {
            "independent": _value_pilot(
                _value_rows(paired_orders(5, 4, shared=False, flip=4), value), independent(0.75)
            ),
            "shared": _value_pilot(
                _value_rows(paired_orders(3, 8, shared=True, flip=2), value), shared_order(0.5)
            ),
            "window": _value_pilot(
                _value_rows(
                    flips(4, 16, {"treatment": 0.5}, control="control", shared=False), value
                ).drop("period"),
                COIN,
                period=None,
                identification=Randomized(control_group="control"),
            ),
        }
    few = {
        "one_unit_independent": (paired_orders(1, 6, shared=False), independent(0.5)),
        "two_units_independent": (paired_orders(2, 6, shared=False), independent(0.5)),
        "one_block_shared": (paired_orders(3, 1, shared=True, flip=2), shared_order(0.5)),
        "two_blocks_shared": (paired_orders(3, 2, shared=True, flip=2), shared_order(0.5)),
        "three_blocks_shared": (paired_orders(3, 3, shared=True, flip=2), shared_order(0.5)),
    }
    out["few_replicates"] = {
        name: _value_pilot(_value_rows(orders, spread), assignment)
        for name, (orders, assignment) in few.items()
    }
    return out


def _logged_pilot(
    frame: pl.DataFrame, log: pl.DataFrame, assignment: Any, *, zero: bool, schedule: bool = True
) -> Any:
    """The ``orders`` baseline of a pilot read against its assignment log, solved; or the refusal."""
    events = ("orders",) if zero else ()
    binding: dict[str, Any] = {
        "metrics": [MetricSpec(name="orders", missing="zero")] if zero else {"orders": "mean"}
    }
    if schedule:
        binding["schedule"] = SwitchbackObservationSchedule(
            assignments=log,
            units=tuple(sorted(log["unit"].unique())),
            cycles=log["cycle"].n_unique(),
            complete_event_metrics=events,
        )
    return _value_pilot(frame, assignment, **binding)


@call("pilot.missing_data", "Pilots with absent rows or null outcomes, with and without a log")
def _() -> Any:
    out: dict[str, Any] = {}
    laws_ = {
        "independent": (
            independent(0.5, washout=1, observation=1),
            paired_orders(4, 4, shared=False),
        ),
        "shared": (
            shared_order(0.5, washout=1, observation=1),
            paired_orders(3, 8, shared=True, flip=2),
        ),
        "window": (
            coin(0.5, washout=1, observation=1),
            flips(4, 12, {"treatment": 0.5}, control="control", shared=False),
        ),
    }
    for name, (assignment, orders) in laws_.items():
        frame = observations_of(panel(assignment, orders)).select(
            "unit", "cycle", "period", "step", "group", "orders"
        )
        log = frame.filter(pl.col("step") == 0).select("unit", "cycle", "period", "group")
        lost = (pl.col("unit") == "u01") & (pl.col("cycle") == 2) & (pl.col("period") == 0)
        retained_gone = frame.filter(~(lost & (pl.col("step") == 1)))
        washout_gone = frame.filter(~(lost & (pl.col("step") == 0)))
        nulled = frame.with_columns(
            orders=pl.when(lost & (pl.col("step") == 1)).then(None).otherwise(pl.col("orders"))
        )
        cycle_gone = frame.filter(pl.col("cycle") != 2)
        out[name] = {
            "complete_with_log": _logged_pilot(frame, log, assignment, zero=False),
            "complete_without_log": _logged_pilot(
                frame, log, assignment, zero=False, schedule=False
            ),
            "retained_row_absent": _logged_pilot(retained_gone, log, assignment, zero=False),
            "retained_row_absent_counts_zero": _logged_pilot(
                retained_gone, log, assignment, zero=True
            ),
            "retained_row_absent_no_log": _logged_pilot(
                retained_gone, log, assignment, zero=False, schedule=False
            ),
            "washout_row_absent": _logged_pilot(washout_gone, log, assignment, zero=False),
            "null_outcome": _logged_pilot(nulled, log, assignment, zero=False),
            "null_outcome_counts_zero": _logged_pilot(nulled, log, assignment, zero=True),
            "cycle_absent": _logged_pilot(cycle_gone, log, assignment, zero=False),
            "cycle_absent_counts_zero": _logged_pilot(cycle_gone, log, assignment, zero=True),
        }
    return out


# --------------------------------------------------------------------------------------
# Refusals of the closed-form planners: declarations, plans, arguments
# --------------------------------------------------------------------------------------


def verdict(thunk: Callable[[], Any]) -> Any:
    """The refusal a request raises, or ``accepted`` when it goes through."""
    try:
        thunk()
    except Exception as error:
        return {"$raised": raised(error)}
    return "accepted"


def verdicts(cases: Thunks) -> dict[str, Any]:
    return {name: verdict(thunk) for name, thunk in cases.items()}


@call(
    "refuse.paired_baseline", "SwitchbackBaseline declarations that do not describe a paired plan"
)
def _() -> Any:
    conversion = "retained_window_conversion_difference"
    cases: Thunks = {
        "coin_per_window_law": lambda: paired_baseline(assignment=COIN),
        "fixed_count_law": lambda: paired_baseline(assignment=fixed_count(5, 4, "unit_cycle")),
        "fixed_count_law_shared": lambda: paired_baseline(
            shared=True, assignment=fixed_count(5, 4, "shared_block")
        ),
        "conversion_aggregation": lambda: paired_baseline(aggregation="any", estimand=conversion),
        "conversion_aggregation_total_estimand": lambda: paired_baseline(aggregation="any"),
        "total_aggregation_conversion_estimand": lambda: paired_baseline(estimand=conversion),
        "unknown_aggregation": lambda: paired_baseline(aggregation="mean"),
        "same_groups": lambda: paired_baseline(treatment_group="control"),
        "empty_metric": lambda: paired_baseline(metric=""),
        "empty_group": lambda: paired_baseline(control_group=""),
        "zero_sd_a_with_rho": lambda: paired_baseline(sd_a=0.0),
        "zero_sd_g_with_rho": lambda: paired_baseline(sd_g=0.0),
        "negative_sd": lambda: paired_baseline(sd_a=-1.0),
        "rho_above_one": lambda: paired_baseline(rho=1.0000000000000002),
        "rho_below_minus_one": lambda: paired_baseline(rho=-1.5),
        "sd_not_finite": lambda: paired_baseline(sd_g=float("inf")),
        "reference_not_finite": lambda: paired_baseline(delta_ref=float("nan")),
        "sd_as_text": lambda: paired_baseline(sd_a="four"),
        "independent_without_cycles": lambda: paired_baseline(cycles_per_unit=None),
        "independent_with_roster": lambda: paired_baseline(shared_roster=("north",)),
        "shared_with_cycles": lambda: paired_baseline(shared=True, cycles_per_unit=4),
        "shared_without_roster": lambda: paired_baseline(shared=True, shared_roster=None),
        "empty_roster": lambda: paired_baseline(shared=True, shared_roster=()),
        "blank_roster_member": lambda: paired_baseline(shared=True, shared_roster=("north", " ")),
        "duplicate_roster_member": lambda: paired_baseline(
            shared=True, shared_roster=("north", "north")
        ),
        "roster_of_numbers": lambda: paired_baseline(shared=True, shared_roster=(1, 2)),
        "roster_as_list": lambda: paired_baseline(shared=True, shared_roster=["north", "south"]),
        "zero_cycles": lambda: paired_baseline(cycles_per_unit=0),
        "cycles_as_float": lambda: paired_baseline(cycles_per_unit=4.0),
        "cycles_as_true": lambda: paired_baseline(cycles_per_unit=True),
        "bounds_decreasing": lambda: paired_baseline(effect_bounds=(5.0, -5.0)),
        "bounds_one_point": lambda: paired_baseline(effect_bounds=(1.0, 1.0)),
        "bounds_not_finite": lambda: paired_baseline(effect_bounds=(-5.0, float("inf"))),
        "bounds_exclude_reference": lambda: paired_baseline(effect_bounds=(2.0, 5.0)),
        "bounds_end_at_reference": lambda: paired_baseline(effect_bounds=(1.0, 5.0)),
        "bounds_of_three": lambda: paired_baseline(effect_bounds=(-5.0, 0.0, 5.0)),
        "control_level_zero": lambda: paired_baseline(mean_control=0.0, sd_control=1.0),
        "control_level_negative": lambda: paired_baseline(mean_control=-2.0, sd_control=1.0),
        "control_level_not_finite": lambda: paired_baseline(
            mean_control=float("inf"), sd_control=1.0
        ),
        "control_spread_negative": lambda: paired_baseline(mean_control=20.0, sd_control=-1.0),
        "control_spread_not_finite": lambda: paired_baseline(
            mean_control=20.0, sd_control=float("nan")
        ),
        "control_level_alone": lambda: paired_baseline(mean_control=20.0),
        "control_spread_alone": lambda: paired_baseline(sd_control=3.0),
        "unknown_moment_source": lambda: paired_baseline(moment_source="guessed"),
        "unknown_effect_model": lambda: paired_baseline(effect_model="multiplicative"),
        "unknown_assumption": lambda: paired_baseline(identifying_assumption="none"),
        "unknown_field": lambda: paired_baseline(sd_b=1.0),
        "assignment_is_none": lambda: paired_baseline(assignment=None),
        "assignment_as_mapping": lambda: paired_baseline(
            assignment={
                "sequence": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
                "window": {"washout_steps": 0, "observation_steps": 1},
            }
        ),
        "assignment_mapping_bad_probability": lambda: paired_baseline(
            assignment={
                "sequence": {"scheme": "independent_bernoulli_order", "probability_ct": 1.5},
                "window": {"washout_steps": 0, "observation_steps": 1},
            }
        ),
        "nothing_declared": lambda: SwitchbackBaseline(),
    }
    return verdicts(cases)


@call("refuse.window_baseline", "SwitchbackWindowBaseline declarations and histories refused")
def _() -> Any:
    shared = coin(0.5, "shared_block")
    cases: Thunks = {
        "paired_order_law": lambda: window_baseline(independent(0.5)),
        "fixed_count_law": lambda: window_baseline(fixed_count(5, 4, "unit_cycle")),
        "unit_grain_without_windows": lambda: window_baseline(windows_per_unit=None),
        "shared_with_windows": lambda: window_baseline(shared, windows_per_unit=24),
        "three_windows": lambda: window_baseline(windows_per_unit=3),
        "windows_as_float": lambda: window_baseline(windows_per_unit=24.0),
        "windows_as_true": lambda: window_baseline(windows_per_unit=True),
        "two_arm_without_treatment": lambda: window_baseline(treatment_group=None),
        "same_groups": lambda: window_baseline(treatment_group="control"),
        "several_arm_with_treatment": lambda: several_baseline(treatment_group="B"),
        "control_is_a_treated_arm": lambda: several_baseline(control_group="B"),
        "two_arm_sd_per_arm": lambda: window_baseline(sd_control={"treatment": 2.0}),
        "two_arm_sd_treated_per_arm": lambda: window_baseline(sd_treated={"treatment": 2.0}),
        "two_arm_level_per_arm": lambda: window_baseline(mean_control={"treatment": 20.0}),
        "several_arm_one_sd": lambda: several_baseline(sd_control=2.0),
        "several_arm_one_sd_treated_default": lambda: several_baseline(
            sd_control=2.0, sd_treated=2.0
        ),
        "several_arm_missing_arm": lambda: several_baseline(sd_control={"B": 2.0}),
        "several_arm_extra_arm": lambda: several_baseline(
            sd_treated={"B": 2.0, "C": 1.0, "D": 1.0}
        ),
        "several_arm_one_level": lambda: several_baseline(mean_control=20.0),
        "several_arm_level_missing_arm": lambda: several_baseline(mean_control={"B": 20.0}),
        "negative_sd": lambda: window_baseline(sd_control=-1.0),
        "negative_sd_for_an_arm": lambda: several_baseline(sd_control={"B": -1.0, "C": 1.0}),
        "sd_not_finite": lambda: window_baseline(sd_treated=float("inf")),
        "sd_missing": lambda: SwitchbackWindowBaseline(
            assignment=COIN,
            metric="orders",
            control_group="control",
            treatment_group="treatment",
            windows_per_unit=24,
        ),
        "level_zero": lambda: window_baseline(mean_control=0.0),
        "level_negative": lambda: window_baseline(mean_control=-1.0),
        "level_not_finite": lambda: window_baseline(mean_control=float("inf")),
        "level_negative_for_an_arm": lambda: several_baseline(mean_control={"B": 20.0, "C": -1.0}),
        "unknown_metric_kind": lambda: several_baseline(metric_kind="conversion"),
        "empty_metric": lambda: window_baseline(metric=""),
        "unknown_field": lambda: window_baseline(cycles_per_unit=4),
        "history_paired_order_law": lambda: history_baseline(independent(0.5)),
        "history_fixed_count_law": lambda: history_baseline(fixed_count(5, 4, "unit_cycle")),
        "history_several_arms": lambda: history_baseline(SEVERAL_COIN),
        "history_is_a_number": lambda: history_baseline(observed=10.0),
        "history_is_flat": lambda: history_baseline(observed=[10.2, 9.8, 11.1, 10.4]),
        "history_is_text": lambda: history_baseline(observed="history"),
        "history_rows_of_text": lambda: history_baseline(observed=[["a", "b", "c", "d"]]),
        "history_is_none": lambda: history_baseline(observed=None),
        "history_empty": lambda: history_baseline(observed=[]),
        "history_empty_rows": lambda: history_baseline(observed=[[], []]),
        "history_ragged": lambda: history_baseline(observed=[HISTORY[0], HISTORY[1][:5]]),
        "history_with_none": lambda: history_baseline(observed=[[10.2, None, 11.1, 10.4]]),
        "history_with_nan": lambda: history_baseline(observed=[[10.2, float("nan"), 11.1, 10.4]]),
        "history_with_infinity": lambda: history_baseline(
            observed=[[10.2, float("inf"), 11.1, 10.4]]
        ),
        "history_with_true": lambda: history_baseline(observed=[[10.2, True, 11.1, 10.4]]),
        "history_with_numpy_bool": lambda: history_baseline(
            observed=np.array([[True, False, True, False]])
        ),
        "history_with_text_number": lambda: history_baseline(observed=[[10.2, "9.8", 11.1, 10.4]]),
        "history_of_three_windows": lambda: history_baseline(observed=[row[:3] for row in HISTORY]),
        "history_shorter_than_plan": lambda: history_baseline(windows_per_unit=7),
        "plan_of_three_windows": lambda: history_baseline(windows_per_unit=3),
        "plan_length_float": lambda: history_baseline(windows_per_unit=4.0),
        "plan_length_true": lambda: history_baseline(windows_per_unit=True),
        "plan_length_text": lambda: history_baseline(windows_per_unit="4"),
        "plan_length_zero": lambda: history_baseline(windows_per_unit=0),
        "denominators_other_shape": lambda: history_baseline(
            denominators=[[1.0] * 6, [1.0] * 6, [1.0] * 6]
        ),
        "denominators_ragged": lambda: history_baseline(
            denominators=[[1.0] * 6, [1.0] * 6, [1.0] * 6, [1.0] * 5]
        ),
        "denominators_sum_to_zero": lambda: history_baseline(denominators=[[0.0] * 6] * 4),
        "denominators_cancel": lambda: history_baseline(
            denominators=[[1.0] * 6, [-1.0] * 6, [2.0] * 6, [-2.0] * 6]
        ),
        "denominators_with_nan": lambda: history_baseline(
            denominators=[[1.0, float("nan"), 1.0, 1.0, 1.0, 1.0]] * 4
        ),
        "denominators_not_rows": lambda: history_baseline(denominators=3.0),
        "same_labels": lambda: history_baseline(treatment="control"),
        "missing_metric": lambda: SwitchbackWindowBaseline.from_control_windows(
            assignment=COIN, control="control", treatment="treatment", observed=HISTORY
        ),
        "positional_arguments": lambda: SwitchbackWindowBaseline.from_control_windows(
            COIN, "orders", "control", "treatment", HISTORY
        ),
        "from_pilot_not_statistics": lambda: SwitchbackWindowBaseline.from_pilot(
            {"metric": "orders"}, COIN
        ),
    }
    return verdicts(cases)


@call("refuse.plans", "Plans and metric declarations the planners cannot compile a rule from")
def _() -> Any:
    units, blocks = paired_baseline(), paired_baseline(shared=True)
    two_arm, several = window_baseline(), several_baseline()
    out: dict[str, Any] = {}
    for name, (plan, metrics) in refused_plans().items():
        out[name] = {
            "independent_power": verdict(
                lambda plan=plan, metrics=metrics: switchback_achieved_power(
                    20, 2.0, units, plan, metrics=metrics
                )
            ),
            "shared_mde": verdict(
                lambda plan=plan, metrics=metrics: switchback_minimum_detectable_effect(
                    20, blocks, plan, metrics=metrics
                )
            ),
            "window_required": verdict(
                lambda plan=plan, metrics=metrics: switchback_required_blocks_or_units(
                    1.0, two_arm, plan, metrics=metrics
                )
            ),
            "several_arm_power": verdict(
                lambda plan=plan, metrics=metrics: switchback_achieved_power(
                    12, 1.0, several, plan, metrics=metrics, arm="B"
                )
            ),
        }
    return out


def _wrong_baselines() -> dict[str, Any]:
    forged = paired_baseline().model_copy(update={"sd_a": -1.0})
    return {
        "none": None,
        "mapping": paired_baseline().model_dump(),
        "text": "orders",
        "number": 4.0,
        "assignment": independent(0.5),
        "envelope": envelope(),
        "plan": PLAN,
        "copy_with_negative_sd": forged,
        "copy_with_window_law": paired_baseline().model_copy(update={"assignment": COIN}),
        "window_copy_with_three_windows": window_baseline().model_copy(
            update={"windows_per_unit": 3}
        ),
        "window_copy_with_paired_law": window_baseline().model_copy(
            update={"assignment": independent(0.5)}
        ),
    }


@call("refuse.arguments", "Solver arguments refused: baselines, arms, size axes, wrong types")
def _() -> Any:
    units, blocks = paired_baseline(), paired_baseline(shared=True)
    two_arm, several = window_baseline(), several_baseline()
    power, mde, size = (
        switchback_achieved_power,
        switchback_minimum_detectable_effect,
        switchback_required_blocks_or_units,
    )
    out: dict[str, Any] = {
        "baseline": {
            name: {
                "power": verdict(lambda wrong=wrong: power(20, 2.0, wrong)),
                "mde": verdict(lambda wrong=wrong: mde(20, wrong)),
                "required": verdict(lambda wrong=wrong: size(2.0, wrong)),
            }
            for name, wrong in _wrong_baselines().items()
        }
    }
    cases: Thunks = {
        "arm_on_paired_power": lambda: power(20, 2.0, units, arm="treatment"),
        "arm_on_paired_mde": lambda: mde(20, blocks, arm="treatment"),
        "arm_on_paired_required": lambda: size(2.0, units, arm="treatment"),
        "arm_empty_on_paired": lambda: power(20, 2.0, units, arm=""),
        "own_arm_on_two_arm_window": lambda: power(10, 1.0, two_arm, arm="treatment"),
        "other_arm_on_two_arm_window": lambda: power(10, 1.0, two_arm, arm="B"),
        "control_as_arm_on_two_arm_window": lambda: mde(10, two_arm, arm="control"),
        "no_arm_on_several_power": lambda: power(12, 1.0, several),
        "unknown_arm_on_several": lambda: size(1.0, several, arm="D"),
        "control_as_arm_on_several": lambda: mde(12, several, arm="A"),
        "arm_not_text_on_several": lambda: power(12, 1.0, several, arm=1),
        "units_on_paired_required": lambda: size(2.0, units, units=8),
        "cycles_on_paired_required": lambda: size(2.0, units, cycles=8),
        "units_and_cycles_on_paired": lambda: size(2.0, units, units=8, cycles=8),
        "cycles_on_shared_required": lambda: size(2.0, blocks, cycles=8),
        "cycles_on_paired_mde": lambda: mde(20, units, cycles=8),
        "cycles_zero_on_paired_mde": lambda: mde(20, units, cycles=0),
        "units_on_window_required": lambda: size(1.0, two_arm, units=8),
        "cycles_on_window_mde": lambda: mde(10, two_arm, cycles=8),
        "cycles_on_several_required": lambda: size(1.0, several, cycles=8, arm="B"),
        "units_on_power": lambda: power(20, 2.0, units, units=8),
        "target_on_power": lambda: power(20, 2.0, units, target_power=0.9),
        "delta_on_mde": lambda: mde(20, 2.0, units),
        "missing_baseline": lambda: power(20, 2.0),
        "plan_and_metrics_swapped": lambda: power(20, 2.0, units, [ORDERS], metrics=PLAN),
        "metrics_positional": lambda: power(20, 2.0, units, PLAN, [ORDERS]),
        "mapping_delta_on_paired": lambda: size({"treatment": 2.0}, units),
        "mapping_delta_on_shared": lambda: size({"treatment": 2.0}, blocks, PLAN),
        "mapping_delta_on_two_arm_window": lambda: size({"treatment": 1.0}, two_arm),
        "bad_target_before_bad_n": lambda: mde(1, units, target_power=2.0),
        "bad_delta_before_bad_n": lambda: power(1, float("nan"), units),
        "bad_n_before_bad_plan": lambda: power(1, 2.0, units, {"primary": ["orders"]}),
        "bad_plan_before_bad_arm": lambda: power(20, 2.0, units, {"primary": []}, arm="B"),
        "bad_window_delta_before_bad_n": lambda: power(0, float("nan"), two_arm),
        "bad_window_n_before_bad_arm": lambda: power(0, 1.0, several, arm="D"),
        "bad_window_target_before_bad_arm": lambda: mde(12, several, target_power=2.0, arm="D"),
    }
    return out | {"calls": verdicts(cases)}


# --------------------------------------------------------------------------------------
# Results kept and read back: JSON, pickle and copies of baselines, results and refusals
# --------------------------------------------------------------------------------------


def edited(saved: Any, **changes: Any) -> Any:
    """A saved result validated again after fields of its dumped form were edited."""
    return type(saved).model_validate(saved.model_dump() | changes)


def round_trips(live: Any) -> dict[str, Any]:
    """Whether an object survives JSON, pickle and deep copy unchanged."""
    model = type(live)
    return {
        "json": attempt(lambda: model.model_validate_json(live.model_dump_json()) == live),
        "json_text_stable": attempt(
            lambda: (
                model.model_validate_json(live.model_dump_json()).model_dump_json()
                == live.model_dump_json()
            )
        ),
        "python_dump": attempt(lambda: model.model_validate(live.model_dump()) == live),
        "pickle": attempt(lambda: pickle.loads(pickle.dumps(live)) == live),
        "deepcopy": attempt(lambda: copy.deepcopy(live) == live),
    }


def refusal_round_trips(thunk: Callable[[], Any]) -> Any:
    """A refusal's class, code and context after pickle and after deep copy."""
    try:
        thunk()
    except Exception as error:
        caught = error
    else:
        return "accepted"
    return {
        "raised": raised(caught),
        "pickled": attempt(lambda: raised(pickle.loads(pickle.dumps(caught)))),
        "copied": attempt(lambda: raised(copy.deepcopy(caught))),
    }


@call("state.saved_plans", "Baselines and closed-form results saved as JSON, read back and reused")
def _() -> Any:
    experiment, reader = _unequal_order_pilot()
    with reader:
        pilot = planning_baseline(experiment, reader, "orders")
    saved_pilot = pilot.model_dump_json()
    reloaded = SwitchbackBaseline.model_validate_json(saved_pilot)
    sized = switchback_minimum_detectable_effect(12, reloaded, PLAN)
    saved_result = sized.model_dump_json()
    kept = SwitchbackPowerResult.model_validate_json(saved_result)
    again = switchback_achieved_power(kept.n, kept.mde_abs, kept.baseline, PLAN)
    needed = switchback_required_blocks_or_units(kept.mde_abs, kept.baseline, PLAN)
    window_result = switchback_minimum_detectable_effect(
        10, window_baseline(mean_control=20.0), PLAN
    )
    several_result = switchback_achieved_power(12, 1.0, several_baseline(), PLAN, arm="B")
    unavailable = switchback_required_blocks_or_units(0.0, with_control(), PLAN)
    return {
        "sequence": {
            "1_pilot_json": saved_pilot,
            "2_reloaded_equals_pilot": reloaded == pilot,
            "3_result_json": saved_result,
            "4_result_reloaded_equals": kept == sized,
            "5_power_at_saved_effect": answers(again),
            "6_size_at_saved_effect": answers(needed),
            "7_size_not_above_saved_n": needed.n is not None and needed.n <= kept.n,
        },
        "round_trips": {
            "paired_baseline": round_trips(with_control()),
            "shared_baseline": round_trips(paired_baseline(shared=True)),
            "pilot_baseline": round_trips(pilot),
            "paired_result": round_trips(sized),
            "unavailable_result": round_trips(unavailable),
            "window_baseline": round_trips(window_baseline()),
            "several_arm_baseline": round_trips(several_baseline()),
            "history_baseline": round_trips(history_baseline()),
            "window_result": round_trips(window_result),
            "several_arm_result": round_trips(several_result),
        },
        "json_keys": {
            "baseline_without_control_level": sorted(
                json.loads(paired_baseline().model_dump_json())
            ),
            "result": sorted(json.loads(saved_result)),
            "unavailable_result_nulls": sorted(
                key
                for key, value in json.loads(unavailable.model_dump_json()).items()
                if value is None
            ),
            "window_result": sorted(json.loads(window_result.model_dump_json())),
            "several_arm_result": sorted(json.loads(several_result.model_dump_json())),
        },
        "refusals": {
            "argument": refusal_round_trips(
                lambda: switchback_achieved_power(1, 2.0, with_control())
            ),
            "declaration": refusal_round_trips(lambda: paired_baseline(aggregation="any")),
            "plan": refusal_round_trips(
                lambda: switchback_achieved_power(20, 2.0, with_control(), {"primary": "orders"})
            ),
            "schedule_bounds": refusal_round_trips(
                lambda: switchback_schedule_refusal_probability(
                    fixed_count(6, {"B": 1, "C": 1, "D": 1, "E": 1}, "unit_cycle"), 12
                )
            ),
            "window_history": refusal_round_trips(lambda: history_baseline(SEVERAL_COIN)),
            "unit_cycle_input": refusal_round_trips(
                lambda: unit_cycle_power_lower_bound(
                    envelope(), rule(envelope()), n=0, effect_delta=1.0
                )
            ),
        },
    }


@call("refuse.edited_results", "Saved closed-form results edited before reading: each invariant")
def _() -> Any:
    sized = switchback_minimum_detectable_effect(12, with_control(), PLAN)
    powered = switchback_achieved_power(20, 2.0, with_control(), PLAN)
    windowed = switchback_minimum_detectable_effect(10, window_baseline(mean_control=20.0), PLAN)
    cases: Thunks = {
        "unchanged": lambda: edited(sized),
        "n_without_df": lambda: edited(sized, df=None, df_unavailable_reason="not_requested"),
        "df_not_n_minus_1": lambda: edited(sized, df=12),
        "n_below_two": lambda: edited(sized, n=1, df=0),
        "mde_differs_from_delta": lambda: edited(sized, mde_abs=1.0),
        "relative_mde_differs": lambda: edited(sized, mde_relative=0.5),
        "relative_mde_without_mde": lambda: edited(
            powered, mde_relative=0.1, mde_relative_unavailable_reason=None
        ),
        "relative_mde_without_control_level": lambda: edited(
            switchback_minimum_detectable_effect(12, paired_baseline(), PLAN),
            mde_relative=0.1,
            mde_relative_unavailable_reason=None,
        ),
        "power_with_a_reason": lambda: edited(sized, power_unavailable_reason="unattained"),
        "power_missing_without_reason": lambda: edited(sized, power=None),
        "n_missing_without_reason": lambda: edited(sized, n=None, df=None),
        "admission_with_a_reason": lambda: edited(
            sized, admission_probability_unavailable_reason="numerical_resolution"
        ),
        "delta_missing_without_reason": lambda: edited(powered, delta=None),
        "se_missing_without_reason": lambda: edited(powered, standard_error=None),
        "relative_bounds_with_a_reason": lambda: edited(
            sized, relative_bounds_probability_unavailable_reason="not_requested"
        ),
        "mde_with_a_reason": lambda: edited(sized, mde_unavailable_reason="unattained"),
        "unknown_reason": lambda: edited(powered, mde_unavailable_reason="because"),
        "power_above_one": lambda: edited(powered, power=1.5),
        "negative_se": lambda: edited(powered, standard_error=-1.0),
        "search_fields_on_a_moment_result": lambda: edited(
            powered, status="attained", size_axis="cycles", df=3
        ),
        "unknown_field": lambda: edited(powered, note="edited"),
        "baseline_edited": lambda: edited(
            powered, baseline=powered.baseline.model_dump() | {"sd_a": -1.0}
        ),
        "window_unchanged": lambda: edited(windowed),
        "window_power_with_a_reason": lambda: edited(
            windowed, power_unavailable_reason="unattained"
        ),
        "window_n_missing_without_reason": lambda: edited(windowed, n=None),
        "window_df_missing_without_reason": lambda: edited(windowed, df=None),
        "window_relative_mde_with_a_reason": lambda: edited(
            windowed, mde_relative_unavailable_reason="not_requested"
        ),
        "window_relative_bounds_missing": lambda: edited(
            windowed, relative_bounds_probability=None
        ),
        "window_n_zero": lambda: edited(windowed, n=0),
        "window_arm_not_text": lambda: edited(windowed, arm=3),
    }
    return verdicts(cases)


# --------------------------------------------------------------------------------------
# Unit-cycle planners: refusals, replayed certificates and saved results read back
# --------------------------------------------------------------------------------------


@call(
    "refuse.unit_cycle_declarations",
    "Laws, envelopes, provenance and rules that cannot be declared",
)
def _() -> Any:
    one = (cycle(),)
    cases: Thunks = {
        "law_shared_schedule": lambda: joint_law(assignment=shared_order(0.5)),
        "law_fixed_count": lambda: joint_law(assignment=fixed_count(5, 4, "unit_cycle")),
        "law_coin_per_window": lambda: joint_law(assignment=COIN),
        "law_assignment_mapping": lambda: joint_law(
            assignment={
                "sequence": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
                "window": {"washout_steps": 0, "observation_steps": 1},
            }
        ),
        "law_same_groups": lambda: joint_law(treatment_group="control"),
        "law_no_types": lambda: joint_law(types=()),
        "law_unequal_cycle_counts": lambda: joint_law(
            types=(
                UnitCycleTypeLaw(weight=1.0, cycles=one),
                UnitCycleTypeLaw(weight=1.0, cycles=one * 2),
            )
        ),
        "law_reuse_above_one": lambda: joint_law(reuse_probability=1.5),
        "law_reuse_negative": lambda: joint_law(reuse_probability=-0.1),
        "law_unknown_response": lambda: joint_law(response_meaning="mean"),
        "law_unknown_innovation": lambda: joint_law(innovation={"kind": "student_t"}),
        "law_innovation_mapping": lambda: joint_law(
            innovation={"kind": "centered_gamma", "shape": 2}
        ),
        "law_empty_metric": lambda: joint_law(metric=""),
        "type_zero_weight": lambda: UnitCycleTypeLaw(weight=0.0, cycles=one),
        "type_negative_weight": lambda: UnitCycleTypeLaw(weight=-1.0, cycles=one),
        "type_infinite_weight": lambda: UnitCycleTypeLaw(weight=float("inf"), cycles=one),
        "type_no_cycles": lambda: UnitCycleTypeLaw(weight=1.0, cycles=()),
        "cycle_zero_innovations": lambda: cycle(counts=(0, 1)),
        "cycle_float_innovations": lambda: cycle(counts=(1.0, 1)),
        "cycle_mean_not_finite": lambda: cycle(float("inf")),
        "cycle_load_not_finite": lambda: cycle(loads=(float("nan"), 1.0)),
        "lognormal_zero_shape": lambda: CenteredLognormalInnovation(shape=0.0),
        "gamma_negative_shape": lambda: CenteredGammaInnovation(shape=-1.0),
        "gamma_infinite_shape": lambda: CenteredGammaInnovation(shape=float("inf")),
        "normal_with_shape": lambda: NormalInnovation(shape=1.0),
        "provenance_empty": lambda: ProspectiveAssumptionProvenance(
            assumption_id="", assumption_version="1", justification="j", declaration_id="d"
        ),
        "provenance_blank": lambda: ProspectiveAssumptionProvenance(
            assumption_id="a", assumption_version="1", justification="   ", declaration_id="d"
        ),
        "provenance_missing": lambda: ProspectiveAssumptionProvenance(assumption_id="a"),
        "envelope_shared_schedule": lambda: envelope(assignment=shared_order(0.5)),
        "envelope_fixed_count": lambda: envelope(assignment=fixed_count(5, 4, "unit_cycle")),
        "envelope_same_groups": lambda: envelope(treatment_group="control"),
        "envelope_conversion": lambda: envelope(aggregation="any"),
        "envelope_negative_variance": lambda: envelope(residual_variance_upper=-1.0),
        "envelope_infinite_variance": lambda: envelope(residual_variance_upper=float("inf")),
        "envelope_zero_cycles": lambda: envelope(cycles_per_unit=0),
        "envelope_float_cycles": lambda: envelope(cycles_per_unit=2.0),
        "envelope_unknown_response": lambda: envelope(response_meaning="mean"),
        "envelope_other_estimand": lambda: envelope(estimand="retained_window_total_difference"),
        "envelope_other_kind": lambda: envelope(kind="unit_t_approximation"),
        "envelope_provenance_mapping_blank": lambda: envelope(
            provenance={
                "assumption_id": " ",
                "assumption_version": "1",
                "justification": "j",
                "declaration_id": "d",
            }
        ),
        "rule_metric_differs_from_envelope": lambda: rule(envelope(), metric="other"),
        "rule_envelope_with_forecast": lambda: rule(envelope(), forecast_column="forecast"),
        "rule_alpha_zero": lambda: rule(envelope(), alpha=0.0),
        "rule_alpha_one": lambda: rule(envelope(), alpha=1.0),
        "rule_one_sided_alpha_half_no_envelope": lambda: rule(
            None, alternative="greater", alpha=0.5
        ),
        "rule_one_sided_alpha_half_envelope": lambda: rule(
            envelope(), alternative="greater", alpha=0.5
        ),
        "rule_unknown_alternative": lambda: rule(envelope(), alternative="both"),
        "rule_unknown_role": lambda: rule(envelope(), role="decision"),
        "rule_null_not_finite": lambda: rule(envelope(), null_abs=float("inf")),
        "rule_unknown_direction": lambda: rule(envelope(), preferred_direction="up"),
    }
    return verdicts(cases)


def _bound_cases() -> Thunks:
    declared = envelope()
    procedure = rule(declared)
    bound_ = unit_cycle_power_lower_bound

    def run(reference: Any = declared, procedure_: Any = procedure, **options: Any) -> Any:
        return bound_(reference, procedure_, **({"n": 30, "effect_delta": 3.0} | options))

    return {
        "n_zero": lambda: run(n=0),
        "n_negative": lambda: run(n=-3),
        "n_true": lambda: run(n=True),
        "n_float": lambda: run(n=30.0),
        "n_text": lambda: run(n="30"),
        "n_none": lambda: run(n=None),
        "effect_nan": lambda: run(effect_delta=float("nan")),
        "effect_infinite": lambda: run(effect_delta=float("-inf")),
        "effect_none": lambda: run(effect_delta=None),
        "effect_text": lambda: run(effect_delta="large"),
        "effect_true": lambda: run(effect_delta=True),
        "effect_beyond_float": lambda: run(effect_delta=10**400),
        "effect_list": lambda: run(effect_delta=[3.0]),
        "envelope_is_a_law": lambda: run(joint_law()),
        "envelope_is_a_mapping": lambda: run(declared.model_dump()),
        "envelope_is_none": lambda: run(None),
        "envelope_copy_negative_variance": lambda: run(
            declared.model_copy(update={"residual_variance_upper": -1.0})
        ),
        "envelope_copy_same_groups": lambda: run(
            declared.model_copy(update={"treatment_group": "control"})
        ),
        "envelope_copy_shared_schedule": lambda: run(
            declared.model_copy(update={"assignment": shared_order(0.5)})
        ),
        "rule_is_a_plan": lambda: run(procedure_=PLAN),
        "rule_is_a_mapping": lambda: run(procedure_=procedure.model_dump()),
        "rule_is_none": lambda: run(procedure_=None),
        "rule_copy_alpha_two": lambda: run(procedure_=procedure.model_copy(update={"alpha": 2.0})),
        "rule_copy_one_sided_alpha_half": lambda: run(
            procedure_=rule(None).model_copy(update={"alternative": "less", "alpha": 0.5})
        ),
        "rule_for_another_metric": lambda: run(
            procedure_=rule(envelope(metric="other"), metric="other")
        ),
        "rule_without_reference": lambda: run(procedure_=rule(None)),
        "rule_with_unit_t_reference": lambda: run(
            procedure_=rule({"kind": "unit_t_approximation"})
        ),
        "rule_envelope_other_variance": lambda: run(
            procedure_=rule(envelope(residual_variance_upper=2.0))
        ),
        "rule_envelope_other_cycles_and_order": lambda: run(
            procedure_=rule(envelope(p_ct=0.8, cycles_per_unit=3))
        ),
        "rule_envelope_other_provenance": lambda: run(
            procedure_=rule(
                envelope(provenance=PROVENANCE.model_copy(update={"assumption_version": "2"}))
            )
        ),
        "alpha_below_refusal_bound": lambda: run(
            envelope(p_ct=0.99), rule(envelope(p_ct=0.99), alpha=1e-7), n=3
        ),
        "effective_alpha_underflows": lambda: run(
            envelope(p_ct=0.99), rule(envelope(p_ct=0.99), alpha=4.465580625000017e-07), n=3
        ),
        "cutoff_overflows": lambda: run(
            envelope(residual_variance_upper=sys.float_info.max),
            rule(envelope(residual_variance_upper=sys.float_info.max), alpha=1e-300),
            n=1,
        ),
        "missing_n": lambda: bound_(declared, procedure, effect_delta=3.0),
        "positional_n": lambda: bound_(declared, procedure, 30, 3.0),
    }


def _simulation_cases() -> Thunks:
    law = joint_law()
    procedure = law_rule(law)
    settings = {"n": 12, "effect_delta": 2.0, "repetitions": 20, "seed": 11, "mc_error": 0.05}

    def run(law_: Any = law, procedure_: Any = procedure, **options: Any) -> Any:
        return unit_cycle_model_power(law_, procedure_, **(settings | options))

    def grid(effect_grid: Any, **options: Any) -> Any:
        fixed = {k: v for k, v in settings.items() if k != "effect_delta"}
        return unit_cycle_model_mde(
            law, procedure, effect_grid=effect_grid, **({"target_power": 0.5} | fixed | options)
        )

    def sizes(**options: Any) -> Any:
        fixed = {k: v for k, v in settings.items() if k != "n"}
        return unit_cycle_model_required_units(
            law, procedure, **({"target_power": 0.5, "max_n": 3} | fixed | options)
        )

    return {
        "law_is_an_envelope": lambda: run(envelope()),
        "law_is_a_mapping": lambda: run(law.model_dump()),
        "law_is_none": lambda: run(None),
        "law_copy_negative_reuse": lambda: run(law.model_copy(update={"reuse_probability": -1.0})),
        "law_copy_no_types": lambda: run(law.model_copy(update={"types": ()})),
        "law_copy_same_groups": lambda: run(law.model_copy(update={"treatment_group": "control"})),
        "rule_is_none": lambda: run(procedure_=None),
        "rule_of_a_declared_envelope": lambda: run(procedure_=rule(envelope())),
        "rule_of_another_law": lambda: run(procedure_=law_rule(joint_law(p_ct=0.8))),
        "rule_without_reference": lambda: run(procedure_=rule(None)),
        "law_without_finite_envelope": lambda: run(
            joint_law(
                types=(
                    UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1e200, -1e200),)),
                    UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1e200, 1e200),)),
                )
            )
        ),
        "n_zero": lambda: run(n=0),
        "n_float": lambda: run(n=12.0),
        "effect_nan": lambda: run(effect_delta=float("nan")),
        "effect_true": lambda: run(effect_delta=True),
        "repetitions_zero": lambda: run(repetitions=0),
        "repetitions_float": lambda: run(repetitions=20.0),
        "repetitions_true": lambda: run(repetitions=True),
        "seed_negative": lambda: run(seed=-1),
        "seed_float": lambda: run(seed=1.5),
        "seed_none": lambda: run(seed=None),
        "mc_error_zero": lambda: run(mc_error=0.0),
        "mc_error_one": lambda: run(mc_error=1.0),
        "mc_error_nan": lambda: run(mc_error=float("nan")),
        "mc_error_true": lambda: run(mc_error=True),
        "mc_error_text": lambda: run(mc_error="0.05"),
        "batch_size_zero": lambda: run(batch_size=0),
        "batch_size_float": lambda: run(batch_size=64.0),
        "simultaneous_as_number": lambda: run(simultaneous_effects=1),
        "simultaneous_as_text": lambda: run(simultaneous_effects="yes"),
        "simultaneous_as_none": lambda: run(simultaneous_effects=None),
        "missing_seed": lambda: unit_cycle_model_power(
            law, procedure, n=12, effect_delta=2.0, repetitions=20, mc_error=0.05
        ),
        "grid_empty": lambda: grid(()),
        "grid_duplicates": lambda: grid((1.0, 1.0, 2.0)),
        "grid_duplicates_after_rounding": lambda: grid((2**53, 2**53 + 1)),
        "grid_decreasing": lambda: grid((2.0, 1.0)),
        "grid_below_null": lambda: grid((-1.0, 1.0)),
        "grid_wrong_side_for_less": lambda: unit_cycle_model_mde(
            law,
            law_rule(law, alternative="less"),
            n=12,
            effect_grid=(1.0, 2.0),
            target_power=0.5,
            repetitions=20,
            seed=11,
            mc_error=0.05,
        ),
        "grid_with_nan": lambda: grid((1.0, float("nan"))),
        "grid_with_infinity": lambda: grid((1.0, float("inf"))),
        "grid_with_text": lambda: grid((1.0, "two")),
        "grid_with_true": lambda: grid((True, 2.0)),
        "grid_is_a_number": lambda: grid(2.0),
        "grid_is_none": lambda: grid(None),
        "grid_is_text": lambda: grid("12"),
        "grid_target_zero": lambda: grid((1.0, 2.0), target_power=0.0),
        "grid_target_one": lambda: grid((1.0, 2.0), target_power=1.0),
        "grid_target_true": lambda: grid((1.0, 2.0), target_power=True),
        "grid_n_zero": lambda: grid((1.0, 2.0), n=0),
        "sizes_max_n_zero": lambda: sizes(max_n=0),
        "sizes_max_n_float": lambda: sizes(max_n=3.0),
        "sizes_target_nan": lambda: sizes(target_power=float("nan")),
        "sizes_effect_infinite": lambda: sizes(effect_delta=float("inf")),
        "sizes_repetitions_zero": lambda: sizes(repetitions=0),
        "sizes_with_n": lambda: sizes(n=12),
    }


@call("refuse.unit_cycle_arguments", "Unit-cycle planner arguments refused, by argument")
def _() -> Any:
    return {
        "lower_bound": verdicts(_bound_cases()),
        "model": verdicts(_simulation_cases()),
        "moments_of_an_envelope": verdict(lambda: unit_cycle_law_moments(envelope())),
        "moments_of_a_copy": verdict(
            lambda: unit_cycle_law_moments(joint_law().model_copy(update={"metric": ""}))
        ),
        "envelope_of_a_mapping": verdict(
            lambda: unit_cycle_variance_envelope(joint_law().model_dump())
        ),
    }


@call(
    "state.unit_cycle_replay", "A certified effect and size, their certificates replayed and saved"
)
def _() -> Any:
    law = joint_law()
    procedure = law_rule(law)
    searched = unit_cycle_model_mde(
        law,
        procedure,
        n=12,
        effect_grid=(0.0, 0.5, 1.0, 2.0, 4.0),
        target_power=0.5,
        repetitions=120,
        seed=11,
        mc_error=0.05,
    )
    certificate = searched.power_at_feasible
    replayed = unit_cycle_model_power(
        searched.law,
        searched.procedure,
        n=searched.n,
        effect_delta=searched.feasible_effect,
        repetitions=searched.attempted,
        seed=searched.seed,
        mc_error=searched.mc_error_per_effect,
    )
    kept = UnitCycleModelMdeResult.model_validate_json(searched.model_dump_json())
    sized = unit_cycle_model_required_units(
        kept.law,
        kept.procedure,
        effect_delta=kept.feasible_effect,
        target_power=0.5,
        max_n=14,
        repetitions=60,
        seed=kept.seed,
        mc_error=0.05,
    )
    size_replayed = unit_cycle_model_power(
        sized.law,
        sized.procedure,
        n=sized.feasible_n,
        effect_delta=sized.effect_delta,
        repetitions=sized.repetitions,
        seed=sized.seed,
        mc_error=sized.mc_error_per_n,
    )
    bound_ = unit_cycle_power_lower_bound(
        unit_cycle_variance_envelope(kept.law), kept.procedure, n=sized.feasible_n, effect_delta=4.0
    )
    moments = unit_cycle_law_moments(law)
    return {
        "sequence": {
            "1_feasible_effect": searched.feasible_effect,
            "2_replay_equals_certificate": replayed == certificate,
            "2_replay_power": (replayed.power, replayed.lower_bound, replayed.upper_bound),
            "3_reloaded_equals_search": kept == searched,
            "4_feasible_n_at_that_effect": (
                sized.plausible_n,
                sized.feasible_n,
                sized.search_status,
            ),
            "5_size_replay_equals_certificate": size_replayed == sized.power_at_feasible,
            "5_size_replay_power": (size_replayed.power, size_replayed.lower_bound),
            "6_lower_bound_at_that_size": (bound_.lower_bound, bound_.reason),
            "7_replay_with_other_seed_equals": attempt(
                lambda: (
                    unit_cycle_model_power(
                        searched.law,
                        searched.procedure,
                        n=searched.n,
                        effect_delta=searched.feasible_effect,
                        repetitions=searched.attempted,
                        seed=searched.seed + 1,
                        mc_error=searched.mc_error_per_effect,
                    )
                    == certificate
                )
            ),
        },
        "round_trips": {
            "law": round_trips(law),
            "envelope": round_trips(envelope()),
            "rule": round_trips(procedure),
            "moments": round_trips(moments),
            "lower_bound": round_trips(bound_),
            "model_power": round_trips(replayed),
            "model_mde": round_trips(searched),
            "required_units": round_trips(sized),
        },
        "saved_protocol": {
            "defaults_omitted_keep_rng": sorted(
                key
                for key in json.loads(replayed.model_dump_json(exclude_defaults=True))
                if key in ("rng", "sampler", "numpy_version", "mc_method", "power_kind")
            ),
            "rng_recorded": (replayed.rng, replayed.sampler, searched.rng, sized.sampler),
            "without_rng_and_sampler": attempt(
                lambda: (lambda loaded: (loaded.rng, loaded.sampler))(
                    UnitCycleModelPowerResult.model_validate(
                        {
                            k: v
                            for k, v in replayed.model_dump().items()
                            if k not in ("rng", "sampler")
                        }
                    )
                )
            ),
            "without_sampler_only": verdict(
                lambda: UnitCycleModelPowerResult.model_validate(
                    {k: v for k, v in replayed.model_dump().items() if k != "sampler"}
                )
            ),
            "v1_search_with_v2_certificate": verdict(
                lambda: UnitCycleModelMdeResult.model_validate(
                    {k: v for k, v in searched.model_dump().items() if k not in ("rng", "sampler")}
                )
            ),
        },
        "refusals": {
            "argument": refusal_round_trips(
                lambda: unit_cycle_model_power(
                    law, procedure, n=0, effect_delta=2.0, repetitions=20, seed=1, mc_error=0.05
                )
            ),
            "edited_result": refusal_round_trips(lambda: edited(replayed, power=0.25)),
            "budget": refusal_round_trips(
                lambda: unit_cycle_power_lower_bound(
                    envelope(p_ct=0.99),
                    rule(envelope(p_ct=0.99), alpha=1e-7),
                    n=3,
                    effect_delta=1.0,
                )
            ),
            "declaration": refusal_round_trips(lambda: envelope(assignment=shared_order(0.5))),
        },
    }


def _edited_power_cases(saved: Any, failed: Any) -> Thunks:
    """Edits of a saved ``UnitCycleModelPowerResult``, one per invariant it checks on reading."""
    one = [{"reason": "x", "count": 1}]
    return {
        "unchanged": lambda: edited(saved),
        "unchanged_with_failures": lambda: edited(failed),
        "v1_rng_with_v2_sampler": lambda: edited(
            saved, rng="numpy.PCG64/SeedSequence(seed,replicate)/unit-prefix-v1"
        ),
        "refused_failures_exceed_failures": lambda: edited(saved, failed_refused=1),
        "rejected_exceeds_evaluated": lambda: edited(saved, failed=1, failures=one),
        "failure_not_categorised": lambda: edited(
            saved,
            failed=1,
            failures=one,
            rejected=0,
            possible_rejected=0,
            power=0.0,
            lower_bound=0.0,
            upper_bound=saved.cdf_radius,
        ),
        "rejected_exceeds_possible": lambda: edited(saved, possible_rejected=saved.rejected - 1),
        "possible_without_unresolved": lambda: edited(
            saved, rejected=saved.rejected - 1, power=(saved.rejected - 1) / saved.attempted
        ),
        "band_count_differs": lambda: edited(saved, cdf_bands=4),
        "allocation_exceeds_budget": lambda: edited(saved, cdf_error_each=0.03),
        "allocation_differs": lambda: edited(saved, cdf_error_each=0.02),
        "radius_differs": lambda: edited(saved, cdf_radius=saved.cdf_radius / 2),
        "lower_bound_differs": lambda: edited(saved, lower_bound=saved.lower_bound / 2),
        "bounds_swapped": lambda: edited(
            saved, lower_bound=saved.upper_bound, upper_bound=saved.lower_bound
        ),
        "mc_error_differs": lambda: edited(saved, mc_error=0.1),
        "method_differs": lambda: edited(saved, mc_method="simultaneous_dkw_massart"),
        "refused_failure_without_refusal": lambda: edited(
            saved, failed=1, failed_refused=1, failures=one, numerical_status="incomplete"
        ),
        "failure_reasons_incomplete": lambda: edited(saved, failures=one),
        "failure_reason_repeated": lambda: edited(
            failed,
            failures=[{"reason": "gamma_sample_resolution", "count": failed.failed - 1}]
            + [{"reason": "gamma_sample_resolution", "count": 1}],
        ),
        "power_missing_without_failures": lambda: edited(
            saved, power=None, power_unavailable_reason="numerical_failures"
        ),
        "power_present_with_failures": lambda: edited(
            failed, power=0.0, power_unavailable_reason=None
        ),
        "reason_with_power": lambda: edited(saved, power_unavailable_reason="numerical_failures"),
        "status_incomplete_without_failures": lambda: edited(saved, numerical_status="incomplete"),
        "status_ok_with_failures": lambda: edited(failed, numerical_status="ok"),
        "power_differs_from_counts": lambda: edited(saved, power=0.25),
        "attempted_differs": lambda: edited(saved, attempted=saved.attempted + 1),
        "admitted_exceeds_attempted": lambda: edited(saved, admitted=saved.attempted + 1),
        "seed_negative": lambda: edited(saved, seed=-1),
        "effect_not_finite": lambda: edited(saved, effect_delta=float("inf")),
        "rule_edited": lambda: edited(
            saved, procedure=saved.procedure.model_dump() | {"alpha": 0.01}
        ),
        "law_edited": lambda: edited(
            saved, law=saved.law.model_dump() | {"reuse_probability": 2.0}
        ),
        "unknown_field": lambda: edited(saved, note="edited"),
    }


def _edited_search_cases(found: Any, empty: Any, other: Any) -> Thunks:
    """Edits of a saved ``UnitCycleModelMdeResult``; ``other`` is a certificate of another budget."""
    one = [{"reason": "x", "count": 1}]
    certificate = found.power_at_feasible.model_dump()
    return {
        "unchanged": lambda: edited(found),
        "unchanged_exhausted": lambda: edited(empty),
        "v1_rng_with_v2_sampler": lambda: edited(
            found, rng="numpy.PCG64/SeedSequence(seed,replicate)/unit-prefix-v1"
        ),
        "diagnostic_effect_differs": lambda: edited(found, diagnostic_effect=1.0),
        "grid_repeats": lambda: edited(empty, effect_grid=(0.0, 0.25, 0.25)),
        "grid_not_finite": lambda: edited(empty, effect_grid=(0.0, 0.25, float("inf"))),
        "grid_decreasing": lambda: edited(empty, effect_grid=(0.0, 0.5, 0.25)),
        "grid_below_null": lambda: edited(empty, effect_grid=(-1.0, 0.25, 0.5)),
        "grid_empty": lambda: edited(empty, effect_grid=()),
        "per_effect_budget_exceeds": lambda: edited(empty, mc_error=0.01),
        "allocation_differs": lambda: edited(empty, cdf_error_each=empty.cdf_error_each / 2),
        "radius_differs": lambda: edited(empty, cdf_radius=empty.cdf_radius / 2),
        "band_count_differs": lambda: edited(empty, cdf_bands=4),
        "failure_not_categorised": lambda: edited(empty, failed=1, failures=one),
        "plausible_missing_without_reason": lambda: edited(found, plausible_effect=None),
        "feasible_with_a_reason": lambda: edited(
            found, feasible_unavailable_reason="grid_exhausted"
        ),
        "plausible_off_grid": lambda: edited(found, plausible_effect=0.123),
        "feasible_off_grid": lambda: edited(found, feasible_effect=0.123),
        "plausible_beyond_feasible": lambda: edited(found, plausible_effect=found.effect_grid[-1]),
        "feasible_without_plausible": lambda: edited(
            found, plausible_effect=None, plausible_unavailable_reason="grid_exhausted"
        ),
        "feasible_without_certificate": lambda: edited(found, power_at_feasible=None),
        "certificate_without_feasible": lambda: edited(
            empty, power_at_feasible=found.power_at_feasible.model_dump()
        ),
        "certificate_other_seed": lambda: edited(
            found, power_at_feasible=certificate | {"seed": found.seed + 1}
        ),
        "certificate_other_n_and_numpy": lambda: edited(
            found, power_at_feasible=certificate | {"n": found.n + 1, "numpy_version": "0"}
        ),
        "certificate_other_effect": lambda: edited(found, feasible_effect=found.effect_grid[-1]),
        "target_above_certificate": lambda: edited(found, target_power=0.999),
        "certificate_other_budget": lambda: edited(found, power_at_feasible=other.model_dump()),
        "status_exhausted_with_feasible": lambda: edited(found, search_status="grid_exhausted"),
        "status_certified_without_feasible": lambda: edited(
            empty, search_status="certified_grid_effect"
        ),
        "admitted_exceeds_attempted": lambda: edited(empty, admitted=empty.attempted + 1),
        "refused_failure_without_refusal": lambda: edited(
            empty, failed=1, failed_refused=1, failures=one
        ),
        "failure_reasons_incomplete": lambda: edited(empty, failures=one),
        "target_one": lambda: edited(empty, target_power=1.0),
        "unknown_method": lambda: edited(empty, mc_method="fixed_query_bernoulli_hoeffding"),
    }


def _edited_size_cases(found: Any, limit: Any, other: Any) -> Thunks:
    """Edits of a saved ``UnitCycleModelRequiredUnitsResult``, one per invariant."""
    one = [{"reason": "x", "count": 1}]
    certificate = found.power_at_feasible.model_dump()
    return {
        "unchanged": lambda: edited(found),
        "unchanged_at_limit": lambda: edited(limit),
        "v2_rng_with_v1_sampler": lambda: edited(found, sampler="finite_type_reuse_exact_micro_v1"),
        "allocation_differs": lambda: edited(limit, cdf_error_each=limit.cdf_error_each / 2),
        "radius_differs": lambda: edited(limit, cdf_radius=limit.cdf_radius / 2),
        "per_size_budget_exceeds": lambda: edited(limit, mc_error=0.01),
        "status_limit_with_feasible": lambda: edited(found, search_status="search_limit"),
        "status_bracketed_without_feasible": lambda: edited(limit, search_status="bracketed"),
        "status_ok_with_numerical_reason": lambda: edited(
            limit,
            unavailable_n=1,
            unavailable_reasons=[{"reason": "unit_cycle.numerical", "count": 1}],
            attempted_across_n=limit.attempted_across_n - limit.repetitions,
        ),
        "unavailable_exceeds_checked": lambda: edited(limit, unavailable_n=limit.checked_n + 1),
        "checked_differs_from_max": lambda: edited(limit, checked_n=limit.max_n - 1),
        "plausible_missing_without_reason": lambda: edited(found, plausible_n=None),
        "plausible_beyond_max": lambda: edited(found, plausible_n=found.max_n + 1),
        "feasible_beyond_max": lambda: edited(found, feasible_n=found.max_n + 1),
        "plausible_beyond_feasible": lambda: edited(found, plausible_n=found.feasible_n + 1),
        "feasible_without_plausible": lambda: edited(
            found, plausible_n=None, plausible_unavailable_reason="search_limit"
        ),
        "feasible_without_certificate": lambda: edited(found, power_at_feasible=None),
        "certificate_without_feasible": lambda: edited(limit, power_at_feasible=certificate),
        "certificate_other_n": lambda: edited(found, feasible_n=found.feasible_n + 1),
        "target_above_certificate": lambda: edited(found, target_power=0.999),
        "certificate_other_seed": lambda: edited(
            found, power_at_feasible=certificate | {"seed": found.seed + 1}
        ),
        "certificate_other_budget": lambda: edited(
            found, power_at_feasible=other.model_dump() | {"n": found.feasible_n}
        ),
        "unavailable_reasons_incomplete": lambda: edited(limit, unavailable_n=1),
        "attempts_differ": lambda: edited(limit, attempted_across_n=limit.attempted_across_n + 1),
        "refused_failures_exceed_failures": lambda: edited(limit, failed_refused_across_n=1),
        "refused_failure_without_refusal": lambda: edited(
            limit,
            failed_across_n=1,
            failed_refused_across_n=1,
            failures_across_n=one,
            search_status="numerical_incomplete",
        ),
        "failure_reasons_incomplete": lambda: edited(limit, failures_across_n=one),
        "failure_not_categorised": lambda: edited(
            limit, failed_across_n=1, failures_across_n=one, search_status="numerical_incomplete"
        ),
        "max_n_zero": lambda: edited(limit, max_n=0),
        "band_count_differs": lambda: edited(limit, cdf_bands=4),
    }


@call("refuse.edited_unit_cycle_results", "Saved unit-cycle results edited before reading")
def _() -> Any:
    law = joint_law()
    procedure = law_rule(law)
    settings = {"repetitions": 60, "seed": 11, "mc_error": 0.05}
    saved = unit_cycle_model_power(law, procedure, n=12, effect_delta=1.0, **settings)
    failing = joint_law(innovation=CenteredGammaInnovation(shape=1e-300))
    failed = unit_cycle_model_power(failing, law_rule(failing), n=8, effect_delta=2.0, **settings)
    grid = {"n": 12, "target_power": 0.5, **settings}
    found = unit_cycle_model_mde(law, procedure, effect_grid=(0.0, 0.5, 1.0, 2.0, 4.0), **grid)
    empty = unit_cycle_model_mde(law, procedure, effect_grid=(0.0, 0.25, 0.5), **grid)
    other = unit_cycle_model_power(
        law, procedure, n=12, effect_delta=found.feasible_effect, **(settings | {"mc_error": 0.2})
    )
    search = {"target_power": 0.5, "max_n": 8, **(settings | {"repetitions": 40})}
    sized = unit_cycle_model_required_units(law, procedure, effect_delta=4.0, **search)
    limit = unit_cycle_model_required_units(law, procedure, effect_delta=0.2, **search)
    other_size = unit_cycle_model_power(
        law, procedure, n=sized.feasible_n, effect_delta=4.0, **(settings | {"repetitions": 40})
    )
    moments = unit_cycle_law_moments(law)
    declared = envelope()
    bound_ = unit_cycle_power_lower_bound(declared, rule(declared), n=30, effect_delta=3.0)
    return {
        "facts": {
            "saved": (saved.rejected, saved.possible_rejected, saved.failed, saved.power),
            "failed": (failed.failed, failed.sampling_failed, failed.power),
            "found": (found.plausible_effect, found.feasible_effect),
            "sized": (sized.plausible_n, sized.feasible_n, limit.search_status),
        },
        "model_power": verdicts(_edited_power_cases(saved, failed)),
        "model_mde": verdicts(_edited_search_cases(found, empty, other)),
        "required_units": verdicts(_edited_size_cases(sized, limit, other_size)),
        "moments": verdicts(
            {
                "unchanged": lambda: edited(moments),
                "rho_missing_without_reason": lambda: edited(moments, sd_a=None),
                "reason_with_value": lambda: edited(
                    moments, sd_g_unavailable_reason="unrepresentable"
                ),
                "rho_above_one": lambda: edited(moments, rho=1.5, rho_unavailable_reason=None),
            }
        ),
        "lower_bound": verdicts(
            {
                "unchanged": lambda: edited(bound_),
                "bound_above_one": lambda: edited(bound_, lower_bound=1.5),
                "unknown_reason": lambda: edited(bound_, reason="because"),
                "n_zero": lambda: edited(bound_, n=0),
                "other_kind": lambda: edited(bound_, power_kind="model_mc_power"),
                "other_scope": lambda: edited(bound_, evaluation_scope="raw_panel"),
                "direct_construction": lambda: UnitCyclePowerLowerBoundResult(
                    envelope=declared,
                    procedure=rule(declared),
                    n=30,
                    effect_delta=3.0,
                    lower_bound=0.5,
                    cutoff=1.0,
                    effective_alpha=0.05,
                    refusal_probability_upper=0.0,
                ),
            }
        ),
    }


@call("surface.names", "The public names of the switchback planners and unit-cycle modules")
def _() -> Any:
    import increment.estimators as estimators
    import increment.power as power
    import increment.power.unit_cycle as unit_cycle
    import increment.semantics.unit_cycle as declarations

    return {
        "power": sorted(n for n in power.__all__ if "witchback" in n or "nit_cycle" in n.lower()),
        "power_unit_cycle": sorted(unit_cycle.__all__),
        "power_unit_cycle_documented": {
            name: callable(getattr(unit_cycle, name, None))
            for name in (
                "unit_cycle_model_power",
                "unit_cycle_model_mde",
                "unit_cycle_model_required_units",
            )
        },
        "semantics_unit_cycle": sorted(declarations.__all__),
        "estimators_alias": estimators.unit_cycle_power_lower_bound is unit_cycle_power_lower_bound,
        "result_types": [
            model.__name__
            for model in (
                SwitchbackPowerResult,
                SwitchbackWindowPowerResult,
                UnitCyclePowerLowerBoundResult,
                UnitCycleLawMoments,
                UnitCycleModelPowerResult,
                UnitCycleModelMdeResult,
                UnitCycleModelRequiredUnitsResult,
            )
        ],
        "result_fields": {
            model.__name__: sorted(model.model_fields)
            for model in (SwitchbackPowerResult, SwitchbackWindowPowerResult, SwitchbackBaseline)
        },
    }


# --------------------------------------------------------------------------------------
# Directed cases: one behaviour each, where the calls above were thin
# --------------------------------------------------------------------------------------


@call("directed.baseline_properties", "Law, grain and repr read off baselines and results")
def _() -> Any:
    units, blocks = paired_baseline(), paired_baseline(shared=True)
    two_arm, several = window_baseline(), several_baseline(metric_kind="total")
    shared_window = window_baseline(coin(0.5, "shared_block"))
    result = switchback_achieved_power(20, 2.0, units, PLAN)

    def facts(baseline: Any) -> Any:
        paired = ("randomization_law", "independence_grain", "planning_grain")
        names = (
            paired if isinstance(baseline, SwitchbackBaseline) else paired[2:] + ("treated_arms",)
        )
        return {name: attempt(lambda name=name: getattr(baseline, name)) for name in names}

    return {
        "independent": facts(units),
        "shared": facts(blocks),
        "copy_with_window_law": facts(units.model_copy(update={"assignment": COIN})),
        "window": facts(two_arm),
        "window_shared": facts(shared_window),
        "window_several": facts(several),
        "window_one_arm_mapping": facts(window_baseline(coin({"treatment": 0.4}))),
        "result_planning_grain": result.planning_grain,
        "result_shared_planning_grain": switchback_achieved_power(20, 2.0, blocks).planning_grain,
        "result_repr_is_str": repr(result) == str(result),
        "result_repr_names_the_class": repr(result).startswith("SwitchbackPowerResult("),
        "window_repr_metric_kind": {
            "two_arm": "metric_kind" in repr(two_arm),
            "several_with_kind": "metric_kind" in repr(several),
            "several_without_kind": "metric_kind" in repr(several_baseline()),
        },
    }


@call(
    "directed.unresolved_admission", "A shared plan of 2**30 blocks: admission cannot be enclosed"
)
def _() -> Any:
    blocks = with_control(shared=True)
    return {
        "power": attempt(lambda: switchback_achieved_power(2**30, 2.0, blocks, PLAN)),
        "mde": mde_at(blocks, 2**30, PLAN),
        "without_control_level": power_at(paired_baseline(shared=True), 2**30, 2.0, PLAN),
        "schedule_check_still_answers": refusal(shared_order(0.5), 2**30),
        "target_equal_to_admission": mde_at(blocks, 6, PLAN, target_power=0.96875),
        "target_just_below_admission": mde_at(blocks, 6, PLAN, target_power=0.9687499999999999),
        "target_just_above_admission": mde_at(blocks, 6, PLAN, target_power=0.9687500000000001),
    }


@call("directed.mde_corners", "Smallest effect at the corners of the variance curve and float line")
def _() -> Any:
    peaked = paired_baseline(delta_ref=0.0, sd_g=1.0, rho=-0.9)
    peak = 16 / 3.6
    out: dict[str, Any] = {}
    for n in (3, 5, 20):
        at_peak = switchback_achieved_power(n, peak, peaked, PLAN).power
        out[f"target_at_peak_power:{n}"] = {
            "peak_power": at_peak,
            "at": mde_at(peaked, n, PLAN, target_power=at_peak),
            "just_below": mde_at(peaked, n, PLAN, target_power=float(np.nextafter(at_peak, 0.0))),
            "just_above": mde_at(peaked, n, PLAN, target_power=float(np.nextafter(at_peak, 1.0))),
        }
    past = paired_baseline(delta_ref=10.0, sd_g=1.0, rho=1.0, effect_bounds=(8.0, 20.0))
    out["domain_past_zero_variance_two_units"] = mde_at(past, 2, PLAN)
    out["domain_past_zero_variance_three_units"] = mde_at(past, 3, PLAN)
    out["peak_beyond_float"] = mde_at(
        paired_baseline(delta_ref=0.0, sd_a=1e200, sd_g=1e-200, rho=-1e-10), 20, PLAN
    )
    out["peak_beyond_float_decrease"] = mde_at(
        paired_baseline(delta_ref=0.0, sd_a=1e200, sd_g=1e-200, rho=1e-10),
        20,
        PLAN,
        metrics=[directed("decrease")],
    )
    out["tiny_alpha_two_units"] = {
        side: {
            "power": power_at(
                with_control(),
                2,
                2.0,
                AnalysisPlan(primary=["orders"], alpha=1e-320, alternative=side),
            ),
            "power_three_units": power_at(
                with_control(),
                3,
                2.0,
                AnalysisPlan(primary=["orders"], alpha=1e-320, alternative=side),
            ),
            "mde": mde_at(
                with_control(), 2, AnalysisPlan(primary=["orders"], alpha=1e-320, alternative=side)
            ),
            "required": size_at(
                with_control(),
                2.0,
                AnalysisPlan(primary=["orders"], alpha=1e-320, alternative=side),
            ),
            "shared_required": size_at(
                with_control(shared=True),
                2.0,
                AnalysisPlan(primary=["orders"], alpha=1e-320, alternative=side),
            ),
        }
        for side in ("two-sided", "greater")
    }
    return out


@call("directed.standard_error_rounding", "A standard error exactly halfway between two floats")
def _() -> Any:
    # sd_a = 2(d*d - c*c) and an effect of 4cd give variance 4(c*c + d*d)**2 exactly; at four
    # units the standard error is the odd 54-bit integer c*c + d*d, a tie between two floats.
    c, d = 2**26 + 1, 2**26 + 2
    tie = c * c + d * d
    baseline = paired_baseline(delta_ref=0.0, sd_a=float(2 * (d * d - c * c)), sd_g=1.0, rho=0.0)
    return {
        "tie": tie,
        "inputs_exact": (
            float(2 * (d * d - c * c)) == 2 * (d * d - c * c),
            float(4 * c * d) == 4 * c * d,
        ),
        "at_tie": power_at(baseline, 4, float(4 * c * d), PLAN),
        "one_float_below": power_at(baseline, 4, float(np.nextafter(float(4 * c * d), 0.0)), PLAN),
        "one_float_above": power_at(
            baseline, 4, float(np.nextafter(float(4 * c * d), np.inf)), PLAN
        ),
        "subnormal_se": power_at(
            paired_baseline(delta_ref=0.0, sd_a=5e-324, sd_g=0.0, rho=0.0), 4, 1e-320, PLAN
        ),
        "se_overflows": power_at(
            paired_baseline(delta_ref=0.0, sd_a=1.0, sd_g=1e308, rho=0.0), 4, 1e308, PLAN
        ),
    }


@call(
    "directed.unit_cycle_corners", "Unit-cycle bounds where the rejection rule or report gives out"
)
def _() -> Any:
    skewed = envelope(p_ct=0.99)
    first = unit_cycle_power_lower_bound(skewed, rule(skewed), n=3, effect_delta=5.0)
    # An alpha one float above the refusal bound leaves no rejection region at all.
    alpha = float(np.nextafter(first.refusal_probability_upper, 1.0))
    law99 = joint_law(p_ct=0.99)
    still = envelope(p_ct=0.8, residual_variance_upper=0.0)
    wide = joint_law(
        types=(
            UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1e152, -1e152),)),
            UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1e152, 1e152),)),
        )
    )
    widest = joint_law(
        types=(
            UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1.2e154, -1.2e154),)),
            UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1.2e154, 1.2e154),)),
        )
    )
    return {
        "refusal_bound": first.refusal_probability_upper,
        "alpha_one_float_above_refusal": {
            "alpha": alpha,
            "lower_bound": bound(skewed, 3, 5.0, alpha=alpha),
            "model_power": simulate(law99, 3, 1e6, repetitions=20, rule={"alpha": alpha}),
            "model_mde": grid_search(law99, (0.0, 1e6), n=3, repetitions=20, rule={"alpha": alpha}),
        },
        "subnormal_order_probability": bound(envelope(p_ct=1e-310), 2, 100.0),
        "subnormal_order_probability_small_effect": bound(envelope(p_ct=1e-310), 2, 1.0),
        "no_variance_report_overflows": bound(still, 30, 1.5e308),
        "no_variance_report_fits": bound(still, 30, 1e300),
        "unit_values_beyond_certificate": simulate(wide, 6, 0.0, repetitions=20),
        "unit_values_beyond_certificate_p80": simulate(
            joint_law(p_ct=0.8, types=wide.types), 6, 0.0, repetitions=20
        ),
        "cutoff_overflows_at_every_size": size_search(
            widest, 1e150, max_n=3, repetitions=10, whole=True, rule={"alpha": 1e-320}
        ),
        "skewed_orders_wide_effects": {
            repr(effect): simulate(joint_law(p_ct=0.9), 5, effect, repetitions=40)
            for effect in (1e100, 1e151, 3e151, 1e152, -1e152)
        },
    }


@call("directed.boundary_equality", "A residual exactly on the rejection boundary rejects")
def _() -> Any:
    # One cycle at p = 0.5 with CT mean 2 and TC mean 0 and no noise: every unit contributes
    # +1 or -1 around the reference effect 1, so the residual variance bound is exactly 1.
    # With one unit and alpha one float above 0.25 the squared boundary is exactly 4; at an
    # effect of 1 the residual is 2 or 0, so half the draws sit on the boundary itself.
    law = joint_law(types=(UnitCycleTypeLaw(weight=1.0, cycles=(cycle(2.0, 0.0, (0.0, 0.0)),)),))
    alpha = float(np.nextafter(0.25, 1.0))
    declared = unit_cycle_variance_envelope(law)
    return {
        "residual_variance_upper": declared.residual_variance_upper,
        "two_sided": {
            repr(effect): simulate(law, 1, effect, repetitions=64, rule={"alpha": alpha})
            for effect in (1.0, 0.9999999999999999, 1.0000000000000002, -1.0, 3.0)
        },
        "greater": {
            repr(effect): simulate(
                law, 1, effect, repetitions=64, rule={"alpha": alpha, "alternative": "greater"}
            )
            for effect in (0.7320508075688772, 0.7320508075688773, 1.0)
        },
        "lower_bound": {
            repr(effect): bound(declared, 1, effect, alpha=alpha)
            for effect in (2.0, 2.0000000000000004, 1.9999999999999998, 4.0)
        },
        "grid": grid_search(
            law, (0.0, 0.5, 1.0, 3.0), n=1, repetitions=64, target_power=0.25, rule={"alpha": alpha}
        ),
        "sizes": size_search(
            law, 1.0, max_n=4, repetitions=64, target_power=0.25, rule={"alpha": alpha}
        ),
    }


@call("directed.window_size_cap", "Window sizes just under and over the 2**20 search limit")
def _() -> Any:
    units = window_baseline()
    return {
        repr(delta): size_at(units, delta, PLAN) for delta in (0.0028, 0.00224, 0.00223, 0.002)
    } | {
        "shared_" + repr(delta): size_at(window_baseline(coin(0.5, "shared_block")), delta, PLAN)
        for delta in (0.011, 0.0109, 0.01)
    }


@call(
    "directed.schedule_corners", "Schedule checks at the decimal exponent limit and edited counts"
)
def _() -> Any:
    per_arm = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle")
    zero = per_arm.model_copy(
        update={
            "sequence": per_arm.sequence.model_copy(update={"treated_periods": {"B": 0, "C": 2}})
        }
    )
    text = per_arm.model_copy(
        update={"sequence": per_arm.sequence.model_copy(update={"treated_periods": {"B": "2"}})}
    )
    return {
        "512_positions_2**53_draws": refusal(fixed_count(512, 256, "shared_block"), 2**53),
        "200_positions_2**53_draws": refusal(fixed_count(200, 1, "shared_block"), 2**53),
        "110_positions_2**53_draws": refusal(fixed_count(110, 1, "shared_block"), 2**53),
        "5_positions_2**53_draws": refusal(fixed_count(5, 1, "shared_block"), 2**53),
        "copy_with_zero_count": refusal(zero, 12),
        "copy_with_zero_count_pair": refusal(zero, 12, arm="C"),
        "copy_with_text_count": refusal(text, 12),
        "pair_at_2**53_draws": refusal(
            fixed_count(4, {"B": 1, "C": 1}, "unit_cycle"), 2**53, arm="B"
        ),
        "design_at_2**53_draws": refusal(fixed_count(4, {"B": 1, "C": 1}, "unit_cycle"), 2**53),
    }


@call("directed.thin_window_arms", "A several-arm coin pilot whose rare arm has almost no windows")
def _() -> Any:
    out: dict[str, Any] = {}
    for name, shares in (
        ("rare_arm", {"B": 0.25, "C": 0.05}),
        ("absent_arm", {"B": 0.25, "C": 1e-9}),
    ):
        assignment = coin(shares)
        arms = flips(4, 16, shares, control="A", shared=False)
        rows = panel(assignment, arms, {"B": 1.5, "C": -1.0})
        found = pilots(rows, assignment, design=Randomized(control_group="A"), names=("orders",))
        out[name] = {
            "windows_by_arm": {
                arm: sum(order[0] == arm for order in arms.values()) for arm in ("A", "B", "C")
            },
            "pilot": solved(found, AnalysisPlan(primary=["orders"]), n=12, delta=1.0)["orders"],
        }
    return out


@call(
    "directed.shared_size_scan",
    "Shared size: admission is not monotone in blocks, so the first crossing is looked for in order",
)
def _() -> Any:
    even, skewed = paired_baseline(shared=True), paired_baseline(shared=True, p_ct=0.99)
    return {
        # At an effect this large only admission matters: it reaches 1 - 1e-7 at 25 blocks, not at 26.
        "admission_by_blocks": {
            str(n): power_at(even, n, 400.0, PLAN) for n in (24, 25, 26, 27, 28)
        },
        **{
            f"{name}:{gap!r}": size_at(baseline, 400.0, PLAN, target_power=1 - gap)
            for name, baseline in (("p50", even), ("p99", skewed))
            for gap in (2e-6, 9e-7, 5e-7)
        },
        "p50:1e-07": size_at(even, 400.0, PLAN, target_power=1 - 1e-7),
        # Ordinary targets: the first size of the search, and sizes a little past it.
        "typical_p99": size_at(skewed, 0.5, PLAN),
        "many_blocks_p75": size_at(
            paired_baseline(shared=True, p_ct=0.75), 0.0992, PLAN, target_power=0.999
        ),
    }


@call(
    "directed.admission_budget_edge",
    "Shared blocks on either side of the largest admission today's count window settles",
)
def _() -> Any:
    even = paired_baseline(shared=True)
    return {str(n): power_at(even, n, 0.001, PLAN) for n in (45_300_923, 45_300_924)}


@call(
    "directed.refused_split_draws",
    "Simulated units whose orders fail the split check: never admitted, failed draws among them",
)
def _() -> Any:
    # At p = 2**-20 one control-first cycle in one has a p-value below 1e-6; seed 172256 draws one.
    types = (UnitCycleTypeLaw(weight=1.0, cycles=(cycle(),)),)
    rare: dict[str, Any] = {"p_ct": 2.0**-20, "types": types, "reuse_probability": 0.0}
    failing = joint_law(innovation=CenteredGammaInnovation(shape=1e-300), **rare)
    options = {"repetitions": 4, "seed": 172256}
    return {
        "admitted_all_but_one": simulate(joint_law(**rare), 1, 5.0, whole=True, **options),
        "failed_and_refused": simulate(failing, 1, 5.0, whole=True, **options),
        "grid": grid_search(failing, (0.0, 5.0), n=1, **options),
        "sizes": size_search(failing, 5.0, max_n=2, **options),
    }


@call(
    "directed.report_overflows",
    "Simulated estimates whose confidence ends have no float, one overflow at a time",
)
def _() -> Any:
    top = sys.float_info.max
    loud = joint_law(
        types=(
            UnitCycleTypeLaw(weight=1.0, cycles=(cycle(1e153, -1e153),)),
            UnitCycleTypeLaw(weight=1.0, cycles=(cycle(-1e153, 1e153),)),
        )
    )
    return {
        name: {
            repr(effect): simulate(law, 3, effect, repetitions=12, rule=fields)
            for effect in (top, -top, float(np.nextafter(top, 0.0)))
        }
        for name, law, fields in (
            ("end_past_largest_float", joint_law(), {}),
            ("end_past_largest_float_greater", joint_law(), {"alternative": "greater"}),
            ("end_past_largest_float_less", joint_law(), {"alternative": "less"}),
            ("cutoff_past_largest_float", loud, {"alpha": 1e-300}),
        )
    }


@call(
    "directed.rare_arm_coin",
    "Several-arm coin with very rare arms: a pair's kept series computed at growing precision",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for rare in (1e-3, 1e-9, 1e-30):
        assignment = coin({"B": 0.25, "C": rare})
        shared = coin({"B": 0.25, "C": rare}, "shared_block")
        baseline = several_baseline(assignment, windows_per_unit=2**20)
        out[repr(rare)] = {
            "pair": refusal(assignment, 3, cycles_per_unit=40, arm="C"),
            "design": refusal(assignment, 3, cycles_per_unit=40),
            "pair_shared": refusal(shared, 400, arm="C"),
            "power": power_at(baseline, 5, 1.0, PLAN, arm="C"),
            "mde_every_arm": mde_at(baseline, 5, PLAN),
        }
    return out


@call(
    "directed.window_ratio_zero_denominator",
    "Coin pilots of a ratio whose denominators cancel in one arm: no planning baseline",
)
def _() -> Any:
    ratio = [MetricSpec(name="rate", type="ratio", numerator="revenue", denominator="visits")]
    out: dict[str, Any] = {}
    for name in ("unit", "shared", "unit_several_arms"):
        assignment, rows, design = window_pilots()[name]
        for arm in sorted({row["group"] for row in rows}):
            silent = [{**row, "visits": 0} if row["group"] == arm else row for row in rows]
            found = pilots(silent, assignment, design=design, metrics=ratio, names=("rate",))
            out[f"{name}:{arm}"] = recorded(found)
    return out


@call(
    "directed.control_level_overflow",
    "Paired pilots whose contrasts are all zero: control levels, then their squares, overflow",
)
def _() -> Any:
    # At 75% control-first a treatment-first unit's control level is twice its control period.
    return {
        repr(level): _value_pilot(
            _value_rows(
                paired_orders(5, 4, shared=False, flip=4),
                lambda u, c, p, arm, level=level: level * (1.0 + u),
            ),
            independent(0.75),
        )
        for level in (3e307, 1e200, 1e150)
    }


@call("directed.which_refusal_wins", "Requests with two faults: which one is reported")
def _() -> Any:
    units, several = paired_baseline(), several_baseline()
    law, declared = joint_law(), envelope()
    procedure, foreign = law_rule(law), rule(envelope(metric="other"), metric="other")
    settings = {"repetitions": 20, "seed": 11, "mc_error": 0.05}
    lower, power = unit_cycle_power_lower_bound, unit_cycle_model_power
    grid, sizes = unit_cycle_model_mde, unit_cycle_model_required_units
    check = switchback_schedule_refusal_probability
    solver_power, solver_mde = switchback_achieved_power, switchback_minimum_detectable_effect
    size = switchback_required_blocks_or_units
    per_arm = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle")
    cases: Thunks = {
        "paired_mde_n_and_target": lambda: solver_mde(1, units, PLAN, target_power=2.0),
        "paired_size_target_and_delta": lambda: size(float("nan"), units, PLAN, target_power=2.0),
        "paired_arm_and_plan": lambda: solver_power(20, 2.0, units, {"primary": []}, arm="B"),
        "paired_cycles_and_baseline": lambda: solver_mde(20, None, PLAN, cycles=3),
        "paired_mapping_and_baseline": lambda: size({"B": 1.0}, None, PLAN),
        "window_mde_n_and_target": lambda: solver_mde(0, several, PLAN, target_power=2.0, arm="B"),
        "window_size_target_and_arm": lambda: size(1.0, several, PLAN, target_power=2.0, arm="D"),
        "window_size_arm_and_delta": lambda: size(float("nan"), several, PLAN, arm="D"),
        "window_plan_and_n": lambda: solver_power(0, 1.0, several, {"primary": []}, arm="B"),
        "schedule_n_and_cycles": lambda: check(per_arm, 1, cycles_per_unit=0),
        "schedule_cycles_and_arm": lambda: check(per_arm, 5, cycles_per_unit=0, arm="D"),
        "schedule_coin_arm_and_n": lambda: check(COIN, 0, cycles_per_unit=12, arm="B"),
        "schedule_coin_cycles_and_n": lambda: check(COIN, 0, cycles_per_unit=3),
        "bound_n_and_effect": lambda: lower(declared, procedure, n=0, effect_delta="x"),
        "bound_effect_and_envelope": lambda: lower(None, procedure, n=3, effect_delta="x"),
        "bound_envelope_and_rule": lambda: lower(None, None, n=3, effect_delta=1.0),
        "bound_metric_and_envelope": lambda: lower(declared, foreign, n=3, effect_delta=1.0),
        "model_flag_and_n": lambda: power(
            law, procedure, n=0, effect_delta=1.0, simultaneous_effects=1, **settings
        ),
        "model_repetitions_and_seed": lambda: power(
            law, procedure, n=3, effect_delta=1.0, **(settings | {"repetitions": 0, "seed": -1})
        ),
        "model_batch_and_law": lambda: power(
            None, procedure, n=3, effect_delta=1.0, batch_size=0, **settings
        ),
        "model_law_and_rule": lambda: power(None, None, n=3, effect_delta=1.0, **settings),
        "model_budget_and_rule": lambda: power(
            law, None, n=3, effect_delta=1.0, **(settings | {"mc_error": 5e-324})
        ),
        "grid_target_and_repetitions": lambda: grid(
            law, procedure, n=3, effect_grid=(), target_power=2.0, **(settings | {"repetitions": 0})
        ),
        "grid_law_and_grid": lambda: grid(
            None, procedure, n=3, effect_grid=(), target_power=0.5, **settings
        ),
        "grid_and_budget": lambda: grid(
            law,
            procedure,
            n=3,
            effect_grid=(),
            target_power=0.5,
            **(settings | {"mc_error": 5e-324}),
        ),
        "sizes_effect_and_target": lambda: sizes(
            law, procedure, effect_delta="x", target_power=2.0, max_n=3, **settings
        ),
        "sizes_max_n_and_effect": lambda: sizes(
            law, procedure, effect_delta="x", target_power=0.5, max_n=0, **settings
        ),
    }
    return verdicts(cases)


@call(
    "directed.shared_largest_target",
    "Shared size at the largest target below 1: the split check keeps it out of reach",
)
def _() -> Any:
    return size_at(with_control(shared=True), 2.0, target_power=1 - 2**-53)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
