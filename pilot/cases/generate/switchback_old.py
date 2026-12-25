"""Numeric snapshot of the public behaviour of switchback analysis in ``increment``.

Saved at commit 1c259b6eb as ``pilot/cases/switchback_old.json.xz``; a path ending in ``.xz``
is read compressed. Each immediately-called lambda in a loop is marked for the linter.

    python switchback_old.py write <path.json>      record every call's public output
    python switchback_old.py compare <path>         recompute and print every difference; exit 1 if any
    python switchback_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.power``, ``increment.workflows``, ``increment.frame``, ``increment.tables`` and
``increment.evidence``.
Inputs are literal or seeded; nothing touches the network or a warehouse.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import lzma
import random
import re
import sys
import warnings
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from increment import (
    AnalysisPlan,
    Method,
    MetricSpec,
    Randomized,
    SwitchbackObservationSchedule,
    draw_switchback_schedule,
    from_switchback_frame,
    run,
)
from increment.estimators import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    ParallelAssignment,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
    UnitCycleTApproximation,
)
from increment.frame import from_switchback_panel
from increment.power import (
    SwitchbackWindowBaseline,
    switchback_minimum_detectable_effect,
    switchback_required_blocks_or_units,
    switchback_schedule_refusal_probability,
)
from increment.workflows import assignment_diagnostic, health_check, planning_baseline

# --------------------------------------------------------------------------------------
# Normalisation: every user-readable value becomes a JSON leaf with an exact encoding.
# --------------------------------------------------------------------------------------

# Prose, not a label or a number: wording is free to change, so it is recorded as present/absent.
_PROSE_KEYS = frozenset({"message", "failure_message"})
# Fields that differ between two runs of identical code: a random run identifier and a clock.
# ``package_version`` follows the git commit of the checkout, not the behaviour of the code.
_VARYING_KEYS = frozenset({"run_id", "created_at", "package_version"})
_DIGEST = re.compile(r"^(sha256:)?[0-9a-f]{64}$")
_UNKNOWN_TYPES: set[str] = set()


def _float(value: float) -> str:
    return f"float:{value!r}"


def norm(value: Any) -> Any:
    """Reduce a returned object to nested dicts and lists of exact JSON leaves."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return _float(value)
    if isinstance(value, str):
        if value[:1] in "{[":
            try:
                parsed = json.loads(value)
            except ValueError:
                return value
            return {"$json": norm(parsed)}
        return value
    if isinstance(value, enum.Enum):
        return norm(value.value)
    if isinstance(value, np.generic):
        return norm(value.item())
    if isinstance(value, np.ndarray):
        return {"$ndarray": [norm(item) for item in value.tolist()], "$dtype": str(value.dtype)}
    if isinstance(value, Fraction):
        return f"fraction:{value.numerator}/{value.denominator}"
    if isinstance(value, Decimal):
        return f"decimal:{value}"
    if isinstance(value, datetime):
        return f"datetime:{value.isoformat()}"
    if isinstance(value, date):
        return f"date:{value.isoformat()}"
    if isinstance(value, timedelta):
        return f"timedelta:{value.total_seconds()!r}"
    if isinstance(value, bytes):
        return f"bytes:{value.hex()}"
    if isinstance(value, pl.DataFrame):
        return _rows(value.columns, value.to_dicts())
    if isinstance(value, pd.DataFrame):
        return _rows(list(value.columns), value.to_dict("records"))
    if isinstance(value, pa.Table):
        return _rows(value.column_names, value.to_pylist())
    if isinstance(value, Mapping):
        return _mapping(value.items())
    if isinstance(value, (list, tuple)):
        return [norm(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((norm(item) for item in value), key=lambda item: json.dumps(item))
    fields = getattr(type(value), "model_fields", None)
    if fields is not None:
        names = [*fields, *getattr(type(value), "model_computed_fields", {})]
        return {"$type": type(value).__name__, **_mapping((n, getattr(value, n)) for n in names)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        pairs = ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))
        return {"$type": type(value).__name__, **_mapping(pairs)}
    _UNKNOWN_TYPES.add(type(value).__qualname__)
    return f"<{type(value).__name__}>"


def _key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "(" + ",".join(_key(part) for part in key) + ")"
    return repr(key)


def _mapping(items: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in items:
        name = _key(key)
        if name in _VARYING_KEYS:
            continue
        if _DIGEST.match(name):
            # A digest used as a key stays a leaf, so paths do not move when a digest does.
            out[f"$digest_key{sum(k.startswith('$digest_key') for k in out)}"] = {
                "$key": name,
                "$value": norm(value),
            }
        elif name in _PROSE_KEYS:
            out[name] = None if value is None else "<prose present>"
        else:
            out[name] = norm(value)
    return out


def _rows(columns: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"$columns": list(columns), "$rows": [_mapping(row.items()) for row in rows]}


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts and lists to ``path -> leaf``; an empty container is its own leaf."""
    flat: dict[str, Any] = {}
    if isinstance(value, dict):
        if not value:
            flat[prefix or "$"] = "{}"
        for key in sorted(value):
            flat.update(flatten(value[key], f"{prefix}.{key}" if prefix else key))
    elif isinstance(value, list):
        if not value:
            flat[prefix or "$"] = "[]"
        for index, item in enumerate(value):
            flat.update(flatten(item, f"{prefix}[{index}]"))
    else:
        flat[prefix or "$"] = value
    return flat


def _raised(error: BaseException) -> dict[str, Any]:
    out: dict[str, Any] = {"class": type(error).__name__}
    code = getattr(error, "code", None)
    if isinstance(code, str):
        out["code"] = code
    context = getattr(error, "context", None)
    if isinstance(context, Mapping):
        out["context"] = _mapping(context.items())
    return out


def attempt(thunk: Callable[[], Any]) -> Any:
    """A sub-result of a call: its normalised value, or the error it raised."""
    try:
        return norm(thunk())
    except Exception as error:
        return {"$raised": _raised(error)}


# --------------------------------------------------------------------------------------
# Call registry
# --------------------------------------------------------------------------------------

CALLS: dict[str, tuple[str, Callable[[], Any]]] = {}


def call(call_id: str, about: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    def register(function: Callable[[], Any]) -> Callable[[], Any]:
        assert call_id not in CALLS, call_id
        CALLS[call_id] = (about, function)
        return function

    return register


def record(function: Callable[[], Any]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = attempt(function)
    coded = sorted(
        {
            (type(item.message).__name__, str(getattr(item.message, "code", "")))
            for item in caught
            if type(item.message).__module__.startswith("increment")
        }
    )
    return flatten({"result": result, "warnings": [list(item) for item in coded]})


def snapshot() -> dict[str, dict[str, Any]]:
    return {call_id: record(function) for call_id, (_, function) in CALLS.items()}


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads after binding a switchback frame.
# --------------------------------------------------------------------------------------


def read(
    experiment: Any,
    reader: Any,
    *,
    pilots: tuple[str, ...] = (),
    backend: str = "polars",
    cells: bool = False,
    health: bool = False,
    run_options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the experiment and record the readout, effects, decisions and schedule diagnostic.

    ``then(experiment, reader)`` adds whatever else the call reads while the reader is open.
    """
    out: dict[str, Any] = {}
    with reader:
        try:
            result = run(experiment, reader, **dict(run_options or {}))
        except Exception as error:
            out["run"] = {"$raised": _raised(error)}
        else:
            out["readout"] = attempt(lambda: result.readout().to_frame(backend=backend))
            out["effects"] = attempt(lambda: result.effects)
            out["decisions"] = attempt(lambda: result.decisions)
            out["metadata"] = attempt(lambda: result.metadata)
            if cells:
                out["cells"] = attempt(lambda: result.cells)
                out["result_frame"] = attempt(lambda: result.to_frame(backend=backend))
        out["diagnostic"] = attempt(lambda: assignment_diagnostic(experiment, reader))
        if health:
            out["health"] = attempt(lambda: health_check(experiment, reader).checks)
        for metric in pilots:
            out[f"pilot:{metric}"] = attempt(
                lambda m=metric: planning_baseline(experiment, reader, m)
            )
        if then is not None:
            out["then"] = attempt(lambda: then(experiment, reader))
    return out


def analyze(frame: Any, *, reading: Mapping[str, Any] | None = None, **binding: Any) -> Any:
    experiment, reader = from_switchback_frame(frame, **binding)
    return read(experiment, reader, **dict(reading or {}))


def window(washout: int = 0, observation: int = 1, carryover: int = 0, burnout: int = 0) -> Any:
    return SwitchbackWindow(
        washout_steps=washout,
        observation_steps=observation,
        carryover_order=carryover,
        burnout_steps=burnout,
    )


HALF = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
ROLES = {"unit": "unit", "cycle": "cycle", "period": "period", "step": "step", "group": "group"}


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def panel_rows(
    arms: Mapping[tuple[str, int], tuple[str, ...]],
    value: Callable[[int, int, int, int, str], Mapping[str, Any]],
    *,
    steps: int,
) -> list[dict[str, Any]]:
    """Dense rows: one per unit, cycle, period and step; ``value(u, c, p, s, arm)`` adds columns."""
    units = sorted({unit for unit, _ in arms})
    rows = []
    for (unit, cycle), order in arms.items():
        for period, arm in enumerate(order):
            for step in range(steps):
                rows.append(
                    {
                        "unit": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": step,
                        "group": arm,
                        **value(units.index(unit), cycle, period, step, arm),
                    }
                )
    return rows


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


def outcomes(
    effects: Mapping[str, float] | None = None, *, retained: range = range(1, 2)
) -> Callable[..., dict[str, Any]]:
    """Outcome columns of one step; steps outside ``retained`` carry values that must not count."""
    shifts = {"treatment": 2.0} if effects is None else effects

    def value(unit: int, cycle: int, period: int, step: int, arm: str) -> dict[str, Any]:
        shift = shifts.get(arm, 0.0)
        noise = jitter(unit, cycle, period, step)
        kept = step in retained
        level = 10.0 + unit + 0.5 * cycle + 0.25 * period + 3.0 * noise + shift
        visits = 3 + (unit + cycle + 2 * period + step) % 4
        return {
            "sales": round(level, 3) if kept else 999.0,
            "converted": bool(noise + 0.1 * shift > 0.55) if kept else True,
            "visits": visits if kept else 1000,
            "revenue": round(visits * (2.0 + 0.2 * shift) + noise, 3) if kept else -5000.0,
            "forecast": round(10.0 + unit + 0.5 * cycle + 2.0 * jitter(unit, cycle, period), 3),
        }

    return value


def split(rows: list[dict[str, Any]], *, period: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Observations without the forecast, and the forecast table fixed before assignment."""
    keys = ("unit", "cycle", "period") if period else ("unit", "cycle")
    observations = pl.DataFrame([{k: v for k, v in row.items() if k != "forecast"} for row in rows])
    forecasts = pl.DataFrame(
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
    return observations, forecasts


SALES = MetricSpec(name="sales", preferred_direction="increase")
CONVERTED = MetricSpec(name="converted", type="conversion")
PER_VISIT = MetricSpec(
    name="revenue_per_visit", type="ratio", numerator="revenue", denominator="visits"
)
ADJUSTED = MetricSpec(
    name="adjusted_sales", value_column="sales", decision_method=Method.cuped(covariates="forecast")
)
FULL = [SALES, CONVERTED, PER_VISIT, ADJUSTED]
FULL_NAMES = tuple(spec.name for spec in FULL)


def full(
    rows: list[dict[str, Any]],
    *,
    reading: Mapping[str, Any] | None = None,
    frame: Callable[[pl.DataFrame], Any] = lambda data: data,
    **binding: Any,
) -> Any:
    """Bind all four metric kinds over ``rows`` and read them, with a pilot for each."""
    observations, forecasts = split(rows, period="period" in rows[0])
    options = {
        **ROLES,
        "metrics": FULL,
        "plan": AnalysisPlan(primary=list(FULL_NAMES)),
        "pre_assignment_forecasts": frame(forecasts),
        **binding,
    }
    return analyze(
        frame(observations), reading={"pilots": FULL_NAMES, **dict(reading or {})}, **options
    )


def independent(p_ct: float = 0.5, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=p_ct), window=window(**win)
    )


def shared_order(p_ct: float = 0.5, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=p_ct), window=window(**win)
    )


# --------------------------------------------------------------------------------------
# Documented examples (docs/guides/switchback.md)
# --------------------------------------------------------------------------------------

STORES = ("north", "south")
DOC_BLOCKS = 48
DOC_ASSIGNMENT = SwitchbackAssignment(
    periods_per_cycle=5,
    sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
    window=window(1, 1),
)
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


def _schedule_facts(schedule: Any) -> dict[str, Any]:
    return {
        "seed": schedule.seed,
        "draw_attempts": schedule.draw_attempts,
        "procedure": schedule.procedure,
        "columns": schedule.columns,
        "units": schedule.units,
        "cycles": schedule.cycles,
        "complete_event_metrics": schedule.complete_event_metrics,
        "assignment": schedule.assignment,
        "identification": schedule.identification,
        "assignments": schedule.assignments,
    }


@call("doc.draw_80pct", "Guide: draw the shared 4-of-5 fixed-count schedule; seed, attempts, log")
def _() -> Any:
    return _schedule_facts(_doc_schedule())


@call(
    "doc.analyze_80pct",
    "Guide: shared 4-of-5 schedule; mean, forecast-adjusted mean, undefined ratio; orders pilot",
)
def _() -> Any:
    schedule, forecasts = _doc_schedule(), _doc_forecasts()
    return analyze(
        _doc_observations(schedule, forecasts),
        step="step",
        metrics=DOC_METRICS,
        identification=DOC_DESIGN,
        assignment=DOC_ASSIGNMENT,
        plan=DOC_PLAN,
        schedule=schedule,
        pre_assignment_forecasts=forecasts,
        reading={"pilots": ("orders",), "cells": True, "health": True},
    )


@call("doc.refusal_probability_two_arm", "Guide: schedule refusal probability at 12-48 blocks")
def _() -> Any:
    return {
        str(blocks): switchback_schedule_refusal_probability(DOC_ASSIGNMENT, blocks)
        for blocks in (12, 24, 36, 48)
    }


def _doc_check_schedule(candidate: Any) -> Any:
    empty = pl.DataFrame(
        schema={
            "store": pl.String,
            "block": pl.Int64,
            "position": pl.Int64,
            "step": pl.Int64,
            "orders": pl.Int64,
        }
    )
    return from_switchback_frame(
        empty,
        unit="store",
        cycle="block",
        period="position",
        step="step",
        group="arm",
        metrics=[DOC_METRICS[0]],
        identification=DOC_DESIGN,
        assignment=DOC_ASSIGNMENT,
        schedule=candidate,
    )


@call("doc.check_schedule_accepted", "Guide: schedule checked before launch with no outcomes")
def _() -> Any:
    experiment, reader = _doc_check_schedule(_doc_schedule())
    return read(experiment, reader)


@call("refuse.doc_unsupported_schedule", "Guide: schedule that always puts control first refuses")
def _() -> Any:
    assignments = _doc_schedule().assignments.with_columns(
        pl.when(pl.col("position") == 0)
        .then(pl.lit("control"))
        .otherwise(pl.lit("treatment"))
        .alias("arm")
    )
    return _doc_check_schedule(
        SwitchbackObservationSchedule(assignments=assignments, units=STORES, cycles=DOC_BLOCKS)
    )


PACIFIC = ZoneInfo("America/Los_Angeles")


def _doc_calendar() -> tuple[Any, Any, pl.DataFrame]:
    assignment = SwitchbackAssignment(
        periods_per_cycle=2,
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=window(0, 1),
        calendar=SwitchbackCalendar(
            start=datetime(2026, 3, 2, 10, 0, tzinfo=PACIFIC), step=timedelta(days=1)
        ),
    )
    schedule = draw_switchback_schedule(
        assignment,
        HALF,
        units=("north", "south"),
        cycles=4,
        seed=7,
        unit="store",
        cycle="cycle",
        period="period",
        group="arm",
        backend="polars",
    )
    events = pl.DataFrame(
        [
            {
                "store": row["store"],
                "ordered_at": row["period_start"] + timedelta(hours=hour),
                "order_count": 3 if row["arm"] == "treatment" else 1,
            }
            for row in schedule.assignments.iter_rows(named=True)
            for hour in (1, 13, 23)
        ]
    )
    return assignment, schedule, events


@call("doc.calendar_events", "Guide: timestamped events placed on a daily calendar across DST")
def _() -> Any:
    _, schedule, events = _doc_calendar()
    return {
        "schedule": _schedule_facts(schedule),
        "analysis": analyze(
            events,
            unit="store",
            cycle="cycle",
            period="period",
            timestamp="ordered_at",
            group="arm",
            metrics=[
                MetricSpec(
                    name="orders", preferred_direction="increase", value_column="order_count"
                )
            ],
            plan=AnalysisPlan(primary=["orders"], alternative="two-sided", alpha=0.05),
            schedule=schedule,
        ),
    }


@call("doc.size_from_pilot", "Guide: blocks needed and detectable effect from the orders pilot")
def _() -> Any:
    schedule, forecasts = _doc_schedule(), _doc_forecasts()
    experiment, reader = from_switchback_frame(
        _doc_observations(schedule, forecasts),
        step="step",
        metrics=DOC_METRICS,
        identification=DOC_DESIGN,
        assignment=DOC_ASSIGNMENT,
        plan=DOC_PLAN,
        schedule=schedule,
        pre_assignment_forecasts=forecasts,
    )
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


@call("doc.pilot_unequal_order", "Guide: 80% CT independent-order pilot, baseline and relative MDE")
def _() -> Any:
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
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        **ROLES,
        metrics={"orders": "mean"},
        identification=HALF,
        assignment=independent(0.8),
    )
    return read(
        experiment,
        reader,
        pilots=("orders",),
        then=lambda e, r: switchback_minimum_detectable_effect(
            12,
            planning_baseline(e, r, "orders"),
            AnalysisPlan(primary=["orders"]),
            target_power=0.8,
        ),
    )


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
SEVERAL = SwitchbackAssignment(
    periods_per_cycle=6,
    sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
    window=window(1, 1),
)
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


@call("doc.several_arms_fixed_count", "Guide: three arms, two periods each, per-unit-cycle draws")
def _() -> Any:
    return read(*_several_binding(), pilots=("orders",), cells=True)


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
    from increment.power import switchback_profile_plan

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


@call("doc.power_curve", "Guide: simulated power curves from several-arm and two-arm pilots")
def _() -> Any:
    experiment, reader = _several_binding()
    several = planning_baseline(experiment, reader, "orders")
    reader.close()
    schedule, forecasts = _doc_schedule(), _doc_forecasts()
    experiment, reader = from_switchback_frame(
        _doc_observations(schedule, forecasts),
        step="step",
        metrics=DOC_METRICS,
        identification=DOC_DESIGN,
        assignment=DOC_ASSIGNMENT,
        plan=DOC_PLAN,
        schedule=schedule,
        pre_assignment_forecasts=forecasts,
    )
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
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=window(0, 1),
    )
    return {
        "design": switchback_schedule_refusal_probability(assignment, 48),
        "B": switchback_schedule_refusal_probability(assignment, 48, arm="B"),
    }


@call("doc.four_arms_fixed_count", "Guide: four arms, one period each, per-unit-cycle draws")
def _() -> Any:
    return analyze(
        _several_rows(("A", "B", "C", "D"), {"A": 0.0, "B": 2.0, "C": 4.0, "D": -1.0}),
        **STORE_ROLES,
        metrics=[MetricSpec(name="orders")],
        identification=Randomized(control_group="A"),
        assignment=SwitchbackAssignment(
            periods_per_cycle=4,
            sequence=FixedCountOrder(
                treated_periods={"B": 1, "C": 1, "D": 1}, independence_unit="unit_cycle"
            ),
            window=window(1, 1),
        ),
        plan=AnalysisPlan(primary=["orders"], alpha=0.05),
    )


@call("doc.history_calendar_pilot", "Guide: untreated-history pilot on a 30-minute calendar")
def _() -> Any:
    assignment = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
        window=window(1, 1),
        calendar=SwitchbackCalendar(
            start=datetime(2026, 1, 5, 8, 0, tzinfo=PACIFIC), step=timedelta(minutes=30)
        ),
    )
    schedule = draw_switchback_schedule(
        assignment,
        DOC_DESIGN,
        units=STORES,
        cycles=28,
        seed=31,
        unit="store",
        cycle="block",
        period="position",
        group="arm",
        backend="polars",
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
        unit="store",
        cycle="block",
        period="position",
        timestamp="ordered_at",
        group="arm",
        metrics=[DOC_METRICS[0]],
        plan=AnalysisPlan(primary="orders", alternative="two-sided", alpha=0.05),
        schedule=schedule,
    )
    return read(
        experiment,
        reader,
        pilots=("orders",),
        then=lambda e, r: switchback_required_blocks_or_units(
            6.0, planning_baseline(e, r, "orders"), DOC_PLAN, metrics=DOC_METRICS
        ),
    )


COIN = SwitchbackAssignment(
    sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
    window=window(0, 1),
)


def _doc_window_rows() -> pl.DataFrame:
    rng = random.Random(2)
    return pl.DataFrame(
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


def _doc_window_binding() -> tuple[Any, Any]:
    return from_switchback_frame(
        _doc_window_rows(),
        unit="store",
        cycle="window",
        group="arm",
        metrics=[MetricSpec(name="orders", preferred_direction="increase")],
        identification=Randomized(control_group="control"),
        assignment=COIN,
        plan=AnalysisPlan(primary="orders"),
    )


@call("doc.coin_flip_windows", "Guide: per-window coin flip, ten stores by ten windows; pilot")
def _() -> Any:
    def sized(experiment: Any, reader: Any) -> Any:
        pilot = planning_baseline(experiment, reader, "orders")
        return {
            str(stores): attempt(
                lambda stores=stores: switchback_minimum_detectable_effect(
                    stores, pilot, AnalysisPlan(primary="orders"), target_power=0.8
                )
            )
            for stores in (20, 40)
        }

    return read(*_doc_window_binding(), pilots=("orders",), cells=True, health=True, then=sized)


@call("doc.coin_flip_several_arms", "Guide: per-window coin flip with a probability per arm")
def _() -> Any:
    pattern, lift = ("A", "B", "A", "C", "A"), {"A": 0.0, "B": 1.5, "C": -0.8}
    rows = [
        {
            "store": f"store_{store}",
            "window": step,
            "arm": pattern[(store + step) % len(pattern)],
            "orders": 10.0
            + store
            + lift[pattern[(store + step) % len(pattern)]]
            + 0.25 * (step % 4),
        }
        for store in range(4)
        for step in range(112)
    ]
    return analyze(
        pl.DataFrame(rows),
        unit="store",
        cycle="window",
        group="arm",
        metrics=[MetricSpec(name="orders", preferred_direction="increase")],
        identification=Randomized(control_group="A"),
        assignment=SwitchbackAssignment(
            sequence=BernoulliWindowOrder(
                probability_treated={"B": 0.2, "C": 0.2}, independence_unit="unit_cycle"
            ),
            window=window(0, 1),
        ),
        plan=AnalysisPlan(primary="orders"),
        reading={"pilots": ("orders",)},
    )


@call("doc.window_baseline_from_history", "Guide: window baseline from untreated history; MDE")
def _() -> Any:
    baseline = SwitchbackWindowBaseline.from_control_windows(
        assignment=COIN,
        metric="orders",
        control="control",
        treatment="treatment",
        observed=[
            [10.2, 9.8, 11.1, 10.4, 9.6, 10.9],
            [12.0, 11.5, 12.3, 11.8, 12.6, 11.9],
            [8.7, 9.1, 8.4, 9.0, 8.8, 9.3],
            [10.5, 10.0, 10.9, 10.2, 10.7, 9.9],
        ],
    )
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


# --------------------------------------------------------------------------------------
# Each order law with every metric kind (mean, conversion, ratio, forecast-adjusted mean)
# --------------------------------------------------------------------------------------


def rows_for(
    assignment: Any,
    arms: Mapping[tuple[str, int], tuple[str, ...]],
    effects: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    spec = assignment.window
    retained = range(
        spec.washout_steps + spec.carryover_order, spec.washout_steps + spec.observation_steps
    )
    return panel_rows(arms, outcomes(effects, retained=retained), steps=spec.steps_per_period)


def fixed_count(periods: int, treated: Any, grain: str, **win: int) -> Any:
    return SwitchbackAssignment(
        periods_per_cycle=periods,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        window=window(**win),
    )


def coin(probability: Any, grain: str, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=probability, independence_unit=grain),
        window=window(**win),
    )


def shuffled(
    units: int, cycles: int, pattern: tuple[str, ...], *, seed: int, shared: bool
) -> dict[tuple[str, int], tuple[str, ...]]:
    """One seeded arrangement of ``pattern`` per unit-cycle, or per cycle when shared."""
    rng = random.Random(seed)
    arms: dict[tuple[str, int], tuple[str, ...]] = {}
    blocks = []
    for _ in range(cycles):
        block = list(pattern)
        rng.shuffle(block)
        blocks.append(tuple(block))
    for unit in range(units):
        for cycle in range(cycles):
            if shared:
                arms[f"u{unit:02d}", cycle] = blocks[cycle]
            else:
                block = list(pattern)
                rng.shuffle(block)
                arms[f"u{unit:02d}", cycle] = tuple(block)
    return arms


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


def allocation(control: str = "control", **shares: float) -> Any:
    return Randomized(
        control_group=control, allocation={control: 1.0 - sum(shares.values()), **shares}
    )


@call("law.independent_p50", "Independent CT/TC coin at 0.5: mean, conversion, ratio, adjusted")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=2)
    return full(
        rows_for(assignment, paired_orders(6, 4, shared=False)),
        identification=HALF,
        assignment=assignment,
        reading={"cells": True, "health": True},
    )


@call("law.independent_p75", "Independent order with 75% CT: inverse-probability weights")
def _() -> Any:
    assignment = independent(0.75, washout=0, observation=1)
    return full(
        rows_for(assignment, paired_orders(8, 3, shared=False, flip=4)),
        identification=HALF,
        assignment=assignment,
    )


@call("law.independent_carryover1", "Independent order, carryover order 1 discards a step")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=3, carryover=1)
    return full(
        rows_for(assignment, paired_orders(5, 4, shared=False)),
        identification=HALF,
        assignment=assignment,
    )


@call("law.independent_carryover2_burnout", "Independent order, carryover 2 and a burn-out step")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=3, carryover=2, burnout=1)
    return full(
        rows_for(assignment, paired_orders(5, 4, shared=False)),
        identification=HALF,
        assignment=assignment,
    )


@call("law.shared_p50", "Shared CT/TC order per block at 0.5: block-level inference")
def _() -> Any:
    assignment = shared_order(0.5, washout=1, observation=1)
    return full(
        rows_for(assignment, paired_orders(3, 10, shared=True, flip=2)),
        identification=HALF,
        assignment=assignment,
        reading={"cells": True, "health": True},
    )


@call("law.shared_p75_carryover", "Shared order with 75% CT and carryover order 1")
def _() -> Any:
    assignment = shared_order(0.75, washout=1, observation=2, carryover=1)
    return full(
        rows_for(assignment, paired_orders(4, 12, shared=True, flip=4)),
        identification=HALF,
        assignment=assignment,
    )


@call("law.fixed_count_unit_cycle", "Two-arm fixed count 2 of 4, a draw per unit-cycle")
def _() -> Any:
    assignment = fixed_count(4, 2, "unit_cycle", washout=1, observation=1)
    pattern = ("control", "control", "treatment", "treatment")
    return full(
        rows_for(assignment, shuffled(5, 6, pattern, seed=11, shared=False)),
        identification=allocation(treatment=0.5),
        assignment=assignment,
        reading={"cells": True},
    )


@call("law.fixed_count_shared_block", "Two-arm fixed count 1 of 3, one draw per shared block")
def _() -> Any:
    assignment = fixed_count(3, 1, "shared_block", washout=0, observation=2, carryover=1)
    pattern = ("control", "control", "treatment")
    return full(
        rows_for(assignment, shuffled(3, 14, pattern, seed=12, shared=True)),
        identification=allocation(treatment=1 / 3),
        assignment=assignment,
    )


@call("law.fixed_count_drawn_3_of_4", "Fixed count 3 of 4 on a drawn per-unit-cycle schedule")
def _() -> Any:
    assignment = fixed_count(4, 3, "unit_cycle", washout=1, observation=1)
    design = allocation(treatment=0.75)
    schedule = draw_switchback_schedule(
        assignment, design, units=("a", "b", "c", "d"), cycles=6, seed=101, backend="polars"
    )
    arms = {
        (unit, cycle): tuple(
            schedule.assignments.filter((pl.col("unit") == unit) & (pl.col("cycle") == cycle))
            .sort("period")["group"]
            .to_list()
        )
        for unit in schedule.units
        for cycle in range(6)
    }
    observations, forecasts = split(rows_for(assignment, arms))
    return analyze(
        observations.drop("group"),
        step="step",
        metrics=FULL,
        plan=AnalysisPlan(primary=list(FULL_NAMES)),
        schedule=schedule,
        pre_assignment_forecasts=forecasts,
        reading={"pilots": FULL_NAMES},
    )


@call("law.window_unit_steps", "Coin per window per unit at 0.4, multi-step windows, no period")
def _() -> Any:
    assignment = coin(0.4, "unit_cycle", washout=1, observation=2, burnout=1)
    rows = rows_for(assignment, flips(6, 12, {"treatment": 0.4}, control="control", shared=False))
    for row in rows:
        del row["period"]
    return full(
        rows,
        period=None,
        identification=Randomized(control_group="control"),
        assignment=assignment,
        reading={"cells": True},
    )


@call("law.window_shared", "Coin per window shared by the roster at 0.5")
def _() -> Any:
    assignment = coin(0.5, "shared_block", washout=0, observation=1)
    return full(
        rows_for(assignment, flips(3, 20, {"treatment": 0.5}, control="control", shared=True)),
        identification=allocation(treatment=0.5),
        assignment=assignment,
        reading={"health": True},
    )


@call("law.window_several_arms_unit", "Coin per window with two treatment arms, all metric kinds")
def _() -> Any:
    assignment = coin({"B": 0.25, "C": 0.25}, "unit_cycle", washout=0, observation=1)
    arms = flips(5, 40, {"B": 0.25, "C": 0.25}, control="A", shared=False)
    return full(
        rows_for(assignment, arms, {"B": 1.5, "C": -1.0}),
        identification=Randomized(control_group="A"),
        assignment=assignment,
        reading={"cells": True},
    )


@call("law.window_several_arms_shared", "Shared coin per window with two treatment arms")
def _() -> Any:
    assignment = coin({"B": 0.3, "C": 0.2}, "shared_block", washout=1, observation=1)
    arms = flips(3, 48, {"B": 0.3, "C": 0.2}, control="A", shared=True)
    return full(
        rows_for(assignment, arms, {"B": 1.5, "C": -1.0}),
        identification=Randomized(control_group="A"),
        assignment=assignment,
    )


@call("law.several_arms_fixed_unit_full", "Three arms 1+1+1 per unit-cycle, all metric kinds")
def _() -> Any:
    assignment = fixed_count(3, {"B": 1, "C": 1}, "unit_cycle", washout=1, observation=1)
    return full(
        rows_for(
            assignment, shuffled(4, 14, ("A", "B", "C"), seed=21, shared=False), {"B": 2.0, "C": -1}
        ),
        identification=Randomized(control_group="A"),
        assignment=assignment,
        reading={"cells": True, "health": True},
    )


@call("law.several_arms_fixed_shared_full", "Three arms 2+1+1 per shared block, all metric kinds")
def _() -> Any:
    assignment = fixed_count(4, {"B": 1, "C": 1}, "shared_block", washout=0, observation=1)
    return full(
        rows_for(
            assignment,
            shuffled(3, 16, ("A", "A", "B", "C"), seed=22, shared=True),
            {"B": 2.0, "C": -1.0},
        ),
        identification=Randomized(control_group="A", allocation={"A": 0.5, "B": 0.25, "C": 0.25}),
        assignment=assignment,
    )


@call("law.several_arms_few_repeats", "Three arms on ten shared blocks: the few-repeats advisory")
def _() -> Any:
    assignment = fixed_count(3, {"B": 1, "C": 1}, "shared_block", washout=0, observation=1)
    return analyze(
        pl.DataFrame(
            rows_for(
                assignment,
                shuffled(4, 10, ("A", "B", "C"), seed=23, shared=True),
                {"B": 2.0, "C": -1.0},
            )
        ),
        **ROLES,
        metrics=[SALES, CONVERTED],
        identification=Randomized(control_group="A"),
        assignment=assignment,
        plan=AnalysisPlan(primary=["sales", "converted"]),
    )


@call("law.several_arms_unsupported_pair", "Arm B never holds position 0: only its pair is lost")
def _() -> Any:
    repeated = (
        ("A", "C", "C", "B", "B", "A"),
        ("C", "A", "B", "A", "C", "B"),
        ("A", "B", "C", "C", "A", "B"),
        ("C", "B", "A", "B", "A", "C"),
    )
    assignment = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle", washout=1, observation=1)
    arms = {(f"u{u:02d}", c): repeated[(c + u) % 4] for u in range(4) for c in range(14)}
    return full(
        rows_for(assignment, arms, {"B": 2.0, "C": -1.0}),
        identification=Randomized(
            control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        ),
        assignment=assignment,
    )


# --------------------------------------------------------------------------------------
# Decisions: sides, levels, guardrails, references
# --------------------------------------------------------------------------------------


def _paired_frame(p_ct: float = 0.5, *, units: int = 6, cycles: int = 4) -> tuple[Any, Any]:
    assignment = independent(p_ct, washout=1, observation=2)
    return assignment, rows_for(assignment, paired_orders(units, cycles, shared=False))


def _decision(plan: Any, metrics: list[Any], **binding: Any) -> Any:
    assignment, rows = _paired_frame()
    observations, forecasts = split(rows)
    if any(spec.decision_method is not None for spec in metrics):
        binding["pre_assignment_forecasts"] = forecasts
    return analyze(
        observations,
        **ROLES,
        metrics=metrics,
        identification=HALF,
        assignment=assignment,
        plan=plan,
        **binding,
    )


@call("plan.greater", "One-sided 'greater' test at alpha 0.1 on mean and conversion")
def _() -> Any:
    return _decision(
        AnalysisPlan(primary=["sales", "converted"], alternative="greater", alpha=0.1),
        [SALES, CONVERTED],
    )


@call("plan.less", "One-sided 'less' test on ratio and forecast-adjusted mean")
def _() -> Any:
    return _decision(
        AnalysisPlan(primary=["revenue_per_visit", "adjusted_sales"], alternative="less"),
        [PER_VISIT, ADJUSTED],
    )


@call("plan.guardrail_margin", "Guardrails with absolute margins beside one primary")
def _() -> Any:
    from increment import ExperimentMetric

    return _decision(
        AnalysisPlan(
            primary="sales",
            guardrails=[
                ExperimentMetric(metric="revenue_per_visit", margin_abs=0.5),
                ExperimentMetric(metric="adjusted_sales", margin_abs=1.0),
                ExperimentMetric(metric="converted", margin_abs=0.2),
            ],
        ),
        [
            SALES,
            PER_VISIT.model_copy(update={"preferred_direction": "decrease"}),
            ADJUSTED.model_copy(update={"preferred_direction": "increase"}),
            CONVERTED.model_copy(update={"preferred_direction": "increase"}),
        ],
    )


@call("plan.no_plan_mapping_metrics", "No plan, metrics given as a name-to-type mapping")
def _() -> Any:
    assignment, rows = _paired_frame()
    return analyze(
        split(rows)[0],
        **ROLES,
        metrics={"sales": "mean", "converted": "conversion"},
        identification=HALF,
        assignment=assignment,
    )


@call("reference.unit_t", "Declared unit-cycle t approximation as the contrast reference")
def _() -> Any:
    return _decision(
        AnalysisPlan(primary=["sales"]),
        [SALES],
        contrast_references={"sales": UnitCycleTApproximation()},
    )


def _envelope(assignment: Any, *, cycles: int, variance: float, metric: str = "sales") -> Any:
    from increment.estimators import ProspectiveAssumptionProvenance, UnitCycleVarianceEnvelope

    return UnitCycleVarianceEnvelope(
        assignment=assignment,
        metric=metric,
        control_group="control",
        treatment_group="treatment",
        response_meaning="retained_total",
        cycles_per_unit=cycles,
        residual_variance_upper=variance,
        provenance=ProspectiveAssumptionProvenance(
            assumption_id="bounded-residual",
            assumption_version="1",
            justification="Prospective bound on the residual variance.",
            declaration_id="snapshot-declaration",
        ),
    )


@call("reference.variance_envelope", "Declared variance envelope: the envelope interval")
def _() -> Any:
    assignment, rows = _paired_frame(0.75, units=8, cycles=2)
    return {
        side: analyze(
            split(rows)[0],
            **ROLES,
            metrics=[SALES],
            identification=HALF,
            assignment=assignment,
            plan=AnalysisPlan(primary=["sales"], alternative=side),
            contrast_references={"sales": _envelope(assignment, cycles=2, variance=30.0)},
            reading={"cells": side == "two-sided"},
        )
        for side in ("two-sided", "greater")
    }


@call("reference.envelope_same_order", "All units CT, four units or one: envelope still bounds")
def _() -> Any:
    assignment = independent(0.9, washout=0, observation=1)
    out = {}
    for units in (4, 1):
        rows = [
            {
                "unit": f"u{u}",
                "cycle": 0,
                "period": period,
                "step": 0,
                "group": "control" if period == 0 else "treatment",
                "sales": float(period) + 0.25 * u,
            }
            for u in range(units)
            for period in range(2)
        ]
        out[f"units_{units}"] = analyze(
            pl.DataFrame(rows),
            **ROLES,
            metrics=[SALES],
            identification=HALF,
            assignment=assignment,
            contrast_references={"sales": _envelope(assignment, cycles=1, variance=0.01)},
            reading={"pilots": ("sales",)},
        )
    return out


# --------------------------------------------------------------------------------------
# Backends, sources and other things a user reads
# --------------------------------------------------------------------------------------


@call("backend.pandas", "pandas in and out: independent order, all metric kinds")
def _() -> Any:
    assignment, rows = _paired_frame()
    return full(
        rows,
        identification=HALF,
        assignment=assignment,
        frame=lambda data: data.to_pandas(),
        reading={"backend": "pandas"},
    )


@call("backend.pyarrow", "pyarrow in and out: shared fixed count, all metric kinds")
def _() -> Any:
    assignment = fixed_count(3, 2, "shared_block", washout=1, observation=1)
    pattern = ("control", "treatment", "treatment")
    return full(
        rows_for(assignment, shuffled(3, 12, pattern, seed=31, shared=True)),
        identification=allocation(treatment=2 / 3),
        assignment=assignment,
        frame=lambda data: data.to_arrow(),
        reading={"backend": "pyarrow"},
    )


def _assignment_evidence(source: Any) -> dict[str, Any]:
    """Retained arm counts and order draws, as an evidence provider would request them."""
    from increment.evidence import AssignmentRequest

    study = source.context.study_id
    everything = attempt(
        lambda: source.assignment_evidence(AssignmentRequest(experiment=study, all_periods=True))
    )
    periods = everything.get("periods", []) if isinstance(everything, dict) else []
    requests = {
        "default": AssignmentRequest(experiment=study),
        "unknown_period": AssignmentRequest(experiment=study, period="cycle=99:period=0"),
        "other_experiment": AssignmentRequest(experiment="other", all_periods=True),
        "other_version": AssignmentRequest(experiment=study, version=2, all_periods=True),
        "triggered": AssignmentRequest(experiment=study, population="triggered", all_periods=True),
    }
    if periods:
        requests["first_period"] = AssignmentRequest(experiment=study, period=periods[0])
    return {
        "all_periods": everything,
        **{
            name: attempt(lambda request=request: source.assignment_evidence(request))
            for name, request in requests.items()
        },
    }


def _source_facts(source: Any) -> dict[str, Any]:
    diagnostics = source.diagnostics
    return {
        "assignment_evidence": _assignment_evidence(source),
        "diagnostics": attempt(lambda: source.diagnostics),
        "diagnostic_report": attempt(source.diagnostic_report),
        "diagnostics_item": attempt(lambda: diagnostics["n_units"]),
        "order_counts": attempt(lambda: (diagnostics.ct_count, diagnostics.tc_count)),
        "undeclared_metric": attempt(
            lambda: source.contrast_stats(source.metrics[0].model_copy(update={"name": "other"}))
        ),
        "metrics": attempt(lambda: source.metrics),
        "declaration_identity": attempt(source.declaration_identity),
        "contrast_references": attempt(lambda: source.contrast_references),
        "stats": {
            metric.name: attempt(lambda metric=metric: source.contrast_stats(metric))
            for metric in source.metrics
        },
        "pilots": {
            metric.name: attempt(lambda metric=metric: source.planning_baseline(metric))
            for metric in source.metrics
        },
    }


def _panel(assignment: Any, rows: list[dict[str, Any]], design: Any, **binding: Any) -> Any:
    observations, forecasts = split(rows)
    return _source_facts(
        from_switchback_panel(
            observations,
            **ROLES,
            metrics=FULL,
            identification=design,
            assignment=assignment,
            pre_assignment_forecasts=forecasts,
            **binding,
        )
    )


@call("panel.independent", "increment.frame.from_switchback_panel: independent-order source")
def _() -> Any:
    assignment, rows = _paired_frame()
    return _panel(assignment, rows, HALF)


@call("panel.shared", "from_switchback_panel: shared-order source statistics and pilots")
def _() -> Any:
    assignment = shared_order(0.5, washout=1, observation=1)
    return _panel(assignment, rows_for(assignment, paired_orders(3, 10, shared=True, flip=2)), HALF)


@call("panel.fixed_count", "from_switchback_panel: fixed-count unit-cycle source")
def _() -> Any:
    assignment = fixed_count(4, 2, "unit_cycle", washout=1, observation=1)
    pattern = ("control", "control", "treatment", "treatment")
    rows = rows_for(assignment, shuffled(5, 6, pattern, seed=11, shared=False))
    return _panel(assignment, rows, allocation(treatment=0.5))


@call("panel.window", "from_switchback_panel: per-window coin source")
def _() -> Any:
    assignment = coin(0.5, "unit_cycle", washout=0, observation=1)
    rows = rows_for(assignment, flips(6, 12, {"treatment": 0.5}, control="control", shared=False))
    return _panel(assignment, rows, allocation(treatment=0.5))


@call("panel.several_arms", "from_switchback_panel: three-arm fixed-count source")
def _() -> Any:
    assignment = fixed_count(3, {"B": 1, "C": 1}, "unit_cycle", washout=1, observation=1)
    rows = rows_for(
        assignment, shuffled(4, 14, ("A", "B", "C"), seed=21, shared=False), {"B": 2.0, "C": -1}
    )
    return _panel(assignment, rows, Randomized(control_group="A"))


@call("read.experiment_json", "Experiment JSON and hash for a two-arm and a three-arm binding")
def _() -> Any:
    assignment, rows = _paired_frame()
    two, reader = from_switchback_frame(
        split(rows)[0], **ROLES, metrics=[SALES], identification=HALF, assignment=assignment
    )
    reader.close()
    several, reader = _several_binding()
    reader.close()
    return {
        "two_arm": {"json": two.to_json(), "hash": two.hash()},
        "several_arms": {"json": several.to_json(), "hash": several.hash()},
    }


def _two_metric_binding() -> tuple[Any, Any]:
    assignment, rows = _paired_frame()
    return from_switchback_frame(
        split(rows)[0],
        **ROLES,
        metrics=[SALES, CONVERTED],
        identification=HALF,
        assignment=assignment,
        plan=AnalysisPlan(primary=["sales", "converted"]),
    )


@call("read.other_workflows", "Every increment.workflows reader, sitewide and non-switchback views")
def _() -> Any:
    import increment.workflows as workflows
    from increment import View
    from increment.estimators import sitewide

    def with_binding(read_it: Callable[[Any, Any], Any]) -> Any:
        experiment, reader = _two_metric_binding()
        with reader:
            return attempt(lambda: read_it(experiment, reader))

    out = {
        name: with_binding(getattr(workflows, name))
        for name in (
            "allocation_history",
            "available_metrics",
            "breakout_summaries",
            "compiled_decision_plan",
            "experiment_definition",
            "factor_summaries",
            "materialize",
            "metrics",
            "sequential_snapshot",
            "srm",
            "trigger_rates",
            "unit_counts",
        )
    }
    out["sitewide"] = with_binding(lambda e, r: sitewide(e, r, "sales"))
    out["planning_baseline_unknown_metric"] = with_binding(
        lambda e, r: planning_baseline(e, r, "other")
    )
    for view in ("run", "daily", "asof", "breakout"):
        out[f"view.{view}"] = with_binding(
            lambda e, r, view=view: (
                run(e, r, views=(View(view=view),))
                .readout(View(view=view))
                .to_frame(backend="polars")
            )
        )
    out["view.triggered"] = with_binding(
        lambda e, r: (
            run(e, r, views=(View(view="switchback", population="triggered"),))
            .readout()
            .to_frame(backend="polars")
        )
    )
    out["run_decision_method"] = with_binding(
        lambda e, r: (
            run(e, r, decision_method=Method.cuped(covariates="forecast"))
            .readout()
            .to_frame(backend="polars")
        )
    )
    return out


@call(
    "read.portable_and_tables", "Portable readout JSON, summary columns and increment.tables rows"
)
def _() -> Any:
    from increment.tables import contrast_results_to_readout

    out = {}
    for name, binding in (("two_arm", _two_metric_binding), ("several_arms", _several_binding)):
        experiment, reader = binding()
        with reader:
            result = run(experiment, reader)
            readout = result.readout()
            out[name] = {
                "portable": attempt(readout.model_dump_json),
                "summary": attempt(
                    lambda: result.to_frame(backend="polars", columns="summary")  # noqa: B023
                ),
                "selected": attempt(
                    lambda: result.to_frame(  # noqa: B023
                        backend="pandas", columns=["metric", "treatment_group", "estimate", "dof"]
                    )
                ),
                "table_rows": attempt(lambda: contrast_results_to_readout(readout)),  # noqa: B023
                "cells": attempt(readout.as_cells),
            }
    return out


@call("read.rendered_text", "increment.render text, brief and full (this call pins wording)")
def _() -> Any:
    from increment import render

    few = fixed_count(3, {"B": 1, "C": 1}, "shared_block", washout=0, observation=1)

    def few_repeats() -> tuple[Any, Any]:
        return from_switchback_frame(
            pl.DataFrame(
                rows_for(
                    few,
                    shuffled(4, 10, ("A", "B", "C"), seed=23, shared=True),
                    {"B": 2.0, "C": -1.0},
                )
            ),
            **ROLES,
            metrics=[SALES],
            identification=Randomized(control_group="A"),
            assignment=few,
        )

    out = {}
    for name, binding in (("two_arm", _two_metric_binding), ("few_repeats", few_repeats)):
        experiment, reader = binding()
        with reader:
            result = run(experiment, reader)
            for audience in ("brief", "full"):
                out[f"{name}.{audience}"] = attempt(
                    lambda audience=audience, result=result: render(
                        result, audience=audience
                    ).splitlines()
                )
    return out


# --------------------------------------------------------------------------------------
# Unobserved responses, sparse events and metric edge cases
# --------------------------------------------------------------------------------------


def _logged(carryover: int = 1) -> tuple[Any, pl.DataFrame, pl.DataFrame]:
    """A two-store log with one washout and ``carryover`` discarded steps, then one retained."""
    assignment = independent(0.5, washout=1, observation=1 + carryover, carryover=carryover)
    log = pl.DataFrame(
        [
            {
                "unit": unit,
                "cycle": c,
                "period": p,
                "group": ("control", "treatment")[(u + c + p) % 2],
            }
            for u, unit in enumerate(("a", "b", "c"))
            for c in range(4)
            for p in range(2)
        ]
    )
    steps = pl.DataFrame({"step": list(range(2 + carryover))})
    observed = (
        log.join(steps, how="cross")
        .with_columns(
            orders=pl.when(pl.col("group") == "treatment")
            .then(2 + pl.col("cycle") + 2 * (pl.col("unit") == "b"))
            .otherwise(pl.col("cycle") % 2),
            visits=3
            + pl.col("cycle")
            + pl.col("period")
            + ((pl.col("unit") == "b") & (pl.col("group") == "treatment")).cast(pl.Int64),
        )
        .with_columns(ordered=(pl.col("orders") > 0).cast(pl.Int64))
    )
    return assignment, log, observed


def _log_schedule(log: pl.DataFrame, *events: str, units: tuple[str, ...] = ("a", "b", "c")) -> Any:
    return SwitchbackObservationSchedule(
        assignments=log, units=units, cycles=4, complete_event_metrics=events
    )


@call("missing.sparse_events_as_zero", "Complete event feed: absent rows count as zero orders")
def _() -> Any:
    assignment, log, observed = _logged()
    events = MetricSpec(name="events", value_column="orders", missing="zero")
    converted = MetricSpec(
        name="any_order", value_column="ordered", type="conversion", missing="zero"
    )
    retained = observed.filter((pl.col("step") == 2) & (pl.col("orders") != 0)).reverse()
    return {
        "sparse": analyze(
            retained,
            **ROLES,
            metrics=[events, converted],
            identification=HALF,
            assignment=assignment,
            schedule=_log_schedule(log, "events", "any_order"),
            reading={"pilots": ("events",)},
        ),
        "dense": analyze(
            observed,
            **ROLES,
            metrics=[MetricSpec(name="events", value_column="orders")],
            identification=HALF,
            assignment=assignment,
            schedule=_log_schedule(log),
        ),
    }


@call("missing.unobserved_response", "Logged arm, missing retained responses: unavailable rows")
def _() -> Any:
    assignment, log, observed = _logged()
    metrics = [
        MetricSpec(name="orders"),
        MetricSpec(name="per_visit", type="ratio", numerator="orders", denominator="visits"),
        MetricSpec(name="visits"),
    ]
    losses = {
        "last_cycle": observed.filter(pl.col("cycle") < 3),
        "retained_step": observed.filter(pl.col("step") != 2),
        "null_orders": observed.with_columns(
            orders=pl.when((pl.col("unit") == "b") & (pl.col("cycle") == 1))
            .then(None)
            .otherwise(pl.col("orders"))
        ),
    }
    return {
        name: analyze(
            rows.reverse(),
            **ROLES,
            metrics=metrics,
            identification=HALF,
            assignment=assignment,
            schedule=_log_schedule(log),
            reading={"pilots": ("orders", "visits"), "cells": name == "null_orders"},
        )
        for name, rows in losses.items()
    }


def _three_arm_logged() -> tuple[Any, pl.DataFrame]:
    assignment = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle", washout=1, observation=1)
    arms = shuffled(4, 14, ("A", "A", "B", "B", "C", "C"), seed=41, shared=False)
    return assignment, pl.DataFrame(rows_for(assignment, arms, {"B": 2.0, "C": -1.0}))


@call("missing.several_arms_unobserved_arm", "Three arms: a null response loses only its pairs")
def _() -> Any:
    assignment, frame = _three_arm_logged()
    out = {}
    for name, period in (("first", 0), ("second", 1)):
        missing = (pl.col("unit") == "u00") & (pl.col("cycle") == 3) & (pl.col("period") == period)
        nulled = frame.with_columns(
            other=pl.when(missing).then(None).otherwise(pl.col("sales")),
            visits=pl.when(missing).then(None).otherwise(pl.col("visits")),
        )
        out[name] = {
            "arm": nulled.filter(missing)["group"].unique().to_list(),
            "analysis": analyze(
                nulled,
                **ROLES,
                metrics=[SALES, MetricSpec(name="other"), PER_VISIT],
                identification=Randomized(control_group="A"),
                assignment=assignment,
                schedule=SwitchbackObservationSchedule(
                    assignments=frame.select("unit", "cycle", "period", "group").unique(
                        maintain_order=True
                    ),
                    units=tuple(f"u{unit:02d}" for unit in range(4)),
                    cycles=14,
                ),
                reading={"pilots": ("sales", "other")},
            ),
        }
    return out


@call("missing.window_several_arms_unobserved", "Window coin, three arms: unobserved arm's pair")
def _() -> Any:
    assignment = coin({"B": 0.25, "C": 0.25}, "unit_cycle", washout=0, observation=1)
    arms = flips(5, 40, {"B": 0.25, "C": 0.25}, control="A", shared=False)
    frame = pl.DataFrame(rows_for(assignment, arms, {"B": 1.5, "C": -1.0}))
    log = frame.select("unit", "cycle", "period", "group")
    out = {}
    for dropped in ("C", "A"):
        out[dropped] = analyze(
            frame.with_columns(
                sales=pl.when(pl.col("group") == dropped).then(None).otherwise(pl.col("sales"))
            ),
            **ROLES,
            metrics=[SALES, CONVERTED],
            identification=Randomized(control_group="A"),
            assignment=assignment,
            schedule=SwitchbackObservationSchedule(
                assignments=log, units=tuple(f"u{unit:02d}" for unit in range(5)), cycles=40
            ),
            reading={"pilots": ("sales",)},
        )
    return out


@call("missing.forecast_gap", "A missing forecast withholds only the metrics that use it")
def _() -> Any:
    assignment, rows = _paired_frame()
    observations, forecasts = split(rows)
    gap = (pl.col("unit") == "u01") & (pl.col("cycle") == 1) & (pl.col("period") == 0)
    forecasts = forecasts.with_columns(
        partial=pl.when(gap).then(None).otherwise(pl.col("forecast"))
    ).reverse()
    partial = MetricSpec(
        name="partial_sales",
        value_column="sales",
        decision_method=Method.cuped(covariates="partial"),
    )
    return analyze(
        observations,
        **ROLES,
        metrics=[SALES, ADJUSTED, partial],
        identification=HALF,
        assignment=assignment,
        plan=AnalysisPlan(primary=["sales", "adjusted_sales", "partial_sales"]),
        pre_assignment_forecasts=forecasts,
        reading={"pilots": ("partial_sales",)},
    )


@call("missing.several_arms_forecast_gap", "Three arms: a forecast gap in one arm's period")
def _() -> Any:
    assignment, frame = _three_arm_logged()
    observations, forecasts = split(frame.to_dicts())
    arm = frame.filter(
        (pl.col("unit") == "u00") & (pl.col("cycle") == 3) & (pl.col("period") == 0)
    )["group"][0]
    gap = (pl.col("unit") == "u00") & (pl.col("cycle") == 3) & (pl.col("period") == 0)
    return {
        "arm": arm,
        "analysis": analyze(
            observations,
            **ROLES,
            metrics=[SALES, ADJUSTED],
            identification=Randomized(control_group="A"),
            assignment=assignment,
            pre_assignment_forecasts=forecasts.with_columns(
                forecast=pl.when(gap).then(None).otherwise(pl.col("forecast"))
            ),
        ),
    }


@call("metric.zero_and_weak_denominators", "Ratio with a zero or weak denominator in one arm")
def _() -> Any:
    out = {}
    laws = {
        "independent": (independent(0.5), paired_orders(6, 4, shared=False), HALF, "treatment"),
        "window": (
            coin(0.5, "unit_cycle"),
            flips(6, 12, {"treatment": 0.5}, control="control", shared=False),
            allocation(treatment=0.5),
            "treatment",
        ),
        "window_several_arms": (
            coin({"B": 0.25, "C": 0.25}, "unit_cycle"),
            flips(5, 40, {"B": 0.25, "C": 0.25}, control="A", shared=False),
            Randomized(control_group="A"),
            "B",
        ),
    }
    for law, (assignment, arms, design, thin) in laws.items():
        rows = panel_rows(arms, outcomes(retained=range(1)), steps=1)
        for name, denominator in (
            ("zero", lambda row, thin=thin: 0 if row["group"] == thin else row["visits"]),
            (
                "weak",
                lambda row, thin=thin: (
                    int(row["cycle"] == 0 and row["unit"] == "u00")
                    if row["group"] == thin
                    else row["visits"]
                ),
            ),
        ):
            frame = pl.DataFrame([{**row, "visits": denominator(row)} for row in rows])
            out[f"{law}.{name}"] = analyze(
                frame.drop("forecast"),
                **ROLES,
                metrics=[SALES, PER_VISIT],
                identification=design,
                assignment=assignment,
                plan=AnalysisPlan(primary=["sales", "revenue_per_visit"]),
                reading={"pilots": ("revenue_per_visit",)},
            )
    return out


@call("metric.zero_variance", "Constant effect: a point with no standard error or test")
def _() -> Any:
    out = {}
    for name, assignment, shared in (
        ("independent", independent(0.5, washout=1, observation=1), False),
        ("shared", shared_order(0.5, washout=1, observation=1), True),
    ):
        rows = [
            {**row, "value": 10.0 if row["group"] == "treatment" else 5.0}
            for row in panel_rows(
                paired_orders(4, 4, shared=shared, flip=2), lambda *_: {}, steps=2
            )
        ]
        out[name] = analyze(
            pl.DataFrame(rows),
            **ROLES,
            metrics={"value": "mean"},
            identification=HALF,
            assignment=assignment,
            reading={"cells": True, "pilots": ("value",)},
        )
    return out


@call("metric.large_integers", "Neighbouring integers above 2**53 keep exact totals")
def _() -> Any:
    offset = 2**53
    out = {}
    for name, assignment, shared in (
        ("independent", independent(0.75), False),
        ("shared", shared_order(0.5), True),
        ("fixed_count", fixed_count(3, 1, "unit_cycle"), False),
    ):
        if name == "fixed_count":
            arms = shuffled(5, 4, ("control", "control", "treatment"), seed=51, shared=False)
            design = allocation(treatment=1 / 3)
        else:
            arms, design = paired_orders(5, 4, shared=shared, flip=2 if shared else 4), HALF
        rows = panel_rows(
            arms,
            lambda u, c, p, s, arm: {
                "count": offset + u + 2 * c + p + 3 * (arm == "treatment"),
                "base": offset + 1 + u,
            },
            steps=1,
        )
        out[name] = analyze(
            pl.DataFrame(rows),
            **ROLES,
            metrics=[
                MetricSpec(name="count"),
                MetricSpec(name="share", type="ratio", numerator="count", denominator="base"),
            ],
            identification=design,
            assignment=assignment,
            reading={"pilots": ("count",)},
        )
    return out


@call("metric.fractions_and_decimals", "Decimal and float outcomes on the dense route")
def _() -> Any:
    assignment = independent(0.5, washout=0, observation=2)
    rows = panel_rows(
        paired_orders(5, 4, shared=False),
        lambda u, c, p, s, arm: {
            "amount": Decimal(10 + u + c) / Decimal(8)
            + Decimal(arm == "treatment") / Decimal(4)
            + Decimal(str(round(jitter(u, c, p, s), 2))),
            "tenth": 0.1 * (1 + u + c + p + s) + 0.3 * (arm == "treatment"),
            "flag": (u + c + p + s) % 3 == 0 or arm == "treatment",
        },
        steps=2,
    )
    return analyze(
        pl.DataFrame(rows),
        **ROLES,
        metrics=[
            MetricSpec(name="amount"),
            MetricSpec(name="tenth"),
            MetricSpec(name="flag", type="conversion"),
        ],
        identification=HALF,
        assignment=assignment,
        reading={"pilots": ("amount", "tenth", "flag")},
    )


def _ct_tc(values: Mapping[str, list[tuple[str, tuple[Any, ...]]]]) -> pl.DataFrame:
    """One retained step per period from ``unit -> [(arm letters, values), ...]``."""
    return pl.DataFrame(
        [
            {
                "unit": unit,
                "cycle": cycle,
                "period": period,
                "step": 0,
                "group": "treatment" if letter == "T" else "control",
                "value": value,
            }
            for unit, cycles in values.items()
            for cycle, (letters, cells) in enumerate(cycles)
            for period, (letter, value) in enumerate(zip(letters, cells, strict=True))
        ]
    )


@call("metric.numeric_extremes", "Values near overflow: kept where representable, else refused")
def _() -> Any:
    big = 1e308

    def tried(frame: Any, assignment: Any, design: Any = HALF, **options: Any) -> Any:
        binding = {**ROLES, "metrics": {"value": "mean"}, "identification": design, **options}
        return attempt(
            lambda: analyze(frame, assignment=assignment, reading={"pilots": ("value",)}, **binding)
        )

    alternating = {
        f"u{u}": [("CT" if (u + c) % 2 else "TC", (0.0, 0.0)) for c in range(2)] for u in range(4)
    }

    def filled(treated: float, control: float = 0.0) -> pl.DataFrame:
        frame = _ct_tc(alternating)
        return frame.with_columns(
            value=pl.when(pl.col("group") == "treatment").then(treated).otherwise(control)
        )

    one_third = allocation(treatment=1 / 3)
    return {
        "cycle_sum_overflows_mean_kept": tried(filled(big), independent(0.5)),
        "centered_reduction_overflow": tried(
            filled(0.0).with_columns(
                value=pl.when(
                    (pl.col("unit") == "u1") & (pl.col("cycle") == 0) & (pl.col("period") == 1)
                )
                .then(big)
                .otherwise(0.0)
            ),
            independent(0.5),
        ),
        "shared_block_overflow": tried(
            pl.DataFrame(
                panel_rows(
                    paired_orders(2, 4, shared=True, flip=2), lambda *_: {"value": big}, steps=3
                )
            ),
            shared_order(0.5, washout=0, observation=3),
        ),
        "fixed_count_overflow": tried(
            pl.DataFrame(
                panel_rows(
                    {
                        (f"u{u:02d}", c): tuple(
                            "control" if p == c % 5 else "treatment" for p in range(5)
                        )
                        for u in range(2)
                        for c in range(15)
                    },
                    lambda u, c, p, s, arm: {"value": big if arm == "treatment" else 0.0},
                    steps=3,
                )
            ),
            fixed_count(5, 4, "shared_block", washout=0, observation=3),
            allocation(treatment=0.8),
        ),
        "int64_total_exceeds_int64": tried(
            pl.DataFrame(
                panel_rows(
                    paired_orders(3, 2, shared=False, flip=2),
                    lambda u, c, p, s, arm: {"value": 2**62 if arm == "treatment" else u},
                    steps=3,
                )
            ),
            independent(0.5, washout=0, observation=3),
        ),
        "uint64_values": tried(
            pl.DataFrame(
                panel_rows(
                    shuffled(4, 4, ("control", "control", "treatment"), seed=72, shared=False),
                    lambda u, c, p, s, arm: {"value": 2**63 + u + 2 * c + 5 * (arm == "treatment")},
                    steps=1,
                ),
                schema_overrides={"value": pl.UInt64},
            ),
            fixed_count(3, 1, "unit_cycle"),
            one_third,
        ),
        "control_level_unrepresentable_p20": tried(
            _ct_tc({"a": [("CT", (big, big))], "b": [("CT", (big, big))]}), independent(0.2)
        ),
        "control_level_opposite_signs": tried(
            _ct_tc({"a": [("CT", (big, big))], "b": [("TC", (-big, -big))]}), independent(0.5)
        ),
        "fixed_count_control_opposite_signs": tried(
            _ct_tc(
                {
                    "a": [
                        ("TCC", (big, big, big)),
                        ("CTC", (big, big, big)),
                        ("CCT", (big, big, big)),
                    ],
                    "b": [
                        ("CCT", (-big, -big, -big)),
                        ("TCC", (-big, -big, -big)),
                        ("CTC", (-big, -big, -big)),
                    ],
                }
            ),
            fixed_count(3, 1, "unit_cycle"),
            one_third,
        ),
        "tiny_probability_ct": tried(
            _ct_tc({f"u{u}": [("TC", (1.0 + u, 2.0))] for u in range(3)}), independent(1e-300)
        ),
    }


@call("metric.degenerate_fits", "Ratio and forecast fits with no spread, rank or replicates")
def _() -> Any:
    out: dict[str, Any] = {}
    dense = independent(0.5)
    window_law = coin(0.5, "unit_cycle")
    lone = coin(0.5, "shared_block")
    dense_arms = paired_orders(6, 2, shared=False, flip=2)
    window_arms = flips(4, 12, {"treatment": 0.5}, control="control", shared=False)
    lone_arms = {("u00", w): (("treatment",) if w in (0, 5) else ("control",)) for w in range(8)}
    laws = {
        "dense": (dense, dense_arms, HALF),
        "window": (window_law, window_arms, allocation(treatment=0.5)),
        "lone_window_series": (lone, lone_arms, allocation(treatment=0.5)),
    }
    shapes: dict[str, Callable[[int, int, int, str], dict[str, Any]]] = {
        "constant_ratio": lambda u, c, p, arm: {
            "y": 2 * (3 + u + c),
            "d": 3 + u + c,
            "f": float(u + c + p),
        },
        "control_zero_denominator": lambda u, c, p, arm: {
            "y": 2 + u + c,
            "d": int(arm == "treatment") * (1 + c),
            "f": float(u + c),
        },
        "constant_forecast": lambda u, c, p, arm: {
            "y": 2 + u + c + 3 * (arm == "treatment") + (u * c) % 3,
            "d": 3 + u + c + p,
            "f": 5.0,
        },
        "perfect_forecast_fit": lambda u, c, p, arm: {
            "y": 2.0 * (1 + u + 2 * c + p) + 3 * (arm == "treatment"),
            "d": 3 + u + c + p,
            "f": float(1 + u + 2 * c + p),
        },
        "one_informative_forecast": lambda u, c, p, arm: {
            "y": 2 + u + c + 3 * (arm == "treatment") + (u * c) % 3,
            "d": 3 + u + c + p,
            "f": 5.0 + float(u == 0 and c == 0 and p == 1),
        },
    }
    for law, (assignment, arms, design) in laws.items():
        for name, shape in shapes.items():
            rows = panel_rows(
                arms, lambda u, c, p, s, arm, shape=shape: shape(u, c, p, arm), steps=1
            )
            frame = pl.DataFrame(rows)
            forecasts = frame.select(
                "unit",
                "cycle",
                "period",
                pl.col("f").alias("forecast"),
                forecast_at=pl.lit(date(2025, 1, 1)),
                assigned_at=pl.lit(date(2025, 1, 2)),
            )
            out[f"{law}.{name}"] = attempt(
                lambda frame=frame, forecasts=forecasts, assignment=assignment, design=design: (
                    analyze(
                        frame.drop("f"),
                        **ROLES,
                        metrics=[
                            MetricSpec(name="rate", type="ratio", numerator="y", denominator="d"),
                            MetricSpec(
                                name="adjusted",
                                value_column="y",
                                decision_method=Method.cuped(covariates="forecast"),
                            ),
                        ],
                        identification=design,
                        assignment=assignment,
                        pre_assignment_forecasts=forecasts,
                    )
                )
            )
    two_units = pl.DataFrame(
        panel_rows(
            paired_orders(2, 2, shared=False, flip=2),
            lambda u, c, p, s, arm: {
                "y": 2 + u + c + 3 * (arm == "treatment"),
                "f": float(u + c + p),
            },
            steps=1,
        )
    )
    out["dense.two_units_adjusted"] = attempt(
        lambda: analyze(
            two_units.drop("f"),
            **ROLES,
            metrics=[
                MetricSpec(
                    name="adjusted",
                    value_column="y",
                    decision_method=Method.cuped(covariates="forecast"),
                )
            ],
            identification=HALF,
            assignment=dense,
            pre_assignment_forecasts=two_units.select(
                "unit",
                "cycle",
                "period",
                pl.col("f").alias("forecast"),
                forecast_at=pl.lit(date(2025, 1, 1)),
                assigned_at=pl.lit(date(2025, 1, 2)),
            ),
        )
    )
    return out


@call("missing.window_forecast_gap", "Window coin: a forecast gap, two arms and several arms")
def _() -> Any:
    out = {}
    for name, probability, labels, control, design in (
        ("two_arm", 0.5, {"treatment": 0.5}, "control", allocation(treatment=0.5)),
        (
            "several_arms",
            {"B": 0.25, "C": 0.25},
            {"B": 0.25, "C": 0.25},
            "A",
            Randomized(control_group="A"),
        ),
    ):
        assignment = coin(probability, "unit_cycle")
        arms = flips(5, 40, labels, control=control, shared=False)
        observations, forecasts = split(
            rows_for(assignment, arms, {"B": 1.5, "C": -1.0, "treatment": 2.0})
        )
        last = "C" if name == "several_arms" else "treatment"
        cycle = next(c for (unit, c), (arm,) in arms.items() if unit == "u01" and arm == last)
        gap = (pl.col("unit") == "u01") & (pl.col("cycle") == cycle)
        out[name] = analyze(
            observations,
            **ROLES,
            metrics=[SALES, ADJUSTED],
            identification=design,
            assignment=assignment,
            pre_assignment_forecasts=forecasts.with_columns(
                forecast=pl.when(gap).then(None).otherwise(pl.col("forecast"))
            ),
        )
    return out


@call("schedule.roster_and_row_order", "A reordered roster, log and rows give the same results")
def _() -> Any:
    out = {}
    for name, assignment, arms, design in (
        ("independent", independent(0.5), paired_orders(4, 4, shared=False), HALF),
        (
            "fixed_count",
            fixed_count(3, 1, "unit_cycle"),
            shuffled(4, 6, ("control", "control", "treatment"), seed=81, shared=False),
            allocation(treatment=1 / 3),
        ),
        (
            "several_arms",
            fixed_count(3, {"B": 1, "C": 1}, "unit_cycle"),
            shuffled(4, 14, ("A", "B", "C"), seed=82, shared=False),
            Randomized(control_group="A"),
        ),
    ):
        rows = panel_rows(
            arms, outcomes({"treatment": 2.0, "B": 2.0, "C": -1.0}, retained=range(1)), steps=1
        )
        observations, forecasts = split(rows)
        log = observations.select("unit", "cycle", "period", "group")
        for order, units, data, logged in (
            ("sorted", ("u00", "u01", "u02", "u03"), observations, log),
            ("reversed", ("u03", "u01", "u00", "u02"), observations.reverse(), log.reverse()),
        ):
            out[f"{name}.{order}"] = analyze(
                data.drop("group") if order == "reversed" else data,
                **ROLES,
                metrics=FULL,
                identification=design,
                assignment=assignment,
                pre_assignment_forecasts=forecasts.reverse() if order == "reversed" else forecasts,
                schedule=SwitchbackObservationSchedule(
                    assignments=logged, units=units, cycles=len(arms) // 4
                ),
                reading={"pilots": ("sales", "converted")},
            )
    return out


@call("schedule.pandas_and_pyarrow_logs", "Sparse events aligned to a log on pandas and pyarrow")
def _() -> Any:
    assignment, log, observed = _logged()
    out = {}
    events = MetricSpec(name="events", value_column="orders", missing="zero")
    flag = MetricSpec(name="any_order", value_column="has_order", type="conversion", missing="zero")
    sparse = (
        observed.filter((pl.col("step") == 2) & (pl.col("orders") != 0))
        .with_columns(orders=pl.col("orders") + 2**53, has_order=pl.lit(True))
        .drop("ordered")
    )
    for backend, convert in (
        ("pandas", pl.DataFrame.to_pandas),
        ("pyarrow", pl.DataFrame.to_arrow),
    ):
        out[backend] = analyze(
            convert(sparse),
            **ROLES,
            metrics=[events, flag],
            identification=HALF,
            assignment=assignment,
            schedule=SwitchbackObservationSchedule(
                assignments=convert(log),
                units=("a", "b", "c"),
                cycles=4,
                complete_event_metrics=("events", "any_order"),
            ),
            reading={"backend": backend},
        )
    out["null_payload_pyarrow"] = analyze(
        observed.with_columns(orders=pl.lit(None, dtype=pl.Null)).to_arrow(),
        **ROLES,
        metrics=[MetricSpec(name="orders"), MetricSpec(name="visits")],
        identification=HALF,
        assignment=assignment,
        schedule=_log_schedule(log),
    )
    return out


# --------------------------------------------------------------------------------------
# Calendars: timestamped events placed on declared steps
# --------------------------------------------------------------------------------------

START = datetime(2026, 3, 2, tzinfo=UTC)
SHOPS = ("a", "b", "c", "d")


def on_calendar(assignment: Any, *, step: timedelta = timedelta(hours=1)) -> Any:
    return assignment.model_copy(update={"calendar": SwitchbackCalendar(start=START, step=step)})


def shop_log(
    arms: Mapping[tuple[str, int], tuple[str, ...]], *, period: bool = True
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"store": unit, "cycle": cycle, **({"period": p} if period else {}), "arm": arm}
            for (unit, cycle), order in arms.items()
            for p, arm in enumerate(order)
        ]
    )


def shop_events(
    assignment: Any, arms: Mapping[tuple[str, int], tuple[str, ...]], effects: Mapping[str, float]
) -> list[dict[str, Any]]:
    """Several events in every scheduled step, washout and burn-out included."""
    width, step = assignment.window.steps_per_period, assignment.calendar.step
    units = sorted({unit for unit, _ in arms})
    events = []
    for (unit, cycle), order in arms.items():
        for period, arm in enumerate(order):
            for index in range(width):
                opened = START + step * ((cycle * len(order) + period) * width + index)
                count = 1 + (units.index(unit) + cycle + period + index) % 3
                for k in range(count + int(effects.get(arm, 0.0))):
                    events.append(
                        {
                            "store": unit,
                            "arm": arm,
                            "at": opened + (step / 8) * k,
                            "orders": 1,
                            "amount": round(4.0 + 0.1 * k + jitter(cycle, period, index, k), 2),
                            "big": k >= 1,
                        }
                    )
    return events


def calendar_binding(
    assignment: Any,
    arms: Mapping[tuple[str, int], tuple[str, ...]],
    *,
    cycles: int,
    complete: bool = True,
    metrics: list[Any] | None = None,
    period: bool = True,
) -> dict[str, Any]:
    policy = "zero" if complete else "error"
    metrics = metrics or [
        MetricSpec(name="orders", missing=policy),
        MetricSpec(name="ordered", type="conversion", value_column="orders", missing=policy),
        MetricSpec(name="amount", missing=policy),
        MetricSpec(name="big_order", type="conversion", value_column="big", missing=policy),
    ]
    return {
        "unit": "store",
        "cycle": "cycle",
        "period": "period" if period else None,
        "group": "arm",
        "timestamp": "at",
        "metrics": metrics,
        "assignment": assignment,
        "schedule": SwitchbackObservationSchedule(
            assignments=shop_log(arms, period=period),
            units=tuple(sorted({unit for unit, _ in arms})),
            cycles=cycles,
            complete_event_metrics=tuple(m.name for m in metrics) if complete else (),
        ),
    }


def _shop_orders(cycles: int = 4) -> dict[tuple[str, int], tuple[str, ...]]:
    orders = paired_orders(len(SHOPS), cycles, shared=False)
    return {(SHOPS[int(unit[1:])], cycle): order for (unit, cycle), order in orders.items()}


@call("calendar.independent_events", "Hourly calendar, washout step, events outside the horizon")
def _() -> Any:
    assignment = on_calendar(independent(0.5, washout=1, observation=2))
    arms = _shop_orders()
    events = shop_events(assignment, arms, {"treatment": 2.0})
    stray = {"arm": "control", "orders": 50, "amount": 1.0, "big": True}
    events += [
        {"store": "a", "at": START - timedelta(minutes=1), **stray},
        {"store": "b", "at": START + timedelta(days=30), **stray},
        {"store": "b", "at": START + timedelta(days=31), **stray},
    ]
    return analyze(
        pl.DataFrame(events).reverse(),
        identification=HALF,
        **calendar_binding(assignment, arms, cycles=4),
        reading={"pilots": ("orders", "ordered"), "cells": True},
    )


@call("calendar.pandas_events", "Same calendar events through pandas, naive UTC timestamps")
def _() -> Any:
    assignment = on_calendar(independent(0.5, washout=1, observation=2))
    arms = _shop_orders()
    frame = pd.DataFrame(shop_events(assignment, arms, {"treatment": 2.0}))
    frame["at"] = frame["at"].dt.tz_localize(None)
    frame["orders"] = frame["orders"].astype("Int64")
    return analyze(
        frame,
        identification=HALF,
        **calendar_binding(assignment, arms, cycles=4),
        reading={"backend": "pandas"},
    )


@call("calendar.pyarrow_events", "Same calendar events through pyarrow, decimal amounts")
def _() -> Any:
    assignment = on_calendar(independent(0.5, washout=1, observation=2))
    arms = _shop_orders()
    events = [
        {**event, "amount": Decimal(str(event["amount"]))}
        for event in shop_events(assignment, arms, {"treatment": 2.0})
    ]
    return analyze(
        pl.DataFrame(events).to_arrow(),
        identification=HALF,
        **calendar_binding(assignment, arms, cycles=4),
        reading={"backend": "pyarrow"},
    )


def _object_events(events: pl.DataFrame, *, hole: bool) -> pd.DataFrame:
    """pandas events whose value columns are Python objects; ``hole`` blanks one step's values."""
    frame = events.to_pandas()
    blank = (frame["store"] == "a") & (frame["at"] < START + timedelta(hours=1))
    for column, cast in (("orders", int), ("amount", float), ("big", bool)):
        values = [cast(value) for value in frame[column]]
        if hole:
            values = [None if gap else value for gap, value in zip(blank, values, strict=True)]
        frame[column] = pd.Series(values, dtype=object)
    return frame


@call("calendar.value_kinds", "Event value types: narrow and huge integers, decimals, NaN, labels")
def _() -> Any:
    assignment = on_calendar(independent(0.5, washout=0, observation=1))
    arms = _shop_orders()
    events = pl.DataFrame(shop_events(assignment, arms, {"treatment": 2.0}))
    binding = calendar_binding(assignment, arms, cycles=4)

    def tried(frame: Any, **changes: Any) -> Any:
        options = {**binding, **changes}
        return attempt(lambda: analyze(frame, identification=HALF, **options))

    as_pandas = events.to_pandas()
    as_pandas["at"] = as_pandas["at"].dt.tz_convert("America/Los_Angeles")
    as_pandas["orders"] = as_pandas["orders"].astype("int32")
    as_pandas["amount"] = [Decimal(str(value)) for value in as_pandas["amount"]]
    categorical = as_pandas.copy()
    categorical["arm"] = categorical["arm"].astype("category")
    first_step = (pl.col("store") == "a") & (pl.col("at") < START + timedelta(hours=1))
    float_flag = [
        MetricSpec(name="orders", missing="zero"),
        MetricSpec(name="amount", missing="zero"),
        MetricSpec(name="spent", type="conversion", value_column="amount", missing="zero"),
    ]
    return {
        "pandas_pacific_int32_decimal": tried(as_pandas, reading={"backend": "pandas"}),
        "pandas_categorical_labels": tried(categorical, reading={"backend": "pandas"}),
        "polars_categorical_labels": tried(events.with_columns(pl.col("arm").cast(pl.Categorical))),
        "pyarrow_dictionary_labels": tried(
            events.with_columns(pl.col("arm").cast(pl.Categorical)).to_arrow(),
            reading={"backend": "pyarrow"},
        ),
        "narrow_integers": tried(
            events.with_columns(pl.col("orders").cast(pl.Int8), big=pl.col("big").cast(pl.UInt32))
        ),
        "pandas_object_columns": tried(
            _object_events(events, hole=False), reading={"backend": "pandas"}
        ),
        "pandas_object_columns_with_gaps": tried(
            _object_events(events, hole=True), reading={"backend": "pandas"}
        ),
        "pandas_object_mixed_kinds": tried(
            _object_events(events, hole=False).assign(
                amount=lambda data: [1 if i % 2 else "x" for i in range(len(data))]
            )
        ),
        "pandas_object_all_missing": tried(
            _object_events(events, hole=False).assign(
                amount=lambda data: pd.Series([None] * len(data), dtype=object)
            )
        ),
        "nan_and_null_events": tried(
            events.with_columns(
                amount=pl.when(first_step).then(float("nan")).otherwise(pl.col("amount")),
                orders=pl.when(first_step).then(None).otherwise(pl.col("orders")),
                big=pl.when(first_step).then(None).otherwise(pl.col("big")),
            )
        ),
        "huge_integers_in_one_step": tried(
            events.with_columns(orders=pl.when(first_step).then(2**61).otherwise(pl.col("orders")))
        ),
        "integer_step_total_overflows": tried(
            events.with_columns(orders=pl.when(first_step).then(2**62).otherwise(pl.col("orders")))
        ),
        "columns_named_like_temporaries": tried(
            events.with_columns(
                __cycle=pl.lit(9),
                __period=pl.lit(9),
                __step=pl.lit(9),
                __rows=pl.lit(1),
                cycle=pl.lit(9),
            ),
            **calendar_binding(
                assignment,
                arms,
                cycles=4,
                metrics=[
                    MetricSpec(name="orders", missing="zero"),
                    MetricSpec(name="rows", value_column="__rows", missing="zero"),
                ],
            ),
        ),
        "conversion_on_float_column": tried(
            events, **calendar_binding(assignment, arms, cycles=4, metrics=float_flag)
        ),
        "conversion_on_text_column": tried(
            events.with_columns(pl.col("amount").cast(pl.String)),
            **calendar_binding(assignment, arms, cycles=4, metrics=float_flag[2:]),
        ),
        "null_group_label": tried(
            events.with_columns(arm=pl.when(first_step).then(None).otherwise(pl.col("arm")))
        ),
        "wrong_group_label": tried(
            events.with_columns(
                arm=pl.when(first_step).then(pl.lit("other")).otherwise(pl.col("arm"))
            )
        ),
    }


@call("calendar.incomplete_feed", "A step with no events: zero if the feed is complete, else lost")
def _() -> Any:
    assignment = on_calendar(independent(0.5, washout=0, observation=1))
    arms = _shop_orders()
    events = pl.DataFrame(shop_events(assignment, arms, {"treatment": 2.0})).filter(
        ~(
            (pl.col("store") == "b")
            & (pl.col("at") >= START + timedelta(hours=1))
            & (pl.col("at") < START + timedelta(hours=2))
        )
    )
    return {
        name: analyze(
            events,
            identification=HALF,
            **calendar_binding(assignment, arms, cycles=4, complete=complete),
        )
        for name, complete in (("complete", True), ("incomplete", False))
    }


@call("calendar.coin_flip_without_period", "Coin per window on a calendar, no period column")
def _() -> Any:
    out = {}
    for grain in ("unit_cycle", "shared_block"):
        assignment = on_calendar(coin(0.5, grain, washout=0, observation=1))
        arms = flips(4, 12, {"treatment": 0.5}, control="control", shared=grain == "shared_block")
        arms = {(SHOPS[int(unit[1:])], cycle): order for (unit, cycle), order in arms.items()}
        out[grain] = analyze(
            pl.DataFrame(shop_events(assignment, arms, {"treatment": 2.0})),
            identification=Randomized(control_group="control"),
            **calendar_binding(assignment, arms, cycles=12, period=False),
        )
    return out


@call("calendar.several_arms_burnout", "Three arms on a 30-minute calendar with burn-out steps")
def _() -> Any:
    assignment = on_calendar(
        fixed_count(3, {"B": 1, "C": 1}, "shared_block", washout=1, observation=1, burnout=1),
        step=timedelta(minutes=30),
    )
    arms = shuffled(4, 14, ("A", "B", "C"), seed=61, shared=True)
    arms = {(SHOPS[int(unit[1:])], cycle): order for (unit, cycle), order in arms.items()}
    return analyze(
        pl.DataFrame(shop_events(assignment, arms, {"B": 2.0, "C": 1.0})),
        identification=Randomized(control_group="A"),
        **calendar_binding(assignment, arms, cycles=14),
        reading={"pilots": ("orders",)},
    )


@call("calendar.forecast_adjusted", "Forecast-adjusted and ratio metrics from calendar events")
def _() -> Any:
    assignment = on_calendar(shared_order(0.5, washout=0, observation=2))
    orders = paired_orders(len(SHOPS), 10, shared=True, flip=2)
    arms = {(SHOPS[int(unit[1:])], cycle): order for (unit, cycle), order in orders.items()}
    forecasts = pl.DataFrame(
        [
            {
                "store": unit,
                "cycle": cycle,
                "period": period,
                "forecast": round(3.0 + SHOPS.index(unit) + jitter(cycle, period, 5), 3),
                "forecast_at": START - timedelta(days=2),
                "assigned_at": START - timedelta(days=1),
            }
            for (unit, cycle), order in arms.items()
            for period in range(len(order))
        ]
    )
    metrics = [
        MetricSpec(name="orders", missing="zero"),
        MetricSpec(
            name="adjusted_orders",
            value_column="orders",
            missing="zero",
            decision_method=Method.cuped(covariates="forecast"),
        ),
        MetricSpec(
            name="amount_per_order",
            type="ratio",
            numerator="amount",
            denominator="orders",
            missing="zero",
        ),
    ]
    return analyze(
        pl.DataFrame(shop_events(assignment, arms, {"treatment": 1.0})),
        identification=HALF,
        pre_assignment_forecasts=forecasts,
        **calendar_binding(assignment, arms, cycles=10, metrics=metrics),
    )


# --------------------------------------------------------------------------------------
# Drawing assignment schedules
# --------------------------------------------------------------------------------------


def _draw(assignment: Any, design: Any, **options: Any) -> Any:
    options.setdefault("units", ("d", "b", "a", "c"))
    options.setdefault("cycles", 6)

    def drawn() -> Any:
        schedule = draw_switchback_schedule(assignment, design, **options)
        return {**_schedule_facts(schedule), "frame_type": type(schedule.assignments).__name__}

    return attempt(drawn)


@call("draw.independent_pandas", "Draw CT/TC orders per unit-cycle at 0.5 into pandas")
def _() -> Any:
    return _draw(independent(0.5), HALF, seed=3, backend="pandas")


@call("draw.shared_order_pyarrow", "Draw one CT/TC order per block at 0.75 into pyarrow")
def _() -> Any:
    return _draw(shared_order(0.75), HALF, seed=4, cycles=16, backend="pyarrow")


@call("draw.fixed_count_laws", "Draw fixed counts: per unit-cycle and per shared block")
def _() -> Any:
    return {
        "unit_cycle": _draw(
            fixed_count(5, 2, "unit_cycle"), allocation(treatment=0.4), seed=5, backend="polars"
        ),
        "shared_block": _draw(
            fixed_count(3, 2, "shared_block"),
            allocation(treatment=2 / 3),
            seed=6,
            cycles=12,
            backend="polars",
        ),
        "default_backend": _draw(
            fixed_count(4, 1, "unit_cycle"), allocation(treatment=0.25), seed=7
        ),
    }


@call("draw.window_laws", "Draw a coin per window: scalar and per-arm, unit and shared")
def _() -> Any:
    return {
        "unit": _draw(
            coin(0.3, "unit_cycle"), allocation(treatment=0.3), seed=8, cycles=20, backend="polars"
        ),
        "shared": _draw(
            coin(0.5, "shared_block"),
            allocation(treatment=0.5),
            seed=9,
            cycles=20,
            backend="polars",
        ),
        "omitted_allocation": _draw(
            coin(0.5, "shared_block"), Randomized(control_group="control"), seed=9, cycles=20
        ),
        "several_unit": _draw(
            coin({"B": 0.25, "C": 0.25}, "unit_cycle"),
            Randomized(control_group="A"),
            seed=10,
            cycles=30,
            backend="polars",
        ),
        "several_shared": _draw(
            coin({"B": 0.3, "C": 0.2}, "shared_block"),
            Randomized(control_group="A"),
            seed=11,
            cycles=40,
            backend="polars",
        ),
    }


@call("draw.several_arms_fixed", "Draw three and four arms; named columns, complete-event metrics")
def _() -> Any:
    return {
        "unit_cycle": _draw(
            fixed_count(6, {"B": 2, "C": 2}, "unit_cycle"),
            Randomized(control_group="A"),
            seed=12,
            cycles=8,
            unit="store",
            cycle="block",
            period="position",
            group="arm",
            complete_event_metrics=("orders",),
            backend="polars",
        ),
        "shared_block": _draw(
            fixed_count(4, {"B": 1, "C": 1, "D": 1}, "shared_block"),
            Randomized(control_group="A"),
            seed=13,
            cycles=14,
            backend="polars",
        ),
    }


@call("draw.calendar_bounds", "Drawn log period bounds on a calendar with washout and burn-out")
def _() -> Any:
    assignment = SwitchbackAssignment(
        periods_per_cycle=3,
        sequence=FixedCountOrder(treated_periods=1, independence_unit="shared_block"),
        window=window(1, 2, 0, 1),
        calendar=SwitchbackCalendar(
            start=datetime(2026, 3, 7, 0, 0, tzinfo=PACIFIC), step=timedelta(hours=6)
        ),
    )
    return _draw(assignment, allocation(treatment=1 / 3), seed=14, cycles=8, backend="polars")


@call("draw.redraws_and_roster_order", "Attempts used on small designs; roster order is ignored")
def _() -> Any:
    attempts = {
        str(seed): attempt(
            lambda seed=seed: (
                draw_switchback_schedule(
                    fixed_count(3, {"B": 1, "C": 1}, "shared_block"),
                    Randomized(control_group="A"),
                    units=("a", "b"),
                    cycles=4,
                    seed=seed,
                    backend="polars",
                ).draw_attempts
            )
        )
        for seed in range(12)
    }
    paired = {
        str(seed): attempt(
            lambda seed=seed: (
                draw_switchback_schedule(
                    independent(0.5), HALF, units=("a", "b"), cycles=1, seed=seed, backend="polars"
                ).draw_attempts
            )
        )
        for seed in range(8)
    }

    def log(units: tuple[str, ...]) -> Any:
        schedule = draw_switchback_schedule(
            fixed_count(4, 2, "unit_cycle"),
            allocation(treatment=0.5),
            units=units,
            cycles=3,
            seed=15,
            backend="polars",
        )
        return schedule.assignments.sort("unit", "cycle", "period")

    return {
        "several_arm_attempts": attempts,
        "paired_attempts": paired,
        "roster_abc": log(("a", "b", "c")),
        "roster_cab": log(("c", "a", "b")),
        "roster_with_d": log(("a", "b", "c", "d")).filter(pl.col("unit") != "d"),
    }


@call("draw.analyze_drawn_windows", "Draw a coin schedule, then bind with roles from the draw")
def _() -> Any:
    assignment = coin({"B": 0.25, "C": 0.25}, "unit_cycle")
    schedule = draw_switchback_schedule(
        assignment,
        Randomized(control_group="A"),
        units=("n", "s", "e", "w"),
        cycles=60,
        seed=16,
        backend="polars",
    )
    shift = {"A": 0.0, "B": 1.0, "C": -0.5}
    rows = [
        {
            "unit": row["unit"],
            "cycle": row["cycle"],
            "sales": 5.0 + shift[row["group"]] + jitter(row["cycle"], ord(row["unit"])),
        }
        for row in schedule.assignments.iter_rows(named=True)
    ]
    return {
        "attempts": schedule.draw_attempts,
        "analysis": analyze(pl.DataFrame(rows), metrics=[SALES], schedule=schedule),
    }


# --------------------------------------------------------------------------------------
# Refused requests: the error class, code and structured context, never the message
# --------------------------------------------------------------------------------------


def bound(frame: Any, **binding: Any) -> str:
    """Bind and close: a request that should refuse records ``accepted`` if it did not."""
    _, reader = from_switchback_frame(frame, **binding)
    reader.close()
    return "accepted"


def refusing(edit: Callable[[list[dict[str, Any]]], Any] | None = None, **changes: Any) -> Any:
    """The independent-order frame with its rows edited or its binding changed."""
    assignment, rows = _paired_frame()
    rows = [{k: v for k, v in row.items() if k != "forecast"} for row in rows]
    edited = edit(rows) if edit is not None else None
    frame = edited if edited is not None else pl.DataFrame(rows)
    binding = {
        **ROLES,
        "metrics": [SALES],
        "identification": HALF,
        "assignment": assignment,
        **changes,
    }
    return attempt(lambda: bound(frame, **binding))


def _panel_refusal(**changes: Any) -> Any:
    assignment, rows = _paired_frame()
    options = {
        **ROLES,
        "metrics": [SALES],
        "identification": HALF,
        "assignment": assignment,
        **changes,
    }
    return attempt(lambda: type(from_switchback_panel(split(rows)[0], **options)).__name__)


def _window_labels(relabel: Callable[[str, int], Any]) -> Any:
    """A coin-flip frame bound without an allocation after relabelling its group column."""
    assignment = coin(0.5, "unit_cycle")
    rows = rows_for(assignment, flips(4, 12, {"treatment": 0.5}, control="control", shared=False))
    frame = pl.DataFrame(
        [
            {**{k: v for k, v in row.items() if k != "forecast"}, "group": relabel(row["group"], i)}
            for i, row in enumerate(rows)
        ]
    )
    return attempt(
        lambda: bound(
            frame,
            **ROLES,
            metrics=[SALES],
            identification=Randomized(control_group="control"),
            assignment=assignment,
        )
    )


def _normal_prior() -> Any:
    from increment.estimators import Normal

    return Normal(mu=0.0, sigma=1.0)


def _set(index: int, **values: Any) -> Callable[[list[dict[str, Any]]], None]:
    def edit(rows: list[dict[str, Any]]) -> None:
        rows[index].update(values)

    return edit


@call("refuse.declarations", "Wrong assignment or identification types and labels")
def _() -> Any:
    return {
        "parallel_assignment": refusing(assignment=ParallelAssignment()),
        "identification_object": refusing(identification=object()),
        "unequal_allocation": refusing(
            identification=Randomized(
                control_group="control", allocation={"control": 0.4, "treatment": 0.6}
            )
        ),
        "omitted_allocation": refusing(identification=Randomized(control_group="control")),
        "control_not_in_frame": refusing(
            identification=Randomized(control_group="ctl", allocation={"ctl": 0.5, "trt": 0.5})
        ),
        "three_labels": refusing(
            identification=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.25, "other": 0.25},
            )
        ),
        "no_identification": refusing(identification=None),
        "no_assignment": refusing(assignment=None),
        "missing_unit_role": refusing(unit=None),
        "independent_three_periods": attempt(
            lambda: refusing(
                assignment=SwitchbackAssignment(
                    periods_per_cycle=3,
                    sequence=IndependentBernoulliOrder(probability_ct=0.5),
                    window=window(1, 2),
                )
            )
        ),
        "window_two_periods": attempt(
            lambda: refusing(
                assignment=SwitchbackAssignment(
                    periods_per_cycle=2,
                    sequence=BernoulliWindowOrder(
                        probability_treated=0.5, independence_unit="unit_cycle"
                    ),
                    window=window(1, 2),
                )
            )
        ),
        "window_omitted_allocation_two_labels": _window_labels(
            lambda arm, index: ("B", "C")[index % 2] if arm == "treatment" else arm
        ),
        "window_omitted_allocation_null_label": _window_labels(
            lambda arm, index: None if index == 3 else arm
        ),
        "window_omitted_allocation_no_treatment": _window_labels(lambda arm, index: "control"),
        "unit_tokens_collide": attempt(
            lambda: bound(
                pd.DataFrame(
                    [
                        {**row, "unit": (1, "1", 2, "2")[int(row["unit"][1:]) % 4]}
                        for row in _paired_frame(units=4)[1]
                    ]
                ).drop(columns="forecast"),
                **ROLES,
                metrics=[SALES],
                identification=HALF,
                assignment=_paired_frame()[0],
            )
        ),
        "panel_parallel_assignment": _panel_refusal(assignment=ParallelAssignment()),
        "panel_identification_object": _panel_refusal(identification=object()),
        "panel_missing_zero": _panel_refusal(metrics=[MetricSpec(name="sales", missing="zero")]),
    }


@call("refuse.columns_and_domains", "Missing columns, bad periods and steps, duplicate cells")
def _() -> Any:
    def drop(column: str) -> Callable[[list[dict[str, Any]]], None]:
        def edit(rows: list[dict[str, Any]]) -> None:
            for row in rows:
                del row[column]

        return edit

    return {
        "missing_cycle": refusing(drop("cycle")),
        "missing_metric": refusing(drop("sales")),
        "missing_group": refusing(drop("group")),
        "period_out_of_range": refusing(_set(0, period=2)),
        "negative_step": refusing(_set(0, step=-1)),
        "step_out_of_range": refusing(_set(0, step=7)),
        "fractional_cycle": refusing(_set(0, cycle=0.5)),
        "duplicate_cell": refusing(lambda rows: rows.append(dict(rows[0]))),
        "missing_step_row": refusing(lambda rows: rows.pop(0) and None),
        "conflicting_arm": refusing(
            lambda rows: rows[1].update(
                group="control" if rows[1]["group"] == "treatment" else "treatment"
            )
        ),
        "third_arm": refusing(_set(0, group="other")),
        "empty_label": refusing(_set(0, group="")),
        "null_label": refusing(_set(0, group=None)),
        "metric_named_like_axis": refusing(
            metrics=[MetricSpec(name="value", value_column="cycle")]
        ),
        "empty_frame": refusing(lambda rows: pl.DataFrame(rows).clear()),
    }


@call("refuse.values", "Null, non-finite, non-numeric, non-binary and overflowing outcomes")
def _() -> Any:
    huge = 1.7e308
    return {
        "null_metric": refusing(_set(1, sales=None)),
        "infinite_metric": refusing(_set(1, sales=float("inf"))),
        "nan_metric": refusing(_set(1, sales=float("nan"))),
        "text_metric": attempt(
            lambda: analyze(
                split(_paired_frame()[1])[0].with_columns(pl.col("sales").cast(pl.String)),
                **ROLES,
                metrics=[SALES],
                identification=HALF,
                assignment=_paired_frame()[0],
            )
        ),
        "non_binary_conversion": refusing(
            metrics=[MetricSpec(name="visits", type="conversion")],
        ),
        "sum_overflow": refusing(
            lambda rows: [row.update(sales=huge) for row in rows if row["unit"] == "u00"] and None
        ),
        "ratio_text_denominator": refusing(
            lambda rows: pl.DataFrame(rows).with_columns(pl.col("visits").cast(pl.String)),
            metrics=[PER_VISIT],
        ),
        "null_in_washout_step": refusing(_set(0, sales=None)),
        "ratio_null_denominator": refusing(_set(1, visits=None), metrics=[PER_VISIT]),
        "ratio_infinite_numerator": refusing(_set(1, revenue=float("inf")), metrics=[PER_VISIT]),
    }


@call("refuse.units_and_schedules", "Too few units, implausible or inconsistent realized orders")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=1)
    shared = shared_order(0.5, washout=1, observation=1)
    all_ct = {(f"u{u:02d}", c): ("control", "treatment") for u in range(80) for c in range(4)}
    few_ct = {(f"u{u:02d}", c): ("control", "treatment") for u in range(3) for c in range(2)}

    def tried(law: Any, arms: Any, design: Any = HALF) -> Any:
        frame = pl.DataFrame(rows_for(law, arms)).drop("forecast")
        return attempt(
            lambda: bound(frame, **ROLES, metrics=[SALES], identification=design, assignment=law)
        )

    return {
        "one_unit": refusing(
            lambda rows: pl.DataFrame([row for row in rows if row["unit"] == "u00"])
        ),
        "implausible_split": tried(assignment, all_ct),
        "same_order_few_draws": attempt(
            lambda: analyze(
                pl.DataFrame(rows_for(assignment, few_ct)).drop("forecast"),
                **ROLES,
                metrics=[SALES],
                identification=HALF,
                assignment=assignment,
            )
        ),
        "shared_all_same_order": tried(shared, few_ct),
        "shared_orders_disagree": tried(shared, paired_orders(3, 6, shared=False)),
        "unequal_cycles": refusing(
            lambda rows: pl.DataFrame(
                [row for row in rows if not (row["unit"] == "u00" and row["cycle"] == 3)]
            )
        ),
        "fixed_count_wrong_count": tried(
            fixed_count(4, 2, "unit_cycle", washout=1, observation=1),
            shuffled(
                5, 6, ("control", "treatment", "treatment", "treatment"), seed=1, shared=False
            ),
            allocation(treatment=0.5),
        ),
        "fixed_count_position_never_treated": tried(
            fixed_count(3, 1, "unit_cycle", washout=1, observation=1),
            {
                (f"u{u:02d}", c): (
                    ("control", "treatment", "control"),
                    ("control", "control", "treatment"),
                )[(u + c) % 2]
                for u in range(4)
                for c in range(6)
            },
            allocation(treatment=1 / 3),
        ),
        "fixed_count_shared_disagree": tried(
            fixed_count(3, 1, "shared_block", washout=1, observation=1),
            shuffled(3, 12, ("control", "control", "treatment"), seed=2, shared=False),
            allocation(treatment=1 / 3),
        ),
        "fixed_count_allocation_mismatch": tried(
            fixed_count(4, 1, "unit_cycle", washout=1, observation=1),
            shuffled(5, 6, ("control", "control", "control", "treatment"), seed=3, shared=False),
            allocation(treatment=0.5),
        ),
        "window_no_unit_kept": tried(
            coin(0.5, "unit_cycle", washout=1, observation=1),
            {
                (f"u{u:02d}", w): (("treatment",) if w == 0 else ("control",))
                for u in range(3)
                for w in range(6)
            },
            allocation(treatment=0.5),
        ),
        "window_shared_disagree": tried(
            coin(0.5, "shared_block", washout=1, observation=1),
            flips(3, 12, {"treatment": 0.5}, control="control", shared=False),
            allocation(treatment=0.5),
        ),
        "window_allocation_mismatch": tried(
            coin(0.3, "unit_cycle", washout=1, observation=1),
            flips(4, 12, {"treatment": 0.3}, control="control", shared=False),
            allocation(treatment=0.5),
        ),
    }


@call("refuse.metric_options", "Metric types, policies and methods a switchback cannot analyse")
def _() -> Any:
    from increment import Winsorization

    cuped = Method.cuped(covariates="forecast")
    return {
        "missing_zero_without_schedule": refusing(
            metrics=[MetricSpec(name="sales", missing="zero")]
        ),
        "missing_skip": refusing(metrics=[MetricSpec(name="sales", missing="skip")]),
        "quantile": refusing(metrics=[MetricSpec(name="sales", type="quantile", quantile=0.5)]),
        "retention": refusing(
            metrics=[MetricSpec(name="sales", type="retention", threshold_days=7)]
        ),
        "winsorization": refusing(
            metrics=[MetricSpec(name="sales", winsorization=Winsorization(upper_value=10.0))]
        ),
        "window_days": refusing(metrics=[MetricSpec(name="sales", window_days=7)]),
        "sensitivity_method": refusing(
            metrics=[MetricSpec(name="sales", sensitivity_methods=(cuped,))]
        ),
        "cuped_without_forecasts": refusing(metrics=[ADJUSTED]),
        "cuped_on_ratio": refusing(
            metrics=[PER_VISIT.model_copy(update={"decision_method": cuped})]
        ),
        "cuped_on_conversion": refusing(
            metrics=[CONVERTED.model_copy(update={"decision_method": cuped})]
        ),
        "prior": attempt(
            lambda: refusing(metrics=[MetricSpec(name="sales", prior=_normal_prior())])
        ),
        "unused_forecasts": attempt(
            lambda: refusing(pre_assignment_forecasts=split(_paired_frame()[1])[1])
        ),
        "cuped_two_covariates": attempt(
            lambda: refusing(
                metrics=[
                    MetricSpec(
                        name="sales",
                        decision_method=Method.cuped(covariates=["forecast", "visits"]),
                    )
                ],
                pre_assignment_forecasts=split(_paired_frame()[1])[1],
            )
        ),
        "cuped_categorical_covariate": attempt(
            lambda: refusing(
                metrics=[
                    MetricSpec(
                        name="sales",
                        decision_method=Method.cuped(
                            covariates=[
                                __import__("increment").CupedCovariate(
                                    name="forecast", kind="categorical"
                                )
                            ]
                        ),
                    )
                ],
                pre_assignment_forecasts=split(_paired_frame()[1])[1],
            )
        ),
        "cuped_covariate_missing_zero": attempt(
            lambda: refusing(
                metrics=[
                    MetricSpec(
                        name="sales",
                        decision_method=Method.cuped(
                            covariates=[
                                __import__("increment").CupedCovariate(
                                    name="forecast", kind="continuous", missing="zero"
                                )
                            ]
                        ),
                    )
                ],
                pre_assignment_forecasts=split(_paired_frame()[1])[1],
            )
        ),
        "cuped_multicovariate": attempt(
            lambda: refusing(
                metrics=[
                    MetricSpec(
                        name="sales",
                        decision_method=Method.cuped_multicovariate(
                            covariates=["forecast", "visits"]
                        ),
                    )
                ],
                pre_assignment_forecasts=split(_paired_frame()[1])[1],
            )
        ),
        "cuped_renamed": attempt(
            lambda: refusing(
                metrics=[
                    MetricSpec(
                        name="sales",
                        decision_method=Method.cuped(covariates="forecast", name="my_cuped"),
                    )
                ],
                pre_assignment_forecasts=split(_paired_frame()[1])[1],
            )
        ),
        "non_cuped_decision_method": attempt(
            lambda: refusing(
                metrics=[MetricSpec(name="sales", decision_method=Method.unadjusted())]
            )
        ),
        "duplicate_metric_names": refusing(metrics=[SALES, SALES]),
        "no_metrics": refusing(metrics=[]),
        "integer_metric_name": refusing(metrics={"sales": "sum"}),
    }


@call("refuse.forecasts", "Forecast tables that are late, incomplete, duplicated or non-numeric")
def _() -> Any:
    assignment, rows = _paired_frame()
    observations, forecasts = split(rows)

    def tried(table: Any) -> Any:
        return attempt(
            lambda: bound(
                observations,
                **ROLES,
                metrics=[ADJUSTED],
                identification=HALF,
                assignment=assignment,
                pre_assignment_forecasts=table,
            )
        )

    first_unit = pl.col("unit") == "u00"
    as_pandas = forecasts.to_pandas()
    as_pandas["forecast_at"] = pd.Series([date(2025, 1, 1)] * len(as_pandas), dtype=object)
    as_pandas["assigned_at"] = pd.to_datetime(as_pandas["assigned_at"])
    return {
        "late": tried(
            forecasts.with_columns(
                forecast_at=pl.when(first_unit)
                .then(pl.col("assigned_at"))
                .otherwise(pl.col("forecast_at"))
            )
        ),
        "missing_timestamp": tried(forecasts.with_columns(forecast_at=pl.lit(None, dtype=pl.Date))),
        "pandas_object_dates": tried(as_pandas),
        "infinite": tried(
            forecasts.with_columns(
                forecast=pl.when(first_unit).then(float("inf")).otherwise(pl.col("forecast"))
            )
        ),
        "duplicate_key": tried(pl.concat([forecasts, forecasts.tail(1)])),
        "absent_key": tried(forecasts.slice(1)),
        "text": tried(forecasts.with_columns(pl.col("forecast").cast(pl.String))),
        "missing_column": tried(forecasts.drop("forecast")),
        "missing_clock_column": tried(forecasts.drop("assigned_at")),
        "extra_unit": tried(
            pl.concat([forecasts, forecasts.head(1).with_columns(unit=pl.lit("zz"))])
        ),
        "period_out_of_range": tried(
            pl.concat(
                [
                    forecasts.slice(1),
                    forecasts.head(1).with_columns(period=pl.lit(9, dtype=pl.Int64)),
                ]
            )
        ),
        "one_key_twice": tried(pl.concat([forecasts.slice(1), forecasts.slice(1, 1)])),
        "nan_is_accepted_as_a_gap": tried(
            forecasts.with_columns(
                forecast=pl.when(first_unit).then(float("nan")).otherwise(pl.col("forecast"))
            )
        ),
        "lazy": tried(forecasts.lazy()),
    }


@call("refuse.plans", "Plans a switchback contrast does not support")
def _() -> Any:
    from increment import ExperimentMetric, InferenceSpec, MethodSpec, MultiplicitySpec

    return {
        "plan_cuped_override": refusing(
            plan=AnalysisPlan(
                primary=ExperimentMetric(
                    metric="sales",
                    decision_method=MethodSpec(name="cuped", variance_reduction="cuped"),
                )
            )
        ),
        "relative_margin": refusing(
            plan=AnalysisPlan(primary=ExperimentMetric(metric="sales", margin=0.1))
        ),
        "secondaries": refusing(plan=AnalysisPlan(secondaries=["sales"])),
        "explicit_q": refusing(plan=AnalysisPlan(q=0.2, primary="sales")),
        "view_multiplicity": refusing(
            plan=AnalysisPlan(
                primary="sales", view_multiplicity=MultiplicitySpec(correction="bonferroni")
            )
        ),
        "always_valid": refusing(
            plan=AnalysisPlan(primary="sales", inference=InferenceSpec(kind="always_valid"))
        ),
        "undeclared_metric": refusing(plan=AnalysisPlan(primary="other")),
    }


@call("refuse.references", "Contrast references outside the law or design they were built for")
def _() -> Any:
    assignment, rows = _paired_frame(0.75, units=8, cycles=2)
    frame = split(rows)[0]

    def tried(reference: Any, law: Any = assignment, data: Any = frame, design: Any = HALF) -> Any:
        return attempt(
            lambda: bound(
                data,
                **ROLES,
                metrics=[SALES],
                identification=design,
                assignment=law,
                contrast_references={"sales": reference},
            )
        )

    shared = shared_order(0.5, washout=1, observation=1)
    window_law = coin(0.5, "unit_cycle", washout=0, observation=1)
    several = fixed_count(3, {"B": 1, "C": 1}, "unit_cycle", washout=1, observation=1)
    several_frame = pl.DataFrame(
        rows_for(several, shuffled(4, 14, ("A", "B", "C"), seed=21, shared=False))
    ).drop("forecast")
    return {
        "envelope_for_fixed_count_law": attempt(
            lambda: _envelope(several, cycles=14, variance=30.0)
        ),
        "envelope_cycle_mismatch": tried(_envelope(assignment, cycles=3, variance=30.0)),
        "envelope_other_assignment": tried(_envelope(independent(0.5), cycles=2, variance=30.0)),
        "envelope_other_metric": attempt(
            lambda: bound(
                frame,
                **ROLES,
                metrics=[SALES, CONVERTED],
                identification=HALF,
                assignment=assignment,
                contrast_references={"converted": _envelope(assignment, cycles=2, variance=30.0)},
            )
        ),
        "undeclared_metric": attempt(
            lambda: bound(
                frame,
                **ROLES,
                metrics=[SALES],
                identification=HALF,
                assignment=assignment,
                contrast_references={"other": UnitCycleTApproximation()},
            )
        ),
        "reference_on_ratio_metric": attempt(
            lambda: bound(
                frame,
                **ROLES,
                metrics=[SALES, PER_VISIT],
                identification=HALF,
                assignment=assignment,
                contrast_references={"revenue_per_visit": UnitCycleTApproximation()},
            )
        ),
        "envelope_on_conversion_metric": attempt(
            lambda: bound(
                frame,
                **ROLES,
                metrics=[SALES, CONVERTED],
                identification=HALF,
                assignment=assignment,
                contrast_references={
                    "converted": _envelope(assignment, cycles=2, variance=30.0, metric="converted")
                },
            )
        ),
        "unit_reference_on_shared_order": tried(
            UnitCycleTApproximation(),
            shared,
            pl.DataFrame(rows_for(shared, paired_orders(3, 10, shared=True, flip=2))).drop(
                "forecast"
            ),
        ),
        "reference_on_window_law": tried(
            UnitCycleTApproximation(),
            window_law,
            pl.DataFrame(
                rows_for(
                    window_law, flips(6, 12, {"treatment": 0.5}, control="control", shared=False)
                )
            ).drop("forecast"),
            allocation(treatment=0.5),
        ),
        "envelope_on_several_arms": tried(
            _envelope(assignment, cycles=14, variance=30.0),
            several,
            several_frame,
            Randomized(control_group="A"),
        ),
        "t_approximation_on_several_arms": tried(
            UnitCycleTApproximation(), several, several_frame, Randomized(control_group="A")
        ),
    }


@call("refuse.roles_and_calendars", "Step, period and timestamp roles; unplaceable event times")
def _() -> Any:
    calendar = on_calendar(independent(0.5, washout=0, observation=1))
    arms = _shop_orders()
    events = pl.DataFrame(shop_events(calendar, arms, {"treatment": 2.0}))
    binding = calendar_binding(calendar, arms, cycles=4)

    def tried(frame: Any = events, **changes: Any) -> Any:
        return attempt(lambda: bound(frame, identification=HALF, **{**binding, **changes}))

    dense = independent(0.5, washout=1, observation=2)
    window_law = coin(0.5, "unit_cycle", washout=1, observation=1)
    return {
        "timestamp_required": tried(timestamp=None),
        "step_with_calendar": tried(events.with_columns(step=pl.lit(0)), step="step"),
        "timestamp_without_calendar": tried(assignment=dense),
        "calendar_without_log": tried(schedule=None),
        "not_a_timestamp": tried(events.with_columns(pl.col("at").cast(pl.String))),
        "null_timestamp": tried(
            events.with_columns(
                at=pl.when(pl.col("store") == "a").then(None).otherwise(pl.col("at"))
            )
        ),
        "no_events_in_horizon": tried(events.with_columns(pl.col("at") + pl.duration(days=400))),
        "missing_metric_column": tried(events.drop("amount")),
        "metric_named_like_role": tried(
            **calendar_binding(
                calendar, arms, cycles=4, metrics=[MetricSpec(name="store", missing="zero")]
            )
        ),
        "text_metric": tried(events.with_columns(pl.col("amount").cast(pl.String))),
        "non_finite_event": tried(
            events.with_columns(
                amount=pl.when(pl.col("store") == "a")
                .then(float("inf"))
                .otherwise(pl.col("amount"))
            )
        ),
        "mixed_group_labels": tried(
            events.with_columns(
                arm=pl.when(pl.int_range(pl.len()) % 2 == 0)
                .then(pl.lit("control"))
                .otherwise(pl.lit("treatment"))
            )
        ),
        "quantile_on_calendar": tried(
            metrics=[MetricSpec(name="amount", type="quantile", quantile=0.5)]
        ),
        "period_required": refusing(period=None),
        "step_required": refusing(step=None),
        "step_required_multi_step_window": attempt(
            lambda: bound(
                pl.DataFrame(
                    rows_for(
                        window_law,
                        flips(4, 12, {"treatment": 0.5}, control="control", shared=False),
                    )
                ).drop("forecast", "step"),
                unit="unit",
                cycle="cycle",
                group="group",
                metrics=[SALES],
                identification=allocation(treatment=0.5),
                assignment=window_law,
            )
        ),
    }


@call("refuse.logged_schedule", "Assignment logs that are incomplete or contradict the rows")
def _() -> Any:
    assignment, log, observed = _logged()

    def tried(rows: Any = observed, **changes: Any) -> Any:
        options = {
            **ROLES,
            "metrics": [MetricSpec(name="orders")],
            "identification": HALF,
            "assignment": assignment,
            "schedule": _log_schedule(log),
            **changes,
        }
        return attempt(lambda: bound(rows, **options))

    first = observed.head(1)
    drawn = draw_switchback_schedule(
        independent(0.5), HALF, units=("north", "south"), cycles=12, seed=29, backend="polars"
    )
    empty = pl.DataFrame(
        schema={
            "unit": pl.String,
            "cycle": pl.Int64,
            "period": pl.Int64,
            "step": pl.Int64,
            "orders": pl.Int64,
        }
    )
    return {
        "log_missing_cycle": tried(schedule=_log_schedule(log.filter(pl.col("cycle") < 3))),
        "log_missing_unit": tried(schedule=_log_schedule(log.filter(pl.col("unit") != "b"))),
        "log_null_arm": tried(
            schedule=_log_schedule(
                log.with_columns(
                    group=pl.when(pl.col("unit") == "a").then(None).otherwise(pl.col("group"))
                )
            )
        ),
        "log_duplicate_cell": tried(schedule=_log_schedule(pl.concat([log, log.head(1)]))),
        "log_empty_arm_label": tried(
            schedule=_log_schedule(
                log.with_columns(
                    group=pl.when(pl.col("unit") == "a").then(pl.lit("")).otherwise(pl.col("group"))
                )
            )
        ),
        "overlapping_roles": tried(cycle="unit"),
        "observation_row_column_taken": attempt(
            lambda: analyze(
                observed.with_columns(__observation_row=pl.col("orders") + 1),
                **ROLES,
                metrics=[
                    MetricSpec(name="orders"),
                    MetricSpec(name="rows", value_column="__observation_row"),
                ],
                identification=HALF,
                assignment=assignment,
                schedule=_log_schedule(log),
            )
        ),
        "log_all_control": tried(
            observed.clear(), schedule=_log_schedule(log.with_columns(group=pl.lit("control")))
        ),
        "log_unit_not_in_roster": tried(schedule=_log_schedule(log, units=("a", "b", "z"))),
        "log_unit_not_text": tried(
            schedule=SwitchbackObservationSchedule(
                assignments=log.with_columns(
                    pl.col("unit").replace_strict({"a": 0, "b": 1, "c": 2})
                ),
                units=("0", "1", "2"),
                cycles=4,
            ),
        ),
        "observation_duplicate": tried(pl.concat([observed, first])),
        "observation_off_schedule": tried(
            pl.concat([observed, first.with_columns(unit=pl.lit("absent"))])
        ),
        "observation_arm_mismatch": tried(
            pl.concat([first.with_columns(group=pl.lit("treatment")), observed.slice(1)])
        ),
        "complete_events_unknown_metric": tried(schedule=_log_schedule(log, "other")),
        "missing_zero_without_coverage": tried(metrics=[MetricSpec(name="orders", missing="zero")]),
        "roster_empty": attempt(
            lambda: SwitchbackObservationSchedule(assignments=log, units=(), cycles=4)
        ),
        "roster_duplicate": attempt(
            lambda: SwitchbackObservationSchedule(assignments=log, units=("a", "a"), cycles=4)
        ),
        "cycles_zero": attempt(
            lambda: SwitchbackObservationSchedule(assignments=log, units=("a", "b", "c"), cycles=0)
        ),
        "lazy_log": tried(
            schedule=SwitchbackObservationSchedule(
                assignments=log.lazy(), units=("a", "b", "c"), cycles=4
            )
        ),
        "drawn_other_assignment": attempt(
            lambda: bound(
                empty,
                step="step",
                metrics=[MetricSpec(name="orders")],
                schedule=drawn,
                assignment=independent(0.8),
            )
        ),
        "drawn_other_identification": attempt(
            lambda: bound(
                empty,
                step="step",
                metrics=[MetricSpec(name="orders")],
                schedule=drawn,
                identification=Randomized(control_group="ctl", allocation={"ctl": 0.5, "trt": 0.5}),
            )
        ),
        "hand_log_needs_assignment": attempt(
            lambda: bound(
                empty,
                **ROLES,
                metrics=[MetricSpec(name="orders")],
                identification=HALF,
                schedule=SwitchbackObservationSchedule(
                    assignments=drawn.assignments, units=("north", "south"), cycles=12
                ),
            )
        ),
        "hand_log_needs_roles": attempt(
            lambda: bound(
                empty,
                step="step",
                metrics=[MetricSpec(name="orders")],
                identification=HALF,
                assignment=independent(0.5),
                schedule=SwitchbackObservationSchedule(
                    assignments=drawn.assignments, units=("north", "south"), cycles=12
                ),
            )
        ),
    }


@call("refuse.several_arms", "Several-arm declarations and schedules that do not fit the law")
def _() -> Any:
    assignment, frame = _three_arm_logged()
    frame = frame.drop("forecast")

    def tried(data: Any = frame, **changes: Any) -> Any:
        options = {
            **ROLES,
            "metrics": [SALES],
            "identification": Randomized(control_group="A"),
            "assignment": assignment,
            **changes,
        }
        return attempt(lambda: bound(data, **options))

    scalar = fixed_count(6, 4, "unit_cycle", washout=1, observation=1)
    from increment import ExperimentMetric, MethodSpec

    return {
        "scalar_count_several_arms": tried(
            assignment=scalar,
            identification=Randomized(
                control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
            ),
        ),
        "allocation_mismatch": tried(
            identification=Randomized(
                control_group="A", allocation={"A": 0.5, "B": 0.25, "C": 0.25}
            )
        ),
        "control_is_a_counted_arm": tried(identification=Randomized(control_group="B")),
        "counts_missing_an_arm": tried(
            assignment=fixed_count(6, {"B": 2}, "unit_cycle", washout=1, observation=1)
        ),
        "broken_quota": tried(
            frame.with_columns(
                group=pl.when(
                    (pl.col("unit") == "u00") & (pl.col("cycle") == 0) & (pl.col("group") == "C")
                )
                .then(pl.lit("B"))
                .otherwise(pl.col("group"))
            )
        ),
        "fourth_label": tried(
            frame.with_columns(
                group=pl.when(
                    (pl.col("unit") == "u00") & (pl.col("cycle") == 0) & (pl.col("group") == "C")
                )
                .then(pl.lit("D"))
                .otherwise(pl.col("group"))
            )
        ),
        "too_little_data": tried(frame.filter((pl.col("unit") == "u00") & (pl.col("cycle") < 1))),
        "secondaries": tried(plan=AnalysisPlan(secondaries=["sales"])),
        "plan_cuped": tried(
            plan=AnalysisPlan(
                primary=ExperimentMetric(
                    metric="sales",
                    decision_method=MethodSpec(name="cuped", variance_reduction="cuped"),
                )
            )
        ),
        "window_one_arm_mapping": attempt(
            lambda: bound(
                pl.DataFrame(
                    rows_for(COIN, flips(4, 12, {"B": 0.5}, control="A", shared=False))
                ).drop("forecast"),
                **ROLES,
                metrics=[SALES],
                identification=Randomized(control_group="A"),
                assignment=coin({"B": 0.5}, "unit_cycle"),
            )
        ),
        "window_shared_arms_disagree": attempt(
            lambda: bound(
                pl.DataFrame(
                    rows_for(COIN, flips(3, 40, {"B": 0.25, "C": 0.25}, control="A", shared=False))
                ).drop("forecast"),
                **ROLES,
                metrics=[SALES],
                identification=Randomized(control_group="A"),
                assignment=coin({"B": 0.25, "C": 0.25}, "shared_block"),
            )
        ),
        "window_arm_never_seen": attempt(
            lambda: analyze(
                pl.DataFrame(
                    rows_for(COIN, flips(4, 30, {"B": 0.4}, control="A", shared=False))
                ).drop("forecast"),
                **ROLES,
                metrics=[SALES, CONVERTED, PER_VISIT],
                identification=Randomized(control_group="A"),
                assignment=coin({"B": 0.25, "C": 0.25}, "unit_cycle"),
                reading={"pilots": ("sales", "revenue_per_visit")},
            )
        ),
    }


@call("refuse.input_types", "Lazy frames, plain lists and None are not eager frames")
def _() -> Any:
    assignment, rows = _paired_frame()
    frame = split(rows)[0]
    options = {**ROLES, "metrics": [SALES], "identification": HALF, "assignment": assignment}
    return {
        "lazy_frame": attempt(lambda: bound(frame.lazy(), **options)),
        "list_of_rows": attempt(lambda: bound(frame.to_dicts(), **options)),
        "panel_lazy_frame": attempt(lambda: from_switchback_panel(frame.lazy(), **options)),
        "panel_none": attempt(lambda: from_switchback_panel(None, **options)),
    }


@call("refuse.draws", "Draw requests with bad seeds, rosters, columns or unsupportable designs")
def _() -> Any:
    def tried(assignment: Any = None, design: Any = HALF, **changes: Any) -> Any:
        options = {"units": ("north", "south"), "cycles": 2, "seed": 29, **changes}
        law = independent(0.5) if assignment is None else assignment
        return attempt(lambda: draw_switchback_schedule(law, design, **options).draw_attempts)

    dated = independent(0.5).model_copy(
        update={
            "calendar": SwitchbackCalendar(
                start=datetime(2026, 3, 7, tzinfo=UTC), step=timedelta(days=1)
            )
        }
    )
    return {
        "seed_bool": tried(seed=True),
        "seed_negative": tried(seed=-1),
        "seed_too_large": tried(seed=2**63),
        "seed_float": tried(seed=1.5),
        "seed_numpy_integer": tried(seed=np.int64(29)),
        "group_named_like_calendar_column": tried(dated, group="period_start"),
        "group_named_draw_seed": tried(group="draw_seed"),
        "unit_none": tried(unit=None),
        "cycle_not_text": tried(cycle=1),
        "period_empty": tried(period=""),
        "duplicate_column_names": tried(unit="x", cycle="x"),
        "no_units": tried(units=()),
        "duplicate_units": tried(units=("north", "north")),
        "units_not_text": tried(units=(1, 2)),
        "cycles_zero": tried(cycles=0),
        "cycles_bool": tried(cycles=True),
        "complete_events_not_text": tried(complete_event_metrics=(1,)),
        "one_unit_one_cycle": tried(units=("north",), cycles=1),
        "several_arms_one_unit_one_cycle": tried(
            fixed_count(3, {"B": 1, "C": 1}, "unit_cycle"),
            Randomized(control_group="A"),
            units=("north",),
            cycles=1,
        ),
        "allocation_mismatch": tried(
            fixed_count(4, 1, "unit_cycle"), allocation(treatment=0.5), cycles=6
        ),
        "window_one_arm_mapping": tried(
            coin({"B": 0.5}, "unit_cycle"), Randomized(control_group="A"), cycles=20
        ),
        "not_a_switchback": tried(ParallelAssignment()),
        "fixed_count_orders_exceed_word": tried(
            fixed_count(70, 35, "unit_cycle"), allocation(treatment=0.5), cycles=1
        ),
        "arrangements_exceed_word": tried(
            fixed_count(48, {"B": 16, "C": 16}, "unit_cycle"),
            Randomized(control_group="A"),
            cycles=1,
        ),
        "window_one_unit": tried(
            coin(0.5, "unit_cycle"), allocation(treatment=0.5), units=("north",), cycles=3
        ),
    }


# --------------------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------------------


def _load(path: str) -> dict[str, dict[str, Any]]:
    opener = lzma.open if path.endswith(".xz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)["calls"]


def _differences(
    saved: dict[str, dict[str, Any]], current: dict[str, dict[str, Any]], *, ignore_digests: bool
) -> list[tuple[str, str, Any, Any]]:
    absent = "<absent>"
    out = []
    for call_id in sorted(saved.keys() | current.keys()):
        if call_id not in saved or call_id not in current:
            out.append(
                (
                    call_id,
                    "<call>",
                    "<present>" if call_id in saved else absent,
                    "<present>" if call_id in current else absent,
                )
            )
            continue
        old, new = saved[call_id], current[call_id]
        for field in sorted(old.keys() | new.keys()):
            before, after = old.get(field, absent), new.get(field, absent)
            if before == after:
                continue
            if (
                ignore_digests
                and isinstance(before, str)
                and isinstance(after, str)
                and _DIGEST.match(before)
                and _DIGEST.match(after)
            ):
                continue
            out.append((call_id, field, before, after))
    return out


def main(argv: list[str]) -> int:
    flags = {arg for arg in argv if arg.startswith("--")}
    args = [arg for arg in argv if not arg.startswith("--")]
    if args == ["list"]:
        for call_id, (about, _) in CALLS.items():
            print(f"{call_id}\t{about}")
        return 0
    if len(args) != 2 or args[0] not in ("write", "compare") or flags - {"--ignore-digests"}:
        print(__doc__, file=sys.stderr)
        return 2
    mode, path = args
    import increment

    print(f"increment imported from {increment.__path__[0]}", file=sys.stderr)
    current = snapshot()
    if _UNKNOWN_TYPES:
        print(f"note: types recorded by name only: {sorted(_UNKNOWN_TYPES)}", file=sys.stderr)
    if mode == "write":
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"calls": current}, handle, indent=0, sort_keys=True, allow_nan=False)
            handle.write("\n")
        fields = sum(len(call) for call in current.values())
        print(f"wrote {len(current)} calls, {fields} fields to {path}")
        return 0
    differences = _differences(_load(path), current, ignore_digests="--ignore-digests" in flags)
    for call_id, field, before, after in differences:
        print(f"{call_id}\t{field}\tsaved={json.dumps(before)}\tcurrent={json.dumps(after)}")
    calls = len({call_id for call_id, *_ in differences})
    print(f"{len(differences)} differences in {calls} of {len(current)} calls")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
