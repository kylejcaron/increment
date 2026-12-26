"""Numeric snapshot of the public behaviour of day-by-day analysis in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/days_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python days_old.py write <path.json>      record every call's public output
    python days_old.py compare <path>         recompute and print every difference; exit 1 if any
    python days_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The feature: one row per unit per day (``from_frame(shape="panel", date=, exposure_date=)``),
read day by day (``View.daily``), as of each day (``View.asof``), over a window after
exposure (``window_days``) or as retention (``MetricSpec(type="retention")``), and the same
views over warehouse definitions.

Only public entry points are imported: ``increment``, ``increment.frame``,
``increment.workflows``, ``increment.evidence``, ``increment.artifacts`` and
``increment.estimators``. Four calls (``readouts.*`` and ``directed.source_readout_edges``) also
import ``increment.readouts``, which can be imported but is not a promised name.
Inputs are literal or seeded; nothing touches the network, and the warehouse is an in-memory
DuckDB database with its definitions in a temporary directory.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import re
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import pyarrow as pa

from increment import (
    AnalysisPlan,
    Encouragement,
    Method,
    MetricSpec,
    Observational,
    Randomized,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
    workflows,
)
from increment.evidence import BreakoutIdentity
from increment.frame import from_unit_panel

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Inputs: a seeded unit-by-day panel, as plain rows
# --------------------------------------------------------------------------------------

START = date(2025, 3, 3)
ARMS = ("control", "treatment")


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def panel_rows(
    units: int = 24,
    days: int = 7,
    *,
    arms: Sequence[str] = ARMS,
    cohorts: int = 3,
    effect: float = 0.15,
    skip: float = 0.25,
    early: bool = False,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sparse rows, one per unit per active day; ``day`` and ``exposed_on`` are day offsets.

    Unit ``u`` is in arm ``u % len(arms)`` and is exposed on day ``(u // len(arms)) % cohorts``,
    so every cohort holds every arm. A unit always has a row on its exposure day; later days are
    dropped with probability ``skip``. ``bought`` is 1 on at most one day per unit. ``pre`` is a
    unit-constant covariate. ``early`` adds a row dated before the exposure of every fourth unit,
    with values that must not count.
    """
    rows = []
    for unit in range(units):
        arm = arms[unit % len(arms)]
        treated = arms.index(arm)
        exposure = (unit // len(arms)) % cohorts
        buy_day = exposure + unit % 4 if jitter(seed, unit, 6) < 0.55 + effect * treated else None
        if early and unit % 4 == 1 and exposure > 0:
            rows.append(_row(unit, arm, exposure - 1, exposure, 999.0, 3, 2, 0, seed))
        for day in range(exposure, days):
            if day not in (exposure, buy_day) and jitter(seed, unit, day, 1) < skip:
                continue
            level = 4.0 + 0.3 * (unit % 5) + 2.0 * jitter(seed, unit, day, 2)
            revenue = 0.0 if jitter(seed, unit, day, 3) < 0.2 else level * (1.0 + effect * treated)
            visits = int(4 * jitter(seed, unit, day, 4) + 0.6 * effect * treated)
            orders = 1 + int(3 * jitter(seed, unit, day, 5))
            rows.append(
                _row(
                    unit,
                    arm,
                    day,
                    exposure,
                    round(revenue, 3),
                    visits,
                    orders,
                    int(day == buy_day),
                    seed,
                )
            )
    return rows


def _row(
    unit: int,
    arm: str,
    day: int,
    exposure: int,
    revenue: float,
    visits: int,
    orders: int,
    bought: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "user_id": f"u{unit:03d}",
        "variant": arm,
        "day": day,
        "exposed_on": exposure,
        "country": ("US", "GB")[(unit // 6) % 2],
        "revenue": revenue,
        "visits": visits,
        "orders": orders,
        "bought": bought,
        "active": int(visits > 0),
        "pre": round(3.0 + unit % 7 + jitter(seed, unit, 7), 3),
    }


def as_day(offset: int, kind: str) -> Any:
    """A day offset written in one of the forms a panel's date column can take."""
    day = START + timedelta(days=offset)
    return {
        "date": lambda: day,
        "datetime": lambda: datetime.combine(day, time()),
        "iso": day.isoformat,
        "midnight": lambda: f"{day.isoformat()}T00:00:00",
        "label": lambda: f"d{offset}",
        "int": lambda: offset,
        "float": lambda: float(offset),
    }[kind]()


def table(rows: Iterable[Mapping[str, Any]], kind: str = "date", lib: str = "polars") -> Any:
    """The rows as a dataframe of ``lib``, with both day columns written as ``kind``."""
    dated = [
        {**row, **{k: as_day(row[k], kind) for k in ("day", "exposed_on") if k in row}}
        for row in rows
    ]
    if lib == "polars":
        return pl.DataFrame(dated)
    if lib == "pandas":
        return pd.DataFrame(dated)
    return pa.Table.from_pylist(dated)


ROWS = panel_rows()
PANEL = table(ROWS)

REVENUE = MetricSpec(name="revenue", preferred_direction="increase")
REVENUE_3D = MetricSpec(name="revenue_3d", value_column="revenue", window_days=3)
BOUGHT = MetricSpec(name="bought", type="conversion")
BOUGHT_3D = MetricSpec(name="bought_3d", type="conversion", value_column="bought", window_days=3)
PER_ORDER = MetricSpec(name="per_order", type="ratio", numerator="revenue", denominator="orders")
PER_ORDER_3D = MetricSpec(
    name="per_order_3d", type="ratio", numerator="revenue", denominator="orders", window_days=3
)
RETURNED = MetricSpec(
    name="returned", type="retention", value_column="visits", threshold_days=(1, 3)
)
RETURNED_EVER = MetricSpec(
    name="returned_ever", type="retention", value_column="visits", threshold_days=2
)
MEDIAN = MetricSpec(name="median_revenue", type="quantile", value_column="revenue", quantile=0.5)
KINDS = {
    "mean": REVENUE,
    "mean_windowed": REVENUE_3D,
    "conversion": BOUGHT,
    "conversion_windowed": BOUGHT_3D,
    "ratio": PER_ORDER,
    "ratio_windowed": PER_ORDER_3D,
    "retention_bounded": RETURNED,
    "retention_unbounded": RETURNED_EVER,
    "quantile": MEDIAN,
}

BIND = {
    "unit": "user_id",
    "group": "variant",
    "date": "day",
    "exposure_date": "exposed_on",
    "control": "control",
}
VIEWS = {
    "daily": View.daily(),
    "daily_values": View.daily(values=True),
    "asof": View.asof(),
    "asof_values": View.asof(values=True),
    "asof_done": View.asof(completion_policy=True),
    "asof_values_done": View.asof(values=True, completion_policy=True),
}
EVERY = tuple(VIEWS)
LIFTS = ("daily", "asof", "asof_done")


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads after binding a panel
# --------------------------------------------------------------------------------------


def refused(error: BaseException) -> dict[str, Any]:
    """A refusal raised while binding, as recorded: ``raised`` without what differs between runs.

    A path inside the temporary directory loses its random part, and ``examples`` and ``shown``,
    which hold an arbitrary handful of the offending units, are reduced to ``<sample>``. A
    complete list of examples (as many as ``count``) is kept, sorted.
    """
    import json

    def steady(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: steady(item) for key, item in value.items()}
        if isinstance(value, list):
            return [steady(item) for item in value]
        if isinstance(value, str):
            here = re.escape(tempfile.gettempdir())
            return re.sub(rf"(/private)?{here}/[^/]+", "<temporary directory>", value)
        return value

    out = steady(raised(error))
    context = out.get("context")
    if context:
        if "shown" in context:
            context["shown"] = "<sample>"
        examples = context.get("examples")
        if isinstance(examples, list):
            whole = context.get("count") in (len(examples), 0, None)
            context["examples"] = sorted(examples, key=json.dumps) if whole else "<sample>"
    return {"$raised": out}


def framed(collection: Any, backend: str | None, drop: Sequence[str]) -> Any:
    frame = collection.to_frame() if backend is None else collection.to_frame(backend=backend)
    return frame.drop(list(drop), strict=False) if drop else frame


def collected(collection: Any, backend: str = "polars", drop: Sequence[str] = ()) -> dict[str, Any]:
    """A day-axis collection as recorded: its class, its frame, and what the frame leaves out."""

    def beside(row: Any) -> dict[str, Any]:
        if hasattr(row, "value"):
            return {"ds": row.ds, "value": row.value}
        return {
            "ds": getattr(row, "ds", None),
            "lift": row.lift,
            "binomial_set": getattr(row, "binomial_set", None),
            "decision_available": row.decision_available(),
            "reason": row.reason,
        }

    return {
        "type": type(collection).__name__,
        "frame": attempt(lambda: framed(collection, backend, drop)),
        "rows": attempt(lambda: [beside(row) for row in collection]),
    }


def view_of(
    experiment: Any,
    reader: Any,
    view: Any,
    *,
    backend: str = "polars",
    drop: Sequence[str] = (),
    **options: Any,
) -> Any:
    """One view read alone, so a refusal of one view is recorded beside the others."""
    return attempt(
        lambda: collected(
            run(experiment.with_views(view), reader, views=(view,), **options).readout(view),
            backend,
            drop,
        )
    )


def read_pair(
    experiment: Any,
    reader: Any,
    *,
    views: Sequence[str | tuple[str, Any]] = EVERY,
    whole: bool = True,
    backend: str = "polars",
    options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any], Any] | None = None,
    drop: Sequence[str] = (),
) -> dict[str, Any]:
    """The whole-window readout and each named view of a bound experiment.

    A view is a key of ``VIEWS`` or a ``(label, View)`` pair. ``then(experiment, reader)`` adds
    whatever else the call reads while the reader is open. ``drop`` names frame columns left
    out of the record.
    """
    out: dict[str, Any] = {}
    chosen = dict(options or {})
    with reader:
        if whole:
            out["whole"] = attempt(
                lambda: framed(run(experiment, reader, **chosen).readout(), backend, drop)
            )
        for item in views:
            label, view = (item, VIEWS[item]) if isinstance(item, str) else item
            out[label] = view_of(experiment, reader, view, backend=backend, drop=drop, **chosen)
        if then is not None:
            out["then"] = attempt(lambda: then(experiment, reader))
    return out


def read(data: Any, *, shape: str = "panel", **reading_and_binding: Any) -> dict[str, Any]:
    """Bind a dataframe and read it; ``views``, ``whole``, ``backend``, ``options`` and ``then``
    go to :func:`read_pair`, everything else to ``from_frame`` over the default roles."""
    reading = {
        key: reading_and_binding.pop(key)
        for key in ("views", "whole", "backend", "options", "then", "drop")
        if key in reading_and_binding
    }
    binding = {**BIND, **reading_and_binding}
    binding = {key: value for key, value in binding.items() if value is not ...}
    try:
        experiment, reader = from_frame(data, shape=shape, **binding)
    except Exception as error:
        return {"bind": refused(error)}
    return read_pair(experiment, reader, **reading)


def segmented(name: str, dimension: str = "country") -> tuple[str, Any]:
    """A named view of ``VIEWS`` read by one declared breakout."""
    view = VIEWS[name].model_copy(update={"segment": (BreakoutIdentity(dimension, None),)})
    return f"{name}_by_{dimension}", view


def source_of(data: Any, **binding: Any) -> Any:
    return from_unit_panel(data, **{**BIND, **binding})


def moments_of(
    data: Any, *, grains: Sequence[str] = ("total", "daily", "asof"), **binding: Any
) -> dict[str, Any]:
    """The additive moments a panel source serves for each metric and grain, and its counts."""
    try:
        source = source_of(data, **binding)
    except Exception as error:
        return {"bind": refused(error)}
    out: dict[str, Any] = {
        "densified_cells": attempt(lambda: source.densified_cells),
        "unit_counts": attempt(source.unit_counts),
    }

    def served(metric: Any, grain: str, **options: Any) -> list[dict[str, Any]]:
        # The order in which a source lists days and arms differs between runs; it is not recorded.
        rows = source.moments(metric, grain=grain, **options)
        return sorted(rows, key=lambda row: (repr(norm(row.get("ds"))), str(row["group_id"])))

    for metric in source.context.metrics:
        for grain in grains:
            out[f"{metric.name}:{grain}"] = attempt(lambda m=metric, g=grain: served(m, g))
            if grain == "asof":
                out[f"{metric.name}:asof_done"] = attempt(
                    lambda m=metric: served(m, "asof", completed_windows_only=True)
                )
        out[f"{metric.name}:unit_frame"] = attempt(lambda m=metric: source.unit_frame(m))
    return out


# --------------------------------------------------------------------------------------
# Documented examples on dataframes; each call names the page it copies.
# --------------------------------------------------------------------------------------


@call(
    "doc.api_one_capture",
    "docs/api.md: whole window, daily values by country and as-of lift from one run",
)
def _() -> Any:
    panel = pl.DataFrame(
        {
            "user_id": [f"u{index}" for index in range(8)] * 2,
            "variant": ["control", "treatment"] * 8,
            "day": ["2025-01-01"] * 8 + ["2025-01-02"] * 8,
            "exposed_on": ["2025-01-01"] * 16,
            "country": ["US", "US", "GB", "GB"] * 4,
            "revenue": [float(index % 5) for index in range(16)],
        }
    )
    experiment, reader = from_frame(
        panel,
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed_on",
        control="control",
        metrics={"revenue": "mean"},
        breakouts=["country"],
    )
    whole = View.overall()
    daily_by_country = View.daily(values=True, segment=(BreakoutIdentity("country", None),))
    asof_lift = View.asof()
    result = run(experiment.with_views(daily_by_country, asof_lift), reader)
    return {
        "whole": attempt(lambda: result.readout(whole).to_frame()),
        "daily_by_country": attempt(lambda: collected(result.readout(daily_by_country))),
        "asof": attempt(lambda: collected(result.readout(asof_lift))),
        "result_frame": attempt(lambda: result.to_frame()),
        "decisions": attempt(lambda: result.decisions),
        "views": attempt(lambda: experiment.with_views(daily_by_country, asof_lift).views),
    }


@call(
    "doc.specification_views",
    "docs/guides/experiment-specifications.md: a pandas panel, three views in one run, then daily alone",
)
def _() -> Any:
    panel = pd.DataFrame(
        {
            "user_id": range(40),
            "variant": ["control"] * 20 + ["treatment"] * 20,
            "event_day": [pd.Timestamp("2025-01-01")] * 40,
            "revenue": [float(1 + index % 7) for index in range(40)],
        }
    )
    experiment, reader = from_frame(
        panel,
        shape="panel",
        unit="user_id",
        group="variant",
        date="event_day",
        exposure_date="event_day",
        control="control",
        metrics={"revenue": "mean"},
    )
    total = View.overall()
    daily = View.daily()
    daily_values = View.daily(values=True)
    experiment = experiment.with_views(daily, daily_values)
    combined = run(experiment, reader)
    only_daily = run(experiment, reader, views=(daily,))
    return {
        "total": attempt(lambda: combined.readout(total).to_frame()),
        "daily": attempt(lambda: collected(combined.readout(daily))),
        "daily_values": attempt(lambda: collected(combined.readout(daily_values))),
        "only_daily": attempt(lambda: collected(only_daily.readout(daily))),
        "only_daily_total": attempt(lambda: only_daily.readout(total).to_frame()),
        "declared_again": attempt(lambda: experiment.with_views(daily)),
        "empty_selection": attempt(lambda: run(experiment, reader, views=())),
        "duplicate_selection": attempt(lambda: run(experiment, reader, views=(daily, daily))),
        "undeclared_selection": attempt(lambda: run(experiment, reader, views=(View.asof(),))),
    }


def _assignment_and_activity() -> tuple[pl.DataFrame, pl.DataFrame]:
    control_ids = [f"c{i}" for i in range(100)]
    treatment_ids = [f"t{i}" for i in range(100)]
    assignments = pl.DataFrame(
        {
            "user_id": control_ids + treatment_ids,
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "exposure_date": ["2025-01-01"] * 200,
        }
    )
    events = pl.DataFrame(
        {
            "user_id": control_ids[:50] + treatment_ids[:60],
            "date": ["2025-01-01"] * 110,
            "spend": [10.0] * 110,
        }
    )
    activity = events.group_by("user_id", "date").agg(pl.col("spend").sum())
    return assignments, activity


@call(
    "doc.zero_activity_anchors",
    "docs/guides/data-model.md: assignments left-joined to activity keep inactive units as zeros; "
    "the activity-only panel beside it",
)
def _() -> Any:
    assignments, activity = _assignment_and_activity()
    activity_only = activity.join(assignments, on="user_id", how="inner")
    complete = assignments.join(activity, on="user_id", how="left").with_columns(
        pl.col("date").fill_null("2025-01-01"),
        pl.col("spend").fill_null(0.0),
    )
    roles = {"date": "date", "exposure_date": "exposure_date", "observation_end": "2025-01-01"}
    return {
        "complete": read(complete.sort("user_id"), metrics={"spend": "mean"}, **roles),
        "activity_only": read(activity_only.sort("user_id"), metrics={"spend": "mean"}, **roles),
    }


def notebook_panel(users: int = 20_000, days: int = 5) -> pd.DataFrame:
    """The simulated checkout panel of examples/analysis_from_a_dataframe.py, seed 7."""
    import numpy as np

    rng = np.random.default_rng(7)
    quality = rng.normal(0, 1, users)
    countries = rng.choice(["US", "CA", "GB"], size=users, p=[0.5, 0.25, 0.25])
    country_scale = np.select([countries == "CA", countries == "GB"], [0.9, 1.1], default=1.0)
    active_probability = np.clip(0.35 + 0.15 * quality, 0.05, 0.95)
    order_rate = np.clip(0.4 + 0.2 * quality, 0.05, None)
    order_value = (10 + 4 * quality) * country_scale
    variant = np.where(rng.random(users) < 0.5, "treatment", "control")
    lift = np.where(variant == "treatment", 0.15, 0.0)
    mean_order_value = np.clip(order_value, 1, None)

    def simulate_day(lift: Any) -> tuple[Any, Any]:
        active = rng.uniform(0, 1, users) < active_probability
        orders = np.where(active, 1 + rng.poisson(order_rate), 0)
        revenue = np.where(
            orders > 0, rng.gamma(np.maximum(orders, 1) * 1.0, mean_order_value), 0.0
        )
        return orders, revenue * (1 + lift)

    pre_revenue = np.zeros(users)
    for _ in range(days):
        pre_revenue += simulate_day(0.0)[1]
    frames = []
    for day in range(days):
        orders, revenue = simulate_day(lift)
        frames.append(
            pd.DataFrame(
                {
                    "user_id": [f"u{i:05d}" for i in range(users)],
                    "variant": variant,
                    "day": f"2026-02-{day + 1:02d}",
                    "country": countries,
                    "revenue": revenue,
                    "orders": orders,
                    "converted": (orders > 0).astype(float),
                    "pre_revenue": pre_revenue,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).assign(exposure_date="2026-02-01")


@call(
    "doc.dataframe_notebook",
    "examples/analysis_from_a_dataframe.py: 20,000 users over five days; daily values with the "
    "whole window, a three-day window, and retention over days 1 to 4",
)
def _() -> Any:
    panel = notebook_panel()
    roles = {"date": "day", "exposure_date": "exposure_date"}
    return {
        "panel": read(panel, metrics={"revenue": "mean"}, views=("daily_values",), **roles),
        "windowed": read(
            panel,
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(
                    name="revenue (3d window)", value_column="revenue", type="mean", window_days=3
                ),
            ],
            views=(),
            **roles,
        ),
        "retention": read(
            panel,
            metrics=[
                MetricSpec(
                    name="returned", type="retention", value_column="revenue", threshold_days=(1, 5)
                )
            ],
            views=("asof", "asof_values"),
            **roles,
        ),
    }


@call(
    "doc.panel_without_exposure_date",
    "docs/guides/data-model.md: without exposure_date only whole-window results of unwindowed "
    "metrics remain; windowed and retention metrics refuse at binding",
)
def _() -> Any:
    return {
        "unwindowed": read(PANEL, metrics=[REVENUE, BOUGHT, PER_ORDER], exposure_date=None),
        "windowed": read(PANEL, metrics=[REVENUE_3D], exposure_date=None),
        "retention": read(PANEL, metrics=[RETURNED], exposure_date=None),
        "moments": moments_of(PANEL, metrics=[REVENUE], exposure_date=None),
    }


@call(
    "doc.daily_flags_become_counts",
    "docs/guides/quickstart.md and data-model.md: a daily 0/1 flag summed over days is a count; "
    "as a conversion its total refuses, as a mean it is read",
)
def _() -> Any:
    return {
        "conversion": read(PANEL, metrics=[MetricSpec(name="active", type="conversion")]),
        "mean": read(
            PANEL, metrics=[MetricSpec(name="active")], views=("daily_values", "asof_values")
        ),
        "conversion_moments": moments_of(
            PANEL, metrics=[MetricSpec(name="active", type="conversion")]
        ),
    }


@call(
    "doc.summary_refuses_days",
    "docs/guides/metric-types.md: a one-row-per-unit summary refuses window_days, threshold_days "
    "and the daily and as-of views; window_days on a quantile refuses on either shape",
)
def _() -> Any:
    summary = (
        PANEL.group_by("user_id")
        .agg(pl.col("variant").first(), pl.col("revenue").sum(), pl.col("visits").sum())
        .sort("user_id")
    )
    roles = {"shape": "summary", "date": ..., "exposure_date": ...}
    return {
        "views": read(summary, metrics=[REVENUE], **roles),
        "window_days": read(summary, metrics=[REVENUE_3D], **roles),
        "threshold_days": read(summary, metrics=[RETURNED], **roles),
        "date_on_summary": read(summary, metrics=[REVENUE], shape="summary", exposure_date=...),
        "exposure_date_on_summary": read(
            summary.with_columns(pl.lit("2025-03-03").alias("exposed_on")),
            metrics=[REVENUE],
            shape="summary",
            date=...,
        ),
        "quantile_window_panel": attempt(
            lambda: MetricSpec(
                name="q", type="quantile", value_column="revenue", quantile=0.5, window_days=3
            )
        ),
        "retention_window_days": attempt(
            lambda: MetricSpec(
                name="r",
                type="retention",
                value_column="visits",
                threshold_days=(1, 3),
                window_days=3,
            )
        ),
        "retention_without_band": attempt(
            lambda: MetricSpec(name="r", type="retention", value_column="visits")
        ),
        "band_on_a_mean": attempt(
            lambda: MetricSpec(name="r", value_column="visits", threshold_days=3)
        ),
    }


@call(
    "doc.observation_end_forms",
    "docs/guides/data-model.md: observation_end as a date, an ISO string, a datetime, a number for "
    "a numeric day index and a label for a string day column, each ending the panel on day 4",
)
def _() -> Any:
    metrics = [REVENUE_3D, RETURNED]
    views = ("asof_values", "asof_values_done")
    rows = [row for row in ROWS if row["day"] <= 5]

    def at(kind: str, end: Any) -> Any:
        return read(table(rows, kind), metrics=metrics, views=views, observation_end=end)

    return {
        "none": read(table(rows), metrics=metrics, views=views),
        "date": at("date", as_day(4, "date")),
        "iso_string": at("date", as_day(4, "iso")),
        "datetime": at("date", as_day(4, "datetime")),
        "datetime_axis_date": at("datetime", as_day(4, "date")),
        "iso_axis_iso": at("iso", as_day(4, "iso")),
        "iso_axis_date": at("iso", as_day(4, "date")),
        "number": at("int", 4),
        "float_number": at("float", 4.0),
        "label": at("label", "d4"),
        "label_beyond_the_panel": at("label", "d9"),
        "date_beyond_the_panel": at("date", as_day(30, "date")),
    }


# --------------------------------------------------------------------------------------
# Every metric kind on every view of a panel
# --------------------------------------------------------------------------------------


def _kind(name: str) -> None:
    @call(
        f"panel.{name}",
        f"{name} metric on a staggered sparse panel: whole window and all six views",
    )
    def _() -> Any:
        return read(PANEL, metrics=[KINDS[name]])


for _name in KINDS:
    _kind(_name)


@call(
    "panel.moments",
    "the additive moments a panel source serves per metric at the total, daily and as-of grains",
)
def _() -> Any:
    return moments_of(PANEL, metrics=[m for name, m in KINDS.items() if name != "quantile"])


@call(
    "panel.several_metrics_together",
    "mean, windowed mean, ratio and bounded retention in one experiment: as-of views carry all four, "
    "daily views refuse for the retention metric, and a metrics= selection reads the rest",
)
def _() -> Any:
    metrics = [REVENUE, REVENUE_3D, PER_ORDER, RETURNED]
    return {
        "all": read(PANEL, metrics=metrics, views=("daily", "asof", "asof_values_done")),
        "selected": read(
            PANEL,
            metrics=metrics,
            views=("daily", "daily_values"),
            options={"metrics": ["revenue", "revenue_3d", "per_order"]},
        ),
    }


@call(
    "panel.one_capture",
    "whole window, daily lift, daily values, as-of lift and completed-window as-of values from one run",
)
def _() -> Any:
    experiment, reader = from_frame(PANEL, shape="panel", metrics=[REVENUE, REVENUE_3D], **BIND)
    names = ("daily", "daily_values", "asof", "asof_values_done")
    with reader:
        result = run(experiment.with_views(*(VIEWS[name] for name in names)), reader)
        out = {name: attempt(lambda n=name: collected(result.readout(VIEWS[n]))) for name in names}
        out["whole"] = attempt(lambda: result.readout(View.overall()).to_frame())
        out["result_frame"] = attempt(
            lambda: result.to_frame().select(
                "scope_view",
                "scope_values",
                "scope_key",
                "metric",
                "group_id",
                "ds",
                "lift",
                "value",
            )
        )
        out["decisions"] = attempt(lambda: result.decisions)
        out["effects"] = attempt(lambda: result.effects)
    return out


@call(
    "panel.three_arms",
    "three arms: every treatment arm has a lift row on every day, and values list each arm",
)
def _() -> Any:
    rows = panel_rows(units=36, arms=("control", "treatment", "variant_b"))
    return read(
        table(rows),
        metrics=[REVENUE, RETURNED],
        views=("daily", "daily_values", "asof", "asof_values"),
        options={"metrics": ["revenue"]},
    ) | {
        "retention": read(table(rows), metrics=[RETURNED], views=("asof", "asof_done"), whole=False)
    }


@call(
    "panel.declared_allocation",
    "a Randomized design declaring an arm that never appears and one that appears from day 2: "
    "each declared arm keeps a row on every day",
)
def _() -> Any:
    rows = [
        {**row, "variant": "late"}
        if row["exposed_on"] == 2 and int(row["user_id"][1:]) % 4 == 3
        else row
        for row in panel_rows(units=48)
    ]
    design = Randomized(
        control_group="control",
        allocation={"control": 0.4, "treatment": 0.3, "late": 0.2, "ghost": 0.1},
    )
    return read(
        table(rows),
        metrics=[REVENUE],
        design=design,
        control=...,
        views=("daily", "daily_values", "asof", "asof_values"),
    )


@call(
    "panel.early_rows_do_not_count",
    "rows dated before a unit's exposure carry large values that enter no total, day or window",
)
def _() -> Any:
    rows = panel_rows(early=True)
    return {
        "read": read(
            table(rows), metrics=[REVENUE, REVENUE_3D], views=("daily_values", "asof_values")
        ),
        "moments": moments_of(table(rows), metrics=[REVENUE, RETURNED]),
        "without_exposure_date": read(table(rows), metrics=[REVENUE], exposure_date=None, views=()),
    }


@call(
    "panel.same_day_exposure",
    "every unit exposed on the first day of a dense panel: daily and as-of series over one cohort",
)
def _() -> Any:
    rows = panel_rows(cohorts=1, skip=0.0)
    return read(table(rows), metrics=[REVENUE, REVENUE_3D, BOUGHT_3D]) | {
        "retention": read(
            table(rows),
            metrics=[RETURNED, RETURNED_EVER],
            views=("asof", "asof_values", "asof_done"),
        )
    }


def long_ids(rows: Iterable[Mapping[str, Any]], width: int) -> list[dict[str, Any]]:
    return [{**row, "user_id": row["user_id"] + "x" * width} for row in rows]


@call(
    "panel.sparse_route",
    "unit identifiers long enough that the scratch estimate passes 64 MiB: the day-at-a-time "
    "reduction gives the dense route's numbers",
)
def _() -> Any:
    rows = panel_rows(units=24, days=12, skip=0.7)
    metrics = [REVENUE, REVENUE_3D, PER_ORDER, RETURNED]
    views = ("daily", "daily_values", "asof_values", "asof_values_done")

    def numbers(data: Any) -> Any:
        return read(
            data,
            metrics=metrics,
            views=views,
            options={"metrics": ["revenue", "revenue_3d", "per_order"]},
        ) | {
            "retention": read(
                data, metrics=[RETURNED], views=("asof_values", "asof_done"), whole=False
            ),
            "moments": moments_of(data, metrics=metrics),
        }

    return {"dense": numbers(table(rows)), "sparse": numbers(table(long_ids(rows, 120_000)))}


# --------------------------------------------------------------------------------------
# Options: window_days, threshold_days, observation_end, the view's own coordinates
# --------------------------------------------------------------------------------------

BRIEF = ("daily_values", "asof_values", "asof_values_done")


def spec(**fields: Any) -> Any:
    """A MetricSpec, or the refusal its declaration raises."""
    try:
        return MetricSpec(**fields)
    except Exception as error:
        return {"$raised": raised(error)}


def read_spec(data: Any, metric: Any, **reading: Any) -> Any:
    """Read one metric, or record the refusal of its declaration."""
    if isinstance(metric, dict):
        return {"declare": metric}
    return read(data, metrics=[metric], **reading)


WINDOWS = (None, 1, 2, 3, 6, 7, 8, 400, 2**31, 0, -1, 1.0, 1.5, True, "3", 2**63)


def _window(kind: str, fields: Mapping[str, Any], values: Sequence[Any]) -> None:
    @call(
        f"option.window_days_{kind}",
        f"window_days on a {kind} metric over a seven-day panel: unset, 1, the typical 3, the "
        "last window that closes for any unit, the first that closes for none, and values outside the range",
    )
    def _() -> Any:
        return {
            repr(days): read_spec(PANEL, spec(name="m", window_days=days, **fields), views=BRIEF)
            for days in values
        }


_window("mean", {"value_column": "revenue"}, WINDOWS)
_window("conversion", {"type": "conversion", "value_column": "bought"}, (None, 1, 3, 7, 8, 0))
_window(
    "ratio",
    {"type": "ratio", "numerator": "revenue", "denominator": "orders"},
    (None, 1, 3, 7, 8, 0),
)

BANDS = (
    0,
    1,
    2,
    6,
    7,
    400,
    (0, 1),
    (1, 2),
    (1, 3),
    (0, 7),
    (5, 7),
    (6, 7),
    (6, 8),
    (0, 400),
    [1, 3],
    (1.0, 3.0),
    "2",
    -1,
    (1, 1),
    (2, 1),
    (-1, 2),
    (1, 2, 3),
    1.5,
    True,
    None,
)


@call(
    "option.threshold_days",
    "threshold_days on a retention metric over a seven-day panel: unbounded from day N, bounded "
    "bands including the first and last days, bands that close for no unit, and invalid bands",
)
def _() -> Any:
    views = ("asof_values", "asof_values_done")
    return {
        repr(band): read_spec(
            PANEL,
            spec(name="m", type="retention", value_column="visits", threshold_days=band),
            views=views,
        )
        for band in BANDS
    }


@call(
    "option.threshold_days_lift",
    "as-of lift of a first-day band, a middle band and an unbounded band, with and without "
    "the completed-window gate",
)
def _() -> Any:
    return {
        repr(band): read_spec(
            PANEL,
            spec(name="m", type="retention", value_column="visits", threshold_days=band),
            views=("asof", "asof_done"),
            whole=False,
        )
        for band in ((0, 1), (2, 4), 3)
    }


@call(
    "option.observation_end",
    "observation_end on each day of a seven-day panel and beyond it: later values enter no result, "
    "later-exposed units leave, and windows not closed by it are censored",
)
def _() -> Any:
    metrics = [REVENUE, REVENUE_3D, RETURNED]
    out = {}
    for end in (None, 0, 1, 2, 3, 5, 6, 7, 30):
        observed = None if end is None else as_day(end, "date")
        out[repr(end)] = read(PANEL, metrics=metrics, views=BRIEF[1:], observation_end=observed) | {
            "daily_values": read(
                PANEL,
                metrics=[REVENUE, REVENUE_3D],
                views=("daily_values",),
                whole=False,
                observation_end=observed,
            ),
            "moments": moments_of(
                PANEL, metrics=[REVENUE], grains=("total",), observation_end=observed
            ),
        }
    return out


@call(
    "option.observation_end_refused",
    "an observation_end that names no day of the date column, for calendar, numeric and label axes",
)
def _() -> Any:
    def at(kind: str, end: Any) -> Any:
        return read(table(ROWS, kind), metrics=[REVENUE], views=(), observation_end=end)

    aware = datetime.fromisoformat("2025-03-07T00:00:00+00:00")
    return {
        "calendar.before_first_day": at("date", as_day(-1, "date")),
        "calendar.first_day": at("date", as_day(0, "date")),
        "calendar.not_iso": at("date", "07/03/2025"),
        "calendar.empty_string": at("date", ""),
        "calendar.number": at("date", 4),
        "calendar.bool": at("date", True),
        "calendar.list": at("date", [as_day(4, "date")]),
        "calendar.aware_datetime": at("date", aware),
        "calendar.midday_datetime": at("date", datetime.combine(as_day(4, "date"), time(12))),
        "calendar.timestamp_string": at("date", "2025-03-07T12:30:00"),
        "datetime_axis.before_first_day": at("datetime", as_day(-1, "datetime")),
        "numeric.before_first_day": at("int", -1),
        "numeric.date": at("int", as_day(4, "date")),
        "numeric.string": at("int", "4"),
        "numeric.bool": at("int", True),
        "numeric.nan": at("int", float("nan")),
        "numeric.inf": at("int", float("inf")),
        "numeric.fractional": at("int", 3.5),
        "numeric.beyond_int64": at("int", 2**63),
        "numeric.int64_max": at("int", 2**63 - 1),
        "numeric.below_int64": at("int", -(2**63) - 1),
        "float_axis.fractional": at("float", 3.5),
        "label.before_first_day": at("label", "d-1"),
        "label.other_prefix": at("label", "x4"),
        "label.not_a_label": at("label", "day four"),
        "label.number": at("label", 4),
        "label.date": at("label", as_day(4, "date")),
        "label.collides": at("label", "d04"),
        "iso_label.before_first_day": at("iso", as_day(-1, "iso")),
        "iso_label.other_shape": at("iso", "d4"),
        "midnight_label.same_form": at("midnight", as_day(4, "midnight")),
        "midnight_label.date_form": at("midnight", as_day(4, "iso")),
    }


@call(
    "option.view_coordinates",
    "the coordinates a View accepts but a run does not serve: through_day, day_domain, the cohort "
    "time basis, a triggered population, and combinations refused when the View is built",
)
def _() -> Any:
    day = as_day(2, "date")
    made = {
        "daily.through_day": lambda: View.daily(through_day=day),
        "asof.through_day": lambda: View.asof(through_day=day),
        "daily.day_domain": lambda: View.daily(day_domain=(day,)),
        "asof.day_domain": lambda: View.asof(day_domain=(day, as_day(3, "date"))),
        "daily.cohort": lambda: View.daily(time_basis="cohort"),
        "daily_values.cohort": lambda: View.daily(values=True, time_basis="cohort"),
        "asof.cohort": lambda: View.asof(time_basis="cohort"),
        "daily.triggered": lambda: View.daily(population="triggered"),
        "asof_values.triggered": lambda: View.asof(values=True, population="triggered"),
        "daily.completion_policy": lambda: View(view="daily", completion_policy=True),
        "daily.unsorted_day_domain": lambda: View.daily(day_domain=(as_day(3, "date"), day)),
        "daily.repeated_day_domain": lambda: View.daily(day_domain=(day, day)),
        "overall.values": lambda: View(view="run", values=True),
        "overall.through_day": lambda: View(view="run", through_day=day),
        "daily.total_grain": lambda: View(view="daily", grain="total"),
        "asof.daily_grain": lambda: View(view="asof", grain="daily"),
        "daily.two_dimensions": lambda: View.daily(
            segment=(BreakoutIdentity("country", None), BreakoutIdentity("variant", None))
        ),
        "daily.unknown_population": lambda: View.daily(population="everyone"),
        "daily.values_not_bool": lambda: View.daily(values="yes"),
        "asof.completion_not_bool": lambda: View.asof(completion_policy="always"),
        "daily.through_day_string": lambda: View.daily(through_day="2025-03-05"),
    }
    experiment, reader = from_frame(PANEL, shape="panel", metrics=[REVENUE], **BIND)
    out = {}
    with reader:
        for label, make in made.items():
            try:
                view = make()
            except Exception as error:
                out[label] = {"view": {"$raised": raised(error)}}
                continue
            out[label] = {"view": norm(view), "run": view_of(experiment, reader, view)}
    return out


def unassigned_rows() -> list[dict[str, Any]]:
    """The panel with one unit missing its arm, one missing its exposure date on every row."""
    return [
        {**row, "variant": None}
        if row["user_id"] == "u004"
        else {**row, "exposed_on": None}
        if row["user_id"] == "u009"
        else row
        for row in ROWS
    ]


def table_with_nulls(rows: Iterable[Mapping[str, Any]]) -> pl.DataFrame:
    """Date-typed panel rows whose day columns may hold nulls."""
    return pl.DataFrame(
        [
            {
                **row,
                **{
                    k: None if row[k] is None else as_day(row[k], "date")
                    for k in ("day", "exposed_on")
                },
            }
            for row in rows
        ],
        infer_schema_length=None,
    )


@call(
    "option.on_unassigned",
    "a unit with no arm and a unit with no exposure date: refused by default, left out with on_unassigned='exclude'",
)
def _() -> Any:
    data = table_with_nulls(unassigned_rows())
    views = ("daily_values", "asof_values")
    return {
        "error": read(data, metrics=[REVENUE, REVENUE_3D], views=views),
        "exclude": read(data, metrics=[REVENUE, REVENUE_3D], views=views, on_unassigned="exclude"),
        "exclude_moments": moments_of(data, metrics=[REVENUE], on_unassigned="exclude"),
        "unknown_policy": read(data, metrics=[REVENUE], views=(), on_unassigned="drop"),
        "no_exposure_only": read(
            table_with_nulls(row for row in unassigned_rows() if row["user_id"] != "u004"),
            metrics=[REVENUE],
            views=(),
        ),
        "no_arm_only": read(
            table_with_nulls(row for row in unassigned_rows() if row["user_id"] != "u009"),
            metrics=[REVENUE],
            views=(),
        ),
    }


@call(
    "option.plan_level_and_side",
    "the plan's alpha and alternative on daily and as-of lift rows, and on daily values",
)
def _() -> Any:
    metrics = [REVENUE, RETURNED]
    views = ("daily", "daily_values", "asof")
    chosen = {"metrics": ["revenue"]}
    out = {}
    for label, fields in {
        "default": {},
        "alpha_0.10": {"alpha": 0.1},
        "alpha_0.001": {"alpha": 0.001},
        "greater": {"alternative": "greater"},
        "less": {"alternative": "less", "alpha": 0.2},
    }.items():
        plan = AnalysisPlan(primary="revenue", secondaries=("returned",), **fields)
        out[label] = read(PANEL, metrics=metrics, plan=plan, views=views, options=chosen) | {
            "retention_asof": read(
                PANEL,
                metrics=metrics,
                plan=plan,
                views=("asof",),
                whole=False,
                options={"metrics": ["returned"]},
            )
        }
    return out


@call(
    "option.missing_values",
    "a null metric value on a present row under missing='error', 'zero' and 'skip', and an absent "
    "unit-day, which is always zero",
)
def _() -> Any:
    rows = [
        {**row, "revenue": None} if row["user_id"] in ("u002", "u007") and row["day"] == 3 else row
        for row in ROWS
    ]
    data = table(rows)
    out = {}
    for policy in ("error", "zero", "skip", "drop", "impute"):
        metric = spec(name="revenue", missing=policy)
        out[policy] = read_spec(data, metric, views=BRIEF) | (
            {} if isinstance(metric, dict) else {"moments": moments_of(data, metrics=[metric])}
        )
    out["windowed_skip"] = read_spec(
        data, spec(name="m", value_column="revenue", window_days=3, missing="skip"), views=BRIEF
    )
    out["windowed_zero"] = read_spec(
        data, spec(name="m", value_column="revenue", window_days=3, missing="zero"), views=BRIEF
    )
    out["retention_zero"] = read_spec(
        table([{**row, "visits": None} if row["day"] == 2 else row for row in ROWS]),
        spec(
            name="m", type="retention", value_column="visits", threshold_days=(1, 3), missing="zero"
        ),
        views=("asof_values",),
    )
    return out


# --------------------------------------------------------------------------------------
# Results that come back with a number missing, and the warnings beside them
# --------------------------------------------------------------------------------------


def day_rows(
    values: Mapping[str, Sequence[Sequence[float]]], *, column: str = "revenue"
) -> list[dict[str, Any]]:
    """One cohort exposed on day 0; ``values[arm][day]`` lists that day's value for each unit."""
    return [
        {
            "user_id": f"{arm[0]}{unit:02d}",
            "variant": arm,
            "day": day,
            "exposed_on": 0,
            column: float(value),
        }
        for arm, by_day in values.items()
        for day, units in enumerate(by_day)
        for unit, value in enumerate(units)
    ]


@call(
    "missing.one_unit_arm",
    "a day on which an arm has one unit, and a day on which it has none: few_units, "
    "no_control_arm and no_treatment_arm",
)
def _() -> Any:
    rows = [
        {"user_id": "c0", "variant": "control", "day": 0, "exposed_on": 0, "revenue": 3.0},
        {"user_id": "t0", "variant": "treatment", "day": 0, "exposed_on": 0, "revenue": 4.0},
        {"user_id": "t1", "variant": "treatment", "day": 0, "exposed_on": 0, "revenue": 5.0},
        {"user_id": "c1", "variant": "control", "day": 1, "exposed_on": 1, "revenue": 2.0},
        {"user_id": "c2", "variant": "control", "day": 1, "exposed_on": 1, "revenue": 6.0},
        {"user_id": "c0", "variant": "control", "day": 1, "exposed_on": 0, "revenue": 1.0},
        {"user_id": "t0", "variant": "treatment", "day": 2, "exposed_on": 0, "revenue": 7.0},
        {"user_id": "c3", "variant": "control", "day": 3, "exposed_on": 3, "revenue": 2.5},
    ]
    return {
        "both_arms": read(table(rows), metrics=[REVENUE, REVENUE_3D]),
        "treatment_from_day_1": read(
            table(
                [
                    row
                    for row in rows
                    if not (row["variant"] == "treatment" and row["exposed_on"] == 0)
                ]
                + [
                    {
                        "user_id": f"t{i}",
                        "variant": "treatment",
                        "day": 2,
                        "exposed_on": 2,
                        "revenue": 3.0 + i,
                    }
                    for i in (5, 6)
                ]
            ),
            metrics=[REVENUE],
        ),
    }


@call(
    "missing.nonpositive_mean",
    "arm means that are zero or negative on a day, for a mean, a ratio numerator and a ratio "
    "denominator: nonpositive_mean on values and on lift rows",
)
def _() -> Any:
    rows = [
        {
            "user_id": f"{arm[0]}{unit}",
            "variant": arm,
            "day": day,
            "exposed_on": 0,
            "revenue": revenue,
            "orders": orders,
        }
        for arm, by_day in {
            "control": [
                ((0.0, 1), (0.0, 2), (0.0, 1)),
                ((-2.0, 1), (1.0, 0), (-1.0, 0)),
                ((3.0, 0), (4.0, 0), (5.0, 0)),
            ],
            "treatment": [
                ((1.0, 1), (2.0, 2), (4.0, 1)),
                ((2.0, 1), (3.0, 1), (1.0, 2)),
                ((3.0, -1), (4.0, -2), (5.0, 1)),
            ],
        }.items()
        for day, units in enumerate(by_day)
        for unit, (revenue, orders) in enumerate(units)
    ]
    return read(table(rows), metrics=[REVENUE, PER_ORDER])


@call(
    "missing.zero_variance",
    "both arms constant on a day, one arm constant, and both constant and equal: zero_variance and "
    "what remains available",
)
def _() -> Any:
    rows = day_rows(
        {
            "control": [(5, 5, 5, 5), (5, 5, 5, 5), (5, 5, 5, 5), (1, 2, 3, 4)],
            "treatment": [(6, 6, 6, 6), (5, 5, 5, 5), (4, 5, 6, 7), (2, 2, 2, 2)],
        }
    )
    return read(table(rows), metrics=[REVENUE]) | {
        "conversion": read(
            table(
                day_rows(
                    {
                        "control": [(1, 1, 1, 1), (0, 0, 0, 0)],
                        "treatment": [(1, 1, 1, 1), (0, 0, 0, 0)],
                    },
                    column="bought",
                )
            ),
            metrics=[BOUGHT_3D],
            views=("daily", "daily_values", "asof"),
        )
    }


@call(
    "missing.interval_not_representable",
    "an arm whose daily mean is 0.001 with a spread that sends its log-scale interval out of float "
    "range: the point stays, the bounds are null with interval_not_representable",
)
def _() -> Any:
    rows = [
        {
            "user_id": f"{arm[0]}{unit}",
            "variant": arm,
            "day": 0,
            "exposed_on": 0,
            "revenue": value,
            "healthy": steady,
        }
        for arm, values in (
            ("control", [-1.0, 1.002] * 3),
            ("treatment", [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
        )
        for unit, (value, steady) in enumerate(
            zip(values, [4.0, 5.0, 6.0, 7.0, 8.0, 9.0], strict=True)
        )
    ]
    return read(table(rows), metrics=[REVENUE, MetricSpec(name="healthy")])


@call(
    "missing.empty_day",
    "a calendar day inside the panel on which no unit has a row, and a windowed metric whose "
    "days past the window have none",
)
def _() -> Any:
    rows = [row for row in panel_rows(cohorts=2) if row["day"] != 3]
    return read(
        table(rows),
        metrics=[REVENUE, REVENUE_3D],
        views=("daily", "daily_values", "asof", "asof_values"),
    )


def _floor(units: int) -> Any:
    return read(
        table(panel_rows(units=units, days=2, cohorts=1, skip=0.0)),
        metrics=[REVENUE],
        views=("daily", "asof"),
    )


@call(
    "missing.reliability_floor",
    "low_reliability on day rows with 49 and with 50 units in each arm",
)
def _() -> Any:
    return {"49_per_arm": _floor(98), "50_per_arm": _floor(100), "50_and_49": _floor(99)}


def _late(late: int, **binding: Any) -> Any:
    """Twenty units, ``late`` of them exposed on day 4 of six, with a three-day window."""
    rows = []
    for unit in range(20):
        exposure = 4 if unit >= 20 - late else 0
        for day in range(exposure, 6):
            rows.append(
                {
                    "user_id": f"u{unit:02d}",
                    "variant": ARMS[unit % 2],
                    "day": day,
                    "exposed_on": exposure,
                    "revenue": round(3.0 + unit % 3 + jitter(unit, day), 3),
                    "visits": (unit + day) % 3,
                }
            )
    return read(table(rows), metrics=[REVENUE_3D, RETURNED], views=("asof_values_done",), **binding)


@call(
    "missing.censoring_warning",
    "late units whose window cannot close: 10% of the enrolled units dropped (no warning) and 15% "
    "(frame.censoring.dropped_units), with and without a declared observation_end",
)
def _() -> Any:
    end = as_day(5, "date")
    return {
        "2_of_20": _late(2),
        "3_of_20": _late(3),
        "2_of_20_declared_end": _late(2, observation_end=end),
        "3_of_20_declared_end": _late(3, observation_end=end),
        "20_of_20": _late(20),
    }


# --------------------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------------------


def refusal(data: Any, **binding: Any) -> Any:
    """What binding and a whole-window read give; a refusal is recorded where it is raised."""
    return read(data, **{"metrics": [REVENUE], "views": ("daily_values",), **binding})


@call(
    "refuse.declarations",
    "role and metric declarations a panel cannot be bound with",
)
def _() -> Any:
    ds = PANEL.rename({"revenue": "ds"})
    return {
        "no_date": refusal(PANEL, date=...),
        "no_unit": refusal(PANEL, unit=...),
        "no_group": refusal(PANEL, group=...),
        "no_metrics": refusal(PANEL, metrics=...),
        "no_control": refusal(PANEL, control=...),
        "empty_metrics": refusal(PANEL, metrics=[]),
        "unknown_shape": refusal(PANEL, shape="daily"),
        "date_column_absent": refusal(PANEL, date="when"),
        "exposure_column_absent": refusal(PANEL, exposure_date="enrolled"),
        "unit_column_absent": refusal(PANEL, unit="member"),
        "metric_column_absent": refusal(PANEL, metrics=[MetricSpec(name="profit")]),
        "control_absent": refusal(PANEL, control="holdout"),
        "date_is_exposure_date": refusal(PANEL, exposure_date="day"),
        "date_is_unit": refusal(PANEL, date="user_id"),
        "metric_is_date": refusal(PANEL, metrics=[MetricSpec(name="day")]),
        "metric_named_ds": refusal(ds, metrics=[MetricSpec(name="ds")]),
        "metric_value_column_ds": refusal(
            ds, metrics=[MetricSpec(name="revenue", value_column="ds")]
        ),
        "ratio_denominator_ds": refusal(
            ds, metrics=[MetricSpec(name="r", type="ratio", numerator="visits", denominator="ds")]
        ),
        "metric_value_column_unit_id": refusal(
            PANEL.rename({"revenue": "unit_id"}),
            metrics=[MetricSpec(name="revenue", value_column="unit_id")],
        ),
        "date_named_ds": refusal(PANEL.rename({"day": "ds"}), date="ds"),
        "cluster": refusal(PANEL, cluster="country"),
        "intervention_grain": refusal(PANEL, intervention_grain="cluster"),
        "design_and_control": refusal(PANEL, design=Randomized(control_group="control")),
        "design_other_control": refusal(
            PANEL, design=Randomized(control_group="treatment"), control="control"
        ),
        "breakout_absent": refusal(PANEL, breakouts=["region"]),
        "breakout_is_metric": refusal(PANEL, breakouts=["revenue"]),
        "breakout_varies_within_unit": refusal(PANEL, breakouts=["orders"]),
        "duplicate_metric_names": refusal(PANEL, metrics=[REVENUE, REVENUE]),
        "ratio_same_column": refusal(
            PANEL,
            metrics=[
                MetricSpec(name="r", type="ratio", numerator="revenue", denominator="revenue")
            ],
        ),
        "windowed_covariate": refusal(
            PANEL,
            metrics=[
                MetricSpec(
                    name="m",
                    value_column="revenue",
                    window_days=3,
                    decision_method=Method.cuped(covariates="pre"),
                )
            ],
        ),
        "retention_covariate": refusal(
            PANEL,
            metrics=[
                MetricSpec(
                    name="m",
                    type="retention",
                    value_column="visits",
                    threshold_days=(1, 3),
                    decision_method=Method.cuped(covariates="pre"),
                )
            ],
            views=("asof_values",),
        ),
        "covariate_varies_within_unit": refusal(
            PANEL,
            metrics=[MetricSpec(name="revenue", decision_method=Method.cuped(covariates="orders"))],
        ),
    }


def edited(change: Callable[[dict[str, Any]], Any], *, kind: str = "date", rows: Any = None) -> Any:
    """The panel with ``change`` applied to each row; a row mapped to None is dropped and a
    list of rows replaces it."""
    out: list[dict[str, Any]] = []
    for row in ROWS if rows is None else rows:
        changed = change(dict(row))
        out.extend(changed if isinstance(changed, list) else [] if changed is None else [changed])
    return table(out, kind)


@call(
    "refuse.columns",
    "day columns and identities a panel refuses: time zones, times of day, mixed kinds, labels "
    "with no order, nulls, repeated unit-days, and units that change arm or exposure date",
)
def _() -> Any:
    polars = PANEL

    def cast(**columns: Any) -> pl.DataFrame:
        return polars.with_columns(**columns)

    noon = pl.col("day").cast(pl.Datetime) + pl.duration(hours=12)
    return {
        "aware_date": refusal(
            cast(day=pl.col("day").cast(pl.Datetime).dt.replace_time_zone("UTC"))
        ),
        "aware_exposure": refusal(
            cast(exposed_on=pl.col("exposed_on").cast(pl.Datetime).dt.replace_time_zone("UTC"))
        ),
        "aware_both": refusal(
            cast(
                day=pl.col("day").cast(pl.Datetime).dt.replace_time_zone("UTC"),
                exposed_on=pl.col("exposed_on").cast(pl.Datetime).dt.replace_time_zone("UTC"),
            )
        ),
        "python_aware": refusal(
            pd.DataFrame(
                [
                    {
                        **row,
                        "day": datetime.combine(as_day(row["day"], "date"), time(), UTC),
                        "exposed_on": datetime.combine(
                            as_day(row["exposed_on"], "date"), time(), UTC
                        ),
                    }
                    for row in ROWS
                ]
            )
        ),
        "time_of_day": refusal(cast(day=noon)),
        "exposure_time_of_day": refusal(
            cast(
                day=pl.col("day").cast(pl.Datetime),
                exposed_on=pl.col("exposed_on").cast(pl.Datetime) + pl.duration(hours=8),
            )
        ),
        "date_and_datetime": refusal(cast(day=pl.col("day").cast(pl.Datetime))),
        "date_and_string": refusal(cast(exposed_on=pl.col("exposed_on").cast(pl.String))),
        "date_and_number": refusal(cast(exposed_on=pl.lit(0))),
        "int_and_float": refusal(
            table(ROWS, "int").with_columns(pl.col("exposed_on").cast(pl.Float64))
        ),
        "int_and_uint": refusal(table(ROWS, "int").with_columns(pl.col("day").cast(pl.UInt32))),
        "timestamp_string_with_time": refusal(
            edited(lambda row: {**row, "day": row["day"]}, kind="midnight").with_columns(
                pl.col("day").str.replace("T00:00:00", "T09:30:00")
            )
        ),
        "slash_dates": refusal(
            polars.with_columns(
                pl.col("day").dt.strftime("%d/%m/%Y"), pl.col("exposed_on").dt.strftime("%d/%m/%Y")
            )
        ),
        "mixed_label_prefixes": refusal(
            table(ROWS, "label").with_columns(
                pl.when(pl.col("day") == "d3")
                .then(pl.lit("x3"))
                .otherwise(pl.col("day"))
                .alias("day")
            )
        ),
        "labels_that_collide": refusal(
            table(ROWS, "label").with_columns(
                pl.when((pl.col("day") == "d3") & (pl.col("user_id") < "u010"))
                .then(pl.lit("d03"))
                .otherwise(pl.col("day"))
                .alias("day")
            )
        ),
        "iso_and_midnight_labels": refusal(
            table(ROWS, "iso").with_columns(
                pl.when(pl.col("day") == as_day(3, "iso"))
                .then(pl.lit(as_day(3, "midnight")))
                .otherwise(pl.col("day"))
                .alias("day")
            )
        ),
        "impossible_iso_date": refusal(
            table(ROWS, "iso").with_columns(
                pl.col("day").str.replace(as_day(3, "iso"), "2025-02-30", literal=True)
            )
        ),
        "binary_labels": refusal(
            table(ROWS, "label").with_columns(
                pl.col("day").cast(pl.Binary), pl.col("exposed_on").cast(pl.Binary)
            )
        ),
        "boolean_days": refusal(
            cast(day=pl.col("day") > as_day(2, "date"), exposed_on=pl.lit(False))
        ),
        "null_date": refusal(
            table_with_nulls(
                {**row, "day": None} if row["user_id"] == "u003" and row["day"] == 2 else row
                for row in ROWS
            )
        ),
        "null_unit": refusal(
            table(
                [{**row, "user_id": None} if index == 5 else row for index, row in enumerate(ROWS)]
            )
        ),
        "repeated_unit_day": refusal(table([*ROWS, ROWS[3]])),
        "repeated_unit_day_other_values": refusal(table([*ROWS, {**ROWS[3], "revenue": 1.0}])),
        "unit_in_two_arms": refusal(
            edited(
                lambda row: (
                    {**row, "variant": "treatment"}
                    if row["user_id"] == "u000" and row["day"] > 2
                    else row
                )
            )
        ),
        "unit_with_two_exposure_dates": refusal(
            edited(
                lambda row: (
                    {**row, "exposed_on": 1} if row["user_id"] == "u000" and row["day"] > 2 else row
                )
            )
        ),
        "exposure_partly_null": refusal(
            table_with_nulls(
                {**row, "exposed_on": None} if row["user_id"] == "u000" and row["day"] > 2 else row
                for row in ROWS
            )
        ),
        "exposure_after_every_row": refusal(
            edited(lambda row: {**row, "exposed_on": 30} if row["user_id"] == "u000" else row),
            views=("daily_values", "asof_values"),
        ),
        "exposure_before_the_panel": refusal(
            edited(
                lambda row: {**row, "exposed_on": -5} if row["user_id"] in ("u000", "u001") else row
            ),
            metrics=[REVENUE, REVENUE_3D],
            views=("daily_values", "asof_values", "asof_values_done"),
        ),
        "one_arm_only": refusal(edited(lambda row: row if row["variant"] == "control" else None)),
        "no_rows": refusal(PANEL.head(0)),
        "no_rows_pandas": refusal(table(ROWS, lib="pandas").head(0)),
        "reserved_arm_label": refusal(
            edited(
                lambda row: {**row, "variant": "(unassigned)"} if row["user_id"] == "u001" else row
            )
        ),
    }


@call(
    "refuse.values",
    "metric values a panel refuses or reads as they are: non-finite numbers, text, flags that are "
    "not 0/1, and negative counts under retention",
)
def _() -> Any:
    def revenue(value: Any) -> Any:
        return edited(
            lambda row: (
                {**row, "revenue": value} if row["user_id"] == "u002" and row["day"] == 2 else row
            )
        )

    return {
        "nan": refusal(revenue(float("nan")), views=BRIEF),
        "inf": refusal(revenue(float("inf"))),
        "negative_inf": refusal(revenue(float("-inf"))),
        "null": refusal(revenue(None)),
        "text": refusal(PANEL.with_columns(pl.col("revenue").cast(pl.String))),
        "text_retention": refusal(
            PANEL.with_columns(pl.col("visits").cast(pl.String)),
            metrics=[RETURNED],
            views=("asof_values",),
        ),
        "boolean_mean": refusal(
            PANEL.with_columns(pl.col("active").cast(pl.Boolean)),
            metrics=[MetricSpec(name="active")],
        ),
        "boolean_bare_name": refusal(
            PANEL.with_columns(pl.col("bought").cast(pl.Boolean)),
            metrics=["bought"],
            views=("asof_values",),
        ),
        "integer_bare_name": refusal(PANEL, metrics=["visits"]),
        "float_bare_name": refusal(PANEL, metrics=["revenue"]),
        "mapping_metrics": refusal(
            PANEL, metrics={"revenue": "mean", "bought": "conversion"}, views=("asof_values",)
        ),
        "mapping_retention": refusal(PANEL, metrics={"visits": "retention"}),
        "conversion_not_binary": refusal(
            PANEL, metrics=[MetricSpec(name="visits", type="conversion")]
        ),
        "conversion_windowed_daily_flag": refusal(
            PANEL,
            metrics=[MetricSpec(name="active", type="conversion", window_days=2)],
            views=BRIEF,
        ),
        "conversion_boolean": refusal(
            PANEL.with_columns(pl.col("bought").cast(pl.Boolean)), metrics=[BOUGHT_3D], views=BRIEF
        ),
        "retention_negative_values": refusal(
            PANEL.with_columns((pl.col("visits") - 1).alias("visits")),
            metrics=[RETURNED],
            views=("asof_values",),
        ),
        "retention_fractional_values": refusal(
            PANEL.with_columns((pl.col("visits") * 0.25).alias("visits")),
            metrics=[RETURNED],
            views=("asof_values",),
        ),
        "retention_boolean_values": refusal(
            PANEL.with_columns(pl.col("active").cast(pl.Boolean)),
            metrics=[
                MetricSpec(name="m", type="retention", value_column="active", threshold_days=(1, 3))
            ],
            views=("asof_values",),
        ),
        "ratio_zero_denominators": refusal(
            PANEL.with_columns(pl.lit(0).alias("orders")),
            metrics=[PER_ORDER],
            views=("daily", "asof_values"),
        ),
    }


@call(
    "refuse.unsupported",
    "requests the day views do not support on a panel: winsorized and quantile metrics, a "
    "skip policy, a covariate method, other designs, a sequential plan and BH by segment",
)
def _() -> Any:
    from increment import AdjustmentSet, InferenceSpec, MultiplicitySpec, Winsorization

    capped = MetricSpec(name="revenue", winsorization=Winsorization(upper_value=8.0))
    capped_pct = MetricSpec(name="revenue", winsorization=Winsorization(upper_percentile=0.9))
    independent = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )

    def sequential(kind: str, metric: Any, **spec_fields: Any) -> Any:
        return read(
            PANEL,
            metrics=[metric],
            design=independent,
            control=...,
            plan=AnalysisPlan(
                primary=metric.name, inference=InferenceSpec(kind=kind, **spec_fields)
            ),
        )

    return {
        "winsorized_value": read(PANEL, metrics=[capped]),
        "winsorized_percentile": read(PANEL, metrics=[capped_pct]),
        "winsorized_window": read_spec(
            PANEL,
            spec(
                name="m",
                value_column="revenue",
                window_days=3,
                winsorization=Winsorization(upper_value=8.0),
            ),
        ),
        "quantile": read(PANEL, metrics=[MEDIAN], whole=False),
        "cuped_metric": read(
            PANEL,
            metrics=[MetricSpec(name="revenue", decision_method=Method.cuped(covariates="pre"))],
        ),
        "cuped_sensitivity": read(
            PANEL,
            metrics=[
                MetricSpec(name="revenue", sensitivity_methods=(Method.cuped(covariates="pre"),))
            ],
            views=LIFTS,
        ),
        "cuped_at_run": read(
            PANEL, metrics=[REVENUE], options={"decision_method": Method.cuped(covariates="pre")}
        ),
        "observational": read(
            PANEL,
            metrics=[REVENUE],
            design=Observational(
                control_group="control", adjustment=AdjustmentSet(covariates=("pre",))
            ),
            control=...,
        ),
        "sequential_asymptotic": sequential("asymptotic_mean", REVENUE),
        "sequential_always_valid": sequential("always_valid", BOUGHT_3D),
        "sequential_without_exposure_date": read(
            PANEL,
            metrics=[REVENUE],
            design=independent,
            control=...,
            exposure_date=None,
            plan=AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")),
            views=(),
        ),
        "bh_by_segment": read(
            PANEL,
            metrics=[REVENUE],
            breakouts=["country"],
            plan=AnalysisPlan(
                primary="revenue", view_multiplicity=MultiplicitySpec(correction="bh")
            ),
            views=[segmented(name) for name in ("daily", "asof", "asof_values")],
            whole=False,
        ),
        "bonferroni_by_segment": read(
            PANEL,
            metrics=[REVENUE],
            breakouts=["country"],
            plan=AnalysisPlan(
                primary="revenue", view_multiplicity=MultiplicitySpec(correction="bonferroni")
            ),
            views=[segmented(name) for name in ("daily", "asof")],
            whole=False,
        ),
        "estimands_late": read(
            PANEL, metrics=[REVENUE], views=LIFTS, options={"estimands": ["late"]}
        ),
        "estimands_unknown": read(
            PANEL, metrics=[REVENUE], views=LIFTS, options={"estimands": ["ate"]}
        ),
        "estimands_itt": read(
            PANEL, metrics=[REVENUE], views=("asof",), options={"estimands": ["itt"]}
        ),
        "population_triggered": read(
            PANEL, metrics=[REVENUE], views=("asof",), options={"population": "triggered"}
        ),
        "unknown_metric_selected": read(
            PANEL, metrics=[REVENUE], views=("asof",), options={"metrics": ["profit"]}
        ),
        "undeclared_segment": read(
            PANEL, metrics=[REVENUE], views=[segmented("daily_values")], whole=False
        ),
        "unknown_segment": read(
            PANEL,
            metrics=[REVENUE],
            breakouts=["country"],
            views=[segmented("daily_values", "region"), segmented("asof", "region")],
            whole=False,
        ),
    }


@call(
    "refuse.argument_types",
    "arguments of the wrong type: the frame, the roles, the metrics, the views and the run options",
)
def _() -> Any:
    experiment, reader = from_frame(PANEL, shape="panel", metrics=[REVENUE], **BIND)
    daily = View.daily()
    with reader:
        runs = {
            "views_not_a_sequence": attempt(
                lambda: run(experiment.with_views(daily), reader, views=daily)
            ),
            "views_of_strings": attempt(lambda: run(experiment, reader, views=("daily",))),
            "with_views_string": attempt(lambda: experiment.with_views("daily")),
            "readout_of_undeclared_view": attempt(lambda: run(experiment, reader).readout(daily)),
            "readout_of_string": attempt(lambda: run(experiment, reader).readout("daily")),
            "to_frame_unknown_backend": attempt(
                lambda: (
                    run(experiment.with_views(daily), reader)
                    .readout(daily)
                    .to_frame(backend="arrow")
                )
            ),
            "to_frame_summary_of_values": attempt(
                lambda: (
                    run(experiment.with_views(VIEWS["daily_values"]), reader)
                    .readout(VIEWS["daily_values"])
                    .to_frame(columns="summary")
                )
            ),
            "to_frame_summary_of_lift": attempt(
                lambda: (
                    run(experiment.with_views(daily), reader)
                    .readout(daily)
                    .to_frame(columns="summary")
                )
            ),
            "to_frame_unknown_column": attempt(
                lambda: (
                    run(experiment.with_views(daily), reader)
                    .readout(daily)
                    .to_frame(columns=["nope"])
                )
            ),
        }
    return {
        "lazy_frame": refusal(PANEL.lazy()),
        "list_of_rows": refusal(PANEL.to_dicts()),
        "dict_of_columns": refusal(PANEL.to_dict(as_series=False)),
        "none": refusal(None),
        "date_not_a_string": refusal(PANEL, date=1),
        "exposure_date_not_a_string": refusal(PANEL, exposure_date=["exposed_on"]),
        "metrics_string": refusal(PANEL, metrics="revenue"),
        "metrics_of_numbers": refusal(PANEL, metrics=[1]),
        "metric_type_unknown": {"declare": spec(name="revenue", type="daily")},
        "window_days_list": {"declare": spec(name="revenue", window_days=[3])},
        "threshold_days_mapping": {
            "declare": spec(
                name="r", type="retention", value_column="visits", threshold_days={"a": 1}
            )
        },
        "breakouts_string": refusal(PANEL, breakouts="country"),
        "control_number": refusal(PANEL, control=0),
        **runs,
    }


# --------------------------------------------------------------------------------------
# Dataframe libraries, in and out
# --------------------------------------------------------------------------------------


def native(collection: Any, backend: str | None = None) -> dict[str, Any]:
    frame = collection.to_frame() if backend is None else collection.to_frame(backend=backend)
    return {
        "class": f"{type(frame).__module__.split('.')[0]}.{type(frame).__name__}",
        "frame": frame,
    }


def _library(lib: str, kind: str) -> None:
    @call(
        f"library.{lib}_{kind}",
        f"a {lib} panel with {kind} day columns: results in the input's own library by default "
        "and in each library on request",
    )
    def _() -> Any:
        data = table(ROWS, kind, lib)
        experiment, reader = from_frame(data, shape="panel", metrics=[REVENUE, RETURNED], **BIND)
        views = {name: VIEWS[name] for name in ("daily_values", "asof", "asof_values")}
        out: dict[str, Any] = {}
        with reader:
            result = run(experiment.with_views(*views.values()), reader, metrics=["revenue"])
            out["whole"] = attempt(lambda: native(result.readout(View.overall())))
            for name, view in views.items():
                out[name] = attempt(lambda v=view: native(result.readout(v)))
            for backend in ("polars", "pandas", "pyarrow"):
                out[f"asof_values_to_{backend}"] = attempt(
                    lambda b=backend: native(result.readout(views["asof_values"]), b)
                )
            out["retention_asof_values"] = attempt(
                lambda: native(
                    run(
                        experiment.with_views(views["asof_values"]),
                        reader,
                        views=(views["asof_values"],),
                        metrics=["returned"],
                    ).readout(views["asof_values"])
                )
            )
        out["moments"] = moments_of(data, metrics=[REVENUE_3D], grains=("asof",))
        return out


for _lib, _kinds in {
    "polars": ("date", "datetime", "iso", "midnight", "label", "int", "float"),
    "pandas": ("date", "datetime", "iso", "int"),
    "pyarrow": ("date", "datetime", "iso", "int"),
}.items():
    for _kind_name in _kinds:
        _library(_lib, _kind_name)


@call(
    "library.other_inputs",
    "pandas nullable and Arrow-backed columns, categorical arms, integer unit ids and a pandas "
    "datetime column with a time zone",
)
def _() -> Any:
    frame = table(ROWS, "datetime", "pandas")
    views = ("asof_values",)
    return {
        "nullable_dtypes": read(
            frame.convert_dtypes(), metrics=[REVENUE_3D], views=views, backend="pandas"
        ),
        "arrow_dtypes": read(
            frame.convert_dtypes(dtype_backend="pyarrow"),
            metrics=[REVENUE_3D],
            views=views,
            backend="pandas",
        ),
        "categorical_arm": read(
            frame.assign(variant=frame["variant"].astype("category")),
            metrics=[REVENUE_3D],
            views=views,
        ),
        "integer_unit": read(
            frame.assign(user_id=frame["user_id"].str[1:].astype(int)),
            metrics=[REVENUE_3D],
            views=views,
        ),
        "period_days": read(
            frame.assign(
                day=frame["day"].dt.to_period("D"), exposed_on=frame["exposed_on"].dt.to_period("D")
            ),
            metrics=[REVENUE_3D],
            views=views,
        ),
        "aware_pandas": read(
            frame.assign(
                day=frame["day"].dt.tz_localize("UTC"),
                exposed_on=frame["exposed_on"].dt.tz_localize("UTC"),
            ),
            metrics=[REVENUE_3D],
            views=views,
        ),
        "polars_categorical_and_enum": read(
            PANEL.with_columns(
                pl.col("variant").cast(pl.Categorical), pl.col("user_id").cast(pl.Categorical)
            ),
            metrics=[REVENUE_3D],
            views=views,
        ),
        "polars_date_strings_chunked": read(
            pl.concat([table(ROWS[:40], "iso"), table(ROWS[40:], "iso")], rechunk=False),
            metrics=[REVENUE_3D],
            views=views,
        ),
    }


# --------------------------------------------------------------------------------------
# The warehouse path: the panel's rows as an event log in an in-memory DuckDB database
# --------------------------------------------------------------------------------------

EVENT_SCHEMA = {
    "user_id": pl.String,
    "group_id": pl.String,
    "experiment_id": pl.String,
    "ts": pl.Datetime,
    "event": pl.String,
    "revenue": pl.Float64,
    "country_code": pl.String,
    "pre_spend": pl.Float64,
}


def at(offset: int, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(START + timedelta(days=offset), time(hour, minute))


def event_rows(
    rows: Iterable[Mapping[str, Any]] = ROWS,
    *,
    experiment: str = "exp",
    saw: bool = False,
    clicked: bool = False,
    history: bool = False,
) -> list[dict[str, Any]]:
    """The panel as events: one ``enroll`` per unit at 08:00 of its exposure day, then per
    unit-day a ``purchase`` carrying the revenue, one ``visit`` and one ``order`` per count and
    a ``checkout`` when bought. ``saw`` adds a trigger event for about two units in three, on the
    exposure day or the next; ``clicked`` an uptake event; ``history`` a purchase and, for
    most units, a visit before exposure.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def event(row: Mapping[str, Any], when: datetime, name: str, **fields: Any) -> None:
        blank = {"group_id": None, "experiment_id": None, "revenue": None, "pre_spend": None}
        out.append(
            {
                **blank,
                "user_id": row["user_id"],
                "ts": when,
                "event": name,
                "country_code": row.get("country"),
                **fields,
            }
        )

    for row in rows:
        unit = int(row["user_id"][1:])
        if row["user_id"] not in seen:
            seen.add(row["user_id"])
            exposure = row["exposed_on"]
            event(row, at(exposure, 8), "enroll", group_id=row["variant"], experiment_id=experiment)
            if saw and jitter(unit, 11) < 0.67:
                event(row, at(exposure + unit % 2, 10), "saw")
            if clicked and jitter(unit, 12) < (0.7 if row["variant"] != "control" else 0.2):
                event(row, at(exposure + unit % 3, 11), "clicked")
            if history:
                event(row, at(exposure - 2, 12), "purchase", revenue=row.get("pre", 1.0))
                if jitter(unit, 13) < 0.6:
                    event(row, at(exposure - 2, 13), "visit")
        if row["day"] < row["exposed_on"]:
            event(row, at(row["day"], 12), "purchase", revenue=row["revenue"])
            continue
        if row["revenue"]:
            event(row, at(row["day"], 12), "purchase", revenue=row["revenue"])
        for index in range(row.get("visits", 0)):
            event(row, at(row["day"], 13, index), "visit")
        for index in range(row.get("orders", 0)):
            event(row, at(row["day"], 14, index), "order")
        if row.get("bought"):
            event(row, at(row["day"], 15), "checkout")
    return out


def warehouse(events: Iterable[Mapping[str, Any]] | None = None, **tables: Any) -> Any:
    """An in-memory DuckDB connection holding the ``events`` table (and any other given)."""
    import ibis

    con = ibis.duckdb.connect()
    # One thread: DuckDB sums in the order its threads finish, which moves the last digit.
    con.raw_sql("SET threads = 1")
    rows = event_rows() if events is None else list(events)
    con.create_table("events", pl.DataFrame(rows, schema=EVENT_SCHEMA).to_arrow())
    for name, rows_of in tables.items():
        con.create_table(name, rows_of)
    return con


FACTS = [
    {"name": "enroll", "column": None},
    {"name": "purchase", "column": "revenue"},
    {"name": "visit", "column": None},
    {"name": "order", "column": None},
    {"name": "checkout", "column": None},
    {"name": "saw", "column": None},
    {"name": "clicked", "column": None},
]
USER = "user_id"
WAREHOUSE_KINDS: dict[str, dict[str, Any]] = {
    "mean": {
        "name": "revenue",
        "type": "mean",
        "fact": "purchase",
        "aggregation": "sum",
        "window_days": None,
    },
    "mean_windowed": {
        "name": "revenue_3d",
        "type": "mean",
        "fact": "purchase",
        "aggregation": "sum",
        "window_days": 3,
    },
    "conversion": {"name": "bought", "type": "conversion", "fact": "checkout", "window_days": None},
    "conversion_windowed": {
        "name": "bought_3d",
        "type": "conversion",
        "fact": "checkout",
        "window_days": 3,
    },
    "ratio": {
        "name": "per_order",
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": None},
        "denominator": {"fact": "order", "aggregation": "count", "window_days": None},
    },
    "ratio_windowed": {
        "name": "per_order_3d",
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 3},
        "denominator": {"fact": "order", "aggregation": "count", "window_days": 3},
    },
    "retention_bounded": {
        "name": "returned",
        "type": "retention",
        "fact": "visit",
        "threshold_days": [1, 3],
    },
    "retention_unbounded": {
        "name": "returned_ever",
        "type": "retention",
        "fact": "visit",
        "threshold_days": 2,
    },
}


def definitions(
    metrics: Sequence[Mapping[str, Any]],
    *,
    start: Any = 0,
    end: Any = 2,
    observation_end: Any = 6,
    plan: Mapping[str, Any] | None = None,
    breakouts: bool = False,
    top: Mapping[str, Any] | None = None,
    **experiment: Any,
) -> dict[str, Any]:
    """A definitions document over the ``events`` table; day offsets become ISO dates."""

    def day(value: Any) -> Any:
        return as_day(value, "iso") if isinstance(value, int) else value

    names = [metric["name"] for metric in metrics]
    declared = {
        "name": "exp",
        "exposure": "enrolled",
        "unit": USER,
        "start": day(start),
        "control_group": "control",
        "plan": plan or {"primary": names[0], **({"secondaries": names[1:]} if names[1:] else {})},
        **({"end": day(end)} if end is not None else {}),
        **({"observation_end": day(observation_end)} if observation_end is not None else {}),
        **({"breakouts": [{"property": "country"}]} if breakouts else {}),
        **experiment,
    }
    source = {
        "name": "events",
        "sql": "SELECT * FROM events",
        "timestamp_column": "ts",
        "entities": [USER],
        "facts": FACTS,
        "properties": [
            {"name": "country", "column": "country_code", "dtype": "string", "as_of": "static"}
        ],
    }
    return {
        "dialect": "duckdb",
        "fact_sources": [source],
        "exposures": [
            {"name": "enrolled", "fact": "enroll"},
            {"name": "saw_surface", "fact": "saw"},
        ],
        "metrics": [{"entity": USER, **metric} for metric in metrics],
        "experiments": [declared],
        **dict(top or {}),
    }


def read_definitions(
    document: Mapping[str, Any] | str,
    con: Any = None,
    *,
    experiment_name: str = "exp",
    binding: Mapping[str, Any] | None = None,
    **reading: Any,
) -> dict[str, Any]:
    """Write the definitions to a temporary directory, bind them to the warehouse and read.

    A JSON document is YAML, so the definitions file holds ``document`` as JSON; a string is
    written as given.
    """
    import json

    text = document if isinstance(document, str) else json.dumps(document, indent=1)
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "definitions.yaml").write_text(text)
        try:
            experiment, reader = from_definitions(
                directory,
                warehouse() if con is None else con,
                experiment_name=experiment_name,
                **dict(binding or {}),
            )
        except Exception as error:
            return {"bind": refused(error)}
        return read_pair(experiment, reader, **reading)


def _warehouse_kind(name: str) -> None:
    @call(
        f"warehouse.{name}",
        f"{name} metric from event definitions: whole window and all six views, the same units "
        "and days as the panel",
    )
    def _() -> Any:
        return read_definitions(definitions([WAREHOUSE_KINDS[name]]))


for _name in WAREHOUSE_KINDS:
    _warehouse_kind(_name)


def each_metric(document: Mapping[str, Any], con: Any = None, **reading: Any) -> dict[str, Any]:
    """Read each declared metric on its own from one bound experiment.

    Two or more summed metrics of one fact source are reduced together in the warehouse, and the
    last digit of those sums differs from run to run; a metric read alone repeats exactly. Calls
    that read several such metrics in one run record :func:`agreeing` instead of the numbers.
    """
    connection = warehouse() if con is None else con
    return {
        metric["name"]: read_definitions(
            document, connection, **{**reading, "options": {"metrics": [metric["name"]]}}
        )
        for metric in document["metrics"]
    }


ROW_KEYS = ("metric", "ds", "group_id", "method", "estimand", "dimension_value")
ROW_CELLS = (
    *ROW_KEYS,
    "analysis_population",
    "ds_basis",
    "unavailable",
    "n",
    "n_control",
    "n_treat",
    "value",
    "lb",
    "ub",
    "mean_control",
    "mean_treat",
    "lift",
    "abs_diff",
    "abs_se",
    "abs_lb",
    "abs_ub",
    "p_value",
    "stat_sig",
    "reference_kind",
    "reference_df",
    "abs_reference_df",
    "low_reliability",
    "sampling_available",
    "sampling_reason_code",
)


def result_metrics(frame: pl.DataFrame) -> list[str]:
    return list(dict.fromkeys(frame.get_column("metric").to_list()))


def cells(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """The cells of a result frame that belong to its rows, keyed and ordered by row identity."""
    rows = norm(frame.select([name for name in ROW_CELLS if name in frame.columns]))["$rows"]
    return sorted(rows, key=lambda row: [str(row.get(key)) for key in ROW_KEYS])


def exact_cells(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Row cells that are not floats: labels, days, counts, flags and reasons."""
    return [
        {
            key: value
            for key, value in row.items()
            if not (isinstance(value, str) and value.startswith("float:"))
        }
        for row in cells(frame)
    ]


def agreeing(
    together: pl.DataFrame, alone: pl.DataFrame, tolerance: float = 1e-12
) -> dict[str, Any]:
    """Whether two result frames hold the same row cells: floats within a relative tolerance,
    everything else equal. The cells that differ are listed."""
    left, right = flatten(cells(together)), flatten(cells(alone))
    differing = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        if a == b:
            continue
        if all(isinstance(v, str) and v.startswith("float:") for v in (a, b)):
            x, y = float(a[6:]), float(b[6:])
            if abs(x - y) <= tolerance * max(abs(x), abs(y)):
                continue
        differing.append(key)
    return {"cells": len(left), "differing": differing}


@call(
    "warehouse.moments_parity",
    "the same rows through the panel with the warehouse's observation end: as-of values of every "
    "metric kind, to set beside warehouse.*",
)
def _() -> Any:
    metrics = [m for name, m in KINDS.items() if name != "quantile"]
    return read(
        PANEL,
        metrics=metrics,
        observation_end=as_day(6, "date"),
        views=("asof_values", "asof_values_done"),
    )


# --------------------------------------------------------------------------------------
# Documented examples on the warehouse (docs/guides/data-model.md, docs/guides/metric-types.md)
# --------------------------------------------------------------------------------------


@call(
    "doc.data_model_warehouse",
    "docs/guides/data-model.md: the one-file definitions example with a one-day window, read "
    "whole and by day, then reopened offline from its catalog",
)
def _() -> Any:
    import ibis

    demo_rows = []
    for i, revenue in enumerate([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0]):
        for event in ["page_view", "purchase"]:
            demo_rows.append(
                {
                    "user_id": f"u{i}",
                    "group_id": "control" if i < 4 else "treatment",
                    "experiment_id": "demo",
                    "ts": datetime(2025, 1, 1, 12, 1 if event == "purchase" else 0),
                    "event": event,
                    "revenue": revenue if event == "purchase" else None,
                }
            )
    demo_rows.append(
        {
            "user_id": "background",
            "group_id": None,
            "experiment_id": None,
            "ts": datetime(2025, 1, 3, 12),
            "event": "purchase",
            "revenue": 1.0,
        }
    )
    demo_con = ibis.duckdb.connect()
    demo_con.create_table("demo_events", pl.DataFrame(demo_rows).to_arrow())
    out: dict[str, Any] = {}
    with (
        tempfile.TemporaryDirectory() as definitions_directory,
        tempfile.TemporaryDirectory() as cache,
    ):
        Path(definitions_directory, "demo.yaml").write_text("""\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: page_view, column: null}
      - {name: purchase, column: revenue}
exposures:
  - {name: enrolled, fact: page_view}
metrics:
  - {name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum, window_days: 1}
experiments:
  - name: demo
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {primary: revenue}
""")
        catalog_path = Path(cache, "experiments.json")
        experiment, reader = from_definitions(
            definitions_directory, demo_con, experiment_name="demo", catalog_path=catalog_path
        )
        out = read_pair(experiment, reader)
        offline_experiment, offline_reader = from_definitions(
            definitions_directory, experiment_name="demo", catalog_path=catalog_path
        )
        out["offline_same_hash"] = attempt(lambda: offline_experiment.hash() == experiment.hash())
        out["offline_daily"] = view_of(offline_experiment, offline_reader, VIEWS["daily_values"])
    return out


LONG_ROWS = panel_rows(units=24, days=17, cohorts=2, skip=0.5, seed=3)
RETENTION_YAML = [
    {
        "type": "retention",
        "name": "d7_retention",
        "description": "User returned at least once during days 7-13 post-exposure",
        "preferred_direction": "increase",
        "fact": "visit",
        "threshold_days": [7, 14],
    },
    {
        "type": "retention",
        "name": "ever_returned_d7",
        "description": "User returned at least once on or after day 7",
        "preferred_direction": "increase",
        "fact": "visit",
        "threshold_days": 7,
    },
]


@call(
    "doc.retention_bands",
    "docs/guides/metric-types.md: the bounded band [7, 14) and the unbounded band [7, inf) from "
    "event definitions; the cohort series, the monitoring series and the completed-window gate",
)
def _() -> Any:
    con = warehouse(event_rows(LONG_ROWS))
    document = definitions(RETENTION_YAML, end=1, observation_end=16)
    return {
        "bounded": read_definitions(document, con, options={"metrics": ["d7_retention"]}),
        "unbounded": read_definitions(document, con, options={"metrics": ["ever_returned_d7"]}),
        "window_days_on_retention": read_definitions(
            definitions([{**RETENTION_YAML[0], "window_days": 7}], end=1, observation_end=16),
            con,
            views=(),
        ),
        "panel_bounded": read(
            table(LONG_ROWS),
            metrics=[
                MetricSpec(
                    name="d7_retention",
                    type="retention",
                    value_column="visits",
                    threshold_days=(7, 14),
                )
            ],
            observation_end=as_day(16, "date"),
        ),
        "panel_unbounded": read(
            table(LONG_ROWS),
            metrics=[
                MetricSpec(
                    name="ever_returned_d7",
                    type="retention",
                    value_column="visits",
                    threshold_days=7,
                )
            ],
            observation_end=as_day(16, "date"),
            views=("asof", "asof_values"),
        ),
    }


@call(
    "doc.band_that_never_closes",
    "docs/guides/metric-types.md: without observation_end the horizon is the experiment's end and "
    "late units' bands cannot close; observation_end = end + b closes every band",
)
def _() -> Any:
    con = warehouse(event_rows(LONG_ROWS))
    views = ("asof_values", "asof_values_done", "daily_values")
    return {
        "no_observation_end": read_definitions(
            definitions(RETENTION_YAML[:1], end=1, observation_end=None), con, views=views
        ),
        "end_plus_7": read_definitions(
            definitions(RETENTION_YAML[:1], end=1, observation_end=8), con, views=views
        ),
        "end_plus_14": read_definitions(
            definitions(RETENTION_YAML[:1], end=1, observation_end=15), con, views=views
        ),
        "running": read_definitions(
            definitions(RETENTION_YAML[:1], end=None, observation_end=None), con, views=views
        ),
    }


@call(
    "doc.day_boundary",
    "docs/guides/metric-types.md: day_boundary moves the exposure day and every day bucket: UTC, "
    "UTC-09:00 on the experiment, UTC+05:30 as the definitions default, both ends of the range, and "
    "a named zone and offsets outside the range refused",
)
def _() -> Any:
    metrics = [WAREHOUSE_KINDS["mean_windowed"], WAREHOUSE_KINDS["retention_bounded"]]
    views = ("daily_values", "asof_values", "asof_values_done")
    con = warehouse()
    return {
        "utc": read_definitions(
            definitions(metrics, start=-1, day_boundary="UTC"), con, views=views
        ),
        "utc_minus_9": read_definitions(
            definitions(metrics, start=-1, day_boundary="UTC-09:00"), con, views=views
        ),
        "default_utc_plus_5_30": read_definitions(
            definitions(metrics, start=-1, top={"day_boundary": "UTC+05:30"}), con, views=views
        ),
        "named_zone": read_definitions(
            definitions(metrics, start=-1, day_boundary="America/New_York"), con, views=()
        ),
        **{
            zone: read_definitions(
                definitions(metrics, start=-1, day_boundary=zone), con, views=("asof_values",)
            )
            for zone in ("UTC+14:00", "UTC-14:00", "UTC+14:01", "UTC-15:00", "UTC+5", "-05:00")
        },
    }


@call(
    "doc.event_at_the_exposure_instant",
    "docs/guides/data-model.md: an outcome event at the exact exposure timestamp counts in no "
    "window; one a minute later counts on day 0",
)
def _() -> Any:
    base = event_rows()
    enrolls = [row for row in base if row["event"] == "enroll"]
    same_instant = [
        {**row, "event": "purchase", "group_id": None, "experiment_id": None, "revenue": 500.0}
        for row in enrolls
    ]
    minute_later = [{**row, "ts": row["ts"] + timedelta(minutes=1)} for row in same_instant]
    document = definitions([WAREHOUSE_KINDS["mean_windowed"]])
    views = ("daily_values",)
    return {
        "at_the_instant": read_definitions(document, warehouse(base + same_instant), views=views),
        "a_minute_later": read_definitions(document, warehouse(base + minute_later), views=views),
    }


# --------------------------------------------------------------------------------------
# Warehouse options and refusals
# --------------------------------------------------------------------------------------


@call(
    "warehouse.horizon",
    "the warehouse horizon: a declared observation_end, the experiment's end, a running "
    "experiment, and an observation_end before the windows close",
)
def _() -> Any:
    metrics = [WAREHOUSE_KINDS["mean_windowed"], WAREHOUSE_KINDS["retention_bounded"]]
    views = ("daily_values", "asof_values", "asof_values_done")
    con = warehouse()
    return {
        label: read_definitions(
            definitions(metrics, end=end, observation_end=observed), con, views=views
        )
        for label, (end, observed) in {
            "observation_end_6": (2, 6),
            "observation_end_3": (2, 3),
            "end_only": (2, None),
            "running": (None, None),
            "observation_end_30": (2, 30),
            "end_before_last_cohort": (1, 6),
        }.items()
    }


@call(
    "warehouse.stale_and_empty_facts",
    "a fact whose loaded data stops before the windows close censors its metric and warns; a "
    "fact with no rows scores every unit zero and warns",
)
def _() -> Any:
    events = [row for row in event_rows() if row["event"] != "visit" or row["ts"] < at(3, 0)]
    metrics = [
        WAREHOUSE_KINDS["retention_bounded"],
        WAREHOUSE_KINDS["mean_windowed"],
        {"name": "clicks", "type": "conversion", "fact": "clicked", "window_days": 3},
    ]
    return each_metric(
        definitions(metrics),
        warehouse(events),
        views=("daily_values", "asof_values", "asof_values_done"),
    )


@call(
    "warehouse.several_metrics_one_run",
    "five metric kinds declared together on the warehouse: whole window, daily lift with the "
    "retention cohort series beside calendar series, and as-of lift, from one run",
)
def _() -> Any:
    kinds = ("mean", "mean_windowed", "conversion_windowed", "ratio", "retention_bounded")
    document = definitions([WAREHOUSE_KINDS[kind] for kind in kinds])
    names = ("daily", "daily_values", "asof", "asof_values_done")
    with tempfile.TemporaryDirectory() as directory:
        import json

        Path(directory, "definitions.yaml").write_text(json.dumps(document))
        experiment, reader = from_definitions(directory, warehouse(), experiment_name="exp")
        with reader:
            result = run(experiment.with_views(*(VIEWS[name] for name in names)), reader)
            together = {
                name: result.readout(VIEWS[name]).to_frame(backend="polars") for name in names
            }
            together["whole"] = result.readout(View.overall()).to_frame(backend="polars")
            together["live"] = (
                run(
                    experiment.with_views(VIEWS["daily_values"]),
                    reader,
                    views=(VIEWS["daily_values"],),
                    coherence="live",
                )
                .readout(VIEWS["daily_values"])
                .to_frame(backend="polars")
            )
            alone = {}
            for name in (*names, "whole", "live"):
                view = (
                    View.overall()
                    if name == "whole"
                    else VIEWS["daily_values" if name == "live" else name]
                )
                declared = experiment if name == "whole" else experiment.with_views(view)
                alone[name] = pl.concat(
                    [
                        run(declared, reader, views=(view,), metrics=[metric])
                        .readout(view)
                        .to_frame(backend="polars")
                        for metric in result_metrics(together[name])
                    ],
                    how="diagonal_relaxed",
                )
    return {
        name: {
            "labels_and_counts": exact_cells(frame),
            "numbers_as_alone": agreeing(frame, alone[name]),
        }
        for name, frame in together.items()
    }


@call(
    "warehouse.refusals",
    "day views the warehouse path refuses: a clustered experiment, winsorized and quantile "
    "metrics, an unknown or undeclared segment, a trigger that is not declared, and an "
    "unbounded band under the completed-window gate",
)
def _() -> Any:
    con = warehouse()
    mean = WAREHOUSE_KINDS["mean_windowed"]
    capped = {**mean, "name": "capped", "winsorization": {"upper_value": 8.0}}
    median = {
        "name": "median",
        "type": "quantile",
        "fact": "purchase",
        "quantile": 0.5,
        "aggregation": "sum",
    }
    distinct = {**mean, "name": "distinct", "aggregation": "count_distinct"}
    by_trigger = [triggered(name) for name in ("daily_values", "asof")]
    return {
        "clustered": read_definitions(definitions([mean], cluster="country"), con),
        "clustered_triggered": read_definitions(
            definitions([mean], cluster="country", trigger="saw_surface"),
            warehouse(event_rows(saw=True)),
            binding={"source_snapshot_evidence": snapshot_evidence()},
            views=by_trigger,
            whole=False,
        ),
        "winsorized": read_definitions(definitions([capped]), con),
        "quantile": read_definitions(definitions([median]), con),
        "count_distinct": read_definitions(
            definitions([distinct]), con, views=("daily_values", "asof_values")
        ),
        "undeclared_segment": read_definitions(
            definitions([mean]),
            con,
            views=[segmented("daily_values"), segmented("asof")],
            whole=False,
        ),
        "unknown_segment": read_definitions(
            definitions([mean], breakouts=True),
            con,
            views=[segmented("daily_values", "region")],
            whole=False,
        ),
        "no_trigger": read_definitions(definitions([mean]), con, views=by_trigger, whole=False),
        "trigger_without_evidence": read_definitions(
            definitions([mean], trigger="saw_surface"),
            warehouse(event_rows(saw=True)),
            views=by_trigger,
            whole=False,
        ),
        "mixed_window_ratio": read_definitions(
            definitions(
                [
                    {
                        "name": "r",
                        "type": "ratio",
                        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 3},
                        "denominator": {"fact": "order", "aggregation": "count", "window_days": 5},
                    }
                ]
            ),
            con,
            views=(),
        ),
        "window_days_zero": read_definitions(
            definitions([{**mean, "window_days": 0}]), con, views=()
        ),
        "band_reversed": read_definitions(
            definitions([{**WAREHOUSE_KINDS["retention_bounded"], "threshold_days": [3, 1]}]),
            con,
            views=(),
        ),
    }


def triggered(name: str) -> tuple[str, Any]:
    return f"{name}_triggered", VIEWS[name].model_copy(update={"population": "triggered"})


def snapshot_evidence(day: int = 7) -> Any:
    from increment.artifacts import SourceSnapshotEvidence

    cutoff = datetime.combine(START + timedelta(days=day), time(), UTC)
    return SourceSnapshotEvidence(cutoff, {"events": cutoff})


@call(
    "warehouse.triggered",
    "a declared trigger with certified source evidence: daily and as-of values and lift of the "
    "triggered population, whose units enter on their trigger day, beside the assigned ones",
)
def _() -> Any:
    metrics = [WAREHOUSE_KINDS["mean_windowed"], WAREHOUSE_KINDS["retention_bounded"]]
    names = ("daily", "daily_values", "asof", "asof_values_done")
    return read_definitions(
        definitions(metrics, trigger="saw_surface"),
        warehouse(event_rows(saw=True)),
        binding={"source_snapshot_evidence": snapshot_evidence()},
        views=[*(triggered(name) for name in names), "asof_values_done"],
        whole=False,
        then=lambda experiment, reader: {
            "whole_triggered": run(
                experiment.with_views(View.overall(population="triggered")),
                reader,
                views=(View.overall(population="triggered"),),
            )
            .readout(View.overall(population="triggered"))
            .to_frame(backend="polars"),
            "trigger_rates": workflows.trigger_rates(experiment, reader),
        },
    )


# --------------------------------------------------------------------------------------
# Each public way data comes in: the same unit-days through every entry point
# (docs/reference/capabilities-by-entry-point.md)
# --------------------------------------------------------------------------------------

PATH_KINDS = ("mean", "mean_windowed", "conversion_windowed", "ratio", "retention_bounded")
PATH_VIEWS = ("daily_values", "asof", "asof_values_done")


def path_specs() -> list[Any]:
    return [KINDS[kind] for kind in PATH_KINDS]


@call(
    "path.panel",
    "unit panel: whole window, daily values, as-of lift and completed-window as-of values",
)
def _() -> Any:
    return read(PANEL, metrics=path_specs(), observation_end=as_day(6, "date"), views=PATH_VIEWS)


@call(
    "path.summary",
    "unit summary of the same units: whole window of the unwindowed metrics; day views and windows refuse",
)
def _() -> Any:
    summary = (
        PANEL.group_by("user_id")
        .agg(
            pl.col("variant").first(),
            pl.col("revenue").sum(),
            pl.col("orders").sum(),
            pl.col("bought").max(),
        )
        .sort("user_id")
    )
    roles = {"shape": "summary", "date": ..., "exposure_date": ...}
    experiment, reader = from_frame(
        summary,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[REVENUE],
    )
    with reader:
        one_run = attempt(
            lambda: (
                run(experiment.with_views(VIEWS["daily"]), reader)
                .readout(View.overall())
                .to_frame()
            )
        )
    return {
        "unwindowed": read(
            summary,
            metrics=[REVENUE, PER_ORDER, BOUGHT],
            views=[*PATH_VIEWS, triggered("daily_values"), triggered("asof")],
            **roles,
        ),
        "whole_and_daily_in_one_run": one_run,
        "windowed": read(summary, metrics=[REVENUE_3D], views=(), **roles),
        "retention": read(
            summary,
            metrics=[
                MetricSpec(
                    name="returned", type="retention", value_column="bought", threshold_days=(1, 3)
                )
            ],
            views=(),
            **roles,
        ),
    }


@call(
    "path.definitions",
    "warehouse definitions over the same unit-days as events: the same views, each metric read on "
    "its own from the one declared experiment",
)
def _() -> Any:
    return each_metric(
        definitions([WAREHOUSE_KINDS[kind] for kind in PATH_KINDS]), views=PATH_VIEWS
    )


# Columns that name the publication, a random identifier, or are digests over it.
ARTIFACT_IDENTITY = (
    "source_snapshot_id",
    "effective_modes",
    "retained_family",
    "family_id",
    "artifact_manifest_sha256",
    "artifact_relation_digests",
)


@call(
    "path.unit_day_artifact",
    "a unit-day artifact published from the definitions and read back: the same views; by "
    "segment and for a triggered population with and without their extensions",
)
def _() -> Any:
    import json

    from increment.artifacts import (
        WarehouseArtifactStore,
        artifact_context,
        publish_unit_day_artifact,
        unit_day_artifact_extension_catalog,
    )

    document = definitions(
        [WAREHOUSE_KINDS[kind] for kind in PATH_KINDS], breakouts=True, trigger="saw_surface"
    )
    con = warehouse(event_rows(saw=True))
    con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
    extra = [
        segmented("daily_values"),
        segmented("asof"),
        triggered("daily_values"),
        triggered("asof"),
        ("breakout", View.breakout(())),
    ]

    def one_run(experiment: Any, reader: Any) -> Any:
        result = run(
            experiment.with_views(VIEWS["daily_values"], VIEWS["asof_values_done"]), reader
        )
        return {
            "whole": result.readout(View.overall())
            .to_frame(backend="polars")
            .select("metric", "group_id", "lift", "lb", "ub"),
            "daily_values": collected(result.readout(VIEWS["daily_values"]))["rows"],
            "asof_values_done": collected(result.readout(VIEWS["asof_values_done"]))["rows"],
        }

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "definitions.yaml").write_text(json.dumps(document))
        experiment, reader = from_definitions(
            directory, con, experiment_name="exp", source_snapshot_evidence=snapshot_evidence()
        )
        with reader:
            store = WarehouseArtifactStore(con, schema_name="artifacts")
            context = artifact_context(experiment, reader)
            catalog = unit_day_artifact_extension_catalog(context)
            out["extension_kinds"] = [entry.request.kind for entry in catalog]
            for label, extensions in (
                ("plain", []),
                ("extended", [entry.request for entry in catalog]),
            ):
                try:
                    ref = publish_unit_day_artifact(
                        experiment, reader, store, extensions=extensions
                    )
                    adopted = from_unit_day_artifact(store, ref, expected_context=context)
                except Exception as error:
                    out[label] = {"publish": {"$raised": raised(error)}}
                    continue
                if label == "plain":
                    out[label] = read_pair(
                        *adopted, views=[*PATH_VIEWS, *extra], then=one_run, drop=ARTIFACT_IDENTITY
                    )
                else:
                    out[label] = read_pair(
                        *adopted,
                        views=extra,
                        whole=False,
                        options={"metrics": ["revenue_3d", "returned"]},
                        drop=ARTIFACT_IDENTITY,
                    )
    return out


@call(
    "path.moments",
    "portable moments exported from the panel and from the warehouse and read back: the whole "
    "window is served, every day view refuses",
)
def _() -> Any:
    import json

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        experiment, reader = from_frame(
            PANEL, shape="panel", metrics=path_specs(), observation_end=as_day(6, "date"), **BIND
        )
        with reader:
            workflows.export_moments(experiment, reader, path)
        rows = pl.read_parquet(path).to_dicts()
        out["exported_rows"] = sorted(
            (
                {
                    key: row[key]
                    for key in ("metric", "group_id", "n", "successes", "moments_format")
                }
                for row in rows
            ),
            key=lambda row: (row["metric"], row["group_id"]),
        )
        try:
            replayed = from_moments(rows, metrics=path_specs(), control="control")
            out["from_panel"] = read_pair(
                *replayed,
                views=[
                    *PATH_VIEWS,
                    triggered("daily_values"),
                    triggered("asof"),
                    ("breakout", View.breakout(())),
                ],
                then=lambda experiment, reader: (
                    run(experiment.with_views(VIEWS["daily"]), reader)
                    .readout(View.overall())
                    .to_frame(backend="polars")
                ),
            )
        except Exception as error:
            out["from_panel"] = {"bind": refused(error)}
        # One summed metric and one retention metric: two summed metrics of one fact source are
        # reduced together in the warehouse, and their last digits then differ between runs.
        Path(directory, "definitions.yaml").write_text(
            json.dumps(
                definitions(
                    [WAREHOUSE_KINDS[kind] for kind in ("mean_windowed", "retention_bounded")]
                )
            )
        )
        experiment, reader = from_definitions(directory, warehouse(), experiment_name="exp")
        native_path = Path(directory, "native.parquet")
        with reader:
            exported = attempt(lambda: workflows.export_moments(experiment, reader, native_path))
        out["native_export"] = exported
        if native_path.exists():
            try:
                out["from_definitions"] = read_pair(
                    *from_moments(
                        pl.read_parquet(native_path).to_dicts(),
                        metrics=[REVENUE_3D, RETURNED],
                        control="control",
                    ),
                    views=PATH_VIEWS,
                )
            except Exception as error:
                out["from_definitions"] = {"bind": refused(error)}
    return out


@call("path.switchback", "a switchback frame: the daily and as-of views are refused")
def _() -> Any:
    from increment.estimators import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    rows = [
        {
            "unit": f"s{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": ("control", "treatment")[(unit + cycle + period) % 2],
            "revenue": round(5.0 + unit + jitter(unit, cycle, period), 3),
        }
        for unit in range(4)
        for cycle in range(6)
        for period in range(2)
    ]
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )
    try:
        experiment, reader = from_switchback_frame(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[MetricSpec(name="revenue")],
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=assignment,
        )
    except Exception as error:
        return {"bind": refused(error)}
    return read_pair(
        experiment, reader, views=("daily", "daily_values", "asof", "asof_values"), whole=False
    )


# --------------------------------------------------------------------------------------
# Combinations with other units, as the guides combine them
# --------------------------------------------------------------------------------------


@call(
    "combo.segments_panel",
    "daily and as-of views by a declared breakout on a panel: values and lift per country per "
    "day, a windowed metric, bounded retention as of each day, and a null segment label",
)
def _() -> Any:
    metrics = [REVENUE, REVENUE_3D, RETURNED]
    chosen = {"metrics": ["revenue", "revenue_3d"]}
    by_country = [segmented(name) for name in ("daily", "daily_values", "asof", "asof_values_done")]
    nulls = PANEL.with_columns(
        pl.when(pl.col("user_id") < "u004").then(None).otherwise(pl.col("country")).alias("country")
    )
    return read(PANEL, metrics=metrics, breakouts=["country"], views=by_country, options=chosen) | {
        "retention": read(
            PANEL,
            metrics=metrics,
            breakouts=["country"],
            views=[
                segmented(name) for name in ("daily_values", "asof", "asof_values", "asof_done")
            ],
            options={"metrics": ["returned"]},
            whole=False,
        ),
        "null_label": read(
            nulls,
            metrics=[REVENUE],
            breakouts=["country"],
            views=[segmented("daily_values")],
            whole=False,
        ),
        "breakout_view": read(
            PANEL,
            metrics=[REVENUE_3D, RETURNED],
            breakouts=["country"],
            views=[("breakout", View.breakout(()))],
            whole=False,
        ),
    }


@call(
    "combo.segments_warehouse",
    "daily and as-of views by a declared breakout from definitions, the retention cohort series "
    "by segment, and mature-cohort retention breakouts",
)
def _() -> Any:
    metrics = [WAREHOUSE_KINDS["mean_windowed"], WAREHOUSE_KINDS["retention_bounded"]]
    by_country = [segmented(name) for name in ("daily", "daily_values", "asof", "asof_values_done")]
    return read_definitions(
        definitions(metrics, breakouts=True),
        views=[*by_country, ("breakout", View.breakout(()))],
        whole=False,
    )


@call(
    "combo.cuped_warehouse",
    "a pre-period covariate on the warehouse path: daily and as-of lift under CUPED, with the "
    "unadjusted method as sensitivity",
)
def _() -> Any:
    mean = WAREHOUSE_KINDS["mean_windowed"]
    plan = {
        "primary": {
            "metric": mean["name"],
            "decision_method": {"name": "cuped", "variance_reduction": "cuped"},
            "sensitivity_methods": [{"name": "unadjusted"}],
        }
    }
    con = warehouse(event_rows(history=True))
    return {
        "declared": read_definitions(
            definitions([mean], start=0, n_pre_periods=3, plan=plan), con, views=LIFTS
        ),
        "at_run": read_definitions(
            definitions([mean], start=0, n_pre_periods=3),
            con,
            views=("daily", "asof"),
            options={"decision_method": Method.cuped()},
        ),
        "no_pre_period": read_definitions(
            definitions([mean]),
            con,
            views=("daily", "asof"),
            options={"decision_method": Method.cuped()},
        ),
    }


@call(
    "combo.prior",
    "a relative Normal prior at run time on daily and as-of lift rows: panel, definitions, and "
    "the triggered population on definitions",
)
def _() -> Any:
    from increment.estimators import Normal, RelativeLiftPrior

    options = {"prior": RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.2))}
    log_prior = {"prior": Normal(mu=0.0, sigma=0.3)}
    mean = WAREHOUSE_KINDS["mean_windowed"]
    return {
        "panel_relative": read(
            PANEL, metrics=[REVENUE_3D], views=("daily", "asof"), options=options
        ),
        "panel_log": read(
            PANEL, metrics=[REVENUE_3D, RETURNED], views=("asof",), options=log_prior, whole=False
        ),
        "panel_values": read(
            PANEL, metrics=[REVENUE_3D], views=("daily_values",), options=options, whole=False
        ),
        "panel_retention_breakout": read(
            PANEL,
            metrics=[RETURNED],
            breakouts=["country"],
            views=[("breakout", View.breakout(())), segmented("asof")],
            options=options,
        ),
        "definitions_retention_breakout": read_definitions(
            definitions([WAREHOUSE_KINDS["retention_bounded"]], breakouts=True),
            views=[("breakout", View.breakout(())), "daily"],
            options=options,
            whole=False,
        ),
        "definitions_triggered": read_definitions(
            definitions([mean], trigger="saw_surface"),
            warehouse(event_rows(saw=True)),
            binding={"source_snapshot_evidence": snapshot_evidence()},
            views=[triggered("daily"), triggered("asof"), "asof"],
            options=options,
            whole=False,
        ),
    }


def uptake_rows() -> list[dict[str, Any]]:
    """The panel with a 0/1 uptake flag from a unit's own uptake day on, likelier when encouraged."""
    rows = []
    for row in ROWS:
        unit = int(row["user_id"][1:])
        takes = jitter(unit, 12) < (0.7 if row["variant"] != "control" else 0.2)
        rows.append({**row, "took": int(takes and row["day"] >= row["exposed_on"] + unit % 3)})
    return rows


@call(
    "combo.encouragement_panel",
    "an encouragement design on a panel, with and without an uptake window: daily LATE refused, "
    "as-of ITT, compliance and LATE rows, compliance alone, retention refused, a windowed outcome",
)
def _() -> Any:
    from increment import ExclusionRestriction, UptakeSpec

    data = table(uptake_rows())
    out: dict[str, Any] = {}
    for label, window in (("open_uptake", None), ("uptake_2d", 2)):
        design = Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="took", window_days=window),
            exclusion_restriction=ExclusionRestriction(
                justification="the reminder acts only through uptake"
            ),
        )
        roles = {"design": design, "control": ..., "uptake": "took"}
        out[label] = {
            "mean": read(
                data,
                metrics=[REVENUE],
                views=("daily", "daily_values", "asof", "asof_done"),
                **roles,
            ),
            "windowed": read(data, metrics=[REVENUE_3D], views=("asof", "asof_done"), **roles),
            "retention": read(data, metrics=[RETURNED], views=("asof",), **roles),
            "compliance_only": read(
                data, metrics=[REVENUE], views=LIFTS, options={"estimands": ["compliance"]}, **roles
            ),
            "itt_only": read(
                data,
                metrics=[REVENUE],
                views=("daily",),
                options={"estimands": ["itt"]},
                whole=False,
                **roles,
            ),
            "no_outcomes": read(data, metrics=[], views=("asof",), **roles),
        }
    out["without_exposure_date"] = read(
        data,
        metrics=[REVENUE],
        views=("asof",),
        exposure_date=None,
        design=Encouragement(
            control_group="control", uptake=UptakeSpec(fact="took", window_days=2)
        ),
        control=...,
        uptake="took",
    )
    out["uptake_not_binary"] = read(
        table([{**row, "took": row["visits"]} for row in ROWS]),
        metrics=[REVENUE],
        views=(),
        design=Encouragement(control_group="control", uptake=UptakeSpec(fact="took")),
        control=...,
        uptake="took",
    )
    return out


@call(
    "combo.other_workflows",
    "what the other workflows read from a panel with day columns: unit counts, a planning "
    "baseline of a windowed and of a retention metric, and the health check",
)
def _() -> Any:
    experiment, reader = from_frame(
        PANEL, shape="panel", metrics=[REVENUE, REVENUE_3D, RETURNED], **BIND
    )
    with reader:
        return {
            "unit_counts": attempt(lambda: workflows.unit_counts(experiment, reader)),
            "baseline_mean": attempt(
                lambda: workflows.planning_baseline(experiment, reader, "revenue")
            ),
            "baseline_windowed": attempt(
                lambda: workflows.planning_baseline(experiment, reader, "revenue_3d")
            ),
            "baseline_retention": attempt(
                lambda: workflows.planning_baseline(experiment, reader, "returned")
            ),
            "health": attempt(lambda: workflows.health_check(experiment, reader).checks),
            "metrics": attempt(lambda: workflows.metrics(experiment, reader)),
            "experiment_views": attempt(
                lambda: experiment.with_views(VIEWS["daily"], VIEWS["asof_done"]).views
            ),
            "view_hashes": {name: view.hash() for name, view in VIEWS.items()},
        }


@call(
    "combo.encouragement_warehouse",
    "an encouragement design with a trigger on the warehouse: compliance by day and as of each "
    "day for the assigned and the triggered population, as-of ITT and LATE, and a retention "
    "outcome read for compliance only",
)
def _() -> Any:
    design = {
        "mechanism": "encouragement",
        "uptake": {"fact": "clicked"},
        "exclusion_restriction": {"justification": "the reminder acts only through uptake"},
    }
    con = warehouse(event_rows(saw=True, clicked=True))
    evidence = {"source_snapshot_evidence": snapshot_evidence()}
    compliance = {"estimands": ["compliance"]}
    mean = WAREHOUSE_KINDS["mean_windowed"]
    document = definitions([mean], trigger="saw_surface", design=design)
    return {
        "compliance": read_definitions(
            document,
            con,
            binding=evidence,
            views=["daily", "asof", triggered("daily"), triggered("asof")],
            options=compliance,
            whole=False,
        ),
        "outcomes": read_definitions(document, con, binding=evidence, views=("daily", "asof")),
        "retention_compliance_only": read_definitions(
            definitions([WAREHOUSE_KINDS["retention_bounded"]], design=design),
            con,
            views=("asof",),
            options=compliance,
        ),
        "retention_itt": read_definitions(
            definitions([WAREHOUSE_KINDS["retention_bounded"]], design=design), con, views=("asof",)
        ),
    }


# --------------------------------------------------------------------------------------
# State between calls: sequential captures of a growing panel
# --------------------------------------------------------------------------------------

GROWING = panel_rows(units=120, days=8, cohorts=5, effect=0.5)
INDEPENDENT = Randomized(
    control_group="control",
    allocation={"control": 0.5, "treatment": 0.5},
    allocation_scheme="independent",
)


def monitored(
    through: int, metric: Any, kind: str, rows: Sequence[Mapping[str, Any]] = GROWING
) -> Any:
    """The panel as it stood at the end of day ``through``, bound under a sequential plan."""
    from increment import InferenceSpec

    return from_frame(
        table([row for row in rows if row["day"] <= through]),
        shape="panel",
        metrics=[metric],
        design=INDEPENDENT,
        plan=AnalysisPlan(primary=metric.name, inference=InferenceSpec(kind=kind)),
        **{key: value for key, value in BIND.items() if key != "control"},
    )


def carried(snapshot: Any) -> dict[str, Any]:
    """What a capture hands to the next: its identity, its cursor and its counts."""
    return {
        "version": snapshot.version,
        "registration_id": snapshot.registration_id,
        "parent_id": snapshot.parent_id,
        "prefix_id": snapshot.prefix_id,
        "ancestors": snapshot.ancestors,
        "finalized": snapshot.finalized,
        "reveal_cursor": snapshot.reveal_cursor,
        "frozen": snapshot.frozen,
        "assignment_counts": snapshot.assignment_counts,
        "records": len(snapshot.records),
    }


def looks(
    metric: Any,
    kind: str,
    days: Sequence[int],
    *,
    rows_at: Callable[[int], Sequence[Mapping[str, Any]]] = lambda step: GROWING,
    as_of: Callable[[int, int], Any] = lambda step, through: as_day(through, "date"),
    through_json: bool = True,
    finalized: bool = True,
) -> dict[str, Any]:
    """One monitoring sequence: bind the panel through each day, capture from the previous
    snapshot, read the whole window and the as-of view, and carry the snapshot on as JSON."""
    from increment.estimators import snapshot_from_json

    out: dict[str, Any] = {}
    previous = None
    for step, through in enumerate(days):
        label = f"step{step}_day{through}"
        try:
            experiment, reader = monitored(through, metric, kind, rows_at(step))
        except Exception as error:
            out[label] = {"bind": refused(error)}
            break
        with reader:
            try:
                snapshot = workflows.capture_sequential(
                    experiment,
                    reader,
                    finalized=finalized,
                    as_of=as_of(step, through),
                    previous=previous,
                )
            except Exception as error:
                out[label] = {"capture": {"$raised": raised(error)}}
                continue
            out[label] = {
                "carried": attempt(lambda s=snapshot: carried(s)),
                "whole": attempt(lambda e=experiment, r=reader: run(e, r).readout().to_frame()),
                "asof": view_of(experiment, reader, VIEWS["asof"]),
                "asof_values": view_of(experiment, reader, VIEWS["asof_values"]),
                "daily": view_of(experiment, reader, VIEWS["daily"]),
            }
            previous = snapshot_from_json(snapshot.model_dump_json()) if through_json else snapshot
    return out


@call(
    "state.windowed_mean_monitoring",
    "five captures of a growing panel under asymptotic_mean with a three-day window: each look "
    "reads the retained checkpoint, the decision is reached at the fourth, and a fifth follows",
)
def _() -> Any:
    return looks(REVENUE_3D, "asymptotic_mean", (3, 4, 5, 7, 7))


@call(
    "state.retention_monitoring",
    "captures of a growing panel with a bounded retention primary under asymptotic_mean and "
    "under always_valid (exact Bernoulli monitoring)",
)
def _() -> Any:
    return {
        "asymptotic_mean": looks(RETURNED, "asymptotic_mean", (3, 5, 7)),
        "always_valid": looks(RETURNED, "always_valid", (3, 5, 7)),
        "always_valid_conversion": looks(BOUGHT_3D, "always_valid", (3, 5, 7)),
    }


@call(
    "state.refused_sequences",
    "monitoring sequences that must be refused: a read before any capture, an unfinalized capture, "
    "captures out of order, an earlier unit's value changed, an edited snapshot, and metrics "
    "without a bounded window",
)
def _() -> Any:
    from increment.estimators import snapshot_from_json

    changed = [
        {**row, "revenue": row["revenue"] + 100.0}
        if row["user_id"] == "u000" and row["day"] == 0
        else row
        for row in GROWING
    ]
    dropped = [row for row in GROWING if row["user_id"] != "u001"]

    def edited_snapshot() -> Any:
        import json

        experiment, reader = monitored(4, REVENUE_3D, "asymptotic_mean")
        with reader:
            first = workflows.capture_sequential(
                experiment, reader, finalized=True, as_of=as_day(4, "date")
            )
        payload = json.loads(first.model_dump_json())
        payload["reveal_cursor"] = (
            None if payload["reveal_cursor"] is None else payload["reveal_cursor"]
        )
        payload["prefix_id"] = "0" * len(payload["prefix_id"])
        tampered = attempt(lambda: carried(snapshot_from_json(json.dumps(payload))))
        experiment, reader = monitored(5, REVENUE_3D, "asymptotic_mean")
        with reader:
            stale = attempt(
                lambda: carried(
                    workflows.capture_sequential(
                        experiment,
                        reader,
                        finalized=True,
                        as_of=as_day(5, "date"),
                        previous=first.model_copy(update={"prefix_id": "0" * len(first.prefix_id)}),
                    )
                )
            )
        return {"tampered_json": tampered, "stale_previous": stale}

    def uncaptured() -> Any:
        experiment, reader = monitored(5, REVENUE_3D, "asymptotic_mean")
        with reader:
            return {
                "whole": attempt(lambda: run(experiment, reader).readout().to_frame()),
                "asof": view_of(experiment, reader, VIEWS["asof"]),
                "snapshot": attempt(
                    lambda: carried(workflows.sequential_snapshot(experiment, reader))
                ),
                "capture_without_as_of": attempt(
                    lambda: carried(
                        workflows.capture_sequential(experiment, reader, finalized=True)
                    )
                ),
            }

    return {
        "no_capture": uncaptured(),
        "not_finalized": looks(REVENUE_3D, "asymptotic_mean", (4,), finalized=False),
        "out_of_order": looks(REVENUE_3D, "asymptotic_mean", (5, 3, 5)),
        "as_of_earlier_than_data": looks(
            REVENUE_3D,
            "asymptotic_mean",
            (7, 7),
            as_of=lambda step, through: as_day((4, 3)[step], "date"),
        ),
        "changed_value": looks(
            REVENUE_3D,
            "asymptotic_mean",
            (4, 5, 6),
            rows_at=lambda step: changed if step == 1 else GROWING,
        ),
        "dropped_unit": looks(
            REVENUE_3D,
            "asymptotic_mean",
            (4, 5),
            rows_at=lambda step: dropped if step == 1 else GROWING,
        ),
        "edited_snapshot": edited_snapshot(),
        "unwindowed_mean": looks(REVENUE, "asymptotic_mean", (4,)),
        "unbounded_retention": looks(RETURNED_EVER, "asymptotic_mean", (4,)),
        "ratio_windowed": looks(PER_ORDER_3D, "asymptotic_mean", (4, 6)),
        "as_of_forms": {
            label: looks(
                REVENUE_3D, "asymptotic_mean", (4,), as_of=lambda step, through, v=value: v
            )
            for label, value in {
                "iso_string": as_day(4, "iso"),
                "datetime": as_day(4, "datetime"),
                "not_a_date": "day four",
                "number": 4,
                "before_the_panel": as_day(-3, "date"),
                "after_the_panel": as_day(30, "date"),
                "none": None,
            }.items()
        },
    }


# --------------------------------------------------------------------------------------
# Numeric edges
# --------------------------------------------------------------------------------------


def with_values(
    change: Callable[[float, int, int], Any], *, column: str = "revenue"
) -> list[dict[str, Any]]:
    """The panel with ``column`` replaced by ``change(value, unit, day)``."""
    return [
        {**row, column: change(row[column], int(row["user_id"][1:]), row["day"])} for row in ROWS
    ]


@call(
    "edge.row_order",
    "the same rows reversed and interleaved give the same daily and as-of results",
)
def _() -> Any:
    metrics = [REVENUE_3D, PER_ORDER, RETURNED]
    shuffled = sorted(ROWS, key=lambda row: jitter(int(row["user_id"][1:]), row["day"], 99))
    views = ("asof", "asof_values_done")
    return {
        "as_built": read(PANEL, metrics=metrics, views=views),
        "reversed": read(table(ROWS[::-1]), metrics=metrics, views=views),
        "shuffled": read(table(shuffled), metrics=metrics, views=views),
        "shuffled_moments": moments_of(
            table(shuffled), metrics=[REVENUE_3D], grains=("daily", "asof")
        ),
    }


@call(
    "edge.large_offset",
    "values a small spread above 1e9 and above 1e15: daily and as-of moments and intervals at a large offset",
)
def _() -> Any:
    out = {}
    for label, offset in (("1e9", 1e9), ("1e15", 1e15)):
        data = table(with_values(lambda value, unit, day, o=offset: o + value))
        out[label] = read(
            data, metrics=[REVENUE, REVENUE_3D], views=("daily", "daily_values", "asof_values")
        ) | {"moments": moments_of(data, metrics=[REVENUE], grains=("daily", "asof"))}
    return out


@call(
    "edge.integers_above_2_53",
    "integer values at 2**53 and its neighbours, as Int64 and as UInt64 columns",
)
def _() -> Any:
    rows = with_values(lambda value, unit, day: 2**53 + (unit + day) % 3, column="visits")
    metric = MetricSpec(name="visits")
    out = {}
    for label, dtype in (("int64", pl.Int64), ("uint64", pl.UInt64)):
        data = table(rows).with_columns(pl.col("visits").cast(dtype))
        out[label] = read(data, metrics=[metric], views=("daily_values", "asof")) | {
            "moments": moments_of(data, metrics=[metric], grains=("daily",))
        }
    return out


@call(
    "edge.decimals",
    "Decimal and Float32 value columns, and Decimal day indexes",
)
def _() -> Any:
    rows = with_values(lambda value, unit, day: Decimal(str(value)))
    decimal = pl.DataFrame(
        [
            {
                **row,
                "day": as_day(row["day"], "date"),
                "exposed_on": as_day(row["exposed_on"], "date"),
            }
            for row in rows
        ],
        schema_overrides={"revenue": pl.Decimal(18, 3)},
    )
    views = ("daily_values", "asof")
    return {
        "decimal": read(decimal, metrics=[REVENUE, REVENUE_3D], views=views),
        "decimal_pandas_objects": read(
            pd.DataFrame(
                [
                    {
                        **row,
                        "day": as_day(row["day"], "date"),
                        "exposed_on": as_day(row["exposed_on"], "date"),
                    }
                    for row in rows
                ]
            ),
            metrics=[REVENUE],
            views=views,
        ),
        "float32": read(
            PANEL.with_columns(pl.col("revenue").cast(pl.Float32)),
            metrics=[REVENUE, REVENUE_3D],
            views=views,
        ),
        "decimal_day_index": read(
            table(ROWS, "int").with_columns(
                pl.col("day").cast(pl.Decimal(10, 0)), pl.col("exposed_on").cast(pl.Decimal(10, 0))
            ),
            metrics=[REVENUE_3D],
            views=("asof_values",),
        ),
    }


@call(
    "edge.near_overflow",
    "values near the largest float: sums and squares that overflow in a day's moments",
)
def _() -> Any:
    out = {}
    for label, scale in (("1e150", 1e150), ("1e300", 1e300), ("1e307", 1e307), ("1e-300", 1e-300)):
        data = table(with_values(lambda value, unit, day, s=scale: value * s))
        out[label] = read(data, metrics=[REVENUE], views=("daily", "daily_values", "asof")) | {
            "moments": moments_of(data, metrics=[REVENUE], grains=("daily",))
        }
    return out


@call(
    "edge.no_variance",
    "every unit with the same value on every day, and a retention metric every unit satisfies or none does",
)
def _() -> Any:
    constant = table(with_values(lambda value, unit, day: 2.0))
    everyone = table(with_values(lambda value, unit, day: 1, column="visits"))
    no_one = table(with_values(lambda value, unit, day: 0, column="visits"))
    return {
        "constant_mean": read(
            constant, metrics=[REVENUE, REVENUE_3D], views=("daily", "daily_values", "asof")
        ),
        "all_return": read(everyone, metrics=[RETURNED], views=("asof", "asof_values")),
        "none_return": read(no_one, metrics=[RETURNED], views=("asof", "asof_values")),
        "zero_everywhere": read(
            table(with_values(lambda value, unit, day: 0.0)),
            metrics=[REVENUE],
            views=("daily", "daily_values", "asof"),
        ),
    }


@call(
    "edge.day_index_extremes",
    "numeric day indexes: negative days, unsigned integers, days near the int64 limits and "
    "floats with fractions; the whole window and the as-of moments",
)
def _() -> Any:
    def shifted(offset: int, dtype: Any = pl.Int64) -> pl.DataFrame:
        return pl.DataFrame(
            [
                {**row, "day": row["day"] + offset, "exposed_on": row["exposed_on"] + offset}
                for row in ROWS
            ],
            schema_overrides={"day": dtype, "exposed_on": dtype},
        )

    def both(data: Any, **binding: Any) -> Any:
        return {
            "read": read(data, metrics=[REVENUE_3D, RETURNED], views=("asof_values",), **binding),
            "moments": moments_of(data, metrics=[REVENUE_3D], grains=("asof",), **binding),
        }

    top = 2**63 - 1 - 6
    return {
        "from_zero": both(shifted(0)),
        "negative_days": both(shifted(-3)),
        "unsigned": both(shifted(0, pl.UInt32)),
        "unsigned_64": both(shifted(2**63, pl.UInt64)),
        "near_int64_max": both(shifted(top)),
        "near_int64_min": both(shifted(-(2**63))),
        "near_int64_max_with_end": both(shifted(top), observation_end=top + 4),
        "fractional_floats": both(
            pl.DataFrame(
                [
                    {**row, "day": row["day"] + 0.5, "exposed_on": row["exposed_on"] + 0.5}
                    for row in ROWS
                ]
            )
        ),
        "float_days_beyond_2_53": both(
            pl.DataFrame(
                [
                    {
                        **row,
                        "day": float(2**53 + 2 * row["day"]),
                        "exposed_on": float(2**53 + 2 * row["exposed_on"]),
                    }
                    for row in ROWS
                ]
            )
        ),
        "label_days": both(table(ROWS, "label")),
        "label_days_negative": both(
            pl.DataFrame(
                [
                    {**row, "day": f"d{row['day'] - 3}", "exposed_on": f"d{row['exposed_on'] - 3}"}
                    for row in ROWS
                ]
            )
        ),
        "label_days_zero_padded": both(
            pl.DataFrame(
                [
                    {
                        **row,
                        "day": f"day_{row['day']:02d}",
                        "exposed_on": f"day_{row['exposed_on']:02d}",
                    }
                    for row in ROWS
                ]
            )
        ),
        "bare_digit_labels": both(
            pl.DataFrame(
                [
                    {**row, "day": str(row["day"] + 8), "exposed_on": str(row["exposed_on"] + 8)}
                    for row in ROWS
                ]
            )
        ),
    }


@call(
    "edge.calendar_extremes",
    "calendar days across a leap day, a year end and far from the epoch; midnight timestamp "
    "labels; pandas dates held as objects",
)
def _() -> Any:
    def moved(first: date, kind: str = "date") -> Any:
        global START
        keep, START = START, first
        try:
            return table(ROWS, kind)
        finally:
            START = keep

    views = ("daily_values", "asof_values_done")
    metrics = [REVENUE_3D, RETURNED]
    return {
        "leap_day": read(moved(date(2024, 2, 26)), metrics=metrics, views=views),
        "year_end": read(moved(date(2025, 12, 29)), metrics=metrics, views=views),
        "year_1": read(moved(date(1, 1, 1)), metrics=metrics, views=views),
        "year_9999": read(moved(date(9999, 12, 20)), metrics=metrics, views=views),
        "before_1970": read(moved(date(1969, 12, 29), "datetime"), metrics=metrics, views=views),
        "midnight_labels_year_end": read(
            moved(date(2025, 12, 29), "midnight"), metrics=metrics, views=views
        ),
        "pandas_date_objects": read(
            table(ROWS, "date", "pandas"), metrics=metrics, views=views, backend="pandas"
        ),
        "nanosecond_datetimes": read(
            PANEL.with_columns(
                pl.col("day").cast(pl.Datetime("ns")), pl.col("exposed_on").cast(pl.Datetime("ns"))
            ),
            metrics=metrics,
            views=views,
        ),
        "millisecond_and_date": read(
            PANEL.with_columns(pl.col("day").cast(pl.Datetime("ms"))), metrics=metrics, views=views
        ),
    }


# --------------------------------------------------------------------------------------
# The same series from the source-level readouts, ``increment.readouts``
# --------------------------------------------------------------------------------------


def lift_rows(rows: Sequence[Any]) -> list[Any]:
    """Source-level lift rows, whole: they have no frame of their own.

    Within one day and metric the order of the arms differs between runs; they are sorted.
    """
    ordered: list[Any] = []
    for _, group in groupby(rows, key=lambda row: (str(row.ds), row.metric, row.estimand)):
        ordered += sorted(group, key=lambda row: (row.group_id, row.method, row.value_scale))
    return ordered


@call(
    "readouts.daily_moments",
    "readouts.daily on a panel source: the per-day moment rows, a metrics= selection, an unknown "
    "name, a breakout, a retention metric, a covariate, a label axis and a summary source",
)
def _() -> Any:
    from increment import readouts
    from increment.frame import from_unit_summary

    def rows(source: Any, **options: Any) -> Any:
        return attempt(
            lambda: sorted(
                readouts.daily(source, **options),
                key=lambda row: (str(row["metric"]), str(row["ds"]), str(row["group_id"])),
            )
        )

    source = source_of(PANEL, metrics=[REVENUE, REVENUE_3D])
    summary = from_unit_summary(
        PANEL.group_by("user_id")
        .agg(pl.col("variant").first(), pl.col("revenue").sum())
        .sort("user_id"),
        unit="user_id",
        group="variant",
        control="control",
        metrics=[REVENUE],
    )
    return {
        "all": rows(source),
        "one_metric": rows(source, metrics=["revenue_3d"]),
        "unknown_metric": rows(source, metrics=["profit"]),
        "by_breakout": rows(
            source_of(PANEL, metrics=[REVENUE], breakouts=["country"]), by=["country"]
        ),
        "retention": rows(source_of(PANEL, metrics=[RETURNED])),
        "covariate": rows(source, include_covariate=True),
        "labels": rows(source_of(table(ROWS, "label"), metrics=[REVENUE_3D])),
        "summary": rows(summary),
        "no_exposure_date": rows(source_of(PANEL, metrics=[REVENUE], exposure_date=None)),
    }


@call(
    "readouts.asof_lift",
    "readouts.asof_lift on a panel source under a plan with a primary, a secondary and a guardrail: "
    "each role's level per date, the completed-window gate, a selection, label and numeric axes, "
    "three arms, and the requests it refuses",
)
def _() -> Any:
    from increment import ExperimentMetric, readouts

    plan = AnalysisPlan(
        primary="revenue_3d",
        secondaries=("returned",),
        guardrails=(ExperimentMetric(metric="per_order", margin=0.05),),
    )
    guarded = MetricSpec(
        name="per_order",
        type="ratio",
        numerator="revenue",
        denominator="orders",
        preferred_direction="increase",
    )
    roles = {"metrics": [REVENUE_3D, RETURNED, guarded], "plan": plan}

    def lift(source: Any, **options: Any) -> Any:
        return attempt(lambda: lift_rows(readouts.asof_lift(source, **options)))

    source = source_of(PANEL, **roles)
    three = table(panel_rows(units=36, arms=("control", "treatment", "variant_b")))
    return {
        "planned": lift(source),
        "completed_windows": lift(source, completed_windows_only=True),
        "one_metric": lift(source, metrics=["returned"]),
        "unknown_metric": lift(source, metrics=["profit"]),
        "labels": lift(source_of(table(ROWS, "label"), metrics=[REVENUE_3D])),
        "numbers": lift(source_of(table(ROWS, "int"), metrics=[RETURNED])),
        "three_arms": lift(
            source_of(three, metrics=[REVENUE_3D], plan=AnalysisPlan(primary="revenue_3d"))
        ),
        "by_breakout": lift(
            source_of(PANEL, metrics=[REVENUE], breakouts=["country"]), by=["country"]
        ),
        "no_exposure_date": lift(source_of(PANEL, metrics=[REVENUE], exposure_date=None)),
        "unbounded_completed": lift(
            source_of(PANEL, metrics=[RETURNED_EVER]), completed_windows_only=True
        ),
        "covariate": lift(
            source_of(PANEL, metrics=[REVENUE]), decision_method=Method.cuped(covariates="pre")
        ),
    }


@call(
    "readouts.asof_lift_encouragement",
    "readouts.asof_lift under an encouragement design with a two-day uptake window: ITT, LATE and "
    "compliance per date, compliance alone, and the completed-window gate",
)
def _() -> Any:
    from increment import ExclusionRestriction, UptakeSpec, readouts

    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="took", window_days=2),
        exclusion_restriction=ExclusionRestriction(
            justification="the reminder acts only through uptake"
        ),
    )
    roles = {"metrics": [REVENUE_3D], "design": design, "uptake": "took"}
    source = source_of(table(uptake_rows()), **roles)
    numbers = source_of(table(uptake_rows(), "int"), **roles)
    return {
        "all": attempt(lambda: lift_rows(readouts.asof_lift(source))),
        "compliance": attempt(
            lambda: lift_rows(readouts.asof_lift(source, estimands=["compliance"]))
        ),
        "completed_windows": attempt(
            lambda: lift_rows(
                readouts.asof_lift(source, estimands=["itt"], completed_windows_only=True)
            )
        ),
        "compliance_dates": attempt(lambda: list(source.compliance_dates())),
        "compliance_summaries": {
            label: attempt(lambda v=value: source.compliance_summary(design, as_of=v))
            for label, value in {
                "day_3": as_day(3, "date"),
                "day_3_string": as_day(3, "iso"),
                "before_the_panel": as_day(-1, "date"),
                "not_a_day": "day three",
                "number": 3,
                "none": None,
            }.items()
        },
        "numeric_axis": {
            label: attempt(lambda v=value: numbers.compliance_summary(design, as_of=v))
            for label, value in {
                "day_3": 3,
                "not_finite": float("inf"),
                "date": as_day(3, "date"),
            }.items()
        },
    }


@call(
    "option.plan_roles",
    "plan roles on day rows: a guardrail's relative and absolute margin on daily and as-of lift, "
    "and a secondary beside a primary",
)
def _() -> Any:
    from increment import ExperimentMetric

    metrics = [
        REVENUE_3D,
        MetricSpec(
            name="bought_3d",
            type="conversion",
            value_column="bought",
            window_days=3,
            preferred_direction="increase",
        ),
    ]
    out = {}
    for label, margin in (
        ("relative_margin", {"margin": 0.05}),
        ("absolute_margin", {"margin_abs": 0.05}),
    ):
        plan = AnalysisPlan(
            primary="revenue_3d", guardrails=(ExperimentMetric(metric="bought_3d", **margin),)
        )
        out[label] = read(PANEL, metrics=metrics, plan=plan, views=("daily", "asof"))
    return out


# --------------------------------------------------------------------------------------
# Directed cases: behaviours one call sees, or that show only at an edge
# --------------------------------------------------------------------------------------


def single_day_units(days: int, exposures: Sequence[int] = (0,)) -> list[dict[str, Any]]:
    """Units that are active on exactly one day offset after exposure, two per arm per offset.

    Unit ``{arm}{exposure}{offset}{copy}`` is exposed on ``exposure`` and has revenue, a visit
    and a purchase only ``offset`` days later; an anchor row on the exposure day keeps it enrolled.
    """
    rows = []
    for exposure in exposures:
        for offset in range(days):
            for arm in ARMS:
                for copy in range(2):
                    unit = f"{arm[0]}{exposure}{offset}{copy}"
                    quiet = {"revenue": 0.0, "visits": 0, "bought": 0}
                    loud = {
                        "revenue": 10.0 + offset + copy + (arm == "treatment"),
                        "visits": 1,
                        "bought": 1,
                    }
                    base = {"user_id": unit, "variant": arm, "exposed_on": exposure}
                    if offset:
                        rows.append({**base, "day": exposure, **quiet})
                    rows.append({**base, "day": exposure + offset, **loud})
    return rows


@call(
    "directed.window_and_band_edges",
    "units active on exactly one day after exposure: which offsets a two-day window, the band "
    "[1, 3) and the unbounded band from day 2 count, in totals and as of each day",
)
def _() -> Any:
    data = table(single_day_units(5))
    metrics = [
        MetricSpec(name="window_2d", value_column="revenue", window_days=2),
        MetricSpec(name="bought_2d", type="conversion", value_column="bought", window_days=2),
        MetricSpec(name="band_1_3", type="retention", value_column="visits", threshold_days=(1, 3)),
        MetricSpec(name="from_day_2", type="retention", value_column="visits", threshold_days=2),
    ]
    return {
        "moments": moments_of(data, metrics=metrics),
        "read": read(data, metrics=metrics, views=("asof_values", "asof_values_done")),
        "daily_values": read(data, metrics=metrics[:2], views=("daily_values",), whole=False),
    }


@call(
    "directed.maturity_edge",
    "cohorts exposed on successive days of a five-day panel: the last cohort whose window or "
    "band closes on the last observed day is kept and the next is censored, with and without "
    "an observation_end one day earlier",
)
def _() -> Any:
    rows = [row for row in single_day_units(2, exposures=(0, 1, 2, 3, 4)) if row["day"] <= 4]
    metrics = [
        MetricSpec(name="window_2d", value_column="revenue", window_days=2),
        MetricSpec(name="window_3d", value_column="revenue", window_days=3),
        MetricSpec(name="band_1_2", type="retention", value_column="visits", threshold_days=(1, 2)),
        MetricSpec(name="from_day_1", type="retention", value_column="visits", threshold_days=1),
    ]
    out = {}
    for label, end in (("to_the_last_day", None), ("end_one_day_earlier", as_day(3, "date"))):
        data = table(rows)
        out[label] = {
            "moments": moments_of(
                data, metrics=metrics, grains=("total", "asof"), observation_end=end
            ),
            "whole": read(data, metrics=metrics, views=(), observation_end=end),
        }
    return out


@call(
    "directed.label_order",
    "string day labels d1 to d12 and ISO dates across a month end: as-of moments accumulate in "
    "day order, not in text order",
)
def _() -> Any:
    rows = panel_rows(units=12, days=12, cohorts=2)
    labelled = pl.DataFrame(
        [
            {**row, "day": f"d{row['day'] + 1}", "exposed_on": f"d{row['exposed_on'] + 1}"}
            for row in rows
        ]
    )
    global START
    keep, START = START, date(2025, 1, 26)
    try:
        iso, midnight = table(rows, "iso"), table(rows, "midnight")
    finally:
        START = keep
    return {
        "labels": moments_of(
            labelled, metrics=[REVENUE_3D, RETURNED], grains=("asof",), observation_end="d10"
        ),
        "iso": moments_of(iso, metrics=[REVENUE_3D], grains=("daily", "asof")),
        "iso_read": read(
            iso, metrics=[REVENUE_3D], views=("daily_values", "asof_values_done"), whole=False
        ),
        "midnight": moments_of(midnight, metrics=[REVENUE_3D], grains=("asof",)),
    }


@call(
    "directed.zero_fill_count",
    "densified_cells: absent unit-days and explicit nulls inside each unit's eligible days are "
    "counted, days before exposure and after observation_end are not",
)
def _() -> Any:
    rows = [
        {"user_id": "c0", "variant": "control", "day": 0, "exposed_on": 0, "revenue": 1.0},
        {"user_id": "c0", "variant": "control", "day": 3, "exposed_on": 0, "revenue": None},
        {"user_id": "c1", "variant": "control", "day": 0, "exposed_on": 2, "revenue": 50.0},
        {"user_id": "c1", "variant": "control", "day": 2, "exposed_on": 2, "revenue": 2.0},
        {"user_id": "t0", "variant": "treatment", "day": 1, "exposed_on": 1, "revenue": 3.0},
        {"user_id": "t0", "variant": "treatment", "day": 4, "exposed_on": 1, "revenue": 4.0},
        {"user_id": "t1", "variant": "treatment", "day": 4, "exposed_on": 4, "revenue": 5.0},
    ]
    zero = MetricSpec(name="revenue", missing="zero")
    data = table(rows)
    return {
        "with_exposure": moments_of(data, metrics=[zero]),
        "without_exposure": moments_of(data, metrics=[zero], exposure_date=None, grains=("total",)),
        "end_day_3": moments_of(data, metrics=[zero], observation_end=as_day(3, "date")),
        "end_day_1": moments_of(data, metrics=[zero], observation_end=as_day(1, "date")),
        "labels": moments_of(table(rows, "label"), metrics=[zero], grains=("total",)),
        "numbers": moments_of(
            table(rows, "int"), metrics=[zero], grains=("total",), observation_end=3
        ),
    }


@call(
    "directed.segmented_refusals",
    "day views by segment that refuse: as-of lift under a registered sequential plan, and daily "
    "compliance by segment under an encouragement design",
)
def _() -> Any:
    from increment import InferenceSpec, UptakeSpec

    design = Encouragement(control_group="control", uptake=UptakeSpec(fact="took", window_days=2))
    return {
        "sequential": read(
            PANEL,
            metrics=[REVENUE_3D],
            breakouts=["country"],
            design=INDEPENDENT,
            control=...,
            plan=AnalysisPlan(
                primary="revenue_3d", inference=InferenceSpec(kind="asymptotic_mean")
            ),
            views=[segmented("asof"), segmented("asof_values")],
            whole=False,
        ),
        "daily_compliance": read(
            table(uptake_rows()),
            metrics=[REVENUE_3D],
            breakouts=["country"],
            design=design,
            control=...,
            uptake="took",
            views=[segmented("daily"), segmented("asof")],
            options={"estimands": ["compliance"]},
            whole=False,
        ),
    }


@call(
    "directed.metric_declared_at_run",
    "a metric object the experiment does not declare, passed to run(metrics=): read by day, and "
    "refused by day and segment on the warehouse",
)
def _() -> Any:
    def extra(experiment: Any, reader: Any) -> Any:
        declared = workflows.metrics(experiment, reader)[0]
        undeclared = declared.model_copy(update={"name": "revenue_2d", "window_days": 2})
        views = [("daily", VIEWS["daily"]), ("asof", VIEWS["asof"]), segmented("daily_values")]
        return {
            label: view_of(experiment, reader, view, metrics=[undeclared]) for label, view in views
        }

    mean = WAREHOUSE_KINDS["mean_windowed"]
    return {
        "panel": read(
            PANEL, metrics=[REVENUE_3D], breakouts=["country"], views=(), whole=False, then=extra
        ),
        "definitions": read_definitions(
            definitions([mean], breakouts=True), views=(), whole=False, then=extra
        ),
    }


@call(
    "directed.compliance_thin_days",
    "an encouragement panel with three arms on days when an arm has no unit or one: compliance "
    "rows by day and as of each day name the missing arm or the few units",
)
def _() -> Any:
    from increment import UptakeSpec

    enrolled = {
        "control": (0, 1, 1, 2),
        "treatment": (0, 0, 1, 2),
        "late": (2, 2, 3, 3),
    }
    rows = [
        {
            "user_id": f"{arm[0]}{unit}",
            "variant": arm,
            "day": day,
            "exposed_on": exposure,
            "revenue": 3.0 + unit + day,
            "took": int((unit + day + (arm != "control")) % 3 == 0),
        }
        for arm, exposures in enrolled.items()
        for unit, exposure in enumerate(exposures)
        for day in range(exposure, 5)
    ]
    roles = {
        "metrics": [REVENUE],
        "design": Encouragement(
            control_group="control", uptake=UptakeSpec(fact="took", window_days=2)
        ),
        "control": ...,
        "uptake": "took",
        "options": {"estimands": ["compliance"]},
        "whole": False,
    }
    return {
        "three_arms": read(table(rows), views=LIFTS, **roles),
        "control_from_day_1": read(
            table([row for row in rows if row["user_id"] != "c0"]), views=("daily", "asof"), **roles
        ),
        "values": read(table(rows), views=("asof_values",), **{**roles, "options": {}}),
    }


@call(
    "directed.triggered_rosters",
    "triggered day views by segment, and as-of ITT and LATE of the triggered population under "
    "an encouragement design",
)
def _() -> Any:
    mean = WAREHOUSE_KINDS["mean_windowed"]
    evidence = {"source_snapshot_evidence": snapshot_evidence()}
    by_country = [
        (label, VIEWS[name].model_copy(update={"population": "triggered", "segment": view.segment}))
        for name in ("daily", "daily_values", "asof")
        for label, view in [segmented(name)]
    ]
    encouraged = {
        "mechanism": "encouragement",
        "uptake": {"fact": "clicked"},
        "exclusion_restriction": {"justification": "the reminder acts only through uptake"},
    }
    return {
        "by_country": read_definitions(
            definitions([mean], breakouts=True, trigger="saw_surface"),
            warehouse(event_rows(saw=True)),
            binding=evidence,
            views=by_country,
            whole=False,
        ),
        "encouragement": read_definitions(
            definitions([mean], trigger="saw_surface", design=encouraged),
            warehouse(event_rows(saw=True, clicked=True)),
            binding=evidence,
            views=[triggered("asof")],
            whole=False,
        ),
    }


@call(
    "directed.stale_fact_daily_lift",
    "purchases loaded through day 3 of a horizon that runs to day 6: which days the daily and "
    "as-of series still list, and why their cells are unavailable",
)
def _() -> Any:
    events = [row for row in event_rows() if row["event"] != "purchase" or row["ts"] < at(4, 0)]
    con = warehouse(events)
    return {
        name: read_definitions(definitions([WAREHOUSE_KINDS[name]]), con, whole=False)
        for name in ("mean", "mean_windowed")
    }


@call(
    "directed.warehouse_segments_and_covariates",
    "day views of a ratio by segment, a covariate on the retention cohort series, and a covariate "
    "asked of a ratio without a pre-period",
)
def _() -> Any:
    cuped = {"decision_method": Method.cuped()}
    return {
        "ratio_by_country": read_definitions(
            definitions([WAREHOUSE_KINDS["ratio_windowed"]], breakouts=True),
            views=[segmented("daily"), segmented("asof_values")],
            whole=False,
        ),
        "retention_cuped": read_definitions(
            definitions([WAREHOUSE_KINDS["retention_bounded"]], n_pre_periods=3),
            warehouse(event_rows(history=True)),
            views=("daily", "asof"),
            options=cuped,
            whole=False,
        ),
        "ratio_cuped_no_pre_period": read_definitions(
            definitions([WAREHOUSE_KINDS["ratio_windowed"]]),
            views=("daily", "asof"),
            options=cuped,
            whole=False,
        ),
    }


@call(
    "directed.monitoring_day_axes",
    "sequential capture on numeric and label day axes with as_of inside, beyond int64 and outside "
    "the labels, and a registered panel that has no rows yet",
)
def _() -> Any:
    from increment import InferenceSpec

    def captured(data: Any, as_of: Any) -> Any:
        try:
            experiment, reader = from_frame(
                data,
                shape="panel",
                metrics=[REVENUE_3D],
                design=INDEPENDENT,
                plan=AnalysisPlan(
                    primary="revenue_3d", inference=InferenceSpec(kind="asymptotic_mean")
                ),
                **{key: value for key, value in BIND.items() if key != "control"},
            )
        except Exception as error:
            return {"bind": refused(error)}
        with reader:
            return {
                "carried": attempt(
                    lambda: carried(
                        workflows.capture_sequential(
                            experiment, reader, finalized=True, as_of=as_of
                        )
                    )
                ),
                "whole": attempt(
                    lambda: run(experiment, reader).readout().to_frame(backend="polars")
                ),
                "asof": view_of(experiment, reader, VIEWS["asof"]),
            }

    numbers, labels = table(ROWS, "int"), table(ROWS, "label")
    return {
        "number": captured(numbers, 4),
        "number_beyond_int64": captured(numbers, 2**63),
        "number_not_finite": captured(numbers, float("nan")),
        "label": captured(labels, "d4"),
        "label_unknown": captured(labels, "x4"),
        "empty_polars": captured(PANEL.head(0), as_day(4, "date")),
        "empty_pandas_objects": captured(table(ROWS, "date", "pandas").head(0), as_day(4, "date")),
        "empty_pandas_datetimes": captured(
            table(ROWS, "datetime", "pandas").head(0), as_day(4, "date")
        ),
    }


@call(
    "directed.names_and_labels",
    "metric columns named like the package's own scratch columns, timestamp-shaped labels that "
    "are no timestamp, and an empty pandas panel with an observation end",
)
def _() -> Any:
    scratch = PANEL.with_columns(
        pl.col("revenue").alias("__exposure__"),
        pl.col("revenue").alias("__day_idx__"),
        pl.col("visits").alias("__observable_days__"),
    )
    metrics = [
        MetricSpec(name="a", value_column="__exposure__", window_days=3),
        MetricSpec(name="b", value_column="__day_idx__", window_days=3),
        MetricSpec(
            name="c", type="retention", value_column="__observable_days__", threshold_days=(1, 3)
        ),
    ]
    broken = PANEL.with_columns(
        (pl.lit("T") + pl.col("day").cast(pl.String)).alias("day"),
        (pl.lit("T") + pl.col("exposed_on").cast(pl.String)).alias("exposed_on"),
    )
    return {
        "scratch_names": read(scratch, metrics=metrics, views=("asof_values", "asof_values_done")),
        "timestamp_shaped": read(broken, metrics=[REVENUE_3D], views=("daily_values",)),
        "empty_pandas": read(
            table(ROWS, "date", "pandas").head(0),
            metrics=[REVENUE_3D],
            observation_end="2025-03-07",
            views=("daily_values",),
        ),
    }


@call(
    "directed.source_readout_edges",
    "readouts.asof_lift with a primary metric and no treatment arm, on a clustered summary, and "
    "under a sequential plan whose checkpoint has no day label",
)
def _() -> Any:
    from increment import InferenceSpec, readouts
    from increment.frame import from_unit_summary

    summary = (
        PANEL.group_by("user_id")
        .agg(pl.col("variant").first(), pl.col("country").first(), pl.col("bought").sum())
        .sort("user_id")
    )
    roles = {"unit": "user_id", "group": "variant", "control": "control", "metrics": [BOUGHT]}

    def lift(make: Callable[[], Any]) -> Any:
        return attempt(lambda: lift_rows(readouts.asof_lift(make())))

    return {
        "one_arm": lift(
            lambda: source_of(
                PANEL.filter(pl.col("variant") == "control"),
                metrics=[REVENUE_3D],
                plan=AnalysisPlan(primary="revenue_3d"),
            )
        ),
        "clustered_summary": lift(
            lambda: from_unit_summary(
                summary.with_columns(
                    (pl.col("variant") + pl.col("user_id").str.slice(2, 1)).alias("store")
                ),
                cluster="store",
                **roles,
            )
        ),
        "undated_checkpoint": lift(
            lambda: from_unit_summary(
                summary,
                design=INDEPENDENT,
                plan=AnalysisPlan(primary="bought", inference=InferenceSpec(kind="always_valid")),
                **roles,
            )
        ),
    }


@call(
    "directed.days_before_the_first_unit",
    "a warehouse experiment that starts two days before its first exposure: those days keep an "
    "unavailable row for each metric and arm in the daily series, and have none as of the day",
)
def _() -> Any:
    con = warehouse()
    return {
        name: read_definitions(
            definitions([WAREHOUSE_KINDS[name]], start=-2),
            con,
            views=("daily", "daily_values", "asof_values"),
            whole=False,
        )
        for name in ("mean", "mean_windowed", "retention_bounded")
    }


def _one_frame(data: Any, *views: Any) -> Any:
    experiment, reader = from_frame(data, shape="panel", metrics=[REVENUE_3D], **BIND)
    with reader:
        frame = run(experiment.with_views(*views), reader).to_frame(backend="polars")
    return frame.select("scope_view", "metric", "group_id", "ds", "lift")


@call(
    "directed.lift_on_label_axes",
    "the lift views alone on numeric and string day axes, where the values views refuse: rows "
    "keep the panel's own day values, in day order",
)
def _() -> Any:
    metrics = [REVENUE_3D, RETURNED]
    chosen = {"metrics": ["revenue_3d"]}
    shifted = [{**row, "day": row["day"] + 8, "exposed_on": row["exposed_on"] + 8} for row in ROWS]
    return {
        kind: read(table(shifted, kind), metrics=metrics, views=LIFTS, options=chosen)
        for kind in ("label", "int", "float", "midnight")
    } | {
        "retention_label": read(table(shifted, "label"), metrics=[RETURNED], views=("asof",)),
        "whole_and_lift_in_one_frame": attempt(
            lambda: _one_frame(table(shifted, "label"), VIEWS["daily"], VIEWS["asof"])
        ),
    }


@call(
    "directed.lower_is_better",
    "a decrease-preferred primary with a one-sided 'less' plan at alpha 0.2: daily and as-of "
    "lift, values, and retention as of each day",
)
def _() -> Any:
    fewer = MetricSpec(
        name="revenue_3d", value_column="revenue", window_days=3, preferred_direction="decrease"
    )
    plan = AnalysisPlan(
        primary="revenue_3d", secondaries=("returned",), alternative="less", alpha=0.2
    )
    return read(
        PANEL,
        metrics=[fewer, RETURNED],
        plan=plan,
        views=("daily", "asof", "asof_values"),
        options={"metrics": ["revenue_3d"]},
    ) | {
        "retention": read(
            PANEL,
            metrics=[fewer, RETURNED],
            plan=plan,
            views=("asof",),
            options={"metrics": ["returned"]},
            whole=False,
        )
    }


@call(
    "directed.censoring_at_ten_percent",
    "exactly 10% of the enrolled units censored, alone in its call: no warning is emitted",
)
def _() -> Any:
    return _late(2)


# Columns that repeat a list of the view's cells on every row.
REPEATED_CELLS = ("retained_family", "unavailable_cells")


@call(
    "directed.warehouse_aggregations",
    "the event aggregations other than a sum, each metric read alone: on one day, over the days so "
    "far and over the window, with two purchases on some days and none on others",
)
def _() -> Any:
    kinds = ("count", "avg_event", "avg_calendar_day", "min", "max", "count_distinct")
    purchase = {"type": "mean", "fact": "purchase"}
    metrics = [
        {"name": f"{kind}_{window or 'open'}", "aggregation": kind, "window_days": window}
        | purchase
        for kind in kinds
        for window in (3, None)
    ]
    metrics.append(
        {
            "name": "per_visit",
            "type": "ratio",
            "numerator": {"fact": "purchase", "aggregation": "avg_event", "window_days": 3},
            "denominator": {"fact": "visit", "aggregation": "count", "window_days": 3},
        }
    )
    events = event_rows()
    again = [
        {**row, "ts": row["ts"] + timedelta(hours=1), "revenue": row["revenue"] / 2 + 1.0}
        for i, row in enumerate(events)
        if row["event"] == "purchase" and i % 3 == 0
    ]
    return each_metric(
        definitions(metrics), warehouse([*events, *again]), views=("daily_values", "asof_values")
    ) | {
        "lift": each_metric(
            definitions(metrics[2:4]), warehouse([*events, *again]), views=LIFTS, whole=False
        )
    }


@call(
    "directed.margins_on_poor_days",
    "relative and absolute margins on a mean and a conversion while an arm's mean is zero, negative "
    "or constant on some days: the reason of each lost day beside the whole window",
)
def _() -> Any:
    from increment import ExperimentMetric

    def shaped(control: Sequence[float], treatment: Sequence[float]) -> Any:
        return table(
            {
                **_row(
                    unit, ARMS[unit % 2], day, 0, values[day] * scale, 1, 1, int(unit == day), 0
                ),
                "country": "US",
            }
            for unit in range(16)
            for values in ((control, treatment)[unit % 2],)
            for day in range(4)
            for scale in (1.0 + unit // 2 % 4 / 8,)
        )

    shapes = {
        "control": shaped((0.0, -4.0, 3.0, 9.0), (2.0, 2.0, 2.0, 2.0)),
        "treatment": shaped((2.0, 2.0, 2.0, 2.0), (0.0, -4.0, 3.0, 9.0)),
        "both": shaped((-1.0, 0.0, 0.0, 5.0), (-2.0, 0.0, 1.0, 5.0)),
    }
    better = [
        MetricSpec(name="revenue", preferred_direction="increase"),
        MetricSpec(name="bought", type="conversion", preferred_direction="increase"),
    ]
    out = {}
    for label, margin in (("relative", {"margin": 0.05}), ("absolute", {"margin_abs": 0.5})):
        plan = AnalysisPlan(
            primary=(),
            guardrails=tuple(ExperimentMetric(metric=m.name, **margin) for m in better),
        )
        for name, data in shapes.items():
            out[f"{label}:{name}"] = read(
                data,
                metrics=better,
                plan=plan,
                views=("daily", "asof"),
                drop=REPEATED_CELLS,
            )
    return out


@call(
    "directed.levels_by_day",
    "the level of a day's cell: two primaries and three arms of which one starts on day 2 and has "
    "no unit in one country, with and without a correction over segments, on one and two sides",
)
def _() -> Any:
    from increment import MultiplicitySpec

    rows = [
        row
        for row in panel_rows(54, days=4, cohorts=3, arms=("control", "treatment", "variant_b"))
        if row["variant"] != "variant_b" or (row["country"] == "US" and row["exposed_on"] >= 2)
    ]
    metrics = [REVENUE_3D, BOUGHT_3D, PER_ORDER_3D]
    out = {}
    for name, extra in (
        ("two_sided", {}),
        ("less", {"alternative": "less"}),
        ("bonferroni", {"view_multiplicity": MultiplicitySpec(correction="bonferroni")}),
        ("none", {"view_multiplicity": MultiplicitySpec(correction="none")}),
    ):
        plan = AnalysisPlan(
            primary=("revenue_3d", "bought_3d"), secondaries=("per_order_3d",), alpha=0.1, **extra
        )
        views = {
            "two_sided": ("daily", "asof", segmented("daily"), segmented("asof")),
            "less": ("daily", "asof"),
        }.get(name, (segmented("asof"),))
        out[name] = read(
            table(rows),
            metrics=metrics,
            plan=plan,
            breakouts=["country"],
            views=views,
            drop=REPEATED_CELLS,
        )
    return out


@call(
    "directed.edge_of_missing_values",
    "columns that stop before the panel does, with missing=zero: the last day of a windowed metric "
    "is the earlier of its columns' last values, and a unit whose window runs past it is dropped",
)
def _() -> Any:
    def stopped(**last: int) -> Any:
        return table_with_nulls(
            {**row, **{name: None for name, day in last.items() if row["day"] > day}}
            for row in ROWS
        )

    zero = {"missing": "zero"}
    metrics = [
        metric.model_copy(update=zero) for metric in (REVENUE, REVENUE_3D, PER_ORDER_3D, RETURNED)
    ]
    views = ("daily_values", "asof_values", "asof_values_done")
    return {
        "revenue_stops": read(stopped(revenue=4), metrics=metrics, views=views),
        "orders_stop": read(stopped(orders=3), metrics=metrics, views=views),
        "both_stop": read(stopped(revenue=4, orders=3), metrics=metrics, views=views),
        "end_after_the_values": read(
            stopped(revenue=3), metrics=metrics, views=views, observation_end=as_day(5, "date")
        ),
        "moments": moments_of(stopped(revenue=4), metrics=metrics),
    }


@call(
    "directed.which_day_refusal_wins",
    "requests with two faults: which one a panel binding and a day view report",
)
def _() -> Any:
    from increment import AdjustmentSet, InferenceSpec, MultiplicitySpec, Winsorization

    capped = MetricSpec(name="revenue", winsorization=Winsorization(upper_value=8.0))
    observed = Observational(control_group="control", adjustment=AdjustmentSet(covariates=("pre",)))
    by_bh = AnalysisPlan(primary="revenue", view_multiplicity=MultiplicitySpec(correction="bh"))
    registered = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
    ever = [RETURNED_EVER]
    region = [segmented(name, "region") for name in ("daily", "daily_values", "asof", "asof_done")]
    through = View.asof().model_copy(update={"through_day": as_day(3, "date")})

    def asked(metrics: Any = (REVENUE,), views: Any = LIFTS, **more: Any) -> Any:
        return read(PANEL, metrics=list(metrics), views=views, whole=False, **more)

    views = {
        "population_and_unknown_metric": asked(
            options={"population": "triggered", "metrics": ["profit"]}
        ),
        "unknown_metric_and_through_day": asked(
            views=[("through", through)], options={"metrics": ["profit"]}
        ),
        "through_day_and_estimand": asked(
            views=[("through", through)], options={"estimands": ["late"]}
        ),
        "estimand_and_no_exposure": asked(exposure_date=None, options={"estimands": ["late"]}),
        "estimand_and_no_trigger": asked(
            views=[triggered("asof")], options={"estimands": ["late"]}
        ),
        "trigger_and_no_exposure": asked(views=[triggered("asof")], exposure_date=None),
        "no_exposure_and_capped": asked([capped], exposure_date=None),
        "capped_and_quantile": asked([capped, MEDIAN], views=EVERY),
        "capped_and_unknown_segment": asked([capped], views=region),
        "quantile_and_retention": asked([MEDIAN, RETURNED], views=EVERY),
        "quantile_and_unknown_segment": asked([MEDIAN], views=region),
        "retention_and_unknown_segment": asked([RETURNED], views=region),
        "open_retention_and_unknown_segment": asked(ever, views=region),
        "observational_and_unknown_segment": asked(design=observed, control=..., views=region),
        "observational_and_open_retention": asked(ever, design=observed, control=...),
        "bh_and_unknown_segment": asked(plan=by_bh, breakouts=["country"], views=region),
        "registered_and_unknown_segment": asked(
            plan=registered, design=INDEPENDENT, control=..., views=region
        ),
    }
    zoned = PANEL.with_columns(pl.col("day").cast(pl.Datetime("us", "UTC")))
    twice = pl.concat([PANEL, PANEL.head(1)])
    moved = edited(lambda row: {**row, "variant": "treatment" if row["day"] == 0 else "control"})
    window = {"metrics": [REVENUE_3D]}
    numbered = PANEL.with_columns(pl.lit(3).alias("exposed_on"))
    bindings = {
        "zoned_days_and_number_exposure": refusal(
            zoned.with_columns(pl.lit(3).alias("exposed_on")), metrics=[REVENUE]
        ),
        "kinds_and_bad_end": refusal(numbered, metrics=[REVENUE], observation_end="soon"),
        "kinds_and_duplicate_days": refusal(pl.concat([numbered, numbered.head(1)])),
        "bad_end_and_duplicate_days": refusal(twice, metrics=[REVENUE], observation_end="soon"),
        "duplicate_days_and_moved_unit": refusal(pl.concat([moved, moved.head(1)])),
        "moved_unit_and_window_without_exposure": refusal(moved, exposure_date=None, **window),
        "window_without_exposure_and_duplicate_days": refusal(twice, exposure_date=None, **window),
        "missing_column_and_window_without_exposure": refusal(
            PANEL, metrics=[REVENUE_3D, MetricSpec(name="profit")], exposure_date=None
        ),
        "absent_control_and_duplicate_days": refusal(twice, metrics=[REVENUE], control="holdout"),
        "absent_control_and_bad_end": refusal(
            PANEL, metrics=[REVENUE], control="holdout", observation_end="soon"
        ),
        "null_exposure_and_duplicate_days": refusal(
            pl.concat([twice, PANEL.head(1).with_columns(pl.lit(None).alias("exposed_on"))]),
            metrics=[REVENUE],
        ),
        "reserved_segment_and_missing_column": refusal(
            PANEL, metrics=[MetricSpec(name="profit")], breakouts=["n"]
        ),
    }
    from increment import ExclusionRestriction, ExperimentMetric, UptakeSpec

    claim = ExclusionRestriction(justification="the reminder acts only through uptake")
    better = MetricSpec(name="revenue", preferred_direction="increase")
    guarded = AnalysisPlan(guardrails=(ExperimentMetric(metric="revenue", margin=0.05),))
    done = segmented("asof_done", "region")

    def nudged(chosen: Any, exclusion: Any = claim, **more: Any) -> Any:
        return read(
            table(uptake_rows()),
            **{"metrics": [better], "views": chosen, "whole": False, **more},
            design=Encouragement(
                control_group="control",
                uptake=UptakeSpec(fact="took"),
                exclusion_restriction=exclusion,
            ),
            control=...,
            uptake="took",
        )

    encouraged = {
        "late_without_exclusion": nudged(LIFTS, None),
        "itt_without_exclusion": nudged(LIFTS, None, options={"estimands": ["itt"]}),
        "margin_and_unknown_segment": nudged(region, plan=guarded),
        "margin_on_itt": nudged(("asof",), plan=guarded, options={"estimands": ["itt"]}),
        "daily_late_and_unknown_segment": nudged(region),
        "exclusion_and_unknown_segment": nudged(region, None),
        "open_uptake_and_unknown_segment": nudged([done]),
        "exclusion_and_open_uptake": nudged(("asof_done",), None),
    }
    return {"views": views, "bindings": bindings, "encouraged": encouraged}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
