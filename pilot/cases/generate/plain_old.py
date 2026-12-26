"""Numeric snapshot of the public behaviour of plain arm comparisons in ``increment``.

"Plain" is the fixed-horizon comparison of each arm with control on a mean, a ratio or a
conversion rate: ``from_frame(shape="summary")``, ``run``, ``render``, ``MetricSpec``,
``Method``, ``View.overall``, ``estimators.impute``, ``moments_from_summaries``, ``to_frame``,
``tables.readout_table`` and ``estimates_to_readout``, with clustered units and triggered
populations where that path accepts them.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/plain_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python plain_old.py write <path.json>      record every call's public output
    python plain_old.py compare <path>         recompute and print every difference; exit 1 if any
    python plain_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Public names are imported from ``increment``, ``increment.estimators``, ``increment.estimation``,
``increment.workflows``, ``increment.tables``, ``increment.artifacts``, ``increment.errors``,
``increment.store`` and ``increment.query.session`` (the warehouse artifact store). Two imports
are not public: ``increment.query.artifact_contract`` (the extensions an artifact can publish)
and ``increment.evidence``.
Inputs are literal or seeded; the warehouse is an in-memory DuckDB and every file is written
under a temporary directory.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import contextlib
import copy
import datetime as dt
import math
import pickle
import random
import re
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

import increment
import increment.workflows
from increment import (
    AnalysisPlan,
    CupedCovariate,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    MultiplicitySpec,
    Randomized,
    View,
    from_frame,
    from_moments,
    render,
    run,
)
from increment.errors import CodedError, IncrementWarning
from increment.estimators import impute, moments_from_summaries, to_frame

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads after binding a frame.
# --------------------------------------------------------------------------------------

ROLES = {"unit": "unit", "group": "arm"}
HALF = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
INDEPENDENT = Randomized(
    control_group="control",
    allocation={"control": 0.5, "treatment": 0.5},
    allocation_scheme="independent",
)


def coded_warnings(caught: Iterable[warnings.WarningMessage]) -> list[dict[str, Any]]:
    """The package's own warnings as (class, code, context), in emission order."""
    out = []
    for item in caught:
        message = item.message
        if not type(message).__module__.startswith("increment"):
            continue
        context = getattr(message, "context", None)
        out.append(
            {
                "class": type(message).__name__,
                "code": getattr(message, "code", None),
                "context": norm(dict(context)) if isinstance(context, Mapping) else None,
            }
        )
    return out


def read(
    experiment: Any,
    reader: Any,
    *,
    backend: str = "polars",
    cells: bool = False,
    run_options: Mapping[str, Any] | None = None,
    view: Any = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
    close: bool = True,
) -> dict[str, Any]:
    """Run the experiment and record the rows, their frame, the effects, decisions and metadata.

    ``view`` selects the readout of one view of a several-view run. ``then(experiment, reader,
    result)`` adds whatever else the call reads while the reader is open; ``close=False``
    leaves the reader open for a later read. The context of each coded warning is recorded
    beside the result; ``_record`` keeps only its class and code.
    """
    out: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with reader if close else contextlib.nullcontext():
            try:
                result = run(experiment, reader, **dict(run_options or {}))
            except Exception as error:
                out["run"] = {"$raised": raised(error)}
            else:
                readout = (
                    (lambda: result.readout()) if view is None else (lambda: result.readout(view))
                )
                out["rows"] = attempt(lambda: list(readout()))
                out["readout"] = attempt(lambda: readout().to_frame(backend=backend))
                out["effects"] = attempt(lambda: result.effects)
                out["decisions"] = attempt(lambda: result.decisions)
                out["metadata"] = attempt(lambda: result.metadata)
                if cells:
                    out["cells"] = attempt(lambda: result.cells)
                    out["result_frame"] = attempt(lambda: result.to_frame(backend=backend))
                if then is not None:
                    out["then"] = attempt(lambda: then(experiment, reader, result))
    out["warned"] = coded_warnings(caught)
    for item in caught:
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return out


def bind(frame: Any, **binding: Any) -> tuple[Any, Any]:
    """``from_frame(shape="summary")`` with this script's column roles as defaults."""
    options = {**ROLES, **binding}
    if "design" not in options and "control" not in options:
        options["control"] = "control"
    return from_frame(frame, shape="summary", **options)


def analyze(frame: Any, *, reading: Mapping[str, Any] | None = None, **binding: Any) -> Any:
    """Bind a one-row-per-unit frame and read it; a refused binding is recorded as ``bind``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            experiment, reader = bind(frame, **binding)
        except Exception as error:
            return {"bind": {"$raised": raised(error)}, "warned": coded_warnings(caught)}
    for item in caught:
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    out = read(experiment, reader, **dict(reading or {}))
    out["warned"] = coded_warnings(caught) + out["warned"]
    return out


def accepted(thunk: Callable[[], Any]) -> Any:
    """``"accepted"`` when a request expected to be refused goes through, else its refusal."""
    try:
        thunk()
    except Exception as error:
        return {"$raised": raised(error)}
    return "accepted"


def units_in_order(recorded: dict[str, Any]) -> dict[str, Any]:
    """A recorded duplicate-units refusal with its example units sorted: today's package lists
    them in no fixed order."""
    context = recorded.get("bind", {}).get("$raised", {}).get("context", {})
    if isinstance(context.get("units"), list):
        context["units"] = sorted(context["units"], key=repr)
    return recorded


def brief(result: Any, *, audience: str = "brief") -> list[str]:
    """Rendered text as lines; a call that records it pins wording."""
    return render(result, audience).splitlines()


def printed(result: Any) -> list[str]:
    """``str(result)`` as lines, without the first: it names the run by a random identifier."""
    return str(result).splitlines()[1:]


# --------------------------------------------------------------------------------------
# Inputs: seeded populations of units, as rows; every value is a short binary fraction.
# --------------------------------------------------------------------------------------

ARMS = ("control", "treatment")
THREE_ARMS = ("control", "a", "b")
COUNTRIES = ("US", "DE", "JP")


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def quarter(value: float) -> float:
    """``value`` rounded to a multiple of 0.25, so sums are exact in any order."""
    return round(value * 4) / 4


def order_amounts(seed: int, index: int, shift: float) -> list[float]:
    """The amounts of one unit's orders (none to four), in quarters."""
    count = int(5 * jitter(seed, index, 2))
    return [quarter(4 + 12 * jitter(seed, index, 10 + k) + 2 * shift) for k in range(count)]


def drawn_units(
    per_arm: int = 60,
    arms: Sequence[str] = ARMS,
    *,
    seed: int = 0,
    effects: Mapping[str, float] | None = None,
    stores: int = 12,
) -> list[tuple[dict[str, Any], list[float]]]:
    """Each unit's row and the amounts of its orders, from one seeded draw."""
    shifts = {arm: float(position) for position, arm in enumerate(arms)}
    shifts.update(effects or {})
    drawn = []
    for index in range(per_arm * len(arms)):
        arm = arms[index % len(arms)]
        shift = shifts[arm]
        amounts = order_amounts(seed, index, shift)
        revenue = sum(amounts)
        row = {
            "unit": f"u{index:05d}",
            "arm": arm,
            "revenue": revenue,
            "orders": len(amounts),
            "visits": 1 + int(6 * jitter(seed, index, 4)),
            "converted": int(jitter(seed, index, 3) + 0.08 * shift > 0.55),
            "store": f"{arm[0]}{(index // len(arms)) % stores:02d}",
            "country": COUNTRIES[(index // len(arms)) % len(COUNTRIES)],
            "baseline": quarter(3 + 0.5 * revenue + 8 * jitter(seed, index, 5)),
        }
        drawn.append((row, amounts))
    return drawn


def population(per_arm: int = 60, arms: Sequence[str] = ARMS, **draw: Any) -> list[dict[str, Any]]:
    """One row per unit: revenue and orders from its order amounts, visits, a 0/1 flag,
    a store that sits inside one arm, a country and a pre-period baseline."""
    return [row for row, _ in drawn_units(per_arm, arms, **draw)]


def with_column(
    rows: Sequence[Mapping[str, Any]], name: str, value: Callable[[int, Mapping[str, Any]], Any]
) -> list[dict[str, Any]]:
    """``rows`` with column ``name`` set to ``value(index, row)``."""
    return [{**row, name: value(index, row)} for index, row in enumerate(rows)]


def table(rows: Sequence[Mapping[str, Any]], **schema: Any) -> pl.DataFrame:
    """A Polars frame of ``rows``; every row is read before a column's type is chosen."""
    return pl.DataFrame(list(rows), schema_overrides=schema or None, infer_schema_length=None)


def dense_conversions(
    per_arm: int = 5200, *, rates: Mapping[str, float] | None = None, seed: int = 7
) -> pl.DataFrame:
    """A 0/1 outcome with thousands of successes and failures in every arm: the counts at
    which a conversion rate is compared on the delta-method route."""
    shares = {"control": 0.45, "treatment": 0.48, **dict(rates or {})}
    arms = tuple(shares)
    total = per_arm * len(arms)
    labels = [arms[index % len(arms)] for index in range(total)]
    return pl.DataFrame(
        {
            "unit": [f"d{index:06d}" for index in range(total)],
            "arm": labels,
            "purchased": [
                int(jitter(seed, index, 1) < shares[labels[index]]) for index in range(total)
            ],
        }
    )


BASE = population()
REVENUE = MetricSpec(name="revenue", type="mean", preferred_direction="increase")
CONVERTED = MetricSpec(name="converted", type="conversion", preferred_direction="increase")
AOV = MetricSpec(
    name="aov",
    type="ratio",
    numerator="revenue",
    denominator="orders",
    preferred_direction="increase",
)
KINDS = [REVENUE, AOV, CONVERTED]
KIND_NAMES = tuple(spec.name for spec in KINDS)
PURCHASED = MetricSpec(name="purchased", type="conversion", preferred_direction="increase")


# --------------------------------------------------------------------------------------
# Documented examples: docs/guides/quickstart.md, metric-types.md, reading-results.md,
# refusals.md and docs/reference/result-fields.md, as written there.
# --------------------------------------------------------------------------------------


def _quickstart() -> tuple[Any, Any]:
    df = pl.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8"],
            "variant": ["control", "treatment"] * 4,
            "revenue": [12.0, 14.5, 9.0, 13.0, 11.5, 15.0, 10.0, 12.5],
        }
    )
    return increment.from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[increment.MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
        plan=increment.AnalysisPlan(primary="revenue"),
    )


@call("doc.quickstart", "Quickstart: eight units, one mean, 50/50 independent; brief text")
def _() -> Any:
    experiment, reader = _quickstart()
    return read(
        experiment,
        reader,
        cells=True,
        then=lambda e, r, result: {"brief": brief(result), "printed": printed(result)},
    )


@call("doc.quickstart_impute", "Quickstart: pooled-mean fill of a declared covariate, pyarrow")
def _() -> Any:
    units = pa.table({"baseline": [4.0, None, 8.0]})
    filled, n_filled = impute.pooled_mean(units, "baseline", roles={"baseline": "covariate"})
    return {"n_filled": n_filled, "baseline": filled["baseline"].to_pylist(), "frame": filled}


def _metric_demo() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(8)],
            "variant": ["control"] * 4 + ["treatment"] * 4,
            "revenue": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
            "converted": [0, 1, 0, 1, 1, 0, 1, 1],
        }
    )


@call("doc.metric_types_first", "Metric types: mean and conversion declared by a name-to-type map")
def _() -> Any:
    experiment, reader = increment.from_frame(
        _metric_demo(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean", "converted": "conversion"},
    )
    return read(
        experiment,
        reader,
        then=lambda e, r, result: [
            (row.metric, row.group_id, row.lift) for row in result.readout()
        ],
    )


@call("doc.metric_types_dtype", "Metric types: Boolean and float storage, inferred and declared")
def _() -> Any:
    n = 1000
    control_successes = 100
    treatment_successes = 130
    successes = (
        [True] * control_successes
        + [False] * (n - control_successes)
        + [True] * treatment_successes
        + [False] * (n - treatment_successes)
    )
    df = pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "success_bool": successes,
            "success_float": [float(value) for value in successes],
        },
        schema_overrides={"success_float": pl.Float64},
    )

    def one(column: str, metric_type: str | None = None) -> Any:
        metric = (
            column if metric_type is None else increment.MetricSpec(name=column, type=metric_type)
        )
        experiment, reader = increment.from_frame(
            df,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=[metric],
        )
        return read(experiment, reader)

    return {
        "bool_inferred": attempt(lambda: one("success_bool")),
        "float_inferred": attempt(lambda: one("success_float")),
        "bool_as_conversion": attempt(lambda: one("success_bool", "conversion")),
        "float_as_conversion": attempt(lambda: one("success_float", "conversion")),
        "bool_as_mean": attempt(lambda: one("success_bool", "mean")),
        "float_as_mean": attempt(lambda: one("success_float", "mean")),
    }


@call("doc.metric_types_three_kinds", "Metric types: mean, renamed conversion and ratio, seed 11")
def _() -> Any:
    rng = random.Random(11)
    n = 400
    df = pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "revenue": [max(0.0, rng.gauss(10, 4)) for _ in range(n)]
            + [max(0.0, rng.gauss(11, 4)) for _ in range(n)],
            "converted": [int(rng.random() < 0.30) for _ in range(n)]
            + [int(rng.random() < 0.34) for _ in range(n)],
            "orders": [rng.randint(1, 5) for _ in range(2 * n)],
        }
    )
    experiment, reader = increment.from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[
            increment.MetricSpec(name="revenue", type="mean"),
            increment.MetricSpec(name="purchase_rate", type="conversion", value_column="converted"),
            increment.MetricSpec(
                name="revenue_per_order",
                type="ratio",
                numerator="revenue",
                denominator="orders",
            ),
        ],
    )
    return read(experiment, reader)


@call("doc.metric_types_winsor_spec", "Metric types: the fixed-cap MetricSpec declared on the page")
def _() -> Any:
    return increment.MetricSpec(
        name="revenue_per_user",
        type="mean",
        winsorization={"upper_value": 500.0},
    )


def _reading_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


def table_parts(built: Any) -> dict[str, Any]:
    """What a ``readout_table`` holds apart from its rendering: its class and its data frame."""
    data = getattr(built, "data", None)
    return {"class": type(built).__name__, "data": data if data is not None else "<no data>"}


@call("doc.reading_results", "Reading results: 40% lift that blocks; table and both frames")
def _() -> Any:
    from increment.tables import readout_table

    experiment, reader = increment.from_frame(
        _reading_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[increment.MetricSpec(name="value", type="mean", preferred_direction="increase")],
        plan=increment.AnalysisPlan(primary="value"),
    )
    return read(
        experiment,
        reader,
        then=lambda e, r, result: {
            "brief": brief(result),
            "program": result.decisions.program,
            "table": attempt(lambda: table_parts(readout_table(result))),
            "full": attempt(lambda: result.to_frame(backend="polars")),
            "compact": attempt(lambda: result.to_frame(backend="polars", columns="summary")),
        },
    )


@call("doc.result_fields_working_example", "Result fields: table, column selections, saved JSON")
def _() -> Any:
    from increment.tables import readout_table

    experiment, reader = increment.from_frame(
        _reading_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics={"value": "mean"},
        plan=increment.AnalysisPlan(primary="value"),
    )
    columns = ["metric", "group_id", "lift", "lb", "ub"]
    return read(
        experiment,
        reader,
        then=lambda e, r, result: {
            "table": attempt(lambda: table_parts(readout_table(result))),
            "summary": attempt(lambda: result.to_frame(backend="polars", columns=columns)),
            "compact": attempt(lambda: result.to_frame(backend="polars", columns="summary")),
            "printed": printed(result),
            "saved_rows": attempt(lambda: result.readout().model_dump_json()),
        },
    )


def _guard_frame() -> pl.DataFrame:
    rng = random.Random(13)
    n = 200
    arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(n)]
    return pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(n)],
            "variant": arms,
            "revenue": [10.0 + (i * 7) % 11 + (arm == "treatment") for i, arm in enumerate(arms)],
            "converted": [int(arm == "treatment" and i % 5 < 2) for i, arm in enumerate(arms)],
        }
    )


def _guard_binding() -> tuple[Any, Any]:
    return increment.from_frame(
        _guard_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics={"revenue": "mean", "converted": "conversion"},
    )


@call("doc.result_fields_missing_point", "Result fields: zero control conversions keep a set")
def _() -> Any:
    from increment.tables import estimates_to_readout, readout_table

    def more(experiment: Any, reader: Any, result: Any) -> Any:
        results = result.readout()
        row = next(r for r in results if r.metric == "converted")
        return {
            "table": attempt(
                lambda: table_parts(readout_table(results, title="Revenue and conversion"))
            ),
            "decision_table": attempt(
                lambda: results.to_frame(backend="polars", columns="summary")
            ),
            "custom_table": attempt(
                lambda: results.to_frame(
                    backend="polars",
                    columns=["metric", "group_id", "method", "lift", "lb", "ub"],
                )
            ),
            "unknown_columns": attempt(lambda: results.to_frame(columns=["metric", "nope"])),
            "columns_string": attempt(lambda: results.to_frame(columns="lift")),
            "stat_sig": row.stat_sig(),
            "binomial_set": row.binomial_set,
            "require_lift": attempt(row.require_lift),
            "flat_rows": attempt(lambda: estimates_to_readout(list(results))),
        }

    experiment, reader = _guard_binding()
    return read(experiment, reader, then=more)


@call("doc.result_fields_negative_mean", "Result fields: negative control mean, additive decision")
def _() -> Any:
    k = 40
    negative = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(2 * k)],
            "variant": ["control"] * k + ["treatment"] * k,
            "delta": [-3.0 + (i * 7) % 5 for i in range(k)]
            + [-1.0 + (i * 7) % 5 for i in range(k)],
        }
    )
    experiment, reader = increment.from_frame(
        negative,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"delta": "mean"},
    )
    return read(
        experiment,
        reader,
        then=lambda e, r, result: {
            "stat_sig": result.readout()[0].stat_sig(),
            "p_value": result.readout()[0].p_value(),
        },
    )


@call("doc.result_fields_winsor_zero_control", "Result fields: capped mean, control sums to zero")
def _() -> Any:
    k = 40
    zero_control = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(2 * k)],
            "variant": ["control"] * k + ["treatment"] * k,
            "revenue": [0.0] * k + [float(1 + (i * 7) % 5) for i in range(k)],
        }
    )
    experiment, reader = increment.from_frame(
        zero_control,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[
            increment.MetricSpec(
                name="revenue",
                type="mean",
                winsorization={
                    "upper_percentile": 0.9,
                    "support": {"lower": 0.0, "provenance": "Revenue is nonnegative by definition"},
                    "inference": {"method": "joint-rank-projection-v1"},
                },
            )
        ],
    )
    return read(experiment, reader)


@call("doc.result_fields_point_without_interval", "Result fields: clustered constant arms")
def _() -> Any:
    m = 100
    degenerate = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(2 * m)],
            "variant": ["control"] * m + ["treatment"] * m,
            "store": [f"s{i // 2:03d}" for i in range(2 * m)],
            "revenue": [10.0] * m + [11.0] * m,
        }
    )
    experiment, reader = increment.from_frame(
        degenerate,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
        cluster="store",
    )
    return read(experiment, reader, then=lambda e, r, result: result.readout()[0].stat_sig())


@call("doc.result_fields_one_sided", "Result fields: directional conversion test, open interval")
def _() -> Any:
    n = 100
    purchases = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "purchased": [1] * 30 + [0] * 70 + [1] * 45 + [0] * 55,
        }
    )
    experiment, reader = increment.from_frame(
        purchases,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[increment.MetricSpec(name="purchased", type="conversion")],
        plan=increment.AnalysisPlan(primary="purchased", alternative="greater"),
    )
    return read(
        experiment,
        reader,
        then=lambda e, r, result: {
            "excludes_zero": result.readout()[0].lift.excludes(0.0),
            "stat_sig": result.readout()[0].stat_sig(),
        },
    )


@call("doc.result_fields_sequential_asymptotic", "Result fields: asymptotic sequential mean row")
def _() -> Any:
    k = 200
    monitored = pl.DataFrame(
        {
            "unit": [f"u{i:04d}" for i in range(2 * k)],
            "arm": ["control"] * k + ["treatment"] * k,
            "enrolled_on": [1] * (2 * k),
            "revenue": [10.0 + (i * 37) % 17 for i in range(k)]
            + [11.5 + (i * 37) % 17 for i in range(k)],
        }
    )
    experiment, reader = increment.from_frame(
        monitored,
        shape="summary",
        unit="unit",
        group="arm",
        design=increment.Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        metrics=[increment.MetricSpec(name="revenue", type="mean")],
        experiment_id="revenue-monitor",
        plan=increment.AnalysisPlan(
            primary="revenue",
            inference=increment.InferenceSpec(
                kind="asymptotic_mean", expected_decision_sample_size=400
            ),
        ),
        exposure_date="enrolled_on",
    )
    return read(
        experiment, reader, then=lambda e, r, result: result.readout()[0].sequential_result.bounds
    )


@call("doc.result_fields_sequential_exact", "Result fields: always-valid conversion row")
def _() -> Any:
    registered = pl.DataFrame(
        [
            {"unit": f"{i:08d}-{arm}", "arm": arm, "outcome": value, "exposure": i}
            for i, pair in enumerate(zip([0, 0, 0, 1] * 50, [0, 1, 1, 1] * 50, strict=True))
            for arm, value in zip(("control", "treatment"), pair, strict=True)
        ]
    )
    experiment, reader = increment.from_frame(
        registered,
        shape="summary",
        unit="unit",
        group="arm",
        exposure_date="exposure",
        metrics=[increment.MetricSpec(name="outcome", type="conversion")],
        design=increment.Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        experiment_id="experiment",
        plan=increment.AnalysisPlan(
            primary="outcome",
            inference=increment.InferenceSpec(kind="always_valid", baseline_rate=Fraction(3, 10)),
        ),
    )

    def more(experiment: Any, reader: Any, result: Any) -> Any:
        exact = result.readout()[0]
        retained = exact.require_sequential_result()
        return {"stat_sig": exact.stat_sig(), "bounds": retained.bounds, "log_e": retained.log_e}

    return read(experiment, reader, then=more)


def _doc_switchback() -> tuple[Any, Any]:
    from increment.estimators import SharedScheduleOrder, SwitchbackAssignment, SwitchbackWindow

    orders = [("control", "treatment")] * 2 + [("treatment", "control")] * 2
    shifts = [-1, 1, -2, 2]
    panel = pl.DataFrame(
        [
            {
                "unit": f"u{unit}",
                "cycle": block,
                "period": period,
                "step": 0,
                "group": group,
                "value": 10.0 + (effect + shifts[block]) * (group == "treatment"),
            }
            for unit, effect in enumerate([4, 6, 8])
            for block, order in enumerate(orders)
            for period, group in enumerate(order)
        ]
    )
    return increment.from_switchback_frame(
        panel,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
        ),
        assignment=SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    )


@call("doc.result_fields_flat_rows", "Result fields: lift rows and contrasts as one flat list")
def _() -> Any:
    from increment.tables import estimates_to_readout

    experiment, reader = _guard_binding()
    with reader:
        results = increment.run(experiment, reader).readout()
    switchback, switchback_reader = _doc_switchback()
    with switchback_reader:
        contrasts = increment.run(switchback, switchback_reader).readout()
    table = results.to_frame(backend="polars")
    return {
        "converted_row": table.filter(pl.col("metric") == "converted").row(0, named=True),
        "contrast_columns": contrasts.to_frame(backend="polars").columns,
        "flat_rows": attempt(lambda: estimates_to_readout([*results, *contrasts])),
    }


def _guardrail_inputs() -> tuple[pl.DataFrame, list[int]]:
    rng = random.Random(7)
    n = 500
    arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(2 * n)]
    revenue = [max(0.0, rng.gauss(10 + (arm == "treatment"), 4)) for arm in arms]
    complaints = [int(rng.random() < 0.04) for _ in arms]
    df = pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(2 * n)],
            "variant": arms,
            "revenue": revenue,
            "complaints": [
                None if arm == "treatment" else value
                for arm, value in zip(arms, complaints, strict=True)
            ],
        }
    )
    return df, complaints


def _guardrail_binding(df: pl.DataFrame) -> tuple[Any, Any]:
    return increment.from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            "revenue",
            increment.MetricSpec(
                name="complaints",
                type="conversion",
                missing="skip",
                preferred_direction="decrease",
            ),
        ],
        plan=increment.AnalysisPlan(
            primary="revenue",
            guardrails=[increment.ExperimentMetric(metric="complaints", margin_abs=0.02)],
        ),
    )


@call("doc.result_fields_guardrail_unavailable", "Result fields: guardrail with no treatment data")
def _() -> Any:
    df, _ = _guardrail_inputs()
    with warnings.catch_warnings(record=True) as data_warnings:
        warnings.simplefilter("always", IncrementWarning)
        experiment, reader = _guardrail_binding(df)
    out = read(experiment, reader, then=lambda e, r, result: brief(result))
    out["bind_warned"] = coded_warnings(data_warnings)
    return out


@call("doc.result_fields_guardrail_recovered", "Result fields: the guardrail after the repair")
def _() -> Any:
    df, complaints = _guardrail_inputs()
    recovered_df = df.with_columns(pl.Series("complaints", complaints))
    experiment, reader = _guardrail_binding(recovered_df)
    return read(experiment, reader, then=lambda e, r, result: brief(result))


@call("doc.refusals_sequential_allocation", "Refusals: missing allocation refused, then declared")
def _() -> Any:
    frame = pd.DataFrame(
        [
            {"unit": "c1", "arm": "control", "outcome": 2.0, "exposure": 1},
            {"unit": "c2", "arm": "control", "outcome": 3.0, "exposure": 2},
            {"unit": "t1", "arm": "treatment", "outcome": 4.0, "exposure": 3},
            {"unit": "t2", "arm": "treatment", "outcome": 5.0, "exposure": 4},
        ]
    )
    plan = increment.AnalysisPlan(
        primary="outcome", inference=increment.InferenceSpec(kind="asymptotic_mean")
    )
    metrics = [increment.MetricSpec(name="outcome", type="mean")]

    def binding(design: Any) -> tuple[Any, Any]:
        return increment.from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            design=design,
            metrics=metrics,
            experiment_id="example",
            plan=plan,
            exposure_date="exposure",
        )

    def refusal_record(exc: CodedError) -> tuple[str, dict[str, object]]:
        return exc.code, dict(exc.context)

    def refused() -> Any:
        try:
            binding(increment.Randomized(control_group="control"))
        except CodedError as exc:
            return refusal_record(exc)
        return "accepted"

    experiment, reader = binding(
        increment.Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    )
    return {
        "refusal_record": attempt(refused),
        "missing_allocation": attempt(
            lambda: binding(increment.Randomized(control_group="control"))
        ),
        "declared": read(experiment, reader, backend="pandas"),
    }


# --------------------------------------------------------------------------------------
# Metric kinds and arms
# --------------------------------------------------------------------------------------


@call("kind.two_arms", "Mean, ratio and sparse conversion on the base population; cells and frame")
def _() -> Any:
    return analyze(table(BASE), metrics=KINDS, reading={"cells": True})


@call("kind.three_arms", "Three arms: each treatment arm against control, all kinds")
def _() -> Any:
    return analyze(table(population(arms=THREE_ARMS)), metrics=KINDS)


@call("kind.three_arms_other_control", "Three arms with a middle arm declared as control")
def _() -> Any:
    return analyze(table(population(arms=THREE_ARMS)), metrics=KINDS, control="a")


@call("kind.unequal_arms", "Arms of 90 and 30 units: Welch degrees of freedom, all kinds")
def _() -> Any:
    rows = [
        row for index, row in enumerate(population(90)) if row["arm"] == "control" or index % 3 == 1
    ]
    return analyze(table(rows), metrics=KINDS)


@call("kind.conversion_dense", "Conversion with thousands of events per arm: delta-method route")
def _() -> Any:
    return analyze(dense_conversions(), metrics=[PURCHASED], reading={"cells": True})


@call("kind.conversion_dense_three_arms", "Dense conversion with two treatment arms and a decrease")
def _() -> Any:
    frame = dense_conversions(rates={"control": 0.5, "treatment": 0.47, "b": 0.52})
    return analyze(frame, metrics=[PURCHASED])


@call("kind.mapping_and_bare_names", "Metrics as a mapping, as bare column names, and mixed")
def _() -> Any:
    frame = table(with_column(BASE, "flag", lambda _, row: bool(row["converted"])))
    return {
        "mapping": analyze(frame, metrics={"revenue": "mean", "converted": "conversion"}),
        "bare_float": analyze(frame, metrics=["revenue"]),
        "bare_boolean": analyze(frame, metrics=["flag"]),
        "bare_integer": analyze(frame, metrics=["orders"]),
        "mixed": analyze(frame, metrics=["revenue", MetricSpec(name="orders", type="mean")]),
        "single_spec": analyze(frame, metrics=REVENUE),
        "single_name": analyze(frame, metrics="revenue"),
    }


@call("kind.default_type_and_value_column", "MetricSpec defaults to mean; value_column renames")
def _() -> Any:
    frame = table(BASE)
    return {
        "default_type": analyze(frame, metrics=[MetricSpec(name="revenue")]),
        "renamed_mean": analyze(frame, metrics=[MetricSpec(name="rev", value_column="revenue")]),
        "renamed_conversion": analyze(
            frame, metrics=[MetricSpec(name="rate", type="conversion", value_column="converted")]
        ),
        "same_column_twice": analyze(
            frame,
            metrics=[
                MetricSpec(name="revenue"),
                MetricSpec(name="revenue_again", value_column="revenue"),
            ],
        ),
        "ratio_shares_columns": analyze(
            frame,
            metrics=[
                MetricSpec(name="orders"),
                AOV,
                MetricSpec(
                    name="per_visit", type="ratio", numerator="revenue", denominator="visits"
                ),
            ],
        ),
    }


@call("kind.experiment_id", "experiment_id default and a declared one: identity fields")
def _() -> Any:
    frame = table(BASE)
    return {
        "default": analyze(frame, metrics=[REVENUE], reading={"cells": True}),
        "declared": analyze(
            frame, metrics=[REVENUE], experiment_id="checkout-2026", reading={"cells": True}
        ),
    }


# --------------------------------------------------------------------------------------
# The plan: level, alternative, roles
# --------------------------------------------------------------------------------------


def _planned(**plan: Any) -> Any:
    return analyze(table(BASE), metrics=KINDS, plan=AnalysisPlan(**plan))


@call("plan.none_and_default", "No plan against a plan that only names the primary")
def _() -> Any:
    return {
        "no_plan": analyze(table(BASE), metrics=KINDS),
        "primary_only": _planned(primary="revenue"),
        "empty_plan": _planned(),
    }


def _alone(alpha: float) -> dict[str, Any]:
    """Each kind as the only metric and the only primary, so the level acts alone."""
    plan = AnalysisPlan(primary="revenue", alpha=alpha)
    return {
        "mean": analyze(table(BASE), metrics=[REVENUE], plan=plan),
        "ratio": analyze(table(BASE), metrics=[AOV], plan=AnalysisPlan(primary="aov", alpha=alpha)),
        "conversion_dense": analyze(
            dense_conversions(),
            metrics=[PURCHASED],
            plan=AnalysisPlan(primary="purchased", alpha=alpha),
        ),
    }


@call("plan.alpha_values", "alpha: default, 0.1, 0.01 and towards both ends of its open range")
def _() -> Any:
    return {
        str(alpha): attempt(lambda alpha=alpha: _alone(alpha))
        for alpha in (
            0.05,
            0.1,
            0.01,
            1e-12,
            1e-300,
            5e-324,
            0.5,
            0.999999,
            math.nextafter(1.0, 0.0),
        )
    }


@call("plan.alpha_outside", "alpha at and beyond 0 and 1, non-finite and of the wrong type")
def _() -> Any:
    return {
        repr(alpha): attempt(lambda alpha=alpha: AnalysisPlan(primary="revenue", alpha=alpha))
        for alpha in (0, 1, -0.05, 1.5, 0.0, 1.0, math.nan, math.inf, "0.05", "five", None, True)
    }


@call("plan.alternative", "alternative: two-sided, greater and less, on every kind")
def _() -> Any:
    frame = table(BASE)
    neutral = [
        MetricSpec(name="revenue"),
        MetricSpec(name="aov", type="ratio", numerator="revenue", denominator="orders"),
        MetricSpec(name="converted", type="conversion"),
    ]
    return {
        alternative: analyze(
            frame, metrics=neutral, plan=AnalysisPlan(primary=KIND_NAMES, alternative=alternative)
        )
        for alternative in ("two-sided", "greater", "less")
    }


@call("plan.alternative_dense_conversion", "One-sided tests on the dense conversion route")
def _() -> Any:
    frame = dense_conversions()
    spec = MetricSpec(name="purchased", type="conversion")
    return {
        alternative: analyze(
            frame, metrics=[spec], plan=AnalysisPlan(primary="purchased", alternative=alternative)
        )
        for alternative in ("greater", "less")
    }


@call("plan.alternative_against_direction", "A one-sided test on a primary's adverse side")
def _() -> Any:
    frame = table(BASE)
    lower = MetricSpec(name="revenue", preferred_direction="decrease")
    return {
        "increase_less": analyze(
            frame, metrics=[REVENUE], plan=AnalysisPlan(primary="revenue", alternative="less")
        ),
        "decrease_greater": analyze(
            frame, metrics=[lower], plan=AnalysisPlan(primary="revenue", alternative="greater")
        ),
        "decrease_less": analyze(
            frame, metrics=[lower], plan=AnalysisPlan(primary="revenue", alternative="less")
        ),
        "neutral_less": analyze(
            frame,
            metrics=[MetricSpec(name="revenue", preferred_direction="neutral")],
            plan=AnalysisPlan(primary="revenue", alternative="less"),
        ),
    }


@call("plan.primaries_split_alpha", "One, two and three primaries: the level each row gets")
def _() -> Any:
    return {
        "one": _planned(primary="revenue"),
        "two": _planned(primary=("revenue", "aov")),
        "three": _planned(primary=KIND_NAMES),
        "three_at_0.15": _planned(primary=KIND_NAMES, alpha=0.15),
        "one_at_0.05_over_3": _planned(primary="revenue", alpha=0.05 / 3),
        "list_form": _planned(primary=["revenue", "aov"]),
    }


@call("plan.three_arms_split", "Two treatment arms under one primary and under two")
def _() -> Any:
    frame = table(population(arms=THREE_ARMS))
    return {
        "one_primary": analyze(frame, metrics=KINDS, plan=AnalysisPlan(primary="revenue")),
        "two_primaries": analyze(
            frame, metrics=KINDS, plan=AnalysisPlan(primary=("revenue", "aov"))
        ),
    }


@call("plan.secondaries", "Combination with decisions: secondaries selected at q, default and 0.2")
def _() -> Any:
    return {
        "default_q": _planned(primary="revenue", secondaries=("aov", "converted")),
        "q_0.2": _planned(primary="revenue", secondaries=("aov", "converted"), q=0.2),
        "q_0.001": _planned(primary="revenue", secondaries=("aov", "converted"), q=0.001),
        "some_secondaries": _planned(primary="revenue", secondaries=("aov",)),
        "secondaries_only": _planned(secondaries=KIND_NAMES),
    }


@call(
    "plan.guardrails",
    "Combination with decisions: guardrail with a relative and an absolute margin",
)
def _() -> Any:
    return {
        "relative_margin": _planned(
            primary="revenue", guardrails=(ExperimentMetric(metric="aov", margin=0.05),)
        ),
        "absolute_margin": _planned(
            primary="revenue", guardrails=(ExperimentMetric(metric="aov", margin_abs=0.5),)
        ),
        "conversion_absolute_margin": _planned(
            primary="revenue", guardrails=(ExperimentMetric(metric="converted", margin_abs=0.1),)
        ),
        "no_margin": _planned(primary="revenue", guardrails=("aov",)),
        "both_margins": attempt(
            lambda: ExperimentMetric(metric="aov", margin=0.05, margin_abs=0.5)
        ),
    }


@call("plan.experiment_metric_entries", "Plan entries as ExperimentMetric, with a method each")
def _() -> Any:
    return {
        "primary_entry": attempt(lambda: _planned(primary=ExperimentMetric(metric="revenue"))),
        "entry_method_spec": attempt(
            lambda: _planned(
                primary=ExperimentMetric(
                    metric="revenue", decision_method=increment.MethodSpec(name="raw")
                )
            )
        ),
        "entry_method": attempt(
            lambda: ExperimentMetric(
                metric="revenue", decision_method=Method.unadjusted(name="raw")
            )
        ),
        "same_metric_twice": attempt(
            lambda: _planned(primary="revenue", secondaries=("revenue", "aov", "converted"))
        ),
    }


@call("plan.view_multiplicity", "view_multiplicity none, bh and bonferroni on the overall view")
def _() -> Any:
    return {
        correction: attempt(
            lambda correction=correction: _planned(
                primary="revenue",
                secondaries=("aov", "converted"),
                view_multiplicity=MultiplicitySpec(correction=correction),
            )
        )
        for correction in ("none", "bh", "bonferroni")
    }


# --------------------------------------------------------------------------------------
# The design: control, allocation and its scheme
# --------------------------------------------------------------------------------------


@call("design.control_or_design", "control= against design=Randomized, with and without allocation")
def _() -> Any:
    frame = table(BASE)
    return {
        "control": analyze(frame, metrics=[REVENUE], control="control"),
        "design_bare": analyze(
            frame, metrics=[REVENUE], design=Randomized(control_group="control")
        ),
        "design_allocation": analyze(frame, metrics=[REVENUE], design=HALF),
        "treatment_as_control": analyze(frame, metrics=[REVENUE], control="treatment"),
    }


@call("design.allocation_scheme", "allocation_scheme: each value and none")
def _() -> Any:
    frame = table(BASE)
    return {
        str(scheme): analyze(
            frame,
            metrics=[REVENUE],
            plan=AnalysisPlan(primary="revenue"),
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
                allocation_scheme=scheme,
            ),
        )
        for scheme in ("independent", "blocked", "adaptive", "quota", "fixed_counts", None)
    }


@call("design.allocation_shares", "Unequal, unnormalised and three-arm allocations; a missed split")
def _() -> Any:
    def design(allocation: Mapping[str, float], scheme: str | None = "independent") -> Any:
        return Randomized(control_group="control", allocation=allocation, allocation_scheme=scheme)

    uneven = [
        row for index, row in enumerate(population(90)) if row["arm"] == "control" or index % 3 == 1
    ]
    lopsided = [
        row
        for index, row in enumerate(population(200))
        if row["arm"] == "control" or index % 4 == 1
    ]
    plan = AnalysisPlan(primary="revenue")
    return {
        "three_to_one": analyze(
            table(uneven),
            metrics=[REVENUE],
            plan=plan,
            design=design({"control": 0.75, "treatment": 0.25}),
        ),
        "declared_half_observed_4_to_1": analyze(
            table(lopsided),
            metrics=[REVENUE],
            plan=plan,
            design=design({"control": 0.5, "treatment": 0.5}),
        ),
        "does_not_sum_to_one": analyze(
            table(BASE),
            metrics=[REVENUE],
            plan=plan,
            design=design({"control": 0.5, "treatment": 0.6}),
        ),
        "weights_not_shares": analyze(
            table(BASE), metrics=[REVENUE], plan=plan, design=design({"control": 1, "treatment": 1})
        ),
        "three_arms": analyze(
            table(population(arms=THREE_ARMS)),
            metrics=[REVENUE],
            plan=plan,
            design=design({"control": 0.5, "a": 0.25, "b": 0.25}),
        ),
        "declared_arm_unobserved": analyze(
            table(BASE),
            metrics=[REVENUE],
            plan=plan,
            design=design({"control": 0.4, "treatment": 0.3, "b": 0.3}),
        ),
        "observed_arm_undeclared": analyze(
            table(BASE), metrics=[REVENUE], plan=plan, design=design({"control": 0.5, "other": 0.5})
        ),
    }


@call("design.group_labels", "Integer, Boolean and mixed-case labels; control given in each form")
def _() -> Any:
    integers = table(with_column(BASE, "arm", lambda _, row: int(row["arm"] == "treatment")))
    booleans = table(with_column(BASE, "arm", lambda _, row: row["arm"] == "treatment"))
    cased = table(with_column(BASE, "arm", lambda _, row: row["arm"].title()))
    return {
        "integer_control_int": analyze(integers, metrics=[REVENUE], control=0),
        "integer_control_str": analyze(integers, metrics=[REVENUE], control="0"),
        "boolean_control_bool": analyze(booleans, metrics=[REVENUE], control=False),
        "boolean_control_title": analyze(booleans, metrics=[REVENUE], control="False"),
        "boolean_control_lower": analyze(booleans, metrics=[REVENUE], control="false"),
        "case_must_match": analyze(cased, metrics=[REVENUE], control="control"),
        "case_matches": analyze(cased, metrics=[REVENUE], control="Control"),
        "nan_label": analyze(
            table(
                with_column(
                    BASE, "arm", lambda _, row: "nan" if row["arm"] == "treatment" else "control"
                )
            ),
            metrics=[REVENUE],
        ),
    }


# --------------------------------------------------------------------------------------
# MetricSpec options
# --------------------------------------------------------------------------------------


@call("metric.preferred_direction", "preferred_direction: increase, decrease, neutral and unset")
def _() -> Any:
    frame = table(BASE)
    return {
        str(direction): analyze(
            frame,
            metrics=[
                MetricSpec(name="revenue", preferred_direction=direction),
                MetricSpec(
                    name="aov",
                    type="ratio",
                    numerator="revenue",
                    denominator="orders",
                    preferred_direction=direction,
                ),
                MetricSpec(name="converted", type="conversion", preferred_direction=direction),
            ],
            plan=AnalysisPlan(primary=KIND_NAMES),
        )
        for direction in ("increase", "decrease", "neutral", None)
    }


@call("metric.decision_method", "decision_method on the metric: a named unadjusted method")
def _() -> Any:
    frame = table(BASE)
    return {
        "named": attempt(
            lambda: analyze(
                frame,
                metrics=[MetricSpec(name="revenue", decision_method=Method.unadjusted(name="raw"))],
            )
        ),
        "default_name": attempt(
            lambda: analyze(
                frame, metrics=[MetricSpec(name="revenue", decision_method=Method.unadjusted())]
            )
        ),
        "with_sensitivity": attempt(
            lambda: analyze(
                frame,
                metrics=[
                    MetricSpec(
                        name="revenue",
                        decision_method=Method.unadjusted(),
                        sensitivity_methods=(Method.unadjusted(name="again"),),
                    )
                ],
                plan=AnalysisPlan(primary="revenue"),
            )
        ),
        "sensitivity_only": attempt(
            lambda: analyze(
                frame,
                metrics=[
                    MetricSpec(
                        name="revenue", sensitivity_methods=(Method.unadjusted(name="again"),)
                    )
                ],
            )
        ),
        "duplicate_names": attempt(
            lambda: MetricSpec(
                name="revenue",
                decision_method=Method.unadjusted(),
                sensitivity_methods=(Method.unadjusted(),),
            )
        ),
        "method_fields": Method.unadjusted(),
    }


@call(
    "metric.conversion_inference", "conversion_inference auto and finite_sample, sparse and dense"
)
def _() -> Any:
    def spec(name: str, mode: str, kind: str = "conversion") -> Any:
        return MetricSpec(
            name=name, type=kind, decision_method=Method.unadjusted(conversion_inference=mode)
        )

    sparse, dense = table(BASE), dense_conversions()
    return {
        "sparse_auto": analyze(sparse, metrics=[spec("converted", "auto")]),
        "sparse_finite_sample": analyze(sparse, metrics=[spec("converted", "finite_sample")]),
        "dense_auto": analyze(dense, metrics=[spec("purchased", "auto")]),
        "dense_finite_sample": analyze(dense, metrics=[spec("purchased", "finite_sample")]),
        "finite_sample_on_mean": attempt(lambda: spec("revenue", "finite_sample", "mean")),
        "unknown_mode": attempt(lambda: Method.unadjusted(conversion_inference="exact")),
    }


# --------------------------------------------------------------------------------------
# run() options and views
# --------------------------------------------------------------------------------------


def _run_with(**options: Any) -> Any:
    experiment, reader = bind(table(BASE), metrics=KINDS, plan=AnalysisPlan(primary="revenue"))
    return read(experiment, reader, run_options=options)


@call("run.metrics_selection", "run(metrics=): a subset, all, none, an unknown name, a bare string")
def _() -> Any:
    return {
        "subset": _run_with(metrics=["aov"]),
        "two_reordered": _run_with(metrics=["converted", "revenue"]),
        "empty": _run_with(metrics=[]),
        "unknown": _run_with(metrics=["nope"]),
        "bare_string": _run_with(metrics="revenue"),
        "duplicate": _run_with(metrics=["revenue", "revenue"]),
    }


@call("run.methods", "run(decision_method=, sensitivity_methods=): named unadjusted methods")
def _() -> Any:
    return {
        "decision_named": _run_with(decision_method=Method.unadjusted(name="raw")),
        "sensitivity": _run_with(sensitivity_methods=[Method.unadjusted(name="again")]),
        "sensitivity_same_name": _run_with(sensitivity_methods=[Method.unadjusted()]),
        "finite_sample_for_all": _run_with(
            decision_method=Method.unadjusted(conversion_inference="finite_sample")
        ),
        "finite_sample_for_conversion": _run_with(
            metrics=["converted"],
            decision_method=Method.unadjusted(conversion_inference="finite_sample"),
        ),
    }


@call("run.estimands_scale_population", "run(estimands=, value_scale=, population=, exploratory=)")
def _() -> Any:
    return {
        "estimands_itt": _run_with(estimands=["itt"]),
        "estimands_late": _run_with(estimands=["late"]),
        "estimands_unknown": _run_with(estimands=["ate"]),
        "value_scale_absolute": _run_with(value_scale={"revenue": "absolute"}),
        "value_scale_relative": _run_with(value_scale={"revenue": "relative"}),
        "value_scale_unknown_metric": _run_with(value_scale={"nope": "relative"}),
        "population_assigned": _run_with(population="assigned"),
        "population_triggered": _run_with(population="triggered"),
        "exploratory_metrics": _run_with(exploratory_metrics=["aov"]),
    }


@call("run.coherence_and_run_id", "run(coherence=) captured, live and invalid; a declared run_id")
def _() -> Any:
    def named(experiment: Any, reader: Any, result: Any) -> Any:
        return {"printed": str(result).splitlines(), "run": result.run}

    experiment, reader = bind(table(BASE), metrics=KINDS, plan=AnalysisPlan(primary="revenue"))
    return {
        "captured": _run_with(coherence="captured"),
        "live": _run_with(coherence="live"),
        "invalid": _run_with(coherence="pinned"),
        "run_id": read(experiment, reader, run_options={"run_id": "run-fixed-0001"}, then=named),
    }


@call("run.views", "run(views=): the builder's overall view, a triggered one, none, a duplicate")
def _() -> Any:
    experiment, reader = bind(table(BASE), metrics=KINDS, plan=AnalysisPlan(primary="revenue"))
    overall = View.overall()
    triggered = View.overall(population="triggered")

    def declare(*views: Any) -> Any:
        return read(
            experiment.with_views(*views), reader, run_options={"views": views}, view=views[0]
        )

    return {
        "declared_views": experiment.views,
        "overall_hash": overall.hash(),
        "overall": _run_with(views=(overall,)),
        "assigned_explicit": _run_with(views=(View.overall(population="assigned"),)),
        "undeclared_triggered": _run_with(views=(triggered,)),
        "duplicate": _run_with(views=(overall, overall)),
        "empty": _run_with(views=()),
        "redeclare_overall": attempt(lambda: experiment.with_views(overall)),
        "declared_triggered": attempt(lambda: declare(triggered)),
        "bad_population": attempt(lambda: View.overall(population="everyone")),
    }


@call("run.reader_misuse", "A reader of another experiment, a closed reader, and a non-reader")
def _() -> Any:
    experiment, reader = bind(table(BASE), metrics=[REVENUE])
    other, other_reader = bind(table(BASE), metrics=[CONVERTED], experiment_id="other")
    with other_reader:
        mismatched = attempt(lambda: run(experiment, other_reader))
        twice = attempt(lambda: [run(other, other_reader).effects for _ in range(2)])
    with reader:
        first = attempt(lambda: run(experiment, reader).effects)
    return {
        "mismatched": mismatched,
        "twice_while_open": twice,
        "first": first,
        "after_close": attempt(lambda: run(experiment, reader).effects),
        "frame_as_reader": attempt(lambda: run(experiment, table(BASE))),
        "none_as_reader": attempt(lambda: run(experiment, None)),
        "swapped_arguments": attempt(lambda: run(reader, experiment)),
    }


# --------------------------------------------------------------------------------------
# Results with a number missing
# --------------------------------------------------------------------------------------

VALUE = MetricSpec(name="value", preferred_direction="increase")
RATE = MetricSpec(
    name="rate", type="ratio", numerator="top", denominator="bottom", preferred_direction="increase"
)


def arms_of(control: Sequence[Any], treatment: Sequence[Any], name: str = "value") -> pl.DataFrame:
    """A frame with the given outcome values in each arm."""
    values = [("control", v) for v in control] + [("treatment", v) for v in treatment]
    return table(
        [{"unit": f"u{i:05d}", "arm": arm, name: value} for i, (arm, value) in enumerate(values)]
    )


def pairs_of(
    control: Sequence[tuple[Any, Any]], treatment: Sequence[tuple[Any, Any]]
) -> pl.DataFrame:
    """A frame with (numerator, denominator) pairs in each arm, as ``top`` and ``bottom``."""
    values = [("control", v) for v in control] + [("treatment", v) for v in treatment]
    return table(
        [
            {"unit": f"u{i:05d}", "arm": arm, "top": top, "bottom": bottom}
            for i, (arm, (top, bottom)) in enumerate(values)
        ]
    )


def spread(center: float, half_width: float, count: int = 20) -> list[float]:
    """``count`` values alternating ``center - half_width`` and ``center + half_width``."""
    return [center + (half_width if index % 2 else -half_width) for index in range(count)]


def _value(control: Sequence[Any], treatment: Sequence[Any], **binding: Any) -> Any:
    options = {"metrics": [VALUE], "plan": AnalysisPlan(primary="value"), **binding}
    return analyze(arms_of(control, treatment), **options)


@call("unavailable.nonpositive_mean", "No relative lift: an arm mean that is zero or negative")
def _() -> Any:
    wave = [float(index % 5) for index in range(40)]
    return {
        "control_negative": _value([v - 3.0 for v in wave], [v - 1.0 for v in wave]),
        "control_zero": _value([v - 2.0 for v in wave], [v + 1.0 for v in wave]),
        "treatment_negative": _value([v + 1.0 for v in wave], [v - 3.0 for v in wave]),
        "both_negative": _value([v - 9.0 for v in wave], [v - 8.0 for v in wave]),
        "control_all_zero": _value([0.0] * 40, [v + 1.0 for v in wave]),
    }


@call("unavailable.zero_variance", "A constant arm: one arm, both arms, equal constants")
def _() -> Any:
    wave = [1.0 + index % 3 for index in range(40)]
    return {
        "control_constant": _value([5.0] * 40, wave),
        "treatment_constant": _value(wave, [5.0] * 40),
        "both_constant": _value([5.0] * 40, [6.0] * 40),
        "both_equal": _value([5.0] * 40, [5.0] * 40),
        "both_zero": _value([0.0] * 40, [0.0] * 40),
        "constant_and_negative": _value([-5.0] * 40, wave),
    }


@call("unavailable.delta_method", "Combined log standard error below, near and above 0.5")
def _() -> Any:
    def arms(share: float) -> Any:
        return _value(spread(10.0, 3.0, 2), spread(12.0, 12.0 * share, 2))

    return {
        "below_0.491": arms(0.39),
        "near_0.5": arms(0.4),
        "above_0.508": arms(0.41),
        "mean_near_zero": _value([index % 7 - 2.8 for index in range(40)], spread(2.0, 1.0, 40)),
    }


@call("unavailable.few_units", "Arms of one and two units, and an arm with no units at all")
def _() -> Any:
    wave = [1.0 + index % 3 for index in range(20)]
    return {
        "control_one_unit": _value([2.0], wave),
        "treatment_one_unit": _value(wave, [2.0]),
        "both_one_unit": _value([2.0], [3.0]),
        "two_units_each": _value([1.0, 2.0], [2.0, 4.0]),
        "no_treatment_arm": _value(wave, []),
        "no_control_arm": _value([], wave),
        "no_rows": _value([], []),
        "three_arms_one_small": analyze(
            table(
                [
                    row
                    for index, row in enumerate(population(arms=THREE_ARMS))
                    if row["arm"] != "b" or index < 3
                ]
            ),
            metrics=KINDS,
        ),
    }


@call("unavailable.ratio", "Ratio rows that fail: denominators at or below zero, noisy, constant")
def _() -> Any:
    wave = [(2.0 + index % 4, 1.0 + index % 3) for index in range(40)]

    def rate(control: Sequence[tuple[Any, Any]], treatment: Sequence[tuple[Any, Any]]) -> Any:
        return analyze(
            pairs_of(control, treatment), metrics=[RATE], plan=AnalysisPlan(primary="rate")
        )

    return {
        "control_denominator_zero": rate([(top, 0.0) for top, _ in wave], wave),
        "treatment_denominator_negative": rate(wave, [(top, -bottom) for top, bottom in wave]),
        "denominator_mean_near_zero": rate(
            [(top, index % 9 - 3.8) for index, (top, _) in enumerate(wave)], wave
        ),
        "constant_ratio_both_arms": rate(
            [(2.0 * b, b) for _, b in wave], [(3.0 * b, b) for _, b in wave]
        ),
        "constant_ratio_one_arm": rate([(2.0 * b, b) for _, b in wave], wave),
        "numerator_negative": rate([(-top, bottom) for top, bottom in wave], wave),
        "numerator_zero": rate([(0.0, bottom) for _, bottom in wave], wave),
        "constant_denominator": rate(
            [(top, 2.0) for top, _ in wave], [(top + 1.0, 2.0) for top, _ in wave]
        ),
        "constant_numerator": rate(
            [(4.0, bottom) for _, bottom in wave], [(5.0, bottom) for _, bottom in wave]
        ),
        "one_unit_arm": rate(wave[:1], wave),
    }


@call("unavailable.with_plans", "Rows without a relative lift under one-sided tests and margins")
def _() -> Any:
    wave = [float(index % 5) for index in range(40)]
    frame = arms_of([v - 3.0 for v in wave], [v - 1.0 for v in wave]).with_columns(
        other=pl.Series([10.0 + index % 4 + (index >= 40) for index in range(80)])
    )
    other = MetricSpec(name="other", preferred_direction="increase")

    def guarded(**margin: float) -> Any:
        return analyze(
            frame,
            metrics=[VALUE, other],
            plan=AnalysisPlan(
                primary="other", guardrails=(ExperimentMetric(metric="value", **margin),)
            ),
        )

    return {
        "greater": analyze(
            frame, metrics=[VALUE], plan=AnalysisPlan(primary="value", alternative="greater")
        ),
        "less_neutral": analyze(
            frame,
            metrics=[MetricSpec(name="value")],
            plan=AnalysisPlan(primary="value", alternative="less"),
        ),
        "alpha_0.2": analyze(frame, metrics=[VALUE], plan=AnalysisPlan(primary="value", alpha=0.2)),
        "two_primaries": analyze(
            frame, metrics=[VALUE, other], plan=AnalysisPlan(primary=("value", "other"))
        ),
        "secondary": analyze(
            frame,
            metrics=[VALUE, other],
            plan=AnalysisPlan(primary="other", secondaries=("value",)),
        ),
        "guardrail_absolute_margin": guarded(margin_abs=0.5),
        "guardrail_relative_margin": guarded(margin=0.1),
    }


# --------------------------------------------------------------------------------------
# Advisories and reliability warnings
# --------------------------------------------------------------------------------------


@call("advisory.ratio_denominator_precision", "Denominator relative SE below, at and above 0.15")
def _() -> Any:
    def rate(half_width: float) -> Any:
        control = [
            (6.0 + index % 3, bottom) for index, bottom in enumerate(spread(4.0, half_width, 26))
        ]
        treatment = [
            (7.0 + index % 3, bottom) for index, bottom in enumerate(spread(4.0, half_width, 26))
        ]
        return analyze(
            pairs_of(control, treatment), metrics=[RATE], plan=AnalysisPlan(primary="rate")
        )

    return {"below_0.14": rate(2.8), "at_0.15": rate(3.0), "above_0.16": rate(3.2)}


@call("advisory.ratio_denominator_precision_one_arm", "One arm's denominator imprecise; 3 arms")
def _() -> Any:
    def arm(shift: float, half_width: float) -> list[tuple[float, float]]:
        return [
            (6.0 + shift + index % 3, bottom)
            for index, bottom in enumerate(spread(4.0, half_width, 26))
        ]

    rows = (
        [("control", pair) for pair in arm(0.0, 1.0)]
        + [("a", pair) for pair in arm(1.0, 3.2)]
        + [("b", pair) for pair in arm(2.0, 1.0)]
    )
    frame = table(
        [
            {"unit": f"u{i:05d}", "arm": label, "top": top, "bottom": bottom}
            for i, (label, (top, bottom)) in enumerate(rows)
        ]
    )
    return analyze(frame, metrics=[RATE], plan=AnalysisPlan(primary="rate"))


@call("advisory.ratio_denominator_skew", "Denominator skew over root n below and above 0.30")
def _() -> Any:
    def rate(high: int, **binding: Any) -> Any:
        def arm(shift: float) -> list[tuple[float, float]]:
            return [(20.0 + shift + index % 5, 9.0 if index < high else 1.0) for index in range(60)]

        return analyze(
            pairs_of(arm(0.0), arm(2.0)),
            metrics=[RATE],
            plan=AnalysisPlan(primary="rate"),
            **binding,
        )

    return {"below_8_of_60": rate(8), "above_7_of_60": rate(7), "far_above_2_of_60": rate(2)}


@call("advisory.missing_differs_by_arm", "Skipped values far more often missing in one arm")
def _() -> Any:
    def frame(every: int) -> pl.DataFrame:
        return table(
            with_column(
                BASE,
                "revenue",
                lambda index, row: (
                    None if row["arm"] == "treatment" and index % every == 1 else row["revenue"]
                ),
            )
        )

    skip = MetricSpec(name="revenue", missing="skip")
    return {
        "half_of_treatment": analyze(frame(4), metrics=[skip]),
        "a_few_in_treatment": analyze(frame(40), metrics=[skip]),
        "zero_policy": analyze(frame(4), metrics=[MetricSpec(name="revenue", missing="zero")]),
        "clustered": analyze(frame(4), metrics=[skip], cluster="store"),
    }


@call(
    "advisory.multiple_warnings", "Several advisories in one run: which are emitted and how often"
)
def _() -> Any:
    rows = with_column(BASE, "bottom", lambda index, _: 9.0 if index % 30 < 2 else 1.0)
    rows = with_column(rows, "flat", lambda _, row: 5.0 if row["arm"] == "control" else 6.0)
    return analyze(
        table(rows),
        metrics=[
            MetricSpec(name="skewed", type="ratio", numerator="revenue", denominator="bottom"),
            MetricSpec(name="flat"),
            REVENUE,
        ],
        cluster="store",
    )


# --------------------------------------------------------------------------------------
# Clustered units
# --------------------------------------------------------------------------------------


def clustered(stores: int = 24, per_store: int = 5, **options: Any) -> list[dict[str, Any]]:
    """A population whose every store holds ``per_store`` units of one arm."""
    return population(stores * per_store, stores=stores, **options)


@call("cluster.all_kinds", "Units clustered by store: mean, ratio and conversion; cells")
def _() -> Any:
    return analyze(table(clustered()), metrics=KINDS, cluster="store", reading={"cells": True})


@call(
    "cluster.total_clusters_floor", "38 clusters in total against 40: the small-clusters advisory"
)
def _() -> Any:
    return {
        "38_clusters": analyze(table(clustered(19)), metrics=KINDS, cluster="store"),
        "40_clusters": analyze(table(clustered(20)), metrics=KINDS, cluster="store"),
        "42_clusters": analyze(table(clustered(21)), metrics=KINDS, cluster="store"),
    }


@call("cluster.plans", "Clustered rows under one-sided tests, a split level and three arms")
def _() -> Any:
    frame = table(clustered())
    return {
        "greater": analyze(
            frame,
            metrics=KINDS,
            cluster="store",
            plan=AnalysisPlan(primary=KIND_NAMES, alternative="greater"),
        ),
        "less_alpha_0.1": analyze(
            frame,
            metrics=[MetricSpec(name="revenue")],
            cluster="store",
            plan=AnalysisPlan(primary="revenue", alternative="less", alpha=0.1),
        ),
        "three_arms": analyze(
            table(clustered(arms=THREE_ARMS)),
            metrics=KINDS,
            cluster="store",
            plan=AnalysisPlan(primary="aov"),
        ),
        "declared_allocation": analyze(
            frame,
            metrics=KINDS,
            cluster="store",
            design=INDEPENDENT,
            plan=AnalysisPlan(primary="revenue"),
        ),
    }


@call("cluster.shapes", "Unequal cluster sizes, single-unit clusters, one cluster per arm")
def _() -> Any:
    rows = clustered()
    unequal = [row for index, row in enumerate(rows) if (index // 2) % 24 % 3 or index < 96]
    return {
        "unequal_sizes": analyze(table(unequal), metrics=KINDS, cluster="store"),
        "cluster_is_unit": analyze(table(rows), metrics=KINDS, cluster="unit"),
        "two_clusters_per_arm": analyze(table(clustered(2, 30)), metrics=KINDS, cluster="store"),
        "one_cluster_per_arm": analyze(table(clustered(1, 30)), metrics=KINDS, cluster="store"),
        "one_cluster_in_control": analyze(
            table(
                with_column(
                    rows, "store", lambda _, row: "c00" if row["arm"] == "control" else row["store"]
                )
            ),
            metrics=KINDS,
            cluster="store",
        ),
        "integer_cluster_ids": analyze(
            table(
                with_column(
                    rows,
                    "store",
                    lambda index, row: (index // 2) % 24 * 2 + (row["arm"] == "treatment"),
                )
            ),
            metrics=KINDS,
            cluster="store",
        ),
    }


@call("cluster.unavailable", "Clustered rows with a number missing: constants, signs, zeros")
def _() -> Any:
    rows = clustered()

    def one(name: str, value: Callable[[int, Mapping[str, Any]], Any], spec: Any = None) -> Any:
        metric = spec if spec is not None else MetricSpec(name=name)
        return analyze(table(with_column(rows, name, value)), metrics=[metric], cluster="store")

    top = MetricSpec(name="rate", type="ratio", numerator="top", denominator="orders")
    return {
        "constant_within_arms": one(
            "flat", lambda _, row: 10.0 if row["arm"] == "control" else 11.0
        ),
        "constant_within_clusters": one(
            "level", lambda index, row: float((index // 2) % 24 % 5 + (row["arm"] == "treatment"))
        ),
        "control_constant": one(
            "flat", lambda index, row: 10.0 if row["arm"] == "control" else 8.0 + index % 5
        ),
        "control_mean_negative": one(
            "signed", lambda index, row: (index % 5) - (4.0 if row["arm"] == "control" else 0.0)
        ),
        "control_mean_zero": one(
            "zeroed", lambda index, row: 0.0 if row["arm"] == "control" else 1.0 + index % 5
        ),
        "ratio_control_numerator_negative": one(
            "top", lambda index, row: (index % 5) - (4.0 if row["arm"] == "control" else -1.0), top
        ),
        "ratio_control_numerator_zero": one(
            "top", lambda index, row: 0.0 if row["arm"] == "control" else 1.0 + index % 5, top
        ),
        "ratio_denominator_zero": one(
            "bottom",
            lambda _, row: 0 if row["arm"] == "control" else row["orders"],
            MetricSpec(name="rate", type="ratio", numerator="revenue", denominator="bottom"),
        ),
        "conversion_all_zero_control": one(
            "flag",
            lambda index, row: 0 if row["arm"] == "control" else int(index % 4 == 1),
            MetricSpec(name="flag", type="conversion"),
        ),
    }


@call("cluster.refusals", "Clusters that span arms, missing cluster ids, a missing column")
def _() -> Any:
    rows = clustered()
    return {
        "spans_arms": analyze(
            table(with_column(rows, "store", lambda index, _: f"s{(index // 10) % 24:02d}")),
            metrics=KINDS,
            cluster="store",
        ),
        "null_cluster": analyze(
            table(
                with_column(rows, "store", lambda index, row: None if index == 5 else row["store"])
            ),
            metrics=KINDS,
            cluster="store",
        ),
        "missing_column": analyze(table(rows), metrics=KINDS, cluster="warehouse"),
        "cluster_is_group": analyze(table(rows), metrics=KINDS, cluster="arm"),
        "cluster_is_metric": analyze(table(rows), metrics=KINDS, cluster="revenue"),
    }


@call(
    "cluster.intervention_grain", "intervention_grain unit and cluster, with and without cluster="
)
def _() -> Any:
    frame = table(clustered())
    return {
        "cluster_grain": analyze(
            frame, metrics=[REVENUE], cluster="store", intervention_grain="cluster"
        ),
        "unit_grain": analyze(frame, metrics=[REVENUE], cluster="store", intervention_grain="unit"),
        "cluster_grain_without_cluster": analyze(
            frame, metrics=[REVENUE], intervention_grain="cluster"
        ),
        "unknown_grain": analyze(
            frame, metrics=[REVENUE], cluster="store", intervention_grain="store"
        ),
    }


# --------------------------------------------------------------------------------------
# Missing data
# --------------------------------------------------------------------------------------


def holes(every: int, column: str = "revenue", *, value: Any = None) -> list[dict[str, Any]]:
    """The base population with ``value`` in ``column`` for every ``every``-th unit."""
    return with_column(
        BASE, column, lambda index, row: value if index % every == 3 else row[column]
    )


@call("missing.metric_policies", "A null outcome under missing=error, zero and skip; every kind")
def _() -> Any:
    def kinds(policy: str) -> list[Any]:
        return [
            MetricSpec(name="revenue", missing=policy),
            MetricSpec(
                name="aov", type="ratio", numerator="revenue", denominator="orders", missing=policy
            ),
            MetricSpec(name="converted", type="conversion", missing=policy),
        ]

    rows = holes(5, "converted")
    rows = with_column(
        rows, "revenue", lambda index, row: None if index % 7 == 2 else row["revenue"]
    )
    frame = table(rows)
    return {policy: analyze(frame, metrics=kinds(policy)) for policy in ("error", "zero", "skip")}


@call("missing.policy_refused", "missing=impute and the retired missing=drop on an outcome")
def _() -> Any:
    return {
        "impute": attempt(lambda: MetricSpec(name="revenue", missing="impute")),
        "drop": attempt(lambda: MetricSpec(name="revenue", missing="drop")),
        "unknown": attempt(lambda: MetricSpec(name="revenue", missing="ignore")),
    }


@call("missing.ratio_parts", "A null in the numerator only, the denominator only, and both")
def _() -> Any:
    def one(policy: str, rows: list[dict[str, Any]]) -> Any:
        spec = MetricSpec(
            name="aov", type="ratio", numerator="revenue", denominator="orders", missing=policy
        )
        return analyze(table(rows), metrics=[spec, MetricSpec(name="visits")])

    numerator, denominator = holes(5, "revenue"), holes(5, "orders")
    both = with_column(
        numerator, "orders", lambda index, row: None if index % 5 == 3 else row["orders"]
    )
    return {
        f"{policy}.{name}": one(policy, rows)
        for policy in ("error", "zero", "skip")
        for name, rows in (("numerator", numerator), ("denominator", denominator), ("both", both))
    }


@call("missing.nan_and_infinity", "NaN and infinite outcomes under each policy")
def _() -> Any:
    def one(value: float, policy: str) -> Any:
        return analyze(
            table(holes(9, value=value)), metrics=[MetricSpec(name="revenue", missing=policy)]
        )

    return {
        f"{name}.{policy}": one(value, policy)
        for name, value in (("nan", math.nan), ("inf", math.inf), ("minus_inf", -math.inf))
        for policy in ("error", "zero", "skip")
    }


@call("missing.whole_arm", "Skip leaves an arm with no value, one value, or no value at all")
def _() -> Any:
    def blank(keep: int) -> pl.DataFrame:
        seen = {"n": 0}

        def value(_: int, row: Mapping[str, Any]) -> Any:
            if row["arm"] != "treatment":
                return row["revenue"]
            seen["n"] += 1
            return row["revenue"] if seen["n"] <= keep else None

        return table(with_column(BASE, "revenue", value), revenue=pl.Float64)

    skip = [MetricSpec(name="revenue", missing="skip"), MetricSpec(name="visits")]
    plan = AnalysisPlan(primary="visits", secondaries=("revenue",))
    return {
        "treatment_all_missing": analyze(blank(0), metrics=skip),
        "treatment_one_value": analyze(blank(1), metrics=skip),
        "treatment_two_values": analyze(blank(2), metrics=skip),
        "all_missing_as_secondary": analyze(blank(0), metrics=skip, plan=plan),
        "all_missing_as_primary": analyze(
            blank(0), metrics=skip, plan=AnalysisPlan(primary="revenue", secondaries=("visits",))
        ),
        "every_value_missing": analyze(
            table(with_column(BASE, "revenue", lambda *_: None), revenue=pl.Float64), metrics=skip
        ),
    }


@call("missing.group_labels", "Null group labels: refused, excluded, and counted apart")
def _() -> Any:
    from increment.workflows import unit_counts

    frame = table(
        with_column(BASE, "arm", lambda index, row: None if index % 7 == 3 else row["arm"])
    )

    def counts(experiment: Any, reader: Any, result: Any) -> Any:
        return attempt(lambda: unit_counts(experiment, reader))

    return {
        "error": analyze(frame, metrics=KINDS),
        "exclude": analyze(frame, metrics=KINDS, on_unassigned="exclude", reading={"then": counts}),
        "exclude_with_allocation": analyze(
            frame,
            metrics=KINDS,
            design=INDEPENDENT,
            on_unassigned="exclude",
            reading={"then": counts},
        ),
        "exclude_nothing_missing": analyze(
            table(BASE), metrics=KINDS, on_unassigned="exclude", reading={"then": counts}
        ),
        "unknown_policy": analyze(frame, metrics=KINDS, on_unassigned="drop"),
        "empty_string_label": analyze(
            table(
                with_column(BASE, "arm", lambda index, row: "" if index % 7 == 3 else row["arm"])
            ),
            metrics=KINDS,
        ),
    }


@call("missing.identities", "Null and duplicate unit identities")
def _() -> Any:
    def units_as(value: Callable[[int, Mapping[str, Any]], Any]) -> Any:
        return analyze(table(with_column(BASE, "unit", value)), metrics=[REVENUE])

    return {
        "null_unit": units_as(lambda index, row: None if index == 3 else row["unit"]),
        "duplicate_same_arm": units_as(lambda index, row: "u00000" if index == 2 else row["unit"]),
        "duplicate_other_arm": units_as(lambda index, row: "u00000" if index == 3 else row["unit"]),
        "integer_units": units_as(lambda index, _: index),
        "integer_and_string_collide": units_in_order(
            analyze(
                table(
                    with_column(BASE, "unit", lambda index, _: index // 2 if index < 4 else index)
                ),
                metrics=[REVENUE],
            )
        ),
        "float_units": units_as(lambda index, _: index + 0.5),
    }


# --------------------------------------------------------------------------------------
# Numeric edges
# --------------------------------------------------------------------------------------


def _shifted(fill: Callable[[int, Mapping[str, Any]], Any], **schema: Any) -> Any:
    """The base population with a ``value`` column, read as a mean and as a ratio's numerator."""
    frame = table(with_column(BASE, "value", fill), **schema)
    per_visit = MetricSpec(name="rate", type="ratio", numerator="value", denominator="visits")
    return {
        "mean": analyze(frame, metrics=[VALUE]),
        "ratio": analyze(frame, metrics=[per_visit]),
    }


@call("numeric.large_integers", "Neighbouring integers above 2**53 as outcomes")
def _() -> Any:
    big = 2**53
    return {
        "int64_neighbours": _shifted(
            lambda index, row: big + index % 2 + 2 * (row["arm"] == "treatment"), value=pl.Int64
        ),
        "int64_spread": _shifted(
            lambda index, row: big + 1 + 2 * (index % 5) + 4 * (row["arm"] == "treatment"),
            value=pl.Int64,
        ),
        "uint64_top": _shifted(
            lambda index, row: 2**64 - 1 - index % 3 - 8 * (row["arm"] == "control"),
            value=pl.UInt64,
        ),
        "float_at_2_53": _shifted(
            lambda index, row: float(big) + 2.0 * (index % 3) + 4.0 * (row["arm"] == "treatment")
        ),
    }


@call("numeric.large_offsets", "The same differences at offsets of 1e6, 1e9, 1e12 and 1e15")
def _() -> Any:
    return {
        f"offset_1e{power}": _shifted(lambda _, row, power=power: 10.0**power + row["revenue"])
        for power in (0, 6, 9, 12, 15)
    } | {"negative_offset_1e9": _shifted(lambda _, row: row["revenue"] - 1e9)}


@call("numeric.scales", "Outcomes near overflow and underflow, and of mixed magnitude")
def _() -> Any:
    return {
        f"scale_1e{power}": _shifted(
            lambda _, row, power=power: (1.0 + row["revenue"]) * 10.0**power
        )
        for power in (-300, -160, -150, 100, 150, 160, 300, 306)
    } | {
        "max_float": _shifted(lambda *_: sys.float_info.max),
        "one_huge_value": _shifted(lambda index, row: 1e200 if index == 0 else row["revenue"]),
        "subnormal": _shifted(lambda index, _: 5e-324 * (1 + index % 3)),
    }


@call("numeric.small_effects", "A tiny effect at a large level: lifts near 1e-9 and 1e-15")
def _() -> Any:
    return {
        f"effect_1e-{power}": _shifted(
            lambda index, row, power=power: (
                1000.0 + (index // 2) % 4 + 10.0**-power * (row["arm"] == "treatment")
            )
        )
        for power in (3, 9, 12, 15)
    }


@call(
    "numeric.log_ratio_branches", "Lifts on each side of one half, up and down; halving, doubling"
)
def _() -> Any:
    wave = [8.0 + index % 5 for index in range(40)]
    return {
        f"times_{factor}": _value(wave, [factor * v for v in wave])
        for factor in (0.25, 0.49, 0.5, 0.51, 1.0, 1.49, 1.5, 1.51, 2.0, 4.0, 1000.0, 0.001)
    } | {
        f"ratio_times_{factor}": analyze(
            pairs_of(
                [(v, 2.0 + i % 3) for i, v in enumerate(wave)],
                [(factor * v, 2.0 + i % 3) for i, v in enumerate(wave)],
            ),
            metrics=[RATE],
        )
        for factor in (0.25, 0.49, 0.51, 1.0, 1.49, 1.51, 4.0)
    }


@call("numeric.decimals_and_dtypes", "Decimal, narrow integer, float32 and Boolean outcome columns")
def _() -> Any:
    def typed(
        dtype: Any, fill: Callable[[Mapping[str, Any]], Any] = lambda row: row["orders"]
    ) -> Any:
        return _shifted(lambda _, row: fill(row), value=dtype)

    return {
        "decimal": attempt(
            lambda: typed(pl.Decimal(38, 2), lambda row: Decimal(str(row["revenue"])))
        ),
        "decimal_as_float": typed(pl.Float64, lambda row: float(Decimal(str(row["revenue"])))),
        "int8": typed(pl.Int8),
        "int16": typed(pl.Int16),
        "uint8": typed(pl.UInt8),
        "int64": typed(pl.Int64),
        "float32": typed(pl.Float32, lambda row: row["revenue"]),
        "float32_inexact": typed(pl.Float32, lambda row: row["revenue"] + 0.1),
        "boolean_as_mean": attempt(lambda: typed(pl.Boolean, lambda row: bool(row["converted"]))),
        "strings": attempt(lambda: typed(pl.String, lambda row: str(row["revenue"]))),
        "dates": attempt(lambda: typed(pl.Date, lambda row: dt.date(2025, 1, 1 + row["orders"]))),
        "pandas_object_decimal": analyze(
            pd.DataFrame(with_column(BASE, "value", lambda _, row: Decimal(str(row["revenue"])))),
            metrics=[VALUE],
        ),
        "pyarrow_decimal": analyze(
            pa.Table.from_pylist(
                with_column(BASE, "value", lambda _, row: Decimal(str(row["revenue"])))
            ),
            metrics=[VALUE],
        ),
    }


@call("numeric.row_order", "The same rows in another order, and arms listed in another order")
def _() -> Any:
    rows = with_column(BASE, "value", lambda _, row: row["revenue"] + 0.1 * row["visits"])
    metrics = [VALUE, AOV, CONVERTED, REVENUE]
    return {
        "as_built": analyze(table(rows), metrics=metrics, reading={"cells": True}),
        "reversed": analyze(table(rows[::-1]), metrics=metrics, reading={"cells": True}),
        "sorted_by_value": analyze(
            table(sorted(rows, key=lambda row: (row["value"], row["unit"]))),
            metrics=metrics,
            reading={"cells": True},
        ),
        "treatment_first": analyze(
            table(sorted(rows, key=lambda row: row["arm"] != "treatment")),
            metrics=metrics,
            reading={"cells": True},
        ),
        "columns_reordered": analyze(
            table(rows).select(sorted(rows[0], reverse=True)),
            metrics=metrics,
            reading={"cells": True},
        ),
        "metrics_reordered": analyze(table(rows), metrics=metrics[::-1], reading={"cells": True}),
    }


@call("numeric.conversion_dense_threshold", "Counts one below, at and one above the dense floor")
def _() -> Any:
    def counted(successes: int, total: int = 4400) -> pl.DataFrame:
        flags = [1] * successes + [0] * (total - successes)
        other = [1] * 2200 + [0] * (total - 2200)
        return arms_of(flags, other, "purchased")

    plan = AnalysisPlan(primary="purchased")
    return (
        {
            f"control_successes_{successes}": analyze(
                counted(successes), metrics=[PURCHASED], plan=plan
            )
            for successes in (2139, 2140, 2141)
        }
        | {
            f"control_failures_{failures}": analyze(
                counted(4400 - failures), metrics=[PURCHASED], plan=plan
            )
            for failures in (2139, 2140)
        }
        | {
            "greater_floor_1651": analyze(
                counted(1651, 3400),
                metrics=[MetricSpec(name="purchased", type="conversion")],
                plan=AnalysisPlan(primary="purchased", alternative="greater"),
            ),
            "split_level_stays_dense": analyze(
                counted(2200).with_columns(other=pl.Series([float(i % 7) for i in range(8800)])),
                metrics=[PURCHASED, MetricSpec(name="other", preferred_direction="increase")],
                plan=AnalysisPlan(primary=("purchased", "other")),
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Dataframe libraries, in and out
# --------------------------------------------------------------------------------------


@call("backend.pandas", "pandas in and out: all kinds; result frame and estimators.to_frame")
def _() -> Any:
    def out(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            "default_backend": type(result.to_frame()).__module__.split(".")[0],
            "to_frame": to_frame(list(result.readout()), backend="pandas"),
            "summary": result.to_frame(backend="pandas", columns="summary"),
        }

    frame = pd.DataFrame(BASE)
    return analyze(frame, metrics=KINDS, reading={"backend": "pandas", "cells": True, "then": out})


@call("backend.pyarrow", "pyarrow in and out: all kinds; result frame and estimators.to_frame")
def _() -> Any:
    def out(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            "default_backend": type(result.to_frame()).__module__.split(".")[0],
            "to_frame": to_frame(list(result.readout()), backend="pyarrow"),
            "summary": result.to_frame(backend="pyarrow", columns="summary"),
        }

    frame = pa.Table.from_pylist(BASE)
    return analyze(frame, metrics=KINDS, reading={"backend": "pyarrow", "cells": True, "then": out})


@call("backend.polars", "polars in and out: defaults, selected columns, an unknown backend")
def _() -> Any:
    def out(experiment: Any, reader: Any, result: Any) -> Any:
        rows = list(result.readout())
        return {
            "default_backend": type(result.to_frame()).__module__.split(".")[0],
            "to_frame": to_frame(rows, backend="polars"),
            "to_frame_default": type(to_frame(rows)).__module__.split(".")[0],
            "to_frame_columns": to_frame(
                rows, backend="polars", columns=["metric", "lift", "lb", "ub"]
            ),
            "to_frame_empty": attempt(lambda: to_frame([], backend="polars")),
            "to_frame_empty_typed": attempt(lambda: to_frame([], type(rows[0]), backend="polars")),
            "unknown_backend": attempt(lambda: result.to_frame(backend="dask")),
            "to_frame_unknown_backend": attempt(lambda: to_frame(rows, backend="dask")),
            "to_frame_unknown_column": attempt(lambda: to_frame(rows, columns=["nope"])),
        }

    return analyze(table(BASE), metrics=KINDS, reading={"then": out})


@call("backend.pandas_dtypes", "pandas nullable, categorical, object and pyarrow-backed columns")
def _() -> Any:
    frame = pd.DataFrame(BASE)
    nullable = frame.astype({"revenue": "Float64", "orders": "Int64", "converted": "boolean"})
    nullable.loc[3, "revenue"] = pd.NA
    return {
        "nullable_with_na": analyze(
            nullable,
            metrics=[
                MetricSpec(name="revenue", missing="skip"),
                MetricSpec(name="converted", type="conversion"),
            ],
        ),
        "nullable_bare_boolean": analyze(nullable, metrics=["converted"]),
        "categorical_group": analyze(frame.astype({"arm": "category"}), metrics=KINDS),
        "object_numbers": analyze(frame.astype({"revenue": object}), metrics=[REVENUE]),
        "numpy_nan_as_missing": analyze(
            frame.assign(revenue=np.where(frame.index % 9 == 3, np.nan, frame["revenue"])),
            metrics=[MetricSpec(name="revenue", missing="skip")],
        ),
        "arrow_backed": analyze(frame.convert_dtypes(dtype_backend="pyarrow"), metrics=KINDS),
        "indexed_by_unit": analyze(frame.set_index("unit", drop=False), metrics=KINDS),
    }


@call("backend.pyarrow_types", "pyarrow dictionary groups, chunked columns and large strings")
def _() -> Any:
    base = pa.Table.from_pylist(BASE)
    halves = pa.concat_tables([base.slice(0, 50), base.slice(50)])
    return {
        "dictionary_group": analyze(
            base.set_column(
                base.schema.get_field_index("arm"), "arm", base["arm"].dictionary_encode()
            ),
            metrics=KINDS,
        ),
        "chunked": analyze(halves, metrics=KINDS),
        "large_string_units": analyze(
            base.set_column(
                base.schema.get_field_index("unit"), "unit", base["unit"].cast(pa.large_string())
            ),
            metrics=KINDS,
        ),
        "record_batch": analyze(base.to_batches()[0], metrics=KINDS),
    }


@call(
    "backend.captured_at_construction", "A frame changed after binding does not change the result"
)
def _() -> Any:
    frame = pd.DataFrame(BASE)
    experiment, reader = bind(frame, metrics=[REVENUE])
    frame.loc[frame["arm"] == "treatment", "revenue"] = 1000.0
    return {
        "bound_before_change": read(experiment, reader),
        "bound_after": analyze(frame, metrics=[REVENUE]),
    }


# --------------------------------------------------------------------------------------
# Each public way data comes in: the same units through every path
# --------------------------------------------------------------------------------------

PLAN = AnalysisPlan(primary="revenue", secondaries=("aov", "converted"))
EXPOSED = dt.datetime(2025, 1, 1, 12, 0)
EVENT_SCHEMA = {
    "user_id": pl.String,
    "group_id": pl.String,
    "experiment_id": pl.String,
    "store": pl.String,
    "ts": pl.Datetime,
    "event": pl.String,
    "amount": pl.Float64,
}
DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {{name: page_view, column: null}}
      - {{name: checkout_view, column: null}}
      - {{name: signup, column: null}}
      - {{name: purchase, column: amount}}
exposures:
  - {{name: enrolled, fact: page_view}}
  - {{name: reached_checkout, fact: checkout_view}}
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: purchase
    aggregation: sum
    window_days: 1
    preferred_direction: increase
  - name: converted
    type: conversion
    entity: user_id
    fact: signup
    window_days: 1
    preferred_direction: increase
  - name: aov
    type: ratio
    entity: user_id
    preferred_direction: increase
    numerator: {{fact: purchase, aggregation: sum, window_days: 1}}
    denominator: {{fact: purchase, aggregation: count, window_days: 1}}
experiments:
  - name: demo
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {{primary: revenue, secondaries: [aov, converted]}}
{experiment}"""


def event_log(drawn: Sequence[tuple[Mapping[str, Any], Sequence[float]]]) -> pl.DataFrame:
    """The events behind ``drawn_units``: a page view that enrolls each unit, one purchase per
    order a minute or more later, a signup for a converted unit, and a checkout view for two
    units in three."""
    events = []
    for index, (row, amounts) in enumerate(drawn):
        unit = {
            "user_id": row["unit"],
            "group_id": row["arm"],
            "experiment_id": "demo",
            "store": row["store"],
        }

        def event(name: str, minutes: float, amount: float | None = None, unit: Any = unit) -> Any:
            at = EXPOSED + dt.timedelta(minutes=minutes)
            return {**unit, "ts": at, "event": name, "amount": amount}

        events.append(event("page_view", 0))
        if index % 3 != 2:
            events.append(event("checkout_view", 0.5))
        events.extend(event("purchase", 1 + k, amount) for k, amount in enumerate(amounts))
        if row["converted"]:
            events.append(event("signup", 30))
    return pl.DataFrame(events, schema=EVENT_SCHEMA)


def through_definitions(
    body: Callable[[Any, Any, Any], Any],
    drawn: Sequence[tuple[Mapping[str, Any], Sequence[float]]] | None = None,
    *,
    experiment: str = "",
    evidence: bool = False,
) -> Any:
    """Bind the event log with ``from_definitions`` on an in-memory DuckDB and return
    ``body(experiment, reader, connection)``; the reader is closed afterwards."""
    import ibis

    from increment.artifacts import SourceSnapshotEvidence

    connection = ibis.duckdb.connect(threads=1)
    connection.create_table("demo_events", event_log(drawn or drawn_units()).to_arrow())
    cutoff = dt.datetime(2025, 1, 3, tzinfo=dt.UTC)
    options = {}
    if evidence:
        options["source_snapshot_evidence"] = SourceSnapshotEvidence(
            cutoff, {"demo_events": cutoff}
        )
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "demo.yaml").write_text(DEFINITIONS.format(experiment=experiment))
        bound, reader = increment.from_definitions(
            directory,
            connection,
            experiment_name="demo",
            catalog_path=Path(directory, "catalog.json"),
            **options,
        )
        with reader:
            return scrub(norm(body(bound, reader, connection)))


def through_artifact(
    body: Callable[[Any, Any], Any], experiment: Any, reader: Any, connection: Any
) -> Any:
    """Publish the definitions-backed experiment as a unit-day artifact with every extension
    its context offers, adopt it, and return ``body(experiment, reader)`` on the adopted pair."""
    from increment.artifacts import artifact_context, publish_unit_day_artifact
    from increment.query.artifact_contract import unit_day_artifact_extension_catalog
    from increment.query.session import WarehouseArtifactStore

    context = artifact_context(experiment, reader)
    store = WarehouseArtifactStore(connection, schema_name="artifacts")
    requests = [entry.request for entry in unit_day_artifact_extension_catalog(context)]
    reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
    adopted, adopted_reader = increment.from_unit_day_artifact(
        store, reference, expected_context=context
    )
    return body(adopted, adopted_reader)


def exported_moments(experiment: Any, reader: Any) -> list[dict[str, Any]]:
    """The rows ``workflows.export_moments`` writes, read back from its parquet file and put
    in metric and arm order (a warehouse writes them in no fixed order)."""
    from increment.workflows import export_moments

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        rows = pl.read_parquet(path).to_dicts()
    return sorted(rows, key=lambda row: (row["metric"], row["group_id"]))


# Identifiers drawn at random on every run, and the digests a warehouse-backed result derives
# from them or from the low bits of its aggregates. ``scrub`` removes them from what a
# warehouse call returns, so the call repeats; a dataframe call keeps its digests.
RANDOM_IDENTIFIERS = frozenset({"snapshot_id", "artifact_id", "generation_id"})
_HEX = frozenset("0123456789abcdef")


def _is_digest(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.removeprefix("sha256:")
    return len(text) in (32, 64) and set(text) <= _HEX


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def scrub(value: Any, *, digests: bool = True) -> Any:
    """A normalised result without its random identifiers and, with ``digests``, without any
    digest; lists whose order followed a dropped digest are put in a fixed order, and a
    random UUID inside a key or a text is replaced by ``<id>``."""
    if isinstance(value, str):
        return _UUID.sub("<id>", value)
    if isinstance(value, dict):
        out = {}
        keyed = []
        for raw_key, item in value.items():
            key = _UUID.sub("<id>", raw_key)
            if key in RANDOM_IDENTIFIERS or (digests and (_is_digest(item) or _is_digest(key))):
                continue
            if digests and key.startswith("$digest_key"):
                keyed.append(scrub(item, digests=digests))
            else:
                out[key] = scrub(item, digests=digests)
        for position, item in enumerate(sorted(keyed, key=repr)):
            out[f"$digest_key{position}"] = item
        return out
    if isinstance(value, list):
        items = [scrub(item, digests=digests) for item in value]
        if (
            digests
            and items
            and all(isinstance(item, dict) and "members" in item for item in items)
        ):
            return sorted(items, key=repr)
        return items
    return value


def through_moments(frame: Any, *, metrics: Any = None, **binding: Any) -> Any:
    """Bind a summary frame, export its moments and read them back with ``from_moments``."""
    specs = KINDS if metrics is None else metrics
    experiment, reader = bind(frame, metrics=specs, **binding)
    with reader:
        rows = exported_moments(experiment, reader)
    options = {key: binding[key] for key in ("plan", "design") if key in binding}
    if "design" not in options:
        options["control"] = binding.get("control", "control")
    return from_moments(rows, metrics=specs, **options)


def as_panel(rows: Sequence[Mapping[str, Any]], days: int = 1) -> pl.DataFrame:
    """One row per unit per day: each additive column split evenly over ``days`` days."""
    out = []
    for row in rows:
        for day in range(days):
            share = {
                key: (row[key] / days if key in ("revenue", "baseline") else row[key])
                for key in row
            }
            if days > 1:
                share["orders"] = row["orders"] if day == 0 else 0
                share["visits"] = row["visits"] if day == 0 else 0
                share["converted"] = row["converted"] if day == 0 else 0
            out.append({**share, "date": dt.date(2025, 1, 1 + day)})
    return table(out)


def bind_panel(frame: Any, **binding: Any) -> tuple[Any, Any]:
    options = {**ROLES, "date": "date", "metrics": KINDS, **binding}
    if "design" not in options and "control" not in options:
        options["control"] = "control"
    return from_frame(frame, shape="panel", **options)


@call("paths.summary", "Unit summary: the base units with a primary and two secondaries; cells")
def _() -> Any:
    return analyze(table(BASE), metrics=KINDS, plan=PLAN, reading={"cells": True})


@call("paths.panel", "Unit panel: the same units on one day, and split over two days")
def _() -> Any:
    def one(days: int) -> Any:
        experiment, reader = bind_panel(as_panel(BASE, days), plan=PLAN)
        return read(experiment, reader, cells=True)

    return {"one_day": attempt(lambda: one(1)), "two_days": attempt(lambda: one(2))}


@call("paths.definitions", "Definitions: the same units as events in an in-memory DuckDB")
def _() -> Any:
    return through_definitions(
        lambda experiment, reader, _: read(experiment, reader, cells=True, close=False)
    )


@call("paths.artifact", "Unit-day artifact: published from the definitions and adopted")
def _() -> Any:
    def body(experiment: Any, reader: Any, connection: Any) -> Any:
        return through_artifact(
            lambda adopted, adopted_reader: read(adopted, adopted_reader, cells=True),
            experiment,
            reader,
            connection,
        )

    return through_definitions(body)


@call("paths.moments", "Portable moments: exported from the summary and from the definitions")
def _() -> Any:
    def from_warehouse(experiment: Any, reader: Any, _: Any) -> Any:
        rows = exported_moments(experiment, reader)
        pair = from_moments(rows, metrics=KINDS, control="control", plan=PLAN)
        return {"rows": rows, "read": read(*pair)}

    experiment, reader = bind(table(BASE), metrics=KINDS, plan=PLAN)
    with reader:
        rows = exported_moments(experiment, reader)
    return {
        "exported_rows": rows,
        "from_summary": read(
            *from_moments(rows, metrics=KINDS, control="control", plan=PLAN), cells=True
        ),
        "plan_from_file": attempt(
            lambda: read(*from_moments(rows, metrics=KINDS, control="control"))
        ),
        "from_definitions": attempt(lambda: through_definitions(from_warehouse)),
    }


@call("paths.moments_from_summaries", "Per-arm n, mean and variance, and counts, as moments")
def _() -> Any:
    frame = table(BASE)
    summaries = []
    for (arm,), units in sorted(frame.group_by("arm")):
        summaries.append(
            {
                "metric": "revenue",
                "group_id": arm,
                "n": units.height,
                "mean": units["revenue"].mean(),
                "var": units["revenue"].var(),
            }
        )
        summaries.append(
            {
                "metric": "converted",
                "group_id": arm,
                "n": units.height,
                "successes": int(units["converted"].sum()),
            }
        )
    types = {"revenue": "mean", "converted": "conversion"}
    specs = [REVENUE, CONVERTED]
    rows = moments_from_summaries(summaries, metrics=types, control="control")
    counted = moments_from_summaries(
        summaries,
        metrics=types,
        control="control",
        study_id="checkout-2026",
        assignment_counts={"control": 60, "treatment": 60},
    )
    return {
        "summaries": summaries,
        "rows": rows,
        "read": read(*from_moments(rows, metrics=specs, control="control"), cells=True),
        "read_mapping_metrics": attempt(
            lambda: read(*from_moments(rows, metrics=types, control="control"))
        ),
        "counted_rows": counted,
        "read_counted": read(
            *from_moments(
                counted, metrics=specs, design=INDEPENDENT, plan=AnalysisPlan(primary="revenue")
            )
        ),
        "summary_frame": analyze(frame, metrics=specs),
    }


@call("paths.dense_conversion", "The dense conversion through summary, panel and moments")
def _() -> Any:
    frame = dense_conversions()
    plan = AnalysisPlan(primary="purchased")
    panel = frame.with_columns(date=pl.lit(dt.date(2025, 1, 1)))
    return {
        "summary": analyze(frame, metrics=[PURCHASED], plan=plan),
        "panel": attempt(lambda: read(*bind_panel(panel, metrics=[PURCHASED], plan=plan))),
        "moments": attempt(lambda: read(*through_moments(frame, metrics=[PURCHASED], plan=plan))),
    }


@call("paths.clustered", "Clustered units through each path: read where it runs, else refused")
def _() -> Any:
    drawn = drawn_units(120, stores=24)
    rows = [row for row, _ in drawn]

    def warehouse(experiment: Any, reader: Any, connection: Any) -> Any:
        return {
            "definitions": read(experiment, reader, close=False),
            "moments_from_definitions": attempt(lambda: exported_moments(experiment, reader)),
            "artifact": attempt(
                lambda: through_artifact(
                    lambda adopted, adopted_reader: read(adopted, adopted_reader),
                    experiment,
                    reader,
                    connection,
                )
            ),
        }

    return {
        "summary": analyze(table(rows), metrics=KINDS, plan=PLAN, cluster="store"),
        "panel": attempt(lambda: read(*bind_panel(as_panel(rows), plan=PLAN, cluster="store"))),
        "moments_from_summary": attempt(
            lambda: read(*through_moments(table(rows), plan=PLAN, cluster="store"))
        ),
        **attempt_keys(
            lambda: through_definitions(warehouse, drawn, experiment="    cluster: store\n")
        ),
    }


def attempt_keys(thunk: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
    """The mapping ``thunk`` returns, or its refusal under ``warehouse``."""
    try:
        return dict(thunk())
    except Exception as error:
        return {"warehouse": {"$raised": raised(error)}}


def _imprecise_ratio() -> list[dict[str, Any]]:
    rows = []
    for index in range(52):
        arm = ARMS[index % 2]
        rows.append(
            {
                "unit": f"u{index:05d}",
                "arm": arm,
                "revenue": 6.0 + (index // 2) % 3 + (arm == "treatment"),
                "orders": 1 if (index // 2) % 2 else 7,
                "visits": 1,
                "converted": (index // 2) % 2,
                "store": f"{arm[0]}{index // 2:02d}",
                "country": "US",
                "baseline": 1.0,
            }
        )
    return rows


@call("paths.ratio_denominator_precision", "An imprecise ratio denominator through each path")
def _() -> Any:
    rows = _imprecise_ratio()
    drawn = [(row, [row["revenue"] / row["orders"]] * row["orders"]) for row in rows]

    def warehouse(experiment: Any, reader: Any, connection: Any) -> Any:
        return {
            "definitions": read(experiment, reader, run_options={"metrics": ["aov"]}, close=False),
            "artifact": attempt(
                lambda: through_artifact(
                    lambda adopted, adopted_reader: read(
                        adopted, adopted_reader, run_options={"metrics": ["aov"]}
                    ),
                    experiment,
                    reader,
                    connection,
                )
            ),
        }

    return {
        "summary": analyze(table(rows), metrics=[AOV]),
        "panel": attempt(lambda: read(*bind_panel(as_panel(rows), metrics=[AOV]))),
        "moments": attempt(lambda: read(*through_moments(table(rows), metrics=[AOV]))),
        **attempt_keys(lambda: through_definitions(warehouse, drawn)),
    }


@call("paths.panel_refusals", "What the summary shape refuses and sends to the panel shape")
def _() -> Any:
    frame = table(BASE)
    return {
        "window_days": analyze(frame, metrics=[MetricSpec(name="revenue", window_days=7)]),
        "retention": analyze(
            frame, metrics=[MetricSpec(name="converted", type="retention", threshold_days=7)]
        ),
        "date_keyword": analyze(
            frame.with_columns(date=pl.lit("2025-01-01")), metrics=[REVENUE], date="date"
        ),
        "observation_end": analyze(frame, metrics=[REVENUE], observation_end="2025-01-02"),
        "unknown_shape": attempt(
            lambda: from_frame(
                frame, shape="wide", unit="unit", group="arm", control="control", metrics=[REVENUE]
            )
        ),
        "no_shape": attempt(
            lambda: from_frame(
                frame, unit="unit", group="arm", control="control", metrics=[REVENUE]
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Triggered populations
# --------------------------------------------------------------------------------------


@call("triggered.definitions", "A declared trigger: assigned and triggered views of one run")
def _() -> Any:
    triggered = View.overall(population="triggered")

    def body(experiment: Any, reader: Any, connection: Any) -> Any:
        declared = experiment.with_views(triggered)
        return {
            "declared_views": declared.views,
            "assigned": read(declared, reader, view=View.overall(), close=False),
            "triggered": read(declared, reader, view=triggered, close=False),
            "triggered_only": read(
                declared, reader, run_options={"views": (triggered,)}, close=False
            ),
            "population_keyword": read(
                declared,
                reader,
                run_options={"views": (triggered,), "population": "triggered"},
                close=False,
            ),
            "population_mismatch": read(
                declared,
                reader,
                run_options={"views": (triggered,), "population": "assigned"},
                close=False,
            ),
            "artifact": attempt(
                lambda: through_artifact(
                    lambda adopted, adopted_reader: {
                        "views": adopted.views,
                        "triggered": attempt(
                            lambda: read(
                                adopted.with_views(triggered), adopted_reader, view=triggered
                            )
                        ),
                    },
                    experiment,
                    reader,
                    connection,
                )
            ),
        }

    return through_definitions(body, experiment="    trigger: reached_checkout\n", evidence=True)


@call("triggered.refused", "A triggered view without a trigger, without evidence, on a frame")
def _() -> Any:
    triggered = View.overall(population="triggered")

    def body(experiment: Any, reader: Any, _: Any) -> Any:
        return read(experiment.with_views(triggered), reader, view=triggered, close=False)

    frame_experiment, frame_reader = bind(table(BASE), metrics=KINDS)
    panel_experiment, panel_reader = bind_panel(as_panel(BASE))
    return {
        "definitions_without_trigger": attempt(lambda: through_definitions(body)),
        "definitions_without_evidence": attempt(
            lambda: through_definitions(body, experiment="    trigger: reached_checkout\n")
        ),
        "summary": read(frame_experiment.with_views(triggered), frame_reader, view=triggered),
        "panel": read(panel_experiment.with_views(triggered), panel_reader, view=triggered),
        "moments": attempt(
            lambda: (lambda pair: read(pair[0].with_views(triggered), pair[1], view=triggered))(
                through_moments(table(BASE))
            )
        ),
    }


# --------------------------------------------------------------------------------------
# estimators.impute
# --------------------------------------------------------------------------------------


def _gappy(backend: str = "polars") -> Any:
    rows = holes(9, "baseline")
    rows = with_column(
        rows, "revenue", lambda index, row: None if index % 11 == 5 else row["revenue"]
    )
    rows = with_column(
        rows, "visits", lambda index, row: math.nan if index % 13 == 6 else float(row["visits"])
    )
    frame = table(rows)
    return {"polars": frame, "pandas": frame.to_pandas(), "pyarrow": frame.to_arrow()}[backend]


@call("impute.zeros_and_drop_null", "impute.zeros and drop_null on null and NaN, each library")
def _() -> Any:
    out: dict[str, Any] = {}
    for backend in ("polars", "pandas", "pyarrow"):
        frame = _gappy(backend)
        out[backend] = {
            "zeros": attempt(lambda frame=frame: impute.zeros(frame, "revenue", "visits")),
            "drop_null": attempt(lambda frame=frame: impute.drop_null(frame, "revenue", "visits")),
            "zeros_nothing_missing": attempt(lambda frame=frame: impute.zeros(frame, "orders")[1]),
            "drop_nothing_missing": attempt(
                lambda frame=frame: impute.drop_null(frame, "orders")[1]
            ),
        }
    filled, n_zeroed = impute.zeros(_gappy(), "revenue", "visits", "baseline")
    kept, n_dropped = impute.drop_null(_gappy(), "revenue", "visits", "baseline")
    out["then_analyzed"] = {
        "n_zeroed": n_zeroed,
        "zeros": analyze(filled, metrics=[REVENUE, MetricSpec(name="visits")]),
        "n_dropped": n_dropped,
        "drop_null": analyze(kept, metrics=[REVENUE, MetricSpec(name="visits")]),
    }
    return out


@call("impute.pooled_mean", "impute.pooled_mean with declared roles, each library; role warning")
def _() -> Any:
    covariate = {"baseline": "covariate"}
    out: dict[str, Any] = {}
    for backend in ("polars", "pandas", "pyarrow"):
        frame = _gappy(backend)
        out[backend] = {
            "declared": attempt(
                lambda frame=frame: impute.pooled_mean(frame, "baseline", roles=covariate)
            ),
            "undeclared": attempt(lambda frame=frame: impute.pooled_mean(frame, "baseline")[1]),
        }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        undeclared = attempt(lambda: impute.pooled_mean(_gappy(), "baseline", "visits"))
    out["undeclared_two_columns"] = {"result": undeclared, "warned": coded_warnings(caught)}
    out["two_covariates"] = attempt(
        lambda: impute.pooled_mean(
            _gappy(), "baseline", "visits", roles={"baseline": "covariate", "visits": "covariate"}
        )[1]
    )
    out["nothing_missing"] = attempt(
        lambda: impute.pooled_mean(_gappy(), "orders", roles={"orders": "covariate"})[1]
    )
    return out


@call("impute.refusals", "impute: an outcome role, unknown columns and roles, nothing to average")
def _() -> Any:
    frame = _gappy()
    empty = frame.with_columns(blank=pl.lit(None, dtype=pl.Float64))
    huge = frame.with_columns(
        wide=pl.when(pl.col("visits").is_nan()).then(None).otherwise(pl.lit(1.7e308))
    )
    return {
        "outcome_role": attempt(
            lambda: impute.pooled_mean(frame, "revenue", roles={"revenue": "outcome"})
        ),
        "outcome_among_covariates": attempt(
            lambda: impute.pooled_mean(
                frame, "baseline", "revenue", roles={"baseline": "covariate", "revenue": "outcome"}
            )
        ),
        "unknown_role": attempt(
            lambda: impute.pooled_mean(frame, "baseline", roles={"baseline": "metric"})
        ),
        "role_for_other_column": attempt(
            lambda: impute.pooled_mean(frame, "baseline", roles={"visits": "covariate"})
        ),
        "roles_not_a_mapping": attempt(
            lambda: impute.pooled_mean(frame, "baseline", roles=["baseline"])
        ),
        "unknown_column": attempt(
            lambda: impute.pooled_mean(frame, "nope", roles={"nope": "covariate"})
        ),
        "zeros_unknown_column": attempt(lambda: impute.zeros(frame, "nope")),
        "drop_unknown_column": attempt(lambda: impute.drop_null(frame, "nope")),
        "no_columns": attempt(lambda: impute.pooled_mean(frame, roles={})),
        "zeros_no_columns": attempt(lambda: impute.zeros(frame)),
        "drop_no_columns": attempt(lambda: impute.drop_null(frame)),
        "all_missing": attempt(
            lambda: impute.pooled_mean(empty, "blank", roles={"blank": "covariate"})
        ),
        "mean_overflows": attempt(
            lambda: impute.pooled_mean(huge, "wide", roles={"wide": "covariate"})
        ),
        "string_column": attempt(
            lambda: impute.pooled_mean(frame, "country", roles={"country": "covariate"})
        ),
        "zeros_string_column": attempt(lambda: impute.zeros(frame, "country")[1]),
        "lazy_frame": attempt(lambda: impute.zeros(frame.lazy(), "revenue")),
        "not_a_frame": attempt(lambda: impute.zeros([{"revenue": None}], "revenue")),
    }


# --------------------------------------------------------------------------------------
# moments_from_summaries
# --------------------------------------------------------------------------------------

MEAN_ROWS = [
    {"metric": "revenue", "group_id": "control", "n": 50, "mean": 10.0, "var": 16.0},
    {"metric": "revenue", "group_id": "treatment", "n": 48, "mean": 11.0, "var": 17.5},
]
COUNT_ROWS = [
    {"metric": "paid", "group_id": "control", "n": 5000, "successes": 2300},
    {"metric": "paid", "group_id": "treatment", "n": 5100, "successes": 2500},
]


def _summaries(rows: Any, **options: Any) -> Any:
    settings = {
        "metrics": {"revenue": "mean", "paid": "conversion"},
        "control": "control",
        **options,
    }
    return moments_from_summaries(rows, **settings)


@call("summaries.rows_and_readout", "moments_from_summaries: mean and dense conversion rows, read")
def _() -> Any:
    rows = _summaries(MEAN_ROWS + COUNT_ROWS)
    specs = [REVENUE, MetricSpec(name="paid", type="conversion")]
    three = [*MEAN_ROWS, {"metric": "revenue", "group_id": "b", "n": 2, "mean": 12, "var": 0}]
    return {
        "rows": rows,
        "read": read(*from_moments(rows, metrics=specs, control="control"), cells=True),
        "numpy_values": attempt(
            lambda: _summaries(
                [
                    {
                        **row,
                        "n": np.int64(row["n"]),
                        "mean": np.float64(row["mean"]),
                        "var": Fraction(35, 2),
                    }
                    for row in MEAN_ROWS
                ],
                metrics={"revenue": "mean"},
            )
        ),
        "three_arms_zero_variance": attempt(
            lambda: read(
                *from_moments(
                    _summaries(three, metrics={"revenue": "mean"}),
                    metrics=[REVENUE],
                    control="control",
                )
            )
        ),
        "generator_of_rows": attempt(
            lambda: len(_summaries((row for row in MEAN_ROWS), metrics={"revenue": "mean"}))
        ),
        "counts_then_unit_counts": attempt(
            lambda: _unit_counts(
                _summaries(
                    MEAN_ROWS,
                    metrics={"revenue": "mean"},
                    assignment_counts={"control": 50, "treatment": 48, "holdout": 0},
                )
            )
        ),
        "no_counts_then_unit_counts": attempt(
            lambda: _unit_counts(_summaries(MEAN_ROWS, metrics={"revenue": "mean"}))
        ),
    }


def _unit_counts(rows: list[dict[str, Any]]) -> Any:
    from increment.workflows import unit_counts

    experiment, reader = from_moments(rows, metrics=[REVENUE], control="control")
    with reader:
        return unit_counts(experiment, reader)


@call("summaries.refused_arguments", "moments_from_summaries: metrics, control, study_id, counts")
def _() -> Any:
    mean = {"revenue": "mean"}
    return {
        "metrics_empty": attempt(lambda: _summaries(MEAN_ROWS, metrics={})),
        "metrics_not_a_mapping": attempt(lambda: _summaries(MEAN_ROWS, metrics=["revenue"])),
        "metric_name_empty": attempt(lambda: _summaries(MEAN_ROWS, metrics={"": "mean"})),
        "metric_type_not_a_string": attempt(lambda: _summaries(MEAN_ROWS, metrics={"revenue": 1})),
        "metric_type_unknown": attempt(
            lambda: _summaries(MEAN_ROWS, metrics={"revenue": "median"})
        ),
        **{
            f"metric_type_{kind}": attempt(
                lambda kind=kind: _summaries(MEAN_ROWS, metrics={"revenue": kind})
            )
            for kind in ("ratio", "covariate", "cluster", "sequential")
        },
        "control_empty": attempt(lambda: _summaries(MEAN_ROWS, metrics=mean, control="")),
        "control_not_a_string": attempt(lambda: _summaries(MEAN_ROWS, metrics=mean, control=0)),
        "control_without_rows": attempt(
            lambda: _summaries(MEAN_ROWS, metrics=mean, control="base")
        ),
        "study_id_empty": attempt(lambda: _summaries(MEAN_ROWS, metrics=mean, study_id="")),
        "study_id_not_a_string": attempt(lambda: _summaries(MEAN_ROWS, metrics=mean, study_id=7)),
        "counts_not_a_mapping": attempt(
            lambda: _summaries(MEAN_ROWS, metrics=mean, assignment_counts=[50, 48])
        ),
        "counts_empty_name": attempt(
            lambda: _summaries(MEAN_ROWS, metrics=mean, assignment_counts={"": 1})
        ),
        "counts_not_integer": attempt(
            lambda: _summaries(
                MEAN_ROWS, metrics=mean, assignment_counts={"control": 50.0, "treatment": 48}
            )
        ),
        "counts_boolean": attempt(
            lambda: _summaries(
                MEAN_ROWS, metrics=mean, assignment_counts={"control": True, "treatment": 48}
            )
        ),
        "counts_negative": attempt(
            lambda: _summaries(
                MEAN_ROWS, metrics=mean, assignment_counts={"control": -1, "treatment": 48}
            )
        ),
        "counts_missing_arm": attempt(
            lambda: _summaries(MEAN_ROWS, metrics=mean, assignment_counts={"control": 50})
        ),
        "metric_without_rows": attempt(lambda: _summaries(MEAN_ROWS)),
    }


@call("summaries.refused_rows", "moments_from_summaries: rows with bad names, fields and values")
def _() -> Any:
    control, treatment = MEAN_ROWS
    count, _ = COUNT_ROWS

    def mean(**change: Any) -> Any:
        return attempt(
            lambda: _summaries([{**control, **change}, treatment], metrics={"revenue": "mean"})
        )

    def counted(**change: Any) -> Any:
        rows = [{**count, **change}, COUNT_ROWS[1]]
        return attempt(lambda: _summaries(rows, metrics={"paid": "conversion"}))

    return {
        "row_not_a_mapping": attempt(
            lambda: _summaries([("revenue", "control")], metrics={"revenue": "mean"})
        ),
        "unknown_metric": mean(metric="profit"),
        "metric_not_a_string": mean(metric=None),
        "group_empty": mean(group_id=""),
        "group_not_a_string": mean(group_id=0),
        "unknown_field": mean(std=4.0),
        "conversion_with_mean_fields": counted(mean=0.46),
        "duplicate_row": attempt(
            lambda: _summaries([control, control, treatment], metrics={"revenue": "mean"})
        ),
        "n_missing": mean(n=None),
        "n_float": mean(n=50.0),
        "n_boolean": mean(n=True),
        "n_zero": mean(n=0),
        "n_one": mean(n=1),
        "n_two": mean(n=2),
        "mean_missing": mean(mean=None),
        "mean_string": mean(mean="10"),
        "mean_boolean": mean(mean=True),
        "mean_nan": mean(mean=math.nan),
        "mean_too_large_integer": mean(mean=10**400),
        "var_missing": mean(var=None),
        "var_infinite": mean(var=math.inf),
        "var_negative": mean(var=-1.0),
        "var_zero": mean(var=0.0),
        "var_times_n_overflows": mean(var=1e308),
        "conversion_n_zero": counted(n=0),
        "conversion_n_one": counted(n=1, successes=1),
        "successes_missing": counted(successes=None),
        "successes_float": counted(successes=2300.0),
        "successes_boolean": counted(successes=True),
        "successes_negative": counted(successes=-1),
        "successes_exceed_n": counted(successes=5001),
        "successes_zero": counted(successes=0),
        "successes_all": counted(successes=5000),
    }


# --------------------------------------------------------------------------------------
# Tables, flat rows and rendered text
# --------------------------------------------------------------------------------------


def _unavailable_frame() -> pl.DataFrame:
    rows = with_column(BASE, "flat", lambda _, row: 5.0 if row["arm"] == "control" else 6.0)
    rows = with_column(
        rows, "signed", lambda index, row: index % 5 - (3.0 if row["arm"] == "control" else 1.0)
    )
    return table(rows)


UNAVAILABLE_KINDS = [REVENUE, MetricSpec(name="flat"), MetricSpec(name="signed"), CONVERTED]


@call(
    "tables.estimates_to_readout", "Flat rows: available, set-only, additive-only and failed rows"
)
def _() -> Any:
    from increment.tables import estimates_to_readout

    def flat(experiment: Any, reader: Any, result: Any) -> Any:
        rows = list(result.readout())
        return {
            "all": attempt(lambda: estimates_to_readout(rows)),
            "collection": attempt(lambda: estimates_to_readout(result.readout())),
            "none": attempt(lambda: estimates_to_readout([])),
            "not_rows": attempt(lambda: estimates_to_readout([{"metric": "revenue"}])),
        }

    return {
        "unavailable": analyze(
            _unavailable_frame(), metrics=UNAVAILABLE_KINDS, reading={"then": flat}
        ),
        "one_sided": analyze(
            table(BASE),
            metrics=KINDS,
            plan=AnalysisPlan(primary=KIND_NAMES, alternative="greater"),
            reading={"then": flat},
        ),
        "three_arms_clustered": analyze(
            table(clustered(arms=THREE_ARMS)),
            metrics=KINDS,
            cluster="store",
            reading={"then": flat},
        ),
        "dense_conversion": analyze(
            dense_conversions(), metrics=[PURCHASED], reading={"then": flat}
        ),
    }


@call("tables.readout_table", "readout_table data: a run, a collection, flat rows, options")
def _() -> Any:
    from increment.tables import estimates_to_readout, readout_table

    def tables(experiment: Any, reader: Any, result: Any) -> Any:
        rows = result.readout()
        return {
            "from_result": attempt(lambda: table_parts(readout_table(result))),
            "from_collection": attempt(lambda: table_parts(readout_table(rows))),
            "from_flat_rows": attempt(
                lambda: table_parts(readout_table(estimates_to_readout(rows)))
            ),
            "from_frame": attempt(
                lambda: table_parts(readout_table(rows.to_frame(backend="polars")))
            ),
            "titled": attempt(
                lambda: table_parts(readout_table(result, title="Checkout", subtitle="Week 1"))
            ),
            **{
                f"nest_by_{nest}": attempt(
                    lambda nest=nest: table_parts(readout_table(result, nest_by=nest))
                )
                for nest in ("arm", "method", "segment")
            },
            "advisory": attempt(lambda: table_parts(readout_table(result, advisory=True))),
            "no_interval_level": attempt(
                lambda: table_parts(readout_table(result, show_interval_level=False))
            ),
            "empty": attempt(lambda: table_parts(readout_table([]))),
            "unknown_nest": attempt(lambda: table_parts(readout_table(result, nest_by="country"))),
            "html_has_metric": attempt(lambda: "revenue" in readout_table(result)._repr_html_()),
        }

    return {
        "unavailable": analyze(
            _unavailable_frame(),
            metrics=UNAVAILABLE_KINDS,
            plan=AnalysisPlan(primary="revenue"),
            design=INDEPENDENT,
            reading={"then": tables},
        ),
        "three_arms": analyze(
            table(population(arms=THREE_ARMS)),
            metrics=KINDS,
            plan=PLAN,
            reading={
                "run_options": {"sensitivity_methods": [Method.unadjusted(name="again")]},
                "then": tables,
            },
        ),
    }


@call("tables.result_frames", "result.to_frame: full, summary and chosen columns; refusals")
def _() -> Any:
    def frames(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            "full": attempt(lambda: result.to_frame(backend="polars")),
            "summary": attempt(lambda: result.to_frame(backend="polars", columns="summary")),
            "chosen": attempt(
                lambda: result.to_frame(backend="polars", columns=["ub", "metric", "lift", "lb"])
            ),
            "no_columns": attempt(lambda: result.to_frame(backend="polars", columns=[])),
            "unknown_column": attempt(lambda: result.to_frame(columns=["metric", "nope"])),
            "column_as_string": attempt(lambda: result.to_frame(columns="lift")),
            "collection_summary": attempt(
                lambda: result.readout().to_frame(backend="polars", columns="summary")
            ),
            "saved_json": attempt(lambda: result.readout().model_dump_json()),
            "unknown_view": attempt(lambda: result.readout(View.overall(population="triggered"))),
            "row_text": [str(row) for row in result.readout()],
            "collection_text": str(result.readout()).splitlines(),
        }

    return {
        "unavailable": analyze(
            _unavailable_frame(), metrics=UNAVAILABLE_KINDS, reading={"then": frames}
        ),
        "nothing_selected": analyze(
            table(BASE), metrics=KINDS, reading={"run_options": {"metrics": []}, "then": frames}
        ),
    }


@call("render.text", "render brief and full, and print: available, unavailable, clustered")
def _() -> Any:
    def texts(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            "brief": brief(result),
            "full": brief(result, audience="full"),
            "default": render(result).splitlines(),
            "printed": printed(result),
            "unknown_audience": attempt(lambda: render(result, "everyone")),
        }

    def rendered(frame: Any, **binding: Any) -> Any:
        return analyze(frame, reading={"then": texts}, **binding)["then"]

    return {
        "planned": rendered(table(BASE), metrics=KINDS, plan=PLAN, design=INDEPENDENT),
        "unavailable": rendered(_unavailable_frame(), metrics=UNAVAILABLE_KINDS),
        "three_arms": rendered(
            table(population(arms=THREE_ARMS)), metrics=KINDS, plan=AnalysisPlan(primary="aov")
        ),
        "clustered": rendered(table(clustered(19)), metrics=KINDS, cluster="store"),
        "one_sided_dense": rendered(
            dense_conversions(),
            metrics=[PURCHASED],
            plan=AnalysisPlan(primary="purchased", alternative="greater"),
        ),
        "skipped_values": rendered(
            table(holes(4)), metrics=[MetricSpec(name="revenue", missing="skip"), CONVERTED]
        ),
        "not_a_result": attempt(lambda: render("result")),
    }


@call("render.row_methods", "Row methods: p_value, stat_sig, sides, require_lift, reintervalize")
def _() -> Any:
    def methods(experiment: Any, reader: Any, result: Any) -> Any:
        out = {}
        for row in result.readout():
            out[f"{row.metric}:{row.group_id}"] = {
                "p_value": attempt(row.p_value),
                "stat_sig": attempt(row.stat_sig),
                "decision_available": attempt(row.decision_available),
                "rejection_side": attempt(row.rejection_side),
                "metric_rejection_side": attempt(row.metric_rejection_side),
                "control_sign": attempt(row.control_sign),
                "require_lift": attempt(row.require_lift),
                "reason": attempt(lambda row=row: row.reason),
                "excludes_zero": attempt(lambda row=row: row.lift.excludes(0.0)),
                "excludes_point": attempt(lambda row=row: row.lift.excludes(row.lift.value)),
                **{
                    f"reintervalize_{alpha}": attempt(
                        lambda row=row, alpha=alpha: row.reintervalize(alpha)
                    )
                    for alpha in (0.01, 0.05, 0.2)
                },
                "reintervalize_0": attempt(lambda row=row: row.reintervalize(0.0)),
            }
        return out

    frame = _unavailable_frame().with_columns(pl.col("orders").alias("bottom"))
    kinds = [*UNAVAILABLE_KINDS, AOV]
    return {
        "two_sided": analyze(frame, metrics=kinds, reading={"then": methods})["then"],
        "planned_split": analyze(
            frame,
            metrics=kinds,
            plan=AnalysisPlan(primary=("revenue", "aov"), alpha=0.1),
            reading={"then": methods},
        )["then"],
        "less": analyze(
            frame,
            metrics=[MetricSpec(name="revenue"), MetricSpec(name="signed")],
            plan=AnalysisPlan(primary=("revenue", "signed"), alternative="less"),
            reading={"then": methods},
        )["then"],
        "clustered": analyze(
            table(clustered()), metrics=KINDS, cluster="store", reading={"then": methods}
        )["then"],
        "dense_conversion": analyze(
            dense_conversions(), metrics=[PURCHASED], reading={"then": methods}
        )["then"],
    }


# --------------------------------------------------------------------------------------
# State between calls: a moments file read back, and a result restored from a copy
# --------------------------------------------------------------------------------------


@call("state.moments_round_trips", "A moments file read three times; re-export is refused")
def _() -> Any:
    experiment, reader = bind(table(BASE), metrics=KINDS, plan=PLAN, design=INDEPENDENT)
    with reader:
        rows = exported_moments(experiment, reader)
    steps: dict[str, Any] = {"exported_rows": rows}
    for step in ("first", "second", "third"):
        experiment, reader = from_moments(rows, metrics=KINDS, design=INDEPENDENT, plan=PLAN)
        steps[step] = {
            "experiment_hash": attempt(experiment.hash),
            "read": read(
                experiment,
                reader,
                then=lambda e, r, result: attempt(lambda e=e, r=r: exported_moments(e, r)),
            ),
        }
        rows = [dict(row) for row in pl.DataFrame(rows).to_dicts()]
    return steps


@call("state.definitions_artifact_moments", "Definitions to an artifact to a moments file and on")
def _() -> Any:
    def adopted_step(adopted: Any, adopted_reader: Any) -> Any:
        rows = exported_moments(adopted, adopted_reader)
        last, last_reader = from_moments(rows, metrics=KINDS, control="control", plan=PLAN)
        return {
            "artifact": read(adopted, adopted_reader, close=False),
            "carried_rows": rows,
            "moments": read(
                last,
                last_reader,
                then=lambda e, r, result: attempt(lambda: exported_moments(e, r)),
            ),
        }

    def body(experiment: Any, reader: Any, connection: Any) -> Any:
        first = read(experiment, reader, close=False)
        return {
            "definitions": first,
            **through_artifact(adopted_step, experiment, reader, connection),
        }

    return through_definitions(body)


def _moment_rows() -> list[dict[str, Any]]:
    experiment, reader = bind(table(BASE), metrics=KINDS, plan=PLAN)
    with reader:
        return exported_moments(experiment, reader)


def _edited(change: Callable[[list[dict[str, Any]]], Any], **binding: Any) -> Any:
    rows = copy.deepcopy(_moment_rows())
    replaced = change(rows)
    options = {"metrics": KINDS, "control": "control", **binding}
    return attempt(lambda: read(*from_moments(rows if replaced is None else replaced, **options)))


def _set(rows: list[dict[str, Any]], key: str, value: Any, metric: str = "revenue") -> None:
    for row in rows:
        if row["metric"] == metric:
            row[key] = value


@call("state.moments_edited", "A moments file that was edited, cut, reordered or re-declared")
def _() -> Any:
    return {
        "unchanged": _edited(lambda rows: None),
        "reordered_rows": _edited(lambda rows: rows[::-1]),
        "value_changed": _edited(lambda rows: _set(rows, "ref_y", 30.0)),
        "count_changed": _edited(lambda rows: _set(rows, "n", 61)),
        "format_13": _edited(lambda rows: [{**row, "moments_format": 13} for row in rows]),
        "format_14": _edited(lambda rows: [{**row, "moments_format": 14} for row in rows]),
        "format_8": _edited(lambda rows: [{**row, "moments_format": 8} for row in rows]),
        "format_missing": _edited(
            lambda rows: [{k: v for k, v in row.items() if k != "moments_format"} for row in rows]
        ),
        "plan_removed": _edited(lambda rows: [{**row, "decision_plan": None} for row in rows]),
        "plan_garbled": _edited(lambda rows: [{**row, "decision_plan": "{}"} for row in rows]),
        "identity_removed": _edited(
            lambda rows: [{**row, "source_identity": None} for row in rows]
        ),
        "metric_dropped": _edited(lambda rows: [row for row in rows if row["metric"] != "aov"]),
        "control_rows_dropped": _edited(
            lambda rows: [row for row in rows if row["group_id"] != "control"]
        ),
        "duplicate_row": _edited(lambda rows: [*rows, rows[0]]),
        "negative_sum_of_squares": _edited(lambda rows: _set(rows, "cy2", -1.0)),
        "nonzero_centered_sum": _edited(lambda rows: _set(rows, "cy1", 5.0)),
        "nan_moment": _edited(lambda rows: _set(rows, "cy2", math.nan)),
        "denominator_removed": _edited(lambda rows: _set(rows, "ref_den", None, "aov")),
        "third_moment_removed": _edited(lambda rows: _set(rows, "cden3", None, "aov")),
        "successes_removed": _edited(lambda rows: _set(rows, "successes", None, "converted")),
        "successes_inconsistent": _edited(lambda rows: _set(rows, "successes", 5, "converted")),
        "other_experiment_id": _edited(lambda rows: _set(rows, "experiment_id", "other")),
        "no_rows": _edited(lambda rows: []),
    }


@call("state.moments_redeclared", "A moments file read with other metrics, control, plan or design")
def _() -> Any:
    return {
        "metric_subset": _edited(lambda rows: None, metrics=[REVENUE]),
        "metric_missing_from_file": _edited(
            lambda rows: None, metrics=[*KINDS, MetricSpec(name="visits")]
        ),
        "type_changed": _edited(
            lambda rows: None, metrics=[MetricSpec(name="revenue"), MetricSpec(name="converted")]
        ),
        "ratio_as_mean": _edited(lambda rows: None, metrics=[MetricSpec(name="aov")]),
        "bare_names": _edited(lambda rows: None, metrics=["revenue"]),
        "mapping": _edited(
            lambda rows: None, metrics={"revenue": "mean", "converted": "conversion"}
        ),
        "other_control": _edited(lambda rows: None, control="treatment"),
        "unknown_control": _edited(lambda rows: None, control="holdout"),
        "plan_changed": _edited(lambda rows: None, plan=AnalysisPlan(primary="aov", alpha=0.1)),
        "experiment_id_declared": _edited(lambda rows: None, experiment_id="frame"),
        "experiment_id_other": _edited(lambda rows: None, experiment_id="elsewhere"),
        "rows_not_mappings": attempt(
            lambda: from_moments([1, 2], metrics=KINDS, control="control")
        ),
        "rows_as_frame": attempt(
            lambda: read(
                *from_moments(pl.DataFrame(_moment_rows()), metrics=KINDS, control="control")
            )
        ),
    }


@call("state.result_copies", "A result pickled and deep-copied: what it keeps and what it refuses")
def _() -> Any:
    from increment.tables import readout_table

    experiment, reader = bind(table(BASE), metrics=KINDS, plan=PLAN)
    with reader:
        result = run(experiment, reader, run_id="run-fixed-0002")
    restored = pickle.loads(pickle.dumps(result))
    copied = copy.deepcopy(result)

    def kept(value: Any) -> Any:
        return {
            "readout": attempt(lambda: value.readout().to_frame(backend="polars")),
            "frame": attempt(lambda: value.to_frame(backend="polars")),
            "effects": attempt(lambda: value.effects),
            "decisions": attempt(lambda: value.decisions),
            "brief": attempt(lambda: brief(value)),
            "table": attempt(lambda: table_parts(readout_table(value))),
        }

    refusal = None
    try:
        from_frame(
            table(BASE),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=["orders"],
        )
    except CodedError as error:
        refusal = error
    return {
        "live": kept(result),
        "pickled": kept(restored),
        "deep_copied": kept(copied),
        "experiment_hash": experiment.hash(),
        "refusal_pickled": attempt(lambda: raised(pickle.loads(pickle.dumps(refusal)))),
        "refusal_deep_copied": attempt(lambda: raised(copy.deepcopy(refusal))),
    }


# --------------------------------------------------------------------------------------
# Combinations with other units: one call for each documented combination
# --------------------------------------------------------------------------------------


@call("combo.cuped", "With cuped: one pre-period covariate on a mean and on a ratio")
def _() -> Any:
    adjusted = Method.cuped(covariates="baseline")
    return analyze(
        table(BASE),
        metrics=[
            MetricSpec(name="revenue", decision_method=adjusted, preferred_direction="increase"),
            MetricSpec(
                name="aov",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="baseline", kind="continuous")
                ),
            ),
            MetricSpec(name="raw_revenue", value_column="revenue"),
        ],
        plan=AnalysisPlan(primary="revenue"),
    )


@call("combo.winsor_fixed", "With winsor: a fixed upper cap on a mean")
def _() -> Any:
    return analyze(
        table(BASE),
        metrics=[
            MetricSpec(name="revenue", winsorization={"upper_value": 30.0}),
            MetricSpec(name="uncapped", value_column="revenue"),
        ],
    )


@call("combo.conversion_exact", "With conversion-exact: small counts, zero and saturated arms")
def _() -> Any:
    def flags(control: int, treatment: int, size: int = 40) -> Any:
        frame = arms_of(
            [1] * control + [0] * (size - control),
            [1] * treatment + [0] * (size - treatment),
            "flag",
        )
        return analyze(frame, metrics=[MetricSpec(name="flag", type="conversion")])

    return {
        "small_counts": flags(6, 13),
        "zero_control": flags(0, 9),
        "zero_treatment": flags(9, 0),
        "both_zero": flags(0, 0),
        "both_saturated": flags(40, 40),
        "one_unit_arms": flags(1, 0, 1),
    }


@call("combo.segments", "With segments: a breakdown by country beside the overall view")
def _() -> Any:
    from increment.evidence import BreakoutIdentity

    experiment, reader = bind(table(BASE), metrics=KINDS, breakouts=["country"])
    by_country = View.breakout((BreakoutIdentity("country", None),))
    declared = experiment.with_views(by_country)
    return scrub(
        {
            "overall": read(declared, reader, view=View.overall(), close=False),
            "by_country": read(declared, reader, view=by_country),
        },
        digests=False,
    )


@call("combo.days", "With days: a panel's daily lift view beside the overall view")
def _() -> Any:
    panel = as_panel(BASE, 2).with_columns(exposed=pl.lit(dt.date(2025, 1, 1)))
    experiment, reader = bind_panel(panel, exposure_date="exposed", observation_end="2025-01-02")
    daily = View.daily()
    declared = experiment.with_views(daily)
    return scrub(
        {
            "overall": read(declared, reader, view=View.overall(), close=False),
            "daily": read(declared, reader, view=daily),
        },
        digests=False,
    )


@call("combo.prior", "With bayesian: a Normal prior on a mean, a ratio and a dense conversion")
def _() -> Any:
    from increment.estimators import Normal

    prior = Normal(mu=0.0, sigma=0.2)
    return {
        "metric_prior": analyze(
            table(BASE),
            metrics=[
                MetricSpec(name="revenue", prior=prior, preferred_direction="increase"),
                MetricSpec(
                    name="aov", type="ratio", numerator="revenue", denominator="orders", prior=prior
                ),
            ],
        ),
        "run_prior": analyze(table(BASE), metrics=KINDS, reading={"run_options": {"prior": prior}}),
        "dense_conversion": analyze(
            dense_conversions(), metrics=[PURCHASED], reading={"run_options": {"prior": prior}}
        ),
        "clustered": analyze(
            table(clustered()),
            metrics=[REVENUE],
            cluster="store",
            reading={"run_options": {"prior": prior}},
        ),
    }


@call("combo.quantile", "With quantile: a median beside a mean of the same column")
def _() -> Any:
    return analyze(
        table(BASE),
        metrics=[
            MetricSpec(
                name="median_revenue", type="quantile", quantile=0.5, value_column="revenue"
            ),
            REVENUE,
        ],
    )


@call("combo.assignment_checks", "With srm-health: unit counts, the allocation check, health")
def _() -> Any:
    from increment.workflows import health_check, srm, unit_counts

    def checks(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            "unit_counts": attempt(lambda: unit_counts(experiment, reader)),
            "srm": attempt(lambda: srm(experiment, reader)),
            "srm_fixed": attempt(lambda: srm(experiment, reader, inference="fixed", alpha=0.01)),
            "health": attempt(lambda: health_check(experiment, reader).checks),
        }

    lopsided = [
        row
        for index, row in enumerate(population(200))
        if row["arm"] == "control" or index % 4 == 1
    ]
    return {
        "balanced": analyze(
            table(BASE), metrics=KINDS, design=INDEPENDENT, reading={"then": checks}
        ),
        "undeclared": analyze(table(BASE), metrics=KINDS, reading={"then": checks}),
        "lopsided": analyze(
            table(lopsided),
            metrics=KINDS,
            design=INDEPENDENT,
            plan=AnalysisPlan(primary="revenue"),
            reading={"then": checks},
        ),
        "clustered": analyze(
            table(clustered()),
            metrics=KINDS,
            design=INDEPENDENT,
            cluster="store",
            reading={"then": checks},
        ),
    }


@call("combo.planning_baseline", "With planning: the baseline a summary frame gives each kind")
def _() -> Any:
    from increment.workflows import planning_baseline

    def baselines(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            name: attempt(lambda name=name: planning_baseline(experiment, reader, name))
            for name in KIND_NAMES
        }

    return {
        "units": analyze(table(BASE), metrics=KINDS, reading={"then": baselines})["then"],
        "clustered": analyze(
            table(clustered()), metrics=KINDS, cluster="store", reading={"then": baselines}
        )["then"],
    }


def runnable_parts(methods: Mapping[str, Any]) -> dict[str, Any]:
    """Each method's ``Runnable`` with its static refusals as recorded errors."""
    return {
        name: {
            "static_refusals": [raised(error) for error in entry.static_refusals],
            "deferred_checks": entry.deferred_checks,
            "unknown": entry.unknown,
        }
        for name, entry in methods.items()
    }


@call("combo.specification", "With specification: runnable() and the experiment's own fields")
def _() -> Any:
    experiment, reader = bind(table(BASE), metrics=KINDS, plan=PLAN, design=INDEPENDENT)
    return {
        "hash": experiment.hash(),
        "views": experiment.views,
        "runnable": {
            name: attempt(lambda name=name: runnable_parts(increment.runnable(experiment, name)))
            for name in KIND_NAMES
        },
        "runnable_unknown": attempt(lambda: increment.runnable(experiment, "nope")),
        "available_metrics": attempt(
            lambda: increment.workflows.available_metrics(experiment, reader)
        ),
        "metrics": attempt(lambda: increment.workflows.metrics(experiment, reader)),
        "compiled_plan": attempt(
            lambda: increment.workflows.compiled_decision_plan(experiment, reader)
        ),
    }


@call("combo.results_store", "With saved-runs: a run saved to a Parquet store and reopened")
def _() -> Any:
    from increment.store import ParquetResultsStore

    experiment, reader = bind(table(BASE), metrics=KINDS, plan=PLAN, experiment_id="saved")
    with tempfile.TemporaryDirectory() as directory, reader:
        store = ParquetResultsStore(directory)
        result = run(experiment, reader, results_store=store, run_id="run-fixed-0003")
        handle = store.open_run(
            result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
        )
        reopened = increment.RunResult.from_handle(handle, registration=experiment.registration)
        return {
            "live": attempt(lambda: result.to_frame(backend="polars")),
            "reopened": attempt(lambda: reopened.to_frame(backend="polars")),
            "reopened_readout": attempt(lambda: reopened.readout()),
            "reopened_decisions": attempt(lambda: reopened.decisions),
            "same_run_id_again": attempt(
                lambda: run(experiment, reader, results_store=store, run_id="run-fixed-0003")
            ),
        }


# --------------------------------------------------------------------------------------
# Refusals, grouped
# --------------------------------------------------------------------------------------


@call("refuse.declarations", "Metric, plan and design declarations that do not fit together")
def _() -> Any:
    frame = table(BASE)
    ratio = {"type": "ratio", "numerator": "revenue", "denominator": "orders"}
    return {
        "ratio_without_denominator": attempt(
            lambda: MetricSpec(name="x", type="ratio", numerator="revenue")
        ),
        "ratio_without_numerator": attempt(
            lambda: MetricSpec(name="x", type="ratio", denominator="orders")
        ),
        "ratio_with_value_column": attempt(
            lambda: MetricSpec(name="x", value_column="revenue", **ratio)
        ),
        "mean_with_numerator": attempt(lambda: MetricSpec(name="x", numerator="revenue")),
        "conversion_with_denominator": attempt(
            lambda: MetricSpec(name="x", type="conversion", denominator="orders")
        ),
        "quantile_without_level": attempt(lambda: MetricSpec(name="x", type="quantile")),
        "mean_with_quantile": attempt(lambda: MetricSpec(name="x", quantile=0.5)),
        "unknown_type": attempt(lambda: MetricSpec(name="x", type="total")),
        "empty_name": attempt(lambda: MetricSpec(name="")),
        "unknown_direction": attempt(lambda: MetricSpec(name="x", preferred_direction="up")),
        "unknown_keyword": attempt(lambda: MetricSpec(name="x", covariate="baseline")),
        "duplicate_metric_names": analyze(frame, metrics=[REVENUE, MetricSpec(name="revenue")]),
        "duplicate_bare_names": analyze(frame, metrics=["revenue", "revenue"]),
        "no_metrics": analyze(frame, metrics=[]),
        "empty_mapping": analyze(frame, metrics={}),
        "mapping_unknown_type": analyze(frame, metrics={"revenue": "average"}),
        "mapping_ratio": analyze(frame, metrics={"revenue": "ratio"}),
        "control_and_design": analyze(frame, metrics=[REVENUE], control="control", design=HALF),
        "neither_control_nor_design": analyze(frame, metrics=[REVENUE], control=None),
        "plan_unknown_primary": analyze(
            frame, metrics=[REVENUE], plan=AnalysisPlan(primary="profit")
        ),
        "plan_unknown_guardrail": analyze(
            frame,
            metrics=[REVENUE],
            plan=AnalysisPlan(
                primary="revenue", guardrails=(ExperimentMetric(metric="aov", margin=0.1),)
            ),
        ),
        "guardrail_without_direction": analyze(
            frame,
            metrics=[REVENUE, MetricSpec(name="visits")],
            plan=AnalysisPlan(
                primary="revenue", guardrails=(ExperimentMetric(metric="visits", margin=0.1),)
            ),
        ),
        "guardrail_neutral_direction": analyze(
            frame,
            metrics=[REVENUE, MetricSpec(name="visits", preferred_direction="neutral")],
            plan=AnalysisPlan(
                primary="revenue", guardrails=(ExperimentMetric(metric="visits", margin=0.1),)
            ),
        ),
        "margin_not_positive": attempt(lambda: ExperimentMetric(metric="aov", margin=0.0)),
        "margin_infinite": attempt(lambda: ExperimentMetric(metric="aov", margin_abs=math.inf)),
        "control_not_in_allocation": attempt(
            lambda: Randomized(control_group="control", allocation={"a": 0.5, "b": 0.5})
        ),
        "allocation_negative": attempt(
            lambda: Randomized(
                control_group="control", allocation={"control": -0.5, "treatment": 1.5}
            )
        ),
        "allocation_zero_share": attempt(
            lambda: Randomized(
                control_group="control", allocation={"control": 0.0, "treatment": 1.0}
            )
        ),
        "allocation_single_arm": attempt(
            lambda: Randomized(control_group="control", allocation={"control": 1.0})
        ),
        "allocation_empty": attempt(lambda: Randomized(control_group="control", allocation={})),
        "unknown_scheme": attempt(
            lambda: Randomized(control_group="control", allocation_scheme="coin")
        ),
        "scheme_without_allocation": analyze(
            frame,
            metrics=[REVENUE],
            design=Randomized(control_group="control", allocation_scheme="independent"),
        ),
        "empty_control": attempt(lambda: Randomized(control_group="")),
        "empty_experiment_id": analyze(frame, metrics=[REVENUE], experiment_id=""),
        "q_out_of_range": attempt(lambda: AnalysisPlan(primary="revenue", q=1.0)),
        "plan_unknown_keyword": attempt(lambda: AnalysisPlan(primary="revenue", power=0.8)),
    }


@call(
    "refuse.columns_and_domains",
    "Columns that are missing, shared, or hold values outside a domain",
)
def _() -> Any:
    frame = table(BASE)

    def flagged(value: Callable[[int, Mapping[str, Any]], Any], **schema: Any) -> Any:
        return analyze(
            table(with_column(BASE, "flag", value), **schema),
            metrics=[MetricSpec(name="flag", type="conversion")],
        )

    def labelled(value: Callable[[int, Mapping[str, Any]], Any]) -> Any:
        return analyze(table(with_column(BASE, "arm", value)), metrics=[REVENUE])

    return {
        "metric_column_missing": analyze(frame, metrics=[MetricSpec(name="profit")]),
        "value_column_missing": analyze(
            frame, metrics=[MetricSpec(name="revenue", value_column="profit")]
        ),
        "numerator_missing": analyze(
            frame,
            metrics=[MetricSpec(name="x", type="ratio", numerator="profit", denominator="orders")],
        ),
        "denominator_missing": analyze(
            frame,
            metrics=[MetricSpec(name="x", type="ratio", numerator="revenue", denominator="items")],
        ),
        "unit_column_missing": analyze(frame, metrics=[REVENUE], unit="user"),
        "group_column_missing": analyze(frame, metrics=[REVENUE], group="variant"),
        "several_missing": analyze(
            frame, metrics=[MetricSpec(name="profit")], unit="user", group="variant"
        ),
        "unit_is_group": units_in_order(analyze(frame, metrics=[REVENUE], unit="arm")),
        "metric_is_unit": analyze(frame, metrics=[MetricSpec(name="unit")]),
        "metric_is_group": analyze(frame, metrics=[MetricSpec(name="arm")]),
        "metric_name_is_other_column": analyze(
            frame, metrics=[MetricSpec(name="orders", value_column="revenue")]
        ),
        "ratio_same_column_twice": analyze(
            frame,
            metrics=[
                MetricSpec(name="x", type="ratio", numerator="revenue", denominator="revenue")
            ],
        ),
        "conversion_integer_two": flagged(lambda index, _: index % 3),
        "conversion_float_half": flagged(lambda index, _: 0.5 * (index % 3)),
        "conversion_negative": flagged(lambda index, _: -(index % 2)),
        "conversion_float_zero_one": flagged(lambda index, _: float(index % 2)),
        "conversion_boolean": flagged(lambda index, _: index % 2 == 0),
        "conversion_strings": flagged(lambda index, _: "yes" if index % 2 else "no"),
        "conversion_numeric_strings": flagged(lambda index, _: str(index % 2)),
        "conversion_all_one": flagged(lambda *_: 1),
        "reserved_unassigned": labelled(
            lambda _, row: "(unassigned)" if row["arm"] == "treatment" else "control"
        ),
        "reserved_mixed": labelled(
            lambda _, row: "(mixed assignment)" if row["arm"] == "treatment" else "control"
        ),
        "labels_collide": analyze(
            pd.DataFrame(with_column(BASE, "arm", lambda index, _: (0, 1, "1")[index % 3])),
            metrics=[REVENUE],
            control=0,
        ),
        "control_absent": analyze(frame, metrics=[REVENUE], control="holdout"),
        "control_only": analyze(
            table([row for row in BASE if row["arm"] == "control"]), metrics=[REVENUE]
        ),
        "list_column_metric": analyze(
            table(with_column(BASE, "listed", lambda _, row: [row["revenue"]])),
            metrics=[MetricSpec(name="listed")],
        ),
        "date_group": analyze(
            table(
                with_column(
                    BASE, "arm", lambda _, row: dt.date(2025, 1, 1 + (row["arm"] == "treatment"))
                )
            ),
            metrics=[REVENUE],
            control=dt.date(2025, 1, 1),
        ),
        "float_group": analyze(
            table(with_column(BASE, "arm", lambda _, row: 0.5 + (row["arm"] == "treatment"))),
            metrics=[REVENUE],
            control=0.5,
        ),
        "no_rows": analyze(frame.head(0), metrics=[REVENUE]),
        "no_columns": analyze(pl.DataFrame(), metrics=[REVENUE]),
    }


@call(
    "refuse.unsupported_options", "Options the summary path or a clustered analysis does not serve"
)
def _() -> Any:
    from increment.estimators import Normal

    frame, grouped = table(BASE), table(clustered())
    cuped = MetricSpec(name="revenue", decision_method=Method.cuped(covariates="baseline"))
    return {
        "window_days": analyze(frame, metrics=[MetricSpec(name="revenue", window_days=7)]),
        "window_days_ratio": analyze(
            frame,
            metrics=[
                MetricSpec(
                    name="x", type="ratio", numerator="revenue", denominator="orders", window_days=7
                )
            ],
        ),
        "retention": analyze(
            frame, metrics=[MetricSpec(name="converted", type="retention", threshold_days=7)]
        ),
        "retention_band": analyze(
            frame, metrics=[MetricSpec(name="converted", type="retention", threshold_days=(7, 14))]
        ),
        "threshold_on_mean": attempt(lambda: MetricSpec(name="revenue", threshold_days=7)),
        "winsor_on_ratio": attempt(
            lambda: MetricSpec(
                name="x",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                winsorization={"upper_value": 5.0},
            )
        ),
        "winsor_on_conversion": attempt(
            lambda: MetricSpec(
                name="converted", type="conversion", winsorization={"upper_value": 1.0}
            )
        ),
        "uptake_without_encouragement": analyze(frame, metrics=[REVENUE], uptake="converted"),
        "exposure_date_without_plan": analyze(
            frame.with_columns(day=pl.lit(1)), metrics=[REVENUE], exposure_date="day"
        ),
        "cluster_with_cuped": analyze(grouped, metrics=[cuped], cluster="store"),
        "cluster_with_prior": analyze(
            grouped,
            metrics=[MetricSpec(name="revenue", prior=Normal(mu=0.0, sigma=0.2))],
            cluster="store",
        ),
        "cluster_with_quantile": analyze(
            grouped,
            metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)],
            cluster="store",
        ),
        "cluster_with_finite_sample": analyze(
            grouped,
            metrics=[
                MetricSpec(
                    name="converted",
                    type="conversion",
                    decision_method=Method.unadjusted(conversion_inference="finite_sample"),
                )
            ],
            cluster="store",
        ),
        "cluster_with_breakouts": analyze(
            grouped, metrics=[REVENUE], cluster="store", breakouts=["country"]
        ),
        "cluster_with_winsor_percentile": analyze(
            grouped,
            metrics=[MetricSpec(name="revenue", winsorization={"upper_percentile": 0.9})],
            cluster="store",
        ),
        "cluster_with_winsor_fixed": analyze(
            grouped,
            metrics=[MetricSpec(name="revenue", winsorization={"upper_value": 30.0})],
            cluster="store",
        ),
        "cluster_sequential": analyze(
            grouped.with_columns(day=pl.lit(1)),
            metrics=[MetricSpec(name="revenue")],
            cluster="store",
            design=HALF,
            exposure_date="day",
            plan=AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")),
        ),
        "breakout_column_missing": analyze(frame, metrics=[REVENUE], breakouts=["region"]),
        "observational_method": attempt(
            lambda: analyze(
                frame,
                metrics=[REVENUE],
                reading={"run_options": {"decision_method": Method(name="iptw")}},
            )
        ),
        "prior_wrong_type": analyze(
            frame, metrics=[REVENUE], reading={"run_options": {"prior": 0.2}}
        ),
    }


@call("refuse.argument_types", "Arguments of the wrong type, and required ones left out")
def _() -> Any:
    frame = table(BASE)
    options = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "control": "control",
        "metrics": [REVENUE],
    }

    def without(key: str) -> Any:
        return accepted(lambda: from_frame(frame, **{k: v for k, v in options.items() if k != key}))

    def having(**change: Any) -> Any:
        return accepted(lambda: from_frame(frame, **{**options, **change}))

    experiment, reader = bind(frame, metrics=[REVENUE])
    return {
        "frame_none": accepted(lambda: from_frame(None, **options)),
        "frame_lazy": accepted(lambda: from_frame(frame.lazy(), **options)),
        "frame_list_of_rows": accepted(lambda: from_frame(BASE, **options)),
        "frame_dict_of_columns": accepted(
            lambda: from_frame(frame.to_dict(as_series=False), **options)
        ),
        "frame_numpy": accepted(lambda: from_frame(frame.select("revenue").to_numpy(), **options)),
        "frame_series": accepted(lambda: from_frame(frame["revenue"], **options)),
        **{
            f"without_{key}": without(key)
            for key in ("shape", "unit", "group", "control", "metrics")
        },
        "unit_none": having(unit=None),
        "unit_integer": having(unit=0),
        "unit_list": having(unit=["unit"]),
        "group_none": having(group=None),
        "metrics_none": having(metrics=None),
        "metrics_integer": having(metrics=3),
        "metrics_list_of_integers": having(metrics=[1, 2]),
        "metrics_list_of_dicts": having(metrics=[{"name": "revenue"}]),
        "metrics_mapping_to_spec": having(metrics={"revenue": REVENUE}),
        "plan_dict": having(plan={"primary": "revenue"}),
        "plan_string": having(plan="revenue"),
        "design_string": having(control=None, design="randomized"),
        "design_dict": having(control=None, design={"control_group": "control"}),
        "control_list": having(control=["control"]),
        "control_none": having(control=None),
        "cluster_integer": having(cluster=3),
        "experiment_id_integer": having(experiment_id=7),
        "on_unassigned_boolean": having(on_unassigned=True),
        "breakouts_string": having(breakouts="country"),
        "unknown_keyword": having(covariates=["baseline"]),
        "positional_unit": accepted(lambda: from_frame(frame, "unit", **options)),
        "metric_spec_positional": attempt(lambda: MetricSpec("revenue")),
        "metric_name_integer": attempt(lambda: MetricSpec(name=7)),
        "run_experiment_none": accepted(lambda: run(None, reader)),
        "run_unknown_keyword": accepted(lambda: run(experiment, reader, alpha=0.1)),
        "run_metrics_integer": accepted(lambda: run(experiment, reader, metrics=3)),
        "run_views_single": accepted(lambda: run(experiment, reader, views=View.overall())),
        "run_decision_method_string": accepted(
            lambda: run(experiment, reader, decision_method="unadjusted")
        ),
        "run_sensitivity_not_a_sequence": accepted(
            lambda: run(experiment, reader, sensitivity_methods=Method.unadjusted(name="again"))
        ),
        "run_id_integer": accepted(lambda: run(experiment, reader, run_id=7)),
        "render_none": attempt(lambda: render(None)),
        "to_frame_not_rows": attempt(lambda: to_frame([1, 2, 3])),
        "to_frame_none": attempt(lambda: to_frame(None)),
    }


# --------------------------------------------------------------------------------------
# The documented low-level functions of ``increment.estimation`` that the plain path is
# built from: reached directly, with inputs ``run`` never passes them.
# --------------------------------------------------------------------------------------


def _moments_and_metrics(**binding: Any) -> tuple[list[dict[str, Any]], list[Any]]:
    """Exported moment rows of the base population and the source's declared metrics."""
    experiment, reader = bind(table(BASE), metrics=KINDS, **binding)
    with reader:
        return exported_moments(experiment, reader), increment.workflows.metrics(experiment, reader)


def _lift(
    summary: Any = None, metrics: Any = None, control: str = "control", **options: Any
) -> Any:
    from increment.estimation import estimate_lift

    rows, declared = _moments_and_metrics()
    return attempt(
        lambda: estimate_lift(
            declared if metrics is None else metrics,
            rows if summary is None else summary(rows),
            control,
            **options,
        )
    )


@call("lowlevel.estimate_lift_options", "estimation.estimate_lift on moment rows: every option")
def _() -> Any:
    return {
        "defaults": _lift(),
        "alpha_0.1": _lift(alpha=0.1),
        "greater": _lift(alternative="greater"),
        "less": _lift(alternative="less"),
        "null_lift_0.1": _lift(null_lift=0.1),
        "null_lift_negative_less": _lift(null_lift=-0.1, alternative="less"),
        "null_lift_greater": _lift(null_lift=0.1, alternative="greater"),
        "null_abs_1": _lift(null_abs=1.0),
        "null_abs_greater": _lift(null_abs=-1.0, alternative="greater"),
        "null_abs_less": _lift(null_abs=5.0, alternative="less"),
        "both_nulls": _lift(null_lift=0.1, null_abs=1.0),
        "preferred_direction": _lift(preferred_direction="decrease"),
        "named_method": _lift(methods=[Method.unadjusted(name="raw")]),
        "two_methods": _lift(
            methods=[Method.unadjusted(), Method.unadjusted(name="again")],
            method_roles={"naive": "decision", "again": "sensitivity"},
        ),
        "no_methods": _lift(methods=[]),
        "finite_sample": _lift(methods=[Method.unadjusted(conversion_inference="finite_sample")]),
        "treatment_as_control": _lift(control="treatment"),
        "summary_population": _lift(summary_population="assigned"),
        "polars_summary": _lift(summary=pl.DataFrame),
        "pandas_summary": _lift(summary=pd.DataFrame),
        "generator_summary": _lift(summary=iter),
        "metric_subset": _lift(metrics=_moments_and_metrics()[1][:1]),
    }


@call("lowlevel.estimate_lift_refusals", "estimation.estimate_lift: rows and options it refuses")
def _() -> Any:
    def changed(key: str, value: Any, metric: str = "revenue", group: str = "control") -> Any:
        def edit(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {**row, key: value} if (row["metric"], row["group_id"]) == (metric, group) else row
                for row in rows
            ]

        return _lift(summary=edit)

    def without(key: str) -> Any:
        return _lift(
            summary=lambda rows: [{k: v for k, v in row.items() if k != key} for row in rows]
        )

    return {
        "alpha_0": _lift(alpha=0.0),
        "alpha_1": _lift(alpha=1.0),
        "alpha_0.6_one_sided": _lift(alpha=0.6, alternative="greater"),
        "alternative_unknown": _lift(alternative="up"),
        "null_lift_minus_one": _lift(null_lift=-1.0),
        "null_lift_nan": _lift(null_lift=math.nan),
        "null_abs_infinite": _lift(null_abs=math.inf),
        "unknown_control": _lift(control="holdout"),
        "duplicate_method_names": _lift(methods=[Method.unadjusted(), Method.unadjusted()]),
        "observational_method": _lift(methods=[Method(name="iptw")]),
        "no_decision_method": _lift(
            methods=[Method.unadjusted()], method_roles={"naive": "sensitivity"}
        ),
        "cluster_declared": _lift(cluster="store"),
        "no_rows": _lift(summary=lambda rows: []),
        "duplicate_rows": _lift(summary=lambda rows: [*rows, rows[0]]),
        "control_rows_missing": _lift(
            summary=lambda rows: [row for row in rows if row["group_id"] != "control"]
        ),
        "one_metric_without_control": _lift(
            summary=lambda rows: [
                row for row in rows if (row["metric"], row["group_id"]) != ("aov", "control")
            ]
        ),
        "without_n": without("n"),
        "without_group_id": without("group_id"),
        "without_ref_y": without("ref_y"),
        "without_moments_format": without("moments_format"),
        "n_zero": changed("n", 0),
        "n_negative": changed("n", -5),
        "n_fractional": changed("n", 60.5),
        "n_none": changed("n", None),
        "n_text": changed("n", "sixty"),
        "n_boolean": changed("n", True),
        "n_one": changed("n", 1),
        "cy2_negative": changed("cy2", -1.0),
        "cy2_slightly_negative": changed("cy2", -1e-12),
        "cy2_infinite": changed("cy2", math.inf),
        "cy1_none": changed("cy1", None),
        "ref_y_text": changed("ref_y", "high"),
        "x_role_unknown": changed("x_role", "confounder"),
        "x_role_without_moments": changed("x_role", "covariate"),
        "denominator_on_mean": changed("ref_den", 2.0),
        "ratio_cross_too_large": changed("cyden", 1e9, "aov"),
        "ratio_cden2_negative": changed("cden2", -4.0, "aov"),
        "ratio_cden3_infinite": changed("cden3", math.inf, "aov"),
        "ratio_cden3_none": changed("cden3", None, "aov"),
        "successes_exceed_n": changed("successes", 61, "converted"),
        "successes_fractional": changed("successes", 29.5, "converted"),
        "raw_sum_columns": _lift(
            summary=lambda rows: [{**row, "sum_y": 1.0, "sum_y2": 2.0} for row in rows]
        ),
        "weighted_columns": _lift(summary=lambda rows: [{**row, "sum_w": 60.0} for row in rows]),
        "winsor_metadata": changed("winsor_upper_bound", 30.0),
        "winsor_metadata_complete": _lift(
            summary=lambda rows: [
                {**row, "winsor_upper_bound": 30.0, "winsor_n": row["n"], "winsor_n_upper": 3}
                if row["metric"] == "revenue"
                else row
                for row in rows
            ]
        ),
        "summary_not_rows": _lift(summary=lambda rows: 7),
    }


def _infer(**options: Any) -> Any:
    from increment.estimation import infer_lift

    settings = {
        "metric": "m",
        "group_id": "treatment",
        "method": "unadjusted",
        "log_rr": 0.1,
        "se_t": 0.03,
        "se_c": 0.04,
        "method_role": "decision",
        **options,
    }
    return attempt(lambda: infer_lift(**settings))


@call("lowlevel.infer_lift", "estimation.infer_lift: references, tails, nulls and its guards")
def _() -> Any:
    from increment.estimators import Normal

    return {
        "normal_reference": _infer(),
        "t_reference": _infer(dof=30.0),
        "welch_from_arm_sizes": _infer(arm_ns=(50, 60)),
        "welch_tiny_arms": _infer(arm_ns=(2, 2)),
        "infinite_dof": _infer(dof=math.inf),
        "cluster_count": _infer(dof=9.0, n_clusters=20),
        "greater": _infer(alternative="greater", dof=30.0),
        "less": _infer(alternative="less"),
        "null_lift": _infer(null_lift=0.05),
        "additive": _infer(abs_diff=1.0, abs_se=0.4),
        "additive_with_dof": _infer(dof=30.0, abs_diff=1.0, abs_se=0.4, abs_dof=28.0),
        "additive_null": _infer(abs_diff=1.0, abs_se=0.4, null_abs=0.5),
        "sensitivity_role": _infer(method_role="sensitivity"),
        "preferred_direction": _infer(preferred_direction="decrease"),
        "prior": _infer(prior=Normal(mu=0.0, sigma=0.1)),
        "prior_with_dof": _infer(prior=Normal(mu=0.0, sigma=0.1), dof=30.0),
        "prior_with_arm_sizes": _infer(prior=Normal(mu=0.0, sigma=0.1), arm_ns=(50, 60)),
        "large_decrease": _infer(log_rr=-40.0),
        "large_increase": _infer(log_rr=700.0),
        "increase_overflows": _infer(log_rr=710.0),
        "se_at_guard": _infer(se_t=0.3, se_c=0.4),
        "se_above_guard": _infer(se_t=0.31, se_c=0.4),
        "se_zero_both": _infer(se_t=0.0, se_c=0.0),
        "se_zero_one": _infer(se_t=0.0),
        "se_negative": _infer(se_t=-0.03),
        "se_nan": _infer(se_t=math.nan),
        "se_infinite": _infer(se_c=math.inf),
        "log_rr_nan": _infer(log_rr=math.nan),
        "alpha_0": _infer(alpha=0.0),
        "alpha_1": _infer(alpha=1.0),
        "alpha_0.6_one_sided": _infer(alpha=0.6, alternative="less"),
        "alternative_unknown": _infer(alternative="up"),
        "null_lift_minus_one": _infer(null_lift=-1.0),
        "null_lift_infinite": _infer(null_lift=math.inf),
        "null_abs_nan": _infer(null_abs=math.nan),
        "abs_diff_nan": _infer(abs_diff=math.nan, abs_se=0.4),
        "abs_se_zero": _infer(abs_diff=1.0, abs_se=0.0),
        "abs_se_infinite": _infer(abs_diff=1.0, abs_se=math.inf),
        "abs_dof_without_dof": _infer(abs_diff=1.0, abs_se=0.4, abs_dof=28.0),
        "abs_width_overflows": _infer(abs_diff=1.0, abs_se=1e308),
        "abs_bound_overflows": _infer(abs_diff=1.7e308, abs_se=1e307),
        "dof_zero": _infer(dof=0.0),
        "dof_negative": _infer(dof=-3.0),
        "arm_sizes_one": _infer(arm_ns=(1, 60)),
        "dof_and_arm_sizes": _infer(dof=30.0, arm_ns=(50, 60)),
    }


@call("lowlevel.student_t_tails", "infer_lift at extreme levels and degrees of freedom")
def _() -> Any:
    out: dict[str, Any] = {}
    dofs = (
        1e-300,
        1e-100,
        1e-16,
        1e-12,
        1e-9,
        1e-3,
        0.3,
        1.0,
        1.5,
        2.0,
        5.0,
        30.0,
        1e3,
        1e6,
        1e12,
        1e17,
    )
    alphas = (0.999, 0.9, 0.5, 0.05, 1e-6, 1e-12, 1e-30, 1e-100, 1e-300, 1e-310, 1e-320, 5e-324)
    for dof in dofs:
        for alpha in alphas:
            row = _infer(dof=dof, alpha=alpha, log_rr=0.0, se_t=1e-6, se_c=1e-6)
            out[f"dof_{dof}.alpha_{alpha}"] = (
                {"lb": row["lift"]["lb"], "ub": row["lift"]["ub"]} if "lift" in row else row
            )
    return out


def _arm(group: str, values: Sequence[float], denominators: Sequence[float] | None = None) -> Any:
    from increment.estimation import ArmStats

    sums: dict[str, Any] = {"sum_y": math.fsum(values), "sum_y2": math.fsum(v * v for v in values)}
    if denominators is not None:
        sums |= {
            "sum_den": math.fsum(denominators),
            "sum_den2": math.fsum(d * d for d in denominators),
            "sum_yden": math.fsum(v * d for v, d in zip(values, denominators, strict=True)),
        }
    return ArmStats.from_raw_sums(
        study_id="direct", metric="m", group_id=group, n=len(values), **sums
    )


@call("lowlevel.independent_mean", "estimation.infer_independent_mean on arms built from sums")
def _() -> Any:
    from increment.estimation import infer_independent_mean

    control = [8.0 + index % 5 for index in range(30)]
    treatment = [9.0 + index % 7 for index in range(24)]

    def mean(*arms: Any, **options: Any) -> Any:
        return attempt(lambda: infer_independent_mean(*arms, **options))

    return {
        "default": mean(_arm("control", control), _arm("treatment", treatment)),
        "alpha_0.1_greater": mean(
            _arm("control", control), _arm("treatment", treatment), alpha=0.1, alternative="greater"
        ),
        "less": mean(_arm("control", control), _arm("treatment", treatment), alternative="less"),
        "negative_means": mean(
            _arm("control", [-v for v in control]), _arm("treatment", [-v for v in treatment])
        ),
        "two_units_each": mean(_arm("control", [1.0, 2.0]), _arm("treatment", [2.0, 4.0])),
        "one_arm_constant": mean(_arm("control", [5.0] * 10), _arm("treatment", treatment)),
        "both_constant": mean(_arm("control", [5.0] * 10), _arm("treatment", [6.0] * 10)),
        "one_unit_arm": mean(_arm("control", [5.0]), _arm("treatment", treatment)),
        "ratio_arms": mean(
            _arm("control", control, [2.0] * 30), _arm("treatment", treatment, [2.0] * 24)
        ),
        "same_arm_twice": mean(_arm("control", control), _arm("control", control)),
        "alpha_0": mean(_arm("control", control), _arm("treatment", treatment), alpha=0.0),
        "alternative_unknown": mean(
            _arm("control", control), _arm("treatment", treatment), alternative="up"
        ),
        "not_arms": mean(control, treatment),
    }


@call("lowlevel.arm_stats", "ArmStats from raw sums, combined partitions and their moments")
def _() -> Any:
    from increment.estimation import ArmStats, ratio_moments

    values = [8.0 + index % 5 for index in range(30)]
    bottoms = [1.0 + index % 3 for index in range(30)]
    whole = _arm("control", values, bottoms)
    parts = [_arm("control", values[:12], bottoms[:12]), _arm("control", values[12:], bottoms[12:])]

    def moments(arm: Any) -> Any:
        return {
            "n": arm.n,
            "mean_y": attempt(arm.mean_y),
            "var_y": attempt(arm.var_y),
            "mean_den": attempt(arm.mean_den),
            "var_den": attempt(arm.var_den),
            "cov_yden": attempt(arm.cov_yden),
            "se_mean_den": attempt(arm.se_mean_den),
            "skew_den": attempt(arm.skew_den),
            "mean_x": attempt(arm.mean_x),
            "var_x": attempt(arm.var_x),
            "mean_d": attempt(arm.mean_d),
            "ratio_moments": attempt(lambda: ratio_moments(arm)),
            "summary": attempt(arm.to_summary),
        }

    def raw(**sums: Any) -> Any:
        settings = {"study_id": "direct", "metric": "m", "group_id": "control", "n": 4, **sums}
        return attempt(lambda: moments(ArmStats.from_raw_sums(**settings)))

    return {
        "whole": moments(whole),
        "whole_fields": whole,
        "combined": attempt(lambda: moments(ArmStats.combine(parts))),
        "combined_reversed": attempt(lambda: moments(ArmStats.combine(parts[::-1]))),
        "combined_relabelled": attempt(lambda: ArmStats.combine(parts, group_id="pooled").group_id),
        "combine_one": attempt(lambda: moments(ArmStats.combine(parts[:1]))),
        "combine_none": attempt(lambda: ArmStats.combine([])),
        "combine_other_group": attempt(
            lambda: ArmStats.combine([parts[0], _arm("treatment", values)])
        ),
        "combine_mixed_families": attempt(
            lambda: ArmStats.combine([parts[0], _arm("control", values)])
        ),
        "mean_only": moments(_arm("control", values)),
        "large_offset": moments(_arm("control", [1e9 + v for v in values], bottoms)),
        "one_unit": raw(n=1, sum_y=3.0, sum_y2=9.0),
        "constant": raw(sum_y=12.0, sum_y2=36.0),
        "negative_variance": raw(sum_y=12.0, sum_y2=30.0),
        "slightly_negative_variance": raw(sum_y=12.0, sum_y2=36.0 - 1e-12),
        "below_noise_floor": raw(sum_y=4e8, sum_y2=4e16 + 8.0),
        "infinite_sum": raw(sum_y=math.inf, sum_y2=1.0),
        "partial_denominator": raw(sum_y=12.0, sum_y2=40.0, sum_den=8.0),
        "cross_beyond_bound": raw(
            sum_y=12.0, sum_y2=40.0, sum_den=8.0, sum_den2=20.0, sum_yden=60.0
        ),
        "zero_units": raw(n=0, sum_y=0.0, sum_y2=0.0),
        "with_successes": raw(n=10, sum_y=4.0, sum_y2=4.0, successes=4),
        "successes_disagree": raw(n=10, sum_y=4.0, sum_y2=4.0, successes=5),
        "successes_not_binary": raw(n=10, sum_y=4.0, sum_y2=6.0, successes=4),
        "covariate_sums": raw(sum_y=12.0, sum_y2=40.0, sum_x=10.0, sum_x2=30.0, sum_xy=34.0),
    }


@call("lowlevel.variance_functions", "se_log_mean, stable_log_ratio and the variance models")
def _() -> Any:
    from increment.estimation import (
        MeanVarianceModel,
        RatioVarianceModel,
        se_log_mean,
        stable_log_ratio,
    )

    values = [8.0 + index % 5 for index in range(30)]
    bottoms = [1.0 + index % 3 for index in range(30)]
    mean_arm, ratio_arm = _arm("control", values), _arm("control", values, bottoms)

    def model(kind: Any, arm: Any) -> Any:
        return attempt(lambda: kind().log_mean_se(arm))

    return {
        "se_log_mean": attempt(lambda: se_log_mean(4.0, 10.0, 25.0)),
        "se_log_mean_zero_variance": attempt(lambda: se_log_mean(0.0, 10.0, 25.0)),
        "se_log_mean_huge": attempt(lambda: se_log_mean(1e308, 1e200, 2.0)),
        "se_log_mean_tiny": attempt(lambda: se_log_mean(5e-324, 1e300, 1e300)),
        "se_log_mean_overflow": attempt(lambda: se_log_mean(1e308, 5e-324, 1.0)),
        "se_log_mean_zero_mean": attempt(lambda: se_log_mean(4.0, 0.0, 25.0)),
        "se_log_mean_negative_mean": attempt(lambda: se_log_mean(4.0, -1.0, 25.0)),
        "se_log_mean_zero_n": attempt(lambda: se_log_mean(4.0, 10.0, 0.0)),
        "se_log_mean_negative_variance": attempt(lambda: se_log_mean(-4.0, 10.0, 25.0)),
        "log_ratio_close": attempt(lambda: stable_log_ratio(10.0, 10.000001)),
        "log_ratio_far": attempt(lambda: stable_log_ratio(10.0, 1000.0)),
        "log_ratio_halved": attempt(lambda: stable_log_ratio(10.0, 5.0)),
        "log_ratio_just_over_double": attempt(lambda: stable_log_ratio(10.0, 20.0000001)),
        "log_ratio_equal": attempt(lambda: stable_log_ratio(10.0, 10.0)),
        "log_ratio_zero_control": attempt(lambda: stable_log_ratio(0.0, 10.0)),
        "log_ratio_negative_treatment": attempt(lambda: stable_log_ratio(10.0, -1.0)),
        "mean_model": model(MeanVarianceModel, mean_arm),
        "mean_model_on_ratio_arm": model(MeanVarianceModel, ratio_arm),
        "ratio_model": model(RatioVarianceModel, ratio_arm),
        "ratio_model_on_mean_arm": model(RatioVarianceModel, mean_arm),
        "mean_model_constant": model(MeanVarianceModel, _arm("control", [5.0] * 10)),
        "mean_model_negative": model(MeanVarianceModel, _arm("control", [-v for v in values])),
        "ratio_model_constant_ratio": model(
            RatioVarianceModel, _arm("control", [2.0 * b for b in bottoms], bottoms)
        ),
        "ratio_model_negative_denominator": model(
            RatioVarianceModel, _arm("control", values, [-b for b in bottoms])
        ),
        "ratio_model_one_unit": model(RatioVarianceModel, _arm("control", [3.0], [2.0])),
        "ratio_model_huge": model(
            RatioVarianceModel, _arm("control", [v * 1e150 for v in values], bottoms)
        ),
        "ratio_model_tiny": model(
            RatioVarianceModel, _arm("control", [v * 1e-150 for v in values], bottoms)
        ),
        "ratio_model_tiny_denominator": model(
            RatioVarianceModel, _arm("control", values, [b * 1e-150 for b in bottoms])
        ),
        "mean_model_huge": model(MeanVarianceModel, _arm("control", [v * 1e150 for v in values])),
        "mean_model_tiny": model(MeanVarianceModel, _arm("control", [v * 1e-160 for v in values])),
    }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours one call would otherwise be alone in seeing
# --------------------------------------------------------------------------------------


@call("directed.clusters_39", "39 clusters in total, 19 and 20 per arm: just under the floor")
def _() -> Any:
    rows = [row for row in clustered(20) if row["store"] != "c19"]
    return analyze(table(rows), metrics=[REVENUE], cluster="store")


@call("directed.tiny_alpha_small_arms", "Levels down to 1e-300 on arms of two and three units")
def _() -> Any:
    return {
        f"{size}_units.alpha_{alpha}": _value(
            [10.0, 11.0, 12.5][:size],
            [12.0, 13.0, 15.5][:size],
            metrics=[MetricSpec(name="value")],
            plan=AnalysisPlan(primary="value", alpha=alpha),
        )
        for size in (2, 3)
        for alpha in (0.2, 1e-3, 1e-9, 1e-30, 1e-300)
    }


@call("directed.unequal_variances", "Welch df with a 100-fold variance ratio, both directions")
def _() -> Any:
    tight, loose = spread(10.0, 0.1, 40), spread(12.0, 10.0, 8)
    return {
        "small_arm_loose": _value(tight, loose),
        "small_arm_tight": _value(spread(10.0, 10.0, 40), spread(12.0, 0.1, 8)),
        "ratio_small_arm_loose": analyze(
            pairs_of(
                [(v, 2.0 + i % 2) for i, v in enumerate(tight)],
                [(v, 2.0 + i % 3) for i, v in enumerate(loose)],
            ),
            metrics=[RATE],
        ),
    }


@call(
    "directed.ratio_covariance_sign", "Ratio with numerator and denominator moving together, apart"
)
def _() -> Any:
    def rate(sign: float) -> Any:
        def arm(shift: float) -> list[tuple[float, float]]:
            return [
                (20.0 + shift + sign * 3.0 * (index % 5), 2.0 + index % 5) for index in range(40)
            ]

        return analyze(pairs_of(arm(0.0), arm(1.0)), metrics=[RATE])

    return {"together": rate(1.0), "apart": rate(-1.0), "unrelated": rate(0.0)}


@call("directed.one_sided_levels", "One-sided tests at 0.3 and 0.49: the displayed level 1-2alpha")
def _() -> Any:
    return {
        f"{alternative}.alpha_{alpha}": analyze(
            table(BASE),
            metrics=[
                MetricSpec(name="revenue"),
                MetricSpec(name="aov", type="ratio", numerator="revenue", denominator="orders"),
            ],
            plan=AnalysisPlan(primary=("revenue", "aov"), alternative=alternative, alpha=alpha),
        )
        for alternative in ("greater", "less")
        for alpha in (0.01, 0.3, 0.49, 0.5, 0.75)
    }


@call("directed.ratio_lift_between_0.4_and_0.5", "Ratio lifts of 3/7, 6/13 and 8/17 exactly")
def _() -> Any:
    def rate(top: int, bottom: int) -> Any:
        control = [(3.0, 2.0) if index % 2 else (2.0, 3.0) for index in range(20)]
        treatment = [(top + (1.0 if index % 2 else -1.0), float(bottom)) for index in range(20)]
        return analyze(pairs_of(control, treatment), metrics=[RATE])

    return {
        f"{top}_over_{bottom}": rate(top, bottom) for top, bottom in ((10, 7), (19, 13), (25, 17))
    }


@call(
    "directed.impute_outcome_role_backends", "pooled_mean refuses an outcome role in each library"
)
def _() -> Any:
    return {
        backend: attempt(
            lambda backend=backend: impute.pooled_mean(
                _gappy(backend), "revenue", roles={"revenue": "outcome"}
            )
        )
        for backend in ("polars", "pandas", "pyarrow")
    }


@call("directed.delta_guard_ratio", "A ratio's combined log standard error on each side of 0.5")
def _() -> Any:
    def rate(share: float) -> Any:
        control = [(top, 2.0) for top in spread(10.0, 3.0, 2)]
        treatment = [(top, 2.0) for top in spread(12.0, 12.0 * share, 2)]
        return analyze(pairs_of(control, treatment), metrics=[RATE])

    return {"below_0.491": rate(0.39), "above_0.508": rate(0.41)}


@call("directed.split_4_to_1_against_half", "200 against 50 units under declared halves")
def _() -> Any:
    # ``design.allocation_shares`` names a call ``declared_half_observed_4_to_1`` that holds
    # 200 against 100 units; this one is really four to one.
    rows = [
        row
        for index, row in enumerate(population(200))
        if row["arm"] == "control" or index % 8 == 1
    ]
    return {
        name: analyze(
            table(rows), metrics=KINDS, plan=AnalysisPlan(primary="revenue"), design=design
        )
        for name, design in {"independent": INDEPENDENT, "no_scheme": HALF}.items()
    }


def _single_unit_clusters(control: Sequence[float], treatment: Sequence[float]) -> pl.DataFrame:
    """Units that are each a cluster of one: the cluster mean's spread is the values' own."""
    values = [("control", v) for v in control] + [("treatment", v) for v in treatment]
    return table(
        [
            {"unit": f"u{i:03d}", "store": f"s{i:03d}", "arm": arm, "value": float(value)}
            for i, (arm, value) in enumerate(values)
        ]
    )


@call("directed.cluster_set_shapes", "Fieller sets that are disconnected, one-sided or all real")
def _() -> Any:
    unsure = (0.0, 4.0, 0.0, 4.0)
    inputs = {
        "far": (unsure, (19.0, 21.0, 19.0, 21.0)),
        "near": (unsure, (1.0, 3.0, 1.0, 3.0)),
        "below": (unsure, (-19.0, -21.0, -19.0, -21.0)),
        "negative_control": ((-0.0, -4.0, -0.0, -4.0), (19.0, 21.0, 19.0, 21.0)),
        "sure": ((9.0, 11.0, 9.0, 11.0), (19.0, 21.0, 19.0, 21.0)),
    }
    return {
        f"{name}.{alternative}": analyze(
            _single_unit_clusters(*arms),
            metrics=[VALUE if alternative != "less" else MetricSpec(name="value")],
            cluster="store",
            plan=AnalysisPlan(primary="value", alternative=alternative),
        )
        for name, arms in inputs.items()
        for alternative in ("two-sided", "greater", "less")
    }


@call("directed.cluster_guardrails", "A clustered guardrail with a relative, an absolute margin")
def _() -> Any:
    def guarded(**margin: float) -> Any:
        return analyze(
            table(clustered()),
            metrics=KINDS,
            cluster="store",
            plan=AnalysisPlan(
                primary="aov",
                guardrails=[
                    ExperimentMetric(metric="revenue", **margin),
                    ExperimentMetric(metric="converted", **margin),
                ],
            ),
        )

    return {
        "margin_0.1": guarded(margin=0.1),
        "margin_0.9": guarded(margin=0.9),
        "margin_abs_0.5": guarded(margin_abs=0.5),
        "margin_abs_50": guarded(margin_abs=50.0),
    }


@call("directed.guardrails_without_lift", "Margins on rows whose relative lift is withheld")
def _() -> Any:
    frames = {
        "negative_control": ([-3.0, -1.0] * 10, [2.0, 4.0] * 10),
        "constant_control": ([5.0] * 20, [5.5, 6.5] * 10),
        "both_constant": ([5.0] * 20, [6.0] * 20),
        "near_zero_control": ([-9.0, 10.0] * 10, [4.0, 6.0] * 10),
    }
    return {
        f"{name}.{kind}": analyze(
            _guarded_frame(*arms),
            metrics=[MetricSpec(name="steady"), VALUE],
            plan=AnalysisPlan(
                primary="steady", guardrails=[ExperimentMetric(metric="value", **margin)]
            ),
        )
        for name, arms in frames.items()
        for kind, margin in {"margin": {"margin": 0.1}, "margin_abs": {"margin_abs": 0.5}}.items()
    }


def _guarded_frame(control: Sequence[float], treatment: Sequence[float]) -> pl.DataFrame:
    """``arms_of`` with a second outcome that always has a lift."""
    frame = arms_of(control, treatment)
    return frame.with_columns(steady=pl.Series([10.0 + index % 4 for index in range(frame.height)]))


@call("directed.guardrails_dense_conversion", "Margins on a conversion with thousands of events")
def _() -> Any:
    frame = dense_conversions().with_columns(
        steady=pl.int_range(pl.len(), dtype=pl.Int64) % 4 + 10.0
    )
    return {
        name: analyze(
            frame,
            metrics=[MetricSpec(name="steady"), PURCHASED],
            plan=AnalysisPlan(
                primary="steady", guardrails=[ExperimentMetric(metric="purchased", **margin)]
            ),
        )
        for name, margin in {
            "margin_0.02": {"margin": 0.02},
            "margin_0.5": {"margin": 0.5},
            "margin_abs_0.02": {"margin_abs": 0.02},
        }.items()
    }


@call("directed.guardrail_directions", "The same margin on a metric to raise and one to lower")
def _() -> Any:
    def one(direction: str, **margin: float) -> Any:
        return analyze(
            table(BASE),
            metrics=[AOV, MetricSpec(name="revenue", preferred_direction=direction)],
            plan=AnalysisPlan(
                primary="aov",
                guardrails=[ExperimentMetric(metric="revenue", **margin)],
                alternative="greater",
                alpha=0.1,
            ),
        )

    return {
        f"{direction}.{name}": one(direction, **margin)
        for direction in ("increase", "decrease")
        for name, margin in {"margin": {"margin": 0.2}, "margin_abs": {"margin_abs": 2.0}}.items()
    }


@call("directed.secondary_with_a_failed_cell", "Which cell failures stop a run with secondaries")
def _() -> Any:
    """One metric fails in one arm, as a secondary, as the primary, with no plan and guarded."""
    steady = MetricSpec(name="steady", preferred_direction="increase")
    failing = {
        "one_value": ([1.0, 2.0] * 10, [3.0] + [None] * 19),
        "no_value": ([1.0, 2.0] * 10, [None] * 20),
        "both_constant": ([5.0] * 20, [6.0] * 20),
    }
    value = MetricSpec(name="value", missing="skip", preferred_direction="increase")
    plans = {
        "secondary": AnalysisPlan(primary="steady", secondaries=("value",)),
        "primary": AnalysisPlan(primary="value", secondaries=("steady",)),
        "guardrail": AnalysisPlan(
            primary="steady", guardrails=[ExperimentMetric(metric="value", margin=0.1)]
        ),
        "no_plan": None,
    }
    return {
        f"{name}.{role}": analyze(
            _guarded_frame(*arms),
            metrics=[steady, value],
            **({} if plan is None else {"plan": plan}),
        )
        for name, arms in failing.items()
        for role, plan in plans.items()
    }


@call("directed.denominator_third_moment", "Skew that underflows, overflows or is inconsistent")
def _() -> Any:
    def rate(scale: float) -> Any:
        pairs = [(6.0 + index % 3, scale * (3.0 + index % 2)) for index in range(20)]
        return analyze(pairs_of(pairs, pairs[::-1]), metrics=[RATE])

    def carried(value: float, group: str | None = None) -> Any:
        def change(rows: list[dict[str, Any]]) -> None:
            for row in rows:
                if row["metric"] == "aov" and group in (None, row["group_id"]):
                    row["cden3"] = value

        return _edited(change)

    return {
        **{f"scale_{scale:g}": rate(scale) for scale in (1e-90, 1e-110, 1e90, 1e110)},
        "carried_inconsistent": carried(1e12),
        "carried_inconsistent_one_arm": carried(1e12, "control"),
        "carried_infinite": carried(math.inf),
        "carried_missing_one_arm": carried(math.nan, "treatment"),
    }


@call("directed.unassigned_excluded", "Units with a null arm set aside, plain, clustered, planned")
def _() -> Any:
    def frame(rows: list[dict[str, Any]], every: int) -> pl.DataFrame:
        return table(
            with_column(rows, "arm", lambda i, row: None if i % every == 0 else row["arm"])
        )

    return {
        "every_7th": analyze(frame(BASE, 7), metrics=KINDS, on_unassigned="exclude"),
        "every_7th_planned": analyze(
            frame(BASE, 7), metrics=KINDS, on_unassigned="exclude", plan=PLAN, design=INDEPENDENT
        ),
        "every_7th_clustered": analyze(
            frame(clustered(), 7), metrics=KINDS, on_unassigned="exclude", cluster="store"
        ),
        "all_of_them": analyze(frame(BASE, 1), metrics=KINDS, on_unassigned="exclude"),
        "null_metric_on_an_excluded_unit": analyze(
            table(
                with_column(
                    with_column(BASE, "arm", lambda i, row: None if i == 3 else row["arm"]),
                    "revenue",
                    lambda i, row: None if i == 3 else row["revenue"],
                )
            ),
            metrics=KINDS,
            on_unassigned="exclude",
        ),
    }


@call("directed.first_refusal", "Two faults in one call: which of them is refused")
def _() -> Any:
    broken = with_column(BASE, "revenue", lambda i, row: None if i == 5 else row["revenue"])
    doubled = [*BASE, BASE[0]]
    halves = with_column(
        BASE, "converted", lambda i, row: 0.5 if i == 7 else float(row["converted"])
    )
    missing = MetricSpec(name="nope")
    unknown = AnalysisPlan(primary="absent")
    bad_plan = AnalysisPlan(primary="revenue", alternative="less")
    null_unit = with_column(BASE, "unit", lambda i, row: None if i == 5 else row["unit"])
    null_arm = with_column(BASE, "arm", lambda i, row: None if i == 5 else row["arm"])
    infinite = with_column(
        BASE, "orders", lambda i, row: math.inf if i == 9 else float(row["orders"])
    )
    both = with_column(
        broken, "converted", lambda i, row: 0.5 if i == 7 else float(row["converted"])
    )
    calls: dict[str, tuple[Any, dict[str, Any]]] = {
        "no_metrics+unknown_control": (BASE, {"metrics": [], "control": "nope"}),
        "duplicate_metric+missing_column": (BASE, {"metrics": [missing, missing]}),
        "unknown_plan_metric+missing_column": (BASE, {"metrics": [missing], "plan": unknown}),
        "plan_direction+missing_column": (BASE, {"metrics": [REVENUE, missing], "plan": bad_plan}),
        "missing_column+unknown_control": (BASE, {"metrics": [missing], "control": "nope"}),
        "missing_column+duplicate_unit": (doubled, {"metrics": [missing]}),
        "duplicate_unit+unknown_control": (doubled, {"control": "nope"}),
        "duplicate_unit+null_metric": ([*broken, BASE[0]], {}),
        "null_unit+duplicate_unit": ([*null_unit, BASE[0]], {}),
        "null_unit+null_arm": (
            with_column(null_unit, "arm", lambda i, row: None if i == 5 else row["arm"]),
            {},
        ),
        "null_arm+unknown_control": (null_arm, {"control": "nope"}),
        "null_arm+null_metric": (
            with_column(null_arm, "revenue", lambda i, row: None if i == 9 else row["revenue"]),
            {},
        ),
        "null_metric+unknown_control": (broken, {"control": "nope"}),
        "null_metric+not_binary": (both, {}),
        "not_binary+unknown_control": (halves, {"control": "nope"}),
        "not_binary_first+null_metric": (both, {"metrics": [CONVERTED, REVENUE]}),
        "infinite_denominator+null_metric": (
            with_column(infinite, "revenue", lambda i, row: None if i == 5 else row["revenue"]),
            {"metrics": [AOV, REVENUE]},
        ),
        "group_is_metric+unknown_control": (
            BASE,
            {"metrics": [MetricSpec(name="arm")], "control": "nope"},
        ),
        "missing_cluster+duplicate_unit": (doubled, {"cluster": "nope"}),
        "spanning_cluster+null_metric": (broken, {"cluster": "country"}),
        "undeclared_arm+null_metric": (
            broken,
            {
                "control": None,
                "design": Randomized(
                    control_group="control", allocation={"control": 0.5, "other": 0.5}
                ),
            },
        ),
    }
    out = {}
    for name, (rows, options) in calls.items():
        options = {"metrics": KINDS, **options}
        if options.get("control", "") is None:
            del options["control"]
        out[name] = analyze(table(rows), **options)
    return out


@call("directed.first_run_refusal", "Two faults a run refuses, or one it refuses for one cell")
def _() -> Any:
    only_control = [row for row in BASE if row["arm"] == "control"]
    half = AnalysisPlan(primary="revenue", alternative="greater", alpha=0.5)
    other = Randomized(control_group="control", allocation={"control": 0.5, "other": 0.5})
    return {
        "no_treatment+one_sided_half": analyze(table(only_control), metrics=KINDS, plan=half),
        "undeclared_arm+one_sided_half": analyze(
            table(BASE), metrics=KINDS, plan=half, design=other
        ),
        "no_treatment+undeclared_arm": analyze(
            table(only_control),
            metrics=KINDS,
            design=Randomized(control_group="control", allocation={"control": 0.5, "x": 0.5}),
        ),
        "unknown_metric+one_sided_half": analyze(
            table(BASE), metrics=KINDS, plan=half, reading={"run_options": {"metrics": ["nope"]}}
        ),
        "one_cluster_arm+second_metric": analyze(
            table(clustered(1, 30)),
            metrics=[MetricSpec(name="revenue"), CONVERTED],
            cluster="store",
            reading={"run_options": {"metrics": ["converted"]}},
        ),
    }


@call("directed.binding_details", "Column names twice, names shared by roles, unusual role values")
def _() -> Any:
    frame = pd.DataFrame(BASE)
    twice = pd.concat([frame, frame[["revenue"]]], axis=1)
    return {
        "pandas_column_twice": analyze(twice, metrics=[REVENUE]),
        "pandas_unused_column_twice": analyze(twice, metrics=[CONVERTED]),
        # Today lists the repeated units in an order that changes from run to run, even at one
        # hash seed: they come from an unordered group-by.
        "unit_is_group": units_in_order(analyze(table(BASE), metrics=[REVENUE], unit="arm")),
        "metric_is_unit": analyze(table(BASE), metrics=[MetricSpec(name="unit")]),
        "metric_is_cluster": analyze(
            table(clustered()), metrics=[MetricSpec(name="store")], cluster="store"
        ),
        "cluster_is_unit_column": analyze(table(BASE), metrics=[REVENUE], cluster="unit"),
        "text_metric": analyze(table(BASE), metrics=[MetricSpec(name="country")]),
        "mapping_quantile": analyze(table(BASE), metrics={"revenue": "quantile"}),
        "mapping_retention": analyze(table(BASE), metrics={"converted": "retention"}),
        "empty_frame": analyze(table(BASE).head(0), metrics=KINDS),
        "one_arm_label": analyze(table(BASE), metrics=[REVENUE], control=""),
        "control_spaces": analyze(table(BASE), metrics=[REVENUE], control=" control"),
        "design_and_plan_only": analyze(
            table(BASE), metrics=[REVENUE], design=HALF, plan=AnalysisPlan(primary="revenue")
        ),
        "design_control_absent": analyze(
            table(BASE),
            metrics=[REVENUE],
            design=Randomized(control_group="holdout"),
        ),
    }


@call("directed.counts_beyond_float", "Successes and means at the edges of the dense route")
def _() -> Any:
    def dense(control: tuple[int, int], treatment: tuple[int, int], **plan: Any) -> Any:
        rows = [
            {"metric": "c", "group_id": "control", "successes": control[0], "n": control[1]},
            {"metric": "c", "group_id": "treatment", "successes": treatment[0], "n": treatment[1]},
        ]
        moments = moments_from_summaries(rows, metrics={"c": "conversion"}, control="control")
        options = {"plan": AnalysisPlan(primary="c", **plan)} if plan else {}
        return attempt(
            lambda: read(
                *from_moments(
                    moments,
                    metrics=[MetricSpec(name="c", type="conversion")],
                    control="control",
                    **options,
                )
            )
        )

    return {
        "huge": dense((10**12, 4 * 10**12), (10**12 + 10**6, 4 * 10**12)),
        "above_2**53": dense((2**60, 2**62), (2**60 + 2**33, 2**62)),
        "one_arm_huge": dense((2000, 5000), (2 * 10**9, 5 * 10**9)),
        "failures_at_412": dense((5000, 5412), (5100, 5512)),
        "failures_at_411": dense((5000, 5411), (5100, 5511)),
        "saturated": dense((5000, 5000), (5000, 5000)),
    }


@call("directed.one_sided_half_alpha", "One-sided levels of a half and more: refused when, and why")
def _() -> Any:
    def one(metrics: Sequence[Any], frame: Any = None, **plan: Any) -> Any:
        return analyze(
            table(BASE) if frame is None else frame, metrics=metrics, plan=AnalysisPlan(**plan)
        )

    guarded = [ExperimentMetric(metric="revenue", margin=0.1)]
    return {
        "one_primary_three_arms": one(
            [REVENUE],
            table(population(arms=THREE_ARMS)),
            primary="revenue",
            alternative="greater",
            alpha=0.6,
        ),
        "two_primaries": one(
            [REVENUE, AOV], primary=("revenue", "aov"), alternative="greater", alpha=0.6
        ),
        "guardrail_of_a_two_sided_plan": one(
            [REVENUE, AOV], primary="aov", guardrails=guarded, alpha=0.6
        ),
        "two_sided_without_guardrail": one([REVENUE, AOV], primary="aov", alpha=0.6),
        "before_a_missing_column": one(
            [REVENUE, MetricSpec(name="nope")], primary="revenue", alternative="greater", alpha=0.5
        ),
        "after_an_unknown_primary": one(
            [REVENUE], primary="absent", alternative="greater", alpha=0.5
        ),
    }


@call("directed.moments_rows_refused", "One field of a moments file spoiled at a time")
def _() -> Any:
    def drop(key: str) -> Callable[[list[dict[str, Any]]], Any]:
        return lambda rows: [{k: v for k, v in row.items() if k != key} for row in rows]

    def first(key: str, value: Any) -> Callable[[list[dict[str, Any]]], Any]:
        return lambda rows: rows[0].update({key: value})

    def put(key: str, value: Any, metric: str) -> Callable[[list[dict[str, Any]]], Any]:
        return lambda rows: _set(rows, key, value, metric)

    def without_denominator(rows: list[dict[str, Any]]) -> None:
        for name in ("ref_den", "cden1", "cden2", "cyden"):
            _set(rows, name, None, "aov")

    changes: dict[str, Callable[[list[dict[str, Any]]], Any]] = {
        "n_key_missing": drop("n"),
        "n_float": put("n", 60.0, "revenue"),
        "n_true": put("n", True, "revenue"),
        "n_zero": put("n", 0, "revenue"),
        "successes_key_missing": drop("successes"),
        "successes_above_n": put("successes", 61, "converted"),
        "successes_negative": put("successes", -1, "converted"),
        "cden3_key_missing": drop("cden3"),
        "cden3_without_denominator": without_denominator,
        "denominator_infinite": put("cden2", math.inf, "aov"),
        "cy1_beyond_its_square": put("cy1", 1e6, "revenue"),
        "cy1_without_variance": lambda rows: (
            _set(rows, "cy2", 0.0),
            _set(rows, "cy1", 1.0),
            None,
        )[-1],
        "cy2_rounding_below_zero": put("cy2", -1e-300, "revenue"),
        "cyden_beyond_the_variances": put("cyden", 1e9, "aov"),
        "format_as_text": lambda rows: [{**row, "moments_format": "12"} for row in rows],
        "format_fractional": lambda rows: [{**row, "moments_format": 12.5} for row in rows],
        "format_mixed": first("moments_format", 13),
        "plan_on_some_rows": first("decision_plan", None),
        "plan_not_text": first("decision_plan", 5),
        "two_plans": lambda rows: rows[0].update(decision_plan=rows[0]["decision_plan"] + " "),
        "identity_on_some_rows": first("source_identity", None),
        "identity_not_json": lambda rows: [{**row, "source_identity": "x"} for row in rows],
        "counts_garbled": lambda rows: [{**row, "assignment_counts": "x"} for row in rows],
        "counts_repeat_a_key": lambda rows: [
            {**row, "assignment_counts": '{"control": 60, "control": 60}'} for row in rows
        ],
        "counts_missing": lambda rows: [{**row, "assignment_counts": None} for row in rows],
        "missingness_garbled": lambda rows: [{**row, "metric_missingness": "x"} for row in rows],
        "missingness_not_skip": lambda rows: [
            {**row, "metric_missingness": '{"revenue": "zero"}'} for row in rows
        ],
        "unknown_column": lambda rows: [{**row, "extra": 1} for row in rows],
        "n_float_and_two_plans": lambda rows: rows[0].update(
            n=60.0, decision_plan=rows[0]["decision_plan"] + " "
        ),
        "format_mixed_and_no_plan": lambda rows: rows[0].update(
            moments_format=13, decision_plan=None
        ),
    }
    return {name: _edited(change) for name, change in changes.items()}


@call("directed.secondaries_reissued", "Secondaries selected under one-sided plans, and clustered")
def _() -> Any:
    def one(rows: list[dict[str, Any]], alternative: str, **options: Any) -> Any:
        raised_rows = with_column(
            rows, "revenue", lambda i, row: row["revenue"] + 12.0 * (row["arm"] != "control")
        )
        return analyze(
            table(raised_rows),
            metrics=[REVENUE, AOV, MetricSpec(name="visits"), MetricSpec(name="orders")],
            plan=AnalysisPlan(primary="visits", alternative=alternative, q=0.05),
            **options,
        )

    return {
        "greater": one(BASE, "greater"),
        "greater_three_arms": one(population(arms=THREE_ARMS), "greater"),
        "greater_clustered": one(clustered(), "greater", cluster="store"),
        "less_clustered": one(clustered(), "less", cluster="store"),
        "two_sided_clustered": one(clustered(), "two-sided", cluster="store"),
        "declared_arm_unobserved": one(
            BASE,
            "greater",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.4, "treatment": 0.3, "later": 0.3},
            ),
        ),
        "with_a_sensitivity_row": one(
            BASE,
            "greater",
            reading={"run_options": {"sensitivity_methods": [Method(name="again")]}},
        ),
    }


@call(
    "directed.metrics_left_out_of_the_plan", "A plan that names one of three metrics, two ways in"
)
def _() -> Any:
    import ibis

    named = "plan: {{primary: revenue, secondaries: [aov, converted]}}"
    assert named in DEFINITIONS
    text = DEFINITIONS.replace(named, "plan: {{primary: revenue}}").format(experiment="")
    connection = ibis.duckdb.connect(threads=1)
    connection.create_table("demo_events", event_log(drawn_units()).to_arrow())
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "demo.yaml").write_text(text)
        bound, reader = increment.from_definitions(
            directory,
            connection,
            experiment_name="demo",
            catalog_path=Path(directory, "catalog.json"),
        )
        with reader:
            definitions = scrub(norm(read(bound, reader, close=False)))
    summary = analyze(table(BASE), metrics=KINDS, plan=AnalysisPlan(primary="revenue"))
    return {"definitions": definitions, "summary": summary}


@call("directed.margins_on_other_roles", "Margins on a primary and a secondary; one primary of two")
def _() -> Any:
    def bound(metric: str, **margin: float) -> Any:
        return ExperimentMetric(metric=metric, **margin)

    return {
        "primary_margin": analyze(
            table(BASE), metrics=KINDS, plan=AnalysisPlan(primary=bound("revenue", margin=0.2))
        ),
        "primary_margin_abs_one_sided": analyze(
            table(BASE),
            metrics=KINDS,
            plan=AnalysisPlan(primary=bound("aov", margin_abs=1.0), alternative="greater"),
        ),
        "secondary_margins": analyze(
            table(BASE),
            metrics=KINDS,
            plan=AnalysisPlan(
                primary="converted",
                secondaries=[bound("revenue", margin=0.3), bound("aov", margin_abs=1.0)],
            ),
        ),
        "one_primary_of_two": analyze(
            table(BASE),
            metrics=KINDS,
            plan=AnalysisPlan(primary=("revenue", "aov")),
            reading={"run_options": {"metrics": ["revenue"]}},
        ),
    }


@call("directed.moments_first_refusal", "A moments file with two faults: which of them is refused")
def _() -> Any:
    def old(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, "moments_format": 8} for row in rows]

    return {
        "old_format+unknown_control": _edited(old, control="holdout"),
        "old_format+no_metrics": _edited(old, metrics=[]),
        "old_format+unknown_primary": _edited(old, plan=AnalysisPlan(primary="nope")),
        "float_count+unknown_primary": _edited(
            lambda rows: _set(rows, "n", 60.0), plan=AnalysisPlan(primary="nope")
        ),
        "float_count+metric_not_in_file": _edited(
            lambda rows: _set(rows, "n", 60.0), metrics=[*KINDS, MetricSpec(name="visits")]
        ),
        "unknown_primary+control_rows_dropped": _edited(
            lambda rows: [row for row in rows if row["group_id"] != "control"],
            plan=AnalysisPlan(primary="nope"),
        ),
    }


@call(
    "directed.metrics_added_without_a_role", "run(exploratory_metrics=): metrics outside the plan"
)
def _() -> Any:
    import ibis

    named = "plan: {{primary: revenue, secondaries: [aov, converted]}}"
    out = {}
    for name, plan in {
        "two_sided": "plan: {{primary: revenue}}",
        "greater": "plan: {{primary: revenue, alternative: greater}}",
        "beside_a_secondary": "plan: {{primary: revenue, secondaries: [aov]}}",
    }.items():
        added = ["converted"] if name == "beside_a_secondary" else ["aov", "converted"]
        connection = ibis.duckdb.connect(threads=1)
        connection.create_table("demo_events", event_log(drawn_units()).to_arrow())
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "demo.yaml").write_text(
                DEFINITIONS.replace(named, plan).format(experiment="")
            )
            bound, reader = increment.from_definitions(
                directory,
                connection,
                experiment_name="demo",
                catalog_path=Path(directory, "catalog.json"),
            )
            with reader:
                options = {"exploratory_metrics": added}
                out[name] = scrub(norm(read(bound, reader, close=False, run_options=options)))
    return out


@call("directed.selected_conversion_route", "Which test a selected conversion takes when cut again")
def _() -> Any:
    def selected(control: int, treatment: int, alternative: str, flat: tuple[str, ...] = ()) -> Any:
        rows = [
            {"metric": "steady", "group_id": arm, "mean": 10.0, "var": 4.0, "n": 6000}
            for arm in ARMS
        ]
        counts = {"bought": (control, treatment), **dict.fromkeys(flat, (3000, 3000))}
        rows += [
            {"metric": name, "group_id": arm, "successes": ones, "n": 6000}
            for name, both in counts.items()
            for arm, ones in zip(ARMS, both, strict=True)
        ]
        kinds = {"steady": "mean", **dict.fromkeys(counts, "conversion")}
        moments = moments_from_summaries(rows, metrics=kinds, control="control")
        return attempt(
            lambda: read(
                *from_moments(
                    moments,
                    metrics=[MetricSpec(name=name, type=kind) for name, kind in kinds.items()],
                    control="control",
                    plan=AnalysisPlan(primary="steady", alternative=alternative),
                )
            )
        )

    # The smallest count is 1,500 or 1,700. The large-sample test needs 1,062 at a one-sided
    # tail of 0.05, 1,641 at 0.1 / 3, 2,140 at 0.025 and 2,974 at 0.05 / 3.
    return {
        "one.greater": selected(1500, 1650, "greater"),
        "one.less": selected(1650, 1500, "less"),
        "one.two_sided": selected(1500, 1650, "two-sided"),
        "one_of_three.1500": selected(1500, 1650, "greater", ("flat", "level")),
        "one_of_three.1700": selected(1700, 1850, "greater", ("flat", "level")),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
