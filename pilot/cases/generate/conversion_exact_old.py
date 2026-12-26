"""Numeric snapshot of the public behaviour of exact conversion inference and sizing in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/conversion_exact_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python conversion_exact_old.py write <path.json>   record every call's public output
    python conversion_exact_old.py compare <path>      recompute and print every difference; exit 1 if any
    python conversion_exact_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The unit is the route a conversion or retention rate takes when its counts are small: the exact
independent-binomial confidence set, its p-value and decision, the count rule that chooses
between it and the delta method, and the planning of that decision (sample size, power and
minimum detectable effect). Only public entry points are imported: ``increment``,
``increment.estimators``, ``increment.power``, ``increment.results``, ``increment.workflows``,
``increment.tables``, ``increment.artifacts`` and ``increment.store``.
Inputs are literal or seeded; the warehouse is an in-memory DuckDB; files live in a temporary
directory. Each immediately-called lambda in a loop is marked for the linter.

Two things are fixed here because today's package gives no public way to fix them, both as
``artifacts_old.py`` does: DuckDB runs on one thread, since with more the last digits of
``abs_diff`` and ``abs_se`` differ between two runs; and the digests that follow the random
identifiers of a published artifact are recorded as ``<follows the generation>``.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import datetime as dt
import pickle
import random
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import increment
from increment import (
    AnalysisPlan,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MethodSpec,
    MetricSpec,
    MultiplicitySpec,
    Randomized,
    View,
    from_frame,
    from_moments,
    run,
)
from increment.estimators import (
    Baseline,
    Normal,
    PowerDesign,
    moments_from_summaries,
    select_exploratory_family,
)
from increment.power import (
    ArmPlanningProcedure,
    achieved_power,
    minimum_detectable_effect,
    power_curve,
    required_sample_size,
)
from increment.results import BinomialConfidenceSet, LiftEstimate
from increment.tables import estimates_to_readout
from increment.workflows import export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
Arms = Mapping[str, tuple[int, int]]  # arm label -> (successes, units)

# --------------------------------------------------------------------------------------
# Inputs: every dataset is a table of per-arm counts, expanded to one row per unit.
# --------------------------------------------------------------------------------------

SPARSE: Arms = {C: (12, 200), T: (25, 200)}
SPARSE_STRONG: Arms = {C: (12, 200), T: (60, 200)}
DENSE: Arms = {C: (2500, 6000), T: (2600, 6000)}
DENSE_STRONG: Arms = {C: (2500, 6000), T: (2800, 6000)}
DENSE_SMALL: Arms = {C: (2200, 4400), T: (2260, 4400)}  # every count at least 2,140
THREE_ARMS: Arms = {C: (12, 200), T: (25, 200), "b": (30, 200)}

EXACT = Method(name="exact", conversion_inference="finite_sample")
AUTO = Method(name="unadjusted", conversion_inference="auto")


def units(arms: Arms) -> list[tuple[str, str, int]]:
    """``(unit, arm, converted)`` for every unit: the first ``successes`` units of an arm convert."""
    return [
        (f"{label[0]}{index:07d}", label, int(index < successes))
        for label, (successes, size) in arms.items()
        for index in range(size)
    ]


Segments = Mapping[str, Arms]  # segment label -> arms


def segment_of(unit: str) -> str:
    """A deterministic two-level segment label of a unit."""
    return "even" if int(unit[1:]) % 2 == 0 else "odd"


def records(data: Arms | Segments) -> list[tuple[str, str, int, str]]:
    """``(unit, arm, converted, segment)``: of a table of arms, or of one table per segment."""
    if all(isinstance(value, Mapping) for value in data.values()):
        return [
            (f"{segment}-{unit}", arm, value, segment)
            for segment, arms in data.items()
            for unit, arm, value in units(arms)
        ]
    return [(unit, arm, value, segment_of(unit)) for unit, arm, value in units(data)]


def summary_frame(
    arms: Arms,
    *,
    backend: str = "polars",
    cast: Callable[[int], Any] = int,
    shuffle: int | None = None,
    column: str = "converted",
) -> Any:
    """One row per unit: ``user_id``, ``variant`` and the 0/1 outcome, in the asked library."""
    rows = units(arms)
    if shuffle is not None:
        random.Random(shuffle).shuffle(rows)
    data = {
        "user_id": [unit for unit, _, _ in rows],
        "variant": [arm for _, arm, _ in rows],
        column: [cast(value) for _, _, value in rows],
    }
    if backend == "pandas":
        return pd.DataFrame(data)
    if backend == "pyarrow":
        return pa.table(data)
    return pl.DataFrame(data)


def conversion(name: str = "converted", **options: Any) -> MetricSpec:
    return MetricSpec(name=name, type="conversion", **options)


def plan(**options: Any) -> AnalysisPlan:
    """A plan whose only primary metric is ``converted`` unless roles are given."""
    if not {"primary", "secondaries", "guardrails"} & options.keys():
        options["primary"] = "converted"
    return AnalysisPlan(**options)


def reading(
    result: Any,
    *,
    frame: str | None = None,
    table: bool = False,
    decisions: bool = True,
    view: Any = None,
) -> dict[str, Any]:
    """What a user reads from a run: the rows, each row's p-value and verdict, the decisions."""
    out: dict[str, Any] = {}
    try:
        readout = result.readout() if view is None else result.readout(view)
        rows = list(readout)
    except Exception as error:
        return {"readout": {"$raised": raised(error)}}
    out["rows"] = norm(rows)
    out["p_value"] = [attempt(row.p_value) for row in rows]
    out["stat_sig"] = [attempt(row.stat_sig) for row in rows]
    if decisions:
        out["decisions"] = attempt(lambda: result.decisions)
    if frame is not None:
        out["frame"] = attempt(lambda: readout.to_frame(backend=frame))
    if table:
        out["table_rows"] = attempt(lambda: estimates_to_readout(rows))
    return out


def read(
    experiment: Any,
    reader: Any,
    *,
    run_options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Run the experiment and record `reading`; ``then(experiment, reader, result)`` adds more."""
    chosen = dict(run_options or {})
    view = options.get("view")
    try:
        if view is not None:
            experiment = experiment.with_views(view)
            chosen.setdefault("views", (view,))
        result = run(experiment, reader, **chosen)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    out = reading(result, **options)
    if then is not None:
        out["then"] = attempt(lambda: then(experiment, reader, result))
    return out


def bind(
    arms: Arms | Any, *, metrics: Any = None, plan: Any = None, **binding: Any
) -> tuple[Any, Any]:
    """`from_frame(shape="summary")` on a table of counts, or on a ready frame."""
    frame = summary_frame(arms) if isinstance(arms, Mapping) else arms
    options: dict[str, Any] = {"unit": "user_id", "group": "variant", "control": C}
    options.update(binding)
    if "design" in options:
        options.pop("control")
    return from_frame(
        frame,
        shape="summary",
        metrics=[conversion()] if metrics is None else metrics,
        plan=plan,
        **options,
    )


def analyze(
    arms: Arms | Any,
    *,
    metrics: Any = None,
    plan: Any = None,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> dict[str, Any]:
    """Bind a summary frame and read it; a refused binding is recorded, not fatal."""
    try:
        experiment, reader = bind(arms, metrics=metrics, plan=plan, **binding)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **dict(reading or {}))


def count_rows(arms: Arms, *, metric: str = "converted") -> list[dict[str, Any]]:
    """Moment rows of a conversion metric from per-arm counts, by the public summary builder."""
    return moments_from_summaries(
        [
            {"metric": metric, "group_id": label, "n": size, "successes": successes}
            for label, (successes, size) in arms.items()
        ],
        metrics={metric: "conversion"},
        control=C,
    )


def analyze_counts(
    arms: Arms,
    *,
    metrics: Any = None,
    plan: Any = None,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> dict[str, Any]:
    """The same analysis from counts alone (`moments_from_summaries`, then `from_moments`)."""
    try:
        experiment, reader = from_moments(
            count_rows(arms),
            metrics=[conversion()] if metrics is None else metrics,
            control=C,
            plan=plan,
            **binding,
        )
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **dict(reading or {}))


# --------------------------------------------------------------------------------------
# docs: the examples of the guide and reference pages, as written there
# --------------------------------------------------------------------------------------


@call("docs.metric_types.first_example", "metric-types: explicit types, revenue and converted")
def docs_metric_types_first() -> Any:
    metric_demo = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(8)],
            "variant": ["control"] * 4 + ["treatment"] * 4,
            "revenue": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
            "converted": [0, 1, 0, 1, 1, 0, 1, 1],
        }
    )
    experiment, reader = from_frame(
        metric_demo,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean", "converted": "conversion"},
    )
    metric_results = run(experiment, reader).readout()
    return {
        "printed": [(row.metric, row.group_id, row.lift) for row in metric_results],
        "rows": list(metric_results),
        "p_value": [attempt(row.p_value) for row in metric_results],
        "stat_sig": [attempt(row.stat_sig) for row in metric_results],
    }


def _dtype_frame() -> pl.DataFrame:
    n = 1000
    control_successes = 100
    treatment_successes = 130
    successes = (
        [True] * control_successes
        + [False] * (n - control_successes)
        + [True] * treatment_successes
        + [False] * (n - treatment_successes)
    )
    return pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "success_bool": successes,
            "success_float": [float(value) for value in successes],
        },
        schema_overrides={"success_float": pl.Float64},
    )


@call(
    "docs.metric_types.dataframe_dtype",
    "metric-types: Boolean infers conversion (binomial reference), Float64 infers mean; explicit types agree",
)
def docs_metric_types_dtype() -> Any:
    df = _dtype_frame()

    def analyze_column(column: str, metric_type: str | None = None) -> Any:
        metric = column if metric_type is None else MetricSpec(name=column, type=metric_type)
        experiment, reader = from_frame(
            df,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=[metric],
        )
        row = next(iter(run(experiment, reader).readout()))
        return {"row": row, "p_value": row.p_value(), "stat_sig": row.stat_sig()}

    return {
        f"{column}:{metric_type or 'inferred'}": attempt(
            lambda c=column, m=metric_type: analyze_column(c, m)
        )
        for column in ("success_bool", "success_float")
        for metric_type in (None, "conversion", "mean")
    }


@call(
    "docs.metric_types.metric_spec",
    "metric-types: mean, conversion through value_column and ratio declared with MetricSpec",
)
def docs_metric_types_metric_spec() -> Any:
    random.seed(11)
    n = 400
    df = pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "revenue": [max(0.0, random.gauss(10, 4)) for _ in range(n)]
            + [max(0.0, random.gauss(11, 4)) for _ in range(n)],
            "converted": [int(random.random() < 0.30) for _ in range(n)]
            + [int(random.random() < 0.34) for _ in range(n)],
            "orders": [random.randint(1, 5) for _ in range(2 * n)],
        }
    )
    experiment, reader = from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[
            MetricSpec(name="revenue", type="mean"),
            MetricSpec(name="purchase_rate", type="conversion", value_column="converted"),
            MetricSpec(
                name="revenue_per_order", type="ratio", numerator="revenue", denominator="orders"
            ),
        ],
    )
    results = run(experiment, reader).readout()
    return {
        "printed": [f"{r.metric}: lift={r.lift.value:+.2%}" for r in results],
        "rows": list(results),
        "p_value": [attempt(row.p_value) for row in results],
        "stat_sig": [attempt(row.stat_sig) for row in results],
    }


def missing_point_frame() -> pl.DataFrame:
    """result-fields: 200 units, no control conversions."""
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


@call(
    "docs.result_fields.missing_point",
    "result-fields: zero control conversions, no relative point, a set that still decides; frames and flat rows",
)
def docs_result_fields_missing_point() -> Any:
    experiment, reader = from_frame(
        missing_point_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics={"revenue": "mean", "converted": "conversion"},
    )
    results = run(experiment, reader).readout()
    row = next(r for r in results if r.metric == "converted")
    table = results.to_frame(backend="polars")
    return {
        "rows": list(results),
        "p_value": [attempt(r.p_value) for r in results],
        "stat_sig": [attempt(r.stat_sig) for r in results],
        "binomial_set": row.binomial_set,
        "require_lift": attempt(row.require_lift),
        "frame": table,
        "frame_converted": table.filter(pl.col("metric") == "converted").row(0, named=True),
        "summary_frame": attempt(lambda: results.to_frame(backend="polars", columns="summary")),
        "custom_frame": attempt(
            lambda: results.to_frame(
                backend="polars", columns=["metric", "group_id", "method", "lift", "lb", "ub"]
            )
        ),
        "table_rows": attempt(lambda: estimates_to_readout(list(results))),
    }


@call(
    "docs.result_fields.one_sided",
    "result-fields: a directional conversion test returns an open interval at its central level",
)
def docs_result_fields_one_sided() -> Any:
    n = 100
    purchases = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(2 * n)],
            "variant": ["control"] * n + ["treatment"] * n,
            "purchased": [1] * 30 + [0] * 70 + [1] * 45 + [0] * 55,
        }
    )
    experiment, reader = from_frame(
        purchases,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[MetricSpec(name="purchased", type="conversion")],
        plan=AnalysisPlan(primary="purchased", alternative="greater"),
    )
    directional = run(experiment, reader).readout()[0]
    lift = directional.lift
    return {
        "row": directional,
        "open_side": lift.open_side,
        "bounds": (lift.lb, lift.value, lift.ub, lift.level),
        "excludes_zero": lift.excludes(0.0),
        "stat_sig": directional.stat_sig(),
        "p_value": directional.p_value(),
    }


def _guardrail_example(*, recovered: bool) -> Any:
    """result-fields, "Report a guardrail that cannot be checked" and its recovery."""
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
    if recovered:
        df = df.with_columns(pl.Series("complaints", complaints))
    experiment, reader = from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[
            "revenue",
            MetricSpec(
                name="complaints",
                type="conversion",
                missing="skip",
                preferred_direction="decrease",
            ),
        ],
        plan=AnalysisPlan(
            primary="revenue",
            guardrails=[ExperimentMetric(metric="complaints", margin_abs=0.02)],
        ),
    )
    return reading(run(experiment, reader), frame="polars")


@call(
    "docs.result_fields.guardrail_unavailable",
    "result-fields: a conversion guardrail with an absolute margin whose treatment values are missing",
)
def docs_result_fields_guardrail_unavailable() -> Any:
    return _guardrail_example(recovered=False)


@call(
    "docs.result_fields.guardrail_recovered",
    "result-fields: the same guardrail with its values present: the score test of the margin rejects",
)
def docs_result_fields_guardrail_recovered() -> Any:
    return _guardrail_example(recovered=True)


# --------------------------------------------------------------------------------------
# route: which of the two routes a contrast takes, and what the option that forces one does
# --------------------------------------------------------------------------------------

# ``auto`` takes the delta method only when all four counts reach the dense count of the row's
# tail: 2,140 at a two-sided 5% level (docs/limitations.md), 1,062 at 10%, 412 at 20%.
DENSE_05 = 2140
DENSE_10 = 1062
DENSE_20 = 412


def _threshold_arms(count: int, side: str, size: int = 6000) -> Arms:
    """Treatment's successes (or failures) at ``count``; every other count well above it."""
    treatment = count if side == "success" else size - count
    return {C: (size // 2, size), T: (treatment, size)}


for _side in ("success", "failure"):
    for _where, _offset in (("below", -1), ("at", 0), ("above", 1)):

        @call(
            f"route.threshold.{_side}_{_where}",
            f"auto at a two-sided 5% level: treatment {_side} count {DENSE_05 + _offset}, "
            f"one {_where} the dense count 2,140"
            if _offset
            else f"auto at a two-sided 5% level: treatment {_side} count exactly the dense count 2,140",
        )
        def _route_threshold(side: str = _side, offset: int = _offset) -> Any:
            return analyze(_threshold_arms(DENSE_05 + offset, side))


@call("route.auto.sparse", "auto, sparse counts: the exact binomial set (the default call)")
def route_auto_sparse() -> Any:
    return analyze(SPARSE, reading={"frame": "polars", "table": True})


@call("route.auto.dense", "auto, dense counts: the delta method, with its counts and dense level")
def route_auto_dense() -> Any:
    return analyze(DENSE, reading={"frame": "polars", "table": True})


@call("route.finite_sample.dense", "finite_sample forces the exact set at dense counts")
def route_finite_sample_dense() -> Any:
    return analyze(DENSE, metrics=[conversion(decision_method=EXACT)], reading={"table": True})


@call("route.finite_sample.sparse", "finite_sample at sparse counts equals auto there")
def route_finite_sample_sparse() -> Any:
    return analyze(SPARSE, metrics=[conversion(decision_method=EXACT)])


@call(
    "route.finite_sample.declared_three_ways",
    "the option on MetricSpec, on run(decision_method=) and on the plan's ExperimentMetric",
)
def route_declared_three_ways() -> Any:
    exact_spec = MethodSpec(name="exact", conversion_inference="finite_sample")
    return {
        "metric_spec": analyze(DENSE, metrics=[conversion(decision_method=EXACT)]),
        "run_argument": analyze(DENSE, reading={"run_options": {"decision_method": EXACT}}),
        "plan_metric": analyze(
            DENSE,
            plan=AnalysisPlan(
                primary=ExperimentMetric(metric="converted", decision_method=exact_spec)
            ),
        ),
        "method_name_is_free": analyze(
            DENSE,
            metrics=[
                conversion(decision_method=Method(name="anything", conversion_inference="auto"))
            ],
        ),
    }


@call(
    "route.sensitivity.exact_beside_delta",
    "dense counts: auto decides by the delta method, a finite_sample sensitivity row sits beside it",
)
def route_sensitivity_exact() -> Any:
    return analyze(DENSE, metrics=[conversion(sensitivity_methods=(EXACT,))])


@call(
    "route.sensitivity.auto_beside_exact",
    "sparse counts: a finite_sample decision and an auto sensitivity row give the same set",
)
def route_sensitivity_auto() -> Any:
    return analyze(SPARSE, metrics=[conversion(decision_method=EXACT, sensitivity_methods=(AUTO,))])


for _alpha, _alternative, _dense in (
    (0.10, "two-sided", DENSE_10),
    (0.20, "two-sided", DENSE_20),
    (0.05, "greater", DENSE_10),
    (0.05, "less", DENSE_10),
):

    @call(
        f"route.threshold.alpha_{_alpha}_{_alternative}",
        f"the dense count follows the row's tail: {_dense:,} at alpha={_alpha} {_alternative}, "
        "one below and at it",
    )
    def _route_alpha(
        alpha: float = _alpha, alternative: str = _alternative, m: int = _dense
    ) -> Any:
        chosen = plan(alpha=alpha, alternative=alternative)
        return {
            "below": analyze(_threshold_arms(m - 1, "success", 4000), plan=chosen),
            "at": analyze(_threshold_arms(m, "success", 4000), plan=chosen),
        }


@call(
    "route.threshold.control_side",
    "the rule reads all four counts: control successes and control failures one below and at 2,140",
)
def route_threshold_control() -> Any:
    size = 6000
    return {
        f"control_{side}_{where}": analyze(
            {C: (count if side == "success" else size - count, size), T: (size // 2, size)}
        )
        for side in ("success", "failure")
        for where, count in (("below", DENSE_05 - 1), ("at", DENSE_05))
    }


# --------------------------------------------------------------------------------------
# level: alpha and the alternative
# --------------------------------------------------------------------------------------

for _name, _alpha, _about in (
    ("default", 0.05, "the default"),
    ("typical_0.10", 0.10, "a typical value"),
    ("typical_0.01", 0.01, "a typical value"),
    ("nuisance_above", 3.3e-5, "just above 3.2e-5, where the nuisance budget stops being 1e-6"),
    ("nuisance_below", 3.1e-5, "just below 3.2e-5: the nuisance budget is alpha / 32"),
    ("small_1e-7", 1e-7, "near the lower end, still served"),
    ("solver_floor_at", 3.2e-8, "the lowest alpha the endpoint solver serves"),
    ("solver_floor_below", 3.1e-8, "just below the solver floor: the row is unavailable"),
    ("tiny_1e-12", 1e-12, "far below the solver floor"),
    ("large_0.99", 0.99, "near the upper end"),
    ("large_0.999999", 0.999999, "the upper end"),
):

    @call(f"level.alpha.{_name}", f"two-sided alpha={_alpha}: {_about}")
    def _level_alpha(alpha: float = _alpha) -> Any:
        return {
            "sparse": analyze(SPARSE, plan=plan(alpha=alpha)),
            "strong": analyze(SPARSE_STRONG, plan=plan(alpha=alpha)),
            "zero_control": analyze({C: (0, 50), T: (5, 50)}, plan=plan(alpha=alpha)),
        }


@call("level.alpha.outside_range", "alpha at and beyond both ends of (0, 1), and not a number")
def level_alpha_outside() -> Any:
    return {
        repr(alpha): attempt(lambda a=alpha: analyze(SPARSE, plan=plan(alpha=a)))
        for alpha in (0.0, -0.05, 1.0, 1.5, float("nan"), "0.05", None)
    }


for _alternative in ("two-sided", "greater", "less"):

    @call(
        f"level.alternative.{_alternative}",
        f"alternative={_alternative!r}: set geometry, display and decision alpha, p-value",
    )
    def _level_alternative(alternative: str = _alternative) -> Any:
        chosen = plan(alternative=alternative)
        return {
            "sparse": analyze(SPARSE, plan=chosen, reading={"frame": "polars"}),
            "reversed": analyze({C: SPARSE[T], T: SPARSE[C]}, plan=chosen),
            "dense_exact": analyze(DENSE, plan=chosen, metrics=[conversion(decision_method=EXACT)]),
        }


@call(
    "level.alternative.directional_alpha",
    "a directional alpha doubles for display: 0.49 is served, 0.5 and above cannot be shown",
)
def level_directional_alpha() -> Any:
    return {
        f"{alternative}:{alpha}": attempt(
            lambda a=alpha, s=alternative: analyze(SPARSE, plan=plan(alpha=a, alternative=s))
        )
        for alternative in ("greater", "less")
        for alpha in (0.10, 0.49, 0.5, 0.75)
    }


@call("level.alternative.unknown", "an alternative that is not one of the three names")
def level_alternative_unknown() -> Any:
    return {
        repr(value): attempt(lambda v=value: analyze(SPARSE, plan=plan(alternative=v)))
        for value in ("both", "two_sided", "", None, 1)
    }


@call(
    "level.split.three_arms",
    "two treatment arms split the primary's alpha in two; each row is cut at alpha / 2",
)
def level_split_three_arms() -> Any:
    return {
        "three_arms": analyze(THREE_ARMS, plan=plan()),
        "three_arms_greater": analyze(THREE_ARMS, plan=plan(alternative="greater")),
        "alone": analyze(SPARSE, plan=plan()),
        "undeclared_plan": analyze(THREE_ARMS),
    }


def metrics_frame(columns: Mapping[str, Arms]) -> pl.DataFrame:
    """One outcome column per named table of arms; the tables share their arm sizes."""
    first = units(next(iter(columns.values())))
    data: dict[str, list[Any]] = {
        "user_id": [unit for unit, _, _ in first],
        "variant": [arm for _, arm, _ in first],
    }
    for name, arms in columns.items():
        data[name] = [value for _, _, value in units(arms)]
    return pl.DataFrame(data)


def metric_count_rows(columns: Mapping[str, Arms]) -> list[dict[str, Any]]:
    """`count_rows` for several conversion metrics at once."""
    return [row for name, arms in columns.items() for row in count_rows(arms, metric=name)]


@call(
    "level.split.two_primaries",
    "two primary conversion metrics split alpha; the same metric as the sole primary does not",
)
def level_split_two_primaries() -> Any:
    frame = metrics_frame({"a": SPARSE, "b": SPARSE_STRONG})
    metrics = [conversion("a"), conversion("b")]
    return {
        "both": analyze(frame, metrics=metrics, plan=AnalysisPlan(primary=("a", "b"))),
        "a_alone": analyze(frame, metrics=[conversion("a")], plan=AnalysisPlan(primary="a")),
    }


# --------------------------------------------------------------------------------------
# null: guardrail margins, the shifted relative null and the absolute (score) null
# --------------------------------------------------------------------------------------


def guardrail(direction: str, **margin: float) -> dict[str, Any]:
    """Binding options for ``converted`` as a guardrail with a preferred direction and margin."""
    return {
        "metrics": [conversion(preferred_direction=direction)],
        "plan": AnalysisPlan(guardrails=(ExperimentMetric(metric="converted", **margin),)),
    }


for _direction in ("increase", "decrease"):

    @call(
        f"null.guardrail.{_direction}",
        f"a guardrail preferring {_direction}: no margin, relative margins, absolute margins",
    )
    def _null_guardrail(direction: str = _direction) -> Any:
        out = {"no_margin": analyze(SPARSE, **guardrail(direction))}
        for margin in (0.05, 0.10, 0.5, 0.999):
            out[f"margin={margin}"] = analyze(SPARSE, **guardrail(direction, margin=margin))
        for margin_abs in (0.01, 0.02, 0.2):
            out[f"margin_abs={margin_abs}"] = analyze(
                SPARSE, **guardrail(direction, margin_abs=margin_abs)
            )
        return out


@call(
    "null.guardrail.margin_edges",
    "margins at and beyond their ends: 0, negative, 1 (a null lift of -100%), both at once",
)
def null_margin_edges() -> Any:
    return {
        name: attempt(lambda m=margin: analyze(SPARSE, **guardrail("increase", **m)))
        for name, margin in (
            ("margin=0", {"margin": 0.0}),
            ("margin=-0.1", {"margin": -0.1}),
            ("margin=1", {"margin": 1.0}),
            ("margin=2", {"margin": 2.0}),
            ("margin_abs=0", {"margin_abs": 0.0}),
            ("margin_abs=1", {"margin_abs": 1.0}),
            ("margin_abs=1.5", {"margin_abs": 1.5}),
            ("both", {"margin": 0.1, "margin_abs": 0.02}),
            ("margin=inf", {"margin": float("inf")}),
        )
    }


@call(
    "null.guardrail.neutral_direction",
    "a guardrail with no preferred direction, and one preferring neutral",
)
def null_guardrail_neutral() -> Any:
    guard = AnalysisPlan(guardrails=("converted",))
    return {
        "undeclared": attempt(lambda: analyze(SPARSE, plan=guard)),
        "neutral": attempt(
            lambda: analyze(SPARSE, metrics=[conversion(preferred_direction="neutral")], plan=guard)
        ),
    }


@call(
    "null.shifted.zero_cells",
    "a shifted null where a cell is empty: zero control, zero treatment and both, each direction",
)
def null_shifted_zero_cells() -> Any:
    return {
        f"{name}:{direction}": analyze(arms, **guardrail(direction, margin=0.2))
        for name, arms in (
            ("zero_control", {C: (0, 50), T: (5, 50)}),
            ("zero_treatment", {C: (5, 50), T: (0, 50)}),
            ("zero_both", {C: (0, 50), T: (0, 50)}),
        )
        for direction in ("increase", "decrease")
    }


@call(
    "null.shifted.structural_rejection",
    "a null ratio above 1 / (control's lower bound): rejected on the nuisance domain alone, p = the budget",
)
def null_structural_rejection() -> Any:
    return {
        "decrease:margin=5": analyze(
            {C: (100, 200), T: (100, 200)}, **guardrail("decrease", margin=5)
        ),
        "decrease:margin=1.5": analyze(
            {C: (100, 200), T: (100, 200)}, **guardrail("decrease", margin=1.5)
        ),
        "all_convert:margin=0.02": analyze(
            {C: (200, 200), T: (200, 200)}, **guardrail("decrease", margin=0.02)
        ),
    }


@call(
    "null.absolute.dense",
    "an absolute margin at dense counts: the additive interval decides and no count evidence is kept",
)
def null_absolute_dense() -> Any:
    return {
        "auto": analyze(DENSE, **guardrail("increase", margin_abs=0.01)),
        "exact": analyze(
            DENSE,
            metrics=[conversion(preferred_direction="increase", decision_method=EXACT)],
            plan=AnalysisPlan(guardrails=(ExperimentMetric(metric="converted", margin_abs=0.01),)),
        ),
        "relative_auto": analyze(DENSE, **guardrail("increase", margin=0.05)),
    }


@call(
    "null.absolute.score_edges",
    "the score test of an absolute margin at empty and full cells and at one unit per arm",
)
def null_absolute_score_edges() -> Any:
    return {
        name: analyze(arms, **guardrail(direction, margin_abs=0.05))
        for name, arms, direction in (
            ("zero_control", {C: (0, 40), T: (6, 40)}, "increase"),
            ("zero_treatment", {C: (6, 40), T: (0, 40)}, "increase"),
            ("zero_both", {C: (0, 40), T: (0, 40)}, "increase"),
            ("all_both", {C: (40, 40), T: (40, 40)}, "decrease"),
            ("all_control", {C: (40, 40), T: (30, 40)}, "increase"),
            ("one_each", {C: (1, 1), T: (0, 1)}, "increase"),
            ("unequal", {C: (3, 17), T: (40, 251)}, "decrease"),
        )
    }


# --------------------------------------------------------------------------------------
# counts: the documented table of observations, and the edges of the count lattice
# --------------------------------------------------------------------------------------

COUNT_CASES: dict[str, tuple[Arms, str]] = {
    "both_have_events": ({C: (7, 60), T: (15, 60)}, "the empirical ratio and a finite set"),
    "zero_treatment": ({C: (5, 50), T: (0, 50)}, "a point of exactly -1 and a finite set"),
    "zero_control": ({C: (0, 50), T: (5, 50)}, "no point; a finite lower end, no upper end"),
    "zero_both": ({C: (0, 50), T: (0, 50)}, "no point; the whole support"),
    "all_both": ({C: (50, 50), T: (50, 50)}, "every unit converts in both arms"),
    "all_control": ({C: (50, 50), T: (40, 50)}, "every control unit converts"),
    "all_treatment": ({C: (40, 50), T: (50, 50)}, "every treatment unit converts"),
    "one_unit_each": ({C: (1, 1), T: (0, 1)}, "one unit per arm"),
    "one_unit_each_equal": ({C: (1, 1), T: (1, 1)}, "one unit per arm, both converting"),
    "one_control_unit": ({C: (1, 1), T: (30, 80)}, "a single control unit"),
    "one_treatment_unit": ({C: (30, 80), T: (0, 1)}, "a single treatment unit"),
    "one_control_unit_empty": ({C: (0, 1), T: (30, 80)}, "a single control unit, not converting"),
    "one_success_each": ({C: (1, 500), T: (1, 500)}, "one success per arm"),
    "equal_rates": ({C: (20, 100), T: (40, 200)}, "equal rates in unequal arms"),
    "unequal_arms": ({C: (3, 17), T: (40, 251)}, "unequal arms"),
    "ten_to_one": ({C: (4, 40), T: (55, 400)}, "a 10:1 allocation"),
}

for _name, (_arms, _about) in COUNT_CASES.items():

    @call(f"counts.{_name}", f"{_about}, under each alternative")
    def _counts(arms: Arms = _arms) -> Any:
        return {
            alternative: analyze(
                arms,
                plan=plan(alternative=alternative),
                reading={"frame": "polars", "table": True} if alternative == "two-sided" else None,
            )
            for alternative in ("two-sided", "greater", "less")
        }


@call(
    "counts.enumeration_window",
    "control arms of 256 and 257 units: the largest fully enumerated arm and the first windowed one",
)
def counts_enumeration_window() -> Any:
    return {
        str(size): analyze({C: (size // 8, size), T: (size // 6, size)})
        for size in (255, 256, 257, 258, 1024)
    }


@call(
    "counts.large_sparse",
    "large arms at rare rates stay exact: 100,000 and 4,000,000 units with a handful of events",
)
def counts_large_sparse() -> Any:
    return {
        "100k": analyze_counts({C: (30, 100_000), T: (52, 100_000)}),
        "4M": analyze_counts({C: (400, 4_000_000), T: (470, 4_000_000)}),
        "4M_exact_dense_side": analyze_counts(
            {C: (400, 4_000_000), T: (470, 4_000_000)}, plan=plan(alternative="greater")
        ),
        "100M_single_events": analyze_counts({C: (1, 100_000_000), T: (9, 100_000_000)}),
    }


@call(
    "counts.arm_ceiling",
    "an arm of exactly 1,000,000,000 units is served; one more is unavailable; dense counts pass at any size",
)
def counts_arm_ceiling() -> Any:
    ceiling = 1_000_000_000
    return {
        "at": analyze_counts({C: (2, ceiling), T: (9, ceiling)}),
        "control_over": analyze_counts({C: (2, ceiling + 1), T: (9, ceiling)}),
        "treatment_over": analyze_counts({C: (2, ceiling), T: (9, ceiling + 1)}),
        "dense_over_auto": analyze_counts(
            {C: (5_000_000, 2 * ceiling), T: (5_010_000, 2 * ceiling)}
        ),
        "dense_over_exact": analyze_counts(
            {C: (5_000_000, 2 * ceiling), T: (5_010_000, 2 * ceiling)},
            metrics=[conversion(decision_method=EXACT)],
        ),
    }


@call(
    "counts.float_margin",
    "100,000,000 units per arm: alpha=5e-8 is below what the float margin leaves and is unavailable, "
    "2e-7 is served; a structurally rejected null is still answered",
)
def counts_float_margin() -> Any:
    arms = {C: (30, 100_000_000), T: (90, 100_000_000)}
    full = {C: (60_000_000, 100_000_000), T: (60_000_100, 100_000_000)}
    return {
        "dominated": analyze_counts(arms, plan=plan(alpha=5e-8)),
        "dominated_greater": analyze_counts(arms, plan=plan(alpha=4e-8, alternative="greater")),
        "served_greater": analyze_counts(arms, plan=plan(alpha=5e-8, alternative="greater")),
        "served": analyze_counts(arms, plan=plan(alpha=2e-7)),
        "structural": analyze_counts(
            full,
            metrics=[conversion(preferred_direction="decrease", decision_method=EXACT)],
            plan=AnalysisPlan(
                alpha=5e-8, guardrails=(ExperimentMetric(metric="converted", margin=1.0),)
            ),
        ),
    }


@call(
    "counts.beyond_2_53",
    "arm sizes at neighbouring integers above 2**53: counts are kept as integers on the delta route",
)
def counts_beyond_2_53() -> Any:
    big = 2**53
    return {
        "even": analyze_counts({C: (2**52, big + 2), T: (2**52 + 2**30, big + 4)}),
        "odd": analyze_counts({C: (2**52, big + 1), T: (2**52 + 2**30, big + 3)}),
        "exact_refused_size": analyze_counts(
            {C: (2**52, big + 1), T: (2**52 + 2**30, big + 3)},
            metrics=[conversion(decision_method=EXACT)],
        ),
        "near_overflow": analyze_counts({C: (2**61, 2**62), T: (2**61 + 2**40, 2**62)}),
        "past_int64": attempt(
            lambda: analyze_counts({C: (2**62, 2**63), T: (2**62 + 2**40, 2**63)})
        ),
    }


@call(
    "counts.symmetry",
    "swapping successes with failures keeps the p-value of no effect up to its last digits; "
    "swapping the two arms does not keep it",
)
def counts_symmetry() -> Any:
    return {
        "base": analyze({C: (12, 200), T: (25, 200)}),
        "arms_swapped": analyze({C: (25, 200), T: (12, 200)}),
        "failures": analyze({C: (188, 200), T: (175, 200)}),
        "failures_swapped": analyze({C: (175, 200), T: (188, 200)}),
    }


# --------------------------------------------------------------------------------------
# inputs: dataframe libraries, storage types, row order, missing values
# --------------------------------------------------------------------------------------

for _backend in ("polars", "pandas", "pyarrow"):

    @call(
        f"backend.{_backend}",
        f"a {_backend} frame in; the readout frame in its own library and in each named one",
    )
    def _backend_call(backend: str = _backend) -> Any:
        experiment, reader = bind(summary_frame(SPARSE, backend=backend))
        readout = run(experiment, reader).readout()
        out = {"rows": list(readout), "native_type": type(readout.to_frame()).__module__}
        out["native"] = attempt(readout.to_frame)
        for target in ("polars", "pandas", "pyarrow"):
            out[f"to_{target}"] = attempt(lambda t=target: readout.to_frame(backend=t))
        out["zero_control_native"] = attempt(
            lambda: (
                run(*bind(summary_frame({C: (0, 50), T: (5, 50)}, backend=backend)))
                .readout()
                .to_frame()
            )
        )
        return out


@call(
    "backend.storage_types",
    "the 0/1 column stored as Boolean, integer, float, Decimal and unsigned: one result",
)
def backend_storage_types() -> Any:
    casts: dict[str, Callable[[int], Any]] = {
        "bool": bool,
        "int": int,
        "float": float,
        "decimal": lambda value: Decimal(value),
    }
    out = {name: analyze(summary_frame(SPARSE, cast=cast)) for name, cast in casts.items()}
    frame = summary_frame(SPARSE)
    for name, dtype in (("uint8", pl.UInt8), ("int8", pl.Int8), ("float32", pl.Float32)):
        out[name] = analyze(frame.with_columns(pl.col("converted").cast(dtype)))
    out["string"] = analyze(frame.with_columns(pl.col("converted").cast(pl.String)))
    return out


@call("backend.row_order", "the rows in three other orders: the result does not move")
def backend_row_order() -> Any:
    return {
        "as_built": analyze(SPARSE),
        **{f"shuffle_{seed}": analyze(summary_frame(SPARSE, shuffle=seed)) for seed in (1, 2, 3)},
        "arms_reversed": analyze({T: SPARSE[T], C: SPARSE[C]}),
    }


def with_missing(arms: Arms, missing: Mapping[str, int]) -> pl.DataFrame:
    """A summary frame whose last ``missing[arm]`` outcomes of each arm are null."""
    rows = units(arms)
    left = dict(missing)
    values: list[int | None] = []
    for _, arm, value in reversed(rows):
        if left.get(arm, 0) > 0:
            left[arm] -= 1
            values.append(None)
        else:
            values.append(value)
    values.reverse()
    return pl.DataFrame(
        {
            "user_id": [unit for unit, _, _ in rows],
            "variant": [arm for _, arm, _ in rows],
            "converted": values,
        }
    )


@call(
    "missing.outcome_values",
    "null outcomes under each missing-value policy: which units are counted in the set",
)
def missing_outcome_values() -> Any:
    frame = with_missing(SPARSE, {C: 10, T: 30})
    out = {
        policy: attempt(lambda p=policy: analyze(frame, metrics=[conversion(missing=p)]))
        for policy in ("error", "zero", "skip", "impute", "drop")
    }
    out["nan_float"] = attempt(
        lambda: analyze(
            frame.with_columns(pl.col("converted").cast(pl.Float64).fill_null(float("nan")))
        )
    )
    out["all_missing_in_treatment"] = attempt(
        lambda: analyze(with_missing(SPARSE, {T: 200}), metrics=[conversion(missing="skip")])
    )
    return out


@call(
    "missing.arms",
    "an arm with no units, a control label that is absent, a single arm, a null arm label",
)
def missing_arms() -> Any:
    frame = summary_frame(SPARSE)
    return {
        "control_absent": attempt(lambda: analyze(frame, control="holdout")),
        "single_arm": attempt(lambda: analyze({C: (12, 200)})),
        "empty_frame": attempt(lambda: analyze(frame.head(0))),
        "null_label": attempt(
            lambda: analyze(
                frame.with_columns(
                    pl.when(pl.col("user_id") == "c0000000")
                    .then(None)
                    .otherwise(pl.col("variant"))
                    .alias("variant")
                )
            )
        ),
        "duplicate_unit": attempt(lambda: analyze(pl.concat([frame, frame.head(1)]))),
    }


# --------------------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------------------


def clustered_frame(arms: Arms, per_cluster: int = 10) -> pl.DataFrame:
    """A summary frame with a ``cluster`` column of ``per_cluster`` consecutive units."""
    frame = summary_frame(arms)
    return frame.with_columns(
        (pl.col("variant") + "-" + (pl.int_range(pl.len()) // per_cluster).cast(pl.String)).alias(
            "cluster"
        )
    )


def covariate_frame(arms: Arms, seed: int = 5) -> pl.DataFrame:
    """A summary frame with a seeded pre-period covariate ``pre``."""
    frame = summary_frame(arms)
    rng = random.Random(seed)
    return frame.with_columns(pl.Series("pre", [rng.gauss(0.0, 1.0) for _ in range(frame.height)]))


@call(
    "refusal.declaration.metric_type",
    "finite_sample on a metric that is not a conversion or retention rate, however it is declared",
)
def refusal_metric_type() -> Any:
    frame = summary_frame(SPARSE).with_columns(pl.lit(1.0).alias("weight"))
    return {
        "mean:metric_spec": attempt(
            lambda: analyze(
                frame, metrics=[MetricSpec(name="converted", type="mean", decision_method=EXACT)]
            )
        ),
        "mean:run_argument": attempt(
            lambda: analyze(
                frame,
                metrics=[MetricSpec(name="converted", type="mean")],
                reading={"run_options": {"decision_method": EXACT}},
            )
        ),
        "mean:sensitivity": attempt(
            lambda: analyze(
                frame,
                metrics=[MetricSpec(name="converted", type="mean", sensitivity_methods=(EXACT,))],
            )
        ),
        "ratio": attempt(
            lambda: analyze(
                frame,
                metrics=[
                    MetricSpec(
                        name="rate",
                        type="ratio",
                        numerator="converted",
                        denominator="weight",
                        decision_method=EXACT,
                    )
                ],
            )
        ),
        "quantile": attempt(
            lambda: analyze(
                frame,
                metrics=[
                    MetricSpec(
                        name="converted", type="quantile", quantile=0.5, decision_method=EXACT
                    )
                ],
            )
        ),
        "mixed_metrics:run_argument": attempt(
            lambda: analyze(
                frame,
                metrics=[conversion(), MetricSpec(name="weight", type="mean")],
                reading={"run_options": {"decision_method": EXACT}},
            )
        ),
    }


@call(
    "refusal.declaration.cuped",
    "finite_sample on a CUPED-adjusted method; CUPED under auto is served by the adjusted route",
)
def refusal_cuped() -> Any:
    frame = covariate_frame(SPARSE)
    return {
        "method": attempt(
            lambda: Method(
                name="cuped_exact",
                variance_reduction="cuped",
                covariates=None,
                conversion_inference="finite_sample",
            )
        ),
        "method_spec": attempt(
            lambda: MethodSpec(
                name="cuped_exact", variance_reduction="cuped", conversion_inference="finite_sample"
            )
        ),
        "cuped_auto_decision": attempt(
            lambda: analyze(
                frame, metrics=[conversion(decision_method=Method.cuped(covariates="pre"))]
            )
        ),
        "cuped_sensitivity_beside_exact": attempt(
            lambda: analyze(
                frame,
                metrics=[
                    conversion(
                        decision_method=EXACT,
                        sensitivity_methods=(Method.cuped(covariates="pre"),),
                    )
                ],
            )
        ),
    }


@call(
    "refusal.unsupported.cluster",
    "finite_sample with clustered units is refused; auto with a cluster takes the clustered route",
)
def refusal_cluster() -> Any:
    frame = clustered_frame(SPARSE)
    return {
        "finite_sample": analyze(
            frame, metrics=[conversion(decision_method=EXACT)], cluster="cluster"
        ),
        "auto": analyze(frame, cluster="cluster"),
        "finite_sample_sensitivity": analyze(
            frame, metrics=[conversion(sensitivity_methods=(EXACT,))], cluster="cluster"
        ),
    }


@call(
    "refusal.unsupported.prior",
    "finite_sample with an informative prior is refused; auto keeps the exact set and adds a posterior",
)
def refusal_prior() -> Any:
    prior = Normal(mu=0.0, sigma=0.3)
    return {
        "finite_sample:metric": analyze(
            SPARSE, metrics=[conversion(prior=prior, decision_method=EXACT)]
        ),
        "finite_sample:run": analyze(
            SPARSE, reading={"run_options": {"prior": prior, "decision_method": EXACT}}
        ),
        "auto_sparse": analyze(SPARSE, metrics=[conversion(prior=prior)]),
        "auto_dense": analyze(DENSE, metrics=[conversion(prior=prior)]),
        "auto_zero_control": analyze({C: (0, 50), T: (5, 50)}, metrics=[conversion(prior=prior)]),
    }


HALF = Randomized(control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent")


@call(
    "refusal.unsupported.sequential",
    "finite_sample under sequential inference is refused; auto under it is another unit's route",
)
def refusal_sequential() -> Any:
    out = {}
    for kind in ("always_valid", "asymptotic_mean"):
        for name, method in (("finite_sample", EXACT), ("auto", None)):
            out[f"{kind}:{name}"] = attempt(
                lambda k=kind, m=method: analyze(
                    SPARSE,
                    design=HALF,
                    metrics=[conversion(decision_method=m)],
                    plan=plan(inference=InferenceSpec(kind=k)),
                    reading={"decisions": False},
                )
            )
    return out


@call(
    "refusal.columns.outcome_domain",
    "a conversion column that is not 0/1: counts, fractions, negatives, text, a missing column",
)
def refusal_outcome_domain() -> Any:
    frame = summary_frame(SPARSE)
    edits: dict[str, Any] = {
        "count_2": pl.when(pl.col("user_id") == "t0000000").then(2).otherwise(pl.col("converted")),
        "negative": pl.when(pl.col("user_id") == "t0000000")
        .then(-1)
        .otherwise(pl.col("converted")),
        "fraction": pl.when(pl.col("user_id") == "t0000000")
        .then(0.5)
        .otherwise(pl.col("converted").cast(pl.Float64)),
        "infinite": pl.when(pl.col("user_id") == "t0000000")
        .then(float("inf"))
        .otherwise(pl.col("converted").cast(pl.Float64)),
        "text": pl.col("converted").cast(pl.String) + "x",
    }
    out = {
        name: attempt(lambda e=edit: analyze(frame.with_columns(e.alias("converted"))))
        for name, edit in edits.items()
    }
    out["column_absent"] = attempt(lambda: analyze(frame.drop("converted")))
    out["value_column_absent"] = attempt(
        lambda: analyze(frame, metrics=[conversion("rate", value_column="nope")])
    )
    return out


@call(
    "refusal.unsupported.metric_options",
    "options a summary conversion metric does not take: windows, bands, winsorization, a quantile",
)
def refusal_metric_options() -> Any:
    return {
        "window_days": attempt(lambda: analyze(SPARSE, metrics=[conversion(window_days=7)])),
        "threshold_days": attempt(lambda: analyze(SPARSE, metrics=[conversion(threshold_days=7)])),
        "retention_on_summary": attempt(
            lambda: analyze(
                SPARSE, metrics=[MetricSpec(name="converted", type="retention", threshold_days=7)]
            )
        ),
        "retention_no_band": attempt(
            lambda: analyze(SPARSE, metrics=[MetricSpec(name="converted", type="retention")])
        ),
        "winsorization": attempt(
            lambda: analyze(
                SPARSE,
                metrics=[conversion(winsorization=increment.Winsorization(upper_percentile=0.99))],
            )
        ),
        "quantile": attempt(lambda: analyze(SPARSE, metrics=[conversion(quantile=0.5)])),
        "numerator": attempt(lambda: analyze(SPARSE, metrics=[conversion(numerator="converted")])),
    }


@call(
    "refusal.types",
    "wrong argument types: the option's value, the method, the metric list, counts that are not counts",
)
def refusal_types() -> Any:
    return {
        "conversion_inference=exact": attempt(
            lambda: Method(name="m", conversion_inference="exact")
        ),
        "conversion_inference=True": attempt(lambda: Method(name="m", conversion_inference=True)),
        "conversion_inference=None": attempt(lambda: Method(name="m", conversion_inference=None)),
        "method_spec=asymptotic": attempt(
            lambda: MethodSpec(name="m", conversion_inference="asymptotic")
        ),
        "decision_method=str": attempt(
            lambda: analyze(SPARSE, metrics=[conversion(decision_method="finite_sample")])
        ),
        "run_decision_method=str": attempt(
            lambda: analyze(SPARSE, reading={"run_options": {"decision_method": "finite_sample"}})
        ),
        "metrics=None_value": attempt(lambda: analyze(SPARSE, metrics={"converted": None})),
        "metrics=unknown_type": attempt(lambda: analyze(SPARSE, metrics={"converted": "binary"})),
        "counts:successes_above_n": attempt(lambda: analyze_counts({C: (12, 10), T: (5, 10)})),
        "counts:negative": attempt(lambda: analyze_counts({C: (-1, 10), T: (5, 10)})),
        "counts:fractional": attempt(lambda: analyze_counts({C: (1.5, 10), T: (5, 10)})),  # type: ignore[dict-item]
        "counts:zero_units": attempt(lambda: analyze_counts({C: (0, 0), T: (5, 10)})),
        "counts:float_whole": attempt(lambda: analyze_counts({C: (2.0, 10.0), T: (5, 10)})),  # type: ignore[dict-item]
        "counts:bool": attempt(lambda: analyze_counts({C: (True, 10), T: (5, 10)})),
        "counts:string": attempt(lambda: analyze_counts({C: ("2", "10"), T: (5, 10)})),  # type: ignore[dict-item]
    }


# --------------------------------------------------------------------------------------
# ingress: the same per-unit data through every public way data comes in
# --------------------------------------------------------------------------------------

DAY0 = dt.date(2025, 1, 1)

# docs/guides/metric-types.md, "Conversion" and "Retention": the declarations as written there,
# over an occurrence-only fact (``column: null``).
DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: page_view, column: null}
      - {name: purchase, column: null}
      - {name: visit, column: null}
    properties:
      - {name: segment, column: segment, dtype: string, as_of: static}
exposures:
  - {name: enrolled, fact: page_view}
metrics:
  - type: conversion
    name: purchase_rate
    description: "Did the user purchase within the analysis window?"
    entity: user_id
    preferred_direction: increase
    fact: purchase
    window_days: 14
  - type: retention
    name: d7_retention
    description: "User returned at least once during days 7-13 post-exposure"
    entity: user_id
    preferred_direction: increase
    fact: visit
    threshold_days: [7, 14]  # half-open band [7, 14): a return counts on days 7-13
  - type: retention
    name: ever_returned_d7
    description: "User returned at least once on or after day 7"
    entity: user_id
    preferred_direction: increase
    fact: visit
    threshold_days: 7  # unbounded band [7, inf)
experiments:
  - name: demo
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-20
    control_group: control
    breakouts:
      - {property: segment, source: events}
    plan: PLAN
"""


def event_rows(arms: Arms | Segments) -> list[dict[str, Any]]:
    """Warehouse events: every unit is exposed on day 0; a converting unit purchases a minute
    later and returns on day 8 (inside the retention band)."""
    rows = []
    for unit, arm, converted, segment in records(arms):
        shared = {"user_id": unit, "group_id": arm, "experiment_id": "demo", "segment": segment}
        rows.append({**shared, "ts": dt.datetime(2025, 1, 1, 12, 0), "event": "page_view"})
        if converted:
            rows.append({**shared, "ts": dt.datetime(2025, 1, 1, 12, 1), "event": "purchase"})
            rows.append({**shared, "ts": dt.datetime(2025, 1, 9, 12, 0), "event": "visit"})
    # Later events of a user outside the experiment: each fact's data then runs past every
    # enrolled unit's window, so no window is censored as unfinished.
    outside = {"user_id": "background", "group_id": None, "experiment_id": None, "segment": None}
    late = dt.datetime(2025, 1, 25, 12, 0)
    rows.extend({**outside, "ts": late, "event": event} for event in ("purchase", "visit"))
    return rows


def panel_frame(arms: Arms | Segments, *, backend: str = "polars") -> Any:
    """One row per unit per day: the exposure day, and day 8 for a unit that converts."""
    data: dict[str, list[Any]] = {
        key: [] for key in ("user_id", "variant", "ds", "exposed", "segment", "converted", "visit")
    }
    for unit, arm, converted, segment in records(arms):
        for day, purchase, visit in ((0, converted, 0), (8, 0, 1)):
            if day and not converted:
                continue
            data["user_id"].append(unit)
            data["variant"].append(arm)
            data["ds"].append(DAY0 + dt.timedelta(days=day))
            data["exposed"].append(DAY0)
            data["segment"].append(segment)
            data["converted"].append(purchase)
            data["visit"].append(visit)
    if backend == "pandas":
        return pd.DataFrame(data)
    if backend == "pyarrow":
        return pa.table(data)
    return pl.DataFrame(data)


def segmented_frame(arms: Arms | Segments) -> pl.DataFrame:
    """The summary frame with the ``segment`` column the other paths carry."""
    rows = records(arms)
    return pl.DataFrame(
        {
            "user_id": [unit for unit, _, _, _ in rows],
            "variant": [arm for _, arm, _, _ in rows],
            "segment": [segment for _, _, _, segment in rows],
            "converted": [value for _, _, value, _ in rows],
        }
    )


# A publication draws random identifiers; these digests, and the roster source, follow them.
_FOLLOWS_GENERATION = frozenset({"family_id", "identity_hash", "source_snapshot_id"})
_ARTIFACT_NAME = re.compile(r"^artifact:[0-9a-f-]{36}:[0-9a-f-]{36}$")


def without_generation(value: Any, key: str | None = None) -> Any:
    """A recorded artifact reading with whatever follows its random identifiers replaced."""
    if isinstance(value, dict):
        return {
            _ARTIFACT_NAME.sub("<follows the generation>", name): without_generation(item, name)
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [without_generation(item, key) for item in value]
    if isinstance(value, str) and (key in _FOLLOWS_GENERATION or _ARTIFACT_NAME.match(value)):
        return "<follows the generation>"
    return value


def without_directory(value: Any, directory: str) -> Any:
    """A recorded refusal whose temporary definitions directory is replaced by a fixed name."""
    if isinstance(value, dict):
        return {name: without_directory(item, directory) for name, item in value.items()}
    if isinstance(value, list):
        return [without_directory(item, directory) for item in value]
    return value.replace(directory, "<definitions>") if isinstance(value, str) else value


def plan_yaml(plan_text: str, more_metrics: str = "") -> str:
    text = DEFINITIONS.replace("PLAN", plan_text)
    return text.replace("experiments:\n", more_metrics + "experiments:\n", 1)


def through_warehouse(
    arms: Arms,
    read_one: Callable[[Any, Any], Any],
    *,
    plan_text: str = "{primary: purchase_rate}",
    segments: bool = False,
    more_metrics: str = "",
) -> dict[str, Any]:
    """`from_definitions` on an in-memory DuckDB, then the artifact published from it.

    ``segments`` publishes the artifact with the breakout dimension it needs to serve segments.
    """
    import ibis

    from increment.artifacts import (
        BreakoutDimensionRequest,
        WarehouseArtifactStore,
        artifact_context,
        publish_unit_day_artifact,
    )

    extensions = (
        (BreakoutDimensionRequest(property_name="segment", source_name="events"),)
        if segments
        else ()
    )

    out: dict[str, Any] = {}
    connection = ibis.duckdb.connect()
    try:
        connection.raw_sql("SET threads=1")
        connection.create_table("events", pa.Table.from_pylist(event_rows(arms)))
        with TemporaryDirectory() as directory:
            Path(directory, "demo.yaml").write_text(
                plan_yaml(plan_text, more_metrics), encoding="utf-8"
            )
            try:
                experiment, reader = increment.from_definitions(
                    directory, connection, experiment_name="demo"
                )
            except Exception as error:
                refusal = without_directory(raised(error), directory)
                return {"definitions": {"bind": {"$raised": refusal}}}
            with reader:
                out["definitions"] = attempt(lambda: read_one(experiment, reader))
                try:
                    store = WarehouseArtifactStore(connection)
                    reference = publish_unit_day_artifact(
                        experiment, reader, store, extensions=extensions
                    )
                    context = artifact_context(experiment, reader)
                    adopted, adopted_reader = increment.from_unit_day_artifact(
                        store, reference, expected_context=context
                    )
                except Exception as error:
                    out["artifact"] = {"bind": {"$raised": raised(error)}}
                    return out
            with adopted_reader:
                out["artifact"] = without_generation(
                    attempt(lambda: read_one(adopted, adopted_reader))
                )
    finally:
        connection.disconnect()
    return out


def exported_rows(experiment: Any, reader: Any) -> list[dict[str, Any]]:
    """The moment rows `export_moments` writes, read back from its Parquet file."""
    with TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


def every_path(
    arms: Arms,
    *,
    plan_of: Callable[[str], AnalysisPlan | None] = lambda metric: AnalysisPlan(primary=metric),
    plan_text: str = "{primary: purchase_rate}",
    method: Method | None = None,
    metric_options: Mapping[str, Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """One conversion metric, the same units, through the six public ingress paths.

    Frames name the metric ``converted``; the warehouse names it ``purchase_rate`` as the guide
    does. ``method`` is passed to ``run`` so that every path takes it the same way.
    """
    run_options = {} if method is None else {"decision_method": method}
    keep = {"run_options": run_options, **options}

    def read_one(experiment: Any, reader: Any) -> Any:
        return read(experiment, reader, **keep)

    chosen = plan_of("converted")
    metrics = [conversion(**dict(metric_options or {}))]
    out: dict[str, Any] = {}
    summary = bind(arms, metrics=metrics, plan=chosen)
    out["summary"] = attempt(lambda: read_one(*summary))
    out["panel"] = attempt(
        lambda: read_one(
            *from_frame(
                panel_frame(arms),
                shape="panel",
                unit="user_id",
                group="variant",
                date="ds",
                control=C,
                metrics=metrics,
                plan=chosen,
            )
        )
    )
    out["moments"] = attempt(
        lambda: read_one(
            *from_moments(exported_rows(*summary), metrics=metrics, control=C, plan=chosen)
        )
    )
    out["counts"] = attempt(
        lambda: read_one(*from_moments(count_rows(arms), metrics=metrics, control=C, plan=chosen))
    )
    out.update(through_warehouse(arms, read_one, plan_text=plan_text))
    return out


@call(
    "ingress.sparse",
    "sparse counts through summary, panel, exported moments, counts, definitions and artifact",
)
def ingress_sparse() -> Any:
    return every_path(SPARSE, frame="polars")


@call("ingress.zero_control", "zero control conversions through every path: a set with no point")
def ingress_zero_control() -> Any:
    return every_path({C: (0, 60), T: (7, 60)})


@call("ingress.finite_sample", "finite_sample at dense counts through every path")
def ingress_finite_sample() -> Any:
    return every_path(DENSE, method=EXACT)


for _where, _offset in (("below", -1), ("at", 0), ("above", 1)):
    for _side in ("success", "failure"):

        @call(
            f"ingress.threshold.{_side}_{_where}",
            f"capability table: treatment {_side} count one {_where} the dense count, every path"
            if _offset
            else f"capability table: treatment {_side} count at the dense count, every path",
        )
        def _ingress_threshold(side: str = _side, offset: int = _offset) -> Any:
            return every_path(_threshold_arms(DENSE_05 + offset, side, 5000))


@call(
    "ingress.directional_guardrail",
    "a guardrail with a relative margin through every path: the shifted null travels with the plan",
)
def ingress_guardrail() -> Any:
    return every_path(
        SPARSE,
        plan_of=lambda metric: AnalysisPlan(
            guardrails=(ExperimentMetric(metric=metric, margin=0.1),)
        ),
        plan_text="{guardrails: [{metric: purchase_rate, margin: 0.1}]}",
        metric_options={"preferred_direction": "increase"},
    )


def retention_metrics() -> list[MetricSpec]:
    return [
        MetricSpec(
            name="d7_retention", type="retention", value_column="visit", threshold_days=(7, 14)
        ),
        MetricSpec(
            name="ever_returned_d7", type="retention", value_column="visit", threshold_days=7
        ),
    ]


def retention_paths(arms: Arms, *, method: Method | None = None) -> dict[str, Any]:
    """Bounded and unbounded retention on the paths that carry dates: panel, definitions, artifact."""
    run_options = {} if method is None else {"decision_method": method}

    def read_one(experiment: Any, reader: Any) -> Any:
        return read(experiment, reader, run_options=run_options)

    out: dict[str, Any] = {}
    for name, metrics, chosen in (
        ("bounded", retention_metrics()[:1], AnalysisPlan(primary="d7_retention")),
        ("unbounded", retention_metrics()[1:], AnalysisPlan(primary="ever_returned_d7")),
    ):
        out[f"panel:{name}"] = attempt(
            lambda m=metrics, p=chosen: read_one(
                *from_frame(
                    panel_frame(arms),
                    shape="panel",
                    unit="user_id",
                    group="variant",
                    date="ds",
                    control=C,
                    exposure_date="exposed",
                    observation_end=dt.date(2025, 1, 20),
                    metrics=m,
                    plan=p,
                )
            )
        )
    for name, metric in (("bounded", "d7_retention"), ("unbounded", "ever_returned_d7")):
        warehouse = through_warehouse(arms, read_one, plan_text=f"{{primary: {metric}}}")
        out.update({f"{path}:{name}": value for path, value in warehouse.items()})
    return out


@call(
    "ingress.retention.sparse",
    "a bounded and an unbounded retention metric at sparse counts: panel, definitions, artifact",
)
def ingress_retention_sparse() -> Any:
    return retention_paths(SPARSE)


@call(
    "ingress.retention.dense",
    "retention at dense counts takes the delta method, as conversion does",
)
def ingress_retention_dense() -> Any:
    return retention_paths({C: (2400, 5000), T: (2500, 5000)})


@call("ingress.retention.finite_sample", "finite_sample on a dense retention metric")
def ingress_retention_finite_sample() -> Any:
    return retention_paths({C: (2400, 5000), T: (2500, 5000)}, method=EXACT)


@call(
    "ingress.retention.moments",
    "retention moments exported from a panel and read back by from_moments",
)
def ingress_retention_moments() -> Any:
    metrics = retention_metrics()[:1]
    chosen = AnalysisPlan(primary="d7_retention")
    experiment, reader = from_frame(
        panel_frame(SPARSE),
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control=C,
        exposure_date="exposed",
        observation_end=dt.date(2025, 1, 20),
        metrics=metrics,
        plan=chosen,
    )
    rows = exported_rows(experiment, reader)
    return {
        "exported_row_keys": sorted(key for key, value in rows[0].items() if value is not None),
        "replayed": attempt(
            lambda: read(*from_moments(rows, metrics=metrics, control=C, plan=chosen))
        ),
        "replayed_as_conversion": attempt(
            lambda: read(
                *from_moments(rows, metrics=[conversion("d7_retention")], control=C, plan=chosen)
            )
        ),
    }


@call(
    "ingress.backends.panel",
    "the panel path fed by polars, pandas and pyarrow frames",
)
def ingress_panel_backends() -> Any:
    return {
        backend: attempt(
            lambda b=backend: read(
                *from_frame(
                    panel_frame(SPARSE, backend=b),
                    shape="panel",
                    unit="user_id",
                    group="variant",
                    date="ds",
                    control=C,
                    metrics=[conversion()],
                ),
                frame=b,
            )
        )
        for backend in ("polars", "pandas", "pyarrow")
    }


# --------------------------------------------------------------------------------------
# combinations with other units, one call for each documented combination
# --------------------------------------------------------------------------------------

BASE_6000: Arms = {C: (2500, 6000), T: (2600, 6000)}


def family(
    columns: Mapping[str, Arms],
    chosen: AnalysisPlan,
    *,
    counts: bool = False,
    method: Method | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Several conversion metrics under one plan: from a frame, or from counts alone."""
    metrics = [conversion(name, decision_method=method) for name in columns]
    try:
        if counts:
            experiment, reader = from_moments(
                metric_count_rows(columns), metrics=metrics, control=C, plan=chosen
            )
        else:
            experiment, reader = bind(metrics_frame(columns), metrics=metrics, plan=chosen)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **options)


def treatment_at(successes: int) -> Arms:
    return {C: (2500, 6000), T: (successes, 6000)}


SECONDARIES = AnalysisPlan(primary="p", secondaries=("a", "b"))


@call(
    "combo.family.composite_p_value",
    "multiplicity: a BH secondary on the delta route reports its composite p-value: the delta "
    "p-value at or above the dense level, the exact p-value below it, the level itself when the "
    "exact p-value is not below it",
)
def combo_family_composite() -> Any:
    return {
        "delta_above_level": family(
            {"p": BASE_6000, "a": treatment_at(2610), "b": BASE_6000}, SECONDARIES
        ),
        "capped_at_level": family(
            {"p": BASE_6000, "a": treatment_at(2611), "b": BASE_6000}, SECONDARIES
        ),
        "escalated_just_below": family(
            {"p": BASE_6000, "a": treatment_at(2612), "b": BASE_6000}, SECONDARIES
        ),
        "escalated_strong": family(
            {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)},
            SECONDARIES,
            frame="polars",
            table=True,
        ),
    }


@call(
    "combo.family.composite_exact_unavailable",
    "multiplicity: the exact reading is not taken when the dense level is within the nuisance "
    "budget, and is unavailable above the arm ceiling; the row then reports the level",
)
def combo_family_exact_unavailable() -> Any:
    large = {C: (100_000, 400_000), T: (104_000, 400_000)}
    over = {C: (5000, 2_000_000_000), T: (5400, 2_000_000_000)}
    over_base = {C: (5000, 2_000_000_000), T: (5010, 2_000_000_000)}
    return {
        "level_within_budget": family(
            {"p": large, "a": large, "b": {C: (100_000, 400_000), T: (100_100, 400_000)}},
            SECONDARIES,
            counts=True,
        ),
        "arm_above_ceiling": family(
            {"p": over_base, "a": over, "b": over_base}, SECONDARIES, counts=True
        ),
        "exact_reading_dominated": family(
            {
                "p": {C: (110_000, 500_000_000), T: (110_100, 500_000_000)},
                "a": {C: (110_000, 500_000_000), T: (113_000, 500_000_000)},
                "b": {C: (110_000, 500_000_000), T: (110_100, 500_000_000)},
            },
            AnalysisPlan(primary="p", secondaries=("a", "b"), alpha=2e-7),
            counts=True,
        ),
        "dense_at_every_level": family(
            {
                "p": {C: (2**52, 2**53), T: (2**52 + 2**30, 2**53)},
                "a": {C: (2**52, 2**53), T: (2**52 + 2**30, 2**53)},
                "b": {C: (2**52, 2**53), T: (2**52 + 2**20, 2**53)},
            },
            SECONDARIES,
            counts=True,
        ),
    }


@call(
    "combo.family.directional_and_mixed",
    "multiplicity: a directional family, and a family mixing delta-route, exact and mean members",
)
def combo_family_mixed() -> Any:
    frame = metrics_frame({"p": BASE_6000, "a": DENSE_STRONG, "b": {C: (30, 6000), T: (62, 6000)}})
    rng = random.Random(21)
    frame = frame.with_columns(
        pl.Series("revenue", [rng.gauss(10.0, 3.0) for _ in range(frame.height)])
    )
    metrics = [conversion("p"), conversion("a"), conversion("b"), MetricSpec(name="revenue")]
    return {
        "greater": family(
            {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)},
            AnalysisPlan(primary="p", secondaries=("a", "b"), alternative="greater"),
        ),
        "less": family(
            {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)},
            AnalysisPlan(primary="p", secondaries=("a", "b"), alternative="less"),
        ),
        "mixed_members": analyze(
            frame,
            metrics=metrics,
            plan=AnalysisPlan(primary="p", secondaries=("a", "b", "revenue")),
        ),
        "exact_members_only": analyze(
            metrics_frame({"p": SPARSE, "a": SPARSE_STRONG, "b": SPARSE}),
            metrics=[conversion("p"), conversion("a"), conversion("b")],
            plan=SECONDARIES,
        ),
        "q=0.01": family(
            {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)},
            AnalysisPlan(primary="p", secondaries=("a", "b"), q=0.01),
        ),
    }


@call(
    "combo.family.reissue_route",
    "multiplicity: four-metric families in which a selected secondary is cut again at its "
    "corrected level. In relabelled_exact, relabelled_exact_greater and "
    "exact_member_with_search_note every member is selected, so the level reaches its cap and no "
    "row is cut again; directed.family_reissue_relabels has the rows that change route",
)
def combo_family_reissue() -> Any:
    three = AnalysisPlan(primary="p", secondaries=("a", "b", "c"))
    wide: Arms = {C: (3500, 8000), T: (3900, 8000)}
    wide_base: Arms = {C: (3500, 8000), T: (3520, 8000)}
    return {
        "relabelled_exact": family(
            {"p": BASE_6000, "a": DENSE_STRONG, "b": BASE_6000, "c": BASE_6000}, three
        ),
        "still_dense": family({"p": wide_base, "a": wide, "b": wide_base, "c": wide_base}, three),
        "relabelled_exact_greater": family(
            {"p": BASE_6000, "a": DENSE_STRONG, "b": BASE_6000, "c": BASE_6000},
            AnalysisPlan(primary="p", secondaries=("a", "b", "c"), alternative="greater"),
        ),
        "exact_member_reissued": family(
            {"p": SPARSE, "a": SPARSE_STRONG, "b": SPARSE, "c": SPARSE}, three
        ),
        "zero_control_member_reissued": family(
            {"p": SPARSE, "a": {C: (0, 200), T: (30, 200)}, "b": SPARSE, "c": SPARSE}, three
        ),
        "exact_member_with_search_note": family(
            {
                "p": {C: (2500, 5000), T: (2520, 5000)},
                "a": {C: (2500, 5000), T: (2650, 5000)},
                "b": {C: (2500, 5000), T: (2139, 5000)},
                "c": {C: (2500, 5000), T: (2520, 5000)},
            },
            AnalysisPlan(primary="p", secondaries=("a", "b", "c"), alpha=0.0125),
            method=EXACT,
        ),
    }


@call(
    "combo.family.exploratory_selection",
    "multiplicity after the fact: select_exploratory_family over uncorrected conversion rows, "
    "delta-route or exact, reads the same composite and reissues the selected rows; a repeated "
    "metric name and rows a plan already corrected are refused",
)
def combo_exploratory_family() -> Any:
    def rows_of(columns: Mapping[str, Arms], **options: Any) -> list[Any]:
        experiment, reader = bind(
            metrics_frame(columns), metrics=[conversion(name) for name in columns], **options
        )
        return list(run(experiment, reader).readout())

    def selected(rows: Sequence[Any], q: float) -> Any:
        chosen = select_exploratory_family(rows, q=q)
        return {
            "rows": norm(list(chosen)),
            "p_value": [attempt(row.p_value) for row in chosen],
            "stat_sig": [attempt(row.stat_sig) for row in chosen],
        }

    dense = rows_of({"a": DENSE_STRONG, "b": BASE_6000, "c": treatment_at(2640)})
    sparse = rows_of(
        {"a": SPARSE_STRONG, "b": SPARSE, "c": {C: (0, 200), T: (30, 200)}, "d": SPARSE}
    )
    directional = rows_of(
        {"a": SPARSE_STRONG, "b": SPARSE, "c": SPARSE},
        plan=AnalysisPlan(alternative="greater"),
    )
    return {
        "dense:q=0.1": attempt(lambda: selected(dense, 0.1)),
        "dense:q=0.001": attempt(lambda: selected(dense, 0.001)),
        "sparse:q=0.1": attempt(lambda: selected(sparse, 0.1)),
        "mixed:q=0.05": attempt(lambda: selected([*dense, *sparse[:1]], 0.05)),
        "directional:q=0.1": attempt(lambda: selected(directional, 0.1)),
        "already_corrected": attempt(lambda: selected(list(selected_rows(dense)), 0.1)),
    }


def selected_rows(rows: Sequence[Any]) -> Sequence[Any]:
    return select_exploratory_family(rows, q=0.1)


BREAKOUT_SEGMENTS: Segments = {
    "dense": {C: (2500, 5000), T: (2650, 5000)},
    "sparse": {C: (6, 120), T: (19, 120)},
    "straddle": {C: (2500, 5000), T: (2139, 5000)},
    "empty_control": {C: (0, 40), T: (6, 40)},
}


def breakout_paths(segments: Segments, chosen: AnalysisPlan, plan_text: str) -> dict[str, Any]:
    """The breakout view of one conversion metric through every path that carries segments."""
    view = View.breakout(())

    def read_one(experiment: Any, reader: Any) -> Any:
        return read(experiment, reader, view=view, decisions=False)

    out: dict[str, Any] = {}
    summary = None
    try:
        summary = bind(segmented_frame(segments), plan=chosen, breakouts=["segment"])
    except Exception as error:
        out["summary"] = {"bind": {"$raised": raised(error)}}
    if summary is not None:
        out["summary"] = attempt(lambda: read_one(*summary))
        out["moments"] = attempt(
            lambda: read_one(
                *from_moments(
                    exported_rows(*summary), metrics=[conversion()], control=C, plan=chosen
                )
            )
        )
    out["panel"] = attempt(
        lambda: read_one(
            *from_frame(
                panel_frame(segments),
                shape="panel",
                unit="user_id",
                group="variant",
                date="ds",
                control=C,
                metrics=[conversion()],
                plan=chosen,
                breakouts=["segment"],
            )
        )
    )
    out.update(through_warehouse(segments, read_one, plan_text=plan_text, segments=True))
    return out


@call(
    "combo.breakout.routes",
    "segments: dense, sparse and threshold-straddling segments of one conversion metric are each "
    "routed by their own counts, on every path that carries segments; saved moments refuse",
)
def combo_breakout_routes() -> Any:
    return breakout_paths(
        BREAKOUT_SEGMENTS, AnalysisPlan(primary="converted"), "{primary: purchase_rate}"
    )


for _correction in ("none", "bonferroni", "bh"):

    @call(
        f"combo.breakout.view_multiplicity_{_correction}",
        f"segments under view_multiplicity correction={_correction!r}: only BH reads composite "
        "p-values and reissues selected rows",
    )
    def _combo_breakout_multiplicity(correction: str = _correction) -> Any:
        chosen = AnalysisPlan(
            primary="converted", view_multiplicity=MultiplicitySpec(correction=correction)
        )
        frame = segmented_frame(BREAKOUT_SEGMENTS)
        return read(
            *bind(frame, plan=chosen, breakouts=["segment"]),
            view=View.breakout(()),
            decisions=False,
            frame="polars",
        )


@call(
    "combo.breakout.heterogeneity",
    "heterogeneity over conversion segments: exact segments enter through their count-based sets",
)
def combo_breakout_heterogeneity() -> Any:
    from increment.estimators import segment_heterogeneity

    def summarize(segments: Segments) -> Any:
        view = View.breakout(())
        experiment, reader = bind(segmented_frame(segments), breakouts=["segment"])
        result = run(experiment.with_views(view), reader, views=(view,))
        return segment_heterogeneity(result.readout(view))

    return {
        "mixed_routes": attempt(lambda: summarize(BREAKOUT_SEGMENTS)),
        "sparse_only": attempt(
            lambda: summarize(
                {
                    "one": {C: (6, 120), T: (19, 120)},
                    "two": {C: (9, 150), T: (12, 150)},
                    "three": {C: (4, 90), T: (15, 90)},
                }
            )
        ),
    }


def encouragement_frame(arms: Arms, takers: Mapping[str, int]) -> pl.DataFrame:
    """A summary frame with an uptake column: the first ``takers[arm]`` units of an arm took it."""
    frame = summary_frame(arms)
    taken: list[int] = []
    for label, (_, size) in arms.items():
        taken += [int(index < takers.get(label, 0)) for index in range(size)]
    return frame.with_columns(pl.Series("took", taken))


def encouragement() -> Any:
    return increment.Encouragement(
        control_group=C,
        uptake=increment.UptakeSpec(fact="took"),
        exclusion_restriction=increment.ExclusionRestriction(
            justification="the prompt acts only through uptake"
        ),
    )


@call(
    "combo.encouragement.itt_route",
    "encouragement: the ITT row of a conversion metric takes the count rule's route, sparse and dense",
)
def combo_encouragement_itt() -> Any:
    return {
        "sparse": analyze(
            encouragement_frame(SPARSE, {C: 10, T: 120}), design=encouragement(), plan=plan()
        ),
        "dense": analyze(
            encouragement_frame(DENSE, {C: 300, T: 3600}), design=encouragement(), plan=plan()
        ),
        "zero_control": analyze(
            encouragement_frame({C: (0, 60), T: (7, 60)}, {C: 3, T: 40}),
            design=encouragement(),
            plan=plan(),
        ),
        "finite_sample": analyze(
            encouragement_frame(DENSE, {C: 300, T: 3600}),
            design=encouragement(),
            plan=plan(),
            metrics=[conversion(decision_method=EXACT)],
        ),
    }


@call(
    "combo.encouragement.family",
    "encouragement: ITT rows of a BH secondary family are routed at their own level and carry "
    "composite evidence",
)
def combo_encouragement_family() -> Any:
    columns = {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)}
    frame = metrics_frame(columns).with_columns(
        encouragement_frame(BASE_6000, {C: 300, T: 3600})["took"]
    )
    return analyze(
        frame,
        design=encouragement(),
        metrics=[conversion(name) for name in columns],
        plan=SECONDARIES,
    )


@call(
    "combo.encouragement.breakout_zero_control",
    "encouragement: conversion ITT breakouts keep their exact sets at zero control counts",
)
def combo_encouragement_breakout() -> Any:
    segments: Segments = {
        "one": {C: (0, 60), T: (7, 60)},
        "two": {C: (5, 80), T: (14, 80)},
    }
    rows = records(segments)
    frame = segmented_frame(segments).with_columns(
        pl.Series(
            "took", [int(arm == T and index % 3 != 0) for index, (_, arm, _, _) in enumerate(rows)]
        )
    )
    return read(
        *bind(frame, design=encouragement(), plan=plan(), breakouts=["segment"]),
        view=View.breakout(()),
        decisions=False,
    )


@call(
    "combo.observational.family",
    "observational: unadjusted rows of a BH secondary family are routed at their own level and "
    "carry composite evidence",
)
def combo_observational_family() -> Any:
    columns = {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)}
    frame = metrics_frame(columns)
    rng = random.Random(8)
    frame = frame.with_columns(
        pl.Series("tenure", [rng.gauss(0.0, 1.0) for _ in range(frame.height)])
    )
    design = increment.Observational(
        control_group=C, adjustment=increment.AdjustmentSet(covariates=("tenure",))
    )
    unadjusted = Method(name="unadjusted", procedure="unadjusted")
    return {
        "unadjusted": analyze(
            frame,
            design=design,
            metrics=[conversion(name, decision_method=unadjusted) for name in columns],
            plan=SECONDARIES,
        ),
        "finite_sample_refused": analyze(
            frame,
            design=design,
            metrics=[
                conversion(
                    name,
                    decision_method=Method(
                        name="exact", procedure="unadjusted", conversion_inference="finite_sample"
                    ),
                )
                for name in columns
            ],
            plan=SECONDARIES,
        ),
        "default_adjusted": analyze(
            frame, design=design, metrics=[conversion(name) for name in columns], plan=SECONDARIES
        ),
    }


@call(
    "combo.planning.from_pilot",
    "planning from a pilot: planning_baseline of a conversion metric feeds the count-based plan",
)
def combo_planning_from_pilot() -> Any:
    from increment.workflows import planning_baseline

    experiment, reader = bind({C: (40, 400), T: (52, 400)}, plan=plan())
    baseline = planning_baseline(experiment, reader, "converted")
    return {
        "baseline": baseline,
        "power": attempt(lambda: achieved_power(400, 0.5, baseline)),
        "from_proportion_equal": attempt(
            lambda: achieved_power(400, 0.5, Baseline.from_proportion(0.1))
        ),
    }


# --------------------------------------------------------------------------------------
# state between calls: a result that is saved, read back and read again
# --------------------------------------------------------------------------------------


def row_reads(row: Any) -> dict[str, Any]:
    return {
        "p_value": attempt(row.p_value),
        "stat_sig": attempt(row.stat_sig),
        "rejection_side": attempt(row.rejection_side),
        "decision_available": attempt(row.decision_available),
    }


def first_row(arms: Arms, **options: Any) -> Any:
    return next(iter(run(*bind(arms, **options)).readout()))


@call(
    "state.row.saved_and_restored",
    "a row dumped to JSON, restored, dumped and restored again, pickled and deep-copied: the "
    "set, counts and verdict come back, for each kind of row",
)
def state_row_restored() -> Any:
    out = {}
    for name, arms, options in (
        ("exact", SPARSE, {}),
        ("exact_greater", SPARSE, {"plan": plan(alternative="greater")}),
        ("no_point", {C: (0, 50), T: (5, 50)}, {}),
        ("delta", DENSE, {}),
        ("unavailable", SPARSE, {"plan": plan(alpha=1e-9)}),
    ):
        row = first_row(arms, **options)
        once = LiftEstimate.model_validate_json(row.model_dump_json())
        twice = LiftEstimate.model_validate_json(once.model_dump_json())
        python = LiftEstimate.model_validate(row.model_dump())
        out[name] = {
            "dump": row.model_dump(mode="json", exclude_none=True),
            "fresh": row_reads(row),
            "restored_once": row_reads(once),
            "restored_twice": row_reads(twice),
            "equal": [once == row, twice == row, python == row],
            "pickle_equal": pickle.loads(pickle.dumps(row)) == row,
            "deepcopy_equal": copy.deepcopy(row) == row,
            "pickled": row_reads(pickle.loads(pickle.dumps(row))),
        }
    return out


@call(
    "state.row.retested",
    "a restored row read against other nulls and levels: a copied null is tested from the "
    "counts; reintervalize and reissue on a count-based row",
)
def state_row_retested() -> Any:
    out = {}
    large = {C: (100_000, 400_000), T: (104_000, 400_000)}
    rows = {
        "exact": first_row(SPARSE, plan=plan()),
        "exact_undeclared": first_row(SPARSE),
        "no_point": first_row({C: (0, 50), T: (5, 50)}, plan=plan()),
        "delta": first_row(DENSE, plan=plan()),
        "composite_escalated": family_member({"p": BASE_6000, "a": DENSE_STRONG, "b": BASE_6000}),
        "composite_capped": family_member(
            {"p": BASE_6000, "a": treatment_at(2611), "b": BASE_6000}
        ),
        "composite_level_within_budget": family_member(
            {"p": large, "a": large, "b": large}, counts=True
        ),
    }
    for name, fresh in rows.items():
        row = LiftEstimate.model_validate_json(fresh.model_dump_json())
        one: dict[str, Any] = {}

        def copied(r: Any = row, **update: Any) -> Any:
            return attempt(lambda: row_reads(r.model_copy(update=update)))

        for null_lift in (-0.5, -0.05, 0.0, 0.05, 1.0, 20.0):
            one[f"null_lift={null_lift}"] = copied(null_lift=null_lift)
        for alternative in ("greater", "less", "two-sided"):
            one[f"alternative={alternative}"] = copied(alternative=alternative)
        one["null_lift=-1"] = copied(null_lift=-1.0)
        one["null_abs=0.01"] = copied(null_abs=0.01)
        one["note_after_null_change"] = attempt(
            lambda r=row: r.model_copy(update={"null_lift": 0.05}).note
        )
        for alpha in (0.01, 0.05, 0.2):
            one[f"reintervalize({alpha})"] = attempt(lambda a=alpha, r=row: r.reintervalize(a))
            one[f"reissue({alpha})"] = attempt(lambda a=alpha, r=row: r.reissue(a))
        one["reintervalize(0.01, greater)"] = attempt(
            lambda r=row: r.reintervalize(0.01, interval_alternative="greater")
        )
        out[name] = one
    return out


def family_member(columns: Mapping[str, Arms], *, counts: bool = False) -> Any:
    """The decision row of secondary ``a`` in a BH family of the given conversion metrics."""
    metrics = [conversion(name) for name in columns]
    if counts:
        bound = from_moments(
            metric_count_rows(columns), metrics=metrics, control=C, plan=SECONDARIES
        )
    else:
        bound = bind(metrics_frame(columns), metrics=metrics, plan=SECONDARIES)
    return next(row for row in run(*bound).readout() if row.metric == "a")


def _edited(payload: Mapping[str, Any], **edits: Any) -> Any:
    """Restore a row whose ``binomial_set`` or ``delta_evidence`` was edited after saving."""
    changed = copy.deepcopy(dict(payload))
    for path, value in edits.items():
        section, _, field = path.partition("__")
        if field:
            changed[section][field] = value
        elif value is ...:
            changed.pop(section)
        else:
            changed[section] = value
    row = LiftEstimate.model_validate(changed)
    return row_reads(row)


@call(
    "state.row.edited_payload",
    "a saved row edited before it is read back: another construction, counts, level, budget, "
    "endpoints and dense level that no longer agree are refused",
)
def state_row_edited() -> Any:
    exact = first_row(SPARSE).model_dump(mode="json")
    no_point = first_row({C: (0, 50), T: (5, 50)}).model_dump(mode="json")
    delta = first_row(DENSE).model_dump(mode="json")
    composite = family_member({"p": BASE_6000, "a": DENSE_STRONG, "b": BASE_6000}).model_dump(
        mode="json"
    )
    edits: dict[str, tuple[Mapping[str, Any], dict[str, Any]]] = {
        "unchanged": (exact, {}),
        "method_v2": (exact, {"binomial_set__method": "binomial_bb_difference_v2"}),
        "method_v1": (exact, {"binomial_set__method": "binomial_bb_difference_v1"}),
        "method_missing": (exact, {"binomial_set__method": None}),
        "qualification_unknown": (exact, {"binomial_set__numerical_qualification": "exact_v9"}),
        "qualification_legacy": (
            exact,
            {"binomial_set__numerical_qualification": "legacy_unrecorded_v1"},
        ),
        "successes_above_units": (exact, {"binomial_set__x_c": 500}),
        "counts_changed": (exact, {"binomial_set__x_t": 60}),
        "level_mismatch": (exact, {"binomial_set__level": 0.9}),
        "decision_alpha_mismatch": (exact, {"binomial_set__decision_alpha": 0.01}),
        "nuisance_budget_mismatch": (exact, {"binomial_set__nuisance_beta": 1e-7}),
        "endpoints_inverted": (exact, {"binomial_set__lower": 20.0}),
        "geometry_changed": (exact, {"binomial_set__geometry": "lower_bound"}),
        "zero_control_finite_upper": (no_point, {"binomial_set__upper": 9.0}),
        "set_removed": (exact, {"binomial_set": None}),
        "reference_kind_changed": (exact, {"reference_kind": "t"}),
        "delta_unchanged": (delta, {}),
        "delta_level_zeroed": (delta, {"delta_evidence__dense_level": 0.0}),
        "delta_level_nudged": (
            delta,
            {"delta_evidence__dense_level": delta["delta_evidence"]["dense_level"] * (1 + 1e-13)},
        ),
        "delta_level_moved": (delta, {"delta_evidence__dense_level": 0.03}),
        "delta_counts_changed": (delta, {"delta_evidence__x_c": 2600}),
        "delta_counts_above_units": (delta, {"delta_evidence__x_c": 7000}),
        "delta_counts_sparse": (delta, {"delta_evidence__x_c": 100}),
        "delta_evidence_removed": (delta, {"delta_evidence": None}),
        "delta_exact_without_composite": (delta, {"delta_evidence__escalated_p_value": 0.01}),
        "composite_unchanged": (composite, {}),
        "composite_exact_removed": (composite, {"delta_evidence__escalated_p_value": None}),
        "composite_exact_raised": (composite, {"delta_evidence__escalated_p_value": 0.5}),
        "composite_both_recorded": (
            composite,
            {"delta_evidence__exact_unavailable": "estimation.binomial.tail_unrepresentable"},
        ),
        "composite_reading_dropped": (composite, {"delta_evidence__reading_alpha": None}),
        "composite_reading_alpha_changed": (composite, {"delta_evidence__reading_alpha": 0.01}),
        "composite_flag_cleared": (composite, {"delta_evidence__composite": False}),
    }
    return {
        name: attempt(lambda p=payload, e=edit: _edited(p, **e))
        for name, (payload, edit) in edits.items()
    }


@call(
    "state.store.three_runs",
    "three runs saved to one results store and reopened: sparse, zero-control and dense data; "
    "each reopened run reads its saved cells and refuses the live readout; then a fourth read "
    "of a run that was never saved",
)
def state_store_three_runs() -> Any:
    from increment.store import ParquetResultsStore

    out: dict[str, Any] = {}
    with TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        kept = []
        for step, arms in enumerate((SPARSE, {C: (0, 60), T: (7, 60)}, DENSE), start=1):
            experiment, reader = bind(arms, plan=plan(), experiment_id=f"step{step}")
            result = run(experiment, reader, results_store=store, run_id=f"run-{step}")
            kept.append((experiment, result))
            out[f"step{step}:saved"] = reading(result)
            for earlier, (previous, saved) in enumerate(kept, start=1):
                handle = store.open_run(
                    saved.run.experiment_id, saved.run.analysis_spec_hash, saved.run.run_id
                )
                restored = increment.RunResult.from_handle(
                    handle, registration=previous.registration
                )
                out[f"step{step}:reopened{earlier}"] = {
                    "cells_equal": restored.cells == saved.cells,
                    "decisions_equal": restored.decisions == saved.decisions,
                    "frame": attempt(lambda r=restored: r.to_frame(backend="polars")),
                    "readout": attempt(lambda r=restored: list(r.readout())),
                }
        experiment, saved = kept[0]
        out["never_saved"] = attempt(
            lambda: store.open_run(saved.run.experiment_id, saved.run.analysis_spec_hash, "run-9")
        )
    return out


MOMENT_FIELDS = ("group_id", "n", "successes", "ref_y", "cy1", "cy2")


@call(
    "state.moments.chain",
    "moments exported and read back, then carried through JSON and read again, then exported "
    "a second time from the replayed source; rows edited between steps are refused or recounted",
)
def state_moments_chain() -> Any:
    import json

    out: dict[str, Any] = {}
    chosen = plan()
    first = bind(SPARSE, plan=chosen)
    out["step1:summary"] = read(*first)
    rows = exported_rows(*first)
    out["step1:exported"] = [{key: row[key] for key in MOMENT_FIELDS} for row in rows]
    second = from_moments(rows, metrics=[conversion()], control=C, plan=chosen)
    out["step2:replayed"] = read(*second)
    carried = json.loads(json.dumps(rows))
    out["step2:carried_equal"] = carried == rows
    third = from_moments(carried, metrics=[conversion()], control=C, plan=chosen)
    out["step3:replayed_from_json"] = read(*third)
    out["step4:export_of_replayed"] = attempt(lambda: exported_rows(*third))

    def edited(**changes: Any) -> Any:
        changed = [dict(row) for row in rows]
        target = next(row for row in changed if row["group_id"] == T)
        target.update(changes)
        return read(*from_moments(changed, metrics=[conversion()], control=C, plan=chosen))

    out["edited:successes"] = attempt(lambda: edited(successes=26))
    out["edited:successes_missing"] = attempt(lambda: edited(successes=None))
    out["edited:mean_moved"] = attempt(lambda: edited(ref_y=0.2))
    out["edited:scatter_moved"] = attempt(lambda: edited(cy2=30.0))
    out["edited:units"] = attempt(lambda: edited(n=250))
    out["edited:successes_above_units"] = attempt(lambda: edited(successes=300))
    out["edited:plan_dropped"] = attempt(lambda: edited(decision_plan=None))
    out["edited:identity_dropped"] = attempt(lambda: edited(source_identity=None))
    out["declared_as_mean"] = attempt(
        lambda: read(
            *from_moments(rows, metrics=[MetricSpec(name="converted")], control=C, plan=chosen)
        )
    )
    out["other_plan"] = attempt(
        lambda: read(*from_moments(rows, metrics=[conversion()], control=C, plan=plan(alpha=0.01)))
    )
    return out


# --------------------------------------------------------------------------------------
# set: the public result class of the exact route, built and read directly
# --------------------------------------------------------------------------------------


def a_set(**overrides: Any) -> BinomialConfidenceSet:
    """The set of the sparse example (12/200 against 25/200) as its row carries it."""
    fields: dict[str, Any] = {
        "lower": -0.06625603475424603,
        "upper": 12.206547838047703,
        "alpha": 0.05,
        "level": 0.95,
        "decision_alpha": 0.05,
        "geometry": "central",
        "method": "binomial_bb_difference_v3",
        "numerical_qualification": "scipy_special_function_error_model_conditional_v1",
        "x_c": 12,
        "n_c": 200,
        "x_t": 25,
        "n_t": 200,
        "nuisance_beta": 1e-6,
    }
    fields.update(overrides)
    return BinomialConfidenceSet(**fields)


@call(
    "set.null_p_value",
    "BinomialConfidenceSet.null_p_value and null_rejection_tail over a grid of nulls and the "
    "three alternatives, for sets with and without a point",
)
def set_null_p_value() -> Any:
    sets = {
        "sparse": a_set(),
        "zero_control": a_set(x_c=0, upper=None, lower=-0.2),
        "zero_treatment": a_set(x_t=0, lower=-1.0, upper=0.5),
        "zero_both": a_set(x_c=0, x_t=0, lower=-1.0, upper=None),
        "full_control": a_set(x_c=200, x_t=180, lower=-0.2, upper=0.0),
        "directional": a_set(alpha=0.1, level=0.9, geometry="lower_bound", upper=None),
        "small_budget": a_set(
            alpha=1e-5, level=1 - 1e-5, decision_alpha=1e-5, nuisance_beta=1e-5 / 32
        ),
    }
    out: dict[str, Any] = {}
    for name, one in sets.items():
        out[name] = {
            "point_available": one.point_available,
            "p": {
                f"{null}:{alternative}": attempt(
                    lambda o=one, n=null, a=alternative: o.null_p_value(n, a)
                )
                for null in (-0.99, -0.5, 0.0, 0.25, 1.0, 5.0, 50.0)
                for alternative in ("two-sided", "greater", "less")
            },
            "tail": {
                str(null): attempt(lambda o=one, n=null: o.null_rejection_tail(n))
                for null in (-0.5, 0.0, 1.0, 50.0)
            },
        }
    return out


@call(
    "set.null_p_value.edges",
    "null_p_value at nulls and alternatives it cannot serve: -100% and below, non-finite, an "
    "unknown alternative; arms above the ceiling and a budget below the solver floor",
)
def set_null_p_value_edges() -> Any:
    one = a_set()
    big = a_set(n_c=2_000_000_000, n_t=2_000_000_000)
    return {
        "null=-1": attempt(lambda: one.null_p_value(-1.0, "two-sided")),
        "null=-1:greater": attempt(lambda: one.null_p_value(-1.0, "greater")),
        "null=-2": attempt(lambda: one.null_p_value(-2.0, "two-sided")),
        "null=-2:greater": attempt(lambda: one.null_p_value(-2.0, "greater")),
        "null=-2:less": attempt(lambda: one.null_p_value(-2.0, "less")),
        "null=inf": attempt(lambda: one.null_p_value(float("inf"), "two-sided")),
        "null=nan": attempt(lambda: one.null_p_value(float("nan"), "two-sided")),
        "alternative=both": attempt(lambda: one.null_p_value(0.0, "both")),
        "tail:null=-1": attempt(lambda: one.null_rejection_tail(-1.0)),
        "above_ceiling": attempt(lambda: big.null_p_value(0.0, "two-sided")),
        "above_ceiling:tail": attempt(lambda: big.null_rejection_tail(0.0)),
    }


@call(
    "set.construction",
    "BinomialConfidenceSet built directly: what it accepts, and each inconsistency it refuses",
)
def set_construction() -> Any:
    cases: dict[str, dict[str, Any]] = {
        "valid": {},
        "valid_unbounded": {"x_c": 0, "upper": None},
        "valid_directional_full": {
            "alpha": 0.1,
            "level": 0.9,
            "geometry": "upper_bound",
            "decision_alpha": 0.1,
        },
        "valid_directional_half": {"alpha": 0.1, "level": 0.9, "geometry": "upper_bound"},
        "qualification_default": {"numerical_qualification": ...},
        "method_other": {"method": "binomial_bb_difference_v2"},
        "method_absent": {"method": ...},
        "method_not_text": {"method": 3},
        "level_mismatch": {"level": 0.9},
        "level_within_tolerance": {"level": 0.95 + 1e-16},
        "decision_alpha_central": {"decision_alpha": 0.025},
        "decision_alpha_directional": {
            "alpha": 0.1,
            "level": 0.9,
            "geometry": "lower_bound",
            "decision_alpha": 0.02,
        },
        "nuisance_budget": {"nuisance_beta": 2e-6},
        "inverted": {"lower": 13.0},
        "successes_above_units": {"x_t": 201},
        "zero_control_finite_upper": {"x_c": 0},
        "lower_absent": {"lower": None},
        "lower_infinite": {"lower": float("-inf")},
        "upper_infinite": {"upper": float("inf")},
        "alpha_zero": {"alpha": 0.0},
        "alpha_one": {"alpha": 1.0, "level": 0.0},
        "units_zero": {"n_c": 0},
        "negative_successes": {"x_c": -1},
        "geometry_unknown": {"geometry": "two_sided"},
    }

    def build(overrides: dict[str, Any]) -> Any:
        fields = a_set().model_dump()
        for key, value in overrides.items():
            if value is ...:
                fields.pop(key)
            else:
                fields[key] = value
        return BinomialConfidenceSet(**fields)

    out = {name: attempt(lambda o=overrides: build(o)) for name, overrides in cases.items()}
    refusal = None
    try:
        build({"method": "binomial_bb_difference_v2"})
    except Exception as error:
        refusal = error
    out["refusal_survives_pickle"] = attempt(
        lambda: raised(pickle.loads(pickle.dumps(refusal))) == raised(refusal)
    )
    out["refusal_survives_deepcopy"] = attempt(
        lambda: raised(copy.deepcopy(refusal)) == raised(refusal)
    )
    out["set_survives_pickle"] = pickle.loads(pickle.dumps(a_set())) == a_set()
    out["frozen"] = attempt(lambda: setattr(a_set(), "lower", 0.0))
    return out


# --------------------------------------------------------------------------------------
# plan: sample size, power and minimum detectable effect of the count-based decision
# --------------------------------------------------------------------------------------

STANDARD = ArmPlanningProcedure.standard
RATE = Baseline.from_proportion(0.10)
# The option calls plan a lighter design, 120 units per arm at a 20% rate, so that each of the
# three solvers enumerates a small count lattice.
LIGHT = Baseline.from_proportion(0.20)


def procedure(metric_type: str = "conversion", **options: Any) -> Any:
    return STANDARD(metric_type, **options)


def three_solvers(
    chosen: Any = None,
    design: Any = None,
    *,
    baseline: Any = None,
    n_per_arm: int = 120,
    power_lift: float = 0.5,
    size_lift: float = 1.0,
) -> dict[str, Any]:
    """The three solvers on one small plan: power at a size, the effect it detects, the size."""
    baseline = LIGHT if baseline is None else baseline
    return {
        "achieved_power": attempt(
            lambda: achieved_power(n_per_arm, power_lift, baseline, chosen, design)
        ),
        "minimum_detectable_effect": attempt(
            lambda: minimum_detectable_effect(n_per_arm, baseline, chosen, design)
        ),
        "required_sample_size": attempt(
            lambda: required_sample_size(size_lift, baseline, chosen, design)
        ),
    }


def power_at(*arguments: Any, **options: Any) -> Any:
    return attempt(lambda: achieved_power(*arguments, **options))


@call(
    "plan.docs.power_analysis.first_example",
    "power-analysis: the standard conversion plan, 10% baseline and 10% lift, sized by "
    "enumerating the count lattice; its power is the lower end of its range",
)
def plan_docs_first_example() -> Any:
    plan = required_sample_size(
        relative_lift=0.10,
        baseline=Baseline.from_proportion(0.10),
        procedure=ArmPlanningProcedure.standard("conversion"),
    )
    return {
        "plan": plan,
        "printed": [
            f"{plan.n_per_arm} {plan.n_total} {plan.power_basis}",
            f"power={plan.power:.4f} in [{plan.power_lower:.4f}, {plan.power_upper:.4f}]",
        ],
    }


@call(
    "plan.solvers.standard",
    "the three solvers on a small conversion plan, with the procedure given and left to the "
    "baseline's metric type, and for a retention baseline",
)
def plan_solvers_standard() -> Any:
    retention = Baseline(mean=0.10, var=0.09, metric_type="retention")
    ten = {"baseline": RATE, "n_per_arm": 300}
    return {
        "explicit": three_solvers(procedure(), **ten),
        "default_procedure": three_solvers(None, **ten),
        "retention": three_solvers(procedure("retention"), baseline=retention, n_per_arm=300),
        "retention_default_procedure": three_solvers(None, baseline=retention, n_per_arm=300),
        "light": three_solvers(procedure()),
    }


for _alternative in ("two-sided", "greater", "less"):

    @call(
        f"plan.option.alternative.{_alternative}",
        f"planning alternative={_alternative!r}: the three solvers, and an effect on the other side",
    )
    def _plan_alternative(alternative: str = _alternative) -> Any:
        sign = -1.0 if alternative == "less" else 1.0
        chosen = procedure(alternative=alternative)
        out = three_solvers(chosen, power_lift=sign * 0.5, size_lift=sign * 0.6)
        out["other_side:power"] = power_at(120, -sign * 0.5, LIGHT, chosen)
        out["other_side:size"] = attempt(lambda: required_sample_size(-sign * 0.6, LIGHT, chosen))
        out["at_null:power"] = power_at(120, 0.0, LIGHT, chosen)
        out["at_null:size"] = attempt(lambda: required_sample_size(0.0, LIGHT, chosen))
        return out


@call(
    "plan.option.alpha",
    "planning alpha: default, typical values, both ends of the range the decision serves and "
    "just outside each",
)
def plan_option_alpha() -> Any:
    out = {}
    for alpha in (0.05, 0.01, 0.10, 3.3e-5, 3.1e-5, 3.2e-8, 3.1e-8, 0.99):
        out[f"alpha={alpha}"] = attempt(lambda a=alpha: three_solvers(procedure(alpha=a)))
    for alpha in (0.0, 1.0, -0.1, float("nan")):
        out[f"alpha={alpha}"] = attempt(lambda a=alpha: procedure(alpha=a))
    for alpha in (0.49, 0.5):
        out[f"greater:alpha={alpha}"] = attempt(
            lambda a=alpha: power_at(120, 0.5, LIGHT, procedure(alpha=a, alternative="greater"))
        )
    return out


@call(
    "plan.option.conversion_inference",
    "planning conversion_inference: auto and finite_sample agree where counts are sparse, "
    "differ where the count rule routes some pairs to the delta method, and a dense plan with "
    "a small lattice is enumerated",
)
def plan_option_conversion_inference() -> Any:
    half = Baseline.from_proportion(0.5)
    out = {}
    for mode in ("auto", "finite_sample"):
        chosen = procedure(conversion_inference=mode)
        out[f"sparse:{mode}"] = three_solvers(chosen)
        out[f"borderline:{mode}"] = power_at(
            910, 0.1, half, procedure(alpha=0.2, conversion_inference=mode)
        )
    out["dense_enumerated:auto"] = power_at(1300, 0.1, half, procedure(alpha=0.2))
    for value in ("exact", None, True):
        out[f"value={value!r}"] = attempt(lambda v=value: procedure(conversion_inference=v))
    return out


@call(
    "plan.option.null_lift",
    "planning against a shifted null: the effect is measured from the null, and composing it "
    "back gives the target power (planning-methods, an MDE against a shifted null)",
)
def plan_option_null_lift() -> Any:
    out = {}
    for null_lift in (0.03, 0.1, -0.1, -0.5):
        shifted = procedure(null_lift=null_lift)
        out[f"null_lift={null_lift}"] = three_solvers(shifted, power_lift=0.6, size_lift=1.2)

        def composed(null: float = null_lift, chosen: Any = shifted) -> Any:
            mde = minimum_detectable_effect(120, LIGHT, chosen)
            relative_lift = null + (1 + null) * mde.mde_relative
            return {
                "relative_lift": relative_lift,
                "power": achieved_power(120, relative_lift, LIGHT, chosen).power,
                "power_of_mde_alone": achieved_power(120, mde.mde_relative, LIGHT, chosen).power,
            }

        out[f"null_lift={null_lift}:composed"] = attempt(composed)
    for null_lift in (-1.0, -1.5, float("inf"), float("nan")):
        out[f"null_lift={null_lift}"] = attempt(
            lambda n=null_lift: power_at(120, 0.5, LIGHT, procedure(null_lift=n))
        )
    half = Baseline.from_proportion(0.5)
    for alternative in ("less", "two-sided"):
        out[f"null_at_inverse_rate:{alternative}"] = power_at(
            200, 0.5, half, procedure(null_lift=1.0, alternative=alternative)
        )
    out["lift_equals_null"] = attempt(
        lambda: required_sample_size(0.1, LIGHT, procedure(null_lift=0.1))
    )
    return out


@call(
    "plan.option.role",
    "planning roles: a primary, a secondary read at q / m, a guardrail in each direction, and "
    "a primary split over comparisons",
)
def plan_option_role() -> Any:
    out: dict[str, Any] = {"primary": three_solvers(procedure(role="primary"))}
    for secondaries, q in ((1, 0.1), (3, 0.1), (3, 0.05), (10, 0.2)):
        out[f"secondary:m={secondaries}:q={q}"] = attempt(
            lambda m=secondaries, level=q: three_solvers(
                procedure(role="secondary", secondaries=m, q=level)
            )
        )
    out["secondary:no_count"] = attempt(lambda: procedure(role="secondary"))
    out["secondary:q=0"] = attempt(lambda: procedure(role="secondary", secondaries=2, q=0.0))
    out["secondary:q=1"] = attempt(lambda: procedure(role="secondary", secondaries=2, q=1.0))
    out["secondary:comparisons=2"] = attempt(
        lambda: power_at(120, 0.5, LIGHT, procedure(role="secondary", secondaries=3, comparisons=2))
    )
    for direction in ("increase", "decrease", "neutral", None):
        out[f"guardrail:{direction}"] = attempt(
            lambda d=direction: three_solvers(
                procedure(role="guardrail", preferred_direction=d),
                power_lift=-0.5 if d == "decrease" else 0.5,
                size_lift=-0.6 if d == "decrease" else 1.0,
            )
        )
    out["guardrail:margin"] = attempt(
        lambda: three_solvers(
            procedure(role="guardrail", preferred_direction="increase", null_lift=-0.2),
            power_lift=0.0,
            size_lift=0.5,
        )
    )
    out["guardrail:comparisons=2"] = attempt(
        lambda: power_at(
            120,
            0.5,
            LIGHT,
            procedure(role="guardrail", preferred_direction="increase", comparisons=2),
        )
    )
    for comparisons in (1, 2, 3):
        out[f"primary:comparisons={comparisons}"] = attempt(
            lambda k=comparisons: three_solvers(procedure(comparisons=k))
        )
    for comparisons in (0, -1, 1.5):
        out[f"primary:comparisons={comparisons}"] = attempt(
            lambda k=comparisons: procedure(comparisons=k)
        )
    return out


@call(
    "plan.design.power",
    "target power: default, typical values, both ends of (0, 1) and outside it; a target at or "
    "below the null's own rejection rate has no minimum effect",
)
def plan_design_power() -> Any:
    out = {}
    for power in (0.8, 0.5, 0.9, 0.99, 0.999, 0.05, 0.01, 0.001):
        out[f"power={power}"] = attempt(
            lambda p=power: three_solvers(procedure(), PowerDesign(power=p))
        )
    for power in (0.0, 1.0, -0.2, 1.2):
        out[f"power={power}"] = attempt(lambda p=power: PowerDesign(power=p))
    return out


@call(
    "plan.design.allocation",
    "treatment allocation: default, typical and extreme shares, outside (0, 1), and what "
    "n_per_arm and n_total count when arms are unequal",
)
def plan_design_allocation() -> Any:
    out = {}
    for allocation in (0.5, 0.2, 0.8):
        out[f"allocation={allocation}"] = attempt(
            lambda a=allocation: three_solvers(procedure(), PowerDesign(allocation=a))
        )
    for allocation in (0.01, 0.99):
        out[f"allocation={allocation}"] = power_at(
            12, 2.0, LIGHT, procedure(), PowerDesign(allocation=allocation)
        )
    for allocation in (0.0, 1.0, 1.5):
        out[f"allocation={allocation}"] = attempt(lambda a=allocation: PowerDesign(allocation=a))
    out["design_as_mapping"] = power_at(120, 0.5, LIGHT, procedure(), {"allocation": 0.2})
    return out


@call(
    "plan.baseline.rate",
    "baseline rates from rare to nearly certain, at and beyond the ends of (0, 1), and lifts "
    "that take the treatment rate to and past 1",
)
def plan_baseline_rate() -> Any:
    out = {}
    for rate, lift in ((0.001, 2.0), (0.01, 1.0), (0.5, 0.2), (0.9, 0.05), (0.999, 0.0005)):
        out[f"rate={rate}"] = attempt(
            lambda r=rate, x=lift: three_solvers(
                procedure(), baseline=Baseline.from_proportion(r), power_lift=x, size_lift=2 * x
            )
        )
    for rate in (0.0, 1.0, 1.5, -0.1, float("nan")):
        out[f"rate={rate}"] = attempt(lambda r=rate: Baseline.from_proportion(r))
    half = Baseline.from_proportion(0.5)
    out["treatment_rate=1"] = power_at(60, 1.0, half, procedure())
    out["treatment_rate>1"] = power_at(60, 1.2, half, procedure())
    out["treatment_rate>1:size"] = attempt(lambda: required_sample_size(1.2, half, procedure()))
    out["treatment_rate=0"] = power_at(60, -1.0, half, procedure())
    out["treatment_rate<0"] = power_at(60, -1.5, half, procedure())
    return out


@call(
    "plan.baseline.fields",
    "what an enumerated plan reads from the baseline: the rate and not the variance; trigger "
    "rate and compliance scale the analysed counts and the effect; CUPED leaves the count route",
)
def plan_baseline_fields() -> Any:
    def conversion_baseline(**fields: Any) -> Baseline:
        return Baseline(**{"mean": 0.20, "var": 0.16, "metric_type": "conversion", **fields})

    return {
        "from_proportion": three_solvers(procedure()),
        "variance_ignored": attempt(
            lambda: three_solvers(procedure(), baseline=conversion_baseline(var=5.0))
        ),
        "variance_tiny": attempt(
            lambda: three_solvers(procedure(), baseline=conversion_baseline(var=1e-9))
        ),
        "variance_zero": attempt(lambda: conversion_baseline(var=0.0)),
        "mean_metric_type": attempt(
            lambda: three_solvers(procedure(), baseline=Baseline(mean=0.20, var=0.16))
        ),
        "trigger_rate=0.5": attempt(
            lambda: three_solvers(procedure(), baseline=conversion_baseline(trigger_rate=0.5))
        ),
        "trigger_rate=0.335": attempt(
            lambda: three_solvers(procedure(), baseline=conversion_baseline(trigger_rate=0.335))
        ),
        "compliance=0.5": attempt(
            lambda: three_solvers(procedure(), baseline=conversion_baseline(compliance=0.5))
        ),
        "cuped_rho=0.5": attempt(
            lambda: three_solvers(
                procedure(), baseline=Baseline.from_proportion(0.20, cuped_rho=0.5)
            )
        ),
        "cuped_rho=0.5:finite_sample": attempt(
            lambda: three_solvers(
                procedure(conversion_inference="finite_sample"),
                baseline=Baseline.from_proportion(0.20, cuped_rho=0.5),
            )
        ),
        "clustered": attempt(
            lambda: three_solvers(
                procedure(clustered=True),
                baseline=conversion_baseline(avg_cluster_size=10.0, cluster_icc=0.05),
            )
        ),
        "clustered:finite_sample": attempt(
            lambda: procedure(clustered=True, conversion_inference="finite_sample")
        ),
    }


@call(
    "plan.sizes.small",
    "the smallest arms: one unit is refused, two to twelve are planned; a size that is not a "
    "whole number",
)
def plan_sizes_small() -> Any:
    out = {}
    for size in (0, 1, 2, 3, 5, 12):
        out[f"n={size}"] = power_at(size, 2.0, RATE, procedure())
        out[f"n={size}:mde"] = attempt(
            lambda n=size: minimum_detectable_effect(n, RATE, procedure())
        )
    for size in (2.5, 300.0, "300", None, True):
        out[f"n={size!r}"] = power_at(size, 0.5, RATE, procedure())
    out["n=12:less:mde"] = attempt(
        lambda: minimum_detectable_effect(12, RATE, procedure(alternative="less"))
    )
    out["n=2:allocation=0.9"] = power_at(2, 2.0, RATE, procedure(), PowerDesign(allocation=0.9))
    return out


@call(
    "plan.basis.asymptotic",
    "a dense plan whose lattice is too large to enumerate is planned by the closed-form model: "
    "no range, and the baseline's variance is read again",
)
def plan_basis_asymptotic() -> Any:
    rate = Baseline.from_proportion(0.3)
    noisy = Baseline(mean=0.3, var=0.5, metric_type="conversion")
    return {
        "rate": three_solvers(
            procedure(), baseline=rate, n_per_arm=50_000, power_lift=0.03, size_lift=0.02
        ),
        "variance_read": three_solvers(
            procedure(), baseline=noisy, n_per_arm=50_000, power_lift=0.03, size_lift=0.02
        ),
        "above_arm_ceiling": power_at(2_000_000_000, 0.001, RATE, procedure()),
        "above_arm_ceiling:mde": attempt(
            lambda: minimum_detectable_effect(2_000_000_000, RATE, procedure())
        ),
        "greater": three_solvers(
            procedure(alternative="greater"),
            baseline=rate,
            n_per_arm=50_000,
            power_lift=0.03,
            size_lift=0.02,
        ),
        "secondary": power_at(50_000, 0.03, rate, procedure(role="secondary", secondaries=3)),
    }


@call(
    "plan.refusal.arm_ceiling",
    "a plan that keeps counts on the exact route with an arm above 1,000,000,000 units; an "
    "allocation whose smallest design already has one",
)
def plan_refusal_arm_ceiling() -> Any:
    exact = procedure(conversion_inference="finite_sample")
    rare = Baseline.from_proportion(1e-9)
    return {
        "finite_sample:power": power_at(2_000_000_000, 0.01, RATE, exact),
        "finite_sample:mde": attempt(lambda: minimum_detectable_effect(2_000_000_000, RATE, exact)),
        "finite_sample:at_ceiling_rare": power_at(1_000_000_000, 0.5, rare, exact),
        "auto_sparse:power": power_at(2_000_000_000, 0.5, rare, procedure()),
        "auto_sparse:control_only": power_at(
            900_000_000, 0.5, rare, procedure(), PowerDesign(allocation=0.4)
        ),
        "smallest_design:finite_sample": attempt(
            lambda: required_sample_size(1.0, RATE, exact, PowerDesign(allocation=1e-10))
        ),
        "smallest_design:auto": attempt(
            lambda: required_sample_size(1.0, RATE, procedure(), PowerDesign(allocation=1e-9))
        ),
        "size_search:rare:finite_sample": attempt(
            lambda: required_sample_size(0.5, Baseline.from_proportion(1e-10), exact)
        ),
        "size_search:rare:auto": attempt(
            lambda: required_sample_size(0.5, Baseline.from_proportion(1e-10), procedure())
        ),
    }


@call(
    "plan.refusal.tail_level",
    "an alpha the exact decision cannot represent: below the solver floor at any size, or "
    "dominated by the float margin at large arms; each solver's refusal and its context",
)
def plan_refusal_tail_level() -> Any:
    tiny = {"alpha": 1e-9}
    rare = Baseline.from_proportion(1e-7)
    margin = {"alpha": 2e-7}
    out: dict[str, Any] = {}
    for mode in ("auto", "finite_sample"):
        floor = procedure(conversion_inference=mode, **tiny)
        out[f"solver_floor:{mode}"] = three_solvers(floor)
        dominated = procedure(conversion_inference=mode, **margin)
        out[f"float_margin:{mode}:power"] = power_at(500_000_000, 0.5, rare, dominated)
        out[f"float_margin:{mode}:mde"] = attempt(
            lambda d=dominated: minimum_detectable_effect(500_000_000, rare, d)
        )
        out[f"float_margin:{mode}:size"] = attempt(
            lambda d=dominated: required_sample_size(0.5, rare, d)
        )
        out[f"float_margin:{mode}:smaller_arm"] = power_at(1_000_000, 0.5, rare, dominated)
    out["solver_floor:greater"] = power_at(
        120, 0.5, LIGHT, procedure(alternative="greater", alpha=3.1e-8)
    )
    for mode in ("auto", "finite_sample"):
        out[f"float_margin:{mode}:structural_null"] = power_at(
            500_000_000,
            0.5,
            Baseline.from_proportion(0.5),
            procedure(conversion_inference=mode, null_lift=1.0, alternative="less", **margin),
        )
    return out


@call(
    "plan.refusal.replay_bound",
    "a plan whose replay would span more than 10,000,000 count cells: finite_sample at large "
    "arms, auto where counts stay off the delta route; the context names the route's counts",
)
def plan_refusal_replay_bound() -> Any:
    five = Baseline.from_proportion(0.05)
    return {
        "finite_sample:power": power_at(
            2_000_000, 0.05, five, procedure(conversion_inference="finite_sample")
        ),
        "finite_sample:mde": attempt(
            lambda: minimum_detectable_effect(
                2_000_000, five, procedure(conversion_inference="finite_sample")
            )
        ),
        "finite_sample:half": power_at(
            400_000,
            0.05,
            Baseline.from_proportion(0.5),
            procedure(conversion_inference="finite_sample"),
        ),
        "auto:tiny_alpha": power_at(
            1_000_000, 0.02, Baseline.from_proportion(0.06), procedure(alpha=1e-6)
        ),
        "auto:secondary": power_at(
            1_000_000,
            0.02,
            Baseline.from_proportion(0.06),
            procedure(role="secondary", secondaries=100, q=0.0001),
        ),
        "auto:dense_instead": power_at(
            1_000_000, 0.02, Baseline.from_proportion(0.06), procedure()
        ),
    }


@call(
    "plan.refusal.declarations",
    "declarations the count-based plan refuses or leaves: finite_sample on another metric "
    "type, wrong argument types, solver arguments that belong on the procedure",
)
def plan_refusal_declarations() -> Any:
    mean = Baseline(mean=1.0, var=1.0)
    return {
        "finite_sample:mean": attempt(
            lambda: procedure("mean", conversion_inference="finite_sample")
        ),
        "finite_sample:ratio": attempt(
            lambda: procedure("ratio", conversion_inference="finite_sample")
        ),
        "finite_sample:quantile": attempt(
            lambda: procedure("quantile", conversion_inference="finite_sample")
        ),
        "finite_sample:retention": attempt(
            lambda: procedure("retention", conversion_inference="finite_sample")
        ),
        "conversion_procedure:mean_baseline": power_at(
            120, 0.5, mean, procedure(conversion_inference="finite_sample")
        ),
        "mean_procedure:conversion_baseline": power_at(120, 0.5, LIGHT, procedure("mean")),
        "procedure=str": power_at(120, 0.5, LIGHT, "conversion"),
        "baseline=float": power_at(120, 0.5, 0.20, procedure()),
        "alpha_as_solver_argument": attempt(
            lambda: achieved_power(120, 0.5, LIGHT, procedure(), alpha=0.01)  # type: ignore[call-arg]
        ),
        "lift=nan": power_at(120, float("nan"), LIGHT, procedure()),
        "lift=inf": power_at(120, float("inf"), LIGHT, procedure()),
        "lift=str": power_at(120, "0.5", LIGHT, procedure()),
        "metric_type=binary": attempt(lambda: procedure("binary")),
        "absolute_scale": attempt(lambda: three_solvers(procedure(value_scale="absolute"))),
        "sequential": attempt(
            lambda: power_at(
                120,
                0.5,
                LIGHT,
                procedure(
                    inference=InferenceSpec(kind="always_valid"),
                    conversion_inference="finite_sample",
                ),
            )
        ),
    }


@call(
    "combo.planning.power_curve",
    "planning curves: power_curve rows of a conversion plan are the solvers' own results, in "
    "input order, under both routes; a refused design refuses the curve",
)
def combo_planning_power_curve() -> Any:
    exact = procedure(conversion_inference="finite_sample")
    return {
        "by_lift": attempt(
            lambda: list(
                power_curve(
                    n_per_arm=[100, 300],
                    baseline=RATE,
                    procedure=[procedure(), exact],
                    relative_lift=[0.5, 1.0],
                )
            )
        ),
        "by_target": attempt(
            lambda: list(
                power_curve(
                    n_per_arm=[300, 100, 300],
                    baseline=RATE,
                    procedure=procedure(),
                    target_power=[0.5, 0.8],
                    units_per_week=700,
                )
            )
        ),
        "frame": attempt(
            lambda: power_curve(
                n_per_arm=[100], baseline=RATE, procedure=procedure(), relative_lift=[0.5]
            ).to_frame(backend="polars")
        ),
        "refused_row": attempt(
            lambda: list(
                power_curve(
                    n_per_arm=[300, 2_000_000_000],
                    baseline=RATE,
                    procedure=exact,
                    relative_lift=[0.5],
                )
            )
        ),
    }


@call(
    "state.planning.repeated_calls",
    "planning keeps decided count pairs between calls: the same request first, after other "
    "requests, and again gives the same result",
)
def state_planning_repeated() -> Any:
    exact = procedure(conversion_inference="finite_sample")
    steps = (
        ("step1:power", lambda: achieved_power(200, 0.5, RATE, exact)),
        ("step2:other_effect", lambda: achieved_power(200, 1.0, RATE, exact)),
        ("step3:mde", lambda: minimum_detectable_effect(200, RATE, exact)),
        ("step4:size", lambda: required_sample_size(1.0, RATE, exact)),
        ("step5:power_again", lambda: achieved_power(200, 0.5, RATE, exact)),
        ("step6:auto_same_request", lambda: achieved_power(200, 0.5, RATE, procedure())),
        ("step7:size_again", lambda: required_sample_size(1.0, RATE, exact)),
    )
    out = {name: attempt(step) for name, step in steps}
    out["first_equals_again"] = out["step1:power"] == out["step5:power_again"]
    out["size_equals_again"] = out["step4:size"] == out["step7:size_again"]
    return out


# --------------------------------------------------------------------------------------
# directed cases: behaviour that only one other call sees, or that shows only as wording
# --------------------------------------------------------------------------------------


@call(
    "directed.search_note",
    "an exact row whose nuisance search ended before its gap target carries the disclosure "
    "note: even arms at two levels, and a 20:1 pair that carries it at 1e-7 but not at 5%",
)
def directed_search_note() -> Any:
    even: Arms = {C: (2500, 5000), T: (2650, 5000)}
    lopsided: Arms = {C: (209_828, 400_000), T: (10_260, 20_000)}
    exact = [conversion(decision_method=EXACT)]
    return {
        "alpha=0.0125": analyze_counts(even, metrics=exact, plan=plan(alpha=0.0125)),
        "alpha=0.05": analyze_counts(even, metrics=exact, plan=plan(alpha=0.05)),
        "lopsided:less:1e-7": analyze_counts(
            lopsided, metrics=exact, plan=plan(alpha=1e-7, alternative="less")
        ),
        "lopsided:less:0.05": analyze_counts(
            lopsided, metrics=exact, plan=plan(alpha=0.05, alternative="less")
        ),
    }


@call(
    "directed.exploratory_geometry",
    "select_exploratory_family over distinctly named delta-route and exact rows together, and "
    "over one-sided rows: a selected exact row keeps its open side and is cut at its whole "
    "corrected level (combo.family.exploratory_selection records only refusals for these)",
)
def directed_exploratory_geometry() -> Any:
    def rows_of(columns: Mapping[str, Arms], **options: Any) -> list[Any]:
        metrics = [conversion(name) for name in columns]
        return list(run(*bind(metrics_frame(columns), metrics=metrics, **options)).readout())

    def selected(rows: Sequence[Any], q: float) -> Any:
        chosen = select_exploratory_family(rows, q=q)
        return [{"row": row, **row_reads(row)} for row in chosen]

    mixed = [
        *rows_of({"a": DENSE_STRONG, "b": BASE_6000}),
        *rows_of({"d": SPARSE_STRONG, "e": SPARSE}),
    ]
    one_sided = {
        "a": SPARSE_STRONG,
        "b": SPARSE,
        "c": DENSE_STRONG,
        "d": {C: SPARSE_STRONG[T], T: SPARSE_STRONG[C]},
    }
    out = {"mixed": attempt(lambda: selected(mixed, 0.05))}
    for alternative in ("greater", "less"):
        rows = [
            row
            for name, arms in one_sided.items()
            for row in rows_of(
                {name: arms}, plan=AnalysisPlan(primary=name, alternative=alternative)
            )
        ]
        out[alternative] = attempt(lambda r=rows: selected(r, 0.1))
    return out


@call(
    "directed.definition_file_option",
    "finite_sample declared in a definition file's plan: served for conversion and retention "
    "through definitions and artifact, refused for a mean metric and for a CUPED method",
)
def directed_definition_file_option() -> Any:
    exact = "{name: exact, conversion_inference: finite_sample}"
    adjusted = "{name: adjusted, variance_reduction: cuped, conversion_inference: finite_sample}"
    mean = (
        "  - {name: purchases, type: mean, entity: user_id, fact: purchase, "
        "aggregation: count, window_days: 14}\n"
    )

    def declared(metric: str, method: str = exact, more_metrics: str = "") -> Any:
        return through_warehouse(
            DENSE_SMALL,
            lambda experiment, reader: read(experiment, reader, decisions=False),
            plan_text=f"{{primary: {{metric: {metric}, decision_method: {method}}}}}",
            more_metrics=more_metrics,
        )

    return {
        "conversion": declared("purchase_rate"),
        "bounded_retention": declared("d7_retention"),
        "mean": declared("purchases", more_metrics=mean),
        "cuped": declared("purchase_rate", adjusted),
    }


@call(
    "directed.family_reissue_relabels",
    "a BH secondary selected alone is cut again at q / m and routed there: counts dense at the "
    "row's own level but not at the corrected one come back as an exact set, two-sided and "
    "one-sided; counts dense at both stay on the delta route; an exact row whose search ends "
    "short only at the corrected level (note_gained) carries the note of that interval",
)
def directed_family_reissue_relabels() -> Any:
    def members(control: int, selected: int, null: int, size: int) -> dict[str, Arms]:
        other = {C: (control, size), T: (null, size)}
        return {"p": other, "a": {C: (control, size), T: (selected, size)}, "b": other, "c": other}

    def cut(columns: Mapping[str, Arms], method: Method | None = None, **options: Any) -> Any:
        chosen = AnalysisPlan(primary="p", secondaries=("a", "b", "c"), **options)
        return family(columns, chosen, counts=True, method=method)

    return {
        "two_sided": cut(members(2500, 2800, 2510, 6000)),
        "greater": cut(members(1300, 1500, 1305, 3000), alternative="greater"),
        "less": cut(members(1300, 1110, 1295, 3000), alternative="less"),
        "dense_at_both": cut(members(3500, 3900, 3510, 8000)),
        "note_kept": cut(members(2500, 2700, 2510, 5000), EXACT, alpha=0.0125, q=0.01),
        "note_gained": cut(members(2500, 2700, 2510, 5000), EXACT, q=0.03),
        "note_one_sided": cut(
            members(2500, 2700, 2510, 5000), EXACT, alpha=0.0125, q=0.01, alternative="greater"
        ),
    }


@call(
    "directed.planning_delta_decision",
    "one-sided plans against a shifted null whose count pairs fall on both routes: the planner's "
    "delta decision above and below the null",
)
def directed_planning_delta_decision() -> Any:
    half = Baseline.from_proportion(0.5)
    return {
        "greater": power_at(
            880, 0.12, half, procedure(alpha=0.1, alternative="greater", null_lift=0.02)
        ),
        "less": power_at(
            880, -0.12, half, procedure(alpha=0.1, alternative="less", null_lift=-0.02)
        ),
    }


@call(
    "directed.retest_notes",
    "a family member read against another null: its composite note is written again, a note of "
    "another kind stays, and a row without one gains it; a saved row whose null was edited "
    "reads its counts again at that null",
)
def directed_retest_notes() -> Any:
    columns = {"p": BASE_6000, "a": DENSE_STRONG, "b": treatment_at(2640)}
    frame = metrics_frame(columns)
    rng = random.Random(8)
    frame = frame.with_columns(
        pl.Series("tenure", [rng.gauss(0.0, 1.0) for _ in range(frame.height)])
    )
    unadjusted = Method(name="unadjusted", procedure="unadjusted")
    bound = bind(
        frame,
        design=increment.Observational(
            control_group=C, adjustment=increment.AdjustmentSet(covariates=("tenure",))
        ),
        metrics=[conversion(name, decision_method=unadjusted) for name in columns],
        plan=SECONDARIES,
    )
    observational = next(row for row in run(*bound).readout() if row.metric == "a")
    above = family_member({"p": BASE_6000, "a": treatment_at(2610), "b": BASE_6000})
    large = {C: (100_000, 400_000), T: (104_000, 400_000)}
    saved = family_member({"p": large, "a": large, "b": large}, counts=True).model_dump(mode="json")

    def against(row: Any, null_lift: float) -> Any:
        changed = row.model_copy(update={"null_lift": null_lift})
        return {"note": changed.note, "evidence": changed.delta_evidence, **row_reads(changed)}

    return {
        "observational": [observational.note, against(observational, 0.05)],
        "without_note": [above.note, against(above, -0.05)],
        "edited_null": {
            str(null): attempt(
                lambda n=null: row_reads(LiftEstimate.model_validate({**saved, "null_lift": n}))
            )
            for null in (0.0, 0.05, 1.0)
        },
    }


# --------------------------------------------------------------------------------------
# directed cases of the method lane: rules of the note no other call reaches
# --------------------------------------------------------------------------------------


@call(
    "directed.null_inside_bracket",
    "a margin whose null falls inside the last bracket of the end it is tested against, or on "
    "the bracket's outer side itself: the reported end is never left equal to it or past it",
)
def directed_null_inside_bracket() -> Any:
    return {
        f"{direction}:margin={margin}": analyze(SPARSE, **guardrail(direction, margin=margin))
        for direction, margin in (
            ("increase", 0.0043),
            ("increase", 0.0045776521946687),
            ("increase", 0.0040914874435009),
            ("decrease", 11.33),
        )
    }


@call(
    "directed.end_too_low_to_find",
    "no conversion among a few control units, one among very many of treatment, a strict level: "
    "the lower end lies below the search's reach, so it is reported as -1 with a note",
)
def directed_end_too_low_to_find() -> Any:
    return {
        "greater": analyze_counts(
            {C: (0, 5), T: (1, 1_000_000_000)}, plan=plan(alpha=1e-6, alternative="greater")
        ),
        "two-sided": analyze_counts({C: (0, 20), T: (1, 10_000_000)}, plan=plan(alpha=4e-8)),
    }


@call(
    "directed.one_control_unit_at_a_strict_level",
    "one control unit has an interval in closed form, so a level below the solver's floor is served",
)
def directed_one_control_unit() -> Any:
    return {
        str(x_c): analyze_counts({C: (x_c, 1), T: (9, 200)}, plan=plan(alpha=1e-9))
        for x_c in (0, 1)
    }


@call(
    "directed.one_sided_exact_family",
    "one-sided secondaries on the exact test, one with a relative and one with an absolute "
    "margin: a selected row is cut twice, and keeps its open end, its null and its level",
)
def directed_one_sided_exact_family() -> Any:
    columns = {"p": SPARSE, "a": SPARSE_STRONG, "b": SPARSE, "c": {C: (60, 200), T: (12, 200)}}
    out = {}
    for alternative in ("greater", "less"):
        for name, margin in (
            ("no_margin", {}),
            ("margin", {"margin": 0.2}),
            ("abs", {"margin_abs": 0.03}),
        ):
            direction = "increase" if alternative == "greater" else "decrease"
            metrics = [conversion(n, preferred_direction=direction) for n in columns]
            chosen = AnalysisPlan(
                primary="p",
                secondaries=tuple(ExperimentMetric(metric=n, **margin) for n in ("a", "b", "c")),
                alternative=alternative,
                q=0.03,
            )
            out[f"{alternative}:{name}"] = analyze(
                metrics_frame(columns), metrics=metrics, plan=chosen
            )
    out["two_sided:abs"] = analyze(
        metrics_frame(columns),
        metrics=[conversion(n, preferred_direction="increase") for n in columns],
        plan=AnalysisPlan(
            primary="p",
            secondaries=tuple(ExperimentMetric(metric=n, margin_abs=0.03) for n in ("a", "b", "c")),
            q=0.03,
        ),
    )
    return out


@call(
    "directed.family_with_a_refused_row",
    "secondaries at a level the exact test cannot resolve: their refused rows end the whole call, "
    "while a primary's refused row is a failed cell",
)
def directed_family_with_a_refused_row() -> Any:
    columns = {"p": SPARSE, "a": SPARSE, "b": SPARSE_STRONG}
    metrics, strict = [conversion(name) for name in columns], 1e-9
    return {
        "secondaries": attempt(
            lambda: analyze(
                metrics_frame(columns),
                metrics=metrics,
                plan=AnalysisPlan(primary="p", secondaries=("a", "b"), alpha=strict),
            )
        ),
        "primary": attempt(
            lambda: analyze(
                metrics_frame({"p": SPARSE}),
                metrics=metrics[:1],
                plan=AnalysisPlan(primary="p", alpha=strict),
            )
        ),
    }


@call(
    "directed.null_past_the_float_margin",
    "sets no fresh cut would give at another null (100,000,000 units, alpha 4.5e-8): the null "
    "that control alone rejects is answered, any other is refused",
)
def directed_null_past_the_float_margin() -> Any:
    counts = {"x_c": 60, "n_c": 100_000_000, "x_t": 100, "n_t": 100_000_000}
    levels = {"decision_alpha": 4.5e-8, "nuisance_beta": 4.5e-8 / 32}
    one = a_set(
        alpha=9e-8,
        level=1 - 9e-8,
        geometry="upper_bound",
        lower=-1.0,
        upper=9.0,
        **counts,
        **levels,
    )
    central = a_set(alpha=4.5e-8, level=1 - 4.5e-8, lower=-1.0, upper=9.0, **counts, **levels)
    return {
        "less:null=1e9": attempt(lambda: one.null_p_value(1e9, "less")),
        "less:null=0": attempt(lambda: one.null_p_value(0.0, "less")),
        "two-sided:null=1e9": attempt(lambda: central.null_p_value(1e9, "two-sided")),
        "two-sided:null=0": attempt(lambda: central.null_p_value(0.0, "two-sided")),
        "greater:null=1e9": attempt(lambda: central.null_p_value(1e9, "greater")),
        "tail:null=1e9": attempt(lambda: central.null_rejection_tail(1e9)),
    }


@call(
    "directed.delta_row_on_another_side",
    "a two-sided delta row asked for a one-sided interval keeps its two-sided dense level: "
    "saved, it cannot be read back",
)
def directed_delta_row_on_another_side() -> Any:
    row = first_row(DENSE, plan=plan())
    other = row.reintervalize(0.01, interval_alternative="greater")
    text = other.model_dump_json()
    return {
        "dense_level": other.delta_evidence.dense_level,
        "alternative": other.alternative,
        "restored": attempt(lambda: LiftEstimate.model_validate_json(text)),
    }


@call(
    "directed.two_exact_faults",
    "two faults at once on the exact route: the arm ceiling with a level below the solver's "
    "floor, that floor with a dominating float margin, clusters with a prior",
)
def directed_two_exact_faults() -> Any:
    over = {C: (2, 2_000_000_000), T: (9, 2_000_000_000)}
    large = {C: (30, 100_000_000), T: (90, 100_000_000)}
    exact = procedure(conversion_inference="finite_sample", alpha=1e-9)
    return {
        "ceiling_and_solver_floor": analyze_counts(over, plan=plan(alpha=1e-9)),
        "margin_and_solver_floor": analyze_counts(large, plan=plan(alpha=1e-9)),
        "margin_and_solver_floor:greater": analyze_counts(
            large, plan=plan(alpha=1e-9, alternative="greater")
        ),
        "cluster_and_prior": analyze(
            clustered_frame(SPARSE),
            metrics=[conversion(prior=Normal(mu=0.0, sigma=0.3), decision_method=EXACT)],
            cluster="cluster",
        ),
        "plan:ceiling_and_solver_floor": power_at(2_000_000_000, 0.5, RATE, exact),
        "plan:solver_floor_and_cells": power_at(2_000_000, 0.05, RATE, exact),
    }


@call(
    "directed.plan_triggered_half_units",
    "analysed counts are rounded half to even: 121 and 123 assigned units at a trigger rate of a half",
)
def directed_plan_triggered_half_units() -> Any:
    half = Baseline(mean=0.20, var=0.16, metric_type="conversion", trigger_rate=0.5)
    return {
        str(n): power_at(n, 1.0, half, procedure(), PowerDesign(allocation=share))
        for n, share in ((121, 0.5), (123, 0.5), (121, 0.3))
    }


@call(
    "directed.plan_dense_sides",
    "enumerated plans whose counts are decided by the delta method: each side, a shifted null, "
    "an effect in the wrong direction, unequal arms",
)
def directed_plan_dense_sides() -> Any:
    half = Baseline.from_proportion(0.5)
    out = {}
    for side, lift in (("greater", 0.08), ("less", -0.08), ("two-sided", -0.08)):
        for null in (0.0, 0.02, -0.03):
            chosen = procedure(
                alpha=0.2 if side == "two-sided" else 0.1, alternative=side, null_lift=null
            )
            out[f"{side}:null={null}"] = power_at(1300, lift, half, chosen)
    out["wrong_side"] = power_at(1300, -0.03, half, procedure(alpha=0.1, alternative="greater"))
    out["unequal"] = power_at(1300, 0.08, half, procedure(alpha=0.2), PowerDesign(allocation=0.4))
    return out


@call(
    "directed.plan_partial_uptake",
    "a shifted null under partial uptake: a null below everything uptake can reach leaves no "
    "decrease and starts an increase past zero; a target the ceiling of the rate cannot reach; "
    "a null whose share for the units that take part exceeds every float",
)
def directed_plan_partial_uptake() -> Any:
    taken = Baseline(mean=0.20, var=0.16, metric_type="conversion", compliance=0.5)
    out = {}
    for side in ("greater", "less", "two-sided"):
        for null in (-0.6, 0.1):
            chosen = procedure(alternative=side, null_lift=null)
            out[f"{side}:null={null}"] = attempt(
                lambda p=chosen: minimum_detectable_effect(120, taken, p)
            )
    high = Baseline(mean=0.80, var=0.16, metric_type="conversion", compliance=0.5)
    out["rate_ceiling"] = attempt(lambda: minimum_detectable_effect(60, high, procedure()))
    out["rate_ceiling:less"] = attempt(
        lambda: minimum_detectable_effect(60, high, procedure(alternative="less"))
    )
    tiny = Baseline(mean=1e-307, var=1e-307, metric_type="conversion", compliance=0.00555)
    out["null_past_the_floats"] = attempt(
        lambda: minimum_detectable_effect(10, tiny, procedure(alternative="less", null_lift=1e306))
    )
    return out


@call(
    "directed.plan_budgets",
    "a plan between the two tests with more count pairs than one evaluation decides: over "
    "100,000 on the delta method beside over 150,000 on the exact test",
)
def directed_plan_budgets() -> Any:
    return power_at(6_000, 0.05, Baseline.from_proportion(0.38), procedure())


@call(
    "directed.plan_size_stops_at_cells",
    "a size search that reaches the largest lattice planning stores before its target: the "
    "power there is known too loosely to say, or falls short even at its upper end",
)
def directed_plan_size_stops_at_cells() -> Any:
    exact, half = procedure(conversion_inference="finite_sample"), Baseline.from_proportion(0.5)
    return {
        str(power): attempt(
            lambda p=power: required_sample_size(0.001, half, exact, PowerDesign(power=p))
        )
        for power in (0.8, 0.999)
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
