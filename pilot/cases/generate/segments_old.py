"""Numeric snapshot of the public behaviour of segment (breakout) readouts in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/segments_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python segments_old.py write <path.json>      record every call's public output
    python segments_old.py compare <path>         recompute and print every difference; exit 1 if any
    python segments_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only public entry points are imported: ``increment``, ``increment.artifacts``,
``increment.evidence``, ``increment.estimators``, ``increment.results``, ``increment.store``
and ``increment.workflows``. One directed call also imports
``increment.breakout.estimates.run_breakout``, a function nothing in the package calls and
no guide documents; its error codes are in the error-code reference. The warehouse path runs
on an in-memory DuckDB database, on one thread so that sums add in a fixed order.
Inputs are literal or seeded; nothing touches the network, a clock or a file outside a
temporary directory.

Three kinds of field are left out because they cannot repeat (``without`` and ``refused``
below): identities that follow a freshly published artifact's random identifiers, the clock
and evidence digest of a logged decision event, and this script's own temporary directory
inside a refusal's context.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import re
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

import increment
from increment import (
    AnalysisPlan,
    Encouragement,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    MultiplicitySpec,
    Randomized,
    View,
    Winsorization,
    from_frame,
    run,
)
from increment.evidence import BreakoutIdentity

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

ALL_SEGMENTS = View.breakout(())
ROW_READS = (
    "stat_sig",
    "p_value",
    "rejection_side",
    "metric_rejection_side",
    "control_sign",
    "decision_available",
    "construction_cause",
)


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads after declaring a breakout view.
# --------------------------------------------------------------------------------------


def segment(*properties: str, source: str | None = None) -> tuple[Any, ...]:
    """The selector tuple ``View.breakout`` takes for the named breakout columns."""
    return tuple(BreakoutIdentity(name, source) for name in properties)


def without(value: Any, *keys: str) -> Any:
    """A recorded value with the named fields removed at every depth.

    For fields that cannot repeat: identities derived from a freshly published artifact, and
    a clock. ``effective_modes`` goes whole because the artifact's identifiers are its keys.
    """
    value = norm(value)
    if isinstance(value, dict):
        return {key: without(item, *keys) for key, item in value.items() if key not in keys}
    if isinstance(value, list):
        return [without(item, *keys) for item in value]
    return value


def describe(rows: Any, backend: str | None = "polars", *, text: bool = False) -> dict[str, Any]:
    """One ``BreakoutEstimates`` collection as a user reads it: rows, verdict methods, frame.

    ``text`` adds each row's own short text form, split into words.
    """
    out: dict[str, Any] = {
        "collection": type(rows).__name__,
        "rows": attempt(lambda: list(rows)),
        "reads": [{name: attempt(getattr(row, name)) for name in ROW_READS} for row in list(rows)],
    }
    if text:
        out["text"] = [attempt(lambda row=row: repr(row).split()) for row in list(rows)]
    if backend is not None:
        out["frame"] = attempt(lambda: rows.to_frame(backend=backend))
    metadata = getattr(rows, "metadata", None)
    if metadata is not None:
        out["advisories"] = attempt(
            lambda: [
                (record.cell, record.advisories) for record in metadata.cells if record.advisories
            ]
        )
        out["families"] = attempt(lambda: metadata.scope.families)
        out["populations"] = attempt(lambda: metadata.scope.populations)
        out["partial"] = attempt(lambda: (metadata.partial, metadata.partial_reason))
    return out


def read(
    experiment: Any,
    reader: Any,
    view: Any = ALL_SEGMENTS,
    *,
    backend: str | None = "polars",
    declare: bool = True,
    select: bool = True,
    run_options: Mapping[str, Any] | None = None,
    result_frame: bool = False,
    cells: bool = False,
    text: bool = False,
    then: Callable[[Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run one breakout view and record its rows, families and the run's decisions.

    ``declare`` adds the view to the experiment; ``select`` passes it as ``views=``, so the
    run reads only it. ``then(experiment, reader, result)`` adds whatever else the call reads.
    """
    out: dict[str, Any] = {}
    with reader:
        try:
            declared = experiment.with_views(view) if declare else experiment
            options = dict(run_options or {})
            if select:
                options.setdefault("views", (view,))
            result = run(declared, reader, **options)
        except Exception as error:
            return {"run": {"$raised": raised(error)}}
        try:
            rows = result.readout(view)
        except Exception as error:
            out["readout"] = {"$raised": raised(error)}
        else:
            out["readout"] = describe(rows, backend, text=text)
        out["decisions"] = attempt(lambda: result.decisions)
        if result_frame:
            out["result_frame"] = attempt(lambda: result.to_frame(backend=backend))
        if cells:
            out["cells"] = attempt(lambda: result.cells)
        if then is not None:
            out["then"] = attempt(lambda: then(declared, reader, result))
    return out


def analyze(
    frame: Any,
    *,
    view: Any = ALL_SEGMENTS,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> dict[str, Any]:
    """Bind a one-row-per-unit frame with ``from_frame`` and read a breakout view of it."""
    options = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "control": "control",
        "breakouts": ["country"],
        **binding,
    }
    try:
        experiment, reader = from_frame(frame, **options)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, view, **dict(reading or {}))


# --------------------------------------------------------------------------------------
# Inputs: one seeded table of units with every column the calls read.
# --------------------------------------------------------------------------------------

COUNTRIES = ("US", "GB", "DE")
LIFT = {"US": 0.15, "GB": 0.0, "DE": -0.04, "FR": 0.30, None: 0.05}


def units(
    n: int = 900,
    *,
    seed: int = 7,
    arms: Sequence[str] = ("control", "treatment"),
    countries: Sequence[Any] = COUNTRIES,
    lift: Mapping[Any, float] = LIFT,
) -> dict[str, list[Any]]:
    """Seeded per-unit columns: two segment columns, a mean, a conversion, a ratio, a covariate."""
    rng = np.random.default_rng(seed)
    arm = [arms[i] for i in rng.integers(0, len(arms), n)]
    country = [countries[i] for i in rng.integers(0, len(countries), n)]
    device = [("mobile", "desktop")[i] for i in rng.integers(0, 2, n)]
    pre = rng.gamma(4.0, 5.0, n)
    noise = rng.normal(0.0, 4.0, n)
    uniform = rng.random(n)
    sessions = rng.integers(1, 6, n)
    basket = rng.gamma(2.0, 3.0, n)
    took = rng.random(n)
    team = rng.integers(0, max(n // 6, 2), n)
    exposed = rng.integers(0, 14, n)
    effect = [
        0.0 if a == arms[0] else lift.get(c, 0.0) * (1 + arms.index(a)) / 2
        for a, c in zip(arm, country, strict=True)
    ]
    return {
        "unit": [f"u{i:05d}" for i in range(n)],
        "arm": arm,
        "country": country,
        "device": device,
        "revenue": [
            round(float((12.0 + 0.6 * p + e) * (1 + s)), 6)
            for p, e, s in zip(pre, noise, effect, strict=True)
        ],
        "converted": [int(u < 0.30 * (1 + 2 * s)) for u, s in zip(uniform, effect, strict=True)],
        "orders": [
            round(float(k * b * (1 + s)), 6)
            for k, b, s in zip(sessions, basket, effect, strict=True)
        ],
        "sessions": [int(k) for k in sessions],
        "pre_revenue": [round(float(p), 6) for p in pre],
        "took_up": [
            int((a != arms[0] and u < 0.7) or u < 0.1) for a, u in zip(arm, took, strict=True)
        ],
        "team": [f"t{int(i):03d}" for i in team],
        "exposed": [int(i) for i in exposed],
    }


def table(columns: Mapping[str, Sequence[Any]], backend: str = "polars") -> Any:
    """The same columns as a polars, pandas or pyarrow table."""
    if backend == "polars":
        return pl.DataFrame(dict(columns))
    if backend == "pandas":
        return pd.DataFrame(dict(columns))
    return pa.table(dict(columns))


def keep(columns: Mapping[str, Sequence[Any]], rows: Sequence[int]) -> dict[str, list[Any]]:
    """The named rows of a column table, in the order given."""
    return {name: [values[i] for i in rows] for name, values in columns.items()}


def where(
    columns: Mapping[str, Sequence[Any]], test: Callable[[dict[str, Any]], bool]
) -> list[int]:
    """Row numbers whose row passes ``test``."""
    names = list(columns)
    count = len(columns[names[0]])
    return [i for i in range(count) if test({name: columns[name][i] for name in names})]


def trim(
    columns: Mapping[str, Sequence[Any]], limits: Mapping[tuple[Any, str], int]
) -> dict[str, list[Any]]:
    """Keep at most ``limits[(country, arm)]`` units of each named cell; other cells whole."""
    seen: dict[tuple[Any, str], int] = {}
    rows = []
    for i, cell in enumerate(zip(columns["country"], columns["arm"], strict=True)):
        seen[cell] = seen.get(cell, 0) + 1
        if seen[cell] <= limits.get(cell, seen[cell]):
            rows.append(i)
    return keep(columns, rows)


def multiplicity(correction: str, view_q: float | None = None, **plan: Any) -> Any:
    """A plan whose segmented views use the named correction; ``view_q`` is the policy's q."""
    spec = (
        MultiplicitySpec(correction=correction)
        if view_q is None
        else MultiplicitySpec(correction=correction, q=view_q)
    )
    return AnalysisPlan(view_multiplicity=spec, **plan)


REVENUE = MetricSpec(name="revenue", type="mean")
CONVERTED = MetricSpec(name="converted", type="conversion")
PER_SESSION = MetricSpec(
    name="orders_per_session", type="ratio", numerator="orders", denominator="sessions"
)
THREE = [REVENUE, CONVERTED, PER_SESSION]
UNITS = units()
THREE_ARMS = units(1200, seed=11, arms=("control", "treatment", "variant_b"))


# --------------------------------------------------------------------------------------
# Documented examples
# --------------------------------------------------------------------------------------


def _heterogeneity_guide_frame() -> pl.DataFrame:
    """docs/guides/heterogeneity-and-rollout.md, first step, as written."""
    rng = np.random.default_rng(21)
    n = 4000
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    segment_ = rng.choice(["us", "eu", "apac"], size=n)
    seg_lift = {"us": 0.10, "eu": 0.02, "apac": -0.01}
    base = 20.0
    revenue = (
        base
        + np.array([seg_lift[s] for s in segment_]) * base * (variant == "treatment")
        + rng.normal(0, 6, n)
    )
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": variant,
            "segment": segment_,
            "revenue": revenue,
        }
    )


@call("doc.heterogeneity_first_step", "guide: one breakout readout of a mean over three segments")
def _doc_heterogeneity_first_step() -> Any:
    experiment, reader = from_frame(
        _heterogeneity_guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[MetricSpec(name="revenue", type="mean")],
        breakouts=["segment"],
    )
    return read(experiment, reader, View.breakout(()), result_frame=True, cells=True)


def _specification_guide_units() -> pd.DataFrame:
    """docs/guides/experiment-specifications.md, "Save selected segments", as written."""
    return pd.DataFrame(
        {
            "unit": range(80),
            "arm": ["control"] * 40 + ["treatment"] * 40,
            "country": ["US", "GB"] * 40,
            "revenue": [10.0 + index % 7 for index in range(80)],
            "latency": [100.0 + index % 5 for index in range(80)],
        }
    )


def _specification_guide_binding() -> tuple[Any, Any]:
    return from_frame(
        _specification_guide_units(),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[
            MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
            MetricSpec(name="latency", type="mean", preferred_direction="decrease"),
        ],
        plan=AnalysisPlan(
            primary="revenue",
            guardrails=[ExperimentMetric(metric="latency", margin_abs=5.0)],
        ),
        breakouts=["country"],
    )


@call(
    "doc.selected_segments_saved",
    "guide: a breakout of one selected metric saved beside the complete overall decision",
)
def _doc_selected_segments_saved() -> Any:
    from tempfile import TemporaryDirectory

    from increment.store import ParquetResultsStore
    from increment.workflows import metrics

    experiment, reader = _specification_guide_binding()
    revenue = next(metric for metric in metrics(experiment, reader) if metric.name == "revenue")
    segments = View.breakout((BreakoutIdentity("country", source=None),), metrics=(revenue,))
    experiment = experiment.with_views(segments)
    out: dict[str, Any] = {}
    with reader, TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        result = run(experiment, reader, results_store=store)
        handle = store.open_run(
            result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
        )
        restored = increment.RunResult.from_handle(handle, registration=experiment.registration)
        out["segments"] = describe(result.readout(segments))
        out["overall"] = attempt(lambda: result.readout(View.overall()).to_frame(backend="polars"))
        out["decisions"] = attempt(lambda: result.decisions)
        out["restored_decisions_equal"] = restored.decisions == result.decisions
        out["restored_cells_equal"] = restored.cells == result.cells
        out["restored_frame"] = attempt(lambda: restored.to_frame(backend="polars"))
        out["restored_readout"] = attempt(lambda: describe(restored.readout(segments)))
    return out


@call(
    "doc.selected_segments_without_overall",
    "guide: a saved selective breakout without the overall view is refused before writing",
)
def _doc_selected_segments_without_overall() -> Any:
    from tempfile import TemporaryDirectory

    from increment.store import ParquetResultsStore
    from increment.workflows import metrics

    experiment, reader = _specification_guide_binding()
    revenue = next(metric for metric in metrics(experiment, reader) if metric.name == "revenue")
    segments = View.breakout((BreakoutIdentity("country", source=None),), metrics=(revenue,))
    experiment = experiment.with_views(segments)
    out: dict[str, Any] = {}
    with reader, TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        out["only_segments"] = attempt(
            lambda: run(experiment, reader, views=(segments,), results_store=store).decisions
        )
        out["global_metric_selection"] = attempt(
            lambda: run(experiment, reader, metrics=["revenue"], results_store=store).decisions
        )
        out["unsaved_only_segments"] = attempt(
            lambda: describe(run(experiment, reader, views=(segments,)).readout(segments))
        )
        out["files_written"] = sorted(p.name for p in Path(directory).rglob("*") if p.is_file())
    return out


# --------------------------------------------------------------------------------------
# The correction across segments: MultiplicitySpec, q, alpha
# --------------------------------------------------------------------------------------


@call("correction.default_mean", "no plan: a randomized breakout of one mean is one BH family")
def _correction_default_mean() -> Any:
    return analyze(table(UNITS), metrics=[REVENUE], reading={"result_frame": True})


@call("correction.default_three_kinds", "no plan: mean, conversion and ratio share one BH family")
def _correction_default_three_kinds() -> Any:
    return analyze(table(UNITS), metrics=THREE)


for _correction in ("bh", "bonferroni", "none"):

    @call(
        f"correction.{_correction}",
        f"view_multiplicity correction={_correction!r} over three metric kinds",
    )
    def _correction_named(correction: str = _correction) -> Any:
        return analyze(table(UNITS), metrics=THREE, plan=multiplicity(correction))


for _name, _q in (
    ("tiny", 1e-9),
    ("small", 0.01),
    ("typical", 0.2),
    ("above_alpha", 0.6),
    ("near_one", 1 - 1e-9),
):

    @call(f"correction.bh_q_{_name}", f"BH family at q={_q!r}: selection and selected intervals")
    def _correction_bh_q(q: float = _q) -> Any:
        return analyze(table(UNITS), metrics=THREE, plan=multiplicity("bh", q))


@call("correction.q_outside_range", "q of 0, 1, below 0 and above 1 on a BH view policy")
def _correction_q_outside_range() -> Any:
    return {
        repr(q): attempt(lambda q=q: MultiplicitySpec(correction="bh", q=q))
        for q in (0.0, 1.0, -0.1, 1.5, float("nan"))
    }


@call("correction.q_with_other_correction", "q supplied with bonferroni or none is refused")
def _correction_q_with_other_correction() -> Any:
    return {
        "bonferroni": attempt(lambda: MultiplicitySpec(correction="bonferroni", q=0.1)),
        "none": attempt(lambda: MultiplicitySpec(correction="none", q=0.1)),
        "bh_default_q": attempt(lambda: MultiplicitySpec(correction="bh")),
        "bh_q_none": attempt(lambda: MultiplicitySpec(correction="bh", q=None)),
        "unknown": attempt(lambda: MultiplicitySpec(correction="holm")),
    }


@call("correction.plan_q_alone", "plan q without a view policy sets the default BH family's q")
def _correction_plan_q_alone() -> Any:
    return analyze(table(UNITS), metrics=THREE, plan=AnalysisPlan(q=0.6))


@call("correction.view_q_over_plan_q", "a view policy's q acts in place of the plan's q")
def _correction_view_q_over_plan_q() -> Any:
    return analyze(table(UNITS), metrics=THREE, plan=multiplicity("bh", 0.6, q=0.01))


for _name, _alpha in (("small", 0.01), ("large", 0.2), ("tiny", 1e-9), ("near_one", 1 - 1e-9)):

    @call(
        f"correction.alpha_{_name}",
        f"plan alpha={_alpha!r} under each correction: nominal level, Bonferroni share, FCR cap",
    )
    def _correction_alpha(alpha: float = _alpha) -> Any:
        return {
            correction: analyze(
                table(UNITS),
                metrics=[REVENUE, CONVERTED],
                plan=multiplicity(correction, alpha=alpha),
                reading={"backend": None},
            )
            for correction in ("bh", "bonferroni", "none")
        }


@call("correction.alpha_outside_range", "plan alpha of 0, 1, below 0 and above 1")
def _correction_alpha_outside_range() -> Any:
    return {
        repr(alpha): attempt(lambda alpha=alpha: AnalysisPlan(alpha=alpha))
        for alpha in (0.0, 1.0, -0.1, 1.5)
    }


@call(
    "correction.bonferroni_two_metrics_unequal_cells",
    "Bonferroni divides alpha per metric by that metric's own eligible arm-segment cells",
)
def _correction_bonferroni_unequal() -> Any:
    data = dict(UNITS)
    # GB has no observed conversion value: its conversion cells leave that metric's count.
    data["converted"] = [
        None if country == "GB" else value
        for value, country in zip(data["converted"], data["country"], strict=True)
    ]
    return analyze(
        table(data),
        metrics=[REVENUE, MetricSpec(name="converted", type="conversion", missing="skip")],
        plan=multiplicity("bonferroni"),
    )


# --------------------------------------------------------------------------------------
# Hypotheses: alternative, margins, plan roles
# --------------------------------------------------------------------------------------

for _alternative in ("greater", "less"):
    for _correction in ("bh", "bonferroni", "none"):

        @call(
            f"hypothesis.{_alternative}_{_correction}",
            f"one-sided alternative={_alternative!r} forwarded to each segment under {_correction}",
        )
        def _hypothesis_alternative(
            alternative: str = _alternative, correction: str = _correction
        ) -> Any:
            return analyze(
                table(UNITS),
                metrics=THREE,
                plan=multiplicity(
                    correction, 0.6 if correction == "bh" else None, alternative=alternative
                ),
            )


def _roles_plan(correction: str, **plan: Any) -> Any:
    return multiplicity(
        correction,
        primary="revenue",
        secondaries=("converted",),
        guardrails=(ExperimentMetric(metric="orders_per_session", margin=0.10),),
        **plan,
    )


DIRECTED = [
    MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
    MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
    MetricSpec(
        name="orders_per_session",
        type="ratio",
        numerator="orders",
        denominator="sessions",
        preferred_direction="increase",
    ),
]

for _correction in ("bh", "bonferroni", "none"):

    @call(
        f"hypothesis.roles_{_correction}",
        f"primary, secondary and relative-margin guardrail read by segment under {_correction}",
    )
    def _hypothesis_roles(correction: str = _correction) -> Any:
        return analyze(
            table(UNITS),
            metrics=DIRECTED,
            plan=_roles_plan(correction),
            view=View.breakout(segment("country")),
            reading={"select": False, "result_frame": True},
        )


@call(
    "hypothesis.guardrail_absolute_margin",
    "an absolute-margin guardrail is tested per segment on the additive scale",
)
def _hypothesis_guardrail_absolute_margin() -> Any:
    return {
        correction: analyze(
            table(UNITS),
            metrics=DIRECTED,
            plan=multiplicity(
                correction,
                primary="converted",
                guardrails=(
                    ExperimentMetric(metric="revenue", margin_abs=1.5),
                    ExperimentMetric(metric="orders_per_session", margin_abs=0.5),
                ),
            ),
        )
        for correction in ("bh", "bonferroni", "none")
    }


@call(
    "hypothesis.guardrail_decrease_direction",
    "a decrease-preferred guardrail puts its adverse side above the margin",
)
def _hypothesis_guardrail_decrease_direction() -> Any:
    metrics = [
        MetricSpec(name="revenue", type="mean", preferred_direction="decrease"),
        MetricSpec(name="converted", type="conversion", preferred_direction="decrease"),
    ]
    return analyze(
        table(UNITS),
        metrics=metrics,
        plan=AnalysisPlan(
            guardrails=(
                ExperimentMetric(metric="revenue", margin=0.05),
                ExperimentMetric(metric="converted", margin_abs=0.05),
            )
        ),
    )


@call(
    "hypothesis.two_primaries_no_alpha_split",
    "two primaries: segments test at the plan alpha, without the whole-window primary split",
)
def _hypothesis_two_primaries() -> Any:
    return {
        correction: analyze(
            table(UNITS),
            metrics=DIRECTED,
            plan=multiplicity(correction, primary=("revenue", "converted")),
            reading={"backend": None},
        )
        for correction in ("bh", "bonferroni", "none")
    }


@call("hypothesis.unassigned_in_plan", "a declared plan that names none of the metrics")
def _hypothesis_unassigned_in_plan() -> Any:
    return {
        "empty_plan": analyze(table(UNITS), metrics=[REVENUE, CONVERTED], plan=AnalysisPlan()),
        "other_metric_primary": analyze(
            table(UNITS), metrics=[REVENUE, CONVERTED], plan=AnalysisPlan(primary="converted")
        ),
    }


# --------------------------------------------------------------------------------------
# Arms, segment columns and selection
# --------------------------------------------------------------------------------------

for _correction in ("bh", "bonferroni", "none"):

    @call(
        f"arms.three_arms_{_correction}",
        f"two treatment arms: every arm-segment pair is a cell under {_correction}",
    )
    def _arms_three(correction: str = _correction) -> Any:
        return analyze(table(THREE_ARMS), metrics=THREE, plan=multiplicity(correction))


@call("arms.control_named_by_design", "control named by a Randomized design with an allocation")
def _arms_control_named_by_design() -> Any:
    return analyze(
        table(UNITS),
        metrics=[REVENUE],
        control=None,
        design=Randomized(control_group="treatment", allocation={"control": 0.5, "treatment": 0.5}),
    )


@call("dimension.two_columns_all", "two breakout columns, all selected: one family per column")
def _dimension_two_columns_all() -> Any:
    return analyze(
        table(UNITS),
        metrics=[REVENUE, CONVERTED],
        breakouts=["country", "device"],
        reading={"result_frame": True},
    )


@call("dimension.two_columns_select_one", "two breakout columns declared, one selected by a view")
def _dimension_two_columns_select_one() -> Any:
    return {
        name: analyze(
            table(UNITS),
            metrics=[REVENUE, CONVERTED],
            breakouts=["country", "device"],
            view=View.breakout(segment(name)),
            reading={"backend": None},
        )
        for name in ("country", "device")
    }


@call("dimension.two_views_one_run", "two breakout views of different columns in one run")
def _dimension_two_views_one_run() -> Any:
    experiment, reader = from_frame(
        table(UNITS),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[REVENUE],
        breakouts=["country", "device"],
    )
    by_country, by_device = View.breakout(segment("country")), View.breakout(segment("device"))
    experiment = experiment.with_views(by_country, by_device)
    with reader:
        result = run(experiment, reader)
        return {
            "country": describe(result.readout(by_country), None),
            "device": describe(result.readout(by_device), None),
            "overall": attempt(lambda: result.readout(View.overall()).to_frame(backend="polars")),
            "decisions": attempt(lambda: result.decisions),
            "result_frame": attempt(lambda: result.to_frame(backend="polars")),
            "summary_frame": attempt(lambda: result.to_frame(backend="polars", columns="summary")),
        }


@call("dimension.view_metrics_subset", "View.breakout(metrics=...) narrows the rows and the family")
def _dimension_view_metrics_subset() -> Any:
    from increment.workflows import metrics

    experiment, reader = from_frame(
        table(UNITS),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=THREE,
        breakouts=["country"],
    )
    declared = {metric.name: metric for metric in metrics(experiment, reader)}
    out = {}
    for name, chosen in (
        ("one", ("converted",)),
        ("two_reordered", ("orders_per_session", "revenue")),
        ("empty_keeps_all", ()),
    ):
        view = View.breakout(segment("country"), metrics=tuple(declared[m] for m in chosen))
        experiment_, reader_ = from_frame(
            table(UNITS),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=THREE,
            breakouts=["country"],
        )
        out[name] = read(experiment_, reader_, view, backend=None)
    reader.close()
    return out


@call("dimension.run_metrics_option", "run(metrics=...) narrows a breakout view's metrics")
def _dimension_run_metrics_option() -> Any:
    return {
        "one": analyze(
            table(UNITS), metrics=THREE, reading={"run_options": {"metrics": ["converted"]}}
        ),
        "unknown": analyze(
            table(UNITS), metrics=THREE, reading={"run_options": {"metrics": ["absent"]}}
        ),
        "empty": analyze(table(UNITS), metrics=THREE, reading={"run_options": {"metrics": []}}),
    }


@call(
    "dimension.exploratory_metrics_option",
    "run(exploratory_metrics=...) adds rows outside the plan's metrics",
)
def _dimension_exploratory_metrics_option() -> Any:
    plan = AnalysisPlan(primary="revenue")
    return {
        correction: analyze(
            table(UNITS),
            metrics=[REVENUE, CONVERTED],
            plan=multiplicity(correction, primary="revenue"),
            reading={"run_options": {"exploratory_metrics": ["converted"]}, "backend": None},
        )
        for correction in ("bh", "bonferroni", "none")
    } | {
        "unknown": analyze(
            table(UNITS),
            metrics=[REVENUE, CONVERTED],
            plan=plan,
            reading={"run_options": {"exploratory_metrics": ["absent"]}},
        ),
        "already_in_plan": analyze(
            table(UNITS),
            metrics=[REVENUE, CONVERTED],
            plan=plan,
            reading={"run_options": {"exploratory_metrics": ["revenue"]}},
        ),
    }


@call("dimension.labels", "segment labels: booleans, integers, missing values and odd strings")
def _dimension_labels() -> Any:
    base = units(480, seed=5)
    count = len(base["unit"])
    columns = {
        "boolean": [i % 2 == 0 for i in range(count)],
        "integer": [i % 3 for i in range(count)],
        "with_null": [None if i % 4 == 0 else ("a", "b")[i % 2] for i in range(count)],
        "strings": [("True", "true", " spaced ", "ünï")[i % 4] for i in range(count)],
    }
    out = {}
    for name, values in columns.items():
        for backend in ("polars", "pandas", "pyarrow"):
            data = {**base, "label": values}
            out[f"{name}:{backend}"] = analyze(
                table(data, backend),
                metrics=[REVENUE],
                breakouts=["label"],
                reading={"backend": None},
            )
    return out


# --------------------------------------------------------------------------------------
# Methods and metric kinds
# --------------------------------------------------------------------------------------

CUPED = Method.cuped(covariates="pre_revenue")
ADJUSTED = MetricSpec(name="revenue", type="mean", decision_method=CUPED)


@call("method.cuped_decision", "scalar CUPED as the decision method, under each correction")
def _method_cuped_decision() -> Any:
    return {
        correction: analyze(table(UNITS), metrics=[ADJUSTED], plan=multiplicity(correction))
        for correction in ("bh", "bonferroni", "none")
    }


@call("method.cuped_sensitivity", "an unadjusted decision row with a CUPED sensitivity row")
def _method_cuped_sensitivity() -> Any:
    metric = MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))
    return {
        correction: analyze(table(UNITS), metrics=[metric], plan=multiplicity(correction, view_q))
        for correction, view_q in (("bh", 0.6), ("bonferroni", None), ("none", None))
    }


@call("method.run_overrides", "run(decision_method=, sensitivity_methods=) replace the declared")
def _method_run_overrides() -> Any:
    return {
        "decision": analyze(
            table(UNITS), metrics=[REVENUE], reading={"run_options": {"decision_method": CUPED}}
        ),
        "sensitivity": analyze(
            table(UNITS),
            metrics=[REVENUE],
            reading={"run_options": {"sensitivity_methods": [CUPED]}},
        ),
        "replace_declared": analyze(
            table(UNITS),
            metrics=[ADJUSTED],
            reading={"run_options": {"decision_method": Method.unadjusted()}},
        ),
    }


@call("method.cuped_ratio_and_conversion", "scalar CUPED on a ratio and on a conversion")
def _method_cuped_ratio_and_conversion() -> Any:
    metrics = [
        MetricSpec(
            name="orders_per_session",
            type="ratio",
            numerator="orders",
            denominator="sessions",
            decision_method=CUPED,
        ),
        MetricSpec(name="converted", type="conversion", decision_method=CUPED),
    ]
    return {
        correction: analyze(table(UNITS), metrics=metrics, plan=multiplicity(correction))
        for correction in ("bh", "none")
    }


@call("method.cuped_multicovariate", "several-covariate CUPED per segment, under each correction")
def _method_cuped_multicovariate() -> Any:
    method = Method.cuped_multicovariate(covariates=["pre_revenue", "sessions"])
    metric = MetricSpec(name="revenue", type="mean", decision_method=method)
    return {
        correction: analyze(table(UNITS), metrics=[metric], plan=multiplicity(correction))
        for correction in ("bh", "bonferroni", "none")
    }


@call("method.cuped_multicovariate_margin", "several-covariate CUPED with a margin by segment")
def _method_cuped_multicovariate_margin() -> Any:
    method = Method.cuped_multicovariate(covariates=["pre_revenue", "sessions"])
    metric = MetricSpec(
        name="revenue", type="mean", decision_method=method, preferred_direction="increase"
    )
    return {
        "relative": analyze(
            table(UNITS),
            metrics=[metric],
            plan=AnalysisPlan(guardrails=(ExperimentMetric(metric="revenue", margin=0.05),)),
        ),
        "absolute": analyze(
            table(UNITS),
            metrics=[metric],
            plan=AnalysisPlan(guardrails=(ExperimentMetric(metric="revenue", margin_abs=1.0),)),
        ),
    }


@call("method.winsor_fixed_caps", "fixed winsor caps keep their estimator in each segment")
def _method_winsor_fixed_caps() -> Any:
    metric = MetricSpec(
        name="revenue",
        type="mean",
        winsorization=Winsorization(lower_value=12.0, upper_value=36.0),
    )
    return {
        correction: analyze(table(UNITS), metrics=[metric], plan=multiplicity(correction))
        for correction in ("bh", "bonferroni", "none")
    }


@call("method.winsor_percentile_caps", "estimated percentile caps in a breakout")
def _method_winsor_percentile_caps() -> Any:
    metric = MetricSpec(
        name="revenue", type="mean", winsorization=Winsorization(upper_percentile=0.95)
    )
    return {
        correction: analyze(table(UNITS), metrics=[metric], plan=multiplicity(correction))
        for correction in ("bh", "none")
    }


@call("method.conversion_inference", "conversion by segment: auto and finite_sample inference")
def _method_conversion_inference() -> Any:
    return {
        f"{inference}:{correction}": analyze(
            table(UNITS),
            metrics=[
                MetricSpec(
                    name="converted",
                    type="conversion",
                    decision_method=Method.unadjusted(conversion_inference=inference),
                )
            ],
            plan=multiplicity(correction),
            reading={"backend": None},
        )
        for inference in ("auto", "finite_sample")
        for correction in ("bh", "bonferroni", "none")
    } | {
        "unknown": attempt(lambda: Method.unadjusted(conversion_inference="asymptotic")),
    }


@call("method.quantile_metric", "a quantile metric in a breakout view")
def _method_quantile_metric() -> Any:
    metric = MetricSpec(name="revenue", type="quantile", quantile=0.5)
    return {
        correction: analyze(table(UNITS), metrics=[metric], plan=multiplicity(correction))
        for correction in ("bh", "none")
    }


@call(
    "method.prior", "an informative prior adds posterior fields; selection uses sampling evidence"
)
def _method_prior() -> Any:
    from increment.estimators import Normal, RelativeLiftPrior

    out = {}
    for name, prior in (
        ("normal", Normal(mu=0.0, sigma=0.05)),
        ("relative", RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.05))),
    ):
        out[f"{name}:declared"] = attempt(
            lambda prior=prior: analyze(
                table(UNITS),
                metrics=[
                    MetricSpec(name="revenue", type="mean", prior=prior),
                    MetricSpec(name="converted", type="conversion", prior=prior),
                ],
            )
        )
        out[f"{name}:run_option"] = attempt(
            lambda prior=prior: analyze(
                table(UNITS),
                metrics=[REVENUE],
                plan=multiplicity("none"),
                reading={"run_options": {"prior": prior}},
            )
        )
    return out


# --------------------------------------------------------------------------------------
# Thresholds and unavailable rows
# --------------------------------------------------------------------------------------

BOTH = [REVENUE, CONVERTED]


def by_correction(columns: Mapping[str, Sequence[Any]], **binding: Any) -> dict[str, Any]:
    """The same frame under each correction; an unavailable cell changes each differently."""
    binding.setdefault("metrics", BOTH)
    plan = dict(binding.pop("plan", {}))
    return {
        correction: analyze(table(columns), plan=multiplicity(correction, **plan), **binding)
        for correction in ("bh", "bonferroni", "none")
    }


@call(
    "threshold.low_reliability",
    "an arm of 49 units is flagged low_reliability, 50 is not; the row is otherwise unchanged",
)
def _threshold_low_reliability() -> Any:
    data = trim(UNITS, {("US", "control"): 49, ("GB", "treatment"): 50, ("DE", "treatment"): 49})
    return by_correction(data)


@call(
    "threshold.few_units",
    "an arm of 1 unit has no variance estimate (few_units, no_control_arm); 2 units estimate",
)
def _threshold_few_units() -> Any:
    data = trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 1, ("DE", "treatment"): 2})
    return by_correction(data)


@call("threshold.few_units_three_arms", "one-unit arms beside a live sibling arm, three arms")
def _threshold_few_units_three_arms() -> Any:
    data = trim(
        THREE_ARMS,
        {
            ("US", "variant_b"): 1,
            ("GB", "control"): 1,
            ("DE", "treatment"): 2,
            ("DE", "control"): 2,
        },
    )
    return by_correction(data, metrics=THREE)


@call("unavailable.missing_arms", "segments with no control units, and with no treatment units")
def _unavailable_missing_arms() -> Any:
    data = trim(UNITS, {("US", "control"): 0, ("GB", "treatment"): 0})
    return by_correction(data)


@call("unavailable.missing_arms_three_arms", "three arms: a segment lacking one treatment arm")
def _unavailable_missing_arms_three_arms() -> Any:
    data = trim(THREE_ARMS, {("US", "variant_b"): 0, ("GB", "control"): 0, ("DE", "treatment"): 0})
    return by_correction(data)


@call("unavailable.single_arm_everywhere", "every segment lacks an arm: an empty family")
def _unavailable_single_arm_everywhere() -> Any:
    data = trim(UNITS, {("US", "control"): 0, ("GB", "treatment"): 0, ("DE", "treatment"): 0})
    return by_correction(data)


def _shifted(columns: Mapping[str, Sequence[Any]], shifts: Mapping[tuple[Any, str], float]) -> Any:
    """Revenue moved by a constant in the named (country, arm) cells."""
    data = dict(columns)
    data["revenue"] = [
        round(value + shifts.get((country, arm), 0.0), 6)
        for value, country, arm in zip(
            columns["revenue"], columns["country"], columns["arm"], strict=True
        )
    ]
    return data


@call(
    "unavailable.nonpositive_mean",
    "a control or treatment mean at or below zero has no relative lift; the cell stays counted",
)
def _unavailable_nonpositive_mean() -> Any:
    data = _shifted(UNITS, {("US", "control"): -40.0, ("GB", "treatment"): -40.0})
    return by_correction(data, metrics=[REVENUE])


@call(
    "unavailable.nonpositive_mean_absolute_margin",
    "with an absolute margin the additive test still runs where a mean is not positive",
)
def _unavailable_nonpositive_mean_absolute_margin() -> Any:
    data = _shifted(UNITS, {("US", "control"): -40.0, ("GB", "treatment"): -40.0})
    return by_correction(
        data,
        metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
        plan={"guardrails": (ExperimentMetric(metric="revenue", margin_abs=2.0),)},
        reading={"text": True},
    )


@call("unavailable.zero_variance", "segments whose outcome is constant in one arm or in both")
def _unavailable_zero_variance() -> Any:
    data = dict(UNITS)
    cells = zip(UNITS["country"], UNITS["arm"], UNITS["revenue"], strict=True)
    data["revenue"] = [
        20.0 if country == "US" or (country == "GB" and arm == "control") else value
        for country, arm, value in cells
    ]
    return by_correction(data, metrics=[REVENUE], reading={"text": True})


@call(
    "unavailable.conversion_degenerate",
    "conversion segments with no conversions, all conversions, and none in control only",
)
def _unavailable_conversion_degenerate() -> Any:
    data = dict(UNITS)
    cells = zip(UNITS["country"], UNITS["arm"], UNITS["converted"], strict=True)
    data["converted"] = [
        0 if country == "US" else 1 if country == "GB" else 0 if arm == "control" else value
        for country, arm, value in cells
    ]
    return by_correction(data, metrics=[CONVERTED])


def _sparse_conversion(columns: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    """US dense; GB with a handful of events per arm; DE straddling the exact-route threshold."""
    data = {name: list(values) for name, values in columns.items()}
    seen: dict[tuple[Any, str], int] = {}
    for i, cell in enumerate(zip(columns["country"], columns["arm"], strict=True)):
        seen[cell] = seen.get(cell, 0) + 1
        if cell[0] == "GB":
            data["converted"][i] = int(seen[cell] <= (2 if cell[1] == "control" else 4))
        elif cell[0] == "DE":
            data["converted"][i] = int(seen[cell] <= (9 if cell[1] == "control" else 22))
    return data


@call(
    "unavailable.conversion_route_by_counts",
    "dense, sparse and threshold-straddling conversion segments: each routed by its own counts",
)
def _unavailable_conversion_route_by_counts() -> Any:
    return by_correction(_sparse_conversion(UNITS), metrics=[CONVERTED])


@call("unavailable.missing_values", "null outcome values under missing=error, zero and skip")
def _unavailable_missing_values() -> Any:
    data = dict(UNITS)
    count = len(UNITS["unit"])
    data["revenue"] = [None if i % 9 == 0 else UNITS["revenue"][i] for i in range(count)]
    data["converted"] = [None if i % 7 == 0 else UNITS["converted"][i] for i in range(count)]
    return {
        policy: analyze(
            table(data),
            metrics=[
                MetricSpec(name="revenue", type="mean", missing=policy),
                MetricSpec(name="converted", type="conversion", missing=policy),
            ],
        )
        for policy in ("error", "zero", "skip")
    }


@call(
    "unavailable.missing_skip_counts",
    "missing=skip: one observed unit is few_units; none observed stays a counted non-rejection",
)
def _unavailable_missing_skip_counts() -> Any:
    data = {name: list(values) for name, values in UNITS.items()}
    seen: dict[tuple[Any, str], int] = {}
    for i, cell in enumerate(zip(UNITS["country"], UNITS["arm"], strict=True)):
        seen[cell] = seen.get(cell, 0) + 1
        if cell == ("US", "treatment") and seen[cell] > 1:
            data["revenue"][i] = None
        if cell == ("GB", "treatment") or cell == ("DE", "control"):
            data["revenue"][i] = None
    return by_correction(data, metrics=[MetricSpec(name="revenue", type="mean", missing="skip")])


@call(
    "unavailable.family_incomplete",
    "a cell that is neither a design nor an outcome exclusion refuses the BH family whole",
)
def _unavailable_family_incomplete() -> Any:
    return by_correction(UNITS, metrics=[CONVERTED], plan={"alpha": 1e-12})


@call("unavailable.ratio_denominator", "ratio segments with a zero or sign-changing denominator")
def _unavailable_ratio_denominator() -> Any:
    data = dict(UNITS)
    cells = list(zip(UNITS["country"], UNITS["arm"], UNITS["sessions"], strict=True))
    data["sessions"] = [
        0 if country == "US" and arm == "control" else value for country, arm, value in cells
    ]
    data["net_sessions"] = [
        (value - 3) if country == "GB" else value for country, _arm, value in cells
    ]
    return {
        "zero_denominator": by_correction(data, metrics=[PER_SESSION]),
        "mean_near_zero_denominator": by_correction(
            data,
            metrics=[
                MetricSpec(
                    name="orders_per_net_session",
                    type="ratio",
                    numerator="orders",
                    denominator="net_sessions",
                )
            ],
        ),
    }


# --------------------------------------------------------------------------------------
# Designs: encouragement, observational, clusters
# --------------------------------------------------------------------------------------


def encouraged(**design: Any) -> Any:
    return Encouragement(
        control_group="control",
        uptake=increment.UptakeSpec(fact="took_up"),
        exclusion_restriction=increment.ExclusionRestriction(
            justification="the prompt affects outcomes only through uptake"
        ),
        **design,
    )


def encourage(columns: Mapping[str, Sequence[Any]], **binding: Any) -> Any:
    binding.setdefault("design", encouraged())
    binding.setdefault("metrics", BOTH)
    return analyze(table(columns), control=None, **binding)


@call("encouragement.default", "encouragement segments are uncorrected: itt, compliance and late")
def _encouragement_default() -> Any:
    return encourage(UNITS, reading={"result_frame": True})


@call("encouragement.ratio_metric", "a ratio metric in an encouragement breakout")
def _encouragement_ratio_metric() -> Any:
    return encourage(UNITS, metrics=[PER_SESSION])


@call("encouragement.corrections", "an explicit correction on an encouragement breakout")
def _encouragement_corrections() -> Any:
    return {
        correction: encourage(UNITS, plan=multiplicity(correction))
        for correction in ("bh", "bonferroni", "none")
    }


@call("encouragement.estimands_option", "run(estimands=...) is not an option of a breakout view")
def _encouragement_estimands_option() -> Any:
    return {
        "breakout_only": encourage(UNITS, reading={"run_options": {"estimands": ["itt"]}}),
        "with_overall": encourage(
            UNITS, reading={"run_options": {"estimands": ["itt"]}, "select": False}
        ),
    }


@call("encouragement.weak_first_stage", "a segment with a weak first stage withholds its late row")
def _encouragement_weak_first_stage() -> Any:
    data = dict(UNITS)
    cells = zip(UNITS["country"], UNITS["arm"], UNITS["took_up"], UNITS["exposed"], strict=True)
    data["took_up"] = [
        int(day % 5 == 0) if country == "US" else took for country, _arm, took, day in cells
    ]
    return {
        "default_gate": encourage(data),
        "gate_1": encourage(data, design=encouraged(min_first_stage_z=1.0)),
        "gate_20": encourage(data, design=encouraged(min_first_stage_z=20.0)),
    }


@call("encouragement.one_sided", "one-sided uptake: control uptake is refused, none is accepted")
def _encouragement_one_sided() -> Any:
    data = dict(UNITS)
    data["took_up"] = [
        0 if arm == "control" else took
        for arm, took in zip(UNITS["arm"], UNITS["took_up"], strict=True)
    ]
    return {
        "control_takes_up": encourage(UNITS, design=encouraged(one_sided=True)),
        "control_cannot": encourage(data, design=encouraged(one_sided=True)),
    }


@call(
    "encouragement.missing_arms",
    "a control-free segment is skipped with a warning; an empty arm keeps unavailable rows",
)
def _encouragement_missing_arms() -> Any:
    return {
        "no_control": encourage(trim(UNITS, {("US", "control"): 0})),
        "no_treatment": encourage(trim(UNITS, {("GB", "treatment"): 0})),
        "one_unit_arms": encourage(trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 1})),
        "all_outcomes_missing": encourage(
            {
                **UNITS,
                "revenue": [
                    None if (country, arm) in (("US", "control"), ("GB", "treatment")) else value
                    for country, arm, value in zip(
                        UNITS["country"], UNITS["arm"], UNITS["revenue"], strict=True
                    )
                ],
            },
            metrics=[MetricSpec(name="revenue", type="mean", missing="skip")],
        ),
    }


@call(
    "encouragement.conversion_zero_control",
    "conversion ITT by segment keeps an exact confidence set when control has no conversions",
)
def _encouragement_conversion_zero_control() -> Any:
    data = dict(UNITS)
    cells = zip(UNITS["country"], UNITS["arm"], UNITS["converted"], strict=True)
    data["converted"] = [
        0 if country == "US" and arm == "control" else value for country, arm, value in cells
    ]
    return encourage(data, metrics=[CONVERTED])


@call("encouragement.methods", "encouragement segments with CUPED, a sensitivity row and a prior")
def _encouragement_methods() -> Any:
    from increment.estimators import Normal

    return {
        "cuped_decision": encourage(UNITS, metrics=[ADJUSTED]),
        "cuped_sensitivity": encourage(
            UNITS, metrics=[MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))]
        ),
        "cuped_multicovariate": encourage(
            UNITS,
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    decision_method=Method.cuped_multicovariate(
                        covariates=["pre_revenue", "sessions"]
                    ),
                )
            ],
        ),
        "prior": encourage(
            UNITS,
            metrics=[MetricSpec(name="revenue", type="mean", prior=Normal(mu=0.0, sigma=0.1))],
        ),
        "margin": encourage(
            UNITS,
            metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
            plan=AnalysisPlan(guardrails=(ExperimentMetric(metric="revenue", margin=0.05),)),
        ),
        "one_sided_alternative": encourage(UNITS, plan=AnalysisPlan(alternative="greater")),
        "three_arms": encourage(THREE_ARMS, metrics=[REVENUE]),
    }


@call("design.observational", "an observational design has no breakout view")
def _design_observational() -> Any:
    design = increment.Observational(
        control_group="control", adjustment=increment.AdjustmentSet(covariates=("pre_revenue",))
    )
    return analyze(table(UNITS), control=None, design=design, metrics=[REVENUE])


@call("design.clustered", "a clustered summary has no breakout view")
def _design_clustered() -> Any:
    data = dict(UNITS)
    # Arms assigned by team, the cluster.
    data["arm"] = ["control" if int(team[1:]) % 2 else "treatment" for team in UNITS["team"]]
    return {
        grain: analyze(table(data), metrics=[REVENUE], cluster="team", intervention_grain=grain)
        for grain in ("cluster", "unit")
    }


# --------------------------------------------------------------------------------------
# The panel shape: one row per unit per day
# --------------------------------------------------------------------------------------

DAY0 = dt.date(2025, 6, 1)


def panel(columns: Mapping[str, Sequence[Any]], days: int = 3) -> dict[str, list[Any]]:
    """A dense unit-day panel whose per-unit totals are the summary columns.

    Each unit's outcome sits on its exposure day and the later days hold zero, so sums over
    days are exact. ``active`` marks a return on the unit's day ``exposed % days``.
    """
    names = [n for n in columns if n not in ("exposed",)]
    out: dict[str, list[Any]] = {name: [] for name in (*names, "day", "exposure", "active")}
    additive = ("revenue", "converted", "orders", "sessions")
    for i in range(len(columns["unit"])):
        start = DAY0 + dt.timedelta(days=columns["exposed"][i] % 4)
        for offset in range(days):
            for name in names:
                value = columns[name][i]
                out[name].append(
                    (value if offset == 0 else 0 * value) if name in additive else value
                )
            out["day"].append(start + dt.timedelta(days=offset))
            out["exposure"].append(start)
            out["active"].append(int(offset == columns["exposed"][i] % days))
    return out


def analyze_panel(columns: Mapping[str, Sequence[Any]], **binding: Any) -> Any:
    return analyze(
        table(columns),
        shape="panel",
        date="day",
        exposure_date="exposure",
        **binding,
    )


@call("panel.three_kinds", "the summary data as a unit-day panel: the same segment rows")
def _panel_three_kinds() -> Any:
    return analyze_panel(panel(UNITS), metrics=THREE)


@call("panel.corrections", "panel breakouts under each correction")
def _panel_corrections() -> Any:
    return {
        correction: analyze_panel(
            panel(UNITS), metrics=THREE, plan=multiplicity(correction), reading={"backend": None}
        )
        for correction in ("bh", "bonferroni", "none")
    }


@call("panel.windowed_metrics", "window_days on a mean, a conversion and a ratio by segment")
def _panel_windowed_metrics() -> Any:
    metrics = [
        MetricSpec(name="revenue", type="mean", window_days=2),
        MetricSpec(name="converted", type="conversion", window_days=1),
        MetricSpec(
            name="orders_per_session",
            type="ratio",
            numerator="orders",
            denominator="sessions",
            window_days=2,
        ),
    ]
    return {
        "complete": analyze_panel(
            panel(UNITS), metrics=metrics, observation_end=DAY0 + dt.timedelta(days=6)
        ),
        "censored_late_enrollees": analyze_panel(
            panel(UNITS), metrics=metrics, observation_end=DAY0 + dt.timedelta(days=3)
        ),
    }


@call("panel.retention", "bounded and unbounded retention by segment, mature cohorts only")
def _panel_retention() -> Any:
    from increment.estimators import Normal, RelativeLiftPrior

    bounded = MetricSpec(
        name="returned", value_column="active", type="retention", threshold_days=(1, 3)
    )
    unbounded = MetricSpec(
        name="ever_returned", value_column="active", type="retention", threshold_days=1
    )
    prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.2))
    data = panel(UNITS)
    return {
        "bounded": {
            correction: analyze_panel(
                data,
                metrics=[bounded],
                plan=multiplicity(correction),
                observation_end=DAY0 + dt.timedelta(days=5),
            )
            for correction in ("bh", "bonferroni", "none")
        },
        "bounded_immature_cohorts": analyze_panel(
            data, metrics=[bounded], observation_end=DAY0 + dt.timedelta(days=3)
        ),
        "unbounded": analyze_panel(
            data, metrics=[unbounded], observation_end=DAY0 + dt.timedelta(days=5)
        ),
        "bounded_with_relative_prior": analyze_panel(
            data,
            metrics=[bounded.model_copy(update={"prior": prior})],
            observation_end=DAY0 + dt.timedelta(days=5),
        ),
        "bounded_encouragement": analyze_panel(
            data,
            control=None,
            design=encouraged(),
            metrics=[bounded],
            observation_end=DAY0 + dt.timedelta(days=5),
        ),
    }


@call("panel.retention_on_summary", "a summary frame refuses retention and windows outright")
def _panel_retention_on_summary() -> Any:
    return {
        "retention": analyze(
            table(UNITS),
            metrics=[
                MetricSpec(
                    name="returned",
                    value_column="converted",
                    type="retention",
                    threshold_days=(1, 3),
                )
            ],
        ),
        "window_days": analyze(
            table(UNITS), metrics=[MetricSpec(name="revenue", type="mean", window_days=2)]
        ),
    }


@call("panel.methods", "panel segments with scalar and several-covariate CUPED and winsor caps")
def _panel_methods() -> Any:
    data = panel(UNITS)
    return {
        "cuped": analyze_panel(data, metrics=[ADJUSTED]),
        "cuped_multicovariate": analyze_panel(
            data,
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    decision_method=Method.cuped_multicovariate(covariates=["pre_revenue"]),
                )
            ],
        ),
        "winsor": analyze_panel(
            data,
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    winsorization=Winsorization(lower_value=12.0, upper_value=36.0),
                )
            ],
        ),
        "encouragement": analyze_panel(
            data, control=None, design=encouraged(), metrics=[REVENUE], uptake=None
        ),
    }


@call("panel.segment_changes_within_unit", "a panel whose segment value changes within a unit")
def _panel_segment_changes_within_unit() -> Any:
    data = panel(UNITS)
    data["country"] = [
        "FR" if day > exposure and i % 5 == 0 else country
        for i, (country, day, exposure) in enumerate(
            zip(data["country"], data["day"], data["exposure"], strict=True)
        )
    ]
    # The refusal's ``shown`` lists example units in an order that changes from run to run.
    return without(analyze_panel(data, metrics=[REVENUE]), "shown")


# --------------------------------------------------------------------------------------
# The warehouse path: definitions over an in-memory DuckDB database
# --------------------------------------------------------------------------------------

EXPOSED_AT = dt.datetime(2025, 6, 1, 9)


def event_rows(
    columns: Mapping[str, Sequence[Any]], *, pre_period: bool = False, trigger: bool = False
) -> list[dict[str, Any]]:
    """The unit table as an event log: one exposure and one event per outcome column."""
    rows = []
    names = list(columns)
    for i in range(len(columns["unit"])):
        unit = {name: columns[name][i] for name in names}
        base = {
            "user_id": unit["unit"],
            "country": unit["country"],
            "device": unit["device"],
            "group_id": None,
            "experiment_id": None,
            "value": None,
        }
        later = EXPOSED_AT + dt.timedelta(days=1)
        rows.append(
            {
                **base,
                "ts": EXPOSED_AT,
                "event": "exposure",
                "group_id": unit["arm"],
                "experiment_id": "segments",
            }
        )
        if unit["revenue"] is not None:
            rows.append({**base, "ts": later, "event": "purchase", "value": unit["revenue"]})
        if unit["converted"]:
            rows.append({**base, "ts": later, "event": "signup"})
        rows.append({**base, "ts": later, "event": "order", "value": unit["orders"]})
        rows.append({**base, "ts": later, "event": "session", "value": float(unit["sessions"])})
        if unit["took_up"]:
            rows.append({**base, "ts": EXPOSED_AT + dt.timedelta(hours=2), "event": "uptake"})
        if pre_period:
            rows.append(
                {
                    **base,
                    "ts": EXPOSED_AT - dt.timedelta(days=5),
                    "event": "purchase",
                    "value": unit["pre_revenue"],
                }
            )
        if trigger and unit["exposed"] % 3:
            rows.append({**base, "ts": EXPOSED_AT + dt.timedelta(hours=1), "event": "opened"})
    return rows


WAREHOUSE_METRICS: dict[str, dict[str, Any]] = {
    "revenue": {"type": "mean", "entity": "user_id", "fact": "purchase", "aggregation": "sum"},
    "converted": {"type": "conversion", "entity": "user_id", "fact": "signup"},
    "orders_per_session": {
        "type": "ratio",
        "entity": "user_id",
        "numerator": {"fact": "order", "aggregation": "sum"},
        "denominator": {"fact": "session", "aggregation": "sum"},
    },
}


def definitions(
    *,
    metrics: Mapping[str, Mapping[str, Any]] | Sequence[str] = (
        "revenue",
        "converted",
        "orders_per_session",
    ),
    breakouts: Sequence[Any] = ("country",),
    plan: Mapping[str, Any] | None = None,
    experiment: Mapping[str, Any] | None = None,
    properties: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Warehouse definitions of the unit table's metrics with the named breakout properties."""
    declared = (
        dict(metrics)
        if isinstance(metrics, Mapping)
        else {name: WAREHOUSE_METRICS[name] for name in metrics}
    )
    as_of = {"country": "static", "device": "static", **dict(properties or {})}
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM segment_events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase", "column": "value"},
                    {"name": "signup", "column": None},
                    {"name": "order", "column": "value"},
                    {"name": "session", "column": "value"},
                    {"name": "uptake", "column": None},
                    {"name": "opened", "column": None},
                ],
                "properties": [
                    {"name": name, "column": name, "dtype": "string", "as_of": when}
                    for name, when in as_of.items()
                ],
            }
        ],
        "exposures": [
            {"name": "enrolled", "fact": "exposure"},
            {"name": "opened_app", "fact": "opened"},
        ],
        "metrics": [{"name": name, **spec} for name, spec in declared.items()],
        "experiments": [
            {
                "name": "segments",
                "exposure": "enrolled",
                "unit": "user_id",
                "start": "2025-06-01",
                "end": "2025-06-01",
                "observation_end": "2025-06-10",
                "control_group": "control",
                "plan": dict(plan) if plan is not None else {"secondaries": list(declared)},
                "breakouts": [
                    item if isinstance(item, Mapping) else {"property": item, "source": "events"}
                    for item in breakouts
                ],
                **dict(experiment or {}),
            }
        ],
    }


def snapshot_evidence() -> Any:
    """An upstream cutoff after every event, with the one feed certified complete through it."""
    from increment.artifacts import SourceSnapshotEvidence

    cutoff = dt.datetime(2025, 7, 1, tzinfo=dt.UTC)
    return SourceSnapshotEvidence(cutoff, {"events": cutoff})


@contextlib.contextmanager
def warehouse(
    columns: Mapping[str, Sequence[Any]],
    declared: Mapping[str, Any] | None = None,
    *,
    pre_period: bool = False,
    trigger: bool = False,
    **binding: Any,
) -> Iterator[tuple[Any, Any, Any]]:
    """``(experiment, reader, connection)`` bound by ``from_definitions`` on in-memory DuckDB."""
    import ibis

    if trigger:
        binding.setdefault("source_snapshot_evidence", snapshot_evidence())
    con = ibis.duckdb.connect()
    # One thread: a parallel sum adds floats in an order that changes from run to run.
    con.raw_sql("SET threads = 1")
    con.create_table(
        "segment_events",
        pa.Table.from_pylist(event_rows(columns, pre_period=pre_period, trigger=trigger)),
    )
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "definitions.yaml").write_text(
            json.dumps(definitions() if declared is None else declared), encoding="utf-8"
        )
        try:
            experiment, reader = increment.from_definitions(
                directory, con, experiment_name="segments", **binding
            )
            yield experiment, reader, con
        finally:
            con.disconnect()


_TEMPORARY = re.compile(r"(/private)?" + re.escape(tempfile.gettempdir()) + r"/tmp\w+")


def refused(error: BaseException) -> dict[str, Any]:
    """A binding refusal, with this script's own temporary directory removed from its context."""

    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            return _TEMPORARY.sub("<definitions>", value)
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    return {"$raised": scrub(raised(error))}


def read_warehouse(
    columns: Mapping[str, Sequence[Any]],
    declared: Mapping[str, Any] | None = None,
    view: Any = ALL_SEGMENTS,
    *,
    reading: Mapping[str, Any] | None = None,
    **options: Any,
) -> Any:
    try:
        with warehouse(columns, declared, **options) as (experiment, reader, _con):
            return read(experiment, reader, view, **dict(reading or {}))
    except Exception as error:
        return {"bind": refused(error)}


@contextlib.contextmanager
def artifact(
    columns: Mapping[str, Sequence[Any]],
    declared: Mapping[str, Any] | None = None,
    *,
    extensions: Sequence[str] = ("breakout_dimension",),
    **options: Any,
) -> Iterator[tuple[Any, Any, Any]]:
    """The definitions published as a unit-day artifact and reopened from it."""
    from increment.artifacts import (
        WarehouseArtifactStore,
        artifact_context,
        publish_unit_day_artifact,
        unit_day_artifact_extension_catalog,
    )

    with warehouse(columns, declared, **options) as (experiment, reader, con):
        con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        with reader:
            context = artifact_context(experiment, reader)
            requests = [
                entry.request
                for entry in unit_day_artifact_extension_catalog(context)
                if entry.request.kind in extensions
            ]
            reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
        adopted, adopted_reader = increment.from_unit_day_artifact(
            store, reference, expected_context=context
        )
        yield adopted, adopted_reader, con


# Identities that follow a publication's random artifact and generation identifiers.
PUBLICATION = ("source_snapshot_id", "family_id", "identity_hash", "effective_modes")


def read_artifact(
    columns: Mapping[str, Sequence[Any]],
    declared: Mapping[str, Any] | None = None,
    view: Any = ALL_SEGMENTS,
    *,
    reading: Mapping[str, Any] | None = None,
    **options: Any,
) -> Any:
    try:
        with artifact(columns, declared, **options) as (experiment, reader, _con):
            return without(read(experiment, reader, view, **dict(reading or {})), *PUBLICATION)
    except Exception as error:
        return {"bind": refused(error)}


SECONDARIES = AnalysisPlan(secondaries=("revenue", "converted", "orders_per_session"))


@call("path.summary", "one data set, unit-summary path: three metric kinds by country")
def _path_summary() -> Any:
    return analyze(table(UNITS), metrics=THREE, plan=SECONDARIES)


@call("path.panel", "the same data through the unit-panel path")
def _path_panel() -> Any:
    return analyze_panel(panel(UNITS), metrics=THREE, plan=SECONDARIES)


@call("path.definitions", "the same data through warehouse definitions on in-memory DuckDB")
def _path_definitions() -> Any:
    return read_warehouse(UNITS, reading={"result_frame": True})


@call("path.unit_day_artifact", "the same data published as a unit-day artifact and reopened")
def _path_unit_day_artifact() -> Any:
    return read_artifact(UNITS)


@call(
    "path.unit_day_artifact_without_extension",
    "an artifact published without the breakout-dimension extension has no breakout view",
)
def _path_unit_day_artifact_without_extension() -> Any:
    return read_artifact(UNITS, extensions=())


def exported_moments(columns: Mapping[str, Sequence[Any]], **binding: Any) -> list[dict[str, Any]]:
    """The portable moments a summary experiment exports, as rows."""
    import pyarrow.parquet as pq

    from increment.workflows import export_moments

    options = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "control": "control",
        "metrics": THREE,
        "breakouts": ["country"],
        **binding,
    }
    experiment, reader = from_frame(table(columns), **options)
    with reader, tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


@call("path.moments", "portable moments carry no segment column: a breakout view is refused")
def _path_moments() -> Any:
    rows = exported_moments(UNITS)
    out: dict[str, Any] = {"exported_rows": len(rows), "exported_columns": sorted(rows[0])}
    for name, view in (("all", ALL_SEGMENTS), ("country", View.breakout(segment("country")))):
        experiment, reader = increment.from_moments(rows, metrics=THREE, control="control")
        out[name] = read(experiment, reader, view)
    experiment, reader = increment.from_moments(rows, metrics=THREE, control="control")
    out["overall"] = attempt(
        lambda: run(experiment, reader).readout(View.overall()).to_frame(backend="polars")
    )
    return out


def switchback_binding(**changes: Any) -> tuple[pl.DataFrame, dict[str, Any]]:
    """A small switchback frame with a segment column, and its ``from_switchback_frame`` options."""
    from increment.estimators import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )
    rows = [
        {
            "unit": f"s{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": ("control", "treatment")[(period + unit + cycle // 2) % 2],
            "country": ("US", "GB")[unit % 2],
            "sales": 10.0 + unit + 0.5 * cycle + 2.0 * ((period + unit + cycle // 2) % 2),
        }
        for unit in range(6)
        for cycle in range(6)
        for period in range(2)
    ]
    options = {
        "unit": "unit",
        "cycle": "cycle",
        "period": "period",
        "step": "step",
        "group": "group",
        "metrics": [MetricSpec(name="sales")],
        "identification": Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        "assignment": assignment,
        **changes,
    }
    return pl.DataFrame(rows), options


@call("path.switchback", "a switchback frame has no breakout view")
def _path_switchback() -> Any:
    frame, options = switchback_binding()
    out: dict[str, Any] = {
        "breakouts_keyword": attempt(
            lambda: increment.from_switchback_frame(frame, breakouts=["country"], **options)
        )
    }
    for name, view in (("all", ALL_SEGMENTS), ("country", View.breakout(segment("country")))):
        experiment, reader = increment.from_switchback_frame(frame, **options)
        out[name] = read(experiment, reader, view)
    return out


@call(
    "path.capability_cells",
    "capability-table cells of the other paths: priors, sparse conversions, encouragement, "
    "retention, registered segments on a switchback",
)
def _path_capability_cells() -> Any:
    from increment.estimators import Normal, RelativeLiftPrior

    relative = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1))
    prior = {"type": "relative_lift", "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1}}
    sparse = _sparse_conversion(UNITS)
    cells = zip(UNITS["country"], UNITS["arm"], UNITS["converted"], strict=True)
    zero_control = {
        **UNITS,
        "converted": [0 if c == "US" and a == "control" else v for c, a, v in cells],
    }
    retention = {
        "returned": {
            "type": "retention",
            "entity": "user_id",
            "fact": "signup",
            "threshold_days": [1, 3],
        }
    }
    encouragement = {
        "design": {
            "mechanism": "encouragement",
            "uptake": {"fact": "uptake"},
            "exclusion_restriction": {
                "justification": "the prompt affects outcomes only through uptake"
            },
        }
    }
    with_prior = definitions(
        metrics=("revenue",), plan={"secondaries": [{"metric": "revenue", "prior": prior}]}
    )
    retained = definitions(
        metrics=retention, plan={"secondaries": [{"metric": "returned", "prior": prior}]}
    )
    encouraged_conversion = definitions(metrics=("converted",), experiment=encouragement)
    quiet = {"reading": {"backend": None}}
    frame, options = switchback_binding(
        plan=AnalysisPlan(
            primary="sales",
            inference=InferenceSpec(kind="always_valid", segments={"country": ("US", "GB")}),
        )
    )
    return {
        "panel:relative_prior": analyze_panel(
            panel(UNITS), metrics=[MetricSpec(name="revenue", type="mean", prior=relative)], **quiet
        ),
        "panel:sparse_conversion": analyze_panel(panel(sparse), metrics=[CONVERTED], **quiet),
        "panel:encouragement_zero_control": analyze_panel(
            panel(zero_control), control=None, design=encouraged(), metrics=[CONVERTED], **quiet
        ),
        "definitions:sparse_conversion": read_warehouse(
            sparse, definitions(metrics=("converted",)), **quiet
        ),
        "definitions:encouragement_zero_control": read_warehouse(
            zero_control, encouraged_conversion, **quiet
        ),
        "definitions:retention_relative_prior": read_warehouse(UNITS, retained, **quiet),
        "artifact:relative_prior": read_artifact(UNITS, with_prior, **quiet),
        "artifact:sparse_conversion": read_artifact(
            sparse, definitions(metrics=("converted",)), **quiet
        ),
        "artifact:encouragement_zero_control": read_artifact(
            zero_control,
            encouraged_conversion,
            extensions=("breakout_dimension", "encouragement_uptake"),
            **quiet,
        ),
        "artifact:retention_relative_prior": read_artifact(UNITS, retained, **quiet),
        "switchback:registered_segments": attempt(
            lambda: increment.from_switchback_frame(frame, **options)
        ),
    }


# --------------------------------------------------------------------------------------
# The warehouse path: options, properties, triggers and summaries
# --------------------------------------------------------------------------------------


@call("warehouse.corrections", "view_multiplicity in warehouse definitions, each correction")
def _warehouse_corrections() -> Any:
    return {
        correction: read_warehouse(
            UNITS,
            definitions(
                plan={
                    "secondaries": ["revenue", "converted", "orders_per_session"],
                    "view_multiplicity": {"correction": correction},
                }
            ),
            reading={"backend": None},
        )
        for correction in ("bh", "bonferroni", "none")
    }


@call("warehouse.two_properties", "two declared breakouts, all and one selected by source")
def _warehouse_two_properties() -> Any:
    declared = definitions(breakouts=("country", "device"))
    return {
        "all": read_warehouse(UNITS, declared),
        "country_by_source": read_warehouse(
            UNITS, declared, View.breakout(segment("country", source="events"))
        ),
        "device_any_source": read_warehouse(UNITS, declared, View.breakout(segment("device"))),
        "unknown_source": read_warehouse(
            UNITS, declared, View.breakout(segment("country", source="elsewhere"))
        ),
        "unknown_property": read_warehouse(UNITS, declared, View.breakout(segment("plan"))),
        "duplicate_selection": read_warehouse(
            UNITS,
            declared,
            View.breakout(
                (BreakoutIdentity("country", "events"), BreakoutIdentity("country", None))
            ),
        ),
    }


@call("warehouse.no_breakouts_declared", "an experiment without breakouts returns no segment rows")
def _warehouse_no_breakouts_declared() -> Any:
    declared = definitions(breakouts=())
    return {
        "all": read_warehouse(UNITS, declared, reading={"result_frame": True}),
        "named": read_warehouse(UNITS, declared, View.breakout(segment("country"))),
    }


@call("warehouse.event_time_property", "an event-time property cannot be a breakout")
def _warehouse_event_time_property() -> Any:
    return {
        "event_time": read_warehouse(UNITS, definitions(properties={"country": "event_time"})),
        "pre_exposure": read_warehouse(UNITS, definitions(properties={"country": "pre_exposure"})),
    }


@call("warehouse.null_segment", "units without a property value form the __null__ segment")
def _warehouse_null_segment() -> Any:
    data = dict(UNITS)
    data["country"] = [None if i % 4 == 0 else c for i, c in enumerate(UNITS["country"])]
    return {
        "definitions": read_warehouse(data),
        "summary": analyze(table(data), metrics=THREE, plan=SECONDARIES),
    }


@call("warehouse.methods", "warehouse segments with pre-period CUPED and a relative prior")
def _warehouse_methods() -> Any:
    cuped = {"name": "cuped", "variance_reduction": "cuped"}
    prior = {"type": "relative_lift", "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1}}
    out = {}
    for name, entry in (
        ("cuped", {"metric": "revenue", "decision_method": cuped}),
        ("cuped_sensitivity", {"metric": "revenue", "sensitivity_methods": [cuped]}),
        ("relative_prior", {"metric": "revenue", "prior": prior}),
    ):
        out[name] = read_warehouse(
            UNITS,
            definitions(
                metrics=("revenue",),
                plan={"secondaries": [entry]},
                experiment={"n_pre_periods": 14},
            ),
            pre_period=True,
        )
    return out


@call(
    "warehouse.exploratory_metrics",
    "run(exploratory_metrics=...) on definitions adds rows outside the plan, each correction",
)
def _warehouse_exploratory_metrics() -> Any:
    out = {}
    for correction in ("bh", "bonferroni", "none"):
        declared = definitions(
            plan={"primary": "revenue", "view_multiplicity": {"correction": correction}}
        )
        out[correction] = read_warehouse(
            UNITS, declared, reading={"run_options": {"exploratory_metrics": ["converted"]}}
        )
    declared = definitions(plan={"primary": "revenue"})
    out["only_exploratory"] = read_warehouse(
        UNITS,
        declared,
        reading={"run_options": {"exploratory_metrics": ["converted"], "metrics": []}},
    )
    out["unknown"] = read_warehouse(
        UNITS, declared, reading={"run_options": {"exploratory_metrics": ["absent"]}}
    )
    out["already_in_plan"] = read_warehouse(
        UNITS, declared, reading={"run_options": {"exploratory_metrics": ["revenue"]}}
    )
    return out


def _both_populations(experiment: Any, reader: Any) -> dict[str, Any]:
    assigned = View.breakout((), population="assigned")
    triggered = View.breakout((), population="triggered")
    declared = experiment.with_views(assigned, triggered)
    with reader:
        result = run(declared, reader)
        return {
            "assigned": describe(result.readout(assigned)),
            "triggered": describe(result.readout(triggered)),
            "decisions": attempt(lambda: result.decisions),
        }


@call("triggered.definitions", "a declared trigger: assigned and triggered segment populations")
def _triggered_definitions() -> Any:
    declared = definitions(experiment={"trigger": "opened_app"})
    out: dict[str, Any] = {}
    for name, view in (
        ("assigned", View.breakout((), population="assigned")),
        ("triggered", View.breakout((), population="triggered")),
    ):
        out[name] = read_warehouse(UNITS, declared, view, trigger=True)
    out["population_option_mismatch"] = read_warehouse(
        UNITS,
        declared,
        View.breakout((), population="assigned"),
        trigger=True,
        reading={"run_options": {"population": "triggered"}},
    )
    out["without_snapshot_evidence"] = read_warehouse(
        UNITS,
        declared,
        View.breakout((), population="triggered"),
        trigger=True,
        source_snapshot_evidence=None,
    )
    with warehouse(UNITS, declared, trigger=True) as (experiment, reader, _con):
        out["both_in_one_run"] = attempt(lambda: _both_populations(experiment, reader))
    return out


@call("triggered.without_trigger", "a triggered breakout of an experiment that declares no trigger")
def _triggered_without_trigger() -> Any:
    triggered = View.breakout((), population="triggered")
    return {
        "definitions": read_warehouse(UNITS, None, triggered),
        "summary": analyze(table(UNITS), metrics=[REVENUE], view=triggered),
        "panel": analyze_panel(panel(UNITS), metrics=[REVENUE], view=triggered),
    }


@call(
    "triggered.unit_day_artifact",
    "triggered segments from an artifact, with and without trigger evidence",
)
def _triggered_unit_day_artifact() -> Any:
    declared = definitions(experiment={"trigger": "opened_app"})
    triggered = View.breakout((), population="triggered")
    return {
        "with_trigger_extensions": read_artifact(
            UNITS,
            declared,
            triggered,
            trigger=True,
            extensions=(
                "breakout_dimension",
                "trigger_population",
                "trigger_measure_stats",
                "assignment_counts",
            ),
        ),
        "breakout_extension_only": read_artifact(UNITS, declared, triggered, trigger=True),
        "assigned": read_artifact(
            UNITS, declared, View.breakout((), population="assigned"), trigger=True
        ),
    }


def _summaries(experiment: Any, reader: Any, **options: Any) -> Any:
    from increment.workflows import breakout_summaries, factor_summaries

    with reader:
        return {
            "breakout_summaries": attempt(
                lambda: breakout_summaries(experiment, reader, **options)
            ),
            "factor_summaries": attempt(lambda: factor_summaries(experiment, reader)),
        }


@call("summaries.definitions", "breakout_summaries and factor_summaries on warehouse definitions")
def _summaries_definitions() -> Any:
    declared = definitions(
        breakouts=("country", "device"),
        experiment={"factors": [{"property": "device", "source": "events"}]},
    )
    out: dict[str, Any] = {}
    for name, options in (
        ("all", {}),
        ("one_metric", {"metrics": ["converted"]}),
        ("unknown_metric", {"metrics": ["absent"]}),
        ("empty_metrics", {"metrics": []}),
    ):
        with warehouse(UNITS, declared) as (experiment, reader, _con):
            out[name] = _summaries(experiment, reader, **options)
    with warehouse(UNITS, definitions(breakouts=())) as (experiment, reader, _con):
        out["nothing_declared"] = _summaries(experiment, reader)
    return out


@call("summaries.triggered", "breakout and factor summaries carry both populations under a trigger")
def _summaries_triggered() -> Any:
    declared = definitions(
        experiment={
            "trigger": "opened_app",
            "factors": [{"property": "device", "source": "events"}],
        }
    )
    with warehouse(UNITS, declared, trigger=True) as (experiment, reader, _con):
        return _summaries(experiment, reader)


@call("summaries.unit_day_artifact", "breakout and factor summaries from a unit-day artifact")
def _summaries_unit_day_artifact() -> Any:
    declared = definitions(experiment={"factors": [{"property": "device", "source": "events"}]})
    out: dict[str, Any] = {}
    for name, extensions in (
        ("with_extensions", ("breakout_dimension", "factor_dimension")),
        ("without_extensions", ()),
    ):
        try:
            with artifact(UNITS, declared, extensions=extensions) as (experiment, reader, _con):
                out[name] = _summaries(experiment, reader)
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    return out


@call("summaries.other_paths", "breakout_summaries and factor_summaries need a warehouse source")
def _summaries_other_paths() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = from_frame(
        table(UNITS),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=THREE,
        breakouts=["country"],
    )
    out["summary"] = _summaries(experiment, reader)
    experiment, reader = from_frame(
        table(panel(UNITS)),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposure",
        control="control",
        metrics=THREE,
        breakouts=["country"],
    )
    out["panel"] = _summaries(experiment, reader)
    experiment, reader = increment.from_moments(
        exported_moments(UNITS), metrics=THREE, control="control"
    )
    out["moments"] = _summaries(experiment, reader)
    return out


@call(
    "summaries.quantile_and_retention", "summaries refuse quantile metrics and unbounded retention"
)
def _summaries_quantile_and_retention() -> Any:
    out: dict[str, Any] = {}
    for name, metric in (
        (
            "quantile",
            {"type": "quantile", "entity": "user_id", "fact": "purchase", "quantile": 0.5},
        ),
        (
            "unbounded_retention",
            {"type": "retention", "entity": "user_id", "fact": "signup", "threshold_days": 1},
        ),
        (
            "bounded_retention",
            {"type": "retention", "entity": "user_id", "fact": "signup", "threshold_days": [1, 3]},
        ),
    ):
        declared = definitions(
            metrics={name: metric},
            experiment={"factors": [{"property": "device", "source": "events"}]},
        )
        try:
            with warehouse(UNITS, declared) as (experiment, reader, _con):
                out[name] = _summaries(experiment, reader)
        except Exception as error:
            out[name] = {"$raised": raised(error)}
        out[f"{name}:view"] = read_warehouse(UNITS, declared, reading={"backend": None})
    return out


# --------------------------------------------------------------------------------------
# State between calls: registered sequential segments, look by look
# --------------------------------------------------------------------------------------

LEVELS = ("US", "GB", "DE", "FR")
ARRIVALS_LIFT = {"US": 0.6, "GB": 0.0, "DE": -0.04}


def arrivals(n: int = 800, seed: int = 3) -> dict[str, list[Any]]:
    """Units in the order they are revealed: by exposure day, then by unit."""
    data = units(n, seed=seed, lift=ARRIVALS_LIFT)
    order = sorted(range(n), key=lambda i: (data["exposed"][i], data["unit"][i]))
    return keep(data, order)


def sequential_binding(
    columns: Mapping[str, Sequence[Any]],
    kind: str,
    metrics: Sequence[Any],
    *,
    segments: Mapping[str, Sequence[str]] | None = None,
    inference: Mapping[str, Any] | None = None,
    plan: Mapping[str, Any] | None = None,
    **binding: Any,
) -> tuple[Any, Any]:
    spec = InferenceSpec(
        kind=kind,
        segments={"country": LEVELS} if segments is None else dict(segments),
        **dict(inference or {}),
    )
    options = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "metrics": list(metrics),
        "exposure_date": "exposed",
        "design": Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        "plan": AnalysisPlan(inference=spec, **dict(plan or {"primary": metrics[0].name})),
        **binding,
    }
    return from_frame(table(columns), **options)


def carried(snapshot: Any) -> dict[str, Any]:
    """What one look hands to the next: the retained prefix and its per-cell state."""
    return {
        "records": len(snapshot.records),
        "ancestors": len(snapshot.ancestors),
        "prefix_id": snapshot.prefix_id,
        "parent_id": snapshot.parent_id,
        "registration_id": snapshot.registration_id,
        "reveal_cursor": snapshot.reveal_cursor,
        "assignment_counts": snapshot.assignment_counts,
        "frozen": len(snapshot.frozen),
        "states": snapshot.states,
    }


def looks(
    data: Mapping[str, Sequence[Any]],
    sizes: Sequence[int],
    kind: str,
    metrics: Sequence[Any],
    *,
    freeze_at: Mapping[int, Sequence[str]] | None = None,
    **options: Any,
) -> tuple[dict[str, Any], list[Any]]:
    """Capture each growing prefix on the previous look's snapshot and read the breakout."""
    from increment.workflows import capture_sequential

    out: dict[str, Any] = {}
    snapshots: list[Any] = []
    previous = None
    for size in sizes:
        step: dict[str, Any] = {}
        out[f"look_{size}"] = step
        try:
            experiment, reader = sequential_binding(
                keep(data, range(size)), kind, metrics, **options
            )
        except Exception as error:
            step["bind"] = {"$raised": raised(error)}
            break
        with reader:
            try:
                snapshot = capture_sequential(
                    experiment,
                    reader,
                    finalized=True,
                    previous=previous,
                    freeze=tuple((freeze_at or {}).get(size, ())),
                )
            except Exception as error:
                step["capture"] = {"$raised": raised(error)}
                break
            step["carried"] = attempt(lambda snapshot=snapshot: carried(snapshot))
            step.update(read(experiment, reader, ALL_SEGMENTS, backend="polars"))
        snapshots.append(snapshot)
        previous = snapshot
    return out, snapshots


SIZES = (200, 400, 600, 800)


@call(
    "state.exact_conversion_four_looks",
    "registered exact conversion segments over four looks: e-BH, a discovery, then one more look",
)
def _state_exact_conversion_four_looks() -> Any:
    return looks(arrivals(), SIZES, "always_valid", [CONVERTED])[0]


@call(
    "state.asymptotic_mean_four_looks",
    "registered asymptotic mean segments over four looks: fixed-roster Bonferroni",
)
def _state_asymptotic_mean_four_looks() -> Any:
    return looks(
        arrivals(),
        SIZES,
        "asymptotic_mean",
        [REVENUE],
        inference={"expected_decision_sample_size": 800},
    )[0]


@call("state.corrections", "registered segments under an explicit view correction and q")
def _state_corrections() -> Any:
    data = arrivals()
    out: dict[str, Any] = {}
    for kind, metrics, extra in (
        ("always_valid", [CONVERTED], {}),
        ("asymptotic_mean", [REVENUE], {"expected_decision_sample_size": 800}),
    ):
        for name, spec in (
            ("bh", MultiplicitySpec(correction="bh")),
            ("bh_q_0.3", MultiplicitySpec(correction="bh", q=0.3)),
            ("bonferroni", MultiplicitySpec(correction="bonferroni")),
            ("none", MultiplicitySpec(correction="none")),
        ):
            out[f"{kind}:{name}"] = looks(
                data,
                (400,),
                kind,
                metrics,
                inference=extra,
                plan={"primary": metrics[0].name, "view_multiplicity": spec},
            )[0]
    return out


@call("state.two_metrics_three_arms", "registered segments of two conversions and three arms")
def _state_two_metrics_three_arms() -> Any:
    data = units(360, seed=13, arms=("control", "treatment", "variant_b"), lift=ARRIVALS_LIFT)
    data = keep(data, sorted(range(360), key=lambda i: (data["exposed"][i], data["unit"][i])))
    data["bought"] = [int(value > 24.0) for value in data["revenue"]]
    metrics = [CONVERTED, MetricSpec(name="bought", type="conversion")]
    return looks(
        data,
        (180, 360),
        "always_valid",
        metrics,
        design=Randomized(
            control_group="control",
            allocation={"control": 1 / 3, "treatment": 1 / 3, "variant_b": 1 / 3},
        ),
        plan={"primary": "converted", "secondaries": ("bought",)},
    )[0]


@call("state.freeze", "a metric frozen at one look keeps that look's segment evidence afterwards")
def _state_freeze() -> Any:
    return looks(
        arrivals(), SIZES[:3], "always_valid", [CONVERTED], freeze_at={400: ("converted",)}
    )[0]


@call("state.labels", "registered Boolean and missing segment labels, on each dataframe library")
def _state_labels() -> Any:
    from increment.workflows import capture_sequential

    data = arrivals(400)
    count = len(data["unit"])
    data["flag"] = [None if i % 5 == 0 else i % 2 == 0 for i in range(count)]
    out: dict[str, Any] = {}
    for kind, metrics, extra in (
        ("always_valid", [CONVERTED], {}),
        ("asymptotic_mean", [REVENUE], {"expected_decision_sample_size": 400}),
    ):
        for backend in ("polars", "pandas", "pyarrow"):
            plan = AnalysisPlan(
                primary=metrics[0].name,
                inference=InferenceSpec(
                    kind=kind, segments={"flag": ("true", "false", "__null__")}, **extra
                ),
            )
            try:
                experiment, reader = from_frame(
                    table(data, backend),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    metrics=metrics,
                    exposure_date="exposed",
                    design=Randomized(
                        control_group="control", allocation={"control": 0.5, "treatment": 0.5}
                    ),
                    plan=plan,
                )
                with reader:
                    capture_sequential(experiment, reader, finalized=True)
                    out[f"{kind}:{backend}"] = read(experiment, reader, backend=None)
            except Exception as error:
                out[f"{kind}:{backend}"] = {"$raised": raised(error)}
    out["boolean_without_canonical_level"] = attempt(
        lambda: sequential_binding(
            data, "always_valid", [CONVERTED], segments={"flag": ("True", "False")}
        )
    )
    return out


@call("state.panel", "registered segments on the unit-panel path, look by look")
def _state_panel() -> Any:
    from increment.workflows import capture_sequential

    rows = panel(arrivals(400))
    out: dict[str, Any] = {}
    previous = None
    windowed = MetricSpec(name="converted", type="conversion", window_days=2)
    # One panel, read as of three horizons: each look reveals the cohorts whose window is over.
    for as_of in (2, 3, 6):
        plan = AnalysisPlan(
            primary="converted",
            inference=InferenceSpec(kind="always_valid", segments={"country": LEVELS}),
        )
        step: dict[str, Any] = {}
        out[f"as_of_day_{as_of}"] = step
        try:
            experiment, reader = from_frame(
                table(rows),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="exposure",
                metrics=[windowed],
                design=Randomized(
                    control_group="control", allocation={"control": 0.5, "treatment": 0.5}
                ),
                plan=plan,
            )
            with reader:
                snapshot = capture_sequential(
                    experiment,
                    reader,
                    finalized=True,
                    previous=previous,
                    as_of=DAY0 + dt.timedelta(days=as_of),
                )
                step["carried"] = attempt(lambda snapshot=snapshot: carried(snapshot))
                step.update(read(experiment, reader, backend=None))
            previous = snapshot
        except Exception as error:
            step["$raised"] = raised(error)
            break
    return out


@call(
    "state.refused_sequences",
    "sequences that must be refused: changed data, wrong order, an edited or foreign snapshot",
)
def _state_refused_sequences() -> Any:
    from increment.workflows import capture_sequential

    data = arrivals()
    _, (first, second) = looks(data, (200, 400), "always_valid", [CONVERTED])

    def capture(columns: Mapping[str, Sequence[Any]], previous: Any, **options: Any) -> Any:
        experiment, reader = sequential_binding(columns, "always_valid", [CONVERTED], **options)
        with reader:
            snapshot = capture_sequential(experiment, reader, finalized=True, previous=previous)
            return {"carried": carried(snapshot), **read(experiment, reader, backend=None)}

    changed_outcome = keep(data, range(600))
    changed_outcome["converted"][5] = 1 - changed_outcome["converted"][5]
    changed_arm = keep(data, range(600))
    changed_arm["arm"][7] = "treatment" if changed_arm["arm"][7] == "control" else "control"
    changed_segment = keep(data, range(600))
    changed_segment["country"][9] = "GB" if changed_segment["country"][9] != "GB" else "US"
    dropped_unit = keep(data, [i for i in range(600) if i != 11])
    reordered = keep(data, [*range(100, 200), *range(100), *range(200, 600)])
    earlier_arrival = keep(data, range(600))
    earlier_arrival["exposed"][599] = 0
    other = arrivals(seed=4)
    _, (foreign,) = looks(other, (200,), "always_valid", [CONVERTED])
    edited = second.model_copy(update={"prefix_id": first.prefix_id})
    return {
        "changed_outcome": attempt(lambda: capture(changed_outcome, second)),
        "changed_arm": attempt(lambda: capture(changed_arm, second)),
        "changed_segment": attempt(lambda: capture(changed_segment, second)),
        "dropped_unit": attempt(lambda: capture(dropped_unit, second)),
        "reordered_rows_same_units": attempt(lambda: capture(reordered, second)),
        "new_unit_revealed_before_prefix": attempt(lambda: capture(earlier_arrival, second)),
        "shorter_than_previous": attempt(lambda: capture(keep(data, range(200)), second)),
        "skipped_look": attempt(lambda: capture(keep(data, range(600)), first)),
        "same_look_again": attempt(lambda: capture(keep(data, range(400)), second)),
        "foreign_snapshot": attempt(lambda: capture(keep(data, range(600)), foreign)),
        "edited_snapshot": attempt(lambda: capture(keep(data, range(600)), edited)),
        "changed_levels": attempt(
            lambda: capture(keep(data, range(600)), second, segments={"country": ("US", "GB")})
        ),
        "omitted_previous_after_capture": attempt(lambda: capture(keep(data, range(600)), None)),
    }


@call("state.declarations", "registered segment declarations that are refused, and odd rosters")
def _state_declarations() -> Any:
    data = arrivals(400)

    def bound(**options: Any) -> Any:
        kind = options.pop("kind", "always_valid")
        metrics = options.pop("metrics", [CONVERTED])
        view = options.pop("view", ALL_SEGMENTS)
        try:
            experiment, reader = sequential_binding(data, kind, metrics, **options)
        except Exception as error:
            return {"bind": {"$raised": raised(error)}}
        return read(experiment, reader, view, backend=None)

    def overall(**options: Any) -> Any:
        experiment, reader = sequential_binding(data, "always_valid", [CONVERTED], **options)
        with reader:
            return run(experiment, reader).readout(View.overall()).to_frame(backend="polars")

    return {
        "with_breakouts_keyword": bound(breakouts=["country"]),
        "two_dimensions": attempt(
            lambda: InferenceSpec(
                kind="always_valid", segments={"country": ("US",), "device": ("mobile",)}
            )
        ),
        "duplicate_levels": attempt(
            lambda: InferenceSpec(kind="always_valid", segments={"country": ("US", "US")})
        ),
        "empty_levels": attempt(
            lambda: InferenceSpec(kind="always_valid", segments={"country": ()})
        ),
        "non_string_levels": attempt(
            lambda: InferenceSpec(kind="always_valid", segments={"country": (1, 2)})
        ),
        "absent_column": bound(segments={"region": ("x", "y")}),
        "reserved_column": bound(segments={"n": ("x", "y")}),
        "undeclared_level_in_data": bound(segments={"country": ("US", "GB")}),
        "no_level_observed": bound(segments={"country": ("FR", "IT")}),
        "other_dimension_selected": bound(view=View.breakout(segment("device"))),
        "declared_dimension_selected": bound(view=View.breakout(segment("country"))),
        "overall_view_of_segmented_plan": attempt(overall),
        "asymptotic_bh_refused": bound(
            kind="asymptotic_mean",
            metrics=[REVENUE],
            inference={"expected_decision_sample_size": 400},
            plan={
                "primary": "revenue",
                "view_multiplicity": MultiplicitySpec(correction="bh"),
            },
        ),
        "ratio_metric": bound(
            kind="asymptotic_mean",
            metrics=[PER_SESSION],
            inference={"expected_decision_sample_size": 400},
        ),
        "cuped_method": bound(
            kind="asymptotic_mean",
            metrics=[ADJUSTED],
            inference={"expected_decision_sample_size": 400},
        ),
        "prior": attempt(
            lambda: bound(
                metrics=[
                    MetricSpec(
                        name="converted",
                        type="conversion",
                        prior=increment.estimators.Normal(mu=0.0, sigma=0.1),
                    )
                ]
            )
        ),
        "encouragement_family": attempt(
            lambda: bound(
                design=encouraged(),
                plan={"primary": "converted"},
            )
        ),
    }


@call(
    "state.warehouse_paths", "registered segments are refused on definitions and replay on moments"
)
def _state_warehouse_paths() -> Any:
    from increment.workflows import capture_sequential

    inference = {"kind": "always_valid", "segments": {"country": list(LEVELS)}}
    declared = definitions(
        metrics=("converted",),
        plan={"primary": "converted", "inference": inference},
        experiment={"allocation": {"control": 0.5, "treatment": 0.5}},
    )

    def captured(experiment: Any, reader: Any, _result: Any = None) -> Any:
        return carried(
            capture_sequential(experiment, reader, finalized=True, as_of=dt.date(2025, 6, 10))
        )

    out: dict[str, Any] = {}
    for name, opened in (("definitions", warehouse), ("unit_day_artifact", artifact)):
        try:
            with opened(UNITS, declared) as (experiment, reader, _con), reader:
                out[f"{name}:capture"] = attempt(lambda: captured(experiment, reader))
                out[f"{name}:breakout"] = read(experiment, reader, backend=None)
        except Exception as error:
            out[name] = refused(error)
    data = arrivals(400)
    experiment, reader = sequential_binding(data, "always_valid", [CONVERTED])
    with reader, tempfile.TemporaryDirectory() as directory:
        import pyarrow.parquet as pq

        from increment.workflows import export_moments

        capture_sequential(experiment, reader, finalized=True)
        path = Path(directory, "moments.parquet")
        out["export"] = attempt(lambda: export_moments(experiment, reader, path))
        rows = pq.read_table(path).to_pylist() if path.exists() else []
    if rows:
        replayed, replay_reader = increment.from_moments(
            rows,
            metrics=[CONVERTED],
            design=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
        )
        out["moments_breakout"] = read(replayed, replay_reader, backend=None)
    return out


# --------------------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------------------


def bind_only(columns: Mapping[str, Sequence[Any]], **binding: Any) -> Any:
    """What ``from_frame`` says about a declaration, without running it."""
    options = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "control": "control",
        "metrics": [REVENUE],
        **binding,
    }

    def bound() -> str:
        _experiment, reader = from_frame(table(columns), **options)
        reader.close()
        return "accepted"

    return attempt(bound)


@call(
    "refuse.breakout_declarations", "breakouts= naming absent, reserved, role or repeated columns"
)
def _refuse_breakout_declarations() -> Any:
    data = {**UNITS, "_hidden": UNITS["country"], "n": UNITS["country"], "ds": UNITS["country"]}
    data |= {"v0": UNITS["country"], "ref_y": UNITS["country"], "x_role": UNITS["country"]}
    return {
        "absent": bind_only(data, breakouts=["region"]),
        "underscore": bind_only(data, breakouts=["_hidden"]),
        "reserved_n": bind_only(data, breakouts=["n"]),
        "reserved_ds": bind_only(data, breakouts=["ds"]),
        "reserved_moment_field": bind_only(data, breakouts=["ref_y"]),
        "reserved_x_role": bind_only(data, breakouts=["x_role"]),
        "accepted_v0": bind_only(data, breakouts=["v0"]),
        "unit_column": bind_only(data, breakouts=["unit"]),
        "group_column": bind_only(data, breakouts=["arm"]),
        "metric_column": bind_only(data, breakouts=["revenue"]),
        "covariate_column": bind_only(data, metrics=[ADJUSTED], breakouts=["pre_revenue"]),
        "repeated": bind_only(data, breakouts=["country", "country"]),
        "a_string": bind_only(data, breakouts="country"),
        "not_strings": bind_only(data, breakouts=[1]),
        "none": bind_only(data, breakouts=None),
        "empty": bind_only(data, breakouts=[]),
        "numeric_segment_column": bind_only(data, breakouts=["sessions"]),
        "float_segment_column": bind_only(data, breakouts=["orders"]),
    }


@call("refuse.views", "breakout views that are invalid, undeclared or not runnable")
def _refuse_views() -> Any:
    def bound() -> tuple[Any, Any]:
        return from_frame(
            table(UNITS),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[REVENUE],
            breakouts=["country"],
        )

    def reading(view: Any, **options: Any) -> Any:
        experiment, reader = bound()
        return read(experiment, reader, view, backend=None, **options)

    def other_view_readout() -> Any:
        experiment, reader = bound()
        with reader:
            result = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,))
            return result.readout(View.breakout(segment("country")))

    by_country = View.breakout(segment("country"))
    return {
        "values": attempt(lambda: View(view="breakout", values=True)),
        "through_day": attempt(lambda: View(view="breakout", through_day=DAY0)),
        "day_domain": attempt(lambda: View(view="breakout", day_domain=(DAY0,))),
        "daily_grain": attempt(lambda: View(view="breakout", grain="daily")),
        "unknown_population": attempt(lambda: View.breakout((), population="exposed")),
        "segment_on_overall": attempt(lambda: View(view="run", segment=segment("country"))),
        "segment_a_string": attempt(lambda: View.breakout("country")),
        "segment_a_mapping": attempt(
            lambda: View.breakout({"property": "country", "source": None})
        ),
        "segment_none": attempt(lambda: View.breakout(None)),
        "metrics_as_names": attempt(lambda: View.breakout((), metrics=("revenue",))),
        "unknown_property": reading(View.breakout(segment("region"))),
        "named_source_on_frame": reading(View.breakout(segment("country", source="events"))),
        "repeated_property": reading(View.breakout(segment("country", "country"))),
        "undeclared_view_selected": reading(by_country, declare=False),
        "undeclared_view_not_selected": reading(by_country, declare=False, select=False),
        "empty_selection": reading(by_country, run_options={"views": ()}),
        "repeated_selection": reading(by_country, run_options={"views": (by_country, by_country)}),
        "readout_of_view_not_run": attempt(other_view_readout),
        "undeclared_metric_in_view": reading(View.breakout((), metrics=(_other_metric(),))),
        "changed_metric_in_view": reading(View.breakout((), metrics=(_other_metric("revenue"),))),
    }


def _other_metric(name: str = "converted") -> Any:
    """A metric definition the ``refuse.views`` experiment does not declare as such."""
    from increment.workflows import metrics

    spec = MetricSpec(name=name, value_column="converted", type="conversion")
    experiment, reader = from_frame(
        table(UNITS),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[spec],
    )
    with reader:
        return metrics(experiment, reader)[0]


@call("refuse.no_breakouts_declared", "a frame bound without breakouts, read by a breakout view")
def _refuse_no_breakouts_declared() -> Any:
    return {
        "all": analyze(table(UNITS), metrics=[REVENUE], breakouts=[]),
        "named": analyze(
            table(UNITS),
            metrics=[REVENUE],
            breakouts=[],
            view=View.breakout(segment("country")),
        ),
        "with_overall": analyze(
            table(UNITS), metrics=[REVENUE], breakouts=[], reading={"select": False}
        ),
    }


@call("refuse.columns_and_values", "frame columns and values a breakout cannot use")
def _refuse_columns_and_values() -> Any:
    count = len(UNITS["unit"])
    nan = float("nan")
    return {
        "non_binary_conversion": analyze(
            table({**UNITS, "converted": [i % 3 for i in range(count)]}), metrics=[CONVERTED]
        ),
        "text_outcome": analyze(
            table({**UNITS, "revenue": [str(v) for v in UNITS["revenue"]]}), metrics=[REVENUE]
        ),
        "nan_outcome": analyze(
            table(
                {**UNITS, "revenue": [nan if i == 3 else v for i, v in enumerate(UNITS["revenue"])]}
            ),
            metrics=[REVENUE],
        ),
        "infinite_outcome": analyze(
            table(
                {
                    **UNITS,
                    "revenue": [
                        float("inf") if i == 3 else v for i, v in enumerate(UNITS["revenue"])
                    ],
                }
            ),
            metrics=[REVENUE],
        ),
        "repeated_unit": analyze(
            table({**UNITS, "unit": [UNITS["unit"][1], *UNITS["unit"][1:]]}), metrics=[REVENUE]
        ),
        "null_arm": analyze(
            table({**UNITS, "arm": [None if i == 3 else a for i, a in enumerate(UNITS["arm"])]}),
            metrics=[REVENUE],
        ),
        "null_arm_excluded": analyze(
            table({**UNITS, "arm": [None if i == 3 else a for i, a in enumerate(UNITS["arm"])]}),
            metrics=[REVENUE],
            on_unassigned="exclude",
        ),
        "control_absent": analyze(table(UNITS), metrics=[REVENUE], control="holdout"),
        "one_arm_only": analyze(
            table(keep(UNITS, where(UNITS, lambda row: row["arm"] == "control"))),
            metrics=[REVENUE],
        ),
        "negative_denominator": analyze(
            table(
                {
                    **UNITS,
                    "sessions": [-s if i == 3 else s for i, s in enumerate(UNITS["sessions"])],
                }
            ),
            metrics=[PER_SESSION],
        ),
        "empty_frame": analyze(table(keep(UNITS, [])), metrics=[REVENUE]),
    }


@call("refuse.run_options", "run options a breakout view does not take, and wrong argument types")
def _refuse_run_options() -> Any:
    def reading(**run_options: Any) -> Any:
        return analyze(
            table(UNITS),
            metrics=[REVENUE],
            reading={"run_options": run_options, "backend": None},
        )

    return {
        "value_scale": reading(value_scale={"revenue": "absolute"}),
        "population_assigned": reading(population="assigned"),
        "population_triggered": reading(population="triggered"),
        "coherence_live": reading(coherence="live"),
        "coherence_captured": reading(coherence="captured"),
        "metrics_a_string": reading(metrics="revenue"),
        "decision_method_a_string": reading(decision_method="cuped"),
        "sensitivity_not_methods": reading(sensitivity_methods=["cuped"]),
        "empty_sensitivity": reading(sensitivity_methods=[]),
        "prior_a_number": reading(prior=0.1),
        "prior_none": reading(prior=None),
        "views_a_view": reading(views=ALL_SEGMENTS),
        "unknown_keyword": attempt(
            lambda: analyze(
                table(UNITS), metrics=[REVENUE], reading={"run_options": {"correction": "bh"}}
            )
        ),
        "duplicate_method_names": reading(
            decision_method=Method.cuped(covariates="pre_revenue"),
            sensitivity_methods=[Method.cuped(covariates="pre_revenue")],
        ),
        "method_without_column": reading(decision_method=Method.cuped(covariates="absent")),
    }


# --------------------------------------------------------------------------------------
# Dataframe libraries, in and out
# --------------------------------------------------------------------------------------

for _backend in ("polars", "pandas", "pyarrow"):

    @call(
        f"backend.{_backend}",
        f"a {_backend} frame in, and the segment rows out as each of the three libraries",
    )
    def _backend_in_and_out(backend: str = _backend) -> Any:
        experiment, reader = from_frame(
            table(UNITS, backend),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=THREE,
            breakouts=["country"],
        )
        with reader:
            result = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,))
            rows = result.readout(ALL_SEGMENTS)
            return {
                "default": type(rows.to_frame()).__module__.split(".")[0],
                "rows": attempt(lambda: list(rows)),
                **{
                    f"to_{out}": attempt(lambda out=out: rows.to_frame(backend=out))
                    for out in ("polars", "pandas", "pyarrow")
                },
                "result_default": type(result.to_frame()).__module__.split(".")[0],
            }


@call("backend.frame_options", "to_frame column selections, the summary preset and bad requests")
def _backend_frame_options() -> Any:
    from increment.estimators import to_frame

    experiment, reader = from_frame(
        table(trim(UNITS, {("US", "control"): 1})),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=BOTH,
        breakouts=["country", "device"],
    )
    with reader:
        result = run(experiment.with_views(ALL_SEGMENTS), reader)
        rows = result.readout(ALL_SEGMENTS)
        names = ["metric", "dimension", "dimension_value", "group_id", "lift", "lb", "ub"]
        return {
            "columns": attempt(lambda: rows.to_frame(backend="polars", columns=names)),
            "columns_pandas": attempt(lambda: rows.to_frame(backend="pandas", columns=names)),
            "columns_pyarrow": attempt(lambda: rows.to_frame(backend="pyarrow", columns=names)),
            "summary": attempt(lambda: rows.to_frame(backend="polars", columns="summary")),
            "result_summary": attempt(lambda: result.to_frame(backend="polars", columns="summary")),
            "result_columns": attempt(lambda: result.to_frame(backend="pandas", columns=names)),
            "estimators_to_frame": attempt(lambda: to_frame(rows, backend="pyarrow")),
            "unknown_column": attempt(lambda: rows.to_frame(backend="polars", columns=["absent"])),
            "unknown_preset": attempt(lambda: rows.to_frame(backend="polars", columns="compact")),
            "unknown_backend": attempt(lambda: rows.to_frame(backend="duckdb")),
            "empty_columns": attempt(lambda: rows.to_frame(backend="polars", columns=[])),
            "empty_collection": attempt(lambda: rows[:0].to_frame(backend="polars")),
        }


@call("backend.panel", "the unit-panel path on each dataframe library")
def _backend_panel() -> Any:
    data = panel(units(300, seed=17))
    return {
        backend: analyze(
            table(data, backend),
            shape="panel",
            date="day",
            exposure_date="exposure",
            metrics=BOTH,
            reading={"backend": backend},
        )
        for backend in ("polars", "pandas", "pyarrow")
    }


# --------------------------------------------------------------------------------------
# The collection: filtering, slicing, joining, saving
# --------------------------------------------------------------------------------------


@call("collection.operations", "BreakoutEstimates: filter, slice, concat, JSON, cells, copies")
def _collection_operations() -> Any:
    import copy
    import pickle

    from increment.results import BreakoutEstimates, ReadoutResults

    experiment, reader = from_frame(
        table(trim(UNITS, {("US", "control"): 1})),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=BOTH,
        breakouts=["country", "device"],
    )
    by_country, by_device = View.breakout(segment("country")), View.breakout(segment("device"))
    with reader:
        result = run(experiment.with_views(by_country, by_device), reader)
        country, device = result.readout(by_country), result.readout(by_device)

    def summary(rows: Any) -> Any:
        return {
            "type": type(rows).__name__,
            "keys": [(r.metric, r.dimension, r.dimension_value, r.group_id) for r in rows],
            "families": None if rows.metadata is None else rows.metadata.scope.families,
            "partial": None
            if rows.metadata is None
            else (rows.metadata.partial, rows.metadata.partial_reason),
        }

    revived = ReadoutResults.model_validate_json(country.model_dump_json())
    return {
        "filter": attempt(lambda: summary(country.filter(lambda r: r.metric == "revenue"))),
        "filter_none_kept": attempt(lambda: summary(country.filter(lambda r: False))),
        "slice": attempt(lambda: summary(country[1:3])),
        "index": attempt(lambda: country[0]),
        "negative_index": attempt(lambda: country[-1]),
        "concat": attempt(lambda: summary(country.concat(device))),
        "concat_self": attempt(lambda: summary(country.concat(country))),
        "plus": attempt(lambda: summary(country + device)),
        "json_keys": attempt(lambda: sorted(json.loads(country.model_dump_json()))),
        "revived_filter": attempt(lambda: summary(revived.filter(lambda r: r.metric == "revenue"))),
        "revived_slice": attempt(lambda: summary(revived[1:3])),
        "revived_frame": attempt(lambda: revived.to_frame(backend="polars", columns="summary")),
        "json_round_trip_rows_equal": attempt(lambda: list(revived) == list(country)),
        "json_round_trip": attempt(lambda: summary(revived)),
        "as_cells": attempt(
            lambda: country.as_cells(created_at=dt.datetime(2025, 7, 1, tzinfo=dt.UTC))
        ),
        "pickle_rows_equal": attempt(
            lambda: list(pickle.loads(pickle.dumps(country))) == list(country)
        ),
        "pickle": attempt(lambda: summary(pickle.loads(pickle.dumps(country)))),
        "deepcopy": attempt(lambda: summary(copy.deepcopy(country))),
        "append": attempt(lambda: country.append(country[0])),
        "extend": attempt(lambda: country.extend(device)),
        "insert": attempt(lambda: country.insert(0, country[0])),
        "pop": attempt(lambda: country.pop()),
        "remove": attempt(lambda: country.remove(country[0])),
        "clear": attempt(lambda: country.clear()),
        "reverse": attempt(lambda: country.reverse()),
        "sort": attempt(lambda: country.sort(key=lambda r: r.metric)),
        "set_item": attempt(lambda: country.__setitem__(0, country[1])),
        "delete_item": attempt(lambda: country.__delitem__(0)),
        "in_place_add": attempt(lambda: country.__iadd__(device)),
        "in_place_multiply": attempt(lambda: country.__imul__(2)),
        "set_metadata": attempt(lambda: setattr(country, "metadata", None)),
        "delete_metadata": attempt(lambda: delattr(country, "metadata")),
        "length_unchanged": len(country),
        "bare_collection": attempt(lambda: summary(BreakoutEstimates(list(country)))),
        "bare_collection_frame": attempt(
            lambda: BreakoutEstimates(list(country)).to_frame(backend="polars")
        ),
        "empty_collection": attempt(lambda: summary(BreakoutEstimates([]))),
    }


@call("collection.rows", "BreakoutEstimate: text form, require_lift, winsor fractions, copies")
def _collection_rows() -> Any:
    import copy
    import pickle

    from increment.results import BreakoutEstimate

    capped = MetricSpec(
        name="revenue", type="mean", winsorization=Winsorization(lower_value=12.0, upper_value=36.0)
    )
    experiment, reader = from_frame(
        table(trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 30})),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[capped, CONVERTED],
        breakouts=["country"],
    )
    with reader:
        rows = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,)).readout(
            ALL_SEGMENTS
        )
    out = []
    for row in rows:
        out.append(
            {
                "key": (row.metric, row.dimension_value, row.group_id),
                "repr": attempt(lambda row=row: repr(row).split()),
                "require_lift": attempt(lambda row=row: row.require_lift()),
                "winsor_fractions": attempt(
                    lambda row=row: (
                        row.winsor_control_fraction_lower,
                        row.winsor_control_fraction_upper,
                        row.winsor_treatment_fraction_lower,
                        row.winsor_treatment_fraction_upper,
                    )
                ),
                "decision_available_given_verdict": attempt(
                    lambda row=row: (
                        row.decision_available(verdict=True),
                        row.decision_available(verdict=None),
                    )
                ),
                "json_round_trip_equal": attempt(
                    lambda row=row: (
                        BreakoutEstimate.model_validate_json(row.model_dump_json()) == row
                    )
                ),
                "pickle_equal": attempt(lambda row=row: pickle.loads(pickle.dumps(row)) == row),
                "deepcopy_equal": attempt(lambda row=row: copy.deepcopy(row) == row),
            }
        )
    return {
        "rows": out,
        "lift_with_exclusion": attempt(
            lambda: BreakoutEstimate.model_validate(
                {**rows[0].model_dump(), "excluded": "few_units"}
            )
        ),
        "no_lift_without_exclusion": attempt(
            lambda: BreakoutEstimate.model_validate(
                {**rows[0].model_dump(), "lift": None, "excluded": None}
            )
        ),
        "unknown_exclusion": attempt(
            lambda: BreakoutEstimate.model_validate(
                {**rows[0].model_dump(), "lift": None, "excluded": "too_small"}
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Numeric edges and input order
# --------------------------------------------------------------------------------------


@call("edge.row_order", "the same units in another row order give the same segment rows")
def _edge_row_order() -> Any:
    count = len(UNITS["unit"])
    reversed_rows = keep(UNITS, range(count - 1, -1, -1))
    interleaved = keep(UNITS, [*range(0, count, 2), *range(1, count, 2)])
    return {
        "as_given": analyze(table(UNITS), metrics=THREE, reading={"backend": None}),
        "reversed": analyze(table(reversed_rows), metrics=THREE, reading={"backend": None}),
        "interleaved": analyze(table(interleaved), metrics=THREE, reading={"backend": None}),
        "panel_reversed": analyze_panel(
            keep(panel(UNITS), range(3 * count - 1, -1, -1)),
            metrics=THREE,
            reading={"backend": None},
        ),
    }


@call("edge.large_offsets", "outcomes shifted by 1e6, 1e9 and 1e12: variance survives the offset")
def _edge_large_offsets() -> Any:
    out = {}
    for name, offset in (("1e6", 1e6), ("1e9", 1e9), ("1e12", 1e12), ("-1e9", -1e9)):
        data = {**UNITS, "revenue": [value + offset for value in UNITS["revenue"]]}
        out[name] = by_correction(data, metrics=[REVENUE], reading={"backend": None})
    return out


@call(
    "edge.neighbouring_integers", "integer outcomes one apart above 2**53, as integers and floats"
)
def _edge_neighbouring_integers() -> Any:
    base = 2**53
    count = len(UNITS["unit"])
    values = [base + 2 * (i % 5) + (4 if UNITS["arm"][i] != "control" else 0) for i in range(count)]
    return {
        "integers": analyze(table({**UNITS, "revenue": values}), metrics=[REVENUE]),
        "floats": analyze(
            table({**UNITS, "revenue": [float(v) for v in values]}), metrics=[REVENUE]
        ),
        "odd_integers_not_representable": analyze(
            table({**UNITS, "revenue": [v + 1 for v in values]}), metrics=[REVENUE]
        ),
        "ratio": analyze(
            table({**UNITS, "orders": values}),
            metrics=[PER_SESSION],
        ),
    }


@call("edge.near_overflow", "outcomes near the largest float: squares overflow, sums do not")
def _edge_near_overflow() -> Any:
    out = {}
    for name, scale in (("1e150", 1e150), ("1e154", 1e154), ("1e200", 1e200), ("1e306", 1e306)):
        data = {**UNITS, "revenue": [value * scale for value in UNITS["revenue"]]}
        out[name] = analyze(
            table(data), metrics=[REVENUE], plan=multiplicity("none"), reading={"backend": None}
        )
    tiny = {**UNITS, "revenue": [value * 1e-300 for value in UNITS["revenue"]]}
    out["1e-300"] = analyze(
        table(tiny), metrics=[REVENUE], plan=multiplicity("none"), reading={"backend": None}
    )
    return out


@call("edge.decimals", "decimal and integer outcome columns, and Boolean conversions")
def _edge_decimals() -> Any:
    from decimal import Decimal

    cents = [Decimal(str(round(value, 2))) for value in UNITS["revenue"]]
    return {
        "decimal": analyze(pl.DataFrame({**UNITS, "revenue": cents}), metrics=[REVENUE]),
        "decimal_pandas": analyze(pd.DataFrame({**UNITS, "revenue": cents}), metrics=[REVENUE]),
        "decimal_pyarrow": analyze(pa.table({**UNITS, "revenue": cents}), metrics=[REVENUE]),
        "rounded_floats": analyze(
            table({**UNITS, "revenue": [float(value) for value in cents]}), metrics=[REVENUE]
        ),
        "integer_cents": analyze(
            table({**UNITS, "revenue": [int(value * 100) for value in cents]}), metrics=[REVENUE]
        ),
        "boolean_conversion": analyze(
            table({**UNITS, "converted": [bool(value) for value in UNITS["converted"]]}),
            metrics=[CONVERTED],
        ),
    }


@call("edge.tiny_variance", "an outcome constant but for one unit, and constant across both arms")
def _edge_tiny_variance() -> Any:
    count = len(UNITS["unit"])
    one_off = [20.0 + (1e-9 if i == 0 else 0.0) for i in range(count)]
    by_arm = [20.0 if arm == "control" else 21.0 for arm in UNITS["arm"]]
    return {
        "one_unit_differs": by_correction({**UNITS, "revenue": one_off}, metrics=[REVENUE]),
        "constant_within_each_arm": by_correction({**UNITS, "revenue": by_arm}, metrics=[REVENUE]),
        "all_zero": by_correction({**UNITS, "revenue": [0.0] * count}, metrics=[REVENUE]),
    }


@call("edge.many_segments", "forty small segments: reliability flags and a large family")
def _edge_many_segments() -> Any:
    data = units(800, seed=23)
    data["country"] = [f"c{i % 40:02d}" for i in range(800)]
    return by_correction(data, metrics=[REVENUE], reading={"backend": None})


# --------------------------------------------------------------------------------------
# Combinations with other units
# --------------------------------------------------------------------------------------


@call("combination.heterogeneity", "guide: the breakout readout handed to segment_heterogeneity")
def _combination_heterogeneity() -> Any:
    from increment.estimators import segment_heterogeneity, segment_rollout_recommendation

    experiment, reader = from_frame(
        _heterogeneity_guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[MetricSpec(name="revenue", type="mean")],
        breakouts=["segment"],
    )
    view = View.breakout(())
    with reader:
        estimates = run(experiment.with_views(view), reader, views=(view,)).readout(view)
    return {
        "heterogeneity": attempt(lambda: tuple(segment_heterogeneity(estimates))),
        "rollout": attempt(lambda: tuple(segment_rollout_recommendation(estimates))),
    }


@call(
    "combination.exploratory_family",
    "reference: select_exploratory_family over uncorrected segment rows matches the BH view",
)
def _combination_exploratory_family() -> Any:
    from increment.estimators import select_exploratory_family

    def rows(correction: str) -> tuple[Any, Any]:
        experiment, reader = from_frame(
            table(UNITS),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=THREE,
            plan=multiplicity(correction, 0.2 if correction == "bh" else None),
            breakouts=["country"],
        )
        with reader:
            result = run(experiment.with_views(ALL_SEGMENTS), reader)
            return result.readout(ALL_SEGMENTS), result.readout(View.overall())

    uncorrected, overall = rows("none")
    corrected, _ = rows("bh")
    selected = select_exploratory_family(list(uncorrected), q=0.2)
    return {
        "selected": attempt(lambda: selected),
        "intervals_match_bh_view": sorted(
            (
                row.metric,
                row.dimension_value,
                row.lift == twin.lift,
                row.discovery == twin.discovery,
            )
            for row in selected
            for twin in corrected
            if (row.metric, row.dimension_value) == (twin.metric, twin.dimension_value)
        ),
        "with_overall_rows": attempt(
            lambda: select_exploratory_family([*overall, *uncorrected], q=0.2)
        ),
        "already_corrected": attempt(lambda: select_exploratory_family(list(corrected), q=0.2)),
        "with_excluded_cells": attempt(lambda: select_exploratory_family(_few_unit_rows(), q=0.2)),
    }


def _few_unit_rows() -> list[Any]:
    """Uncorrected segment rows that include design-excluded cells."""
    experiment, reader = from_frame(
        table(trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 1})),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=BOTH,
        plan=multiplicity("none"),
        breakouts=["country"],
    )
    with reader:
        result = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,))
        return list(result.readout(ALL_SEGMENTS))


@call(
    "combination.decision_log",
    "reference: logged family events of a breakout under each correction, and their replay",
)
def _combination_decision_log() -> Any:
    from increment.store import DecisionLog, ParquetResultsStore

    out: dict[str, Any] = {}
    for correction in ("bh", "bonferroni", "none"):
        experiment, reader = from_frame(
            table(UNITS),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=DIRECTED,
            plan=_roles_plan(correction),
            breakouts=["country"],
        )
        view = View.breakout(segment("country"))
        experiment = experiment.with_views(view)
        with reader, tempfile.TemporaryDirectory() as directory:
            store = ParquetResultsStore(Path(directory, "runs"))
            log = DecisionLog(path=Path(directory, "decisions.jsonl"))
            try:
                result = run(
                    experiment, reader, run_id="segments", results_store=store, decision_log=log
                )
            except Exception as error:
                out[correction] = {"$raised": raised(error)}
                continue
            handle = store.open_run(
                result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
            )
            restored = increment.RunResult.from_handle(handle, registration=experiment.registration)
            out[correction] = {
                # The clock, and a digest of evidence that carries the run's creation time.
                "events": attempt(
                    lambda log=log: without(log.events, "decided_at", "evidence_digest")
                ),
                "restored_decisions_equal": restored.decisions == result.decisions,
                "restored_cells_equal": restored.cells == result.cells,
                "restored_live_rows": attempt(
                    lambda restored=restored: sorted(
                        {type(row).__name__ for row in restored.live_rows}
                    )
                ),
            }
    return out


# --------------------------------------------------------------------------------------
# Directed cases: behaviour only one input reaches
# --------------------------------------------------------------------------------------

DEVICE = increment.CupedCovariate(name="device", kind="categorical")
LINEAR = Method.cuped_multicovariate(name="linear", covariates=["pre_revenue", DEVICE])


@call(
    "directed.conversion_mixed_methods",
    "a conversion with an exact decision row and a CUPED sensitivity row, and the reverse",
)
def _directed_conversion_mixed_methods() -> Any:
    exact = Method.unadjusted(conversion_inference="finite_sample")
    out = {}
    for name, decision, sensitivity in (
        ("exact_then_cuped", None, (CUPED,)),
        ("finite_sample_then_cuped", exact, (CUPED,)),
        ("cuped_then_unadjusted", CUPED, (Method.unadjusted(),)),
        ("unadjusted_then_linear", None, (LINEAR,)),
        ("cuped_then_linear", CUPED, (LINEAR,)),
        ("unadjusted_cuped_linear", None, (CUPED, LINEAR)),
    ):
        metric = MetricSpec(
            name="converted",
            type="conversion",
            decision_method=decision,
            sensitivity_methods=sensitivity,
        )
        out[name] = by_correction(
            _sparse_conversion(UNITS), metrics=[metric], reading={"backend": None}
        )
    return out


@call(
    "directed.ratio_cuped_absolute_margin",
    "a CUPED ratio with an absolute margin: the additive test, and its BH re-estimate",
)
def _directed_ratio_cuped_absolute_margin() -> Any:
    metric = MetricSpec(
        name="orders_per_session",
        type="ratio",
        numerator="orders",
        denominator="sessions",
        decision_method=CUPED,
        sensitivity_methods=(Method.unadjusted(),),
        preferred_direction="increase",
    )
    return by_correction(
        UNITS,
        metrics=[metric],
        plan={"guardrails": (ExperimentMetric(metric="orders_per_session", margin_abs=1.0),)},
    )


def _covariate_cases() -> dict[str, dict[str, list[Any]]]:
    """Covariates that fail in one segment only: all missing, constant, or collinear."""
    cells = list(zip(UNITS["country"], UNITS["pre_revenue"], strict=True))
    missing_us = {**UNITS, "pre_revenue": [None if c == "US" else x for c, x in cells]}
    constant_us = {**UNITS, "pre_revenue": [5.0 if c == "US" else x for c, x in cells]}
    one_level_us = {
        **UNITS,
        "device": [
            "mobile" if c == "US" else d
            for c, d in zip(UNITS["country"], UNITS["device"], strict=True)
        ],
    }
    return {"missing_us": missing_us, "constant_us": constant_us, "one_level_us": one_level_us}


@call(
    "directed.covariate_fails_in_one_segment",
    "a covariate missing, constant or collinear in one segment: that method's cells only",
)
def _directed_covariate_fails_in_one_segment() -> Any:
    imputed = increment.CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    scalar = Method.cuped(covariates=imputed)
    out = {}
    for name, columns in _covariate_cases().items():
        for label, decision, sensitivity in (
            ("cuped_decision", scalar, (Method.unadjusted(),)),
            ("cuped_sensitivity", None, (scalar,)),
            ("cuped_refusing_missing_decision", CUPED, (Method.unadjusted(),)),
            ("cuped_refusing_missing_sensitivity", None, (CUPED,)),
            ("linear_decision", LINEAR, (Method.unadjusted(),)),
            ("linear_sensitivity", None, (LINEAR,)),
        ):
            if label.startswith("cuped_refusing") and name != "missing_us":
                continue
            metric = MetricSpec(
                name="revenue",
                type="mean",
                decision_method=decision,
                sensitivity_methods=sensitivity,
            )
            out[f"{name}:{label}"] = by_correction(
                columns, metrics=[metric], reading={"backend": None}
            )
    return out


@call(
    "directed.covariate_fails_with_prior",
    "a failed CUPED cell under a declared prior keeps its posterior reason",
)
def _directed_covariate_fails_with_prior() -> Any:
    from increment.estimators import Normal

    imputed = increment.CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    prior = Normal(mu=0.0, sigma=0.1)
    columns = _covariate_cases()
    return {
        "missing_us": by_correction(
            columns["missing_us"],
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    decision_method=Method.cuped(covariates=imputed),
                    prior=prior,
                )
            ],
            reading={"backend": None},
        ),
        "one_level_us": by_correction(
            columns["one_level_us"],
            metrics=[MetricSpec(name="revenue", type="mean", decision_method=LINEAR, prior=prior)],
            reading={"backend": None},
        ),
    }


@call(
    "directed.covariate_fails_encouragement",
    "an encouragement segment whose scalar covariate is all missing keeps coded failure rows",
)
def _directed_covariate_fails_encouragement() -> Any:
    imputed = increment.CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    metric = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=Method.cuped(covariates=imputed),
        sensitivity_methods=(Method.unadjusted(),),
    )
    refusing = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=CUPED,
        sensitivity_methods=(Method.unadjusted(),),
    )
    columns = _covariate_cases()
    return {
        "missing_us": encourage(columns["missing_us"], metrics=[metric]),
        "constant_us": encourage(columns["constant_us"], metrics=[metric]),
        "missing_us_refused": encourage(columns["missing_us"], metrics=[refusing]),
    }


@call(
    "directed.categorical_covariates",
    "several-covariate CUPED with a categorical covariate, and with a Boolean segment column",
)
def _directed_categorical_covariates() -> Any:
    count = len(UNITS["unit"])
    flagged = {**UNITS, "flag": [None if i % 9 == 0 else i % 2 == 0 for i in range(count)]}
    categorical = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=Method.cuped_multicovariate(name="by_device", covariates=DEVICE),
    )
    mixed = MetricSpec(name="revenue", type="mean", decision_method=LINEAR)
    ratio = MetricSpec(
        name="orders_per_session",
        type="ratio",
        numerator="orders",
        denominator="sessions",
        decision_method=LINEAR,
    )
    return {
        "categorical_only": by_correction(UNITS, metrics=[categorical], reading={"backend": None}),
        "mixed": by_correction(UNITS, metrics=[mixed], reading={"backend": None}),
        "ratio": by_correction(UNITS, metrics=[ratio], reading={"backend": None}),
        "boolean_segment": {
            backend: analyze(
                table(flagged, backend),
                metrics=[mixed],
                breakouts=["flag"],
                reading={"backend": None},
            )
            for backend in ("polars", "pandas", "pyarrow")
        },
        "panel": analyze_panel(panel(UNITS), metrics=[mixed], reading={"backend": None}),
    }


@call(
    "directed.warehouse_several_covariates",
    "warehouse segments with several-covariate CUPED on a property and a pre-period measure",
)
def _directed_warehouse_several_covariates() -> Any:
    by_device = {
        "name": "linear",
        "variance_reduction": "cuped_multicovariate",
        "covariates": [
            {"name": "device", "kind": "categorical", "property": "device", "source": "events"}
        ],
    }
    declared = definitions(
        metrics=("revenue",),
        plan={"secondaries": [{"metric": "revenue", "decision_method": by_device}]},
        experiment={"n_pre_periods": 14},
    )
    return {
        "definitions": read_warehouse(UNITS, declared, pre_period=True),
        "unit_day_artifact": read_artifact(
            UNITS,
            declared,
            pre_period=True,
            extensions=("breakout_dimension", "unit_covariate", "unit_covariate_level"),
        ),
    }


@call(
    "directed.triggered_options",
    "a triggered breakout with exploratory metrics, an empty selection and a registered plan",
)
def _directed_triggered_options() -> Any:
    triggered = View.breakout((), population="triggered")
    declared = definitions(plan={"primary": "revenue"}, experiment={"trigger": "opened_app"})
    out = {
        "exploratory": read_warehouse(
            UNITS,
            declared,
            triggered,
            trigger=True,
            reading={"run_options": {"exploratory_metrics": ["converted"]}, "backend": None},
        ),
        "only_exploratory": read_warehouse(
            UNITS,
            declared,
            triggered,
            trigger=True,
            reading={
                "run_options": {"exploratory_metrics": ["converted"], "metrics": []},
                "backend": None,
            },
        ),
        "no_metrics": read_warehouse(
            UNITS,
            declared,
            triggered,
            trigger=True,
            reading={"run_options": {"metrics": []}, "backend": None},
        ),
    }
    registered = definitions(
        metrics=("converted",),
        plan={
            "primary": "converted",
            "inference": {"kind": "always_valid", "segments": {"country": list(LEVELS)}},
        },
        experiment={"trigger": "opened_app", "allocation": {"control": 0.5, "treatment": 0.5}},
    )
    out["registered_sequential"] = read_warehouse(
        UNITS, registered, triggered, trigger=True, reading={"backend": None}
    )
    return out


def _tampered(row: Any, **changes: Any) -> Any:
    from increment.results import BreakoutEstimate

    payload = {**row.model_dump(), **changes}
    return attempt(lambda: BreakoutEstimate.model_validate(payload) == row)


@call(
    "directed.row_validation",
    "BreakoutEstimate refuses rows whose point, set, exclusion and reference disagree",
)
def _directed_row_validation() -> Any:
    from increment.workflows import capture_sequential

    experiment, reader = from_frame(
        table(_sparse_conversion(UNITS)),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=BOTH,
        breakouts=["country"],
    )
    with reader:
        rows = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,)).readout(
            ALL_SEGMENTS
        )
    mean = next(row for row in rows if row.metric == "revenue")
    exact = next(row for row in rows if row.reference_kind == "binomial")
    other = next(row for row in rows if row.reference_kind == "binomial" and row is not exact)
    bset = exact.binomial_set.model_dump()
    experiment, reader = sequential_binding(arrivals(400), "always_valid", [CONVERTED])
    with reader:
        capture_sequential(experiment, reader, finalized=True)
        looked = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,)).readout(
            ALL_SEGMENTS
        )
    live = next(row for row in looked if row.lift is not None)
    twin = next(row for row in looked if row.lift is not None and row is not live)
    return {
        "unchanged": {
            "mean": _tampered(mean),
            "binomial": _tampered(exact),
            "sequential": _tampered(live),
        },
        "mean": {
            "binomial_set_on_t_row": _tampered(mean, binomial_set=bset),
            "sequential_result_on_fixed_row": _tampered(
                mean, sequential_result=live.sequential_result.model_dump()
            ),
            "excluded_with_lift": _tampered(mean, excluded="few_units"),
            "no_lift_no_exclusion": _tampered(mean, lift=None),
            "t_without_df": _tampered(mean, reference_df=None),
            "normal_with_df": _tampered(mean, reference_kind="normal"),
            "absolute_t_without_df": _tampered(mean, abs_reference_df=None),
            "excluded": _tampered(mean, lift=None, excluded="zero_variance"),
        },
        "binomial": {
            "set_removed": _tampered(exact, binomial_set=None),
            "set_removed_no_lift": _tampered(exact, binomial_set=None, lift=None),
            "no_lift_but_point_available": _tampered(exact, lift=None),
            "one_sided_alternative": _tampered(exact, alternative="greater"),
            "other_row_set": _tampered(exact, binomial_set=other.binomial_set.model_dump()),
            "shifted_point": _tampered(
                exact, lift={**exact.lift.model_dump(), "value": exact.lift.value + 0.01}
            ),
            "other_alpha": _tampered(
                exact, lift={**exact.lift.model_dump(), "alpha": 0.1, "level": 0.9}
            ),
            "other_bounds": _tampered(
                exact, lift={**exact.lift.model_dump(), "lb": exact.lift.lb - 0.01}
            ),
            "excluded_with_set": _tampered(exact, lift=None, excluded="few_units"),
            "set_without_point": _tampered(
                exact, binomial_set={**bset, "x_c": 0, "point_available": False}
            ),
        },
        "sequential": {
            "checkpoint_removed": _tampered(live, sequential_result=None),
            "additive_field": _tampered(live, abs_diff=0.1),
            "shifted_point": _tampered(
                live, lift={**live.lift.model_dump(), "value": live.lift.value + 0.01}
            ),
            "other_segment": _tampered(live, dimension_value="elsewhere"),
            "other_dimension": _tampered(live, dimension="device"),
            "other_arm": _tampered(live, group_id="variant_b"),
            "other_metric": _tampered(live, metric="revenue"),
            "other_alternative": _tampered(live, alternative="greater"),
            "other_null": _tampered(live, null_lift=0.1),
            "other_regime": _tampered(live, inference="asymptotic_mean"),
            "excluded": _tampered(live, excluded="few_units"),
            "binomial_set": _tampered(live, binomial_set=bset),
            "other_checkpoint": _tampered(
                live, sequential_result=twin.sequential_result.model_dump()
            ),
            "discovery_flipped": _tampered(live, discovery=not live.discovery),
            "threshold_on_unselected": _tampered(live, family_threshold=0.01),
        },
        "text": {
            "mean": attempt(lambda: repr(mean).split()),
            "binomial": attempt(lambda: repr(exact).split()),
            "sequential": [attempt(lambda row=row: repr(row).split()) for row in looked],
        },
    }


@call(
    "directed.estimator_function",
    "increment.breakout.estimates.run_breakout on breakout_summaries tables, and its refusals",
)
def _directed_estimator_function() -> Any:
    from increment.breakout.estimates import run_breakout
    from increment.estimators import AlwaysValid
    from increment.workflows import breakout_summaries, metrics

    with warehouse(UNITS, definitions(breakouts=("country", "device"))) as (experiment, reader, _):
        with reader:
            declared = list(metrics(experiment, reader))
            tables = breakout_summaries(experiment, reader)
    out: dict[str, Any] = {"tables": {name: sorted(inner) for name, inner in tables.items()}}
    # One group_summary table per metric and breakout; a breakout's tables stack into one input.
    summary = pa.concat_tables(
        [
            inner["group_summary"]
            for name, inner in sorted(tables.items())
            if name.split(":")[1] == "country"
        ]
    )
    out["columns"] = summary.column_names
    options = {"control_group": "control", "dimension": "country"}

    def estimate(rows: Any = summary, chosen: Any = declared, **changes: Any) -> Any:
        return describe(run_breakout(rows, chosen, **{**options, **changes}), None)

    for correction in ("none", "bonferroni", "bh"):
        out[correction] = attempt(lambda c=correction: estimate(correction=c))
    out["rows_not_a_table"] = attempt(lambda: estimate(summary.to_pylist(), correction="bh"))
    out["pandas_table"] = attempt(lambda: estimate(summary.to_pandas()))
    out["options"] = attempt(
        lambda: estimate(
            alpha=0.1,
            alternative="greater",
            correction="bh",
            q=0.3,
            reliability_floor=150,
            source="events",
        )
    )
    out["one_metric"] = attempt(lambda: estimate(chosen=declared[:1]))
    out["methods_named"] = attempt(lambda: estimate(methods=[Method(name="unadjusted")]))
    rows = summary.to_pylist()
    no_control_row = [
        row
        for row in rows
        if not (
            row["metric"] == "converted" and row["group_id"] == "control" and row["country"] == "US"
        )
    ]
    out["one_metric_lacks_its_control_row"] = attempt(lambda: estimate(no_control_row))
    out["refused"] = {
        "unknown_correction": attempt(lambda: estimate(correction="holm")),
        "no_methods": attempt(lambda: estimate(methods=[])),
        "dimension_absent": attempt(lambda: estimate(dimension="region")),
        "moment_columns_absent": attempt(lambda: estimate(summary.drop_columns(["ref_y", "cy1"]))),
        "repeated_cell": attempt(lambda: estimate([*rows, rows[0]])),
        "undeclared_metric_rows": attempt(lambda: estimate(chosen=declared[:1], rows=rows)),
        "sequential_inference_without_snapshot": attempt(lambda: estimate(inference=AlwaysValid)),
    }
    out["registered_sequential"] = _estimator_function_on_snapshot()
    return out


def _estimator_function_on_snapshot() -> dict[str, Any]:
    """``run_breakout`` handed a retained sequential snapshot and its registered inference."""
    from increment.breakout.estimates import run_breakout
    from increment.estimators import AlwaysValid
    from increment.workflows import capture_sequential, metrics

    experiment, reader = sequential_binding(arrivals(400), "always_valid", [CONVERTED])
    with reader:
        snapshot = capture_sequential(experiment, reader, finalized=True)
        declared = list(metrics(experiment, reader))
    inference = AlwaysValid(registration=snapshot.registration)
    options = {"control_group": "control", "dimension": "country", "inference": inference}

    def estimate(rows: Any = snapshot, **changes: Any) -> Any:
        return describe(run_breakout(rows, declared, **{**options, **changes}), None)

    return {
        "bh": attempt(lambda: estimate(correction="bh")),
        "bh_floor_150": attempt(lambda: estimate(correction="bh", reliability_floor=150)),
        "none": attempt(lambda: estimate(correction="none")),
        "bonferroni": attempt(lambda: estimate(correction="bonferroni")),
        "other_dimension": attempt(lambda: estimate(correction="bh", dimension="device")),
        "other_q": attempt(lambda: estimate(correction="bh", q=0.3)),
        "with_method": attempt(lambda: estimate(correction="bh", methods=[CUPED])),
        "snapshot_without_inference": attempt(lambda: estimate(inference=None)),
    }


@call(
    "directed.small_arm_boundaries",
    "arms of 49 and 50 units, and of one observed unit, on the encouragement, panel and "
    "warehouse routes",
)
def _directed_small_arm_boundaries() -> Any:
    edges = trim(UNITS, {("US", "control"): 49, ("GB", "treatment"): 50, ("DE", "treatment"): 49})
    three = trim(
        THREE_ARMS,
        {("US", "variant_b"): 50, ("GB", "control"): 50, ("DE", "treatment"): 49},
    )
    sparse = {name: list(values) for name, values in THREE_ARMS.items()}
    seen: dict[tuple[Any, str], int] = {}
    for i, cell in enumerate(zip(THREE_ARMS["country"], THREE_ARMS["arm"], strict=True)):
        seen[cell] = seen.get(cell, 0) + 1
        if cell == ("US", "variant_b") and seen[cell] > 1:
            sparse["revenue"][i] = None
        if cell == ("GB", "treatment") and seen[cell] > 2:
            sparse["revenue"][i] = None
        if cell == ("DE", "variant_b"):
            sparse["revenue"][i] = None
    skipping = [MetricSpec(name="revenue", type="mean", missing="skip")]
    quiet = {"reading": {"backend": None}}
    return {
        "encouragement": encourage(edges, **quiet),
        "encouragement_three_arms": encourage(three, metrics=[REVENUE], **quiet),
        "encouragement_observed_counts": encourage(sparse, metrics=skipping, **quiet),
        "randomized_observed_counts": by_correction(sparse, metrics=skipping, **quiet),
        "panel": analyze_panel(panel(edges), metrics=BOTH, **quiet),
        "definitions": read_warehouse(
            edges, definitions(metrics=("revenue", "converted")), **quiet
        ),
        "points_of_unavailable_rows": [attempt(row.require_lift) for row in _few_unit_rows()],
    }


@call(
    "directed.triggered_summaries",
    "breakout_summaries of one metric under a trigger: one table set per breakout and population",
)
def _directed_triggered_summaries() -> Any:
    declared = definitions(breakouts=("country", "device"), experiment={"trigger": "opened_app"})
    with warehouse(UNITS, declared, trigger=True) as (experiment, reader, _con):
        return _summaries(experiment, reader, metrics=["converted"])


@call(
    "directed.method_lanes",
    "two names for one several-covariate fit; adjusted ratio and conversion cells excluded by "
    "counts or means; a warehouse fit that fails in one segment",
)
def _directed_method_lanes() -> Any:
    again = Method.cuped_multicovariate(name="again", covariates=["pre_revenue", DEVICE])
    adjusted_ratio = MetricSpec(
        name="orders_per_session",
        type="ratio",
        numerator="orders",
        denominator="sessions",
        decision_method=CUPED,
        sensitivity_methods=(Method.unadjusted(),),
        preferred_direction="increase",
    )
    mixed_conversion = MetricSpec(
        name="converted", type="conversion", sensitivity_methods=(CUPED, LINEAR)
    )
    margin = {"guardrails": (ExperimentMetric(metric="orders_per_session", margin_abs=1.0),)}
    few = trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 1})
    zero = {
        **UNITS,
        "sessions": [
            0 if (country, arm) in (("US", "control"), ("GB", "treatment")) else value
            for country, arm, value in zip(
                UNITS["country"], UNITS["arm"], UNITS["sessions"], strict=True
            )
        ],
    }
    by_device = {
        "name": "linear",
        "variance_reduction": "cuped_multicovariate",
        "covariates": [
            {"name": "device", "kind": "categorical", "property": "device", "source": "events"}
        ],
    }
    one_level = {
        **UNITS,
        "device": [
            "mobile" if country == "US" else device
            for country, device in zip(UNITS["country"], UNITS["device"], strict=True)
        ],
    }
    quiet = {"reading": {"backend": None}}
    return {
        "one_fit_two_names": by_correction(
            UNITS,
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    decision_method=LINEAR,
                    sensitivity_methods=(again,),
                )
            ],
            **quiet,
        ),
        "ratio_margin_few_units": by_correction(
            few, metrics=[adjusted_ratio], plan=margin, **quiet
        ),
        "ratio_margin_zero_denominator": by_correction(
            zero, metrics=[adjusted_ratio], plan=margin, **quiet
        ),
        "conversion_few_units": by_correction(few, metrics=[mixed_conversion], **quiet),
        "warehouse_one_level_in_us": read_warehouse(
            one_level,
            definitions(
                metrics=("revenue",),
                plan={"secondaries": [{"metric": "revenue", "decision_method": by_device}]},
                experiment={"n_pre_periods": 14},
            ),
            pre_period=True,
            **quiet,
        ),
    }


def _lost_arms() -> dict[str, dict[str, list[Any]]]:
    """Data in which a CUPED row and an unadjusted row are lost, or kept, for different reasons."""
    cells = list(zip(UNITS["country"], UNITS["pre_revenue"], UNITS["revenue"], strict=True))
    return {
        "one_unit_arms": trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 1}),
        "one_unit_beside_a_live_arm": trim(
            THREE_ARMS,
            {("US", "variant_b"): 1, ("GB", "control"): 1, ("DE", "treatment"): 2},
        ),
        "negative_treatment_mean": _shifted(UNITS, {("GB", "treatment"): -40.0}),
        "negative_control_mean": _shifted(UNITS, {("US", "control"): -40.0}),
        "covariate_explains_everything_in_us": {
            **UNITS,
            "revenue": [2 * pre if country == "US" else value for country, pre, value in cells],
        },
        "constant_in_us": {
            **UNITS,
            "revenue": [20.0 if country == "US" else value for country, _pre, value in cells],
        },
    }


@call(
    "directed.cuped_lost_arms",
    "a CUPED decision or sensitivity row where an arm has one unit, a mean is not positive, or "
    "the covariate explains the outcome: a refused family, an uncoded error, a row left out",
)
def _directed_cuped_lost_arms() -> Any:
    quiet = {"reading": {"backend": None}}
    decision = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=CUPED,
        sensitivity_methods=(Method.unadjusted(),),
    )
    sensitivity = MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))
    out = {}
    for name, columns in _lost_arms().items():
        out[f"{name}:decision"] = by_correction(columns, metrics=[decision], **quiet)
        out[f"{name}:sensitivity"] = by_correction(columns, metrics=[sensitivity], **quiet)
    few = trim(UNITS, {("US", "control"): 1, ("GB", "treatment"): 1})
    cells = zip(UNITS["country"], UNITS["arm"], UNITS["converted"], strict=True)
    none_in_gb = {
        **UNITS,
        "converted": [0 if (c, a) == ("GB", "treatment") else v for c, a, v in cells],
    }
    for name, columns in (("one_unit_arms", few), ("no_conversions", none_in_gb)):
        for kind, others in (("alone", ()), ("beside_unadjusted", (Method.unadjusted(),))):
            metric = MetricSpec(
                name="converted",
                type="conversion",
                decision_method=CUPED,
                sensitivity_methods=others,
            )
            out[f"{name}:conversion_{kind}"] = by_correction(columns, metrics=[metric], **quiet)
    return out


@call(
    "directed.dense_conversions",
    "conversions dense enough for the delta method: the route follows the level a segment is "
    "tested at, so a correction or a selection changes the test",
)
def _directed_dense_conversions() -> Any:
    count = 20_000
    rng = np.random.default_rng(4)
    country = [("A", "B")[i % 2] for i in range(count)]
    arm = [("control", "treatment")[(i // 2) % 2] for i in range(count)]
    rate = {("A", "treatment"): 0.34, ("B", "treatment"): 0.302}
    data = {
        "unit": list(range(count)),
        "arm": arm,
        "country": country,
        "converted": [
            int(u < rate.get(cell, 0.3))
            for u, cell in zip(rng.random(count), zip(country, arm, strict=True), strict=True)
        ],
    }
    quiet = {"metrics": [CONVERTED], "reading": {"backend": None}}
    return {
        "two_sided": by_correction(data, plan={"alpha": 0.2}, **quiet),
        "greater": by_correction(data, plan={"alternative": "greater"}, **quiet),
        "greater_small_q": analyze(
            table(data), plan=multiplicity("bh", 0.01, alternative="greater"), **quiet
        ),
        "less": by_correction(
            {**data, "arm": [{"control": "treatment"}.get(a, "control") for a in arm]},
            plan={"alternative": "less"},
            **quiet,
        ),
    }


@call(
    "directed.arm_order",
    "three arms by path: segment rows list the arms as the segment's units arrive on a "
    "dataframe, and by label on definitions; a windowed panel has no fixed order",
)
def _directed_arm_order() -> Any:
    quiet = {"reading": {"backend": None}}
    windowed = MetricSpec(name="revenue", type="mean", window_days=2)
    experiment, reader = from_frame(
        table(panel(THREE_ARMS)),
        shape="panel",
        unit="unit",
        group="arm",
        control="control",
        date="day",
        exposure_date="exposure",
        metrics=[windowed],
        breakouts=["country"],
    )
    with reader:
        result = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,))
        rows = result.readout(ALL_SEGMENTS)
    return {
        "panel": analyze_panel(panel(THREE_ARMS), metrics=[REVENUE], **quiet),
        "definitions": read_warehouse(THREE_ARMS, definitions(metrics=("revenue",)), **quiet),
        "unit_day_artifact": read_artifact(THREE_ARMS, definitions(metrics=("revenue",)), **quiet),
        # Their order changes from run to run (an unordered join): recorded sorted.
        "panel_windowed_sorted": sorted(
            (row.dimension_value, row.group_id, row.lift.value, row.n_control, row.n_treat)
            for row in rows
        ),
    }


@call(
    "directed.segment_labels",
    "segment columns of floats, dates, times, numbers, Booleans with gaps, categories and mixed "
    "types on each library: the text each value becomes, and values that fall together",
)
def _directed_segment_labels() -> Any:
    base = units(480, seed=5)
    count = len(base["unit"])
    columns = {
        "floats": [(1.0, 2.5, 1e20)[i % 3] for i in range(count)],
        "floats_with_nan": [(1.0, float("nan"), 2.0)[i % 3] for i in range(count)],
        "dates": [dt.date(2025, 1, 1 + i % 3) for i in range(count)],
        "times": [dt.datetime(2025, 1, 1 + i % 2, 3) for i in range(count)],
        "text_like_missing": [("__null__", None, "a")[i % 3] for i in range(count)],
        "empty_text": [("", "a")[i % 2] for i in range(count)],
        "integers": [(2, 10)[i % 2] for i in range(count)],
        "booleans_with_missing": [(True, False, None)[i % 3] for i in range(count)],
        "upper_and_lower_case": [("b", "B", "a")[i % 3] for i in range(count)],
    }
    options = {"metrics": [REVENUE], "breakouts": ["label"], "reading": {"backend": None}}
    out = {
        f"{name}:{backend}": analyze(table({**base, "label": values}, backend), **options)
        for name, values in columns.items()
        for backend in ("polars", "pandas", "pyarrow")
    }
    mixed = pd.DataFrame(base)
    mixed["label"] = pd.Series([(1, "1", "a")[i % 3] for i in range(count)], dtype=object)
    out["number_and_its_text:pandas"] = analyze(mixed, **options)
    named = pd.DataFrame(base)
    named["label"] = pd.Categorical(
        [("x", "y")[i % 2] for i in range(count)], categories=["y", "x", "unused"]
    )
    out["categories:pandas"] = analyze(named, **options)
    return out


@call(
    "directed.retention_warehouse",
    "retention by segment from definitions and an artifact with a certified cutoff, so that "
    "cohorts are mature (without one, path.capability_cells has no rows)",
)
def _directed_retention_warehouse() -> Any:
    retention = {
        name: {
            "type": "retention",
            "entity": "user_id",
            "fact": "signup",
            "threshold_days": days,
        }
        for name, days in (("kept", [1, 3]), ("ever", 1))
    }
    bounded = definitions(metrics={"kept": retention["kept"]})
    options = {
        "source_snapshot_evidence": snapshot_evidence(),
        "reading": {"backend": None},
    }
    return {
        "definitions": read_warehouse(UNITS, definitions(metrics=retention), **options),
        "definitions_bounded": read_warehouse(UNITS, bounded, **options),
        "unit_day_artifact": read_artifact(UNITS, bounded, **options),
    }


@call(
    "directed.warehouse_views",
    "a property taken before exposure with values there; an exploratory metric beside a "
    "one-sided plan",
)
def _directed_warehouse_views() -> Any:
    quiet = {"reading": {"backend": None}}
    return {
        "pre_exposure_property": read_warehouse(
            UNITS, definitions(properties={"country": "pre_exposure"}), pre_period=True, **quiet
        ),
        "exploratory_beside_one_sided": read_warehouse(
            UNITS,
            definitions(plan={"primary": "revenue", "alternative": "greater"}),
            reading={"backend": None, "run_options": {"exploratory_metrics": ["converted"]}},
        ),
    }


@call(
    "directed.observed_only",
    "missing=skip by segment on a conversion and a ratio: arms with no observed unit, or one",
)
def _directed_observed_only() -> Any:
    data = {name: list(values) for name, values in THREE_ARMS.items()}
    seen: dict[tuple[Any, str], int] = {}
    for i, cell in enumerate(zip(THREE_ARMS["country"], THREE_ARMS["arm"], strict=True)):
        seen[cell] = seen.get(cell, 0) + 1
        if cell in (("US", "control"), ("GB", "treatment"), ("DE", "variant_b")):
            data["converted"][i] = None
            data["sessions"][i] = None
        if cell == ("GB", "variant_b") and seen[cell] > 1:
            data["converted"][i] = None
            data["orders"][i] = None
    skipping = [
        MetricSpec(name="converted", type="conversion", missing="skip"),
        PER_SESSION.model_copy(update={"missing": "skip"}),
    ]
    return by_correction(data, metrics=skipping, reading={"backend": None})


@call(
    "directed.registered_allocations",
    "registered segments of two metrics and of two treatment arms: the level of one cell under "
    "each correction, with q below and above the metrics' own levels",
)
def _directed_registered_allocations() -> Any:
    data = arrivals()
    data["bought"] = [int(value > 24.0) for value in data["revenue"]]
    data["spend"] = [1.5 * value for value in data["orders"]]
    bought = MetricSpec(name="bought", type="conversion")
    spend = MetricSpec(name="spend", type="mean")
    corrected = {
        "default": {},
        "bonferroni": {"view_multiplicity": MultiplicitySpec(correction="bonferroni")},
        "none": {"view_multiplicity": MultiplicitySpec(correction="none")},
    }
    out: dict[str, Any] = {}
    for name, extra in corrected.items():
        out[f"asymptotic:{name}"] = looks(
            data,
            (400,),
            "asymptotic_mean",
            [REVENUE, spend],
            inference={"expected_decision_sample_size": 800},
            plan={"primary": "revenue", "secondaries": ("spend",), "q": 0.04, **extra},
        )[0]
        out[f"exact:{name}"] = looks(
            data,
            (400,),
            "always_valid",
            [CONVERTED, bought],
            plan={"primary": ("converted", "bought"), "q": 0.9, **extra},
        )[0]
    three = units(400, seed=13, arms=("control", "treatment", "variant_b"), lift=ARRIVALS_LIFT)
    order = sorted(range(400), key=lambda i: (three["exposed"][i], three["unit"][i]))
    out["exact_three_arms:bonferroni"] = looks(
        keep(three, order),
        (400,),
        "always_valid",
        [CONVERTED],
        design=Randomized(
            control_group="control",
            allocation={"control": 1 / 3, "treatment": 1 / 3, "variant_b": 1 / 3},
        ),
        plan={"primary": "converted", **corrected["bonferroni"]},
    )[0]
    return out


@call(
    "directed.which_refusal_wins",
    "requests with two faults: which one breakout declarations and breakout views report",
)
def _directed_which_refusal_wins() -> Any:
    data = {**UNITS, "n": UNITS["country"]}
    absent_metric = [MetricSpec(name="absent", type="mean")]
    declarations = {
        "clusters_and_absent": {"cluster": "team", "breakouts": ["region"]},
        "repeated_and_reserved": {"breakouts": ["n", "n"]},
        "reserved_and_absent": {"breakouts": ["_absent"]},
        "role_and_reserved": {"breakouts": ["unit", "n"]},
        "absent_and_role": {"breakouts": ["region", "unit"]},
        "metric_column_and_absent": {"breakouts": ["revenue", "region"]},
        "absent_metric_and_reserved": {"metrics": absent_metric, "breakouts": ["n"]},
        "absent_control_and_reserved": {"control": "holdout", "breakouts": ["n"]},
        "unknown_primary_and_reserved": {
            "plan": AnalysisPlan(primary="absent"),
            "breakouts": ["n"],
        },
    }
    capped = MetricSpec(
        name="revenue", type="mean", winsorization=Winsorization(upper_percentile=0.95)
    )
    other_capped = MetricSpec(
        name="orders", type="mean", winsorization=Winsorization(upper_percentile=0.95)
    )
    quantile = MetricSpec(name="revenue", type="quantile", quantile=0.5)
    several = Method.cuped_multicovariate(covariates=["pre_revenue", "sessions"])
    adjusted = MetricSpec(
        name="revenue", type="mean", decision_method=several, preferred_direction="increase"
    )
    margin = AnalysisPlan(guardrails=(ExperimentMetric(metric="revenue", margin=0.05),))
    region = View.breakout(segment("region"))
    triggered = View.breakout((), population="triggered")

    def asked(**run_options: Any) -> dict[str, Any]:
        return {"backend": None, "run_options": run_options}

    twice = asked(decision_method=CUPED, sensitivity_methods=[CUPED])
    without_exclusion = Encouragement(
        control_group="control", uptake=increment.UptakeSpec(fact="took_up")
    )
    observational = increment.Observational(
        control_group="control", adjustment=increment.AdjustmentSet(covariates=("pre_revenue",))
    )
    views = {
        "repeated_property_and_capped": {
            "metrics": [capped],
            "view": View.breakout(segment("country", "country")),
        },
        "triggered_and_unknown_metric": {"view": triggered, "reading": asked(metrics=["absent"])},
        "triggered_and_no_breakouts": {"view": triggered, "breakouts": []},
        "population_option_and_capped": {
            "metrics": [capped],
            "reading": asked(population="triggered"),
        },
        "no_breakouts_and_unknown_metric": {
            "breakouts": [],
            "reading": asked(metrics=["absent"]),
        },
        "no_breakouts_and_quantile": {"metrics": [quantile], "breakouts": []},
        "unknown_property_and_undeclared_metric": {
            "view": View.breakout(segment("region"), metrics=(_other_metric(),))
        },
        "unknown_property_and_exploratory": {
            "view": region,
            "reading": asked(exploratory_metrics=["absent"]),
        },
        "unknown_property_and_repeated_method": {"view": region, "reading": twice},
        "unknown_property_and_margin": {"metrics": [adjusted], "plan": margin, "view": region},
        "exploratory_and_unknown_metric": {
            "reading": asked(exploratory_metrics=["absent"], metrics=["absent"])
        },
        "unknown_metric_and_capped": {"metrics": [capped], "reading": asked(metrics=["absent"])},
        "repeated_method_and_capped": {"metrics": [capped], "reading": twice},
        "margin_and_repeated_method": {
            "metrics": [adjusted],
            "plan": margin,
            "reading": asked(sensitivity_methods=[several]),
        },
        "quantile_before_capped": {"metrics": [quantile, other_capped]},
        "observational_and_no_breakouts": {
            "control": None,
            "design": observational,
            "breakouts": [],
        },
        "observational_and_capped": {
            "control": None,
            "design": observational,
            "metrics": [capped],
        },
        "exclusion_and_margin": {
            "control": None,
            "design": without_exclusion,
            "metrics": [
                MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
            ],
            "plan": margin,
        },
    }
    return {
        "declarations": {name: bind_only(data, **faults) for name, faults in declarations.items()},
        "views": {
            name: analyze(table(UNITS), **{"metrics": [REVENUE], "reading": asked(), **faults})
            for name, faults in views.items()
        },
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
