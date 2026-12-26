"""Snapshot of the public behaviour of custom comparisons in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/custom_comparisons_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Each immediately-called lambda in a loop is marked for the linter. Recording,
comparing and the command line are shared with the other reference scripts: ``_record.py``
beside this file.

    python custom_comparisons_old.py write <path.json>   record every call's public output
    python custom_comparisons_old.py compare <path>      recompute and print every difference; exit 1 if any
    python custom_comparisons_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string); a row's ``view_hash`` is one.

Scope: ``run(..., comparisons={metric: [comparison, ...]})`` with user-written
``UnitComparison`` and ``PairwiseComparison`` classes, the rows on ``RunResult.comparisons``
and every refusal on the way. Only public entry points are imported: ``increment``,
``increment.estimators``, ``increment.artifacts``, ``increment.evidence``,
``increment.errors``, ``increment.frame``, ``increment.store`` and ``increment.workflows``;
the warehouse paths run on an in-memory DuckDB database. Inputs are literal or seeded; nothing
touches the network, a clock or a file outside a temporary directory.

Three things are shaped before recording. A refusal is recorded with the error it was chained
from (class, code, context and the notes added to it), because the guide documents the chain.
One refusal's ``reason`` prints a Python set and so varies with the hash seed; it is replaced
by a marker where the set has more than one member. What a comparison was given (control,
treatments, the units frame) is recorded by the comparison classes of this script.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import pickle
import random
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.stats import false_discovery_control, mannwhitneyu, ttest_ind

import increment as inc
from increment import (
    AdjustmentSet,
    AnalysisPlan,
    CupedCovariate,
    Encouragement,
    ExclusionRestriction,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    Observational,
    Randomized,
    RunResult,
    UptakeSpec,
    View,
    Winsorization,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.errors import InvalidRequestError
from increment.estimators import (
    ComparisonResult,
    ComparisonResults,
    ComparisonUnavailable,
    IndependentBernoulliOrder,
    PairwiseComparison,
    SwitchbackAssignment,
    SwitchbackWindow,
    UnitComparison,
)
from increment.evidence import (
    BreakoutIdentity,
    EvidenceExecutionContext,
    EvidenceScope,
    SequentialCaptureRequest,
    evidence_provider,
)
from increment.frame import from_unit_panel
from increment.store import DecisionLog, ParquetResultsStore
from increment.workflows import export_moments, metrics

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Recording helpers: a refusal with its cause, and one run with ``comparisons=``.
# --------------------------------------------------------------------------------------

VARIES = "<varies with the hash seed>"


def failure(error: BaseException, unstable: Sequence[str] = ()) -> dict[str, Any]:
    """A refusal as recorded, with the error it was chained from and that error's notes."""
    refusal = raised(error)
    for key in unstable:
        if key in refusal.get("context", {}):
            refusal["context"][key] = VARIES
    out: dict[str, Any] = {"$raised": refusal}
    cause = error.__cause__
    if cause is not None:
        out["cause"] = {**raised(cause), "notes": list(getattr(cause, "__notes__", ()))}
    return out


def outcome(thunk: Callable[[], Any], unstable: Sequence[str] = ()) -> Any:
    """A sub-result of a call: what the thunk returns, or the refusal and its cause."""
    try:
        return norm(thunk())
    except Exception as error:
        return failure(error, unstable)


def compared(
    experiment: Any,
    reader: Any,
    comparisons: Any,
    *,
    unstable: Sequence[str] = (),
    short: bool = False,
    read: Callable[[Any], Mapping[str, Any]] | None = None,
    **options: Any,
) -> Any:
    """Run with ``comparisons=`` and record the comparison rows, or the refusal.

    ``short`` keeps each row's identifying fields only. ``read(result)`` adds whatever else
    the call reads from the result; the reader is closed afterwards.
    """

    def go() -> dict[str, Any]:
        with reader:
            result = run(experiment, reader, comparisons=comparisons, **options)
            out: dict[str, Any] = {"rows": brief(result) if short else list(result.comparisons)}
            if read is not None:
                out.update(read(result))
            return out

    return outcome(go, unstable)


def brief(result: Any) -> list[str]:
    """One line per comparison row, for calls about order, counts and availability."""
    return [
        f"{row.metric} | {row.comparison} | {row.view} | segment={row.segment} | {row.population}"
        f" | ds={row.ds if row.ds is None else row.ds.isoformat()} | {row.treatment}"
        f" | n={row.n_control}/{row.n_treatment} | estimate={row.estimate!r}"
        f" | p={row.p_value!r} | interval=[{row.lower!r}, {row.upper!r}]@{row.level!r}"
        f" | {row.unavailable_reason} | detail={row.detail}"
        for row in result.comparisons
    ]


def rounded(value: Any) -> Any:
    """A normalised value with every float leaf cut to ten significant digits."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, str) and value.startswith("float:"):
        return f"float:{float(value[6:]):.10g}"
    return value


def builtins_equal(baseline: Any, result: Any, *, exact: bool = True) -> dict[str, Any]:
    """Whether the built-in readout, effects and decisions are those of a run without comparisons.

    A warehouse recomputes its sums on every run and their last digits move, so its two runs
    are compared at ten significant digits (``exact=False``).
    """
    if exact:
        return {
            "readout_equal": norm(baseline.to_frame(backend="polars"))
            == norm(result.to_frame(backend="polars")),
            "effects_equal": baseline.effects == result.effects,
            "decisions_equal": baseline.decisions == result.decisions,
            "baseline_comparisons": len(baseline.comparisons),
        }
    return {
        "readout_close": rounded(norm(baseline.to_frame(backend="polars")))
        == rounded(norm(result.to_frame(backend="polars"))),
        "effects_close": rounded(norm(baseline.effects)) == rounded(norm(result.effects)),
        "baseline_comparisons": len(baseline.comparisons),
    }


# --------------------------------------------------------------------------------------
# Comparisons: the guide's three classes as written there, and recorders of what a run passes.
# --------------------------------------------------------------------------------------


class MannWhitney(PairwiseComparison):
    def compare(self, treatment, control):
        if min(len(treatment), len(control)) < 2:
            return ComparisonUnavailable("fewer than two units in an arm")
        u, p = mannwhitneyu(treatment, control, alternative="two-sided")
        return ComparisonResult(
            estimate=float(u / (len(treatment) * len(control))),
            p_value=float(p),
        )


class WelchDifference(PairwiseComparison):
    def compare(self, treatment, control):
        if min(len(treatment), len(control)) < 2:
            return ComparisonUnavailable("fewer than two units in an arm")
        test = ttest_ind(treatment, control, equal_var=False)
        interval = test.confidence_interval(0.95)
        return ComparisonResult(
            estimate=float(treatment.mean() - control.mean()),
            p_value=float(test.pvalue),
            lower=float(interval.low),
            upper=float(interval.high),
            level=0.95,
        )


class SortedWelch(WelchDifference):
    """The guide's Welch test on sorted arrays, so its last digits do not depend on row order."""

    def compare(self, treatment, control):
        return super().compare(np.sort(treatment), np.sort(control))


class MeanDifferenceFromControl(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        arrays = {
            arm: units.filter(nw.col("group_id") == arm)["value"].to_numpy()
            for arm in (control, *treatments)
        }
        return {
            treatment: ComparisonResult(
                estimate=float(arrays[treatment].mean() - arrays[control].mean())
            )
            for treatment in treatments
        }


class Fixed(UnitComparison):
    """Returns ``make(arm)`` for every treatment; ``name`` and ``grains`` are set when given."""

    def __init__(
        self,
        make: Callable[[str], Any] | None = None,
        *,
        name: Any = None,
        grains: Any = None,
    ) -> None:
        self.make = make or (lambda arm: ComparisonResult(estimate=0.5, p_value=0.2))
        if name is not None:
            self.name = name
        if grains is not None:
            self.grains = grains

    def evaluate(self, units, *, control, treatments):
        return {arm: self.make(arm) for arm in treatments}


class Seen(UnitComparison):
    """Records each ``evaluate`` call: the arms and the units frame, in the order given."""

    def __init__(self, *, name: Any = None, grains: Any = None, by_unit: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.by_unit = by_unit
        if name is not None:
            self.name = name
        if grains is not None:
            self.grains = grains

    def evaluate(self, units, *, control, treatments):
        table = units.to_native()
        rows = table.to_pylist()
        if self.by_unit:
            rows.sort(key=lambda row: row["unit_id"])
        self.calls.append(
            {
                "control": control,
                "treatments": treatments,
                "frame": f"{type(units).__module__}.{type(units).__name__}",
                "native": f"{type(table).__module__}.{type(table).__name__}",
                "schema": [(field.name, str(field.type)) for field in table.schema],
                "units": rows,
            }
        )
        return {arm: ComparisonResult(estimate=float(len(self.calls))) for arm in treatments}


class PairSeen(PairwiseComparison):
    """Records each ``compare`` call's two arrays as given."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def compare(self, treatment, control):
        self.calls.append(
            {
                "treatment": treatment,
                "control": control,
                "types": (type(treatment).__name__, type(control).__name__),
                "ndim": (treatment.ndim, control.ndim),
                "writeable": (treatment.flags.writeable, control.flags.writeable),
            }
        )
        return ComparisonResult(estimate=float(treatment.sum() - control.sum()))


# --------------------------------------------------------------------------------------
# Inputs: one seeded set of units, laid out as a panel, a summary and warehouse events.
# --------------------------------------------------------------------------------------

START = date(2026, 1, 1)
ARMS = ("C", "B", "A")  # declared allocation order; the sorted order is A, B, C


def study_units(
    seed: int = 1225, *, per_arm: int = 6, days: int = 3, arms: Sequence[str] = ARMS
) -> list[dict[str, Any]]:
    """Seeded units: arm, whole-number orders per day (ties and zeros), a covariate, a region.

    Orders are whole numbers, so every sum over days or units is exact in any order. The last
    control unit and the first two of ``A`` never order, so the conversion differs by arm.
    """
    rng = random.Random(seed)
    lift = {"C": 0, "B": 2, "A": 0}
    out = []
    for arm in arms:
        for index in range(per_arm):
            never = (arm == "C" and index == per_arm - 1) or (arm == "A" and index < 2)
            out.append(
                {
                    "unit": f"{arm.lower()}{index + 1}",
                    "arm": arm,
                    "orders": tuple(
                        float(rng.choice((0, 0, 1, 2, 3, 5)) + lift.get(arm, 1) * rng.randint(0, 1))
                        * (not never)
                        for _ in range(days)
                    ),
                    "prior": float(rng.randint(0, 5)),
                    "region": ("east", "west")[index % 2],
                    "exposed": 0,
                }
            )
    return out


UNITS = study_units()


def panel_rows(units: Sequence[Mapping[str, Any]] = UNITS) -> list[dict[str, Any]]:
    """One row per unit and day from its exposure day on; ``paid`` marks the first paying day."""
    return [
        {
            "unit": unit["unit"],
            "arm": unit["arm"],
            "ds": START + timedelta(days=day),
            "exposed_on": START + timedelta(days=unit["exposed"]),
            "orders": value,
            "paid": float(value > 0 and not any(unit["orders"][unit["exposed"] : day])),
            "revenue": 2.5 * value,
            "prior_orders": unit["prior"],
            "region": unit["region"],
            "cluster_id": f"{unit['arm']}-{unit['region']}",
        }
        for unit in units
        for day, value in enumerate(unit["orders"])
        if day >= unit["exposed"]
    ]


def summary_rows(units: Sequence[Mapping[str, Any]] = UNITS) -> list[dict[str, Any]]:
    """One row per unit: its whole-window totals."""
    return [
        {
            "unit": unit["unit"],
            "arm": unit["arm"],
            "orders": sum(unit["orders"][unit["exposed"] :]),
            "paid": float(any(value > 0 for value in unit["orders"][unit["exposed"] :])),
            "revenue": 2.5 * sum(unit["orders"][unit["exposed"] :]),
            "prior_orders": unit["prior"],
            "region": unit["region"],
            "cluster_id": f"{unit['arm']}-{unit['region']}",
        }
        for unit in units
    ]


def event_rows(
    units: Sequence[Mapping[str, Any]] = UNITS, *, triggered: Callable[[int], bool] | None = None
) -> list[dict[str, Any]]:
    """Warehouse events of the same units: one assignment, then a purchase per day with orders."""
    rows: list[dict[str, Any]] = []
    for index, unit in enumerate(units):
        day = datetime(2026, 1, 1) + timedelta(days=unit["exposed"])
        shared = {"user_id": unit["unit"], "region": unit["region"]}
        rows.append(
            {**shared, "ts": day.replace(hour=9), "event": "assignment", "group_id": unit["arm"]}
        )
        if triggered is not None and triggered(index):
            rows.append(
                {**shared, "ts": day.replace(hour=10), "event": "trigger", "group_id": unit["arm"]}
            )
        for offset, value in enumerate(unit["orders"]):
            if value and offset >= unit["exposed"]:
                rows.append(
                    {
                        **shared,
                        "ts": datetime(2026, 1, 1, 12) + timedelta(days=offset),
                        "event": "purchase",
                        "group_id": None,
                        "orders": value,
                    }
                )
    return [{"orders": None, **row} for row in rows]


def table(rows: Sequence[Mapping[str, Any]], library: str = "pyarrow") -> Any:
    """The rows as a dataframe of the named library."""
    if library == "pyarrow":
        return pa.Table.from_pylist(list(rows))
    if library == "polars":
        return pl.DataFrame(list(rows))
    if library == "polars-lazy":
        return pl.DataFrame(list(rows)).lazy()
    assert library == "pandas", library
    frame = pd.DataFrame(list(rows))
    for column in ("ds", "exposed_on"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    return frame


ORDERS = MetricSpec(name="orders", missing="zero")
PAID = MetricSpec(name="paid", type="conversion", missing="zero")
REVENUE = MetricSpec(name="revenue", missing="zero")
THREE_ARMS = Randomized(control_group="C", allocation={"C": 1, "B": 1, "A": 1})
DAILY, ASOF, OVERALL = View.daily(), View.asof(), View.overall()
REGION = (BreakoutIdentity("region", None),)


def panel(
    rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    library: str = "pyarrow",
    views: Sequence[Any] = (),
    metrics: Sequence[Any] = (ORDERS, PAID),
    design: Any = THREE_ARMS,
    **binding: Any,
) -> tuple[Any, Any]:
    """``from_frame(shape="panel")`` over the rows, with ``views`` added to the experiment."""
    options = {
        "unit": "unit",
        "group": "arm",
        "date": "ds",
        "exposure_date": "exposed_on",
        "design": design,
        "metrics": list(metrics),
        **binding,
    }
    experiment, reader = from_frame(
        table(panel_rows() if rows is None else rows, library), shape="panel", **options
    )
    return (experiment.with_views(*views) if views else experiment), reader


def summary(
    rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    library: str = "pyarrow",
    metrics: Sequence[Any] = (ORDERS, PAID),
    design: Any = THREE_ARMS,
    **binding: Any,
) -> tuple[Any, Any]:
    """``from_frame(shape="summary")`` over the rows."""
    options = {
        "unit": "unit",
        "group": "arm",
        "design": design,
        "metrics": list(metrics),
        **binding,
    }
    return from_frame(
        table(summary_rows() if rows is None else rows, library), shape="summary", **options
    )


def small(values: Mapping[str, Sequence[Any]] | None = None, **binding: Any) -> tuple[Any, Any]:
    """A summary of a few literal units per arm: ``{arm: orders values}``, control ``C``."""
    values = values or {"C": (1.0, 2.0, 4.0), "T": (3.0, 5.0, 8.0)}
    rows = [
        {"unit": f"{arm.lower()}{index + 1}", "arm": arm, "orders": value}
        for arm, arm_values in values.items()
        for index, value in enumerate(arm_values)
    ]
    options = {"unit": "unit", "group": "arm", "control": "C", "metrics": [ORDERS], **binding}
    return from_frame(pa.Table.from_pylist(rows), shape="summary", **options)


EVIDENCE = datetime(2026, 2, 1, tzinfo=UTC)


def definitions(
    *,
    window_days: int | None = None,
    trigger: bool = False,
    breakouts: bool = False,
    extra: Sequence[Mapping[str, Any]] = (),
    plan: Mapping[str, Any] | None = None,
    days: int = 3,
    allocation: bool = True,
) -> dict[str, Any]:
    """Warehouse definitions of the same experiment: mean ``orders`` and conversion ``paid``."""
    facts = [{"name": "assignment", "column": None}, {"name": "purchase", "column": "orders"}]
    exposures = [{"name": "assignment", "fact": "assignment"}]
    experiment: dict[str, Any] = {
        "name": "exp",
        "exposure": "assignment",
        "unit": "user_id",
        "start": START.isoformat(),
        "end": (START + timedelta(days=days)).isoformat(),
        "control_group": "C",
        "allocation": {"C": 1, "B": 1, "A": 1},
        "plan": dict(plan or {"primary": "orders", "secondaries": ["paid"]}),
    }
    if not allocation:
        del experiment["allocation"]
    if trigger:
        facts.append({"name": "trigger", "column": None})
        exposures.append({"name": "trigger", "fact": "trigger"})
        experiment["trigger"] = "trigger"
    if breakouts:
        experiment["breakouts"] = [{"property": "region"}]
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM raw_events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": facts,
                "properties": [
                    {"name": "region", "column": "region", "dtype": "string", "as_of": "static"}
                ],
            }
        ],
        "exposures": exposures,
        "metrics": [
            {
                "type": "mean",
                "name": "orders",
                "entity": "user_id",
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": window_days,
            },
            {
                "type": "conversion",
                "name": "paid",
                "entity": "user_id",
                "fact": "purchase",
                "window_days": window_days,
            },
            *extra,
        ],
        "experiments": [experiment],
    }


@contextmanager
def warehouse(
    events: Sequence[Mapping[str, Any]] | None = None,
    *,
    binding: Mapping[str, Any] | None = None,
    **declared: Any,
) -> Iterator[tuple[Any, Any, Any]]:
    """``from_definitions`` on an in-memory DuckDB database: experiment, reader, connection.

    ``declared`` goes to the definitions and ``binding`` to ``from_definitions``.
    """
    with TemporaryDirectory() as directory:
        path = Path(directory) / "definitions.yaml"
        path.write_text(yaml.safe_dump(definitions(**declared), sort_keys=False), encoding="utf-8")
        con = ibis.duckdb.connect()
        try:
            con.create_table("raw_events", obj=pa.Table.from_pylist(list(events or event_rows())))
            experiment, reader = from_definitions(
                path,
                con,
                experiment_name="exp",
                store="none",
                source_snapshot_evidence=SourceSnapshotEvidence(EVIDENCE, {"events": EVIDENCE}),
                **dict(binding or {}),
            )
            with reader:
                yield experiment, reader, con
        finally:
            con.disconnect()


def published(experiment: Any, reader: Any, con: Any) -> tuple[Any, Any]:
    """Publish the definitions experiment as a unit-day artifact and reopen it from the store."""
    context = artifact_context(experiment, reader)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    extensions = [entry.request for entry in unit_day_artifact_extension_catalog(context)]
    reference = publish_unit_day_artifact(experiment, reader, store, extensions=extensions)
    return from_unit_day_artifact(store, reference, expected_context=context)


def rows_of(result: Any) -> dict[str, Any]:
    return {"rows": list(result.comparisons)}


# --------------------------------------------------------------------------------------
# guide.*: every example of docs/guides/custom-comparisons.md, as written there
# --------------------------------------------------------------------------------------


def guide_table() -> pa.Table:
    return pa.table(
        {
            "unit": ["c1", "c2", "t1", "t2"],
            "arm": ["control", "control", "treatment", "treatment"],
            "day": ["2026-01-01"] * 4,
            "orders": [1.0, 2.0, 3.0, 5.0],
        }
    )


def guide_binding() -> tuple[Any, Any]:
    experiment, reader = inc.from_frame(
        guide_table(),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        control="control",
        exposure_date="day",
        metrics=[inc.MetricSpec(name="orders", missing="zero")],
    )
    return experiment.with_views(inc.View.daily(), inc.View.asof()), reader


@call("guide.check_before_run", "guide: compare() called directly; a one-unit arm is unavailable")
def _guide_check_before_run() -> Any:
    comparison, welch = MannWhitney(), WelchDifference()
    return {
        "available": attempt(
            lambda: comparison.compare(np.array([3.0, 5.0]), np.array([1.0, 2.0]))
        ),
        "unavailable": attempt(lambda: comparison.compare(np.array([3.0]), np.array([1.0, 2.0]))),
        "welch": attempt(lambda: welch.compare(np.array([3.0, 5.0]), np.array([1.0, 2.0]))),
        "welch_unavailable": attempt(lambda: welch.compare(np.array([3.0, 5.0]), np.array([1.0]))),
    }


@call("guide.name_and_grains", "guide: name defaults to the class name, grains to all three")
def _guide_name_and_grains() -> Any:
    class TotalOnly(MannWhitney):
        grains = frozenset({"total"})

    return {
        "name": MannWhitney().name,
        "grains": MannWhitney().grains,
        "total_only_name": TotalOnly().name,
        "total_only_grains": TotalOnly().grains,
    }


@call("guide.run_panel", "guide: MannWhitney on a panel with daily and as-of views; to_frame()")
def _guide_run_panel() -> Any:
    experiment, reader = guide_binding()

    def read(result: Any) -> dict[str, Any]:
        rows = result.comparisons.to_frame()
        return {
            "frame_type": f"{type(rows).__module__}.{type(rows).__name__}",
            "frame": rows,
            "frame_schema": [(field.name, str(field.type)) for field in rows.schema],
            "length": len(result.comparisons),
            "repr": repr(result.comparisons),
            "result_repr_line": [
                line for line in repr(result).splitlines() if line.startswith("Custom comparisons")
            ],
        }

    return compared(experiment, reader, {"orders": [MannWhitney()]}, read=read)


@call("guide.welch_panel", "guide: WelchDifference (estimate, interval, level, p) on the panel")
def _guide_welch_panel() -> Any:
    experiment, reader = guide_binding()
    return compared(experiment, reader, {"orders": [WelchDifference()]})


def compare_warehouse(warehouse_experiment, warehouse_reader, comparison):
    return inc.run(
        warehouse_experiment,
        warehouse_reader,
        comparisons={"orders": [comparison]},
    )


@call("guide.warehouse_definitions", "guide: the same instance on a from_definitions experiment")
def _guide_warehouse_definitions() -> Any:
    comparison = MannWhitney()
    experiment, reader = guide_binding()
    with reader:
        frame_rows = list(run(experiment, reader, comparisons={"orders": [comparison]}).comparisons)
    with warehouse() as (experiment, reader, _con):
        result = outcome(lambda: rows_of(compare_warehouse(experiment, reader, comparison)))
    return {"frame": frame_rows, "warehouse": result}


@call("guide.warehouse_artifact", "guide: the same instance on a from_unit_day_artifact experiment")
def _guide_warehouse_artifact() -> Any:
    comparison = MannWhitney()
    with warehouse() as (experiment, reader, con):
        adopted, adopted_reader = published(experiment, reader, con)
        with adopted_reader:
            return outcome(lambda: rows_of(compare_warehouse(adopted, adopted_reader, comparison)))


@call("guide.units_frame", "guide: the units frame is Arrow-backed; to_native, to_numpy, to_pandas")
def _guide_units_frame() -> Any:
    seen: dict[str, Any] = {}

    class Inspect(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            native = units.to_native()
            as_pandas = units.to_pandas()
            seen.update(
                columns=units.columns,
                native=f"{type(native).__module__}.{type(native).__name__}",
                pandas=type(as_pandas).__name__,
                pandas_columns=list(as_pandas.columns),
                arrays={
                    arm: units.filter(nw.col("group_id") == arm)["value"].to_numpy()
                    for arm in (control, *treatments)
                },
            )
            return {arm: ComparisonResult(estimate=0.0) for arm in treatments}

    experiment, reader = guide_binding()
    recorded = compared(experiment, reader, {"orders": [Inspect()]}, views=(OVERALL,))
    return {"run": recorded, "seen": seen}


@call("guide.several_metrics", "guide: a comprehension asks the same comparison of two metrics")
def _guide_several_metrics() -> Any:
    comparisons = {metric: [MannWhitney()] for metric in ("orders", "revenue")}
    experiment, reader = panel(metrics=(ORDERS, REVENUE))
    return compared(experiment, reader, comparisons)


@call(
    "guide.all_arms", "guide: UnitComparison.evaluate gets every arm; mean difference from control"
)
def _guide_all_arms() -> Any:
    experiment, reader = panel(views=(DAILY, ASOF))
    return compared(experiment, reader, {"orders": [MeanDifferenceFromControl()]})


def adjust_total_rows(comparison_rows):
    p_values = [
        row.p_value for row in comparison_rows if row.view == "total" and row.p_value is not None
    ]
    return false_discovery_control(p_values, method="bh")


@call("guide.adjust_total_rows", "guide: Benjamini-Hochberg over the total rows' nominal p-values")
def _guide_adjust_total_rows() -> Any:
    experiment, reader = panel(views=(DAILY,), metrics=(ORDERS, REVENUE, PAID))
    comparisons = {metric: [MannWhitney(), WelchDifference()] for metric in ("orders", "revenue")}
    with reader:
        result = run(experiment, reader, comparisons=comparisons)
    return {
        "adjusted": adjust_total_rows(result.comparisons),
        "nominal": [row.p_value for row in result.comparisons if row.view == "total"],
        "statuses": sorted({row.multiplicity_status for row in result.comparisons}),
        "notes": sorted({(row.view, row.notes) for row in result.comparisons}, key=str),
    }


@call(
    "guide.single_view_capture",
    "guide: one selected view; the built-in readout is the one of a run without comparisons",
)
def _guide_single_view_capture() -> Any:
    experiment, reader = panel(views=(DAILY, ASOF))
    out: dict[str, Any] = {}
    with reader:
        for name, views in (("overall", (OVERALL,)), ("daily", (DAILY,)), ("all", None)):
            baseline = run(experiment, reader, views=views, run_id="same")
            result = run(
                experiment,
                reader,
                views=views,
                run_id="same",
                comparisons={"orders": [MannWhitney()]},
            )
            out[name] = {"rows": brief(result), **builtins_equal(baseline, result)}
    return out


@call(
    "guide.store_builtins_only",
    "guide: three saved runs; store and decision log receive built-in readouts only",
)
def _guide_store_builtins_only() -> Any:
    experiment, reader = panel(plan=AnalysisPlan(primary="orders", secondaries=("paid",)))
    out: dict[str, Any] = {}
    with reader, TemporaryDirectory() as directory:
        store, log = ParquetResultsStore(Path(directory) / "compared"), DecisionLog()
        plain_store, plain_log = ParquetResultsStore(Path(directory) / "plain"), DecisionLog()
        for step in ("first", "second", "third"):
            result = run(
                experiment,
                reader,
                run_id=step,
                comparisons={"orders": [MannWhitney()]},
                results_store=store,
                decision_log=log,
            )
            baseline = run(
                experiment, reader, run_id=step, results_store=plain_store, decision_log=plain_log
            )
            handle = store.open_run(
                result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
            )
            restored = RunResult.from_handle(handle, registration=experiment.registration)
            out[step] = {
                "comparison_rows": len(result.comparisons),
                "restored_comparison_rows": len(restored.comparisons),
                "restored_decisions_equal": restored.decisions == result.decisions,
                "restored_frame_equal": norm(restored.to_frame(backend="polars"))
                == norm(result.to_frame(backend="polars")),
                "events_logged": len(log.events),
                "events_logged_without": len(plain_log.events),
                **builtins_equal(baseline, result),
            }
        out["resaved"] = outcome(
            lambda: len(
                run(
                    experiment,
                    reader,
                    run_id="first",
                    comparisons={"orders": [WelchDifference()]},
                    results_store=store,
                ).comparisons
            )
        )
    return out


# --------------------------------------------------------------------------------------
# options.*: name, grains, the fields of a result, several comparisons, to_frame
# --------------------------------------------------------------------------------------


def one(comparison: Any, **options: Any) -> Any:
    """One comparison of ``orders`` on the small summary: its name as read, then the run."""
    recorded = compared(*small(), {"orders": [comparison]}, short=True, **options)
    return {"name": attempt(lambda: comparison.name), "run": recorded}


@call(
    "options.name",
    "name: class default, class attribute, instance attribute, property, inherited; invalid refused",
)
def _options_name() -> Any:
    class ClassNamed(Fixed):
        name = "class-name"

    class Inherited(ClassNamed):
        pass

    class PropertyNamed(Fixed):
        @property
        def name(self):
            return "property-name"

    class NoneNamed(Fixed):
        name = None

    class EmptyNamed(Fixed):
        name = ""

    class NumberNamed(Fixed):
        name = 7

    cleared = Fixed()
    cleared.name = None
    return {
        "default": one(Fixed()),
        "class": one(ClassNamed()),
        "inherited": one(Inherited()),
        "instance": one(Fixed(name="instance-name")),
        "instance_over_class": one(ClassNamed(name="instance-name")),
        "property": one(PropertyNamed()),
        "class_none": one(NoneNamed()),
        "instance_none": one(cleared),
        "class_empty": one(EmptyNamed()),
        "instance_empty": one(Fixed(name="")),
        "class_number": one(NumberNamed()),
        "instance_bytes": one(Fixed(name=b"bytes")),
        "blank": one(Fixed(name=" ")),
        "unicode": one(Fixed(name="médiane ✓")),
    }


GRAIN_SETS: tuple[tuple[str, Any], ...] = (
    ("total", frozenset({"total"})),
    ("daily", frozenset({"daily"})),
    ("asof", frozenset({"asof"})),
    ("total_daily", frozenset({"total", "daily"})),
    ("total_asof", frozenset({"total", "asof"})),
    ("daily_asof", frozenset({"daily", "asof"})),
    ("all", frozenset({"total", "daily", "asof"})),
    ("mutable_set", {"total", "asof"}),
    ("empty", frozenset()),
    ("unknown", frozenset({"hourly"})),
    ("breakout", frozenset({"total", "breakout"})),
    ("list", ["total"]),
    ("tuple", ("total",)),
    ("text", "total"),
    ("number_member", frozenset({1})),
    ("none", None),
)


@call(
    "options.grains",
    "grains: every subset on total, daily and as-of views; empty, unknown and non-set refused",
)
def _options_grains() -> Any:
    out: dict[str, Any] = {}
    for name, grains in GRAIN_SETS:
        comparison = Fixed()
        comparison.grains = grains
        out[name] = compared(*panel(views=(DAILY, ASOF)), {"orders": [comparison]}, short=True)
    return out


def up(value: float) -> float:
    return math.nextafter(value, math.inf)


def down(value: float) -> float:
    return math.nextafter(value, -math.inf)


def result_cases() -> dict[str, Callable[[], Any]]:
    """Results a comparison may return, by name: every field at, inside and outside its range."""
    r = ComparisonResult
    cases: dict[str, Callable[[], Any]] = {
        "estimate_only": lambda: r(estimate=1.5),
        "p_only": lambda: r(p_value=0.25),
        "nothing": lambda: r(),
        "interval_only": lambda: r(lower=0.0, upper=1.0, level=0.9),
        "p_and_interval": lambda: r(p_value=0.5, lower=0.0, upper=1.0, level=0.9),
        "everything": lambda: r(estimate=0.5, p_value=0.5, lower=0.0, upper=1.0, level=0.9),
        "p_zero": lambda: r(p_value=0.0),
        "p_negative_zero": lambda: r(p_value=-0.0),
        "p_smallest": lambda: r(p_value=5e-324),
        "p_one": lambda: r(p_value=1.0),
        "p_below_zero": lambda: r(p_value=-5e-324),
        "p_above_one": lambda: r(p_value=up(1.0)),
        "p_two": lambda: r(estimate=1.0, p_value=2.0),
        "level_typical": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=0.95),
        "level_smallest": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=5e-324),
        "level_largest": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=down(1.0)),
        "level_zero": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=0.0),
        "level_one": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=1.0),
        "level_negative": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=-0.1),
        "level_percent": lambda: r(estimate=0.5, lower=0.0, upper=1.0, level=95),
        "interval_point": lambda: r(estimate=2.0, lower=2.0, upper=2.0, level=0.9),
        "interval_reversed": lambda: r(estimate=2.0, lower=up(2.0), upper=2.0, level=0.9),
        "interval_reversed_no_estimate": lambda: r(p_value=0.5, lower=1.0, upper=0.0, level=0.9),
        "estimate_at_lower": lambda: r(estimate=0.0, lower=0.0, upper=1.0, level=0.9),
        "estimate_at_upper": lambda: r(estimate=1.0, lower=0.0, upper=1.0, level=0.9),
        "estimate_below_lower": lambda: r(estimate=down(0.0), lower=0.0, upper=1.0, level=0.9),
        "estimate_above_upper": lambda: r(estimate=up(1.0), lower=0.0, upper=1.0, level=0.9),
        "lower_alone": lambda: r(estimate=0.5, lower=0.0),
        "upper_alone": lambda: r(estimate=0.5, upper=1.0),
        "level_alone": lambda: r(estimate=0.5, level=0.9),
        "bounds_without_level": lambda: r(estimate=0.5, lower=0.0, upper=1.0),
        "lower_and_level": lambda: r(estimate=0.5, lower=0.0, level=0.9),
        "upper_and_level": lambda: r(estimate=0.5, upper=1.0, level=0.9),
        "estimate_huge": lambda: r(estimate=1.7976931348623157e308),
        "estimate_tiny": lambda: r(estimate=-5e-324),
        "integer_fields": lambda: r(estimate=1, p_value=1, lower=0, upper=2, level=0.5),
        "numpy_fields": lambda: r(estimate=np.float64(1.25), p_value=np.float32(0.5)),
        "numpy_integer": lambda: r(estimate=np.int64(3)),
        "fraction": lambda: r(estimate=Fraction(1, 3)),
        "big_integer": lambda: r(estimate=2**53 + 1),
        "integer_overflow": lambda: r(estimate=10**400),
        "decimal": lambda: r(estimate=Decimal("1.5")),
        "boolean": lambda: r(estimate=True),
        "numpy_boolean": lambda: r(estimate=np.bool_(True)),
        "text": lambda: r(estimate="1.5"),
        "complex": lambda: r(estimate=1 + 0j),
        "p_text": lambda: r(estimate=1.0, p_value="0.5"),
        "level_boolean": lambda: r(estimate=1.0, lower=0.0, upper=2.0, level=True),
        "unavailable": lambda: ComparisonUnavailable("the author's reason"),
        "unavailable_blank": lambda: ComparisonUnavailable(" "),
        "unavailable_empty": lambda: ComparisonUnavailable(""),
        "unavailable_number": lambda: ComparisonUnavailable(3),
        "unavailable_none": lambda: ComparisonUnavailable(None),
        "not_a_result": lambda: 0.5,
        "none": lambda: None,
        "mapping": lambda: {"estimate": 0.5},
    }
    for name, value in (("nan", math.nan), ("inf", math.inf), ("minus_inf", -math.inf)):
        for field in ("estimate", "p_value", "lower", "upper", "level"):
            given = {"estimate": 0.5, "p_value": 0.5, "lower": 0.0, "upper": 1.0, "level": 0.9}
            cases[f"{field}_{name}"] = lambda given=given, field=field, value=value: r(
                **{**given, field: value}
            )
    cases["nan_before_range"] = lambda: r(estimate=math.nan, p_value=2.0)
    cases["nan_before_partial_interval"] = lambda: r(p_value=math.nan, lower=1.0)
    cases["nan_before_nothing_else"] = lambda: r(estimate=math.nan)
    return cases


@call(
    "options.result_holders",
    "ComparisonResult and ComparisonUnavailable built directly: accepted types, refused types",
)
def _options_result_holders() -> Any:
    return {name: outcome(make) for name, make in result_cases().items()}


@call(
    "options.result_values",
    "each result returned from evaluate in a run: kept, made unavailable, or refused with its cause",
)
def _options_result_values() -> Any:
    out: dict[str, Any] = {}
    for name, make in result_cases().items():
        comparison = Fixed(lambda arm, make=make: make())
        out[name] = compared(*small(), {"orders": [comparison]})
    return out


@call(
    "options.result_values_pairwise",
    "the same results returned from PairwiseComparison.compare: the cause carries the pair's note",
)
def _options_result_values_pairwise() -> Any:
    out: dict[str, Any] = {}
    cases = result_cases()
    for name in (
        "everything",
        "nothing",
        "p_two",
        "estimate_nan",
        "text",
        "unavailable",
        "unavailable_empty",
        "unavailable_number",
        "not_a_result",
        "none",
    ):

        class Returning(PairwiseComparison):
            make = staticmethod(cases[name])

            def compare(self, treatment, control):
                return self.make()

        out[name] = compared(*small(), {"orders": [Returning()]})
    return out


@call(
    "options.several_comparisons",
    "several comparisons and metrics: rows follow declared metrics, then the request's order",
)
def _options_several_comparisons() -> Any:
    shared = MannWhitney()
    first, second = Fixed(name="first"), Fixed(name="second")
    requests: dict[str, Any] = {
        "two_per_metric": {"orders": [first, second], "paid": [second, first]},
        "request_reverses_declaration": {"paid": [first], "orders": [first]},
        "shared_instance": {"orders": [shared], "paid": [shared]},
        "tuple": {"orders": (first, second)},
        "generator": {"orders": (item for item in (second, first))},
        "mapping_of_comparisons": {"orders": {first: 1, second: 2}},
        "set_of_one": {"orders": {first}},
        "same_class_twice": {"orders": [MannWhitney(), MannWhitney()]},
        "same_instance_twice": {"orders": [first, first]},
        "same_name_two_classes": {"orders": [Fixed(name="MannWhitney"), MannWhitney()]},
    }
    return {
        name: compared(*panel(views=(DAILY,)), request, short=True)
        for name, request in requests.items()
    }


def framed(frame: Any) -> dict[str, Any]:
    return {
        "type": f"{type(frame).__module__.split('.')[0]}.{type(frame).__name__}",
        "frame": frame,
    }


@call(
    "options.to_frame",
    "ComparisonResults.to_frame: each backend, the default, an unknown name, and no rows",
)
def _options_to_frame() -> Any:
    experiment, reader = panel(views=(DAILY,))
    with reader:
        result = run(
            experiment, reader, comparisons={"orders": [WelchDifference(), Fixed(grains={"total"})]}
        )
        without = run(experiment, reader)
    out: dict[str, Any] = {}
    as_polars = norm(result.comparisons.to_frame(backend="polars"))
    for backend in ("polars", "pandas", "pyarrow", None, "bogus", "POLARS", 3):
        key = str(backend)

        def made(backend: Any = backend) -> dict[str, Any]:
            frame = framed(result.comparisons.to_frame(backend=backend))
            if backend in ("polars", "pandas", "pyarrow"):
                return frame
            return {"type": frame["type"], "equals_polars_frame": norm(frame["frame"]) == as_polars}

        def empty(backend: Any = backend) -> dict[str, Any]:
            frame = ComparisonResults(()).to_frame(backend=backend)
            return {"type": framed(frame)["type"], "columns": list(norm(frame)["$columns"])}

        out[key] = outcome(made)
        out[f"empty:{key}"] = outcome(empty)
    out["positional"] = outcome(lambda: framed(result.comparisons.to_frame("polars"))["type"])
    out["no_request"] = {
        "length": len(without.comparisons),
        "frame": outcome(lambda: framed(without.comparisons.to_frame())),
        "polars_schema": [
            (name, str(kind))
            for name, kind in without.comparisons.to_frame(backend="polars").schema.items()
        ],
        "equals_empty": without.comparisons == ComparisonResults(()),
    }
    return out


# --------------------------------------------------------------------------------------
# unavailable.*: every way a row comes back without a number
# --------------------------------------------------------------------------------------


def staggered_units() -> list[dict[str, Any]]:
    """Control enters on day 2, ``B`` on day 1, ``A`` on day 3: empty arms on the early days."""
    units = study_units(77, per_arm=3)
    for unit in units:
        unit["exposed"] = {"C": 1, "B": 0, "A": 2}[unit["arm"]]
    return units


@call(
    "unavailable.empty_arms_by_day",
    "staggered exposure: empty_control before control enters, empty_arm before a treatment does",
)
def _unavailable_empty_arms_by_day() -> Any:
    seen = Seen()
    experiment, reader = panel(panel_rows(staggered_units()), views=(DAILY, ASOF))
    recorded = compared(experiment, reader, {"orders": [seen, MannWhitney()]})
    return {"run": recorded, "seen": seen.calls}


@call(
    "unavailable.only_control_present",
    "a day on which no treatment has units: every treatment is empty_arm and evaluate is not called",
)
def _unavailable_only_control_present() -> Any:
    units = study_units(78, per_arm=3)
    for unit in units:
        unit["exposed"] = {"C": 0, "B": 1, "A": 2}[unit["arm"]]
    seen = Seen()
    experiment, reader = panel(panel_rows(units), views=(DAILY,))
    recorded = compared(experiment, reader, {"orders": [seen]}, short=True)
    return {"run": recorded, "calls": [(c["control"], c["treatments"]) for c in seen.calls]}


@call(
    "unavailable.declared_arm_without_units",
    "an arm named in the allocation with no units: empty_arm rows on every view",
)
def _unavailable_declared_arm_without_units() -> Any:
    rows = [row for row in panel_rows() if row["arm"] != "A"]
    seen = Seen()
    recorded = compared(*panel(rows, views=(DAILY,)), {"orders": [seen, MannWhitney()]}, short=True)
    return {"run": recorded, "calls": [(c["control"], c["treatments"]) for c in seen.calls]}


@call(
    "unavailable.author_and_non_finite",
    "one arm author_unavailable with its detail, one non_finite_result, beside a finite arm",
)
def _unavailable_author_and_non_finite() -> Any:
    def make(arm: str) -> Any:
        if arm == "B":
            return ComparisonUnavailable("too few paying units; rerun after day 14")
        return ComparisonResult(estimate=math.inf, p_value=0.5)

    values = {"C": (1.0, 2.0), "B": (2.0, 3.0), "A": (4.0, 5.0), "D": (1.0, 9.0)}
    mixed = Fixed(
        lambda arm: make(arm) if arm != "D" else ComparisonResult(estimate=1.0, p_value=0.5)
    )
    return compared(*small(values), {"orders": [mixed, MannWhitney()]})


@call(
    "unavailable.pairwise_guard",
    "the guide's guard: an arm with one unit is author_unavailable; other arms are compared",
)
def _unavailable_pairwise_guard() -> Any:
    values = {"C": (1.0, 2.0, 2.0), "T": (3.0,), "U": (0.0, 2.0)}
    recorded = compared(*small(values), {"orders": [MannWhitney(), WelchDifference()]})
    one_control = compared(
        *small({"C": (1.0,), "T": (3.0, 4.0)}), {"orders": [MannWhitney()]}, short=True
    )
    return {"one_unit_treatment": recorded, "one_unit_control": one_control}


@call(
    "unavailable.grain_and_segment_views",
    "grain_not_requested and segment_view rows beside runnable views; breakout rows carry segment",
)
def _unavailable_grain_and_segment_views() -> Any:
    views = (DAILY, View.breakout(REGION), View.daily(segment=REGION), View.asof(segment=REGION))
    experiment, reader = panel(views=views, breakouts=("region",))
    request = {
        "orders": [
            Fixed(name="total-only", grains={"total"}),
            Fixed(name="daily-only", grains={"daily"}),
        ]
    }
    return compared(experiment, reader, request)


@call(
    "unavailable.triggered_population",
    "warehouse with a trigger: the triggered view's rows are triggered_population; alone it refuses",
)
def _unavailable_triggered_population() -> Any:
    triggered = View.overall(population="triggered")
    request = {"orders": [MeanDifferenceFromControl()]}
    with warehouse(event_rows(triggered=lambda index: index % 3 != 0), trigger=True) as (
        experiment,
        reader,
        _con,
    ):
        selected = experiment.with_views(triggered)
        return {
            "declared_views": [(view.grain, view.population) for view in selected.views],
            "both": outcome(lambda: rows_of(run(selected, reader, comparisons=request))),
            "triggered_only": outcome(
                lambda: rows_of(run(selected, reader, views=(triggered,), comparisons=request))
            ),
            "population_option": outcome(
                lambda: rows_of(run(selected, reader, population="triggered", comparisons=request))
            ),
        }


# --------------------------------------------------------------------------------------
# refusals.*: declarations, metrics, designs, sequential plans, views, sources, evaluate
# --------------------------------------------------------------------------------------


def survives(error: BaseException) -> dict[str, Any]:
    """Whether a refusal keeps its class, code and context through pickle and deepcopy."""
    out = {}
    for name, restored in (
        ("pickle", pickle.loads(pickle.dumps(error))),
        ("deepcopy", copy.deepcopy(error)),
    ):
        out[name] = (
            type(restored) is type(error)
            and getattr(restored, "code", None) == getattr(error, "code", None)
            and norm(dict(getattr(restored, "context", {})))
            == norm(dict(getattr(error, "context", {})))
            and str(restored) == str(error)
        )
    return out


def refused(experiment: Any, reader: Any, comparisons: Any, **options: Any) -> Any:
    """A run expected to refuse: the refusal, whether it survives a round trip, or ``accepted``."""
    unstable = options.pop("unstable", ())
    try:
        with reader:
            result = run(experiment, reader, comparisons=comparisons, **options)
    except Exception as error:
        return {**failure(error, unstable), "survives": survives(error)}
    return {"accepted": brief(result)}


@call(
    "refusals.request_shape",
    "comparisons= of the wrong shape: not a mapping, empty, bad metric keys, bad sequences, non-comparisons",
)
def _refusals_request_shape() -> Any:
    fixed = Fixed()
    requests: dict[str, Any] = {
        "empty_mapping": {},
        "list_of_pairs": [("orders", [fixed])],
        "list": [fixed],
        "text": "orders",
        "number": 3,
        "comparison": fixed,
        "false": False,
        "metric_key_number": {1: [fixed]},
        "metric_key_empty": {"": [fixed]},
        "metric_key_none": {None: [fixed]},
        "metric_key_tuple": {("orders",): [fixed]},
        "items_text": {"orders": "MannWhitney"},
        "items_bytes": {"orders": b"MannWhitney"},
        "items_empty_list": {"orders": []},
        "items_empty_tuple": {"orders": ()},
        "items_none": {"orders": None},
        "items_number": {"orders": 3},
        "items_bare_comparison": {"orders": fixed},
        "item_object": {"orders": [object()]},
        "item_class": {"orders": [MannWhitney]},
        "item_function": {"orders": [mannwhitneyu]},
        "item_none": {"orders": [None]},
        "item_result": {"orders": [ComparisonResult(estimate=1.0)]},
        "item_nested_list": {"orders": [[fixed]]},
        "second_item_invalid": {"orders": [fixed, "MannWhitney"]},
        "second_metric_invalid": {"orders": [fixed], "paid": []},
    }
    out = {name: refused(*small(metrics=[ORDERS]), request) for name, request in requests.items()}
    out["none_means_no_request"] = refused(*small(), None)
    return out


@call(
    "refusals.abstract_classes",
    "a comparison class without evaluate (or compare) cannot be instantiated",
)
def _refusals_abstract_classes() -> Any:
    class NoEvaluate(UnitComparison):
        pass

    class NoCompare(PairwiseComparison):
        pass

    return {
        "unit_comparison": attempt(UnitComparison),
        "pairwise_comparison": attempt(PairwiseComparison),
        "no_evaluate": attempt(NoEvaluate),
        "no_compare": attempt(NoCompare),
    }


@call(
    "refusals.metric_selection",
    "a metric that is unknown, outside run(metrics=), or exploratory is refused; a selected one runs",
)
def _refusals_metric_selection() -> Any:
    fixed = Fixed()

    def bound() -> tuple[Any, Any]:
        return panel(metrics=(ORDERS, PAID, REVENUE))

    return {
        "unknown": refused(*bound(), {"missing": [fixed]}),
        "column_not_metric": refused(*bound(), {"prior_orders": [fixed]}),
        "wrong_case": refused(*bound(), {"Orders": [fixed]}),
        "one_known_one_unknown": refused(*bound(), {"orders": [fixed], "missing": [fixed]}),
        "outside_metrics": refused(*bound(), {"orders": [fixed]}, metrics=["paid"]),
        "inside_metrics": refused(*bound(), {"orders": [fixed]}, metrics=["orders"]),
        "inside_metrics_of_two": refused(
            *bound(), {"orders": [fixed], "paid": [fixed]}, metrics=["paid", "orders"]
        ),
        "exploratory": refused(*bound(), {"orders": [fixed]}, exploratory_metrics=["orders"]),
        "other_exploratory": refused(*bound(), {"orders": [fixed]}, exploratory_metrics=["paid"]),
        "empty_metrics": refused(*bound(), {"orders": [fixed]}, metrics=[]),
    }


def retyped(experiment: Any, name: str, kind: str) -> Any:
    """The experiment with one metric's declared type replaced; no builder declares these kinds."""
    return dataclasses.replace(
        experiment, metrics={**experiment.metrics, name: {**experiment.metrics[name], "type": kind}}
    )


@call(
    "refusals.metric_kind",
    "ratio, quantile, retention, total, active and winsorized metrics refuse; mean and conversion run",
)
def _refusals_metric_kind() -> Any:
    fixed = Fixed()
    kinds: dict[str, Any] = {
        "mean": MetricSpec(name="m", value_column="orders", missing="zero"),
        "conversion": MetricSpec(name="m", type="conversion", value_column="paid", missing="zero"),
        "ratio": MetricSpec(name="m", type="ratio", numerator="revenue", denominator="orders"),
        "quantile": MetricSpec(name="m", type="quantile", value_column="orders", quantile=0.5),
        "retention": MetricSpec(
            name="m", type="retention", value_column="orders", threshold_days=1
        ),
        "winsorized_percentile": MetricSpec(
            name="m",
            value_column="orders",
            missing="zero",
            winsorization=Winsorization(upper_percentile=0.9),
        ),
        "winsorized_value": MetricSpec(
            name="m",
            value_column="orders",
            missing="zero",
            winsorization=Winsorization(upper_value=4.0),
        ),
    }
    out: dict[str, Any] = {}
    for name, spec in kinds.items():
        out[f"panel:{name}"] = outcome(lambda s=spec: refused(*panel(metrics=(s,)), {"m": [fixed]}))
        out[f"summary:{name}"] = outcome(
            lambda s=spec: refused(*summary(metrics=(s,)), {"m": [fixed]})
        )
    for kind in ("total", "active", "mean", "unheard_of"):
        experiment, reader = summary()
        out[f"retyped:{kind}"] = refused(
            retyped(experiment, "orders", kind), reader, {"orders": [fixed]}
        )
    out["second_metric_unsupported"] = outcome(
        lambda: refused(
            *summary(metrics=(ORDERS, kinds["ratio"])), {"orders": [fixed], "m": [fixed]}
        )
    )
    out["unsupported_metric_not_requested"] = outcome(
        lambda: refused(*summary(metrics=(ORDERS, kinds["ratio"])), {"orders": [fixed]})
    )
    return out


def switchback_binding() -> tuple[Any, Any]:
    orders = (("u1", 0, "CT"), ("u1", 1, "TC"), ("u2", 0, "TC"), ("u2", 1, "CT"))
    rows = [
        {
            "unit": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "arm": arm,
            "orders": float(1 + 2 * index + period),
        }
        for index, (unit, cycle, order) in enumerate(orders)
        for period, arm in enumerate(order)
    ]
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics={"orders": "mean"},
        identification=Randomized(control_group="C", allocation={"C": 0.5, "T": 0.5}),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    )


def encouragement_design() -> Any:
    return Encouragement(
        control_group="C",
        uptake=UptakeSpec(fact="took_up"),
        exclusion_restriction=ExclusionRestriction(justification="the prompt has no direct effect"),
    )


def with_uptake(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{**row, "took_up": int(row["arm"] != "C" and row["unit"][-1] in "123")} for row in rows]


@call(
    "refusals.design",
    "switchback, clustered, observational and encouragement designs refuse before reading",
)
def _refusals_design() -> Any:
    fixed = Fixed()
    request = {"orders": [fixed]}
    observational = Observational(
        control_group="C", adjustment=AdjustmentSet(covariates=("prior_orders",))
    )
    return {
        "switchback": outcome(lambda: refused(*switchback_binding(), request)),
        "clustered_by_cluster": outcome(
            lambda: refused(*summary(cluster="cluster_id", intervention_grain="cluster"), request)
        ),
        "clustered_by_unit": outcome(
            lambda: refused(*summary(cluster="cluster_id", intervention_grain="unit"), request)
        ),
        "clustered_panel": outcome(lambda: refused(*panel(cluster="cluster_id"), request)),
        "observational": outcome(
            lambda: refused(*summary(design=observational, metrics=(ORDERS,)), request)
        ),
        "encouragement_summary": outcome(
            lambda: refused(
                *summary(
                    with_uptake(summary_rows()),
                    design=encouragement_design(),
                    uptake="took_up",
                    metrics=(ORDERS,),
                ),
                request,
            )
        ),
        "encouragement_panel": outcome(
            lambda: refused(
                *panel(
                    with_uptake(panel_rows()),
                    design=encouragement_design(),
                    uptake="took_up",
                    metrics=(ORDERS,),
                ),
                request,
            )
        ),
    }


@call(
    "refusals.sequential",
    "capture= and sequential plans (always_valid, asymptotic_mean) refuse; a fixed plan runs",
)
def _refusals_sequential() -> Any:
    request = {"orders": [Fixed()]}
    out: dict[str, Any] = {
        "capture_finalized": refused(
            *panel(),
            request,
            capture=SequentialCaptureRequest(finalized=True, as_of=START + timedelta(days=1)),
        ),
        "capture_interim": refused(
            *panel(),
            request,
            capture=SequentialCaptureRequest(finalized=False, as_of=START + timedelta(days=1)),
        ),
        "capture_not_a_request": refused(*panel(), request, capture=object()),
        "fixed_plan": refused(*panel(plan=AnalysisPlan(primary="orders")), request),
    }
    # A sequential plan binds on a panel with one treatment arm: conversion for always_valid.
    two = [unit for unit in UNITS if unit["arm"] != "A"]
    design = Randomized(control_group="C", allocation={"C": 1, "B": 1})
    for kind, spec in (("always_valid", PAID), ("asymptotic_mean", ORDERS)):
        plan = AnalysisPlan(primary=spec.name, inference=InferenceSpec(kind=kind))

        def bound(plan: Any = plan, spec: Any = spec, **more: Any) -> tuple[Any, Any]:
            return panel(panel_rows(two), design=design, plan=plan, metrics=(spec,), **more)

        out[f"plan:{kind}"] = outcome(lambda b=bound, s=spec: refused(*b(), {s.name: [Fixed()]}))
        out[f"plan:{kind}:daily_view"] = outcome(
            lambda b=bound, s=spec: refused(*b(views=(DAILY,)), {s.name: [Fixed()]})
        )
        out[f"plan:{kind}:three_arms"] = outcome(
            lambda p=plan, s=spec: refused(*panel(plan=p, metrics=(s,)), {s.name: [Fixed()]})
        )
        out[f"plan:{kind}:without_comparisons"] = outcome(lambda b=bound: refused(*b(), None))
    return out


@call(
    "refusals.no_runnable_view",
    "a metric-comparison pair that no selected view can run refuses, naming each blocking view",
)
def _refusals_no_runnable_view() -> Any:
    total_only = Fixed(name="total-only", grains={"total"})
    daily_only = Fixed(name="daily-only", grains={"daily"})
    asof_only = Fixed(name="asof-only", grains={"asof"})
    by_region = View.breakout(REGION)

    def segmented(*views: Any) -> tuple[Any, Any]:
        return panel(views=views, breakouts=("region",))

    out: dict[str, Any] = {
        "daily_only_on_overall": refused(*panel(), {"orders": [daily_only]}),
        "daily_only_on_summary": refused(*summary(), {"orders": [daily_only]}),
        "asof_only_on_overall_and_daily": refused(*panel(views=(DAILY,)), {"orders": [asof_only]}),
        "total_only_on_selected_daily": refused(
            *panel(views=(DAILY, ASOF)), {"orders": [total_only]}, views=(DAILY, ASOF)
        ),
        "one_pair_of_two": refused(*panel(), {"orders": [Fixed()], "paid": [Fixed(), daily_only]}),
        "first_unrunnable_pair_is_named": refused(
            *panel(), {"paid": [asof_only], "orders": [daily_only]}
        ),
        "breakout_only": refused(*segmented(by_region), {"orders": [Fixed()]}, views=(by_region,)),
        "segmented_days_only": refused(
            *segmented(View.daily(segment=REGION), View.asof(segment=REGION)),
            {"orders": [Fixed()]},
            views=(View.daily(segment=REGION), View.asof(segment=REGION)),
        ),
        "windowed_metric_on_panel": outcome(
            lambda: refused(
                *panel(
                    views=(DAILY,),
                    metrics=(MetricSpec(name="orders", missing="zero", window_days=2),),
                ),
                {"orders": [Fixed()]},
            )
        ),
        "windowed_metric_on_summary": outcome(
            lambda: refused(
                *summary(metrics=(MetricSpec(name="orders", missing="zero", window_days=2),)),
                {"orders": [Fixed()]},
            )
        ),
    }

    def metric_views(*, select: bool) -> Any:
        experiment, reader = panel(breakouts=("region",))
        chosen = {metric.name: metric for metric in metrics(experiment, reader)}
        view = View.breakout(REGION, metrics=(chosen["paid"],))
        experiment = experiment.with_views(view)
        options = {"views": (view,)} if select else {}
        return refused(experiment, reader, {"orders": [Fixed()], "paid": [Fixed()]}, **options)

    out["view_without_the_metric_only"] = outcome(lambda: metric_views(select=True))
    out["view_without_the_metric_beside_overall"] = outcome(lambda: metric_views(select=False))
    return out


def moments_binding() -> tuple[Any, Any]:
    """Portable moments exported from the summary experiment and read back with from_moments."""
    experiment, reader = summary(metrics=(ORDERS,))
    with reader, TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        rows = pq.read_table(path).to_pylist()
    return from_moments(rows, metrics=[MetricSpec(name="orders")], control="C")


@call(
    "refusals.source",
    "sources that cannot serve the request: moments, a closed reader, days from a summary, triggered frames",
)
def _refusals_source() -> Any:
    request = {"orders": [Fixed()]}
    experiment, closed = summary()
    closed.close()

    def daily_summary() -> Any:
        experiment, reader = summary()
        return refused(experiment.with_views(DAILY), reader, request)

    def unexposed_panel() -> Any:
        return refused(*panel(views=(DAILY,), exposure_date=None), request)

    return {
        "moments": outcome(lambda: refused(*moments_binding(), request)),
        "moments_daily_only": outcome(
            lambda: refused(*moments_binding(), {"orders": [Fixed(grains={"daily"})]})
        ),
        "closed_reader": outcome(
            lambda: {**failure_of(lambda: run(experiment, closed, comparisons=request))}
        ),
        "not_a_reader": outcome(
            lambda: {**failure_of(lambda: run(experiment, object(), comparisons=request))}
        ),
        "summary_with_daily_view": outcome(daily_summary),
        "panel_without_exposure_date": outcome(unexposed_panel),
        "population_triggered": refused(*panel(), request, population="triggered"),
        "population_assigned": refused(*panel(), request, population="assigned"),
        "triggered_view_on_frame": outcome(
            lambda: refused(*panel(views=(View.overall(population="triggered"),)), request)
        ),
        "empty_run_id": refused(*panel(), request, run_id=""),
    }


def failure_of(thunk: Callable[[], Any]) -> dict[str, Any]:
    try:
        thunk()
    except Exception as error:
        return {**failure(error), "survives": survives(error)}
    return {"accepted": True}


class Raising(UnitComparison):
    """``evaluate`` raises the error it was built with."""

    def __init__(self, make: Callable[[], BaseException]) -> None:
        self.make = make

    def evaluate(self, units, *, control, treatments):
        raise self.make()


class RaisingPair(PairwiseComparison):
    """``compare`` raises for the named treatment sizes; other pairs return a result."""

    def __init__(self, make: Callable[[], BaseException], *, at: int = 0) -> None:
        self.make, self.at, self.calls = make, at, 0

    def compare(self, treatment, control):
        self.calls += 1
        if self.calls > self.at:
            raise self.make()
        return ComparisonResult(estimate=0.0)


@call(
    "refusals.evaluate_raises",
    "evaluate or compare raising: evaluate_failed with the cause chained; coded errors pass or are wrapped",
)
def _refusals_evaluate_raises() -> Any:
    def coded() -> BaseException:
        return InvalidRequestError("mine", code="user.own_code", context={"field": "value"})

    def other_request_invalid() -> BaseException:
        try:
            run(*small(), comparisons={"orders": [object()]})
        except Exception as error:
            return error
        raise AssertionError("expected a refusal")

    def holder() -> BaseException:
        try:
            ComparisonUnavailable(3)
        except Exception as error:
            return error
        raise AssertionError("expected a refusal")

    errors: dict[str, Callable[[], BaseException]] = {
        "zero_division": ZeroDivisionError,
        "value_error": lambda: ValueError("bad value"),
        "key_error": lambda: KeyError("arm"),
        "assertion": AssertionError,
        "not_implemented": NotImplementedError,
        "stop_iteration": StopIteration,
        "coded_by_user": coded,
        "coded_request_invalid": other_request_invalid,
        "coded_value_holder": holder,
    }
    three = {"C": (1.0, 2.0), "B": (2.0, 3.0), "A": (4.0, 5.0)}
    out: dict[str, Any] = {}
    for name, make in errors.items():
        out[f"evaluate:{name}"] = refused(*small(three), {"orders": [Raising(make)]})
        out[f"compare:{name}"] = refused(*small(three), {"orders": [RaisingPair(make)]})
    out["compare:second_treatment"] = refused(
        *small(three), {"orders": [RaisingPair(ZeroDivisionError, at=1)]}
    )
    out["on_a_day_slice"] = refused(
        *panel(views=(DAILY,)), {"orders": [Fixed(), RaisingPair(ZeroDivisionError, at=3)]}
    )
    out["second_comparison_after_first_ran"] = refused(
        *small(three), {"orders": [Fixed(), Raising(ZeroDivisionError)]}
    )
    return out


class Returning(UnitComparison):
    """``evaluate`` returns ``make(control, treatments)`` as it is."""

    def __init__(self, make: Callable[[str, tuple[str, ...]], Any]) -> None:
        self.make = make

    def evaluate(self, units, *, control, treatments):
        return self.make(control, treatments)


@call(
    "refusals.evaluate_output",
    "what evaluate returns: not a mapping, wrong keys, wrong values; the context names the treatment",
)
def _refusals_evaluate_output() -> Any:
    good = ComparisonResult(estimate=1.0)
    three = {"C": (1.0, 2.0), "B": (2.0, 3.0), "A": (4.0, 5.0)}
    outputs: dict[str, Callable[[str, tuple[str, ...]], Any]] = {
        "none": lambda control, treatments: None,
        "list": lambda control, treatments: [good for _ in treatments],
        "result": lambda control, treatments: good,
        "pairs": lambda control, treatments: [(arm, good) for arm in treatments],
        "empty": lambda control, treatments: {},
        "missing_one": lambda control, treatments: {treatments[0]: good},
        "extra_control": lambda control, treatments: dict.fromkeys((control, *treatments), good),
        "extra_unknown": lambda control, treatments: {**dict.fromkeys(treatments, good), "Z": good},
        "number_keys": lambda control, treatments: dict(enumerate([good for _ in treatments])),
        "value_number": lambda control, treatments: dict.fromkeys(treatments, 0.5),
        "value_none_second": lambda control, treatments: {treatments[0]: good, treatments[1]: None},
        "value_tuple": lambda control, treatments: dict.fromkeys(treatments, (1.0, 0.5)),
        "p_out_of_range_second": lambda control, treatments: {
            treatments[0]: good,
            treatments[1]: ComparisonResult(p_value=1.5),
        },
        "empty_reason_second": lambda control, treatments: {
            treatments[0]: good,
            treatments[1]: ComparisonUnavailable(""),
        },
        "reversed_order": lambda control, treatments: {
            arm: ComparisonResult(estimate=float(index))
            for index, arm in reversed(list(enumerate(treatments)))
        },
    }
    # Wrong keys are refused with both key sets printed; a set of several names has no fixed order.
    prints_sets = {"empty", "missing_one", "extra_control", "extra_unknown", "number_keys"}
    out: dict[str, Any] = {}
    for name, make in outputs.items():
        unstable = ("reason",) if name in prints_sets else ()
        out[name] = refused(*small(three), {"orders": [Returning(make)]}, unstable=unstable)
    two = {"C": (1.0, 2.0), "T": (2.0, 3.0)}
    for name in ("empty", "extra_control", "number_keys"):
        out[f"one_treatment:{name}"] = refused(*small(two), {"orders": [Returning(outputs[name])]})
    out["one_treatment:extra_control"]["$raised"]["context"]["reason"] = VARIES
    return out


@call(
    "refusals.precedence",
    "which refusal wins when several apply: request, design, metric kind, sequential, views, source",
)
def _refusals_precedence() -> Any:
    fixed = Fixed()
    ratio = MetricSpec(name="rate", type="ratio", numerator="revenue", denominator="orders")
    capture = SequentialCaptureRequest(finalized=True, as_of=START + timedelta(days=1))

    def clustered() -> tuple[Any, Any]:
        return summary(metrics=(ORDERS, ratio), cluster="cluster_id")

    return {
        "request_over_design": outcome(lambda: refused(*clustered(), {"missing": [fixed]})),
        "request_over_capture": refused(*panel(), {"missing": [fixed]}, capture=capture),
        "shape_over_unknown_metric": refused(*panel(), {"missing": []}),
        "design_over_metric_kind": outcome(lambda: refused(*clustered(), {"rate": [fixed]})),
        "design_over_capture": outcome(
            lambda: refused(*clustered(), {"orders": [fixed]}, capture=capture)
        ),
        "metric_kind_over_capture": outcome(
            lambda: refused(*summary(metrics=(ORDERS, ratio)), {"rate": [fixed]}, capture=capture)
        ),
        "population_over_request": refused(*panel(), {"missing": [fixed]}, population="triggered"),
        "request_over_empty_run_id": refused(*panel(), {"missing": [fixed]}, run_id=""),
        "sequential_over_no_runnable_view": refused(
            *panel(), {"orders": [Fixed(grains={"daily"})]}, capture=capture
        ),
        "moments_request_over_source": outcome(
            lambda: refused(*moments_binding(), {"missing": [fixed]})
        ),
        "moments_source_over_grains": outcome(
            lambda: refused(*moments_binding(), {"orders": [Fixed(grains={"asof"})]})
        ),
        "invalid_name_over_unknown_metric": refused(*panel(), {"missing": [Fixed(name="")]}),
        "switchback_request_over_design": outcome(
            lambda: refused(*switchback_binding(), {"missing": [fixed]})
        ),
    }


# --------------------------------------------------------------------------------------
# libraries.* and ingress.*: each dataframe library, and each public way data comes in
# --------------------------------------------------------------------------------------


@call(
    "libraries.input",
    "pyarrow, polars, a polars LazyFrame and pandas in, as summary and panel; to_frame() follows",
)
def _libraries_input() -> Any:
    out: dict[str, Any] = {}
    for library in ("pyarrow", "polars", "polars-lazy", "pandas"):
        for shape in ("summary", "panel"):

            def go(library: str = library, shape: str = shape) -> dict[str, Any]:
                experiment, reader = (
                    summary(library=library)
                    if shape == "summary"
                    else panel(library=library, views=(DAILY,))
                )
                with reader:
                    result = run(
                        experiment,
                        reader,
                        comparisons={"orders": [MannWhitney(), WelchDifference()]},
                    )
                default = result.comparisons.to_frame()
                return {
                    "rows": brief(result),
                    "default_frame": framed(default)["type"],
                    "default_frame_rows_equal": norm(default)["$rows"]
                    == norm(result.comparisons.to_frame(backend="pyarrow"))["$rows"],
                }

            out[f"{library}:{shape}"] = outcome(go)
    return out


def parity_request() -> tuple[dict[str, Any], list[Seen]]:
    seen = [Seen(by_unit=True), Seen(by_unit=True)]
    request = {
        "orders": [MannWhitney(), SortedWelch(), MeanDifferenceFromControl(), seen[0]],
        "paid": [MeanDifferenceFromControl(), seen[1]],
    }
    return request, seen


def through(experiment: Any, reader: Any) -> dict[str, Any]:
    """The parity request on one bound experiment: its rows, what evaluate saw, the frame type."""
    request, seen = parity_request()
    result = run(experiment, reader, comparisons=request)
    return {
        "views": [(view.grain, view.population) for view in experiment.views],
        "rows": brief(result),
        "seen": [recorder.calls for recorder in seen],
        "default_frame": framed(result.comparisons.to_frame())["type"],
    }


@call(
    "ingress.parity",
    "the same units through summary, panel, definitions and unit-day artifact: whole-window rows",
)
def _ingress_parity() -> Any:
    out: dict[str, Any] = {}
    for name, bound in (("summary", summary), ("panel", panel)):
        experiment, reader = bound()
        with reader:
            out[name] = outcome(lambda e=experiment, r=reader: through(e, r))
    with warehouse() as (experiment, reader, con):
        out["definitions"] = outcome(lambda: through(experiment, reader))
        adopted, adopted_reader = published(experiment, reader, con)
        with adopted_reader:
            out["artifact"] = outcome(lambda: through(adopted, adopted_reader))
    for name in ("panel", "definitions", "artifact"):
        ours, theirs = out[name], out["summary"]
        out[f"{name}_equals_summary"] = {
            "rows_in_any_order": sorted(ours.get("rows", ())) == sorted(theirs.get("rows", ())),
            "rows_in_order": ours.get("rows") == theirs.get("rows"),
            "seen": ours.get("seen") == theirs.get("seen"),
        }
    return out


@call(
    "ingress.warehouse_days",
    "definitions and artifact with daily and as-of views: not_built rows; days alone refuse",
)
def _ingress_warehouse_days() -> Any:
    request = {"orders": [MeanDifferenceFromControl()], "paid": [MeanDifferenceFromControl()]}

    def days(experiment: Any, reader: Any) -> dict[str, Any]:
        selected = experiment.with_views(DAILY, ASOF)
        return {
            "with_overall": outcome(lambda: brief(run(selected, reader, comparisons=request))),
            "days_only": outcome(
                lambda: brief(run(selected, reader, views=(DAILY, ASOF), comparisons=request))
            ),
            "daily_only_comparison": outcome(
                lambda: brief(
                    run(selected, reader, comparisons={"orders": [Fixed(grains={"daily"})]})
                )
            ),
        }

    out: dict[str, Any] = {}
    with warehouse() as (experiment, reader, con):
        out["definitions"] = days(experiment, reader)
        adopted, adopted_reader = published(experiment, reader, con)
        with adopted_reader:
            out["artifact"] = days(adopted, adopted_reader)
    return out


@call(
    "ingress.warehouse_windowed",
    "a windowed metric: whole-window rows on definitions and artifact, windowed_metric on days",
)
def _ingress_warehouse_windowed() -> Any:
    seen = Seen(by_unit=True)
    request = {"orders": [MeanDifferenceFromControl(), seen], "paid": [MeanDifferenceFromControl()]}

    def read(experiment: Any, reader: Any) -> dict[str, Any]:
        seen.calls.clear()
        selected = experiment.with_views(DAILY, ASOF)
        return {
            "overall": outcome(lambda: brief(run(experiment, reader, comparisons=request))),
            "seen": list(seen.calls),
            "with_days": outcome(lambda: brief(run(selected, reader, comparisons=request))),
            "days_only": outcome(
                lambda: brief(run(selected, reader, views=(DAILY,), comparisons=request))
            ),
        }

    out: dict[str, Any] = {}
    with warehouse(window_days=2) as (experiment, reader, con):
        out["definitions"] = read(experiment, reader)
        adopted, adopted_reader = published(experiment, reader, con)
        with adopted_reader:
            out["artifact"] = read(adopted, adopted_reader)
    return out


@call(
    "ingress.warehouse_options",
    "definitions with run options: metrics=, exploratory_metrics=, coherence, a breakout view",
)
def _ingress_warehouse_options() -> Any:
    def request() -> dict[str, Any]:
        return {"orders": [MeanDifferenceFromControl()], "paid": [MeanDifferenceFromControl()]}

    def orders() -> dict[str, Any]:
        return {"orders": [MeanDifferenceFromControl()]}

    by_region = View.breakout(REGION)
    with warehouse(breakouts=True) as (experiment, reader, _con):
        segmented = experiment.with_views(by_region)

        def unchanged() -> dict[str, Any]:
            baseline = run(experiment, reader, run_id="same")
            result = run(experiment, reader, run_id="same", comparisons=request())
            return builtins_equal(baseline, result, exact=False)

        return {
            "metrics_selected": outcome(
                lambda: brief(run(experiment, reader, metrics=["orders"], comparisons=orders()))
            ),
            "metrics_exclude_requested": outcome(
                lambda: brief(run(experiment, reader, metrics=["paid"], comparisons=orders()))
            ),
            "other_metric_exploratory": outcome(
                lambda: brief(
                    run(experiment, reader, exploratory_metrics=["paid"], comparisons=orders())
                )
            ),
            "requested_metric_exploratory": outcome(
                lambda: brief(
                    run(experiment, reader, exploratory_metrics=["paid"], comparisons=request())
                )
            ),
            "coherence_live": outcome(
                lambda: brief(run(experiment, reader, coherence="live", comparisons=request()))
            ),
            "coherence_captured": outcome(
                lambda: brief(run(experiment, reader, coherence="captured", comparisons=request()))
            ),
            "breakout_view": outcome(lambda: brief(run(segmented, reader, comparisons=request()))),
            "breakout_view_only": outcome(
                lambda: brief(run(segmented, reader, views=(by_region,), comparisons=request()))
            ),
            "builtins": outcome(unchanged),
        }


@call(
    "ingress.refused_paths",
    "the entry points that refuse: from_switchback_frame and from_moments",
)
def _ingress_refused_paths() -> Any:
    request = {"orders": [MannWhitney()]}
    return {
        "switchback": outcome(lambda: refused(*switchback_binding(), request)),
        "moments": outcome(lambda: refused(*moments_binding(), request)),
        "moments_without_comparisons": outcome(lambda: refused(*moments_binding(), None)),
    }


# --------------------------------------------------------------------------------------
# edges.*: missing data, numeric edges, labels, day axes, arm rosters, input order
# --------------------------------------------------------------------------------------


def observed(bound: Callable[[], tuple[Any, Any]], *comparisons: Any, **options: Any) -> Any:
    """Bind and run ``orders`` with a recorder first: the rows and what evaluate was given."""

    def go() -> dict[str, Any]:
        seen = Seen()
        experiment, reader = bound()
        with reader:
            result = run(
                experiment, reader, comparisons={"orders": [seen, *comparisons]}, **options
            )
        return {"rows": brief(result), "seen": seen.calls}

    return outcome(go)


@call(
    "edges.missing",
    "null outcomes and absent unit-days under each missing= policy, as summary and as panel",
)
def _edges_missing() -> Any:
    nulled = [
        {**row, "orders": None if row["unit"] in ("c1", "b2") else row["orders"]}
        for row in summary_rows(study_units(per_arm=3))
    ]
    days = panel_rows(study_units(per_arm=2))
    null_day = [
        {**row, "orders": None if (row["unit"], row["ds"].day) == ("c1", 2) else row["orders"]}
        for row in days
    ]
    absent_day = [row for row in days if (row["unit"], row["ds"].day) not in (("c1", 2), ("b1", 3))]
    out: dict[str, Any] = {}
    for policy in ("zero", "skip", "error", "drop", "impute"):

        def spec(policy: str = policy) -> tuple[Any, ...]:
            return (MetricSpec(name="orders", missing=policy),)

        out[f"summary:{policy}"] = observed(
            lambda s=spec: summary(nulled, metrics=s()), MeanDifferenceFromControl()
        )
        out[f"panel_null_day:{policy}"] = observed(
            lambda s=spec: panel(null_day, metrics=s(), views=(DAILY, ASOF))
        )
        out[f"panel_absent_day:{policy}"] = observed(
            lambda s=spec: panel(absent_day, metrics=s(), views=(DAILY, ASOF))
        )
    out["default_policy_with_nulls"] = observed(
        lambda: summary(nulled, metrics=(MetricSpec(name="orders"),))
    )
    out["conversion_null"] = observed(
        lambda: summary(
            [{**row, "orders": None if row["unit"] == "c1" else row["paid"]} for row in nulled],
            metrics=(MetricSpec(name="orders", type="conversion", missing="zero"),),
        )
    )
    return out


def typed(values: Mapping[str, Sequence[Any]], kind: Any) -> Callable[[], tuple[Any, Any]]:
    """A small summary whose ``orders`` column has the Arrow type ``kind``."""

    def bound() -> tuple[Any, Any]:
        arms = [arm for arm, arm_values in values.items() for _ in arm_values]
        column = [value for arm_values in values.values() for value in arm_values]
        frame = pa.table(
            {
                "unit": [f"u{index}" for index in range(len(arms))],
                "arm": arms,
                "orders": pa.array(column, type=kind),
            }
        )
        return from_frame(
            frame, shape="summary", unit="unit", group="arm", control="C", metrics=[ORDERS]
        )

    return bound


@call(
    "edges.values",
    "numeric edges of the outcome: no variance, above 2**53, decimals, offsets, overflow, non-finite",
)
def _edges_values() -> Any:
    big = 2**53
    statistics = (MeanDifferenceFromControl(), WelchDifference(), MannWhitney())
    cases: dict[str, tuple[Mapping[str, Sequence[Any]], Any]] = {
        "no_variance": ({"C": (2.0, 2.0, 2.0), "T": (2.0, 2.0, 2.0)}, pa.float64()),
        "no_variance_shifted": ({"C": (2.0, 2.0, 2.0), "T": (3.0, 3.0, 3.0)}, pa.float64()),
        "integers": ({"C": (1, 2, 4), "T": (3, 5, 8)}, pa.int64()),
        "above_2_53": (
            {"C": (big, big + 1, big + 2), "T": (big + 3, big + 4, big + 6)},
            pa.int64(),
        ),
        "unsigned": ({"C": (1, 2, 2**64 - 1), "T": (3, 5, 8)}, pa.uint64()),
        "float32": ({"C": (0.1, 0.2, 0.4), "T": (0.3, 0.5, 0.8)}, pa.float32()),
        "decimals": (
            {
                "C": (Decimal("0.10"), Decimal("0.20"), Decimal("0.40")),
                "T": (Decimal("0.30"), Decimal("0.50"), Decimal("0.80")),
            },
            pa.decimal128(12, 2),
        ),
        "large_offset": (
            {"C": (1e15 + 1, 1e15 + 2, 1e15 + 4), "T": (1e15 + 3, 1e15 + 5, 1e15 + 8)},
            pa.float64(),
        ),
        "near_overflow": (
            {"C": (1e308, 1.5e308, 1.7e308), "T": (1.7e308, 1.7e308, 1.6e308)},
            pa.float64(),
        ),
        "tiny": ({"C": (5e-324, 0.0, -0.0), "T": (1e-320, 5e-324, 2.5e-323)}, pa.float64()),
        "negative": ({"C": (-1.0, -2.0, -4.0), "T": (-3.0, -5.0, -8.0)}, pa.float64()),
        "nan_value": ({"C": (1.0, math.nan, 4.0), "T": (3.0, 5.0, 8.0)}, pa.float64()),
        "infinite_value": ({"C": (1.0, 2.0, 4.0), "T": (3.0, math.inf, 8.0)}, pa.float64()),
        "booleans": ({"C": (True, False, False), "T": (True, True, False)}, pa.bool_()),
        "text": ({"C": ("1", "2", "4"), "T": ("3", "5", "8")}, pa.string()),
        "one_unit_each": ({"C": (1.0,), "T": (3.0,)}, pa.float64()),
    }
    return {
        name: observed(typed(values, kind), *statistics) for name, (values, kind) in cases.items()
    }


@call(
    "edges.panel_overflow",
    "a panel whose per-unit sum over days overflows: what evaluate is given, total, daily and as-of",
)
def _edges_panel_overflow() -> Any:
    rows = [
        {
            "unit": f"{arm.lower()}{index}",
            "arm": arm,
            "ds": START + timedelta(days=day),
            "exposed_on": START,
            "orders": value,
        }
        for arm, value in (("C", 9e307), ("T", 1.2e308))
        for index in range(2)
        for day in range(2)
    ]
    return observed(
        lambda: panel(rows, views=(DAILY, ASOF), metrics=(ORDERS,), design=None, control="C"),
        MeanDifferenceFromControl(),
    )


@call(
    "edges.row_order",
    "input rows shuffled (seeded): rows, counts and results against the unshuffled input",
)
def _edges_row_order() -> Any:
    out: dict[str, Any] = {}
    statistics = (MannWhitney(), SortedWelch())
    for shape, rows, bound in (
        ("summary", summary_rows(), summary),
        ("panel", panel_rows(), lambda rows: panel(rows, views=(DAILY, ASOF))),
    ):
        shuffled = list(rows)
        random.Random(53).shuffle(shuffled)
        straight = observed(lambda b=bound, r=rows: b(r), *statistics)
        mixed = observed(lambda b=bound, r=shuffled: b(r), *statistics)
        out[shape] = {
            "shuffled": mixed,
            "rows_equal": [line for line in mixed["rows"] if " | Seen | " not in line]
            == [line for line in straight["rows"] if " | Seen | " not in line],
            "seen_order_equal": mixed["seen"] == straight["seen"],
            "seen_units_equal": [
                sorted(call["units"], key=lambda unit: unit["unit_id"]) for call in mixed["seen"]
            ]
            == [
                sorted(call["units"], key=lambda unit: unit["unit_id"]) for call in straight["seen"]
            ],
        }
    return out


def labelled(
    arms: Sequence[Any], units: Sequence[Any] | None = None, **binding: Any
) -> Callable[[], tuple[Any, Any]]:
    """A small summary with the given arm label and unit id per row; orders count up from 1."""

    def bound() -> tuple[Any, Any]:
        frame = pa.table(
            {
                "unit": list(units) if units is not None else [f"u{i}" for i in range(len(arms))],
                "arm": list(arms),
                "orders": [float(index + 1) for index in range(len(arms))],
            }
        )
        options = {"unit": "unit", "group": "arm", "metrics": [ORDERS], **binding}
        return from_frame(frame, shape="summary", **options)

    return bound


@call(
    "edges.labels",
    "arm labels and unit ids that are not text; unassigned units; a unit listed twice",
)
def _edges_labels() -> Any:
    text = ["C", "C", "T", "T"]
    return {
        "integer_units": observed(labelled(text, [10, 9, 2**53 + 1, -1], control="C")),
        "float_units": observed(labelled(text, [1.0, 2.5, 3.0, 4.0], control="C")),
        "integer_arms": observed(labelled([0, 0, 1, 1], control=0)),
        "integer_arms_text_control": observed(labelled([0, 0, 1, 1], control="0")),
        "boolean_arms": observed(labelled([False, False, True, True], control=False)),
        "unicode_arms": observed(
            labelled(["contrôle", "contrôle", "essai ✓", "essai ✓"], control="contrôle")
        ),
        "spaces_in_labels": observed(labelled([" C", " C", "T ", "T "], control=" C")),
        "unassigned_excluded": observed(
            labelled([*text, None, None], control="C", on_unassigned="exclude")
        ),
        "unassigned_error": observed(labelled([*text, None], control="C")),
        "duplicate_unit": observed(labelled(text, ["a", "a", "b", "c"], control="C")),
        "unit_in_two_arms": observed(labelled(text, ["a", "b", "a", "c"], control="C")),
        "control_missing": observed(labelled(text, control="Z")),
        "control_only": observed(labelled(["C", "C", "C"], control="C")),
        "label_equal_to_unassigned_marker": observed(
            labelled(["C", "C", "(unassigned)", "(unassigned)", "T", "T"], control="C")
        ),
        "marker_label_with_allocation": observed(
            labelled(
                ["C", "C", "(unassigned)", "(unassigned)"],
                design=Randomized(control_group="C", allocation={"C": 1, "(unassigned)": 1}),
            )
        ),
    }


@call(
    "edges.arm_roster",
    "treatment order: the declared allocation's, else sorted labels; control last, many arms",
)
def _edges_arm_roster() -> Any:
    arms = ["C", "C", "b", "b", "A", "A", "10", "10", "9", "9"]

    def allocated(order: Sequence[str], **weights: float) -> Any:
        allocation = {arm: weights.get(arm, 1) for arm in order}
        return Randomized(control_group="C", allocation=allocation)

    return {
        "no_allocation": observed(labelled(arms, control="C")),
        "allocation_order": observed(labelled(arms, design=allocated(("C", "b", "A", "10", "9")))),
        "allocation_control_last": observed(
            labelled(arms, design=allocated(("9", "10", "A", "b", "C")))
        ),
        "allocation_unequal": observed(
            labelled(arms, design=allocated(("b", "C", "A", "10", "9"), b=3, C=2))
        ),
        "allocation_without_an_observed_arm": observed(
            labelled(arms, design=allocated(("C", "b", "A", "10")))
        ),
        "control_sorts_last": observed(labelled(["z", "z", "a", "a", "m", "m"], control="z")),
        "design_without_allocation": observed(labelled(arms, design=Randomized(control_group="C"))),
    }


@call(
    "edges.day_axis",
    "day columns as ISO text, dates, datetimes and with gaps: the rows' ds and its frame type",
)
def _edges_day_axis() -> Any:
    base = panel_rows(study_units(per_arm=2))

    def axis(
        convert: Callable[[date], Any], *, keep: Callable[[date], bool] = lambda day: True
    ) -> Any:
        rows = [
            {**row, "ds": convert(row["ds"]), "exposed_on": convert(row["exposed_on"])}
            for row in base
            if keep(row["ds"])
        ]

        def go() -> dict[str, Any]:
            experiment, reader = panel(rows, views=(DAILY, ASOF), metrics=(ORDERS,))
            with reader:
                result = run(
                    experiment, reader, comparisons={"orders": [MeanDifferenceFromControl()]}
                )
            frame = result.comparisons.to_frame(backend="pyarrow")
            return {
                "rows": brief(result),
                "ds_type": str(frame.schema.field("ds").type),
                "ds": frame.column("ds").to_pylist(),
            }

        return outcome(go)

    return {
        "dates": axis(lambda day: day),
        "iso_text": axis(lambda day: day.isoformat()),
        "datetimes": axis(lambda day: datetime(day.year, day.month, day.day)),
        "datetimes_with_time": axis(lambda day: datetime(day.year, day.month, day.day, 13, 30)),
        "aware_datetimes": axis(lambda day: datetime(day.year, day.month, day.day, tzinfo=UTC)),
        "integers": axis(lambda day: day.day),
        "labels": axis(lambda day: f"d{day.day}"),
        "gap": axis(lambda day: day + timedelta(days=7 * (day.day - 1))),
        "one_day": axis(lambda day: day, keep=lambda day: day == START),
        "first_day_absent": axis(lambda day: day, keep=lambda day: day != START),
    }


# --------------------------------------------------------------------------------------
# state.* and random.*: what a comparison instance carries between slices and runs
# --------------------------------------------------------------------------------------


class Logged(UnitComparison):
    """Appends each ``evaluate`` call to a log shared by several instances."""

    def __init__(self, log: list[Any], name: str, grains: Any = None) -> None:
        self.log, self.name = log, name
        if grains is not None:
            self.grains = grains

    def evaluate(self, units, *, control, treatments):
        values = units["value"].to_numpy()
        self.log.append((self.name, len(values), float(values.sum()), treatments))
        return {arm: ComparisonResult(estimate=float(len(self.log))) for arm in treatments}


@call(
    "state.call_order",
    "the order evaluate is called in: by view, then metric, then slice, then comparison",
)
def _state_call_order() -> Any:
    log: list[Any] = []
    request = {
        "paid": [Logged(log, "paid-first"), Logged(log, "paid-total", {"total"})],
        "orders": [Logged(log, "orders-days", {"daily", "asof"}), Logged(log, "orders-all")],
    }
    recorded = compared(*panel(views=(ASOF, DAILY)), request, short=True)
    return {"run": recorded, "log": log}


@call(
    "state.reused_instance",
    "one instance over five runs on one reader: its state carries on, through a refused run too",
)
def _state_reused_instance() -> Any:
    seen = Seen()
    failing = RaisingPair(ZeroDivisionError, at=3)
    experiment, reader = panel(views=(DAILY,))
    out: dict[str, Any] = {}
    for step, extra in (
        ("first", ()),
        ("second", ()),
        ("third_refused", (failing,)),
        ("fourth", ()),
    ):
        out[step] = outcome(
            lambda e=extra: brief(run(experiment, reader, comparisons={"orders": [seen, *e]}))
        )
        out[f"{step}:calls_so_far"] = len(seen.calls)
    reader.close()
    out["fifth_after_close"] = outcome(
        lambda: brief(run(experiment, reader, comparisons={"orders": [seen]}))
    )
    out["fifth_after_close:calls_so_far"] = len(seen.calls)
    out["failing_calls"] = failing.calls
    return out


@call(
    "state.result_round_trips",
    "RunResult and ComparisonResults through pickle and deepcopy; equality, hash, frozen rows",
)
def _state_result_round_trips() -> Any:
    experiment, reader = panel(views=(DAILY,))
    with reader:
        result = run(experiment, reader, comparisons={"orders": [MannWhitney(), WelchDifference()]})
        again = run(experiment, reader, comparisons={"orders": [MannWhitney(), WelchDifference()]})
        other = run(experiment, reader, comparisons={"orders": [MannWhitney()]})
        baseline = run(experiment, reader)
    rows = result.comparisons
    first = next(iter(rows))

    def frozen(target: Any, field: str) -> Any:
        return attempt(lambda: setattr(target, field, 1.0))

    return {
        "pickle_rows_equal": pickle.loads(pickle.dumps(result)).comparisons == rows,
        "deepcopy_rows_equal": copy.deepcopy(result).comparisons == rows,
        "pickle_result_equal": pickle.loads(pickle.dumps(result)) == result,
        "deepcopy_result_equal": copy.deepcopy(result) == result,
        "pickle_baseline_equal": pickle.loads(pickle.dumps(baseline)) == baseline,
        "pickled_frame_type": framed(pickle.loads(pickle.dumps(rows)).to_frame())["type"],
        "unpickled_frame_type": framed(rows.to_frame())["type"],
        "second_run_rows_equal": again.comparisons == rows,
        "second_run_hash_equal": hash(again.comparisons) == hash(rows),
        "fewer_comparisons_equal": other.comparisons == rows,
        "result_with_and_without_equal": result == baseline,
        "equals_tuple_of_rows": rows == tuple(rows),
        "equals_rebuilt": rows == ComparisonResults(list(rows)),
        "length": len(rows),
        "iterates_rows": [type(row).__name__ for row in rows][:2],
        "row_is_frozen": frozen(first, "estimate"),
        "result_is_frozen": frozen(ComparisonResult(estimate=1.0), "estimate"),
        "unavailable_is_frozen": frozen(ComparisonUnavailable("reason"), "reason"),
        "row_hashable": isinstance(hash(first), int),
        "results_attribute_is_frozen": attempt(lambda: setattr(result, "comparisons", None)),
    }


class Permutation(PairwiseComparison):
    """A permutation test of the mean difference; the generator is seeded once per instance."""

    def __init__(self, seed: int, draws: int = 49) -> None:
        self.generator = np.random.default_rng(seed)
        self.draws = draws

    def compare(self, treatment, control):
        observed_gap = treatment.mean() - control.mean()
        pooled = np.concatenate([treatment, control])
        hits = 0
        for _ in range(self.draws):
            mixed = self.generator.permutation(pooled)
            gap = mixed[: len(treatment)].mean() - mixed[len(treatment) :].mean()
            hits += abs(gap) >= abs(observed_gap)
        return ComparisonResult(
            estimate=float(observed_gap), p_value=float((hits + 1) / (self.draws + 1))
        )


@call(
    "random.seeded_statistic",
    "a statistic that draws from its own seeded generator: repeatable per fresh instance",
)
def _random_seeded_statistic() -> Any:
    experiment, reader = panel(views=(DAILY, ASOF))

    def rows(comparison: Any) -> list[str]:
        return brief(
            run(experiment, reader, comparisons={"orders": [comparison], "paid": [comparison]})
        )

    with reader:
        first, second, reseeded = rows(Permutation(7)), rows(Permutation(7)), rows(Permutation(8))
        kept = Permutation(7)
        kept_first, kept_second = rows(kept), rows(kept)
    return {
        "seed_7": first,
        "seed_7_again_equal": second == first,
        "seed_8_equal": reseeded == first,
        "kept_instance_first_equal": kept_first == first,
        "kept_instance_second_run": kept_second,
        "kept_instance_second_equal": kept_second == first,
    }


# --------------------------------------------------------------------------------------
# combo.*: the documented combinations with other units
# --------------------------------------------------------------------------------------


@call(
    "combo.cuped",
    "a CUPED metric: the comparison gets unadjusted unit values; the built-in readout is unchanged",
)
def _combo_cuped() -> Any:
    adjusted = MetricSpec(
        name="orders",
        missing="zero",
        decision_method=Method.cuped(
            covariates=CupedCovariate(name="prior_orders", kind="continuous")
        ),
    )
    out: dict[str, Any] = {}
    for shape, bound in (
        ("summary", summary),
        ("panel", panel),
        ("panel_with_days", lambda **options: panel(views=(DAILY, ASOF), **options)),
    ):

        def go(bound: Callable[..., tuple[Any, Any]] = bound) -> dict[str, Any]:
            seen, plain_seen = Seen(), Seen()
            experiment, reader = bound(metrics=(adjusted,))
            with reader:
                baseline = run(experiment, reader, run_id="same")
                result = run(experiment, reader, run_id="same", comparisons={"orders": [seen]})
            plain, plain_reader = bound()
            with plain_reader:
                run(plain, plain_reader, comparisons={"orders": [plain_seen]})
            methods = sorted(
                {str(value) for value in baseline.to_frame(backend="polars")["method"].to_list()}
            )
            return {
                "rows": brief(result),
                "builtin_methods": methods,
                "seen_equals_unadjusted_metric": seen.calls == plain_seen.calls,
                "first_slice": seen.calls[0],
                **builtins_equal(baseline, result),
            }

        out[shape] = outcome(go)
    return out


@call(
    "combo.day_view_options",
    "daily and as-of views with through_day, day_domain, cohort time, values, completion policy",
)
def _combo_day_view_options() -> Any:
    second = START + timedelta(days=1)
    views: dict[str, Any] = {
        "daily": DAILY,
        "daily_through_day": View.daily(through_day=second),
        "daily_day_domain": View.daily(day_domain=(START, START + timedelta(days=2))),
        "daily_values": View.daily(values=True),
        "daily_cohort": View.daily(time_basis="cohort"),
        "asof": ASOF,
        "asof_through_day": View.asof(through_day=second),
        "asof_cohort": View.asof(time_basis="cohort"),
        "asof_completion_policy": View.asof(completion_policy=True),
    }
    out: dict[str, Any] = {}
    for name, view in views.items():

        def go(view: Any = view) -> dict[str, Any]:
            seen = Seen()
            experiment, reader = panel(panel_rows(staggered_units()), views=(view,))
            with reader:
                result = run(experiment, reader, views=(view,), comparisons={"orders": [seen]})
                builtin = result.readout(view).to_frame(backend="polars")
            return {
                "rows": brief(result),
                "builtin_days": sorted({str(day) for day in builtin["ds"].to_list()}),
                "units_per_slice": [len(call["units"]) for call in seen.calls],
                "value_sum_per_slice": [
                    sum(unit["value"] for unit in call["units"]) for call in seen.calls
                ],
            }

        def without(view: Any = view) -> int:
            experiment, reader = panel(panel_rows(staggered_units()), views=(view,))
            with reader:
                return len(run(experiment, reader, views=(view,)).comparisons)

        out[name] = outcome(go)
        out[f"{name}:without_comparisons"] = outcome(without)
    return out


@call(
    "combo.decisions",
    "a plan with primary, secondary and guardrail: decisions and readout unchanged by comparisons",
)
def _combo_decisions() -> Any:
    plan = AnalysisPlan(
        primary="orders",
        secondaries=("revenue",),
        guardrails=(ExperimentMetric(metric="paid", margin_abs=0.2),),
    )
    guardrail = MetricSpec(
        name="paid", type="conversion", missing="zero", preferred_direction="increase"
    )
    adjusted = Method.cuped(covariates=CupedCovariate(name="prior_orders", kind="continuous"))
    options: dict[str, dict[str, Any]] = {
        "plain": {},
        "live": {"coherence": "live"},
        "metrics_subset": {"metrics": ["orders", "paid"]},
        "estimands": {"estimands": ["itt"]},
        "decision_method": {"decision_method": Method.unadjusted()},
        "sensitivity_methods": {"sensitivity_methods": [adjusted], "views": (OVERALL,)},
        "views_overall": {"views": (OVERALL,)},
        "views_daily": {"views": (DAILY,)},
    }
    out: dict[str, Any] = {}
    for name, extra in options.items():

        def go(extra: dict[str, Any] = extra) -> dict[str, Any]:
            experiment, reader = panel(
                metrics=(ORDERS, guardrail, REVENUE), plan=plan, views=(DAILY,)
            )
            request = {"orders": [MannWhitney()], "paid": [MeanDifferenceFromControl()]}
            with reader:
                baseline = run(experiment, reader, run_id="same", **extra)
                result = run(experiment, reader, run_id="same", comparisons=request, **extra)
            return {
                "rows": len(result.comparisons),
                "decision_families": len(result.decisions.families),
                **builtins_equal(baseline, result),
            }

        out[name] = outcome(go)
    return out


# --------------------------------------------------------------------------------------
# module.*: ComparisonResults built by hand from rows
# --------------------------------------------------------------------------------------


@call(
    "module.results_from_rows",
    "ComparisonResults(rows) with hand-made ds values: the frame's ds column type per value kind",
)
def _module_results_from_rows() -> Any:
    experiment, reader = panel(views=(DAILY,))
    with reader:
        rows = list(run(experiment, reader, comparisons={"orders": [MannWhitney()]}).comparisons)
    dated = [row for row in rows if row.ds is not None][:3]

    def with_days(*days: Any) -> dict[str, Any]:
        made = ComparisonResults(
            [dataclasses.replace(row, ds=day) for row, day in zip(dated, days, strict=True)]
        )
        frame = made.to_frame(backend="pyarrow")
        return {"ds_type": str(frame.schema.field("ds").type), "ds": frame.column("ds").to_pylist()}

    return {
        "datetimes": outcome(lambda: with_days(*(row.ds for row in dated))),
        "dates": outcome(lambda: with_days(START, START, START + timedelta(days=1))),
        "dates_and_datetimes": outcome(lambda: with_days(START, datetime(2026, 1, 2), None)),
        "iso_text": outcome(lambda: with_days("2026-01-01", "2026-01-02", "2026-01-03")),
        "labels": outcome(lambda: with_days("d1", "d10", "d2")),
        "integers": outcome(lambda: with_days(1, 10, 2)),
        "floats": outcome(lambda: with_days(1.5, 2.5, None)),
        "all_none": outcome(lambda: with_days(None, None, None)),
        "text_and_none": outcome(lambda: with_days("d1", None, "d2")),
        "integers_and_text": outcome(lambda: with_days(1, "d2", 3)),
        "date_and_text": outcome(lambda: with_days(START, "2026-01-02", None)),
        "no_rows": outcome(lambda: framed(ComparisonResults([]).to_frame(backend="polars"))),
        "not_rows": outcome(lambda: framed(ComparisonResults([1, 2]).to_frame(backend="polars"))),
        "none": outcome(lambda: len(ComparisonResults(None))),
        "generator": outcome(lambda: len(ComparisonResults(row for row in rows))),
        "row_fields": [field.name for field in dataclasses.fields(rows[0])],
        "repr_empty": repr(ComparisonResults(())),
    }


# --------------------------------------------------------------------------------------
# directed.*: one behaviour each, added where the calls above see it once or not at all
# --------------------------------------------------------------------------------------


class Scrambling(PairwiseComparison):
    """Overwrites both of its arrays after reading them."""

    def compare(self, treatment, control):
        gap = float(treatment.sum() - control.sum())
        treatment[:] = -1.0
        control[:] = -1.0
        return ComparisonResult(estimate=gap)


@call(
    "directed.pairwise_arrays",
    "compare gets fresh, writable, one-dimensional float64 arrays in slice order for every pair",
)
def _directed_pairwise_arrays() -> Any:
    seen, after = PairSeen(), PairSeen()
    after.name = "after-scrambling"
    values = {"C": (4.0, 1.0, 2.0), "B": (8.0, 3.0), "A": (5.0, 9.0, 7.0, 6.0)}
    recorded = compared(*small(values), {"orders": [seen, Scrambling(), after]})
    return {"run": recorded, "seen": seen.calls, "after_scrambling": after.calls}


@call(
    "directed.two_segment_properties",
    "a view segmented by two properties: the row's segment joins their names with a comma",
)
def _directed_two_segment_properties() -> Any:
    both = (BreakoutIdentity("region", None), BreakoutIdentity("cluster_id", None))
    one = (BreakoutIdentity("cluster_id", None),)
    out: dict[str, Any] = {}
    for name, make in (
        ("breakout_both", lambda: (View.breakout(both),)),
        ("breakout_all", lambda: (View.breakout(()),)),
        ("breakout_each", lambda: (View.breakout(REGION), View.breakout(one))),
        ("daily_both", lambda: (View.daily(segment=both),)),
        ("asof_one", lambda: (View.asof(segment=one),)),
    ):
        out[name] = outcome(
            lambda make=make: compared(
                *panel(views=make(), breakouts=("region", "cluster_id")),
                {"orders": [Fixed()]},
                short=True,
            )
        )
    return out


@call(
    "directed.warehouse_without_control_units",
    "definitions whose control arm has no assigned units, with and without a declared allocation",
)
def _directed_warehouse_without_control_units() -> Any:
    events = event_rows([unit for unit in UNITS if unit["arm"] != "C"])
    out: dict[str, Any] = {}
    for name, allocation in (("no_allocation", False), ("allocation", True)):

        def go(*, allocation: bool = allocation) -> dict[str, Any]:
            seen = Seen(by_unit=True)
            with warehouse(events, allocation=allocation) as (experiment, reader, _con):
                result = run(experiment, reader, comparisons={"orders": [seen, MannWhitney()]})
                return {"rows": brief(result), "evaluate_calls": len(seen.calls)}

        out[name] = outcome(go)
    return out


@call(
    "directed.warehouse_roster",
    "definitions without a declared allocation: treatments in sorted label order, as the artifact's",
)
def _directed_warehouse_roster() -> Any:
    with warehouse(allocation=False) as (experiment, reader, con):
        out = {
            "definitions": outcome(
                lambda: brief(run(experiment, reader, comparisons={"orders": [MannWhitney()]}))
            )
        }
        adopted, adopted_reader = published(experiment, reader, con)
        with adopted_reader:
            out["artifact"] = outcome(
                lambda: brief(run(adopted, adopted_reader, comparisons={"orders": [MannWhitney()]}))
            )
    return out


class Bounded(PairwiseComparison):
    """``compare`` returns the result it was built with."""

    def __init__(self, name: str, **fields: float) -> None:
        self.name, self.fields = name, fields

    def compare(self, treatment, control):
        return ComparisonResult(**self.fields)


@call(
    "directed.result_bounds",
    "each bound of a result once more, from compare on daily slices: kept at the bound, refused past it",
)
def _directed_result_bounds() -> Any:
    interval = {"estimate": 0.5, "lower": 0.0, "upper": 1.0}
    bounds: dict[str, dict[str, float]] = {
        "p_zero": {"p_value": 0.0},
        "p_one": {"p_value": 1.0},
        "p_below_zero": {"p_value": down(0.0)},
        "p_above_one": {"p_value": up(1.0)},
        "level_just_above_zero": {**interval, "level": up(0.0)},
        "level_just_below_one": {**interval, "level": down(1.0)},
        "level_zero": {**interval, "level": 0.0},
        "level_one": {**interval, "level": 1.0},
        "interval_point": {"estimate": 3.0, "lower": 3.0, "upper": 3.0, "level": 0.5},
        "interval_reversed": {"p_value": 0.5, "lower": up(3.0), "upper": 3.0, "level": 0.5},
        "estimate_at_lower": {"estimate": 0.0, "lower": 0.0, "upper": 1.0, "level": 0.5},
        "estimate_at_upper": {"estimate": 1.0, "lower": 0.0, "upper": 1.0, "level": 0.5},
        "estimate_below_lower": {"estimate": down(0.0), "lower": 0.0, "upper": 1.0, "level": 0.5},
        "estimate_above_upper": {"estimate": up(1.0), "lower": 0.0, "upper": 1.0, "level": 0.5},
    }
    kept = (
        "p_zero",
        "p_one",
        "level_just_above_zero",
        "level_just_below_one",
        "interval_point",
        "estimate_at_lower",
        "estimate_at_upper",
    )
    out: dict[str, Any] = {
        "kept_together": compared(
            *panel(views=(DAILY,)),
            {"paid": [Bounded(name, **bounds[name]) for name in kept]},
            short=True,
        )
    }
    for name in sorted(set(bounds) - set(kept)):
        out[name] = compared(
            *panel(views=(DAILY,)), {"paid": [Bounded(name, **bounds[name])]}, short=True
        )
    return out


@call(
    "directed.coded_error_item",
    "a user's coded error whose context names a result class still passes through unchanged",
)
def _directed_coded_error_item() -> Any:
    def own(item: str) -> Callable[[], BaseException]:
        return lambda: InvalidRequestError("mine", code="user.own_code", context={"item": item})

    out: dict[str, Any] = {}
    for item in ("ComparisonResult", "ComparisonUnavailable", "SomethingElse"):
        out[f"evaluate:{item}"] = refused(*small(), {"orders": [Raising(own(item))]})
        out[f"compare:{item}"] = refused(*small(), {"orders": [RaisingPair(own(item))]})
    return out


@call(
    "directed.only_control_present",
    "days before any treatment enters, daily and as-of: neither evaluate nor compare is called",
)
def _directed_only_control_present() -> Any:
    units = study_units(79, per_arm=2, days=4)
    for unit in units:
        unit["exposed"] = {"C": 0, "B": 2, "A": 3}[unit["arm"]]
    seen, pairs = Seen(), PairSeen()
    recorded = compared(
        *panel(panel_rows(units), views=(DAILY, ASOF), metrics=(ORDERS,)),
        {"orders": [seen, pairs]},
        short=True,
    )
    return {
        "run": recorded,
        "evaluate_calls": [(c["control"], c["treatments"], len(c["units"])) for c in seen.calls],
        "compare_calls": [(len(c["treatment"]), len(c["control"])) for c in pairs.calls],
    }


READOUT_COLUMNS = (
    "metric",
    "group_id",
    "ds",
    "n_control",
    "n_treat",
    "mean_control",
    "mean_treat",
    "abs_diff",
    "abs_se",
    "abs_lb",
    "abs_ub",
    "abs_reference_df",
    "p_value",
)


@call(
    "directed.builtin_beside_welch",
    "the built-in readout's numbers in the same run as WelchDifference on the same units",
)
def _directed_builtin_beside_welch() -> Any:
    experiment, reader = panel(views=(DAILY,), metrics=(ORDERS,))
    with reader:
        result = run(experiment, reader, comparisons={"orders": [WelchDifference()]})
    out: dict[str, Any] = {"rows": brief(result)}
    for name, view in (("overall", OVERALL), ("daily", DAILY)):
        frame = result.readout(view).to_frame(backend="polars")
        out[name] = frame.select([column for column in READOUT_COLUMNS if column in frame.columns])
    return out


@call(
    "directed.panel_nonrandomized",
    "a panel with an observational or encouragement design, with and without a daily view",
)
def _directed_panel_nonrandomized() -> Any:
    observational = Observational(
        control_group="C", adjustment=AdjustmentSet(covariates=("prior_orders",))
    )
    two = [unit for unit in UNITS if unit["arm"] != "A"]
    designs: dict[str, dict[str, Any]] = {
        "observational": {"design": observational},
        "encouragement": {"design": encouragement_design(), "uptake": "took_up"},
    }
    out: dict[str, Any] = {}
    for name, options in designs.items():
        for views in ((), (DAILY,)):
            label = f"{name}:{'daily' if views else 'overall'}"

            def bound(options: Any = options, views: Any = views) -> tuple[Any, Any]:
                rows = with_uptake(panel_rows(two))
                return panel(rows, views=views, metrics=(ORDERS,), **options)

            out[label] = outcome(lambda b=bound: refused(*b(), {"orders": [Fixed()]}))
    return out


@call(
    "directed.execution_context_of_another_source",
    "execution_context= opened on another source built from the same rows is refused",
)
def _directed_execution_context_of_another_source() -> Any:
    source = from_unit_panel(
        table(panel_rows()),
        unit="unit",
        group="arm",
        date="ds",
        exposure_date="exposed_on",
        control="C",
        metrics=[ORDERS],
    )
    scope = EvidenceScope(
        metrics=tuple(source.context.metrics),
        configs=tuple(source.context.configs),
        execution=True,
    )
    out: dict[str, Any] = {}
    for name, comparisons in (("with", {"orders": [Fixed()]}), ("without", None)):
        context = EvidenceExecutionContext(evidence_provider(source), scope, run_id="shared")
        context.open()
        try:
            out[name] = refused(
                *panel(metrics=(ORDERS,), design=None, control="C"),
                comparisons,
                execution_context=context,
            )
        finally:
            context.close()
    return out


@call(
    "directed.warehouse_one_day_view",
    "definitions with one day view beside the whole window: not_built rows for that view alone",
)
def _directed_warehouse_one_day_view() -> Any:
    out: dict[str, Any] = {}
    with warehouse() as (experiment, reader, _con):
        for name, view in (("daily", DAILY), ("asof", ASOF)):
            selected = experiment.with_views(view)
            out[name] = outcome(
                lambda e=selected: brief(run(e, reader, comparisons={"orders": [MannWhitney()]}))
            )
    return out


@call(
    "directed.warehouse_mixed_assignment",
    "a warehouse unit assigned to two arms: excluded units are no arm of their own; refused by default",
)
def _directed_warehouse_mixed_assignment() -> Any:
    twice = {**event_rows()[0], "group_id": "B", "ts": datetime(2026, 1, 1, 9, 30)}
    out: dict[str, Any] = {}
    for policy in ("error", "warn", "exclude"):

        def go(policy: str = policy) -> dict[str, Any]:
            seen = Seen(by_unit=True)
            with warehouse(
                [*event_rows(), twice], binding={"on_mixed_assignment": policy}, allocation=False
            ) as (experiment, reader, _con):
                result = run(experiment, reader, comparisons={"orders": [seen, MannWhitney()]})
                return {"rows": brief(result), "seen": seen.calls}

        out[policy] = outcome(go)
    return out


@call(
    "directed.pre_exposure_rows",
    "panel rows dated before a unit's exposure: what the total, daily and as-of slices hold",
)
def _directed_pre_exposure_rows() -> Any:
    units = study_units(91, per_arm=2)
    out: dict[str, Any] = {}
    for name, exposed in (
        ("all_from_day_2", {"C": 1, "B": 1, "A": 1}),
        ("staggered", {"C": 1, "B": 0, "A": 2}),
    ):
        rows = [
            {**row, "exposed_on": START + timedelta(days=exposed[row["arm"]])}
            for row in panel_rows(units)
        ]
        out[name] = observed(
            lambda rows=rows: panel(rows, views=(DAILY, ASOF), metrics=(ORDERS,)),
            MeanDifferenceFromControl(),
        )
    return out


@call(
    "directed.large_panel",
    "a panel past the dense day kernel's size (3,400 units x 100 days): slices against direct sums",
)
def _directed_large_panel() -> Any:
    units, days = 3400, 100
    index = np.arange(units * days)
    unit, day = index // days, index % days
    orders = ((unit * 7 + day * 13 + (unit * day) % 11) % 5).astype(float)
    treated = unit % 2 == 1
    frame = pl.DataFrame(
        {
            "unit": unit,
            "arm": np.where(treated, "T", "C"),
            "ds": (np.datetime64(START.isoformat()) + day.astype("timedelta64[D]")),
            "exposed_on": np.full(len(index), np.datetime64(START.isoformat())),
            "orders": orders,
        }
    ).with_columns(pl.col("ds").cast(pl.Date), pl.col("exposed_on").cast(pl.Date))
    by_day = orders.reshape(units, days)
    is_treated = treated.reshape(units, days)[:, 0]
    daily = by_day[is_treated].mean(axis=0) - by_day[~is_treated].mean(axis=0)
    running = by_day.cumsum(axis=1)
    asof = running[is_treated].mean(axis=0) - running[~is_treated].mean(axis=0)
    experiment, reader = from_frame(
        frame,
        shape="panel",
        unit="unit",
        group="arm",
        date="ds",
        exposure_date="exposed_on",
        control="C",
        metrics=[ORDERS],
    )
    experiment = experiment.with_views(DAILY, ASOF)
    with reader:
        result = run(experiment, reader, comparisons={"orders": [MeanDifferenceFromControl()]})
    rows = list(result.comparisons)
    found = {view: [row.estimate for row in rows if row.view == view] for view in ("daily", "asof")}
    return {
        "row_count": len(rows),
        "counts": sorted({(row.view, row.n_control, row.n_treatment) for row in rows}),
        "unavailable": sorted({str(row.unavailable_reason) for row in rows}),
        "days_in_order": [row.ds for row in rows if row.view == "daily"]
        == [datetime(2026, 1, 1) + timedelta(days=offset) for offset in range(days)],
        "total": [row.estimate for row in rows if row.view == "total"],
        "daily_first_and_last": [found["daily"][0], found["daily"][-1]],
        "asof_first_and_last": [found["asof"][0], found["asof"][-1]],
        "daily_sum": float(np.sum(found["daily"])),
        "asof_sum": float(np.sum(found["asof"])),
        "daily_equals_direct": found["daily"] == daily.tolist(),
        "asof_equals_direct": found["asof"] == asof.tolist(),
    }


@call(
    "directed.wrong_arms_named",
    "wrong keys from evaluate: the refusal names the keys returned and the treatments, in any order",
)
def _directed_wrong_arms_named() -> Any:
    good = ComparisonResult(estimate=1.0)
    three = {"C": (1.0, 2.0), "B": (2.0, 3.0), "A": (4.0, 5.0)}
    out: dict[str, Any] = {}
    for name, make in (
        ("missing_one", lambda control, treatments: {treatments[0]: good}),
        ("control_too", lambda control, treatments: dict.fromkeys((control, *treatments), good)),
        ("unknown_too", lambda control, treatments: dict.fromkeys((*treatments, "Z"), good)),
        ("none_of_them", lambda control, treatments: {}),
    ):
        experiment, reader = small(three)
        try:
            with reader:
                run(experiment, reader, comparisons={"orders": [Returning(make)]})
        except InvalidRequestError as error:
            returned, _, asked = error.context["reason"].partition("!=")
            out[name] = {
                "code": error.code,
                "returned": sorted(returned.split("'")[1::2]),
                "asked": sorted(asked.split("'")[1::2]),
            }
    return out


@call(
    "directed.warehouse_decisions",
    "definitions with a primary and a secondary: the decisions are those of a run without comparisons",
)
def _directed_warehouse_decisions() -> Any:
    with warehouse() as (experiment, reader, _con):
        baseline = run(experiment, reader, run_id="same")
        result = run(experiment, reader, run_id="same", comparisons={"orders": [MannWhitney()]})
    return {
        "decisions_close": rounded(norm(baseline.decisions)) == rounded(norm(result.decisions)),
        "families": len(result.decisions.families),
        "verdict": rounded(norm(result.decisions.program)),
        "comparison_rows": len(result.comparisons),
    }


@call(
    "directed.conversion_on_several_days",
    "a panel whose 0/1 column is 1 on several days of a unit: whole window and days, with and without",
)
def _directed_conversion_on_several_days() -> Any:
    rows = [{**row, "paid": float(row["orders"] > 0)} for row in panel_rows()]
    out: dict[str, Any] = {}
    for name, views in (("overall", ()), ("with_days", (DAILY, ASOF))):

        def go(request: Any, views: Any = views) -> list[str]:
            experiment, reader = panel(rows, views=views, metrics=(PAID,))
            with reader:
                return brief(run(experiment, reader, comparisons=request))

        out[name] = outcome(lambda go=go: go({"paid": [MeanDifferenceFromControl()]}))
        out[f"{name}:without_comparisons"] = outcome(lambda go=go: go(None))
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
