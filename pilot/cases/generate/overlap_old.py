"""Snapshot of the public behaviour of overlapping-experiment analysis in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/overlap_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python overlap_old.py write <path.json>      record every call's public output
    python overlap_old.py compare <path>         recompute and print every difference; exit 1 if any
    python overlap_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only names without a leading underscore are imported, from modules without one. One of them,
``overlap_digest``, is internal all the same: no page names it and no package exports it. Inputs are
literal or seeded; nothing touches the network, and the only files are DuckDB databases and
definitions inside temporary directories.

A pair's warehouse receipt hashes the resolved path of its database file, so that identity and
every digest computed over it differ between two temporary directories.
``warehouse.registered_pair`` runs in two directories and records each leaf that differs as
``<varies with database path>`` (``both_runs``). Every other call that reads a database file runs
once and leaves those fields out (``stable_receipt``, ``stable_read``, ``read_attachment``).

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import file_digest, sha256
from html import unescape
from itertools import product
from math import inf, nan, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import pandas as pd
import polars as pl
import pyarrow as pa

from increment import (
    AnalysisPlan,
    MetricSpec,
    Randomized,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    load_definitions,
    workflows,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
)
from increment.assignment import compile_allocation
from increment.dashboard import DashboardConfig, dashboard_html, prepare_dashboard
from increment.digest import canonical_json_bytes
from increment.estimators import IndependentBernoulliOrder, SwitchbackAssignment, SwitchbackWindow
from increment.overlap import (
    CombinationFeed,
    CombinationRegistration,
    ExperimentIdentity,
    FocalStudy,
    InteractionCombination,
    InteractionDuckDBSource,
    InteractionHistory,
    InteractionInventory,
    InteractionTable,
    InventoryEntry,
    ObservedInventory,
    OverlapCapture,
    OverlapClaim,
    OverlapEvidence,
    OverlapFactor,
    OverlapFeed,
    OverlapLaw,
    OverlapMetric,
    OverlapPlan,
    OverlapResult,
    OverlapSdkArchive,
    SourceFact,
    SourceGenerationManifest,
    StudyFeedFact,
    analyze_interaction_scan,
    analyze_overlap,
    bind_interaction_scan,
    capture_interaction_scan,
    capture_overlap_frame,
    capture_overlap_warehouse,
    freeze_interaction_scan,
    interaction_duckdb_fact,
    interaction_metric_sha256,
    prepare_interactions,
    sdk_overlap_decision,
    sdk_overlap_plan,
    simulate_overlap,
)
from increment.query.overlap import bind_overlap_warehouse

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

CELLS = ("00", "10", "01", "11")
ROLES = ("roster", "decisions", "deliveries", "outcomes")
PENDING = object()  # an outcome row that exists but is not finalized
ABSENT = object()  # no outcome row at all
MAX_EXACT = 2**53 - 1
VARIES = "<varies with database path>"


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def each(names: Sequence[str], thunk: Callable[[str], Any]) -> dict[str, Any]:
    """One named sub-result per name; each records its value or the error it raised."""
    return {name: attempt(lambda name=name: thunk(name)) for name in names}


def cases(table: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """One named sub-result per thunk."""
    return {name: attempt(thunk) for name, thunk in table.items()}


# --------------------------------------------------------------------------------------
# The registered pair: plan, source receipt and the four per-unit inputs
# --------------------------------------------------------------------------------------

ENTRY = datetime(2026, 1, 1, tzinfo=UTC)
REGISTERED = ENTRY - timedelta(days=1)
START = ENTRY + timedelta(hours=1)
END = ENTRY + timedelta(days=7)
CUTOFF = END + timedelta(minutes=1)


def metric(
    name: str = "orders",
    kind: str = "mean",
    role: str = "primary",
    better: str = "higher",
    **fields: Any,
) -> OverlapMetric:
    return OverlapMetric(
        name=name,
        unit=fields.pop("unit", f"{name} per account"),
        definition_sha256=fields.pop("definition_sha256", digest(name)),
        kind=kind,
        role=role,
        better=better,
        **fields,
    )


def claim(metric_name: str, contrast: str, alternative: str) -> OverlapClaim:
    return OverlapClaim(metric=metric_name, contrast=contrast, alternative=alternative)


ORDERS = metric()
COST = metric("cost", role="guardrail", better="lower", margin_abs=0.05)
CONVERTED = metric("converted", kind="binary_mean", role="secondary", unit="proportion")
GUIDE_CLAIMS = (
    claim("orders", "b_given_a_on", "benefit"),
    claim("orders", "joint_launch", "benefit"),
    claim("orders", "interaction", "difference"),
    claim("cost", "joint_launch", "noninferiority"),
)


def factor(name: str, off_weight: int = 1, on_weight: int = 1, **fields: Any) -> OverlapFactor:
    return OverlapFactor(
        **{
            "target": f"target-{name}",
            "experiment": f"experiment-{name}",
            "revision": f"rev-{name}",
            "off": "off",
            "on": "on",
            "off_weight": off_weight,
            "on_weight": on_weight,
            "arm_draw_id": f"arm-draw-{name}",
            "layer": None,
            **fields,
        }
    )


def law(**fields: Any) -> OverlapLaw:
    return OverlapLaw(
        **{
            "scheme": "independent_unit_bernoulli",
            "origin": "external",
            "archive_sha256": (digest("archive a"), digest("archive b")),
            "gate_basis": "preassigned_roster",
            "admission": "both_guaranteed",
            "rule_source_id": "synthetic-randomization-service",
            "rule_version": "v1",
            "serving_barrier_id": "common-entry-barrier",
            **fields,
        }
    )


def plan_fields(**fields: Any) -> dict[str, Any]:
    return {
        "study_id": "checkout-and-promotion",
        "unit_namespace": "accounts",
        "population_id": "both-eligible",
        "eligibility_rule_sha256": digest("accounts offered checkout and promotion"),
        "enrollment_rule_sha256": digest("all eligible accounts randomized"),
        "registered_at": REGISTERED,
        "entry_open": ENTRY,
        "start": START,
        "end": END,
        "target": "jointly_eligible",
        "a": factor("a"),
        "b": factor("b"),
        "law": law(),
        "metrics": (ORDERS, COST),
        "claims": GUIDE_CLAIMS,
        "alpha": 0.05,
        **fields,
    }


def plan(**fields: Any) -> OverlapPlan:
    """An external-randomizer plan; ``fields`` replace the registered defaults."""
    return OverlapPlan(**plan_fields(**fields))


def gated(base: OverlapPlan | None = None, **fields: Any) -> OverlapPlan:
    """A plan whose population is the units both gates admitted."""
    values = plan_fields(
        target="jointly_eligible_and_enrolled", law=law(admission="joint_gate_required"), **fields
    )
    return OverlapPlan(**values)


def feed(role: str, covered_from: datetime, complete_through: datetime | None) -> OverlapFeed:
    return OverlapFeed(
        role=role,
        source_id=f"demo-{role}",
        version="snapshot-1",
        recipe_sha256=digest(f"demo-recipe:{role}"),
        covered_from=covered_from,
        complete_through=complete_through,
    )


def receipt(study: OverlapPlan, *, cutoff: datetime = CUTOFF, **fields: Any) -> OverlapCapture:
    """The producer's declaration for the four inputs; ``fields`` replace capture fields."""
    windows = (
        ("roster", study.entry_open, study.start),
        ("decisions", study.entry_open, study.start),
        ("deliveries", study.entry_open, min(study.end, cutoff)),
        ("outcomes", study.start, min(study.end, cutoff)),
    )
    return OverlapCapture(
        **{
            "generation_id": "synthetic-window-v1",
            "origin": study.law.origin,
            "law_sha256": study.law_sha256,
            "archive_sha256": study.law.archive_sha256,
            "cutoff": cutoff,
            "feeds": tuple(feed(role, first, last) for role, first, last in windows),
            **fields,
        }
    )


def with_feed(capture: OverlapCapture, role: str, **fields: Any) -> OverlapCapture:
    """The same receipt with one feed's declaration changed."""
    feeds = tuple(
        item.model_copy(update=fields) if item.role == role else item for item in capture.feeds
    )
    return capture.model_copy(update={"feeds": feeds})


def spread(n: int, mean: float, scale: float = 0.125) -> list[float]:
    """``n`` fixed dyadic values around ``mean``; no generator state."""
    return [mean + ((7 * i) % 13 - 6) * scale for i in range(n)]


def hits(n: int, k: int) -> list[float]:
    """``k`` ones and ``n - k`` zeros, interleaved by a fixed rule."""
    out = [0.0] * n
    for j in range(k):
        out[(j * n) // k] = 1.0
    return out


def cell_values(
    sizes: Sequence[int],
    means: Sequence[float] = (10.0, 14.0, 13.0, 12.0),
    *,
    cost: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    rate: Sequence[float] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Per-unit outcome values by assignment cell, for the metrics a plan may register."""
    out = {}
    for index, cell in enumerate(CELLS):
        n = sizes[index]
        orders = spread(n, means[index])
        costs = spread(n, cost[index], 2.0**-7)
        converted = hits(n, round(n * rate[index])) if rate is not None else [0.0] * n
        out[cell] = [
            {"orders": orders[i], "cost": costs[i], "converted": converted[i]} for i in range(n)
        ]
    return out


def unit_rows(
    study: OverlapPlan,
    values: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    cutoff: datetime = CUTOFF,
    deliver: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Roster, first decisions, deliveries and outcomes for jointly eligible assigned units."""
    archives = study.law.archive_sha256
    rows: dict[str, list[dict[str, Any]]] = {role: [] for role in ROLES}
    for cell in CELLS:
        for index, outcome in enumerate(values.get(cell, ())):
            unit = {"study_id": study.study_id, "unit_id": f"account-{cell}-{index}"}
            roster = {
                **unit,
                "entry_at": study.entry_open,
                "eligible_a": True,
                "eligible_b": True,
                "eligibility_at_a": study.entry_open,
                "eligibility_at_b": study.entry_open,
            }
            if preassigned(study):
                roster.update(
                    gate_a=True,
                    gate_b=True,
                    gate_at_a=study.entry_open + timedelta(seconds=1),
                    gate_at_b=study.entry_open + timedelta(seconds=2),
                )
            rows["roster"].append(roster)
            for side, (item, bit) in enumerate(zip((study.a, study.b), cell, strict=True)):
                on = bit == "1"
                rows["decisions"].append(
                    {
                        **unit,
                        "target": item.target,
                        "decided_at": study.entry_open + timedelta(minutes=side + 1),
                        "revision": item.revision,
                        "archive_sha256": archives[side],
                        "selected_experiment": item.experiment,
                        "status": "assigned",
                        "arm": item.on if on else item.off,
                        "assigned_weight": item.on_weight if on else item.off_weight,
                    }
                )
                if deliver and on:
                    rows["deliveries"].append(
                        {
                            **unit,
                            "event_id": f"{cell}-{index}:{side}",
                            "target": item.target,
                            "experiment": item.experiment,
                            "revision": item.revision,
                            "delivered_arm": item.on,
                            "delivered_at": study.start,
                        }
                    )
            for registered in study.metrics:
                value = outcome.get(registered.name, ABSENT)
                if value is ABSENT:
                    continue
                rows["outcomes"].append(
                    {
                        **unit,
                        "metric": registered.name,
                        "definition_sha256": registered.definition_sha256,
                        "window_start": study.start,
                        "window_end": study.end,
                        "value": None if value is PENDING else value,
                        "finalized_at": None if value is PENDING else cutoff,
                    }
                )
    return rows


_TS = pa.timestamp("us", "UTC")
SCHEMAS = {
    "roster": {
        "study_id": pa.string(),
        "unit_id": pa.string(),
        "entry_at": _TS,
        "eligible_a": pa.bool_(),
        "eligible_b": pa.bool_(),
        "eligibility_at_a": _TS,
        "eligibility_at_b": _TS,
        "gate_a": pa.bool_(),
        "gate_b": pa.bool_(),
        "gate_at_a": _TS,
        "gate_at_b": _TS,
    },
    "decisions": {
        "study_id": pa.string(),
        "unit_id": pa.string(),
        "target": pa.string(),
        "decided_at": _TS,
        "revision": pa.string(),
        "archive_sha256": pa.string(),
        "selected_experiment": pa.string(),
        "status": pa.string(),
        "arm": pa.string(),
        "assigned_weight": pa.int64(),
    },
    "deliveries": {
        "study_id": pa.string(),
        "event_id": pa.string(),
        "unit_id": pa.string(),
        "target": pa.string(),
        "experiment": pa.string(),
        "revision": pa.string(),
        "delivered_arm": pa.string(),
        "delivered_at": _TS,
    },
    "outcomes": {
        "study_id": pa.string(),
        "unit_id": pa.string(),
        "metric": pa.string(),
        "definition_sha256": pa.string(),
        "window_start": _TS,
        "window_end": _TS,
        "value": pa.float64(),
        "finalized_at": _TS,
    },
}


def tables(rows: Mapping[str, list[dict[str, Any]]], *, gates: bool = True) -> dict[str, pa.Table]:
    """The four inputs as typed Arrow tables; ``gates`` keeps the roster's gate columns."""
    out = {}
    for role in ROLES:
        schema = pa.schema(
            [(name, kind) for name, kind in SCHEMAS[role].items() if gates or name[:4] != "gate"]
        )
        out[role] = pa.Table.from_pylist(rows[role], schema=schema)
    return out


def preassigned(study: OverlapPlan) -> bool:
    return study.law.gate_basis == "preassigned_roster"


def as_backend(frames: Mapping[str, pa.Table], backend: str) -> dict[str, Any]:
    """The same four tables in another dataframe library."""
    if backend == "pyarrow":
        return dict(frames)
    if backend == "polars":
        return {role: pl.from_arrow(frame) for role, frame in frames.items()}
    if backend == "pandas_arrow":
        return {role: frame.to_pandas(types_mapper=pd.ArrowDtype) for role, frame in frames.items()}
    assert backend == "pandas_numpy", backend
    return {role: frame.to_pandas() for role, frame in frames.items()}


def capture_frames(
    study: OverlapPlan,
    rows: Mapping[str, list[dict[str, Any]]],
    *,
    capture: OverlapCapture | None = None,
    backend: str = "pyarrow",
) -> OverlapEvidence:
    return capture_overlap_frame(
        study,
        capture=receipt(study) if capture is None else capture,
        **as_backend(tables(rows, gates=preassigned(study)), backend),
    )


def cell_means(evidence: Any) -> list[Any]:
    """Each cell's exact retained mean, where the cell has one."""
    return [cell.mean_fraction() if cell.anchor is not None else None for cell in evidence.cells]


def read_result(result: OverlapResult, view: str = "result") -> dict[str, Any]:
    """A result as recorded: all of it, all but the echoed plan and receipt, or its rows."""
    if view == "whole":
        value: Any = result
    elif view == "result":
        echoed = ("plan", "capture")
        value = {
            name: getattr(result, name) for name in type(result).model_fields if name not in echoed
        }
    elif view == "delivery":
        value = {
            "delivery_counts": result.delivery_counts,
            "joint_decision": result.joint_decision,
            "rollout": result.rollout,
        }
    else:
        assert view == "rows", view
        value = {
            "rows": result.rows,
            "joint_decision": result.joint_decision,
            "rollout": result.rollout,
        }
    return {
        "value": value,
        "result_sha256": result.result_sha256,
        "target_count": result.target_count,
    }


def read_evidence(evidence: OverlapEvidence, *, view: str = "result") -> dict[str, Any]:
    """What a user reads from captured evidence: its identity, exact means and the readout.

    ``view="whole"`` records the evidence and the result in full. ``"result"`` leaves out the
    plan and receipt the result echoes, and ``"rows"`` keeps the readout rows and decisions;
    both digests still cover everything left out.
    """
    out: dict[str, Any] = {
        "evidence_sha256": evidence.evidence_sha256,
        "result": attempt(lambda: read_result(analyze_overlap(evidence), view)),
    }
    if view in ("whole", "result"):
        out["means"] = cell_means(evidence)
    if view == "whole" or "$raised" in out["result"]:
        out["evidence"] = evidence
    return out


def pair(
    study: OverlapPlan,
    values: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    capture: OverlapCapture | None = None,
    backend: str = "pyarrow",
    edit: Callable[[dict[str, list[dict[str, Any]]]], Any] | None = None,
    view: str = "result",
    **options: Any,
) -> dict[str, Any]:
    """Capture per-unit rows through the dataframe path and read the result."""
    rows = unit_rows(study, values, **options)
    if edit is not None:
        edit(rows)
    return read_evidence(capture_frames(study, rows, capture=capture, backend=backend), view=view)


BALANCED = (40, 40, 40, 40)


def standard(sizes: Sequence[int] = BALANCED, **fields: Any) -> dict[str, list[dict[str, Any]]]:
    return cell_values(sizes, **fields)


# --------------------------------------------------------------------------------------
# Guide: docs/guides/overlapping-experiments.md, examples/overlap.py as its shell block runs it
# --------------------------------------------------------------------------------------

# tests/fixtures/overlap/sdk_config.json, the archive the guide's command passes, byte for byte.
SDK_CONFIG = (
    b'{\n  "protocol": 1,\n  "revision": "archive-v1",\n  "layers": [],\n  "experiments": [\n'
    b'    {\n      "key": "A", "enrollment_bps": 10000,\n'
    b'      "arms": [{"key": "off", "weight_bps": 2500}, {"key": "on", "weight_bps": 7500}]\n'
    b"    },\n"
    b'    {\n      "key": "B", "enrollment_bps": 10000,\n'
    b'      "arms": [{"key": "off", "weight_bps": 7500}, {"key": "on", "weight_bps": 2500}]\n'
    b"    }\n  ]\n}\n"
)


def sdk_plan(a_config: Any, b_config: Any = None, **fields: Any) -> OverlapPlan:
    """``sdk_overlap_plan`` with the guide example's registration; ``fields`` replace arguments."""
    arguments = {
        "a_config": a_config,
        "a_target": "A",
        "a_experiment": "A",
        "a_off": "off",
        "a_on": "on",
        "b_config": a_config if b_config is None else b_config,
        "b_target": "B",
        "b_experiment": "B",
        "b_off": "off",
        "b_on": "on",
        "study_id": "checkout-and-promotion",
        "unit_namespace": "accounts",
        "population_id": "both-eligible",
        "eligibility_rule_sha256": digest("accounts offered checkout and promotion"),
        "enrollment_rule_sha256": digest("all eligible accounts randomized"),
        "serving_barrier_id": "one-hour-barrier",
        "registered_at": REGISTERED,
        "entry_open": ENTRY,
        "start": START,
        "end": END,
        "target": "jointly_eligible",
        "metrics": (ORDERS, COST),
        "claims": GUIDE_CLAIMS,
        "alpha": 0.05,
        **fields,
    }
    return sdk_overlap_plan(**arguments)


def sdk_rows(
    study: OverlapPlan,
    raw: bytes,
    n: int,
    *,
    config: Any = None,
    cutoff: datetime = CUTOFF,
    outcome: Callable[[int, int, int], Mapping[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """The guide example's inputs: allocator decisions for ``n`` accounts and their outcomes."""
    evaluator = compile_allocation(json.loads(raw))
    archive = OverlapSdkArchive.from_bytes(raw) if config is None else config
    rows: dict[str, list[dict[str, Any]]] = {role: [] for role in ROLES}
    for i in range(n):
        unit = {"study_id": study.study_id, "unit_id": f"account-{i}"}
        rows["roster"].append(
            {
                **unit,
                "entry_at": study.entry_open,
                "eligible_a": True,
                "eligible_b": True,
                "eligibility_at_a": study.entry_open,
                "eligibility_at_b": study.entry_open,
            }
        )
        on = []
        assigned = True
        for j, item in enumerate((study.a, study.b), start=1):
            decision = evaluator.decide(item.target, unit["unit_id"])
            rows["decisions"].append(
                sdk_overlap_decision(
                    **unit,
                    config=archive,
                    decision=decision,
                    decided_at=study.entry_open + timedelta(minutes=j),
                )
            )
            assigned = assigned and decision["status"] == "assigned"
            is_on = decision["arm"] == item.on
            on.append(int(is_on))
            if is_on:
                rows["deliveries"].append(
                    {
                        **unit,
                        "event_id": f"{i}:{j}",
                        "target": item.target,
                        "experiment": item.experiment,
                        "revision": item.revision,
                        "delivered_arm": item.on,
                        "delivered_at": study.start,
                    }
                )
        if not assigned:
            continue
        a, b = on
        values = (
            {"orders": 10.0 + 4 * a + 3 * b - 5 * a * b + (i % 13 - 6) / 40.0}
            | {"cost": 1.0 + (i % 13 - 6) / 40.0}
            if outcome is None
            else outcome(i, a, b)
        )
        for registered in study.metrics:
            rows["outcomes"].append(
                {
                    **unit,
                    "metric": registered.name,
                    "definition_sha256": registered.definition_sha256,
                    "window_start": study.start,
                    "window_end": study.end,
                    "value": values[registered.name],
                    "finalized_at": cutoff,
                }
            )
    return rows


def guide_example(n: int) -> dict[str, Any]:
    archive = OverlapSdkArchive.from_bytes(SDK_CONFIG)
    study = sdk_plan(archive)
    rows = sdk_rows(study, SDK_CONFIG, n, config=archive)
    evidence = capture_overlap_frame(study, capture=receipt(study), **tables(rows, gates=False))
    return read_evidence(evidence, view="whole")


@call("guide.overlap_example", "Guide: examples/overlap.py, 2,400 accounts from the SDK archive")
def _guide_overlap_example() -> Any:
    return guide_example(2400)


@call("guide.overlap_example_three_accounts", "Guide: the same example with three accounts")
def _guide_overlap_example_three() -> Any:
    return guide_example(3)


def power_plan(**fields: Any) -> OverlapPlan:
    """examples/overlap_power.py: checkout at 20% and promotion at 10%, one interaction claim."""

    def side(name: str, on_percent: int) -> OverlapFactor:
        return OverlapFactor(
            target=name,
            experiment=name,
            revision="1",
            off="off",
            on="on",
            off_weight=100 - on_percent,
            on_weight=on_percent,
            arm_draw_id=f"{name}-arm",
            layer=None,
        )

    return OverlapPlan(
        **{
            "study_id": "checkout-and-promotion",
            "unit_namespace": "account",
            "population_id": "eligible-and-enrolled-in-both",
            "eligibility_rule_sha256": digest("accounts eligible for both at entry"),
            "enrollment_rule_sha256": digest("accounts randomized in both experiments"),
            "registered_at": datetime(2027, 1, 1, tzinfo=UTC),
            "entry_open": datetime(2027, 1, 2, tzinfo=UTC),
            "start": datetime(2027, 1, 3, tzinfo=UTC),
            "end": datetime(2027, 2, 1, tzinfo=UTC),
            "target": "jointly_eligible_and_enrolled",
            "a": side("checkout", 20),
            "b": side("promotion", 10),
            "law": OverlapLaw(
                scheme="independent_unit_bernoulli",
                origin="external",
                archive_sha256=(digest("checkout v1"), digest("promotion v1")),
                gate_basis="preassigned_roster",
                admission="joint_gate_required",
                rule_source_id="hypothetical-randomizer",
                rule_version="1",
                serving_barrier_id="eligibility-before-assignment",
            ),
            "metrics": (
                metric(
                    definition_sha256=digest(
                        "orders per assigned account in the measurement window"
                    ),
                    unit="orders per account",
                ),
            ),
            "claims": (claim("orders", "interaction", "difference"),),
            "alpha": 0.05,
            **fields,
        }
    )


POWER_MEANS = {"00": 10, "10": 11, "01": 13, "11": 12}


def power_outcomes(frame: Callable[[dict[str, list[Any]]], Any] = pa.table) -> dict[str, Any]:
    return {
        cell: frame({"orders": [mean + offset for offset in (-6, -2, 2, 6)]})
        for cell, mean in POWER_MEANS.items()
    }


def read_power(result: Any) -> dict[str, Any]:
    """The simulation's result and the keyed views the guide example reads."""
    return {
        "value": {
            name: getattr(result, name)
            for name in type(result).model_fields
            if name != "numpy_version"
        },
        "per_claim": dict(result.per_claim),
        "interaction_reject_count": dict(result.interaction_reject_count),
        "interaction_reject_rate": dict(result.interaction_reject_rate),
    }


def simulate(study: OverlapPlan, outcomes: Any, **options: Any) -> dict[str, Any]:
    arguments = {"n_target": 400, "replications": 200, "seed": 321, **options}
    return read_power(simulate_overlap(study, cell_outcomes=outcomes, **arguments))


@call(
    "guide.power_1200", "Guide: examples/overlap_power.py at 1,200 accounts, 2,000 runs, seed 321"
)
def _guide_power_1200() -> Any:
    return simulate(power_plan(), power_outcomes(), n_target=1_200, replications=2_000)


@call(
    "guide.power_4000", "Guide: examples/overlap_power.py at 4,000 accounts, 2,000 runs, seed 321"
)
def _guide_power_4000() -> Any:
    return simulate(power_plan(), power_outcomes(), n_target=4_000, replications=2_000)


# --------------------------------------------------------------------------------------
# The registered pair through dataframes: metric kinds, roles, claims and levels
# --------------------------------------------------------------------------------------

RATES = (0.25, 0.5, 0.4, 0.55)
THREE_METRICS = (ORDERS, COST, CONVERTED)
CONTRASTS = (
    "a_marginal",
    "b_marginal",
    "a_given_b_off",
    "a_given_b_on",
    "b_given_a_off",
    "b_given_a_on",
    "joint_launch",
    "interaction",
)


@call("pair.three_metric_kinds", "Mean primary, lower-is-better guardrail and binary secondary")
def _pair_three_metric_kinds() -> Any:
    study = plan(metrics=THREE_METRICS)
    return pair(study, standard(rate=RATES), view="whole")


@call("pair.unequal_weights", "A 1:3 and B 3:1 arm weights: marginal contrasts use planned shares")
def _pair_unequal_weights() -> Any:
    study = plan(a=factor("a", 1, 3), b=factor("b", 3, 1), metrics=THREE_METRICS)
    return pair(study, standard((30, 90, 35, 60), rate=RATES))


@call("pair.binary_primary", "Binary primary with a binary guardrail; rates as per-unit effects")
def _pair_binary_primary() -> Any:
    study = plan(
        metrics=(
            metric("converted", kind="binary_mean", unit="proportion"),
            metric(
                "complaint",
                kind="binary_mean",
                role="guardrail",
                better="lower",
                margin_abs=0.1,
                unit="proportion",
            ),
        ),
        claims=(
            claim("converted", "joint_launch", "benefit"),
            claim("converted", "interaction", "difference"),
            claim("complaint", "joint_launch", "noninferiority"),
        ),
    )
    values = {
        cell: [
            {"converted": c, "complaint": k}
            for c, k in zip(hits(60, won), hits(60, lost), strict=True)
        ]
        for cell, won, lost in zip(CELLS, (15, 30, 24, 40), (12, 14, 13, 15), strict=True)
    }
    return pair(study, values)


def one_claim(contrast: str, alternative: str, **fields: Any) -> OverlapPlan:
    return plan(metrics=(metric(**fields),), claims=(claim("orders", contrast, alternative),))


@call("pair.each_contrast_alone_benefit", "Each of the eight contrasts as the only benefit claim")
def _pair_each_contrast_benefit() -> Any:
    return each(CONTRASTS, lambda name: pair(one_claim(name, "benefit"), standard(), view="rows"))


@call("pair.each_contrast_alone_difference", "Each contrast as the only two-sided claim")
def _pair_each_contrast_difference() -> Any:
    return each(
        CONTRASTS, lambda name: pair(one_claim(name, "difference"), standard(), view="rows")
    )


@call("pair.each_contrast_alone_lower_is_better", "Each contrast as a benefit claim, lower better")
def _pair_each_contrast_lower() -> Any:
    return each(
        CONTRASTS,
        lambda name: pair(one_claim(name, "benefit", better="lower"), standard(), view="rows"),
    )


@call("pair.every_contrast_claimed", "All eight contrasts claimed on one metric: level split by 8")
def _pair_every_contrast_claimed() -> Any:
    study = plan(
        metrics=(ORDERS,),
        claims=tuple(
            claim("orders", name, "benefit" if name == "joint_launch" else "difference")
            for name in CONTRASTS
        ),
    )
    return pair(study, standard())


def guardrail_plan(contrast: str, better: str, margin_abs: float) -> OverlapPlan:
    return plan(
        metrics=(ORDERS, metric("cost", role="guardrail", better=better, margin_abs=margin_abs)),
        claims=(
            claim("orders", "interaction", "difference"),
            claim("cost", contrast, "noninferiority"),
        ),
    )


@call("pair.guardrail_each_contrast", "A noninferiority claim on each contrast, both directions")
def _pair_guardrail_each_contrast() -> Any:
    return {
        better: each(
            CONTRASTS,
            lambda name, better=better: pair(
                guardrail_plan(name, better, 0.05), standard(), view="rows"
            ),
        )
        for better in ("lower", "higher")
    }


def guardrail_at(margin_abs: float, better: str = "lower", shift: float = 0.0) -> Any:
    """The joint-launch guardrail row at one margin; ``shift`` moves cost in the both-on cell."""
    study = guardrail_plan("joint_launch", better, margin_abs)
    values = standard(cost=(1.0, 1.0, 1.0, 1.0 + shift))
    result = analyze_overlap(capture_frames(study, unit_rows(study, values)))
    return next(
        row for row in result.rows if (row.metric, row.contrast) == ("cost", "joint_launch")
    )


@call("pair.guardrail_margin_threshold", "A guardrail bound just inside, on and beyond its margin")
def _pair_guardrail_margin_threshold() -> Any:
    lower_better = guardrail_at(0.05)
    higher_better = guardrail_at(0.05, "higher")
    upper, lower = lower_better.upper, higher_better.lower
    return {
        "lower_is_better": {
            "bound_below_margin": guardrail_at(nextafter(upper, inf)),
            "bound_on_margin": guardrail_at(upper),
            "bound_above_margin": guardrail_at(nextafter(upper, 0.0)),
            "loss_beyond_tolerance": guardrail_at(0.05, shift=0.5),
            "gain": guardrail_at(0.05, shift=-0.5),
        },
        "higher_is_better": {
            "bound_above_margin": guardrail_at(nextafter(-lower, inf), "higher"),
            "bound_on_margin": guardrail_at(-lower, "higher"),
            "bound_below_margin": guardrail_at(nextafter(-lower, 0.0), "higher"),
            "loss_beyond_tolerance": guardrail_at(0.05, "higher", shift=-0.5),
            "gain": guardrail_at(0.05, "higher", shift=0.5),
        },
    }


def at_alpha(alpha: Any) -> Any:
    return pair(
        plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3], alpha=alpha), standard(), view="rows"
    )


@call("pair.alpha", "Family level: typical values, both ends of (0, 1) and just outside each end")
def _pair_alpha() -> Any:
    values = {
        "0.05": 0.05,
        "0.01": 0.01,
        "0.2": 0.2,
        "smallest_positive": 5e-324,
        "1e-300": 1e-300,
        "below_one": nextafter(1.0, 0.0),
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.05,
        "above_one": 1.5,
        "nan": nan,
        "integer": 1,
        "text": "0.05",
        "none": None,
    }
    return each(tuple(values), lambda name: at_alpha(values[name]))


@call("pair.alpha_single_claim", "The level acting alone: one claim, so no split across members")
def _pair_alpha_single_claim() -> Any:
    levels = {"0.05": 0.05, "0.001": 0.001, "smallest_positive": 5e-324}
    return each(
        tuple(levels),
        lambda name: pair(
            plan(
                metrics=(ORDERS,),
                claims=(claim("orders", "interaction", "difference"),),
                alpha=levels[name],
            ),
            standard(),
            view="rows",
        ),
    )


@call("pair.margin_abs", "Guardrail margin: typical, tiny, huge, and values the plan refuses")
def _pair_margin_abs() -> Any:
    margins = {
        "0.05": 0.05,
        "smallest_positive": 5e-324,
        "largest": 1.7976931348623157e308,
        "zero": 0.0,
        "negative": -0.05,
        "inf": inf,
        "nan": nan,
        "integer": 1,
    }
    out = each(
        tuple(margins),
        lambda name: pair(
            guardrail_plan("joint_launch", "lower", margins[name]), standard(), view="rows"
        ),
    )
    out["primary_with_margin"] = attempt(lambda: metric(margin_abs=0.05))
    out["secondary_with_margin"] = attempt(lambda: metric(role="secondary", margin_abs=0.05))
    out["primary_default_margin"] = attempt(lambda: metric().margin_abs)
    return out


@call("pair.arm_weights", "Arm weights at 1, at 2**53 - 1 and just outside; exact probabilities")
def _pair_arm_weights() -> Any:
    def read(off_weight: Any, on_weight: Any) -> Any:
        study = plan(
            a=factor("a", off_weight, on_weight), metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3]
        )
        return {
            "a": study.a.arm_probabilities,
            "cells": study.cell_probabilities,
            "read": pair(study, standard(), view="rows"),
        }

    table = {
        "one_to_one": (1, 1),
        "one_to_largest": (1, MAX_EXACT),
        "largest_to_one": (MAX_EXACT, 1),
        "largest_both": (MAX_EXACT, MAX_EXACT),
        "sdk_scale": (2500, 7500),
        "zero_off": (0, 1),
        "zero_on": (1, 0),
        "negative": (-1, 2),
        "above_largest": (2**53, 1),
        "float": (1.0, 1.0),
        "bool": (True, 1),
    }
    return each(tuple(table), lambda name: read(*table[name]))


@call("pair.roles_and_joint_decision", "Primary, guardrail and secondary roles in the joint call")
def _pair_roles_and_joint_decision() -> Any:
    secondary = metric("visits", role="secondary")
    values = {
        cell: [{**row, "visits": row["orders"] * 2} for row in rows]
        for cell, rows in standard().items()
    }
    worse = {
        cell: [{**row, "visits": row["orders"] * 2} for row in rows]
        for cell, rows in standard(cost=(1.0, 1.0, 1.0, 1.5)).items()
    }
    flat = {
        cell: [{**row, "visits": row["orders"] * 2} for row in rows]
        for cell, rows in standard(means=(10.0, 10.0, 10.0, 10.0)).items()
    }
    with_secondary = plan(
        metrics=(ORDERS, COST, secondary),
        claims=(*GUIDE_CLAIMS, claim("visits", "joint_launch", "difference")),
    )
    return {
        "criteria_met": pair(with_secondary, values),
        "guardrail_fails": pair(with_secondary, worse),
        "primary_inconclusive": pair(with_secondary, flat),
        "not_requested": pair(
            plan(claims=(claim("orders", "interaction", "difference"),)), standard()
        ),
        "guardrail_without_joint_primary": pair(
            plan(
                claims=(
                    claim("orders", "interaction", "difference"),
                    claim("cost", "joint_launch", "noninferiority"),
                )
            ),
            standard(),
        ),
        "secondary_only_joint": attempt(
            lambda: pair(
                plan(
                    metrics=(ORDERS, secondary),
                    claims=(
                        claim("orders", "interaction", "difference"),
                        claim("visits", "joint_launch", "benefit"),
                    ),
                ),
                values,
            )
        ),
    }


def with_declines(study: OverlapPlan, declined: int = 6) -> dict[str, list[dict[str, Any]]]:
    """Standard rows where the first ``declined`` units of cell 10 had gate B decline."""
    rows = unit_rows(study, standard())
    units = {f"account-10-{index}" for index in range(declined)}
    for row in rows["roster"]:
        if row["unit_id"] in units and "gate_b" in row:
            row["gate_b"] = False
    for row in rows["decisions"]:
        if row["unit_id"] in units and row["target"] == study.b.target:
            row.update(status="not_enrolled", arm=None, assigned_weight=None)
    rows["deliveries"] = [row for row in rows["deliveries"] if row["unit_id"] not in units]
    return rows


@call(
    "pair.target_population", "Both-eligible target against the both-enrolled target with declines"
)
def _pair_target_population() -> Any:
    enrolled = gated()
    return {
        "jointly_eligible": pair(plan(), standard(), view="whole"),
        "jointly_eligible_and_enrolled_no_declines": pair(enrolled, standard()),
        "jointly_eligible_and_enrolled_with_declines": attempt(
            lambda: read_evidence(capture_frames(enrolled, with_declines(enrolled)), view="whole")
        ),
        "jointly_eligible_refuses_declines": attempt(
            lambda: capture_frames(plan(), with_declines(plan()))
        ),
        "guaranteed_admission_on_enrolled_target": attempt(
            lambda: pair(plan(target="jointly_eligible_and_enrolled"), standard())
        ),
    }


@call(
    "pair.gate_dispositions", "Held out, unallocated, not enrolled and sibling-selected decisions"
)
def _pair_gate_dispositions() -> Any:
    study = gated()

    def disposed(status: str, selected: Any, side: str) -> Any:
        rows = unit_rows(study, standard())
        item = study.a if side == "a" else study.b
        for row in rows["decisions"]:
            if row["unit_id"] == "account-11-0" and row["target"] == item.target:
                row.update(status=status, selected_experiment=selected)
                if status != "assigned":
                    row.update(arm=None, assigned_weight=None)
        for row in rows["roster"]:
            if row["unit_id"] == "account-11-0":
                row[f"gate_{side}"] = False
        rows["deliveries"] = [
            row
            for row in rows["deliveries"]
            if not (row["unit_id"] == "account-11-0" and row["target"] == item.target)
        ]
        evidence = capture_frames(study, rows)
        return {
            "gate_counts": evidence.gate_counts,
            "eligibility_counts": evidence.eligibility_counts,
            "target_count": evidence.target_count,
            "assigned": [cell.n_assigned for cell in evidence.cells[:4]],
            "delivery_counts": evidence.delivery_counts,
        }

    table = {
        "held_out": ("held_out", None),
        "unallocated": ("unallocated", None),
        "not_enrolled": ("not_enrolled", "experiment-{side}"),
        "other_selected": ("assigned", "sibling-experiment"),
    }
    return {
        side: each(
            tuple(table),
            lambda name, side=side: disposed(
                table[name][0],
                table[name][1].format(side=side) if table[name][1] else None,
                side,
            ),
        )
        for side in ("a", "b")
    }


@call("pair.partial_eligibility", "Units eligible for one or neither experiment stay off the spine")
def _pair_partial_eligibility() -> Any:
    study = plan()
    rows = unit_rows(study, standard())
    for index, (a, b) in enumerate(((True, False), (False, True), (False, False), (True, False))):
        unit = {"study_id": study.study_id, "unit_id": f"partial-{index}"}
        rows["roster"].append(
            {
                **unit,
                "entry_at": ENTRY,
                "eligible_a": a,
                "eligible_b": b,
                "eligibility_at_a": ENTRY,
                "eligibility_at_b": ENTRY,
                "gate_a": None,
                "gate_b": None,
                "gate_at_a": None,
                "gate_at_b": None,
            }
        )
        for flag, item, archive in zip(
            (a, b), (study.a, study.b), study.law.archive_sha256, strict=True
        ):
            if flag:
                rows["decisions"].append(
                    {
                        **unit,
                        "target": item.target,
                        "decided_at": ENTRY + timedelta(minutes=1),
                        "revision": item.revision,
                        "archive_sha256": archive,
                        "selected_experiment": item.experiment,
                        "status": "assigned",
                        "arm": item.on,
                        "assigned_weight": item.on_weight,
                    }
                )
    rows["deliveries"].append(
        {
            "study_id": study.study_id,
            "event_id": "single-factor-delivery",
            "unit_id": "partial-0",
            "target": study.a.target,
            "experiment": study.a.experiment,
            "revision": study.a.revision,
            "delivered_arm": study.a.on,
            "delivered_at": START,
        }
    )
    rows["deliveries"].append(
        {
            "study_id": study.study_id,
            "event_id": "unauthorized-delivery",
            "unit_id": "partial-1",
            "target": study.a.target,
            "experiment": study.a.experiment,
            "revision": study.a.revision,
            "delivered_arm": study.a.on,
            "delivered_at": START,
        }
    )
    return read_evidence(capture_frames(study, rows), view="whole")


# --------------------------------------------------------------------------------------
# Support thresholds, unavailable numbers and delivery diagnostics
# --------------------------------------------------------------------------------------


@call("support.cell_size_threshold", "A required cell at 29, 30 and 31 assigned units")
def _support_cell_size_threshold() -> Any:
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3])
    return {str(n): pair(study, standard((40, 40, 40, n))) for n in (29, 30, 31)} | {
        "every_cell_29": pair(study, standard((29, 29, 29, 29)))
    }


@call(
    "support.binary_event_threshold", "A binary cell at 9 and 10 successes, and 9 and 10 failures"
)
def _support_binary_event_threshold() -> Any:
    study = plan(
        metrics=(metric("converted", kind="binary_mean", unit="proportion"),),
        claims=(
            claim("converted", "joint_launch", "benefit"),
            claim("converted", "interaction", "difference"),
        ),
    )

    def read(successes: int, n: int = 40) -> Any:
        values = {
            cell: [{"converted": value} for value in hits(n if cell == "11" else 40, k)]
            for cell, k in zip(CELLS, (12, 20, 16, successes), strict=True)
        }
        return pair(study, values)

    return {
        "9_successes": read(9),
        "10_successes": read(10),
        "9_failures": read(31),
        "10_failures": read(30),
        "small_and_sparse": read(5, n=20),
        "all_successes": read(40),
        "no_successes": read(0),
    }


@call("support.unclaimed_rows_descriptive", "Unclaimed contrasts carry se and df but no interval")
def _support_unclaimed_rows() -> Any:
    study = plan(metrics=(ORDERS, metric("visits", role="secondary")), claims=GUIDE_CLAIMS[:3])
    values = {
        cell: [{**row, "visits": row["orders"] * 2} for row in rows]
        for cell, rows in standard((5, 6, 7, 8)).items()
    }
    return pair(study, values)


def missing_case(
    edit_values: Callable[[dict[str, list[dict[str, Any]]]], Any], **options: Any
) -> Any:
    study = plan(metrics=THREE_METRICS)
    values = standard(rate=RATES)
    edit_values(values)
    return pair(study, values, **options)


@call("missing.no_target", "No jointly assigned unit: every row unavailable with no_target")
def _missing_no_target() -> Any:
    study = plan(metrics=THREE_METRICS)
    return {
        "empty_inputs": pair(study, {}, view="whole"),
        "all_ineligible_for_b": attempt(
            lambda: pair(
                study,
                standard((2, 2, 2, 2), rate=RATES),
                edit=lambda rows: (
                    [
                        row.update(
                            eligible_b=False,
                            gate_a=None,
                            gate_b=None,
                            gate_at_a=None,
                            gate_at_b=None,
                        )
                        for row in rows["roster"]
                    ],
                    rows.update(
                        decisions=[r for r in rows["decisions"] if r["target"] == study.a.target],
                        deliveries=[r for r in rows["deliveries"] if r["target"] == study.a.target],
                    ),
                ),
            )
        ),
    }


@call("missing.empty_cell", "One assignment cell with no units: contrasts needing it unavailable")
def _missing_empty_cell() -> Any:
    study = plan(metrics=THREE_METRICS)
    return {
        "11_empty": pair(study, standard((40, 40, 40, 0), rate=RATES), view="whole"),
        "00_empty": pair(study, standard((0, 40, 40, 40), rate=RATES)),
        "10_and_01_empty": pair(study, standard((40, 0, 0, 40), rate=RATES)),
    }


@call("missing.singleton_cell", "A cell with one unit: point estimate only")
def _missing_singleton_cell() -> Any:
    study = plan(metrics=THREE_METRICS)
    return pair(study, standard((40, 40, 40, 1), rate=RATES))


@call("missing.zero_cell_variance", "Identical outcomes in a cell: point estimate, no interval")
def _missing_zero_cell_variance() -> Any:
    def flatten_cell(values: dict[str, list[dict[str, Any]]]) -> None:
        for row in values["11"]:
            row.update(orders=12.0, converted=1.0)

    def flatten_all(values: dict[str, list[dict[str, Any]]]) -> None:
        for rows in values.values():
            for row in rows:
                row.update(orders=7.0, cost=1.0, converted=0.0)

    return {"one_cell": missing_case(flatten_cell), "every_cell": missing_case(flatten_all)}


@call("missing.outcome_rows", "Absent rows, null values and unfinalized rows in a covered window")
def _missing_outcome_rows() -> Any:
    def absent(values: dict[str, list[dict[str, Any]]]) -> None:
        del values["10"][0]["orders"]

    def null_value(values: dict[str, list[dict[str, Any]]]) -> None:
        values["10"][0]["orders"] = None

    def pending(values: dict[str, list[dict[str, Any]]]) -> None:
        values["01"][0]["cost"] = PENDING

    def both(values: dict[str, list[dict[str, Any]]]) -> None:
        values["11"][0]["orders"] = PENDING
        values["11"][1]["orders"] = None
        del values["11"][2]["converted"]

    def measured_zero(values: dict[str, list[dict[str, Any]]]) -> None:
        values["10"][0]["orders"] = 0.0

    return {
        "absent_row": missing_case(absent, view="whole"),
        "null_value": missing_case(null_value),
        "pending_row": missing_case(pending),
        "pending_and_missing_in_one_cell": missing_case(both),
        "measured_zero_is_an_outcome": missing_case(measured_zero),
    }


@call(
    "missing.outcome_feed_incomplete", "Outcome feed not complete through the window: all pending"
)
def _missing_outcome_feed_incomplete() -> Any:
    study = plan(metrics=THREE_METRICS)
    values = standard(rate=RATES)
    full = receipt(study)
    early = END - timedelta(days=1)
    return {
        "no_watermark": pair(
            study, values, capture=with_feed(full, "outcomes", complete_through=None), view="whole"
        ),
        "watermark_before_end": pair(
            study,
            values,
            capture=with_feed(full, "outcomes", complete_through=END - timedelta(microseconds=1)),
        ),
        "watermark_at_end": pair(
            study, values, capture=with_feed(full, "outcomes", complete_through=END)
        ),
        "cutoff_before_end": attempt(
            lambda: read_evidence(
                capture_frames(
                    study,
                    unit_rows(study, {cell: [{} for _ in rows] for cell, rows in values.items()}),
                    capture=receipt(study, cutoff=early),
                )
            )
        ),
        "cutoff_at_end": pair(study, values, capture=receipt(study, cutoff=END), cutoff=END),
    }


@call("missing.p_value_out_of_range", "An effect so far from its boundary that p underflows")
def _missing_p_value_out_of_range() -> Any:
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3])
    values = {
        cell: [{"orders": value} for value in spread(40, mean, 2.0**-20)]
        for cell, mean in zip(CELLS, (0.0, 1e6, 2e6, 1e7), strict=True)
    }
    return pair(study, values)


def delivery(study: OverlapPlan, unit: str, event: str, **fields: Any) -> dict[str, Any]:
    return {
        "study_id": study.study_id,
        "event_id": event,
        "unit_id": unit,
        "target": study.a.target,
        "experiment": study.a.experiment,
        "revision": study.a.revision,
        "delivered_arm": study.a.on,
        "delivered_at": study.start,
        **fields,
    }


@call("delivery.diagnostics", "Deliveries that match, repeat, disagree or fall outside the window")
def _delivery_diagnostics() -> Any:
    study = plan()

    def read(*events: dict[str, Any], deliver: bool = True, capture: Any = None) -> Any:
        return pair(
            study,
            standard(),
            deliver=deliver,
            capture=capture,
            edit=lambda rows: rows["deliveries"].extend(events),
            view="delivery",
        )

    on = "account-10-0"
    off = "account-00-0"
    return {
        "as_planned": pair(study, standard(), view="whole"),
        "no_deliveries_logged": read(deliver=False),
        "repeated_matching_event": read(delivery(study, on, "again")),
        "wrong_arm": read(delivery(study, on, "wrong-arm", delivered_arm="off")),
        "delivered_to_off_unit": read(delivery(study, off, "leak")),
        "old_revision": read(delivery(study, on, "old", revision="rev-old")),
        "other_experiment_on_target": read(delivery(study, on, "other", experiment="unregistered")),
        "unrelated_target_ignored": read(
            delivery(study, on, "unrelated", target="elsewhere", experiment="unregistered")
        ),
        "registered_experiment_other_target": read(
            delivery(study, on, "moved", target="elsewhere")
        ),
        "last_instant_of_window": read(
            delivery(study, off, "late", delivered_at=END - timedelta(microseconds=1))
        ),
        "at_window_end_not_counted": read(delivery(study, off, "at-end", delivered_at=END)),
        "at_cutoff_not_counted": read(delivery(study, off, "at-cutoff", delivered_at=CUTOFF)),
        "before_start": attempt(
            lambda: read(
                delivery(study, on, "early", delivered_at=START - timedelta(microseconds=1))
            )
        ),
        "after_cutoff": attempt(
            lambda: read(
                delivery(study, on, "future", delivered_at=CUTOFF + timedelta(microseconds=1))
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Refusals: declarations
# --------------------------------------------------------------------------------------

SMALL = (2, 2, 2, 2)


@call("refuse.metric_and_claim_declarations", "Metric, factor and claim fields the plan refuses")
def _refuse_metric_and_claim_declarations() -> Any:
    guardrail_only = (claim("cost", "joint_launch", "noninferiority"),)
    return cases(
        {
            "duplicate_arm": lambda: factor("a", on="off"),
            "empty_identity": lambda: factor("a", target=""),
            "surrogate_identity": lambda: factor("a", target="\ud800"),
            "non_text_identity": lambda: factor("a", target=1),
            "layer_empty": lambda: factor("a", layer=""),
            "digest_too_short": lambda: metric(definition_sha256="abc"),
            "digest_uppercase": lambda: metric(definition_sha256="A" * 64),
            "kind_ratio": lambda: metric(kind="ratio"),
            "role_exploratory": lambda: metric(role="exploratory"),
            "better_neutral": lambda: metric(better="neutral"),
            "metric_unknown_field": lambda: metric(window_days=7),
            "contrast_unknown": lambda: claim("orders", "a_only", "benefit"),
            "alternative_unknown": lambda: claim("orders", "interaction", "harm"),
            "duplicate_metric": lambda: plan(metrics=(ORDERS, ORDERS)),
            "no_metrics": lambda: plan(metrics=(), claims=()),
            "unknown_metric": lambda: plan(claims=(claim("visits", "interaction", "difference"),)),
            "duplicate_claim": lambda: plan(
                claims=(
                    claim("orders", "interaction", "difference"),
                    claim("orders", "interaction", "benefit"),
                )
            ),
            "noninferiority_on_primary": lambda: plan(
                claims=(claim("orders", "joint_launch", "noninferiority"),)
            ),
            "benefit_on_guardrail": lambda: plan(
                claims=(*GUIDE_CLAIMS[:3], claim("cost", "joint_launch", "benefit"))
            ),
            "difference_on_guardrail": lambda: plan(
                claims=(*GUIDE_CLAIMS[:3], claim("cost", "joint_launch", "difference"))
            ),
            "joint_primary_difference": lambda: plan(
                metrics=(ORDERS,), claims=(claim("orders", "joint_launch", "difference"),)
            ),
            "no_claims": lambda: plan(claims=()),
            "no_primary_claim": lambda: plan(claims=guardrail_only),
            "secondary_claim_only": lambda: plan(
                metrics=(ORDERS, CONVERTED),
                claims=(claim("converted", "interaction", "difference"),),
            ),
            "incomplete_joint_launch": lambda: plan(claims=GUIDE_CLAIMS[:3]),
            "two_primaries_one_joint": lambda: plan(
                metrics=(ORDERS, metric("visits")),
                claims=(claim("orders", "joint_launch", "benefit"),),
            ),
            "claims_reordered_to_canonical": lambda: plan(claims=GUIDE_CLAIMS[::-1]).claims,
            "metrics_as_list": lambda: plan(metrics=[ORDERS, COST]).metrics,
            "metrics_as_set": lambda: plan(metrics={ORDERS}, claims=GUIDE_CLAIMS[:3]),
            "claims_as_generator": lambda: plan(claims=(item for item in GUIDE_CLAIMS)),
            "metric_from_mapping": lambda: (
                plan(metrics=(ORDERS.model_dump(), COST.model_dump())).metrics
            ),
        }
    )


@call("refuse.plan_window_and_fields", "Registration, entry and window order; timestamp forms")
def _refuse_plan_window_and_fields() -> Any:
    fields = plan_fields()
    paris = timezone(timedelta(hours=2))
    return cases(
        {
            "registered_at_entry": lambda: plan(registered_at=ENTRY),
            "registered_after_entry": lambda: plan(registered_at=ENTRY + timedelta(seconds=1)),
            "entry_at_start": lambda: plan(entry_open=START),
            "start_at_end": lambda: plan(start=END),
            "end_before_start": lambda: plan(end=START - timedelta(seconds=1)),
            "naive_timestamp": lambda: plan(start=START.replace(tzinfo=None)),
            "date_for_timestamp": lambda: plan(start=START.date()),
            "number_for_timestamp": lambda: plan(start=1767229200),
            "iso_text_utc": lambda: plan(start="2026-01-01T01:00:00Z").start,
            "iso_text_offset": lambda: plan(start="2026-01-01T03:00:00+02:00").start,
            "iso_text_without_zone": lambda: plan(start="2026-01-01T01:00:00"),
            "iso_text_nanoseconds": lambda: plan(start="2026-01-01T01:00:00.000000001Z"),
            "other_zone_normalized": lambda: plan(start=START.astimezone(paris)).start,
            "pandas_timestamp": lambda: plan(start=pd.Timestamp(START)).start,
            "pandas_nanosecond": lambda: plan(start=pd.Timestamp(START) + pd.Timedelta(1, "ns")),
            "missing_field": lambda: OverlapPlan(
                **{name: value for name, value in fields.items() if name != "alpha"}
            ),
            "unexpected_field": lambda: OverlapPlan(**fields, horizon=7),
            "target_unknown": lambda: plan(target="everyone"),
            "study_id_empty": lambda: plan(study_id=""),
            "factor_as_text": lambda: plan(a="experiment-a"),
            "law_missing": lambda: plan(law=None),
            "identities": lambda: {
                "law_sha256": plan().law_sha256,
                "plan_sha256": plan().plan_sha256,
                "family_sha256": plan().family_sha256,
                "cell_probabilities": plan(
                    a=factor("a", 1, 3), b=factor("b", 2, 5)
                ).cell_probabilities,
            },
            "validate_from_json_text": lambda: (
                OverlapPlan.model_validate_json(plan().model_dump_json()).plan_sha256
            ),
            "validate_json_duplicate_key": lambda: OverlapPlan.model_validate_json(
                '{"alpha": 0.05, "alpha": 0.01}'
            ),
            "validate_json_not_json": lambda: OverlapPlan.model_validate_json("not json"),
            "validate_json_wrong_shape": lambda: OverlapPlan.model_validate_json("[]"),
            "validate_json_not_text": lambda: OverlapPlan.model_validate_json(7),
            "model_copy_revalidates": lambda: plan().model_copy(update={"alpha": 2.0}),
            "model_construct_validates": lambda: OverlapPlan.model_construct(
                **(fields | {"alpha": 2.0})
            ),
        }
    )


SDK_LAW = {
    "origin": "sdk_v1",
    "gate_basis": "common_entry_archived_draws",
    "rule_source_id": "increment.assignment.protocol-v1",
    "rule_version": "1",
}


def sdk_factor(name: str, **fields: Any) -> OverlapFactor:
    return factor(name, 2500, 7500, **({"target": name, "experiment": name} | fields))


@call("refuse.assignment_law", "Laws that cannot establish independent binary assignment")
def _refuse_assignment_law() -> Any:
    return cases(
        {
            "same_layer": lambda: plan(a=factor("a", layer="L"), b=factor("b", layer="L")),
            "different_layers_accepted": lambda: (
                plan(a=factor("a", layer="L1"), b=factor("b", layer="L2")).law_sha256
            ),
            "duplicate_experiment": lambda: plan(b=factor("b", experiment="experiment-a")),
            "shared_arm_draw": lambda: plan(b=factor("b", arm_draw_id="arm-draw-a")),
            "duplicate_target": lambda: plan(b=factor("b", target="target-a")),
            "joint_gate_impossible": lambda: plan(law=law(admission="joint_gate_impossible")),
            "admission_not_guaranteed": lambda: plan(law=law(admission="joint_gate_required")),
            "joint_gate_required_on_enrolled_target": lambda: gated().law_sha256,
            "external_gates_not_preassigned": lambda: plan(
                law=law(gate_basis="common_entry_archived_draws")
            ),
            "unsupported_scheme": lambda: law(scheme="cluster_bernoulli"),
            "unknown_origin": lambda: law(origin="in_house"),
            "unknown_admission": lambda: law(admission="sometimes"),
            "one_archive_digest": lambda: law(archive_sha256=(digest("archive a"),)),
            "archives_as_list": lambda: (
                law(archive_sha256=[digest("archive a"), digest("archive b")]).archive_sha256
            ),
            "sdk_law_by_hand_accepted": lambda: (
                plan(a=sdk_factor("A"), b=sdk_factor("B"), law=law(**SDK_LAW)).law_sha256
            ),
            "incompatible_sdk_law_rule_source": lambda: plan(
                a=sdk_factor("A"), b=sdk_factor("B"), law=law(**(SDK_LAW | {"rule_source_id": "x"}))
            ),
            "incompatible_sdk_law_rule_version": lambda: plan(
                a=sdk_factor("A"), b=sdk_factor("B"), law=law(**(SDK_LAW | {"rule_version": "2"}))
            ),
            "incompatible_sdk_law_gate_basis": lambda: plan(
                a=sdk_factor("A"),
                b=sdk_factor("B"),
                law=law(**(SDK_LAW | {"gate_basis": "preassigned_roster"})),
            ),
            "incompatible_sdk_target_a": lambda: plan(
                a=sdk_factor("A", target="elsewhere"), b=sdk_factor("B"), law=law(**SDK_LAW)
            ),
            "incompatible_sdk_target_b_layer": lambda: plan(
                a=sdk_factor("A"), b=sdk_factor("B", layer="L"), law=law(**SDK_LAW)
            ),
            "sdk_layer_target_accepted": lambda: (
                plan(
                    a=sdk_factor("A"), b=sdk_factor("B", layer="L", target="L"), law=law(**SDK_LAW)
                ).law_sha256
            ),
            "incompatible_sdk_weights_b": lambda: plan(
                a=sdk_factor("A"),
                b=factor("B", 1, 1, target="B", experiment="B"),
                law=law(**SDK_LAW),
            ),
        }
    )


def captured(study: OverlapPlan, capture: Any, *, outcomes: bool = True) -> Any:
    """The digest of small standard rows captured under ``capture``."""
    values = standard(SMALL)
    if not outcomes:
        values = {cell: [{} for _ in rows] for cell, rows in values.items()}
    return capture_frames(study, unit_rows(study, values), capture=capture).evidence_sha256


@call("refuse.source_receipt", "Receipts whose feeds, law or coverage contradict the plan")
def _refuse_source_receipt() -> Any:
    study = plan()
    good = receipt(study)
    other = plan(b=factor("b", 1, 3))
    micro = timedelta(microseconds=1)
    feeds = {item.role: item for item in good.feeds}

    def capture_with(*items: OverlapFeed, **fields: Any) -> OverlapCapture:
        return receipt(study, feeds=items, **fields)

    return cases(
        {
            "accepted": lambda: captured(study, good),
            "feeds_reordered_accepted": lambda: capture_with(*good.feeds[::-1]).feeds,
            "duplicate_feed": lambda: capture_with(*good.feeds, feeds["roster"]),
            "missing_feed": lambda: capture_with(*good.feeds[:3]),
            "no_feeds": lambda: capture_with(),
            "covered_from_after_cutoff": lambda: with_feed(
                good, "outcomes", covered_from=CUTOFF + micro, complete_through=None
            ),
            "complete_through_after_cutoff": lambda: with_feed(
                good, "outcomes", complete_through=CUTOFF + micro
            ),
            "coverage_out_of_order": lambda: feed("roster", START, ENTRY),
            "feed_unknown_role": lambda: feed("exposures", ENTRY, START),
            "feed_bad_recipe": lambda: feeds["roster"].model_copy(update={"recipe_sha256": "x"}),
            "empty_generation": lambda: receipt(study, generation_id=""),
            "naive_cutoff": lambda: good.model_copy(update={"cutoff": CUTOFF.replace(tzinfo=None)}),
            "feed_lookup": lambda: good.feed("roster"),
            "feed_lookup_unknown": lambda: good.feed("exposures"),
            "origin_mismatch": lambda: captured(study, receipt(study, origin="sdk_v1")),
            "archive_mismatch": lambda: captured(
                study, receipt(study, archive_sha256=(digest("x"), digest("y")))
            ),
            "law_mismatch": lambda: captured(study, receipt(other)),
            "cutoff_before_start": lambda: captured(
                study,
                receipt(
                    study,
                    cutoff=START - micro,
                    feeds=tuple(feed(role, ENTRY, START - micro) for role in ROLES),
                ),
                outcomes=False,
            ),
            "cutoff_at_start": lambda: captured(
                study, receipt(study, cutoff=START), outcomes=False
            ),
            "roster_starts_late": lambda: captured(
                study, with_feed(good, "roster", covered_from=ENTRY + micro)
            ),
            "decisions_start_late": lambda: captured(
                study, with_feed(good, "decisions", covered_from=ENTRY + micro)
            ),
            "deliveries_start_late": lambda: captured(
                study, with_feed(good, "deliveries", covered_from=ENTRY + micro)
            ),
            "outcomes_start_late": lambda: captured(
                study, with_feed(good, "outcomes", covered_from=START + micro)
            ),
            "outcomes_start_at_start": lambda: captured(
                study, with_feed(good, "outcomes", covered_from=START)
            ),
            "roster_not_complete": lambda: captured(
                study, with_feed(good, "roster", complete_through=None)
            ),
            "roster_complete_too_early": lambda: captured(
                study, with_feed(good, "roster", complete_through=START - micro)
            ),
            "decisions_not_complete": lambda: captured(
                study, with_feed(good, "decisions", complete_through=None)
            ),
            "deliveries_complete_too_early": lambda: captured(
                study, with_feed(good, "deliveries", complete_through=END - micro)
            ),
            "deliveries_need_only_the_cutoff": lambda: captured(
                study, receipt(study, cutoff=START + timedelta(days=1)), outcomes=False
            ),
            "capture_is_a_mapping": lambda: captured(study, good.model_dump()),
            "capture_is_none": lambda: capture_overlap_frame(
                study, capture=None, **tables(unit_rows(study, {}))
            ),
            "plan_is_a_mapping": lambda: capture_overlap_frame(
                study.model_dump(), capture=good, **tables(unit_rows(study, {}))
            ),
            "plan_is_none": lambda: capture_overlap_frame(
                None, capture=good, **tables(unit_rows(study, {}))
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Refusals: columns, domains and values of the four dataframes
# --------------------------------------------------------------------------------------


def edited(
    edit: Callable[[dict[str, list[dict[str, Any]]]], Any],
    study: OverlapPlan | None = None,
    **options: Any,
) -> Any:
    """Capture small standard rows after ``edit`` changed them; the evidence's counts."""
    study = plan() if study is None else study
    rows = unit_rows(study, standard(SMALL), **options)
    edit(rows)
    evidence = capture_frames(study, rows)
    return {
        "evidence_sha256": evidence.evidence_sha256,
        "eligibility_counts": evidence.eligibility_counts,
        "target_count": evidence.target_count,
        "cells": [
            (cell.n_assigned, cell.n_observed, cell.n_missing, cell.n_pending)
            for cell in evidence.cells
        ],
    }


def reframed(edit: Callable[[dict[str, pa.Table]], Any], study: OverlapPlan | None = None) -> Any:
    """Capture small standard rows after ``edit`` changed the Arrow tables themselves."""
    study = plan() if study is None else study
    frames = tables(unit_rows(study, standard(SMALL)), gates=preassigned(study))
    edit(frames)
    return capture_overlap_frame(study, capture=receipt(study), **frames).evidence_sha256


def set_row(
    role: str, index: int, **fields: Any
) -> Callable[[dict[str, list[dict[str, Any]]]], Any]:
    return lambda rows: rows[role][index].update(fields)


def drop_column(role: str, name: str) -> Callable[[dict[str, pa.Table]], Any]:
    return lambda frames: frames.update({role: frames[role].drop_columns([name])})


def cast_column(role: str, name: str, kind: Any) -> Callable[[dict[str, pa.Table]], Any]:
    def edit(frames: dict[str, pa.Table]) -> None:
        frame = frames[role]
        position = frame.column_names.index(name)
        frames[role] = frame.set_column(position, name, frame.column(name).cast(kind, safe=False))

    return edit


@call("refuse.frame_columns", "Missing columns and physical column types of the four inputs")
def _refuse_frame_columns() -> Any:
    def text_units(frames: dict[str, pa.Table]) -> None:
        frame = frames["roster"]
        frames["roster"] = frame.set_column(1, "unit_id", pa.array(range(len(frame))))

    return cases(
        {
            "accepted": lambda: reframed(lambda frames: None),
            "roster_without_unit": lambda: reframed(drop_column("roster", "unit_id")),
            "roster_without_gates": lambda: reframed(drop_column("roster", "gate_at_b")),
            "decisions_without_two": lambda: reframed(
                lambda frames: frames.update(
                    decisions=frames["decisions"].drop_columns(["arm", "status"])
                )
            ),
            "deliveries_without_event": lambda: reframed(drop_column("deliveries", "event_id")),
            "outcomes_without_value": lambda: reframed(drop_column("outcomes", "value")),
            "first_role_reported": lambda: reframed(
                lambda frames: (
                    drop_column("outcomes", "value")(frames),
                    drop_column("roster", "unit_id")(frames),
                )
            ),
            "integer_unit_id": lambda: reframed(text_units),
            "text_flag": lambda: reframed(cast_column("roster", "eligible_a", pa.string())),
            "float_weight": lambda: reframed(
                cast_column("decisions", "assigned_weight", pa.float64())
            ),
            "int32_weight_accepted": lambda: reframed(
                cast_column("decisions", "assigned_weight", pa.int32())
            ),
            "integer_value": lambda: reframed(cast_column("outcomes", "value", pa.int64())),
            "float32_value_accepted": lambda: reframed(
                cast_column("outcomes", "value", pa.float32())
            ),
            "decimal_value": lambda: reframed(
                cast_column("outcomes", "value", pa.decimal128(12, 4))
            ),
            "naive_timestamp": lambda: reframed(
                cast_column("roster", "entry_at", pa.timestamp("us"))
            ),
            "date_for_timestamp": lambda: reframed(cast_column("roster", "entry_at", pa.date32())),
            "millisecond_timestamp_accepted": lambda: reframed(
                cast_column("roster", "entry_at", pa.timestamp("ms", "UTC"))
            ),
            "nanosecond_timestamp_accepted": lambda: reframed(
                cast_column("roster", "entry_at", pa.timestamp("ns", "UTC"))
            ),
            "other_zone_timestamp_accepted": lambda: reframed(
                cast_column("roster", "entry_at", pa.timestamp("us", "Europe/Paris"))
            ),
            "large_string_accepted": lambda: reframed(
                cast_column("roster", "unit_id", pa.large_string())
            ),
            "dictionary_string": lambda: reframed(
                cast_column("decisions", "status", pa.dictionary(pa.int32(), pa.string()))
            ),
            "extra_column_ignored": lambda: reframed(
                lambda frames: frames.update(
                    outcomes=frames["outcomes"].append_column(
                        "note", pa.array(["x"] * len(frames["outcomes"]))
                    )
                )
            ),
            "gate_columns_not_needed_for_sdk_law": lambda: (
                capture_frames(
                    plan(a=sdk_factor("A"), b=sdk_factor("B"), law=law(**SDK_LAW)),
                    unit_rows(plan(), {}),
                ).evidence_sha256
            ),
        }
    )


@call("refuse.frame_argument_types", "Inputs that are not eager dataframes")
def _refuse_frame_argument_types() -> Any:
    study = plan()
    frames = tables(unit_rows(study, standard(SMALL)))

    def capture_with(**replaced: Any) -> Any:
        return capture_overlap_frame(
            study, capture=receipt(study), **(frames | replaced)
        ).evidence_sha256

    return cases(
        {
            "roster_none": lambda: capture_with(roster=None),
            "decisions_list_of_rows": lambda: capture_with(
                decisions=frames["decisions"].to_pylist()
            ),
            "deliveries_mapping_of_columns": lambda: capture_with(
                deliveries=frames["deliveries"].to_pydict()
            ),
            "outcomes_lazy_polars": lambda: capture_with(
                outcomes=pl.from_arrow(frames["outcomes"]).lazy()
            ),
            "roster_record_batch": lambda: capture_with(roster=frames["roster"].to_batches()[0]),
            "roster_ibis_table": lambda: capture_with(roster=ibis.memtable(frames["roster"])),
            "analyze_a_mapping": lambda: analyze_overlap(
                capture_frames(study, unit_rows(study, {})).model_dump()
            ),
            "analyze_json_text": lambda: analyze_overlap(
                capture_frames(study, unit_rows(study, {})).to_json()
            ),
            "analyze_none": lambda: analyze_overlap(None),
        }
    )


@call("refuse.frame_values", "Null, empty and malformed scalar values inside the inputs")
def _refuse_frame_values() -> Any:
    nanos = pa.timestamp("ns", "UTC")

    def submicrosecond(frames: dict[str, pa.Table]) -> None:
        frame = pl.from_arrow(frames["roster"]).with_columns(
            pl.col("eligibility_at_b").dt.cast_time_unit("ns") + pl.duration(nanoseconds=1)
        )
        frames["roster"] = frame

    def whole_microsecond_nanos(frames: dict[str, pa.Table]) -> None:
        cast_column("roster", "eligibility_at_b", nanos)(frames)

    return cases(
        {
            "null_unit": lambda: edited(set_row("roster", 0, unit_id=None)),
            "empty_unit": lambda: edited(set_row("roster", 0, unit_id="")),
            "null_flag": lambda: edited(set_row("roster", 0, eligible_a=None)),
            "null_entry_time": lambda: edited(set_row("roster", 0, entry_at=None)),
            "null_status": lambda: edited(set_row("decisions", 0, status=None)),
            "null_decided_at": lambda: edited(set_row("decisions", 0, decided_at=None)),
            "null_delivered_arm": lambda: edited(set_row("deliveries", 0, delivered_arm=None)),
            "null_metric_name": lambda: edited(set_row("outcomes", 0, metric=None)),
            "empty_metric_name": lambda: edited(set_row("outcomes", 0, metric="")),
            "empty_target": lambda: edited(set_row("decisions", 0, target="")),
            "null_target": lambda: edited(set_row("decisions", 0, target=None)),
            "nan_value": lambda: edited(set_row("outcomes", 0, value=nan)),
            "infinite_value": lambda: edited(set_row("outcomes", 0, value=inf)),
            "counts_every_bad_row": lambda: edited(
                lambda rows: [row.update(unit_id="") for row in rows["roster"][:3]]
            ),
            "submicrosecond_timestamp": lambda: reframed(submicrosecond),
            "nanosecond_unit_whole_microseconds": lambda: reframed(whole_microsecond_nanos),
            "null_study_ignored": lambda: edited(set_row("outcomes", 0, study_id=None)),
            "foreign_study_ignored": lambda: edited(set_row("outcomes", 0, study_id="another")),
            "foreign_metric_ignored": lambda: edited(set_row("outcomes", 0, metric="unregistered")),
            "foreign_target_decision_ignored": lambda: edited(
                lambda rows: rows["decisions"].append(
                    {**rows["decisions"][0], "target": "elsewhere"}
                )
            ),
        }
    )


@call(
    "refuse.frame_keys_and_joins",
    "Duplicate keys, orphans and decisions that do not match the roster",
)
def _refuse_frame_keys_and_joins() -> Any:
    def duplicate(role: str) -> Callable[[dict[str, list[dict[str, Any]]]], Any]:
        return lambda rows: rows[role].append(dict(rows[role][0]))

    def orphan(role: str) -> Callable[[dict[str, list[dict[str, Any]]]], Any]:
        return lambda rows: rows[role].append(
            {**rows[role][0], "unit_id": "stranger"}
            | ({"event_id": "stranger-event"} if role == "deliveries" else {})
        )

    def drop_decision(
        side: int, count: int = 1
    ) -> Callable[[dict[str, list[dict[str, Any]]]], Any]:
        def edit(rows: dict[str, list[dict[str, Any]]]) -> None:
            target = (plan().a, plan().b)[side].target
            victims = [row for row in rows["decisions"] if row["target"] == target][:count]
            rows["decisions"] = [row for row in rows["decisions"] if row not in victims]
            rows["deliveries"] = []

        return edit

    def ineligible_with_decision(rows: dict[str, list[dict[str, Any]]]) -> None:
        rows["roster"][0].update(
            eligible_b=False, gate_a=None, gate_b=None, gate_at_a=None, gate_at_b=None
        )

    return cases(
        {
            "duplicate_roster_unit": lambda: edited(duplicate("roster")),
            "duplicate_decision": lambda: edited(duplicate("decisions")),
            "duplicate_delivery_event": lambda: edited(duplicate("deliveries")),
            "duplicate_outcome": lambda: edited(duplicate("outcomes")),
            "triplicate_counts_one_key": lambda: edited(
                lambda rows: rows["outcomes"].extend([dict(rows["outcomes"][0])] * 2)
            ),
            "orphan_decision": lambda: edited(orphan("decisions")),
            "orphan_delivery": lambda: edited(orphan("deliveries")),
            "orphan_outcome_ignored": lambda: edited(orphan("outcomes")),
            "missing_decision_a": lambda: edited(drop_decision(0)),
            "missing_decision_b_two_units": lambda: edited(drop_decision(1, 2)),
            "unexpected_decision": lambda: edited(ineligible_with_decision),
        }
    )


@call("refuse.frame_chronology", "Entry, eligibility, gate and decision times out of order")
def _refuse_frame_chronology() -> Any:
    micro = timedelta(microseconds=1)
    second = timedelta(seconds=1)
    return cases(
        {
            "entry_before_open": lambda: edited(set_row("roster", 0, entry_at=ENTRY - micro)),
            "entry_at_start": lambda: edited(
                set_row("roster", 0, entry_at=START, eligibility_at_a=START, eligibility_at_b=START)
            ),
            "eligibility_before_entry": lambda: edited(
                set_row("roster", 0, entry_at=ENTRY + second)
            ),
            "eligibility_after_start": lambda: edited(
                set_row("roster", 0, eligibility_at_a=START + micro)
            ),
            "eligibility_at_first_decision": lambda: edited(
                set_row("roster", 0, eligibility_at_b=ENTRY + timedelta(minutes=1))
            ),
            "eligibility_just_before_first_decision": lambda: edited(
                set_row(
                    "roster",
                    0,
                    eligibility_at_b=ENTRY + timedelta(minutes=1) - micro,
                    gate_at_b=ENTRY + timedelta(minutes=1) - micro,
                )
            ),
            "decision_after_start": lambda: edited(
                set_row("decisions", 1, decided_at=START + micro)
            ),
            "decision_at_start_accepted": lambda: edited(set_row("decisions", 1, decided_at=START)),
            "gate_before_eligibility": lambda: edited(
                set_row("roster", 0, eligibility_at_a=ENTRY + timedelta(seconds=2))
            ),
            "gate_at_first_decision": lambda: edited(
                set_row("roster", 0, gate_at_b=ENTRY + timedelta(minutes=1))
            ),
            "missing_gate": lambda: edited(set_row("roster", 0, gate_at_a=None)),
            "gate_true_but_declined": lambda: edited(
                lambda rows: rows["decisions"][0].update(
                    status="not_enrolled", arm=None, assigned_weight=None
                ),
                gated(),
            ),
            "gate_false_but_assigned": lambda: edited(set_row("roster", 0, gate_a=False), gated()),
            "neither_eligible_fixed_at_delivery": lambda: edited(
                lambda rows: (
                    rows["roster"].append(
                        {
                            **rows["roster"][0],
                            "unit_id": "outsider",
                            "eligible_a": False,
                            "eligible_b": False,
                            "eligibility_at_a": START,
                            "gate_a": None,
                            "gate_b": None,
                            "gate_at_a": None,
                            "gate_at_b": None,
                        }
                    ),
                    rows["deliveries"].append(
                        {**rows["deliveries"][0], "unit_id": "outsider", "event_id": "outsider"}
                    ),
                )
            ),
            "neither_eligible_fixed_before_delivery": lambda: edited(
                lambda rows: (
                    rows["roster"].append(
                        {
                            **rows["roster"][0],
                            "unit_id": "outsider",
                            "eligible_a": False,
                            "eligible_b": False,
                            "gate_a": None,
                            "gate_b": None,
                            "gate_at_a": None,
                            "gate_at_b": None,
                        }
                    ),
                    rows["deliveries"].append(
                        {**rows["deliveries"][0], "unit_id": "outsider", "event_id": "outsider"}
                    ),
                )
            ),
        }
    )


@call("refuse.frame_decisions", "Decision rows that contradict the registered factors")
def _refuse_frame_decisions() -> Any:
    sdk = plan(a=sdk_factor("A"), b=sdk_factor("B"), law=law(**SDK_LAW))
    sdk_gated = plan(
        a=sdk_factor("A"),
        b=sdk_factor("B"),
        law=law(**SDK_LAW, admission="joint_gate_required"),
        target="jointly_eligible_and_enrolled",
    )
    return cases(
        {
            "revision_mismatch": lambda: edited(set_row("decisions", 0, revision="rev-old")),
            "archive_mismatch": lambda: edited(set_row("decisions", 0, archive_sha256=digest("x"))),
            "invalid_status": lambda: edited(set_row("decisions", 0, status="pending")),
            "assigned_without_arm": lambda: edited(set_row("decisions", 0, arm=None), gated()),
            "assigned_unknown_arm": lambda: edited(set_row("decisions", 0, arm="holdback")),
            "assigned_wrong_weight": lambda: edited(set_row("decisions", 0, assigned_weight=7)),
            "assigned_zero_weight": lambda: edited(set_row("decisions", 0, assigned_weight=0)),
            "assigned_weight_above_largest": lambda: edited(
                set_row("decisions", 0, assigned_weight=2**53)
            ),
            "held_out_with_arm": lambda: edited(
                set_row("decisions", 0, status="held_out", selected_experiment=None), gated()
            ),
            "not_enrolled_without_experiment": lambda: edited(
                set_row(
                    "decisions",
                    0,
                    status="not_enrolled",
                    selected_experiment=None,
                    arm=None,
                    assigned_weight=None,
                ),
                gated(),
            ),
            "sibling_selected_any_arm_accepted": lambda: edited(
                lambda rows: (
                    rows["decisions"][0].update(
                        selected_experiment="sibling", arm="anything", assigned_weight=3
                    ),
                    rows["roster"][0].update(gate_a=False),
                ),
                gated(),
            ),
            "sdk_standalone_unallocated": lambda: edited(
                set_row(
                    "decisions",
                    0,
                    status="unallocated",
                    selected_experiment=None,
                    arm=None,
                    assigned_weight=None,
                ),
                sdk_gated,
            ),
            "sdk_standalone_sibling_selected": lambda: edited(
                set_row("decisions", 0, selected_experiment="sibling"), sdk_gated
            ),
            "sdk_accepted": lambda: edited(lambda rows: None, sdk),
        }
    )


@call("refuse.frame_outcomes", "Outcome rows outside the registered window, definition or domain")
def _refuse_frame_outcomes() -> Any:
    micro = timedelta(microseconds=1)
    binary = plan(metrics=(ORDERS, COST, CONVERTED))

    def converted_row(value: Any) -> Callable[[dict[str, list[dict[str, Any]]]], Any]:
        def edit(rows: dict[str, list[dict[str, Any]]]) -> None:
            row = next(row for row in rows["outcomes"] if row["metric"] == "converted")
            row["value"] = value

        return edit

    return cases(
        {
            "window_start_mismatch": lambda: edited(
                set_row("outcomes", 0, window_start=START + micro)
            ),
            "window_end_mismatch": lambda: edited(set_row("outcomes", 0, window_end=END - micro)),
            "definition_mismatch": lambda: edited(
                set_row("outcomes", 0, definition_sha256=digest("another recipe"))
            ),
            "finalized_after_cutoff": lambda: edited(
                set_row("outcomes", 0, finalized_at=CUTOFF + micro)
            ),
            "finalized_before_end": lambda: edited(
                set_row("outcomes", 0, finalized_at=END - micro)
            ),
            "finalized_at_end_accepted": lambda: edited(set_row("outcomes", 0, finalized_at=END)),
            "binary_half": lambda: edited(converted_row(0.5), binary),
            "binary_two": lambda: edited(converted_row(2.0), binary),
            "binary_negative_zero_accepted": lambda: edited(converted_row(-0.0), binary),
            "binary_null_is_missing": lambda: edited(converted_row(None), binary),
            "unfinalized_with_value_is_pending": lambda: edited(
                set_row("outcomes", 0, finalized_at=None)
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Dataframe libraries, row order and what a frame may carry besides the study
# --------------------------------------------------------------------------------------

BACKENDS = ("pyarrow", "polars", "pandas_arrow", "pandas_numpy")


def mixed_rows(study: OverlapPlan) -> dict[str, list[dict[str, Any]]]:
    """Standard rows with a missing value, a pending row and a delivery conflict."""
    values = standard(rate=RATES)
    values["10"][0]["orders"] = None
    values["01"][0]["cost"] = PENDING
    rows = unit_rows(study, values)
    rows["deliveries"].append(delivery(study, "account-00-0", "leak"))
    return rows


@call("frames.each_library", "The same per-unit rows through pyarrow, polars and pandas")
def _frames_each_library() -> Any:
    study = plan(metrics=THREE_METRICS)
    rows = mixed_rows(study)
    out = each(
        BACKENDS,
        lambda backend: read_evidence(capture_frames(study, rows, backend=backend), view="rows"),
    )
    out["pyarrow_whole"] = attempt(lambda: read_evidence(capture_frames(study, rows), view="whole"))
    return out


@call("frames.each_library_complete", "Complete rows without nulls through each library")
def _frames_each_library_complete() -> Any:
    study = plan(metrics=THREE_METRICS)
    rows = unit_rows(study, standard(rate=RATES))
    return each(
        BACKENDS,
        lambda backend: read_evidence(capture_frames(study, rows, backend=backend), view="rows"),
    )


@call(
    "frames.row_order_and_extras",
    "Reversed and interleaved rows, other studies' rows, pandas index",
)
def _frames_row_order_and_extras() -> Any:
    study = plan(metrics=THREE_METRICS)
    rows = mixed_rows(study)
    baseline = capture_frames(study, rows)

    def same(evidence: OverlapEvidence) -> dict[str, Any]:
        return {
            "evidence_sha256": evidence.evidence_sha256,
            "equals_baseline": evidence == baseline,
        }

    def reordered(step: int) -> dict[str, list[dict[str, Any]]]:
        return {role: items[::-1][step:] + items[::-1][:step] for role, items in rows.items()}

    def with_other_study() -> dict[str, list[dict[str, Any]]]:
        other = plan(study_id="another-study", metrics=THREE_METRICS)
        extra = unit_rows(other, standard(SMALL, means=(99.0, 99.0, 99.0, 99.0)))
        return {role: rows[role] + extra[role] for role in ROLES}

    def indexed() -> OverlapEvidence:
        frames = as_backend(tables(rows), "pandas_arrow")
        frames["roster"].index = pd.Index(range(100, 100 + len(frames["roster"])), name="unit_id")
        frames["outcomes"].index = pd.Index(["x"] * len(frames["outcomes"]))
        return capture_overlap_frame(study, capture=receipt(study), **frames)

    def chunked() -> OverlapEvidence:
        frames = tables(rows)
        frames["outcomes"] = pa.concat_tables(
            [frames["outcomes"].slice(0, 7), frames["outcomes"].slice(7)]
        )
        return capture_overlap_frame(study, capture=receipt(study), **frames)

    return cases(
        {
            "baseline": lambda: same(baseline),
            "reversed": lambda: same(capture_frames(study, reordered(0))),
            "rotated": lambda: same(capture_frames(study, reordered(17))),
            "reversed_polars": lambda: same(capture_frames(study, reordered(0), backend="polars")),
            "other_study_rows": lambda: same(capture_frames(study, with_other_study())),
            "pandas_index_not_a_column": lambda: same(indexed()),
            "chunked_arrow": lambda: same(chunked()),
        }
    )


# --------------------------------------------------------------------------------------
# Numeric edges of the per-unit values
# --------------------------------------------------------------------------------------


def orders_only(values: Sequence[Sequence[float]], **fields: Any) -> Any:
    """Read one mean metric with explicit per-cell values."""
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3], **fields)
    cells = {
        cell: [{"orders": value} for value in group]
        for cell, group in zip(CELLS, values, strict=True)
    }
    return pair(study, cells)


def shifted(
    base: Sequence[float], offsets: Sequence[float] = (0.0, 4.0, 3.0, 2.0)
) -> list[list[float]]:
    return [[value + offset for value in base] for offset in offsets]


@call("numeric.large_offset", "Values near 1e12 and 1e15 with small spreads: centred moments")
def _numeric_large_offset() -> Any:
    return {
        "1e12": orders_only(shifted(spread(40, 1e12))),
        "1e15": orders_only(shifted(spread(40, 1e15))),
        "negative_1e15": orders_only(shifted(spread(40, -1e15))),
        "baseline_no_offset": orders_only(shifted(spread(40, 0.0))),
    }


@call("numeric.adjacent_floats", "Neighbouring doubles at 1e16 and integers above 2**53")
def _numeric_adjacent_floats() -> Any:
    base = 1e16
    second = nextafter(base, inf)
    third = nextafter(second, inf)
    wide = [base, second, third, second] * 10
    integers = [float(2**53 + 2 * k) for k in (0, 1, 2, 1)] * 10
    return {
        "adjacent_at_1e16": orders_only([wide, wide[::-1], wide[1:] + wide[:1], wide]),
        "integers_above_2_53": orders_only(
            [integers, [value + 4.0 for value in integers], integers, integers[::-1]]
        ),
        "one_ulp_effect": orders_only(
            [[1.0, 1.0 + 2.0**-52] * 20, [1.0 + 2.0**-52, 1.0 + 2.0**-51] * 20] * 2
        ),
    }


@call("numeric.decimal_fractions", "Decimal fractions that are not exact in binary")
def _numeric_decimal_fractions() -> Any:
    tenths = [0.1, 0.2, 0.3, 0.4, 0.7] * 8
    return {
        "tenths": orders_only(shifted(tenths, (0.0, 0.1, 0.2, 0.3))),
        "thirds": orders_only(shifted([1 / 3, 2 / 3, 1.0] * 14, (0.0, 1 / 3, 1 / 7, 1 / 9))),
    }


@call("numeric.signed_and_cancelling", "Signed values whose sums cancel; both zeros")
def _numeric_signed_and_cancelling() -> Any:
    cancelling = [-1e16, 1e16, 1.0, 0.0] * 10
    small = [-1.0, 1.0, 0.015625] * 14
    zeros = [0.0, -0.0] * 20
    return {
        "extreme_cancellation": orders_only(shifted(cancelling, (0.0, 2.0, 4.0, 6.0))),
        "small_signed": orders_only(shifted(small)),
        "both_zeros_with_one_nonzero_cell": orders_only([zeros, zeros, zeros, spread(40, 1.0)]),
    }


@call("numeric.near_overflow", "Values near the largest double and the smallest subnormal")
def _numeric_near_overflow() -> Any:
    biggest = 1.7976931348623157e308
    return cases(
        {
            "1e150_spread_accepted": lambda: orders_only(
                shifted(spread(40, 1e150, 1e149), (0.0,) * 4)
            ),
            "1e154_squares_overflow": lambda: orders_only(
                shifted(spread(40, 0.0, 1e154), (0.0,) * 4)
            ),
            "opposite_largest": lambda: orders_only([[-biggest, biggest] * 20] * 4),
            "largest_constant_cells": lambda: orders_only(
                [[biggest] * 40, [-biggest] * 40, [-biggest] * 40, [biggest] * 40]
            ),
            "largest_singletons": lambda: orders_only(
                [[biggest], [-biggest], [-biggest], [biggest]]
            ),
            "subnormal_variation": lambda: orders_only([[0.0, 5e-324] * 20] * 4),
            "subnormal_constant_cells": lambda: orders_only(
                [[0.0] * 40, [5e-324] * 40, [0.0] * 40, [5e-324] * 40]
            ),
            "subnormal_singletons": lambda: orders_only([[0.0], [5e-324], [0.0], [0.0]]),
            "1e-160_spread": lambda: orders_only(shifted(spread(40, 0.0, 1e-160), (0.0,) * 4)),
            "1e-170_spread_m2_underflows": lambda: orders_only(
                shifted(spread(40, 0.0, 1e-170), (0.0,) * 4)
            ),
        }
    )


@call("numeric.extreme_levels_and_small_cells", "Tiny levels with two-unit cells: critical values")
def _numeric_extreme_levels() -> Any:
    pairs = [[0.0, 1.0], [2.0, 3.5], [1.0, 2.0], [4.0, 4.25]]
    wide = shifted(spread(40, 0.0))
    return cases(
        {
            "two_units_alpha_0.05": lambda: orders_only(pairs),
            "two_units_alpha_1e-300": lambda: orders_only(pairs, alpha=1e-300),
            "two_units_alpha_1e-320": lambda: orders_only(pairs, alpha=1e-320),
            "forty_units_alpha_1e-320": lambda: orders_only(wide, alpha=1e-320),
            "forty_units_alpha_1e-100": lambda: orders_only(wide, alpha=1e-100),
            "forty_units_alpha_near_one": lambda: orders_only(wide, alpha=nextafter(1.0, 0.0)),
            "two_units_alpha_1e-300_values_1e60": lambda: orders_only(
                [[value * 1e60 for value in group] for group in pairs], alpha=1e-300
            ),
            "df_near_one_alpha_1e-320": lambda: pair(
                plan(
                    metrics=(ORDERS,),
                    claims=(claim("orders", "a_given_b_off", "difference"),),
                    alpha=1e-320,
                ),
                {
                    "00": [{"orders": 0.0}, {"orders": 1000.0}],
                    "10": [{"orders": value} for value in spread(40, 5.0, 2.0**-20)],
                    "01": [{"orders": value} for value in spread(40, 5.0)],
                    "11": [{"orders": value} for value in spread(40, 5.0)],
                },
                view="rows",
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Saved evidence and results: formats 1 and 2
# --------------------------------------------------------------------------------------

from increment.semantics.overlap import overlap_digest  # noqa: E402  (internal: exported nowhere)


def saved_evidence() -> OverlapEvidence:
    study = plan(metrics=THREE_METRICS)
    return capture_frames(study, mixed_rows(study))


def complete_evidence() -> OverlapEvidence:
    study = plan(metrics=THREE_METRICS)
    return capture_frames(study, unit_rows(study, standard(rate=RATES)))


def as_format_1(evidence: OverlapEvidence) -> OverlapEvidence:
    """The same counts as a format-1 document: a rounded mean offset instead of an exact sum."""
    cells = []
    for cell in evidence.cells:
        body = cell.model_dump(exclude={"residual_sum"})
        body["mean_delta"] = (
            None
            if cell.anchor is None
            else float(cell.residual_sum.as_fraction() / cell.n_observed)
        )
        cells.append(body)
    return OverlapEvidence(
        format=1,
        plan=evidence.plan,
        capture=evidence.capture,
        eligibility_counts=evidence.eligibility_counts,
        gate_counts=evidence.gate_counts,
        delivery_counts=evidence.delivery_counts,
        cells=cells,
        ingress=evidence.ingress,
    )


def reload_evidence(evidence: OverlapEvidence) -> dict[str, Any]:
    payload = evidence.to_json()
    restored = OverlapEvidence.from_json(payload, expected_sha256=evidence.evidence_sha256)
    return {
        "payload": payload,
        "format": restored.format,
        "equal": restored == evidence,
        "same_text": restored.to_json() == payload,
        "evidence_sha256": restored.evidence_sha256,
        "result": read_result(analyze_overlap(restored), "rows"),
    }


def reload_result(evidence: OverlapEvidence) -> dict[str, Any]:
    result = analyze_overlap(evidence)
    payload = result.to_json()
    restored = OverlapResult.from_json(payload, expected_sha256=result.result_sha256)
    return {
        "payload": payload,
        "format": restored.format,
        "equal": restored == result,
        "same_text": restored.to_json() == payload,
        "result_sha256": restored.result_sha256,
    }


@call("saved.evidence_format_2", "Evidence written and read back with its pinned digest")
def _saved_evidence_format_2() -> Any:
    return {
        "mixed": reload_evidence(saved_evidence()),
        "complete": reload_evidence(complete_evidence()),
    }


@call("saved.result_format_2", "A result written and read back with its pinned digest")
def _saved_result_format_2() -> Any:
    return {
        "mixed": reload_result(saved_evidence()),
        "complete": reload_result(complete_evidence()),
    }


@call("saved.format_1", "Format-1 evidence keeps its precision, digest and format through analysis")
def _saved_format_1() -> Any:
    current = complete_evidence()
    legacy = as_format_1(current)
    return {
        "evidence": reload_evidence(legacy),
        "result": reload_result(legacy),
        "whole_result": read_result(analyze_overlap(legacy), "whole"),
        "digest_differs_from_format_2": legacy.evidence_sha256 != current.evidence_sha256,
        "means": cell_means(legacy),
        "mixed": reload_evidence(as_format_1(saved_evidence())),
    }


def rewrite(
    payload: str, digest_key: str, kind: str, edit: Callable[[dict[str, Any]], Any]
) -> tuple[str, str]:
    """An edited document with its own digest recomputed, as an editor of the file could."""
    body = json.loads(payload)
    body.pop(digest_key)
    edit(body)
    fresh = overlap_digest(kind, body)
    return canonical_json_bytes({**body, digest_key: fresh}).decode("utf-8"), fresh


@call("saved.evidence_refusals", "Evidence documents that are stale, edited or malformed")
def _saved_evidence_refusals() -> Any:
    evidence = complete_evidence()
    payload = evidence.to_json()
    pinned = evidence.evidence_sha256

    def read(text: Any, expected: Any = pinned) -> Any:
        return OverlapEvidence.from_json(text, expected_sha256=expected).evidence_sha256

    def edited_file(edit: Callable[[dict[str, Any]], Any], *, repin: bool = True) -> Any:
        text, fresh = rewrite(payload, "evidence_sha256", "evidence", edit)
        return read(text, fresh if repin else pinned)

    def relabel(body: dict[str, Any]) -> None:
        body["format"] = 1

    def bump(body: dict[str, Any]) -> None:
        body["cells"][0]["n_observed"] += 1

    return cases(
        {
            "accepted": lambda: read(payload),
            "wrong_pinned_digest": lambda: read(payload, digest("another")),
            "pinned_digest_not_text": lambda: read(payload, None),
            "edited_count_old_digest": lambda: read(
                payload.replace('"n_assigned":40', '"n_assigned":41', 1)
            ),
            "edited_and_rehashed_old_pin": lambda: edited_file(
                lambda body: body["capture"].update(generation_id="edited"), repin=False
            ),
            "edited_and_rehashed_new_pin_accepted": lambda: edited_file(
                lambda body: body["capture"].update(generation_id="edited")
            ),
            "edited_count_breaks_cell": lambda: edited_file(bump),
            "edited_target_count": lambda: edited_file(
                lambda body: body["gate_counts"].__setitem__(0, 159)
            ),
            "edited_eligibility": lambda: edited_file(
                lambda body: body["eligibility_counts"].__setitem__(3, 161)
            ),
            "edited_delivery_order": lambda: edited_file(
                lambda body: body["delivery_counts"].reverse()
            ),
            "edited_delivery_count": lambda: edited_file(
                lambda body: body["delivery_counts"][2].update(n_without_delivery=41)
            ),
            "edited_outside_target_matching": lambda: edited_file(
                lambda body: body["delivery_counts"][8].update(n_matching=1)
            ),
            "edited_cell_order": lambda: edited_file(lambda body: body["cells"].reverse()),
            "edited_cell_assigned": lambda: edited_file(
                lambda body: body["cells"][4].update(n_assigned=39, n_observed=39)
            ),
            "edited_success_on_mean_metric": lambda: edited_file(
                lambda body: body["cells"][0].update(n_success=3)
            ),
            "edited_binary_moments": lambda: edited_file(
                lambda body: body["cells"][8].update(n_success=11)
            ),
            "edited_negative_m2": lambda: edited_file(
                lambda body: body["cells"][0].update(m2=-1.0)
            ),
            "edited_infeasible_m2": lambda: edited_file(
                lambda body: body["cells"][0].update(m2=1e9)
            ),
            "edited_moments_on_incomplete_cell": lambda: edited_file(
                lambda body: body["cells"][0].update(n_observed=39, n_missing=1)
            ),
            "edited_success_above_observed": lambda: edited_file(
                lambda body: body["cells"][8].update(n_success=41)
            ),
            "edited_moments_removed": lambda: edited_file(
                lambda body: body["cells"][0].update(anchor=None, residual_sum=None, m2=None)
            ),
            "edited_anchor_beyond_double": lambda: read(
                re.sub(r'"anchor":[-0-9.e+]+', '"anchor":1e999', payload, count=1)
            ),
            "edited_mean_beyond_double": lambda: edited_file(
                lambda body: body["cells"][0].update(anchor=1.7976931348623157e308)
            ),
            "edited_singleton_with_spread": lambda: edited_file(
                lambda body: (
                    [cell.update(n_assigned=1, n_observed=1) for cell in body["cells"][0::4]],
                    body["gate_counts"].__setitem__(0, 121),
                    body["eligibility_counts"].__setitem__(3, 121),
                    body["delivery_counts"][0].update(n_without_delivery=1),
                    body["delivery_counts"][1].update(n_without_delivery=1),
                )
            ),
            "edited_residual_even_coefficient": lambda: edited_file(
                lambda body: body["cells"][0]["residual_sum"].update(coefficient="2")
            ),
            "edited_gate_count_length": lambda: edited_file(lambda body: body["gate_counts"].pop()),
            "edited_ingress": lambda: edited_file(lambda body: body.update(ingress="notebook")),
            "edited_replay_status": lambda: edited_file(
                lambda body: body.update(replay_status="certified")
            ),
            "edited_capture_law": lambda: edited_file(
                lambda body: body["capture"].update(law_sha256=digest("another law"))
            ),
            "edited_followup_incomplete": lambda: edited_file(
                lambda body: body["capture"]["feeds"][3].update(complete_through=None)
            ),
            "relabelled_as_format_1": lambda: edited_file(relabel),
            "format_3": lambda: edited_file(lambda body: body.update(format=3)),
            "format_as_text": lambda: edited_file(lambda body: body.update(format="2")),
            "format_true": lambda: read(payload.replace('"format":2', '"format":true', 1)),
            "unexpected_field": lambda: edited_file(lambda body: body.update(note="x")),
            "missing_field": lambda: edited_file(lambda body: body.pop("ingress")),
            "without_its_digest": lambda: read(
                json.dumps(
                    {k: v for k, v in json.loads(payload).items() if k != "evidence_sha256"},
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            "noncanonical_spacing": lambda: read(json.dumps(json.loads(payload), sort_keys=True)),
            "noncanonical_key_order": lambda: read(
                json.dumps(dict(reversed(json.loads(payload).items())), separators=(",", ":"))
            ),
            "duplicate_key": lambda: read(payload[:-1] + ',"format":2}'),
            "nonfinite_number": lambda: read(payload.replace('"alpha":0.05', '"alpha":NaN', 1)),
            "not_json": lambda: read("not json"),
            "json_array": lambda: read("[]"),
            "bytes_payload": lambda: read(payload.encode()),
            "mapping_payload": lambda: read(json.loads(payload)),
        }
    )


@call("saved.format_1_refusals", "Format-1 evidence whose rounded moments were edited")
def _saved_format_1_refusals() -> Any:
    legacy = as_format_1(complete_evidence())
    payload = legacy.to_json()

    def edited_file(edit: Callable[[dict[str, Any]], Any]) -> Any:
        text, fresh = rewrite(payload, "evidence_sha256", "evidence", edit)
        return OverlapEvidence.from_json(text, expected_sha256=fresh).evidence_sha256

    def cell(index: int, **fields: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda body: body["cells"][index].update(fields)

    def shrink(body: dict[str, Any]) -> None:
        """One unit in cell 00 of every metric, with the counts that follow from it."""
        for item in body["cells"][0::4]:
            item.update(n_assigned=1, n_observed=1)
        body["cells"][8].update(n_success=0, anchor=0.0, mean_delta=0.0, m2=0.0)
        body["gate_counts"][0] = 121
        body["eligibility_counts"][3] = 121
        body["delivery_counts"][0].update(n_without_delivery=1)
        body["delivery_counts"][1].update(n_without_delivery=1)

    return cases(
        {
            "accepted": lambda: edited_file(lambda body: None) == legacy.evidence_sha256,
            "count_mismatch": lambda: edited_file(cell(0, n_observed=39)),
            "success_above_observed": lambda: edited_file(cell(8, n_success=41)),
            "moments_on_incomplete_cell": lambda: edited_file(cell(0, n_observed=39, n_missing=1)),
            "moments_removed": lambda: edited_file(cell(0, anchor=None, mean_delta=None, m2=None)),
            "mean_beyond_double": lambda: edited_file(
                cell(0, anchor=1.7976931348623157e308, mean_delta=1e308)
            ),
            "negative_offset": lambda: edited_file(cell(0, mean_delta=-0.5)),
            "offset_without_spread": lambda: edited_file(cell(0, m2=0.0)),
            "infeasible_spread": lambda: edited_file(cell(0, m2=1e9)),
            "singleton_with_spread": lambda: edited_file(shrink),
            "success_on_mean_metric": lambda: edited_file(cell(0, n_success=3)),
            "binary_without_success_count": lambda: edited_file(cell(8, n_success=None)),
            "binary_moments_mismatch": lambda: edited_file(cell(8, n_success=11)),
            "exact_sum_on_format_1": lambda: edited_file(
                cell(0, residual_sum={"coefficient": "1", "exponent": 0})
            ),
            "relabelled_as_format_2": lambda: edited_file(lambda body: body.update(format=2)),
        }
    )


@call("saved.result_refusals", "Result documents that are stale, edited or inconsistent")
def _saved_result_refusals() -> Any:
    result = analyze_overlap(complete_evidence())
    payload = result.to_json()
    pinned = result.result_sha256

    def read(text: Any, expected: Any = pinned) -> Any:
        return OverlapResult.from_json(text, expected_sha256=expected).result_sha256

    def edited_file(edit: Callable[[dict[str, Any]], Any], *, repin: bool = True) -> Any:
        text, fresh = rewrite(payload, "result_sha256", "result", edit)
        return read(text, fresh if repin else pinned)

    def row(index: int, **fields: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda body: body["rows"][index].update(fields)

    return cases(
        {
            "accepted": lambda: read(payload),
            "wrong_pinned_digest": lambda: read(payload, digest("another")),
            "edited_old_digest": lambda: read(
                payload.replace('"joint_decision":"criteria_met"', '"joint_decision":"not_met"', 1)
            ),
            "edited_and_rehashed_old_pin": lambda: edited_file(
                lambda body: body.update(joint_decision="not_met"), repin=False
            ),
            "edited_joint_decision": lambda: edited_file(
                lambda body: body.update(joint_decision="not_met")
            ),
            "edited_rollout": lambda: edited_file(
                lambda body: body.update(rollout="as_assigned_with_delivery_conflicts")
            ),
            "edited_row_decision": lambda: edited_file(row(6, decision="inconclusive")),
            "edited_row_estimate_outside_interval": lambda: edited_file(row(6, estimate=99.0)),
            "edited_row_estimate_inside_interval_accepted": lambda: edited_file(
                row(6, estimate=2.0)
            ),
            "edited_row_interval_needs_matching_decision": lambda: edited_file(
                row(7, lower=-9.0, upper=9.0)
            ),
            "edited_row_interval_same_decision_accepted": lambda: edited_file(
                row(7, lower=-9.0, upper=-8.0, estimate=-8.5)
            ),
            "edited_row_p_adjusted": lambda: edited_file(row(6, p_boundary_adj=0.5)),
            "edited_row_availability": lambda: edited_file(row(6, availability="fitted_small")),
            "edited_row_reasons": lambda: edited_file(row(6, reasons=[["11", "small_cell"]])),
            "edited_row_alpha_member": lambda: edited_file(row(6, alpha_member=0.05)),
            "edited_row_boundary": lambda: edited_file(row(14, boundary=0.5)),
            "edited_row_weights": lambda: edited_file(row(0, weights=[-1.0, 1.0, 0.0, 0.0])),
            "edited_row_role": lambda: edited_file(row(0, role="secondary")),
            "edited_unclaimed_row_gains_p_value": lambda: edited_file(row(0, p_boundary=0.5)),
            "edited_covariance_text_entry": lambda: edited_file(
                lambda body: body["covariance"][0]["matrix"][0].__setitem__(0, "0.1")
            ),
            "edited_unclaimed_row_gains_interval": lambda: edited_file(
                row(0, lower=0.0, upper=9.0)
            ),
            "edited_row_loses_se": lambda: edited_file(row(0, se=None)),
            "edited_row_order": lambda: edited_file(lambda body: body["rows"].reverse()),
            "edited_negative_se": lambda: edited_file(row(0, se=-1.0)),
            "edited_covariance_asymmetric": lambda: edited_file(
                lambda body: body["covariance"][0]["matrix"][0].__setitem__(1, 0.123)
            ),
            "edited_covariance_null": lambda: edited_file(
                lambda body: body["covariance"][0]["matrix"][0].__setitem__(0, None)
            ),
            "edited_covariance_shape": lambda: edited_file(
                lambda body: body["covariance"][0]["matrix"].pop()
            ),
            "edited_covariance_metric_order": lambda: edited_file(
                lambda body: body["covariance"].reverse()
            ),
            "edited_covariance_reasons": lambda: edited_file(
                lambda body: body["covariance"][0]["reasons"].__setitem__(0, [["11", "small_cell"]])
            ),
            "edited_cell_order_axis": lambda: edited_file(
                lambda body: body.update(cell_order=["11", "01", "10", "00"])
            ),
            "edited_family_members": lambda: edited_file(lambda body: body["family_members"].pop()),
            "edited_alpha": lambda: edited_file(lambda body: body.update(alpha=0.5)),
            "edited_plan_digest": lambda: edited_file(
                lambda body: body.update(plan_sha256=digest("another plan"))
            ),
            "edited_evidence_digest": lambda: edited_file(
                lambda body: body.update(evidence_sha256=digest("another evidence"))
            ),
            "edited_cells_break_evidence_digest": lambda: edited_file(
                lambda body: body["cells"][0].update(m2=body["cells"][0]["m2"] * 1.0000001)
            ),
            "format_3": lambda: edited_file(lambda body: body.update(format=3)),
            "noncanonical_spacing": lambda: read(json.dumps(json.loads(payload), sort_keys=True)),
            "without_its_digest": lambda: read(
                json.dumps(
                    {k: v for k, v in json.loads(payload).items() if k != "result_sha256"},
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            "not_json": lambda: read("{"),
            "bytes_payload": lambda: read(payload.encode()),
        }
    )


# --------------------------------------------------------------------------------------
# SDK archives: plans and decisions replayed from the original allocation bytes
# --------------------------------------------------------------------------------------


def sdk_config(
    *,
    revision: str = "archive-v1",
    a_enrollment: int = 10_000,
    b_enrollment: int = 10_000,
    layers: Sequence[Mapping[str, Any]] = (),
    holdouts: Sequence[Mapping[str, Any]] | None = None,
    extra: Sequence[Mapping[str, Any]] = (),
    b_arms: Sequence[tuple[str, int]] = (("off", 7500), ("on", 2500)),
) -> bytes:
    """An assignment-protocol-1 configuration in compact JSON."""
    config: dict[str, Any] = {
        "protocol": 1,
        "revision": revision,
        "layers": list(layers),
        "experiments": [
            {
                "key": "A",
                "enrollment_bps": a_enrollment,
                "arms": [{"key": "off", "weight_bps": 2500}, {"key": "on", "weight_bps": 7500}],
            },
            {
                "key": "B",
                "enrollment_bps": b_enrollment,
                "arms": [{"key": key, "weight_bps": weight} for key, weight in b_arms],
            },
            *extra,
        ],
    }
    if holdouts is not None:
        config["holdouts"] = list(holdouts)
    return json.dumps(config, separators=(",", ":")).encode("utf-8")


FULL = sdk_config()
PARTIAL = sdk_config(a_enrollment=8000)
SHARED_LAYER = sdk_config(
    layers=[
        {
            "key": "shared",
            "ranges": [
                {"experiment": "A", "start_bps": 0, "end_bps": 5000},
                {"experiment": "B", "start_bps": 5000, "end_bps": 10000},
            ],
        }
    ]
)
C_EXPERIMENT = {
    "key": "C",
    "enrollment_bps": 10_000,
    "arms": [{"key": "off", "weight_bps": 5000}, {"key": "on", "weight_bps": 5000}],
}
B_LAYER = sdk_config(
    layers=[
        {
            "key": "promo",
            "ranges": [
                {"experiment": "B", "start_bps": 0, "end_bps": 6000},
                {"experiment": "C", "start_bps": 6000, "end_bps": 10000},
            ],
        }
    ],
    extra=[C_EXPERIMENT],
)
HELD_OUT = sdk_config(holdouts=[{"key": "global", "held_out_bps": 1000, "targets": ["A", "B"]}])


def read_plan(study: OverlapPlan) -> dict[str, Any]:
    return {
        "a": study.a,
        "b": study.b,
        "law": study.law,
        "cell_probabilities": study.cell_probabilities,
        "law_sha256": study.law_sha256,
        "plan_sha256": study.plan_sha256,
        "family_sha256": study.family_sha256,
    }


@call("sdk.archive_bytes", "OverlapSdkArchive from original bytes; decoded or ambiguous input")
def _sdk_archive_bytes() -> Any:
    pretty = json.dumps(json.loads(FULL), indent=2).encode("utf-8")
    return cases(
        {
            "compact": lambda: read_plan(sdk_plan(OverlapSdkArchive.from_bytes(FULL))),
            "raw_bytes_equal_archive": lambda: (
                sdk_plan(FULL) == sdk_plan(OverlapSdkArchive.from_bytes(FULL))
            ),
            "reformatted_changes_archive_digest": lambda: {
                "law": sdk_plan(pretty).law,
                "same_factors": sdk_plan(pretty).a == sdk_plan(FULL).a,
            },
            "guide_archive": lambda: read_plan(sdk_plan(SDK_CONFIG)),
            "text": lambda: OverlapSdkArchive.from_bytes(FULL.decode()),
            "decoded_mapping": lambda: OverlapSdkArchive.from_bytes(json.loads(FULL)),
            "bytearray": lambda: OverlapSdkArchive.from_bytes(bytearray(FULL)),
            "constructed_directly": lambda: OverlapSdkArchive(),
            "not_utf8": lambda: OverlapSdkArchive.from_bytes(b"\xff"),
            "not_json": lambda: OverlapSdkArchive.from_bytes(b"{"),
            "duplicate_key": lambda: OverlapSdkArchive.from_bytes(
                FULL.replace(b'"protocol":1', b'"protocol":1,"protocol":1')
            ),
            "nonfinite_number": lambda: OverlapSdkArchive.from_bytes(
                FULL.replace(b'"protocol":1', b'"protocol":NaN')
            ),
            "wrong_protocol": lambda: OverlapSdkArchive.from_bytes(
                FULL.replace(b'"protocol":1', b'"protocol":2')
            ),
            "weights_not_summing": lambda: OverlapSdkArchive.from_bytes(
                FULL.replace(b'"weight_bps":2500', b'"weight_bps":5000', 1)
            ),
            "json_array": lambda: OverlapSdkArchive.from_bytes(b"[]"),
            "plan_config_is_text": lambda: sdk_plan(FULL.decode()),
        }
    )


@call("sdk.plan_from_archives", "sdk_overlap_plan: admission, layers, holdouts and arm selectors")
def _sdk_plan_from_archives() -> Any:
    newer = sdk_config(revision="archive-v2")
    three_arms = sdk_config(b_arms=(("off", 5000), ("on", 2500), ("extra", 2500)))
    closed = sdk_config(b_enrollment=0)
    uneven_holdouts = sdk_config(
        holdouts=[
            {"key": "global", "held_out_bps": 1000, "targets": ["A"]},
        ]
    )
    enrolled = {"target": "jointly_eligible_and_enrolled"}
    return cases(
        {
            "full_enrollment": lambda: read_plan(sdk_plan(FULL)),
            "two_archives": lambda: read_plan(sdk_plan(FULL, newer)),
            "same_archive_object_twice": lambda: read_plan(
                (lambda archive: sdk_plan(archive, archive))(OverlapSdkArchive.from_bytes(FULL))
            ),
            "swapped_arms": lambda: read_plan(sdk_plan(FULL, a_off="on", a_on="off")),
            "partial_enrollment_refused_for_eligible": lambda: sdk_plan(PARTIAL),
            "partial_enrollment_enrolled_target": lambda: read_plan(sdk_plan(PARTIAL, **enrolled)),
            "full_enrollment_enrolled_target": lambda: read_plan(sdk_plan(FULL, **enrolled)),
            "closed_enrollment": lambda: sdk_plan(closed, **enrolled),
            "holdout_shared": lambda: read_plan(sdk_plan(HELD_OUT, **enrolled)),
            "holdout_shared_eligible_target": lambda: sdk_plan(HELD_OUT),
            "holdout_on_one_side": lambda: read_plan(sdk_plan(uneven_holdouts, **enrolled)),
            "holdout_differs_between_archives": lambda: sdk_plan(
                HELD_OUT,
                sdk_config(
                    holdouts=[{"key": "global", "held_out_bps": 2000, "targets": ["A", "B"]}]
                ),
                **enrolled,
            ),
            "holdout_whole_population": lambda: sdk_plan(
                sdk_config(
                    holdouts=[{"key": "global", "held_out_bps": 10000, "targets": ["A", "B"]}]
                ),
                **enrolled,
            ),
            "same_layer": lambda: sdk_plan(
                SHARED_LAYER, a_target="shared", b_target="shared", **enrolled
            ),
            "b_in_layer": lambda: read_plan(sdk_plan(B_LAYER, b_target="promo", **enrolled)),
            "b_in_layer_eligible_target": lambda: sdk_plan(B_LAYER, b_target="promo"),
            "layered_experiment_named_directly": lambda: sdk_plan(B_LAYER, **enrolled),
            "experiment_not_in_layer": lambda: sdk_plan(
                B_LAYER, b_target="promo", b_experiment="A", **enrolled
            ),
            "same_experiment_two_revisions": lambda: sdk_plan(
                FULL, newer, b_target="A", b_experiment="A"
            ),
            "unknown_target": lambda: sdk_plan(FULL, a_target="Z"),
            "unknown_experiment": lambda: sdk_plan(FULL, b_experiment="Z"),
            "target_not_text": lambda: sdk_plan(FULL, a_target=1),
            "experiment_not_text": lambda: sdk_plan(FULL, a_experiment=None),
            "unknown_arm": lambda: sdk_plan(FULL, a_off="absent"),
            "arm_not_text": lambda: sdk_plan(FULL, b_on=1),
            "same_arm_twice": lambda: sdk_plan(FULL, a_off="on"),
            "three_arms": lambda: sdk_plan(three_arms),
            "registration_refused_like_a_plan": lambda: sdk_plan(FULL, alpha=1.5),
            "missing_barrier": lambda: sdk_plan(FULL, serving_barrier_id=""),
        }
    )


def sdk_flow(raw: bytes, n: int, **fields: Any) -> dict[str, Any]:
    """Plan from an archive, replay ``n`` accounts' decisions and read the captured result."""
    archive = OverlapSdkArchive.from_bytes(raw)
    study = sdk_plan(archive, **fields)
    rows = sdk_rows(study, raw, n, config=archive)
    evidence = capture_overlap_frame(study, capture=receipt(study), **tables(rows, gates=False))
    return read_evidence(evidence)


@call("sdk.capture_with_gates", "SDK decisions with partial enrollment, a holdout and a layer")
def _sdk_capture_with_gates() -> Any:
    enrolled = {"target": "jointly_eligible_and_enrolled"}
    return cases(
        {
            "partial_enrollment": lambda: sdk_flow(PARTIAL, 600, **enrolled),
            "holdout": lambda: sdk_flow(HELD_OUT, 600, **enrolled),
            "layer_with_sibling": lambda: sdk_flow(B_LAYER, 900, b_target="promo", **enrolled),
            "full": lambda: sdk_flow(FULL, 600),
        }
    )


@call("sdk.decision_rows", "sdk_overlap_decision: each disposition and decisions it refuses")
def _sdk_decision_rows() -> Any:
    when = ENTRY + timedelta(minutes=1)

    def decided(raw: bytes, target: str, status: str, experiment: str | None = None) -> Any:
        evaluator = compile_allocation(json.loads(raw))
        for index in range(2000):
            decision = evaluator.decide(target, f"account-{index}")
            if decision["status"] == status and experiment in (None, decision["experiment"]):
                return f"account-{index}", decision
        raise LookupError(status)

    def project(
        raw: bytes, target: str, status: str, experiment: str | None = None, **fields: Any
    ) -> Any:
        unit, decision = decided(raw, target, status, experiment)
        arguments = {
            "study_id": "checkout-and-promotion",
            "unit_id": unit,
            "decided_at": when,
            "decision": decision,
            "config": raw,
            **fields,
        }
        edit = arguments.pop("edit", None)
        if edit is not None:
            arguments["decision"] = edit(dict(decision))
        return sdk_overlap_decision(**arguments)

    paris = timezone(timedelta(hours=2))
    return cases(
        {
            "assigned": lambda: project(FULL, "A", "assigned"),
            "not_enrolled": lambda: project(PARTIAL, "A", "not_enrolled"),
            "held_out": lambda: project(HELD_OUT, "B", "held_out"),
            "layer_selects_b": lambda: project(B_LAYER, "promo", "assigned", "B"),
            "layer_selects_sibling": lambda: project(B_LAYER, "promo", "assigned", "C"),
            "archive_object": lambda: project(
                FULL, "A", "assigned", config=OverlapSdkArchive.from_bytes(FULL)
            ),
            "other_zone_normalized": lambda: project(
                FULL, "A", "assigned", decided_at=when.astimezone(paris)
            ),
            "naive_time": lambda: project(
                FULL, "A", "assigned", decided_at=when.replace(tzinfo=None)
            ),
            "text_time": lambda: project(FULL, "A", "assigned", decided_at="2026-01-01T00:01:00Z"),
            "empty_study": lambda: project(FULL, "A", "assigned", study_id=""),
            "unit_not_text": lambda: project(FULL, "A", "assigned", unit_id=7),
            "another_unit": lambda: project(FULL, "A", "assigned", unit_id="someone-else"),
            "forged_arm": lambda: project(
                FULL,
                "A",
                "assigned",
                edit=lambda d: d | {"arm": "on" if d["arm"] == "off" else "off"},
            ),
            "forged_weight": lambda: project(
                FULL, "A", "assigned", edit=lambda d: d | {"arm_bps": 5000}
            ),
            "forged_weight_bool": lambda: project(
                FULL, "A", "assigned", edit=lambda d: d | {"arm_bps": True}
            ),
            "forged_status": lambda: project(
                FULL, "A", "assigned", edit=lambda d: d | {"status": "held_out"}
            ),
            "forged_revision": lambda: project(
                FULL, "A", "assigned", edit=lambda d: d | {"revision": "archive-v0"}
            ),
            "extra_field": lambda: project(FULL, "A", "assigned", edit=lambda d: d | {"note": "x"}),
            "missing_field": lambda: project(
                FULL, "A", "assigned", edit=lambda d: {k: v for k, v in d.items() if k != "arm"}
            ),
            "unknown_target": lambda: project(
                FULL, "A", "assigned", edit=lambda d: d | {"target": "Z"}
            ),
            "decision_from_other_archive": lambda: project(
                FULL, "A", "assigned", config=sdk_config(revision="archive-v2")
            ),
            "decision_not_a_mapping": lambda: project(
                FULL, "A", "assigned", edit=lambda d: tuple(d)
            ),
            "config_text": lambda: project(FULL, "A", "assigned", config=FULL.decode()),
        }
    )


# --------------------------------------------------------------------------------------
# Planning: simulate_overlap
# --------------------------------------------------------------------------------------


def launch_plan(**fields: Any) -> OverlapPlan:
    """An external plan with launch criteria on orders, a cost guardrail and a binary secondary."""
    return plan(
        **{
            "metrics": THREE_METRICS,
            "claims": (*GUIDE_CLAIMS, claim("converted", "interaction", "difference")),
            **fields,
        }
    )


def launch_outcomes(
    frame: Callable[[dict[str, list[Any]]], Any] = pa.table,
    *,
    means: Sequence[float] = (10.0, 14.0, 13.0, 12.0),
    cost: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    rate: Sequence[int] = (2, 4, 3, 5),
    converted: Callable[[float], Any] = float,
) -> dict[str, Any]:
    """Eight equally likely paired outcomes per cell; ``rate`` successes out of eight."""
    return {
        cell: frame(
            {
                "orders": spread(8, means[index], 0.5),
                "cost": spread(8, cost[index], 2.0**-6),
                "converted": [converted(value) for value in hits(8, rate[index])],
            }
        )
        for index, cell in enumerate(CELLS)
    }


@call("power.launch_criteria", "Joint launch criteria, a guardrail and an interaction, 3 metrics")
def _power_launch_criteria() -> Any:
    return {
        "effects": simulate(launch_plan(), launch_outcomes(), n_target=600),
        "no_effects": simulate(
            launch_plan(), launch_outcomes(means=(10.0,) * 4, rate=(3,) * 4), n_target=600
        ),
        "guardrail_at_its_margin": simulate(
            launch_plan(), launch_outcomes(cost=(1.0, 1.0, 1.0, 1.05)), n_target=600
        ),
        "guardrail_beyond_its_margin": simulate(
            launch_plan(), launch_outcomes(cost=(1.0, 1.0, 1.0, 1.25)), n_target=600
        ),
        "lower_is_better_primary": simulate(
            launch_plan(metrics=(metric(better="lower"), COST, CONVERTED)),
            launch_outcomes(),
            n_target=600,
        ),
        "unequal_weights": simulate(
            launch_plan(a=factor("a", 1, 3), b=factor("b", 4, 1)), launch_outcomes(), n_target=600
        ),
    }


@call("power.seed", "The public seed: the same seed repeats, another seed differs; its range")
def _power_seed() -> Any:
    study, outcomes = launch_plan(), launch_outcomes()
    seeds = {
        "0": 0,
        "1": 1,
        "321": 321,
        "largest": MAX_EXACT,
        "negative": -1,
        "above_largest": 2**53,
        "float": 321.0,
        "bool": True,
        "none": None,
        "text": "321",
    }
    out = each(
        tuple(seeds), lambda name: simulate(study, outcomes, seed=seeds[name], replications=50)
    )
    out["repeat_321_equal"] = attempt(
        lambda: (
            simulate_overlap(study, n_target=400, cell_outcomes=outcomes, replications=50, seed=321)
            == simulate_overlap(
                study, n_target=400, cell_outcomes=outcomes, replications=50, seed=321
            )
        )
    )
    return out


@call("power.n_target", "Joint enrollment: zero, one, typical, 2**53 - 1 and just outside")
def _power_n_target() -> Any:
    study, outcomes = launch_plan(), launch_outcomes()
    sizes = {
        "0": 0,
        "1": 1,
        "119": 119,
        "120": 120,
        "400": 400,
        "100000": 100_000,
        "largest": MAX_EXACT,
        "negative": -1,
        "above_largest": 2**53,
        "float": 400.0,
        "bool": True,
        "none": None,
    }
    return each(
        tuple(sizes), lambda name: simulate(study, outcomes, n_target=sizes[name], replications=20)
    )


@call("power.replications", "Number of runs: one, typical and values the call refuses")
def _power_replications() -> Any:
    study, outcomes = launch_plan(), launch_outcomes()
    counts = {
        "1": 1,
        "2": 2,
        "200": 200,
        "zero": 0,
        "negative": -5,
        "above_largest": 2**53,
        "float": 20.0,
        "bool": True,
        "none": None,
    }
    return each(tuple(counts), lambda name: simulate(study, outcomes, replications=counts[name]))


@call("power.outcome_frames", "Cell outcome frames from pyarrow, polars and pandas; column types")
def _power_outcome_frames() -> Any:
    study = launch_plan()
    frames = {
        "pyarrow": pa.table,
        "polars": pl.DataFrame,
        "pandas": pd.DataFrame,
        "pandas_arrow": lambda columns: pa.table(columns).to_pandas(types_mapper=pd.ArrowDtype),
    }
    out = each(
        tuple(frames), lambda name: simulate(study, launch_outcomes(frames[name]), replications=50)
    )
    typed = {
        "boolean_binary": lambda: launch_outcomes(converted=bool),
        "integer_binary": lambda: launch_outcomes(converted=int),
        "integer_mean": lambda: {
            cell: frame.set_column(
                0, "orders", pa.array([int(v * 2) for v in frame["orders"].to_pylist()])
            )
            for cell, frame in launch_outcomes().items()
        },
        "float32_mean": lambda: {
            cell: frame.set_column(0, "orders", frame["orders"].cast(pa.float32()))
            for cell, frame in launch_outcomes().items()
        },
        "decimal_mean_exact": lambda: {
            cell: frame.set_column(
                0, "orders", pa.array([Decimal(str(v)) for v in frame["orders"].to_pylist()])
            )
            for cell, frame in launch_outcomes().items()
        },
        "columns_in_another_order": lambda: {
            cell: frame.select(["converted", "orders", "cost"])
            for cell, frame in launch_outcomes().items()
        },
        "rows_in_another_order": lambda: {
            cell: frame.take(list(range(len(frame)))[::-1])
            for cell, frame in launch_outcomes().items()
        },
        "one_row_per_cell": lambda: {
            cell: frame.slice(0, 1) for cell, frame in launch_outcomes().items()
        },
        "duplicated_rows_same_law": lambda: {
            cell: pa.concat_tables([frame, frame]) for cell, frame in launch_outcomes().items()
        },
    }
    out.update(each(tuple(typed), lambda name: simulate(study, typed[name](), replications=50)))
    return out


@call("power.outcome_refusals", "Cell outcome inputs the simulation refuses")
def _power_outcome_refusals() -> Any:
    study = launch_plan()
    good = launch_outcomes()

    def with_cell(cell: str, frame: Any) -> dict[str, Any]:
        return good | {cell: frame}

    def column(name: str, values: list[Any], kind: Any = None) -> pa.Table:
        frame = good["11"]
        return frame.set_column(frame.column_names.index(name), name, pa.array(values, kind))

    table = {
        "three_cells": lambda: {cell: good[cell] for cell in CELLS[:3]},
        "five_cells": lambda: good | {"12": good["11"]},
        "integer_cell_keys": lambda: {int(cell): frame for cell, frame in good.items()},
        "not_a_mapping": lambda: list(good.values()),
        "none": lambda: None,
        "missing_metric_column": lambda: with_cell("11", good["11"].drop_columns(["cost"])),
        "extra_column": lambda: with_cell(
            "11", good["11"].append_column("visits", pa.array([1.0] * 8))
        ),
        "empty_frame": lambda: with_cell("10", good["10"].slice(0, 0)),
        "text_metric": lambda: with_cell("11", column("orders", ["1"] * 8)),
        "boolean_mean_metric": lambda: with_cell("11", column("orders", [True] * 8)),
        "nonbinary_metric": lambda: with_cell(
            "11", column("converted", [0.0, 1.0, 0.5] + [0.0] * 5)
        ),
        "null_binary": lambda: with_cell("11", column("converted", [None] + [1.0] * 7)),
        "null_mean": lambda: with_cell("11", column("orders", [None] + [1.0] * 7)),
        "nan_mean": lambda: with_cell("11", column("orders", [nan] + [1.0] * 7)),
        "infinite_mean": lambda: with_cell("11", column("orders", [inf] + [1.0] * 7)),
        "integer_above_2_53": lambda: with_cell("11", column("orders", [2**53 + 1] + [1] * 7)),
        "integer_at_2_53_accepted": lambda: with_cell("11", column("orders", [2**53] + [1] * 7)),
        "decimal_tenth_inexact": lambda: with_cell(
            "11", column("orders", [Decimal("0.1")] + [Decimal("1.0")] * 7)
        ),
        "list_of_rows": lambda: with_cell("11", good["11"].to_pylist()),
        "lazy_frame": lambda: with_cell("11", pl.from_arrow(good["11"]).lazy()),
        "plan_not_a_plan": lambda: good,
    }

    def run(name: str) -> Any:
        target = None if name == "plan_not_a_plan" else study
        return simulate(target, table[name](), replications=10)

    return each(tuple(table), run)


@call("power.numeric_edges", "Constant outcomes, extreme values and effects that cannot be stated")
def _power_numeric_edges() -> Any:
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3])
    biggest = 1.7976931348623157e308

    def outcomes(*groups: Sequence[float]) -> dict[str, pa.Table]:
        return {
            cell: pa.table({"orders": list(group)})
            for cell, group in zip(CELLS, groups, strict=True)
        }

    table = {
        "constant_cells": outcomes([10.0], [14.0], [13.0], [12.0]),
        "one_cell_varies": outcomes([10.0], [14.0], [13.0], spread(8, 12.0)),
        "large_offset": outcomes(*shifted(spread(8, 1e15))),
        "adjacent_floats": outcomes(*([[1e16, nextafter(1e16, inf)]] * 4)),
        "both_zeros": outcomes([0.0, -0.0, 1.0], [0.0, 2.0], [-0.0, 3.0], [0.0, 4.0]),
        "opposite_largest": outcomes(*([[-biggest, biggest]] * 4)),
        "subnormal_variation": outcomes(*([[0.0, 5e-324]] * 4)),
        "truth_overflows": outcomes([-biggest], [biggest], [biggest], [-biggest]),
        "truth_underflows": outcomes([0.0], [0.0], [0.0], [5e-324]),
        "tiny_interaction_truth": outcomes([0.0], [5e-324], [0.0], [0.0]),
    }
    out = each(
        tuple(table), lambda name: simulate(study, table[name], n_target=200, replications=20)
    )
    marginal = plan(metrics=(ORDERS,), claims=(claim("orders", "a_marginal", "difference"),))
    out["claimed_truth_underflows"] = attempt(
        lambda: simulate(marginal, table["tiny_interaction_truth"], n_target=200, replications=20)
    )
    return out


# --------------------------------------------------------------------------------------
# DuckDB files in temporary directories, and results that depend on where the file is
# --------------------------------------------------------------------------------------


def merged(first: Any, second: Any) -> Any:
    """Two normalised runs as one: a leaf that differs between them is not recorded."""
    if isinstance(first, dict) and isinstance(second, dict) and first.keys() == second.keys():
        return {key: merged(first[key], second[key]) for key in first}
    if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        return [merged(a, b) for a, b in zip(first, second, strict=True)]
    return first if type(first) is type(second) and first == second else VARIES


def both_runs(run: Callable[[Path], Any]) -> Any:
    """Run in two fresh temporary directories and keep what does not depend on the path."""
    results = []
    for _ in range(2):
        with TemporaryDirectory() as directory:
            results.append(attempt(lambda directory=directory: run(Path(directory))))
    return merged(*results)


def in_directory(run: Callable[[Path], Any]) -> Any:
    """Run once in a fresh temporary directory; ``run`` records nothing tied to its path."""
    with TemporaryDirectory() as directory:
        return run(Path(directory))


def publish(path: Path, frames: Mapping[str, Any], *, schema: str | None = None) -> None:
    """Write tables to a DuckDB file, checkpoint it and close the writer."""
    con = ibis.duckdb.connect(path)
    try:
        if schema is not None:
            con.raw_sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        for name, frame in frames.items():
            con.create_table(name, frame, database=schema, overwrite=True)
        con.raw_sql("CHECKPOINT")
    finally:
        con.disconnect()


@contextmanager
def opened(path: Path, *, read_only: bool = False) -> Iterator[Any]:
    con = ibis.duckdb.connect(path, read_only=read_only)
    try:
        yield con
    finally:
        con.disconnect()


def relations(con: Any, catalog: str, schema: str = "main") -> dict[str, Any]:
    """The four pair inputs as catalog- and schema-qualified native tables."""
    return {role: con.table(role, database=(catalog, schema)) for role in ROLES}


def bound_capture(
    study: OverlapPlan, native: Mapping[str, Any], capture: OverlapCapture | None = None
) -> OverlapEvidence:
    """Bind the producer's receipt to the tables, then capture under the bound receipt."""
    bound = bind_overlap_warehouse(
        study, capture=receipt(study) if capture is None else capture, **native
    )
    return capture_overlap_warehouse(study, capture=bound, **native)


def warehouse_capture(
    study: OverlapPlan,
    rows: Mapping[str, list[dict[str, Any]]],
    directory: Path,
    *,
    capture: OverlapCapture | None = None,
    name: str = "overlap",
) -> OverlapEvidence:
    """Publish the rows to ``<name>.duckdb``, bind the receipt and capture from the tables."""
    path = directory / f"{name}.duckdb"
    publish(path, tables(rows, gates=preassigned(study)))
    with opened(path) as con:
        return bound_capture(study, relations(con, name), capture)


def stable_receipt(capture: OverlapCapture) -> dict[str, Any]:
    """A warehouse receipt without the identities that hash the database path."""
    return {
        "generation_scheme": capture.generation_id.split(":")[0],
        "cutoff": capture.cutoff,
        "origin": capture.origin,
        "law_sha256": capture.law_sha256,
        "archive_sha256": capture.archive_sha256,
        "feeds": [
            {
                "role": item.role,
                "source_scheme": item.source_id.split(":")[0],
                "version": item.version,
                "recipe_sha256": item.recipe_sha256,
                "covered_from": item.covered_from,
                "complete_through": item.complete_through,
            }
            for item in capture.feeds
        ],
    }


def stable_read(evidence: OverlapEvidence) -> dict[str, Any]:
    """Warehouse evidence and its readout without path-dependent identities and digests."""
    result = attempt(lambda: read_result(analyze_overlap(evidence), "rows")["value"])
    return {
        "format": evidence.format,
        "ingress": evidence.ingress,
        "receipt": stable_receipt(evidence.capture),
        "eligibility_counts": evidence.eligibility_counts,
        "gate_counts": evidence.gate_counts,
        "delivery_counts": evidence.delivery_counts,
        "cells": evidence.cells,
        "means": cell_means(evidence),
        "result": result,
    }


def compared(frame: OverlapEvidence, warehouse: OverlapEvidence) -> dict[str, Any]:
    """Where the dataframe and warehouse captures of the same rows agree."""
    out = {
        "cells_equal": frame.cells == warehouse.cells,
        "counts_equal": (
            frame.eligibility_counts,
            frame.gate_counts,
            frame.delivery_counts,
        )
        == (warehouse.eligibility_counts, warehouse.gate_counts, warehouse.delivery_counts),
        "ingress": (frame.ingress, warehouse.ingress),
        "format": (frame.format, warehouse.format),
    }
    try:
        left, right = analyze_overlap(frame), analyze_overlap(warehouse)
    except Exception as error:
        out["analysis"] = {"$raised": raised(error)}
    else:
        out["rows_equal"] = left.rows == right.rows
        out["covariance_equal"] = left.covariance == right.covariance
        out["joint_decision_equal"] = left.joint_decision == right.joint_decision
    return out


def both_paths(
    study: OverlapPlan,
    rows: Mapping[str, list[dict[str, Any]]],
    directory: Path,
    *,
    capture: OverlapCapture | None = None,
    read: bool = True,
) -> dict[str, Any]:
    """The same per-unit rows through the dataframe path and the warehouse path."""
    out: dict[str, Any] = {}
    try:
        frame: Any = capture_frames(study, rows, capture=capture)
    except Exception as error:
        frame = raised(error)
        out["frame"] = {"$raised": frame}
    try:
        warehouse = warehouse_capture(study, rows, directory, capture=capture)
    except Exception as error:
        out["warehouse"] = {"$raised": raised(error)}
        if isinstance(frame, OverlapEvidence):
            out["frame"] = "accepted"
        out["same_refusal"] = norm(frame) == norm(raised(error))
        return out
    if read:
        out["warehouse"] = stable_read(warehouse)
    if isinstance(frame, OverlapEvidence):
        out["parity"] = compared(frame, warehouse)
    else:
        out["warehouse_accepted"] = True
    return out


@call(
    "warehouse.registered_pair", "Reference: bind four native DuckDB tables, then capture from them"
)
def _warehouse_registered_pair() -> Any:
    study = plan(metrics=THREE_METRICS)
    rows = mixed_rows(study)

    def run(directory: Path) -> Any:
        path = directory / "experiments.duckdb"
        publish(path, tables(rows))
        with opened(path) as con:
            native = relations(con, "experiments")
            bound = bind_overlap_warehouse(study, capture=receipt(study), **native)
            evidence = capture_overlap_warehouse(study, capture=bound, **native)
            rebound = bind_overlap_warehouse(study, capture=bound, **native)
        return {
            "receipt": bound,
            "read": read_evidence(evidence, view="whole"),
            "parity": compared(capture_frames(study, rows), evidence),
            "binding_repeats": rebound == bound,
            "saved": reload_evidence(evidence),
        }

    return both_runs(run)


EDGE_VALUES: dict[str, Callable[[], list[list[float]]]] = {
    "large_offset": lambda: shifted(spread(40, 1e15)),
    "adjacent_floats": lambda: (lambda wide: [wide, wide[::-1], wide[1:] + wide[:1], wide])(
        [1e16, nextafter(1e16, inf), nextafter(nextafter(1e16, inf), inf), nextafter(1e16, inf)]
        * 10
    ),
    "extreme_cancellation": lambda: shifted([-1e16, 1e16, 1.0, 0.0] * 10, (0.0, 2.0, 4.0, 6.0)),
    "decimal_fractions": lambda: shifted([0.1, 0.2, 0.3, 0.4, 0.7] * 8, (0.0, 0.1, 0.2, 0.3)),
    "wide_exponent_range": lambda: shifted(
        [1e-300, 1e-10, 1.0, 1e10, 1e100] * 8, (0.0, 1.0, 2.0, 3.0)
    ),
    "both_zeros": lambda: [[0.0, -0.0] * 20] * 3 + [spread(40, 1.0)],
}


def edge_study() -> tuple[OverlapPlan, dict[str, list[dict[str, Any]]]]:
    """One plan whose mean metrics each carry one numeric edge, forty units per cell."""
    metrics = tuple(
        metric(name, role="primary" if index == 0 else "secondary")
        for index, name in enumerate(EDGE_VALUES)
    )
    study = plan(metrics=metrics, claims=(claim(metrics[0].name, "interaction", "difference"),))
    groups = {name: make() for name, make in EDGE_VALUES.items()}
    values = {
        cell: [{name: groups[name][index][unit] for name in groups} for unit in range(40)]
        for index, cell in enumerate(CELLS)
    }
    return study, unit_rows(study, values)


@call(
    "warehouse.same_rows_as_frames", "Per-unit rows through both paths: gates, SDK, missing, edges"
)
def _warehouse_same_rows_as_frames() -> Any:
    enrolled = gated(metrics=THREE_METRICS)
    partial = sdk_plan(PARTIAL, target="jointly_eligible_and_enrolled")
    weighted = plan(a=factor("a", 1, 3), b=factor("b", 3, 1), metrics=THREE_METRICS)
    three = plan(metrics=THREE_METRICS)
    table: dict[str, Callable[[], tuple[OverlapPlan, dict[str, list[dict[str, Any]]]]]] = {
        "unequal_weights": lambda: (
            weighted,
            unit_rows(weighted, standard((30, 90, 35, 60), rate=RATES)),
        ),
        "empty_inputs": lambda: (three, unit_rows(three, {})),
        "empty_cell_and_singleton": lambda: (
            three,
            unit_rows(three, standard((40, 1, 40, 0), rate=RATES)),
        ),
        "declined_gates": lambda: (enrolled, with_declines(enrolled)),
        "sdk_partial_enrollment": lambda: (partial, sdk_rows(partial, PARTIAL, 400)),
        "numeric_edges": edge_study,
    }

    def run(directory: Path) -> Any:
        out = {}
        for name, make in table.items():
            folder = directory / name
            folder.mkdir()
            out[name] = attempt(lambda make=make, folder=folder: both_paths(*make(), folder))
        return out

    return in_directory(run)


HAZARDS: dict[str, Callable[[dict[str, list[dict[str, Any]]]], Any]] = {
    "duplicate_roster_unit": lambda rows: rows["roster"].append(dict(rows["roster"][0])),
    "duplicate_decision": lambda rows: rows["decisions"].append(dict(rows["decisions"][0])),
    "duplicate_delivery_event": lambda rows: rows["deliveries"].append(dict(rows["deliveries"][0])),
    "duplicate_outcome": lambda rows: rows["outcomes"].append(dict(rows["outcomes"][0])),
    "empty_unit": set_row("roster", 0, unit_id=""),
    "null_status": set_row("decisions", 0, status=None),
    "null_delivered_arm": set_row("deliveries", 0, delivered_arm=None),
    "empty_metric_name": set_row("outcomes", 0, metric=""),
    "nan_value": set_row("outcomes", 0, value=nan),
    "orphan_decision": lambda rows: rows["decisions"].append(
        {**rows["decisions"][0], "unit_id": "stranger"}
    ),
    "orphan_delivery": lambda rows: rows["deliveries"].append(
        {**rows["deliveries"][0], "unit_id": "stranger", "event_id": "stranger"}
    ),
    "missing_decision": lambda rows: (rows["decisions"].pop(1), rows["deliveries"].clear()),
    "unexpected_decision": lambda rows: rows["roster"][0].update(
        eligible_b=False, gate_a=None, gate_b=None, gate_at_a=None, gate_at_b=None
    ),
    "entry_before_open": set_row("roster", 0, entry_at=ENTRY - timedelta(microseconds=1)),
    "eligibility_before_entry": set_row("roster", 0, entry_at=ENTRY + timedelta(seconds=1)),
    "eligibility_after_start": set_row(
        "roster", 0, eligibility_at_a=START + timedelta(microseconds=1)
    ),
    "eligibility_at_first_decision": set_row(
        "roster", 0, eligibility_at_b=ENTRY + timedelta(minutes=1)
    ),
    "revision_mismatch": set_row("decisions", 0, revision="rev-old"),
    "archive_mismatch": set_row("decisions", 0, archive_sha256=digest("x")),
    "decision_after_start": set_row("decisions", 1, decided_at=START + timedelta(microseconds=1)),
    "invalid_status": set_row("decisions", 0, status="pending"),
    "assigned_wrong_weight": set_row("decisions", 0, assigned_weight=7),
    "missing_gate": set_row("roster", 0, gate_at_a=None),
    "gate_at_first_decision": set_row("roster", 0, gate_at_b=ENTRY + timedelta(minutes=1)),
    "gate_false_but_assigned": set_row("roster", 0, gate_a=False),
    "declined_under_guaranteed_admission": lambda rows: (
        rows["decisions"][0].update(status="not_enrolled", arm=None, assigned_weight=None),
        rows["roster"][0].update(gate_a=False),
        rows["deliveries"].clear(),
    ),
    "delivery_before_start": lambda rows: rows["deliveries"][0].update(
        delivered_at=START - timedelta(microseconds=1)
    ),
    "delivery_after_cutoff": lambda rows: rows["deliveries"][0].update(
        delivered_at=CUTOFF + timedelta(microseconds=1)
    ),
    "neither_eligible_fixed_at_delivery": lambda rows: (
        rows["roster"].append(
            {
                **rows["roster"][0],
                "unit_id": "outsider",
                "eligible_a": False,
                "eligible_b": False,
                "eligibility_at_a": START,
                "gate_a": None,
                "gate_b": None,
                "gate_at_a": None,
                "gate_at_b": None,
            }
        ),
        rows["deliveries"].append(
            {**rows["deliveries"][0], "unit_id": "outsider", "event_id": "outsider"}
        ),
    ),
    "window_mismatch": set_row("outcomes", 0, window_end=END - timedelta(microseconds=1)),
    "definition_mismatch": set_row("outcomes", 0, definition_sha256=digest("another recipe")),
    "finalized_after_cutoff": set_row(
        "outcomes", 0, finalized_at=CUTOFF + timedelta(microseconds=1)
    ),
    "finalized_before_end": set_row("outcomes", 0, finalized_at=END - timedelta(microseconds=1)),
    "squares_overflow": lambda rows: [
        row.update(value=row["value"] * 1e155) for row in rows["outcomes"]
    ],
    "subnormal_variation": lambda rows: [
        row.update(value=5e-324 * (index % 2)) for index, row in enumerate(rows["outcomes"])
    ],
    "two_hazards_first_reported": lambda rows: (
        rows["outcomes"].append(dict(rows["outcomes"][0])),
        rows["roster"][0].update(entry_at=ENTRY - timedelta(microseconds=1)),
    ),
}


@call("warehouse.same_refusals_as_frames", "Each data hazard through both paths: code and context")
def _warehouse_same_refusals_as_frames() -> Any:
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3])

    def run(directory: Path) -> Any:
        out = {}
        for name, edit in HAZARDS.items():
            rows = unit_rows(study, standard(SMALL))
            edit(rows)
            folder = directory / name
            folder.mkdir()
            out[name] = attempt(
                lambda rows=rows, folder=folder: both_paths(study, rows, folder, read=False)
            )
        return out

    return in_directory(run)


@call(
    "warehouse.binding_refusals", "Tables the warehouse path does not qualify, and stale receipts"
)
def _warehouse_binding_refusals() -> Any:  # noqa: PLR0915
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3])
    rows = unit_rows(study, standard(SMALL))
    frames = tables(rows)
    declared = receipt(study)

    def bind(native: Mapping[str, Any], capture: Any = declared) -> OverlapCapture:
        return bind_overlap_warehouse(study, capture=capture, **native)

    def bound_roster(con: Any, name: str, catalog: str = "overlap", schema: str = "main") -> str:
        native = relations(con, "overlap") | {"roster": con.table(name, database=(catalog, schema))}
        return bind(native).feed("roster").source_id

    def run(directory: Path) -> Any:  # noqa: PLR0915
        path = directory / "overlap.duckdb"
        publish(path, frames)
        publish(directory / "other.duckdb", frames)
        publish(directory / "nested.duckdb", frames, schema="analytics")
        out: dict[str, Any] = {}
        with opened(path) as con:
            native = relations(con, "overlap")

            def swapped(role: str, name: str) -> dict[str, Any]:
                return native | {role: con.table(name, database=("overlap", "main"))}

            first = bind(native)
            out["receipt"] = stable_receipt(first)
            out["capture_without_binding"] = attempt(
                lambda: capture_overlap_warehouse(study, capture=declared, **native)
            )
            out["unqualified_tables"] = attempt(
                lambda: bind({role: con.table(role) for role in ROLES})
            )
            out["schema_only_qualified"] = attempt(
                lambda: bind({role: con.table(role, database="main") for role in ROLES})
            )
            out["filtered_expression"] = attempt(
                lambda: bind(
                    native | {"roster": native["roster"].filter(native["roster"].eligible_a)}
                )
            )
            out["dataframe_for_table"] = attempt(
                lambda: bind(native | {"roster": frames["roster"]})
            )
            out["memtable_for_table"] = attempt(
                lambda: bind(native | {"roster": ibis.memtable(frames["roster"])})
            )
            out["none_for_table"] = attempt(lambda: bind(native | {"roster": None}))
            out["capture_is_none"] = attempt(lambda: bind(native, None))
            out["law_mismatch_before_reading"] = attempt(
                lambda: bind(native, receipt(plan(b=factor("b", 1, 3))))
            )
            con.raw_sql("CREATE VIEW roster_view AS SELECT * FROM roster")
            out["view"] = attempt(lambda: bind(swapped("roster", "roster_view")))
            con.raw_sql("CREATE TABLE Roster_Copy AS SELECT * FROM roster")
            out["mixed_case_reference_same_identity"] = attempt(
                lambda: (
                    bound_roster(con, "Roster_Copy")
                    == bound_roster(con, "roster_copy", "OVERLAP", "MAIN")
                )
            )
            out["another_table_another_identity"] = attempt(
                lambda: bound_roster(con, "Roster_Copy") != first.feed("roster").source_id
            )
            con.raw_sql("CREATE TABLE roster_default AS SELECT * FROM roster")
            con.raw_sql("ALTER TABLE roster_default ALTER COLUMN eligible_a SET DEFAULT true")
            out["column_default"] = attempt(lambda: bind(swapped("roster", "roster_default")))
            con.raw_sql(
                "CREATE TABLE roster_collated (study_id VARCHAR COLLATE NOCASE, unit_id VARCHAR,"
                " entry_at TIMESTAMPTZ, eligible_a BOOLEAN, eligible_b BOOLEAN,"
                " eligibility_at_a TIMESTAMPTZ, eligibility_at_b TIMESTAMPTZ, gate_a BOOLEAN,"
                " gate_b BOOLEAN, gate_at_a TIMESTAMPTZ, gate_at_b TIMESTAMPTZ)"
            )
            out["collated_column"] = attempt(lambda: bind(swapped("roster", "roster_collated")))
            con.raw_sql(
                "CREATE TABLE outcomes_naive AS SELECT * REPLACE "
                "(finalized_at::TIMESTAMP AS finalized_at) FROM outcomes"
            )
            out["naive_timestamp_column"] = attempt(
                lambda: bind(swapped("outcomes", "outcomes_naive"))
            )
            con.raw_sql(
                "CREATE TABLE outcomes_decimal AS SELECT * REPLACE "
                "(value::DECIMAL(18, 6) AS value) FROM outcomes"
            )
            out["decimal_value_column"] = attempt(
                lambda: bind(swapped("outcomes", "outcomes_decimal"))
            )
            con.raw_sql("CREATE TABLE outcomes_short AS SELECT * EXCLUDE (value) FROM outcomes")
            out["missing_column"] = attempt(lambda: bind(swapped("outcomes", "outcomes_short")))
            con.raw_sql(f"ATTACH '{directory / 'other.duckdb'}' AS other")
            out["tables_from_two_catalogs"] = attempt(
                lambda: bind(
                    native | {"outcomes": con.table("outcomes", database=("other", "main"))}
                )
            )
            out["other_catalog_other_identity"] = attempt(
                lambda: (
                    bind(relations(con, "other")).feed("roster").source_id
                    != first.feed("roster").source_id
                )
            )
            out["edited_receipt_generation"] = attempt(
                lambda: capture_overlap_warehouse(
                    study, capture=first.model_copy(update={"generation_id": "edited"}), **native
                )
            )
            out["edited_receipt_source"] = attempt(
                lambda: capture_overlap_warehouse(
                    study, capture=with_feed(first, "roster", source_id="edited"), **native
                )
            )
            out["edited_receipt_version"] = attempt(
                lambda: capture_overlap_warehouse(
                    study, capture=with_feed(first, "roster", version="edited"), **native
                )
            )
            # A receipt bound before the rows changed no longer matches them.
            con.raw_sql(
                "INSERT INTO outcomes SELECT * REPLACE ('another' AS study_id) FROM outcomes"
            )
            con.raw_sql(
                "CREATE OR REPLACE TABLE roster AS SELECT * FROM roster ORDER BY unit_id DESC"
            )
            native = relations(con, "overlap")
            out["reordered_rows_and_other_study_keep_the_receipt"] = attempt(
                lambda: bind(native) == first
            )
            evidence = capture_overlap_warehouse(study, capture=first, **native)
            out["capture_under_first_receipt"] = stable_read(evidence)
            con.raw_sql("UPDATE outcomes SET value = value + 1 WHERE unit_id = 'account-11-0'")
            out["outcome_changed_after_binding"] = attempt(
                lambda: capture_overlap_warehouse(study, capture=first, **native)
            )
            out["rebinding_changes_only_the_outcome_version"] = attempt(
                lambda: [
                    (old.role, old.version == new.version, old.source_id == new.source_id)
                    for old, new in zip(first.feeds, bind(native).feeds, strict=True)
                ]
            )
        with opened(directory / "other.duckdb") as second, opened(path) as con:
            out["tables_from_two_connections"] = attempt(
                lambda: bind(
                    relations(con, "overlap") | {"outcomes": relations(second, "other")["outcomes"]}
                )
            )
        memory = ibis.duckdb.connect()
        try:
            for role, frame in frames.items():
                memory.create_table(role, frame)
            out["in_memory_database"] = attempt(
                lambda: bind(
                    {role: memory.table(role, database=("memory", "main")) for role in ROLES}
                )
            )
        finally:
            memory.disconnect()
        with opened(directory / "nested.duckdb", read_only=True) as con:
            out["read_only_other_schema"] = attempt(
                lambda: stable_receipt(bind(relations(con, "nested", "analytics")))
            )
        return out

    return in_directory(run)


@call(
    "state.pair_capture_to_saved_result",
    "Bind, capture, save, reload, analyze, save, reload, replay",
)
def _state_pair_capture_to_saved_result() -> Any:
    study = plan(metrics=THREE_METRICS)
    rows = unit_rows(study, standard(rate=RATES))

    def run(directory: Path) -> Any:
        path = directory / "overlap.duckdb"
        publish(path, tables(rows))
        steps: dict[str, Any] = {}
        with opened(path) as con:
            native = relations(con, "overlap")
            bound = bind_overlap_warehouse(study, capture=receipt(study), **native)
            steps["1_bound_receipt"] = stable_receipt(bound)
            evidence = capture_overlap_warehouse(study, capture=bound, **native)
            steps["2_evidence"] = stable_read(evidence)
            steps["2_carries_the_bound_receipt"] = evidence.capture == bound
            saved = evidence.to_json()
            steps["3_saved_text_names_its_digest"] = (
                json.loads(saved)["evidence_sha256"] == evidence.evidence_sha256
            )
            restored = OverlapEvidence.from_json(saved, expected_sha256=evidence.evidence_sha256)
            steps["4_restored_equal"] = restored == evidence
            result = analyze_overlap(restored)
            steps["5_result"] = read_result(result, "rows")["value"]
            steps["5_carries_the_evidence_digest"] = (
                result.evidence_sha256 == evidence.evidence_sha256
            )
            saved_result = result.to_json()
            replayed = OverlapResult.from_json(saved_result, expected_sha256=result.result_sha256)
            steps["6_replayed_equal"] = replayed == result
            # Past the end: the decision is reached; one more capture and analysis add nothing.
            steps["7_capture_again_equal"] = (
                capture_overlap_warehouse(study, capture=restored.capture, **native) == evidence
            )
            steps["8_analyze_again_equal"] = analyze_overlap(evidence) == result
            # Continuations that must be refused.
            steps["refused_reload_with_result_digest"] = attempt(
                lambda: OverlapEvidence.from_json(saved, expected_sha256=result.result_sha256)
            )
            steps["refused_result_read_as_evidence"] = attempt(
                lambda: OverlapEvidence.from_json(
                    saved_result, expected_sha256=result.result_sha256
                )
            )
            steps["refused_evidence_read_as_result"] = attempt(
                lambda: OverlapResult.from_json(saved, expected_sha256=evidence.evidence_sha256)
            )
            steps["refused_capture_under_unbound_receipt"] = attempt(
                lambda: capture_overlap_warehouse(study, capture=receipt(study), **native)
            )
            later = receipt(study, cutoff=CUTOFF + timedelta(days=1))
            steps["later_cutoff_same_generation_id"] = attempt(
                lambda: (lambda fresh: (fresh.generation_id == bound.generation_id, fresh.cutoff))(
                    bind_overlap_warehouse(study, capture=later, **native)
                )
            )
            con.raw_sql("DELETE FROM outcomes WHERE unit_id = 'account-11-0'")
            steps["refused_capture_after_rows_deleted"] = attempt(
                lambda: capture_overlap_warehouse(study, capture=restored.capture, **native)
            )
            steps["saved_evidence_still_analyzes"] = analyze_overlap(restored) == result
        return steps

    return in_directory(run)


# --------------------------------------------------------------------------------------
# The scan over many pairs: freeze the family, match archived pair evidence, analyze
# --------------------------------------------------------------------------------------

LOOK = CUTOFF
SCAN_METRICS = (ORDERS, CONVERTED)
SCAN_CLAIMS = (claim("orders", "interaction", "difference"),)


def identity(name: str, revision: str | None = None) -> ExperimentIdentity:
    return ExperimentIdentity(
        target=f"target-{name}",
        experiment_id=f"experiment-{name}",
        revision=f"rev-{name}" if revision is None else revision,
    )


def entry(name: str, **fields: Any) -> InventoryEntry:
    """The inventory entry of ``factor(name)`` under ``law``'s archive naming."""
    return InventoryEntry(
        **{
            "identity": identity(name, fields.pop("revision", None)),
            "archive_sha256": digest(f"archive {name}"),
            "unit_namespace": "accounts",
            "active_from": ENTRY,
            "active_until": END,
            "arms": ("off", "on"),
            "display_name": f"Experiment {name.upper()}",
            **fields,
        }
    )


def focal_study(**fields: Any) -> FocalStudy:
    return FocalStudy(
        **{
            "entry": entry("a"),
            "population_id": "both-eligible",
            "eligibility_rule_sha256": digest("accounts offered checkout and promotion"),
            "enrollment_rule_sha256": digest("all eligible accounts randomized"),
            "target": "jointly_eligible",
            **fields,
        }
    )


def roster(*entries: InventoryEntry, **fields: Any) -> dict[str, Any]:
    return {
        "universe_id": "storefront",
        "source_id": "experiment-registry",
        "version": "published-v1",
        "digest": digest("published roster v1"),
        "covered_from": ENTRY,
        "complete_through": END,
        "coverage": "complete",
        "entries": entries,
        **fields,
    }


def inventory(*entries: InventoryEntry, **fields: Any) -> InteractionInventory:
    return InteractionInventory(**roster(*entries, **{"frozen_at": REGISTERED, **fields}))


def observed(*entries: InventoryEntry, **fields: Any) -> ObservedInventory:
    return ObservedInventory(
        **roster(*entries, **{"version": "observed-v2", "cutoff": LOOK, **fields})
    )


def freeze(*entries: InventoryEntry, **fields: Any) -> Any:
    """``freeze_interaction_scan`` over ``entries``; ``fields`` replace arguments."""
    arguments = {
        "inventory": fields.pop("inventory", None) or inventory(*entries),
        "focal": focal_study(),
        "metrics": SCAN_METRICS,
        "entry_open": ENTRY,
        "start": START,
        "end": END,
        "cutoff": LOOK,
        "alpha": 0.05,
        **fields,
    }
    return freeze_interaction_scan(**arguments)


def pair_plan(other: str, *, focal_side: str = "A", **fields: Any) -> OverlapPlan:
    """The registered pair of focal ``a`` with ``other``, in either orientation."""
    names = ("a", other) if focal_side == "A" else (other, "a")
    return plan(
        **{
            "study_id": f"a-and-{other}",
            "a": factor(names[0]),
            "b": factor(names[1]),
            "law": law(archive_sha256=tuple(digest(f"archive {name}") for name in names)),
            "metrics": SCAN_METRICS,
            "claims": SCAN_CLAIMS,
            **fields,
        }
    )


def pair_evidence(
    other: str,
    *,
    means: Sequence[float] = (10.0, 14.0, 13.0, 12.0),
    rate: Sequence[float] = RATES,
    sizes: Sequence[int] = BALANCED,
    focal_side: str = "A",
    edit: Callable[[dict[str, list[dict[str, Any]]]], Any] | None = None,
    capture: Callable[[OverlapPlan], OverlapCapture] = receipt,
    **fields: Any,
) -> OverlapEvidence:
    study = pair_plan(other, focal_side=focal_side, **fields)
    values = cell_values(sizes, means, rate=rate)
    rows = unit_rows(study, values)
    if edit is not None:
        edit(rows)
    return capture_frames(study, rows, capture=capture(study))


def by_study(*items: OverlapEvidence) -> dict[str, OverlapEvidence]:
    return {item.plan.study_id: item for item in items}


def read_plan_family(scan_plan: Any) -> dict[str, Any]:
    return {
        "plan_id": scan_plan.plan_id,
        "family_id": scan_plan.family_id,
        "family_size": scan_plan.family_size,
        "adjustment_size": scan_plan.adjustment_size,
        "adjustment_family_id": scan_plan.adjustment_family_id,
        "combination_family_id": scan_plan.combination_family_id,
        "combination_family_size": scan_plan.combination_family_size,
        "roster_coverage": scan_plan.roster_coverage,
        "metrics": [item.name for item in scan_plan.metrics],
        "candidates": scan_plan.candidates,
        "family_members": [
            (member.pair.candidate.experiment_id, member.metric, member.contrast)
            for member in scan_plan.family_members
        ],
        "combinations": scan_plan.combinations,
    }


def read_capture(capture: Any) -> dict[str, Any]:
    return {
        "coverage": capture.coverage,
        "capture_id": capture.capture_id,
        "no_candidates": capture.no_candidates,
        "pairs": [
            {
                "candidate": item.candidate.key.candidate,
                "candidate_reasons": item.candidate.reasons,
                "kind": item.value.kind,
                "reasons": getattr(item.value, "reasons", None),
                "focal_side": getattr(item.value, "focal_side", None),
                "metric_issues": getattr(item.value, "metric_issues", None),
                "evidence_sha256": (
                    item.value.evidence.evidence_sha256 if hasattr(item.value, "evidence") else None
                ),
            }
            for item in capture.pairs
        ],
    }


def row_key(row: Any) -> str:
    key = row.key
    name = getattr(key.pair.candidate, "experiment_id", None) or key.pair.candidate.name
    return f"{name}|{key.metric}|{key.contrast}"


def read_rows(rows: Sequence[Any], *, digests: bool = True) -> dict[str, Any]:
    """Scan rows keyed by candidate, metric and contrast; the key object is in the plan."""
    return {
        row_key(row): {
            name: getattr(row, name)
            for name in type(row).model_fields
            if name != "key" and (digests or name != "evidence_sha256")
        }
        for row in rows
    }


def read_scan(scan: Any, *, view: str = "rows", digests: bool = True) -> dict[str, Any]:
    """An analyzed scan: all of it, or its rows, details and combinations without the plan.

    ``digests=False`` leaves out the identities that hash a warehouse receipt.
    """
    if view == "whole":
        return {"value": scan, "no_candidates": scan.no_candidates}
    out: dict[str, Any] = {
        "coverage": scan.coverage,
        "no_candidates": scan.no_candidates,
        "rows": read_rows(scan.rows, digests=digests),
        "relative_rows": read_rows(scan.relative_rows, digests=digests),
        "details": [
            {
                name: getattr(detail, name)
                for name in type(detail).model_fields
                if name != "candidate" and (digests or name != "evidence")
            }
            | {"candidate": detail.candidate.key.candidate}
            | ({} if digests or detail.evidence is None else {"study_id": detail.evidence.study_id})
            for detail in scan.details
        ],
        "combinations": [
            {
                "candidates": getattr(result.declaration, "candidates", None),
                "metric": result.metric.name,
                "family_size": result.family_size,
                "format": result.format,
                "rows": result.rows,
                "cells": result.cells,
            }
            for result in scan.combinations
        ],
    }
    if digests:
        out["capture_id"] = scan.capture_id
        out["combination_evidence_sha256"] = scan.combination_evidence_sha256
    return out


def scan(
    scan_plan: Any,
    evidence: Mapping[str, OverlapEvidence],
    *,
    observed_inventory: Any = "same",
    view: str = "rows",
) -> dict[str, Any]:
    """Capture supplied pair evidence at the look and analyze the frozen family."""
    if observed_inventory == "same":
        observed_inventory = observed(*scan_plan.inventory.entries)
    capture = capture_interaction_scan(
        scan_plan, observed_inventory=observed_inventory, evidence_by_study=evidence
    )
    return {
        "capture": read_capture(capture),
        "scan": read_scan(analyze_interaction_scan(capture), view=view),
    }


ABCD = ("a", "b", "c", "d")


def three_pairs() -> dict[str, OverlapEvidence]:
    """B changes the focal effect, C (focal on its B side) does not; D has no evidence."""
    return by_study(
        pair_evidence("b"),
        pair_evidence(
            "c", focal_side="B", means=(10.0, 11.0, 12.0, 13.0), rate=(0.25, 0.3, 0.45, 0.5)
        ),
    )


@call(
    "scan.three_candidates", "Freeze, capture and analyze: one interaction, one none, one missing"
)
def _scan_three_candidates() -> Any:
    scan_plan = freeze(*(entry(name) for name in ABCD))
    capture = capture_interaction_scan(
        scan_plan,
        observed_inventory=observed(*scan_plan.inventory.entries),
        evidence_by_study=three_pairs(),
    )
    return {
        "plan": scan_plan,
        "family": read_plan_family(scan_plan),
        "capture": read_capture(capture),
        "scan": read_scan(analyze_interaction_scan(capture), view="whole"),
        "rows": read_scan(analyze_interaction_scan(capture))["rows"],
    }


@call("scan.family_identity", "Plan and family ids ignore names and order; they follow the content")
def _scan_family_identity() -> Any:
    entries = tuple(entry(name) for name in ABCD)
    base = freeze(*entries)

    def same(other: Any) -> dict[str, Any]:
        return {
            "plan_id_equal": other.plan_id == base.plan_id,
            "family_id_equal": other.family_id == base.family_id,
            "family_size": other.family_size,
        }

    return cases(
        {
            "base": lambda: read_plan_family(base),
            "entries_reordered": lambda: same(freeze(*entries[::-1])),
            "display_names_changed": lambda: same(
                freeze(*(item.model_copy(update={"display_name": "Renamed"}) for item in entries))
            ),
            "metrics_reordered": lambda: same(freeze(*entries, metrics=SCAN_METRICS[::-1])),
            "one_metric": lambda: same(freeze(*entries, metrics=(ORDERS,))),
            "metric_direction_changed": lambda: same(
                freeze(*entries, metrics=(metric(better="lower"), CONVERTED))
            ),
            "candidate_removed": lambda: same(freeze(*entries[:3])),
            "alpha_changed": lambda: same(freeze(*entries, alpha=0.1)),
            "cutoff_changed": lambda: same(freeze(*entries, cutoff=LOOK + timedelta(days=1))),
            "inventory_version_changed": lambda: same(
                freeze(inventory=inventory(*entries, version="published-v2"))
            ),
            "focal_absent_from_inventory": lambda: same(freeze(*entries[1:])),
        }
    )


@call("scan.alpha", "Family level of the scan: typical values, ends of (0, 1) and outside")
def _scan_alpha() -> Any:
    entries = tuple(entry(name) for name in ("a", "b"))
    evidence = by_study(pair_evidence("b"))
    levels = {
        "0.05": 0.05,
        "0.01": 0.01,
        "0.5": 0.5,
        "smallest_positive": 5e-324,
        "below_one": nextafter(1.0, 0.0),
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.05,
        "nan": nan,
        "integer": 1,
        "none": None,
    }
    return each(
        tuple(levels),
        lambda name: scan(freeze(*entries, alpha=levels[name]), evidence)["scan"]["rows"],
    )


@call("scan.family_size_divides_the_level", "The same pair alone and among unmeasured candidates")
def _scan_family_size_divides_the_level() -> Any:
    evidence = by_study(pair_evidence("b"))

    def read(names: Sequence[str], metrics: Any = SCAN_METRICS) -> Any:
        scan_plan = freeze(*(entry(name) for name in names), metrics=metrics)
        out = scan(scan_plan, evidence)
        return {
            "family_size": scan_plan.family_size,
            "rows": {
                key: row
                for key, row in out["scan"]["rows"].items()
                if key.startswith("experiment-b")
            },
        }

    return {
        "alone_one_metric": read(("a", "b"), (ORDERS,)),
        "alone_two_metrics": read(("a", "b")),
        "among_four_candidates": read(("a", "b", "c", "d", "e")),
    }


@call(
    "scan.inventory_coverage", "Frozen and observed roster coverage decide whether intervals show"
)
def _scan_inventory_coverage() -> Any:
    entries = tuple(entry(name) for name in ("a", "b"))
    evidence = by_study(pair_evidence("b"))
    extra = entry("e")
    micro = timedelta(microseconds=1)

    def read(scan_plan: Any, observed_inventory: Any) -> Any:
        out = scan(scan_plan, evidence, observed_inventory=observed_inventory)
        return {
            "roster_coverage": scan_plan.roster_coverage,
            "coverage": out["capture"]["coverage"],
            "pairs": [(item["candidate"], item["kind"]) for item in out["capture"]["pairs"]],
            "rows": out["scan"]["rows"],
        }

    complete = freeze(*entries)
    table = {
        "complete": lambda: read(complete, observed(*entries)),
        "observed_not_supplied": lambda: read(complete, None),
        "observed_not_captured": lambda: read(
            complete, observed(coverage="not_captured", version=None, digest=None)
        ),
        "observed_partial": lambda: read(complete, observed(*entries, coverage="partial")),
        "observed_ends_early": lambda: read(
            complete, observed(*entries, complete_through=END - micro)
        ),
        "observed_starts_late": lambda: read(
            complete, observed(*entries, covered_from=ENTRY + micro)
        ),
        "observed_without_version": lambda: read(complete, observed(*entries, version=None)),
        "observed_without_digest": lambda: read(complete, observed(*entries, digest=None)),
        "observed_gained_a_candidate": lambda: read(complete, observed(*entries, extra)),
        "observed_lost_a_candidate": lambda: read(freeze(*entries, extra), observed(*entries)),
        "observed_archive_changed": lambda: read(
            complete,
            observed(entries[0], entries[1].model_copy(update={"archive_sha256": digest("x")})),
        ),
        "observed_renamed_only": lambda: read(
            complete,
            observed(entries[0], entries[1].model_copy(update={"display_name": "Renamed"})),
        ),
        "observed_excludes_candidate": lambda: read(
            complete,
            observed(entries[0], entries[1].model_copy(update={"reasons": ("same_layer",)})),
        ),
        "frozen_partial": lambda: read(
            freeze(inventory=inventory(*entries, coverage="partial")), observed(*entries)
        ),
        "frozen_after_entry": lambda: read(
            freeze(inventory=inventory(*entries, frozen_at=ENTRY)), observed(*entries)
        ),
        "frozen_without_freeze_time": lambda: read(
            freeze(inventory=inventory(*entries, frozen_at=None)), observed(*entries)
        ),
        "frozen_ends_early": lambda: read(
            freeze(inventory=inventory(*entries, complete_through=END - micro)), observed(*entries)
        ),
        "frozen_not_captured": lambda: read(
            freeze(inventory=inventory(coverage="not_captured")), observed(*entries)
        ),
    }
    return cases(table)


@call("scan.candidate_exclusions", "Concurrent experiments the scan lists but cannot compare")
def _scan_candidate_exclusions() -> Any:
    focal = entry("a")
    table = {
        "ends_before_window": entry("b", active_until=START),
        "starts_at_window_end": entry("b", active_from=END, active_until=END + timedelta(days=1)),
        "starts_after_entry": entry("b", active_from=ENTRY + timedelta(seconds=1)),
        "ends_inside_window": entry("b", active_until=END - timedelta(seconds=1)),
        "other_unit": entry("b", unit_namespace="devices"),
        "three_arms": entry("b", arms=("off", "on", "extra")),
        "one_arm": entry("b", arms=("on",)),
        "no_archive": entry("b", archive_sha256=None),
        "declared_reason": entry("b", reasons=("same_layer",)),
        "two_declared_reasons": entry("b", reasons=("same_layer", "manual_hold")),
        "several_at_once": entry(
            "b",
            unit_namespace="devices",
            arms=("on",),
            archive_sha256=None,
            reasons=("same_layer",),
        ),
    }

    def read(*entries: InventoryEntry) -> Any:
        scan_plan = freeze(*entries)
        out = scan(scan_plan, {})
        return {
            "candidates": [(item.key.candidate, item.reasons) for item in scan_plan.candidates],
            "pairs": [(item["candidate"], item["reasons"]) for item in out["capture"]["pairs"]],
            "rows": {
                key: (row["availability"], row["reasons"])
                for key, row in out["scan"]["rows"].items()
            },
            "with_pair_evidence": attempt(
                lambda: [
                    (item["candidate"], item["kind"], item["reasons"])
                    for item in scan(scan_plan, by_study(pair_evidence("b")))["capture"]["pairs"]
                ]
            ),
        }

    out = each(tuple(table), lambda name: read(focal, table[name]))
    out["candidate_switched_revision"] = attempt(
        lambda: read(
            focal,
            entry("b", active_until=START + timedelta(days=1)),
            entry("b", revision="rev-b2", active_from=START + timedelta(days=1)),
        )
    )
    out["focal_switched_revision"] = attempt(
        lambda: read(
            focal,
            entry("b"),
            entry("a", revision="rev-a0", active_until=ENTRY + timedelta(minutes=30)),
        )
    )
    out["focal_entry_has_reason"] = attempt(
        lambda: read(entry("a", reasons=("focal_hold",)), entry("b"))
    )
    out["pair_window_differs"] = attempt(
        lambda: scan(
            freeze(focal, entry("b")),
            by_study(pair_evidence("b", end=END - timedelta(microseconds=1))),
        )["capture"]["pairs"]
    )
    return out


def scan_pair(evidence: OverlapEvidence, **fields: Any) -> Any:
    """The rows of a two-experiment scan over one supplied pair, and the pair's status."""
    out = scan(freeze(entry("a"), entry("b"), **fields), by_study(evidence))["scan"]
    (detail,) = out["details"]
    return {
        "rows": out["rows"],
        "relative_rows": out["relative_rows"],
        "status": detail["status"],
        "detail_reasons": detail["reasons"],
        "focal_side": detail["focal_side"],
    }


@call(
    "scan.unavailable_numbers", "Each way a scan row or its relative row comes back without numbers"
)
def _scan_unavailable_numbers() -> Any:
    def pending(rows: dict[str, list[dict[str, Any]]]) -> None:
        rows["outcomes"][0]["finalized_at"] = None

    def missing(rows: dict[str, list[dict[str, Any]]]) -> None:
        rows["outcomes"][0]["value"] = None

    def conflict(rows: dict[str, list[dict[str, Any]]]) -> None:
        rows["deliveries"].append(delivery(pair_plan("b"), "account-00-0", "leak"))

    def flat(rows: dict[str, list[dict[str, Any]]]) -> None:
        for row in rows["outcomes"]:
            if row["unit_id"].startswith("account-11") and row["metric"] == "orders":
                row["value"] = 12.0

    table = {
        "complete": lambda: pair_evidence("b"),
        "pending_outcome": lambda: pair_evidence("b", edit=pending),
        "missing_outcome": lambda: pair_evidence("b", edit=missing),
        "outcome_feed_incomplete": lambda: pair_evidence(
            "b", capture=lambda s: with_feed(receipt(s), "outcomes", complete_through=None)
        ),
        "empty_cell": lambda: pair_evidence("b", sizes=(40, 40, 40, 0)),
        "singleton_cell": lambda: pair_evidence("b", sizes=(40, 40, 40, 1)),
        "zero_variance_cell": lambda: pair_evidence("b", edit=flat),
        "small_cell": lambda: pair_evidence("b", sizes=(40, 40, 40, 29)),
        "at_the_size_floor": lambda: pair_evidence("b", sizes=(40, 40, 40, 30)),
        "sparse_binary_events": lambda: pair_evidence("b", rate=(0.25, 0.5, 0.4, 0.2)),
        "no_target": lambda: pair_evidence("b", sizes=(0, 0, 0, 0)),
        "delivery_conflict": lambda: pair_evidence("b", edit=conflict),
        "zero_baseline": lambda: pair_evidence("b", means=(0.0, 4.0, 3.0, 2.0)),
        "negative_baseline": lambda: pair_evidence("b", means=(-10.0, 4.0, 3.0, 2.0)),
        "uncertain_baseline": lambda: pair_evidence("b", means=(0.03125, 4.0, 3.0, 2.0)),
        "zero_rate_baseline": lambda: pair_evidence("b", rate=(0.0, 0.5, 0.4, 0.55)),
        "largest_constant_cells": lambda: pair_evidence(
            "b",
            edit=lambda rows: [
                row.update(
                    value=1.7976931348623157e308
                    * (1 if row["unit_id"][8:10] in ("00", "11") else -1)
                )
                for row in rows["outcomes"]
                if row["metric"] == "orders"
            ],
        ),
        "constant_cells_lift_overflows": lambda: pair_evidence(
            "b",
            edit=lambda rows: [
                row.update(value={"00": 1e-200, "10": 1e150}[row["unit_id"][8:10]])
                for row in rows["outcomes"]
                if row["metric"] == "orders" and row["unit_id"][8:10] in ("00", "10")
            ],
        ),
        "huge_spread": lambda: pair_evidence(
            "b",
            edit=lambda rows: [
                row.update(value=row["value"] * 1e150)
                for row in rows["outcomes"]
                if row["metric"] == "orders"
            ],
        ),
    }
    out = each(tuple(table), lambda name: scan_pair(table[name]()))
    out["metric_missing_from_pair"] = attempt(
        lambda: scan_pair(pair_evidence("b"), metrics=(*SCAN_METRICS, metric("visits")))
    )
    out["metric_definition_differs"] = attempt(
        lambda: scan_pair(
            pair_evidence("b"),
            metrics=(metric(definition_sha256=digest("another recipe")), CONVERTED),
        )
    )
    out["metric_unit_differs"] = attempt(
        lambda: scan_pair(
            pair_evidence("b"), metrics=(metric(unit="orders per session"), CONVERTED)
        )
    )
    out["metric_kind_differs"] = attempt(
        lambda: scan_pair(
            pair_evidence("b"), metrics=(ORDERS, metric("converted", unit="proportion"))
        )
    )
    out["metric_role_and_direction_ignored"] = attempt(
        lambda: scan_pair(
            pair_evidence("b"),
            metrics=(metric(role="secondary", better="lower"), CONVERTED),
        )
    )
    out["format_1_pair_evidence"] = attempt(lambda: scan_pair(as_format_1(pair_evidence("b"))))
    out["lower_is_better_metric"] = attempt(
        lambda: scan_pair(
            pair_evidence("b", metrics=(metric(better="lower"), CONVERTED)),
            metrics=(metric(better="lower"), CONVERTED),
        )
    )
    return out


@call("scan.orientation_and_weights", "Focal on either side of the pair; unequal arm weights")
def _scan_orientation_and_weights() -> Any:
    means = (10.0, 14.0, 13.0, 12.0)
    swapped = (means[0], means[2], means[1], means[3])
    return {
        "focal_is_a": scan_pair(pair_evidence("b", means=means)),
        "focal_is_b_same_units": scan_pair(pair_evidence("b", focal_side="B", means=swapped)),
        "unequal_weights": scan_pair(
            pair_evidence("b", a=factor("a", 1, 3), b=factor("b", 3, 1), sizes=(90, 30, 30, 90))
        ),
    }


@call("scan.no_candidates", "A complete roster with only the focal experiment; an empty look")
def _scan_no_candidates() -> Any:
    alone = freeze(entry("a"))
    return cases(
        {
            "complete_and_empty": lambda: scan(alone, {}, view="whole"),
            "roster_only": lambda: scan(alone, {}, observed_inventory=None),
            "focal_absent_complete": lambda: scan(freeze(), {}, observed_inventory=observed()),
            "evidence_for_unlisted_candidate": lambda: scan(alone, by_study(pair_evidence("b"))),
        }
    )


@call("scan.freeze_refusals", "Scopes, rosters and metrics that cannot be frozen")
def _scan_freeze_refusals() -> Any:
    entries = (entry("a"), entry("b"))
    micro = timedelta(microseconds=1)
    return cases(
        {
            "entry_at_start": lambda: freeze(*entries, entry_open=START),
            "start_at_end": lambda: freeze(*entries, start=END),
            "cutoff_before_end": lambda: freeze(*entries, cutoff=END - micro),
            "cutoff_at_end_accepted": lambda: freeze(*entries, cutoff=END).plan_id,
            "focal_starts_after_entry": lambda: freeze(
                *entries, focal=focal_study(entry=entry("a", active_from=ENTRY + micro))
            ),
            "focal_ends_before_window_end": lambda: freeze(
                *entries, focal=focal_study(entry=entry("a", active_until=END - micro))
            ),
            "focal_without_archive": lambda: focal_study(entry=entry("a", archive_sha256=None)),
            "focal_three_arms": lambda: focal_study(entry=entry("a", arms=("off", "on", "extra"))),
            "focal_target_unknown": lambda: focal_study(target="everyone"),
            "focal_conflicts_with_inventory": lambda: freeze(
                entry("a", archive_sha256=digest("x")), entry("b")
            ),
            "no_metrics": lambda: freeze(*entries, metrics=()),
            "duplicate_metric": lambda: freeze(*entries, metrics=(ORDERS, ORDERS)),
            "metrics_not_ordered": lambda: freeze(*entries, metrics={ORDERS}),
            "duplicate_identity": lambda: inventory(entry("b"), entry("b")),
            "entries_without_coverage": lambda: inventory(entry("b"), coverage="not_captured"),
            "coverage_out_of_order": lambda: inventory(covered_from=END, complete_through=ENTRY),
            "coverage_unknown": lambda: inventory(coverage="everything"),
            "entry_window_reversed": lambda: entry("b", active_from=END, active_until=ENTRY),
            "entry_window_empty": lambda: entry("b", active_until=ENTRY),
            "entry_duplicate_arm": lambda: entry("b", arms=("on", "on")),
            "entry_naive_time": lambda: entry("b", active_from=ENTRY.replace(tzinfo=None)),
            "identity_empty": lambda: ExperimentIdentity(
                target="", experiment_id="x", revision="r"
            ),
            "observed_coverage_after_cutoff": lambda: observed(
                *entries, complete_through=LOOK + micro
            ),
            "inventory_is_a_mapping": lambda: freeze(inventory=roster(*entries)),
            "inventory_none": lambda: freeze_interaction_scan(
                inventory=None,
                focal=focal_study(),
                metrics=SCAN_METRICS,
                entry_open=ENTRY,
                start=START,
                end=END,
                cutoff=LOOK,
                alpha=0.05,
            ),
            "focal_is_an_entry": lambda: freeze(*entries, focal=entry("a")),
            "roster_sha256": lambda: {
                "digest": observed(*entries).roster_sha256,
                "ignores_display_names": observed(*entries).roster_sha256
                == observed(
                    *(item.model_copy(update={"display_name": "x"}) for item in entries)
                ).roster_sha256,
                "follows_version": observed(*entries).roster_sha256
                != observed(*entries, version="observed-v3").roster_sha256,
            },
        }
    )


@call("scan.capture_refusals", "Pair evidence that cannot be matched to the frozen family")
def _scan_capture_refusals() -> Any:
    entries = (entry("a"), entry("b"))
    scan_plan = freeze(*entries)
    good = pair_evidence("b")
    micro = timedelta(microseconds=1)

    def capture(evidence: Any, *, observed_inventory: Any = None, key: str | None = None) -> Any:
        mapping = (
            evidence if isinstance(evidence, Mapping) else {key or evidence.plan.study_id: evidence}
        )
        return read_capture(
            capture_interaction_scan(
                scan_plan, observed_inventory=observed_inventory, evidence_by_study=mapping
            )
        )["pairs"]

    def later(study: OverlapPlan) -> OverlapCapture:
        return receipt(study, cutoff=LOOK + micro)

    return cases(
        {
            "accepted": lambda: capture(good),
            "key_is_not_the_study_id": lambda: capture(good, key="renamed-file.json"),
            "evidence_is_a_mapping": lambda: capture({good.plan.study_id: good.model_dump()}),
            "evidence_is_json_text": lambda: capture({good.plan.study_id: good.to_json()}),
            "evidence_at_a_later_cutoff": lambda: capture(pair_evidence("b", capture=later)),
            "observed_at_a_later_cutoff": lambda: capture(
                good, observed_inventory=observed(*entries, cutoff=LOOK + micro)
            ),
            "observed_from_another_source": lambda: capture(
                good, observed_inventory=observed(*entries, source_id="another-registry")
            ),
            "observed_from_another_universe": lambda: capture(
                good, observed_inventory=observed(*entries, universe_id="another-universe")
            ),
            "focal_not_in_the_pair": lambda: capture(
                pair_evidence(
                    "b",
                    a=factor("z"),
                    law=law(archive_sha256=(digest("archive z"), digest("archive b"))),
                )
            ),
            "candidate_not_in_inventory": lambda: capture(pair_evidence("c")),
            "candidate_other_revision": lambda: capture(
                pair_evidence("b", b=factor("b", revision="rev-b2"))
            ),
            "same_pair_twice": lambda: capture(
                {
                    good.plan.study_id: good,
                    "second-study": pair_evidence("b", study_id="second-study"),
                }
            ),
            "archive_differs": lambda: capture(
                pair_evidence("b", law=law(archive_sha256=(digest("archive a"), digest("x"))))
            ),
            "focal_archive_differs": lambda: capture(
                pair_evidence("b", law=law(archive_sha256=(digest("x"), digest("archive b"))))
            ),
            "arm_labels_differ": lambda: capture(pair_evidence("b", b=factor("b", off="placebo"))),
            "unit_namespace_differs": lambda: capture(pair_evidence("b", unit_namespace="devices")),
            "population_differs": lambda: capture(pair_evidence("b", population_id="another")),
            "eligibility_rule_differs": lambda: capture(
                pair_evidence("b", eligibility_rule_sha256=digest("another"))
            ),
            "enrollment_rule_differs": lambda: capture(
                pair_evidence("b", enrollment_rule_sha256=digest("another"))
            ),
            "target_differs": lambda: capture(
                pair_evidence("b", target="jointly_eligible_and_enrolled")
            ),
            "window_differs_is_unavailable_not_refused": lambda: capture(
                pair_evidence("b", start=START + micro)
            ),
            "plan_is_none": lambda: capture_interaction_scan(
                None, observed_inventory=None, evidence_by_study={}
            ),
            "evidence_mapping_is_none": lambda: capture_interaction_scan(
                scan_plan, observed_inventory=None, evidence_by_study=None
            ),
            "analyze_a_plan": lambda: analyze_interaction_scan(scan_plan),
            "analyze_none": lambda: analyze_interaction_scan(None),
        }
    )


def combination(*names: str) -> InteractionCombination:
    return InteractionCombination(
        candidates=tuple(identity(name) for name in names),
        joint_assignment="independent_unit_bernoulli",
    )


def registration(scan_plan: Any, *combinations: InteractionCombination, **fields: Any) -> Any:
    return CombinationRegistration(
        **{
            "registered_at": REGISTERED,
            "scope": scan_plan.scope,
            "metrics": scan_plan.metrics,
            "combinations": combinations,
            **fields,
        }
    )


@call("scan.registered_combinations", "Three-to-five-experiment sets on the manual route")
def _scan_registered_combinations() -> Any:
    names = ("a", "b", "c", "d", "e")
    entries = tuple(entry(name) for name in names)
    base = freeze(*entries)
    sets = (combination("b", "c"), combination("c", "d", "b"), combination("b", "c", "d", "e"))
    registered = registration(base, *sets)

    def frozen(item: Any, *over: InventoryEntry) -> Any:
        return freeze(*(over or entries), combination_registration=item)

    def analyzed(observed_fields: Mapping[str, Any]) -> Any:
        scan_plan = frozen(registered)
        capture = capture_interaction_scan(
            scan_plan,
            observed_inventory=observed(*entries, **observed_fields),
            evidence_by_study=three_pairs(),
        )
        result = analyze_interaction_scan(capture)
        return read_scan(result)["combinations"]

    return cases(
        {
            "family": lambda: read_plan_family(frozen(registered)),
            "registration_id": lambda: {
                "id": registered.registration_id,
                "ignores_focal_display_name": registration(
                    freeze(*entries, focal=focal_study(entry=entry("a", display_name="Renamed"))),
                    *sets,
                ).registration_id
                == registered.registration_id,
                "follows_set_order": registration(base, *sets[::-1]).registration_id
                != registered.registration_id,
                "follows_candidate_order": registration(
                    base, combination("c", "b"), *sets[1:]
                ).registration_id
                != registered.registration_id,
            },
            "assignments_and_contrasts": lambda: [
                {"assignments": item.assignments, "contrasts": item.contrasts} for item in sets
            ],
            "analyzed_without_joint_cells": lambda: analyzed(
                {"combination_registration_sha256": registered.registration_id}
            ),
            "analyzed_registration_not_observed": lambda: analyzed({}),
            "one_candidate": lambda: combination("b"),
            "five_candidates": lambda: combination("b", "c", "d", "e", "f"),
            "duplicate_candidate": lambda: combination("b", "b"),
            "unknown_joint_assignment": lambda: InteractionCombination(
                candidates=(identity("b"), identity("c")), joint_assignment="cluster"
            ),
            "registered_at_entry": lambda: registration(base, *sets, registered_at=ENTRY),
            "no_combinations": lambda: registration(base),
            "no_metrics": lambda: registration(base, *sets, metrics=()),
            "scope_differs": lambda: frozen(registration(freeze(*entries, alpha=0.1), *sets)),
            "metrics_differ": lambda: frozen(registration(base, *sets, metrics=(ORDERS,))),
            "candidate_not_in_inventory": lambda: frozen(registration(base, combination("b", "z"))),
            "candidate_excluded": lambda: frozen(
                registration(base, combination("b", "c")),
                entry("a"),
                entry("b"),
                entry("c", unit_namespace="devices"),
            ),
            "same_set_twice_in_another_order": lambda: frozen(
                registration(base, combination("b", "c"), combination("c", "b"))
            ),
            "focal_among_candidates": lambda: frozen(registration(base, combination("a", "b"))),
            "two_experiments_on_one_target": lambda: (
                lambda twin: frozen(
                    registration(
                        freeze(*entries, twin),
                        InteractionCombination(
                            candidates=(identity("b"), twin.identity),
                            joint_assignment="independent_unit_bernoulli",
                        ),
                    ),
                    *entries,
                    twin,
                )
            )(
                entry(
                    "x",
                    identity=ExperimentIdentity(
                        target="target-b", experiment_id="experiment-x", revision="rev-x"
                    ),
                )
            ),
        }
    )


@call("state.scan_look_sequence", "Freeze, capture, save pairs, reload, analyze, then a later look")
def _state_scan_look_sequence() -> Any:
    entries = tuple(entry(name) for name in ABCD)
    steps: dict[str, Any] = {}
    scan_plan = freeze(*entries)
    steps["1_plan"] = {"plan_id": scan_plan.plan_id, "family_id": scan_plan.family_id}
    pairs = three_pairs()
    saved = {study: (item.to_json(), item.evidence_sha256) for study, item in pairs.items()}
    steps["2_saved_pair_digests"] = {study: pin for study, (_, pin) in saved.items()}
    restored = {
        study: OverlapEvidence.from_json(text, expected_sha256=pin)
        for study, (text, pin) in saved.items()
    }
    look = observed(*entries)
    capture = capture_interaction_scan(
        scan_plan, observed_inventory=look, evidence_by_study=restored
    )
    steps["3_capture"] = read_capture(capture)
    steps["3_same_as_from_live_evidence"] = capture == capture_interaction_scan(
        scan_plan, observed_inventory=look, evidence_by_study=pairs
    )
    result = analyze_interaction_scan(capture)
    steps["4_scan"] = read_scan(result)
    steps["4_carries_plan_and_capture"] = (
        result.plan.plan_id == scan_plan.plan_id and result.capture_id == capture.capture_id
    )
    # Past the end: the look is analyzed; analyzing it again changes nothing.
    steps["5_analyze_again_equal"] = analyze_interaction_scan(capture) == result
    # The archive gains the missing pair: the same family, a different capture.
    more = restored | by_study(pair_evidence("d", means=(10.0, 12.0, 11.0, 13.5)))
    fuller = capture_interaction_scan(scan_plan, observed_inventory=look, evidence_by_study=more)
    steps["6_with_restored_pair"] = {
        "same_family": fuller.plan.family_id == scan_plan.family_id,
        "capture_id_changed": fuller.capture_id != capture.capture_id,
        "rows": read_scan(analyze_interaction_scan(fuller))["rows"],
    }
    # A later cutoff is a new look: the frozen plan refuses its evidence and its roster.
    micro = timedelta(microseconds=1)
    steps["refused_later_evidence"] = attempt(
        lambda: capture_interaction_scan(
            scan_plan,
            observed_inventory=look,
            evidence_by_study=by_study(
                pair_evidence("b", capture=lambda s: receipt(s, cutoff=LOOK + micro))
            ),
        )
    )
    steps["refused_later_roster"] = attempt(
        lambda: capture_interaction_scan(
            scan_plan,
            observed_inventory=observed(*entries, cutoff=LOOK + micro),
            evidence_by_study=restored,
        )
    )
    steps["refused_edited_pair_file"] = attempt(
        lambda: OverlapEvidence.from_json(
            saved["a-and-b"][0].replace('"n_assigned":40', '"n_assigned":41', 1),
            expected_sha256=saved["a-and-b"][1],
        )
    )
    relook = freeze(*entries, cutoff=LOOK + micro)
    steps["new_look_is_a_new_family"] = {
        "plan_id_changed": relook.plan_id != scan_plan.plan_id,
        "family_id_changed": relook.family_id != scan_plan.family_id,
    }
    return steps


# --------------------------------------------------------------------------------------
# A manually archived scan bound to its sealed DuckDB publication, and its dashboard view
# (docs/api.md "Replay a manually archived scan"; the layout of examples/interaction_discovery.py)
# --------------------------------------------------------------------------------------

S_FOCAL = "search_layout"
S_SAVE = "save_rate"
S_SHARE = "share_rate"
S_UNIT = "account_id"
S_ENTRY = datetime(2026, 1, 1, tzinfo=UTC)
S_REGISTERED = S_ENTRY - timedelta(days=1)
S_START = S_ENTRY + timedelta(days=1)
S_END = S_START + timedelta(days=2)
S_CUTOFF = S_END + timedelta(hours=12)
S_SOURCE = "synthetic-assignment-archive"
S_GENERATION = "synthetic-search-2026-01-04"
S_ALLOCATION = {"off": 0.5, "on": 0.5}
S_FEEDS = (
    ("roster", S_ENTRY, S_START),
    ("decisions", S_ENTRY, S_START),
    ("deliveries", S_ENTRY, S_END),
    ("outcomes", S_START, S_END),
)
# (experiment, label, off weight, (assigned, saved) by cell 00, 10, 01, 11): realized counts.
S_CANDIDATES = (
    ("product_cards", "Product cards", 1, ((400, 124), (400, 136), (400, 120), (400, 112))),
    ("quick_filters", "Quick filters", 1, ((400, 124), (400, 128), (400, 120), (400, 124))),
    ("search_tips", "Search tips", 1_999, ((400, 124), (400, 136), (6, 2), (0, 0))),
)
S_JOINT_SIZES = {3: 120, 4: 80, 5: 40}


def search_definitions(
    path: Path,
    *,
    triggered: bool = False,
    extra: str = "",
    plan_extra: str = "",
    preferred_direction: str | None = None,
) -> None:
    trigger = "    trigger: opened_search\n" if triggered else ""
    direction = f", preferred_direction: {preferred_direction}" if preferred_direction else ""
    path.write_text(
        f"""dialect: duckdb
fact_sources:
  - name: event_log
    sql: SELECT * FROM analytics.event_log
    timestamp_column: event_at
    entities: [{S_UNIT}]
    facts:
      - {{name: assignment, column: null}}
      - {{name: search_opened, column: null}}
      - {{name: saved, column: null}}
      - {{name: shared, column: null}}
exposures:
  - {{name: assigned, fact: assignment}}
  - {{name: opened_search, fact: search_opened}}
metrics:
  - {{name: {S_SAVE}, type: conversion, entity: {S_UNIT}, fact: saved, window_days: 2{direction}}}
  - {{name: {S_SHARE}, type: conversion, entity: {S_UNIT}, fact: shared, window_days: 2}}
experiments:
  - name: {S_FOCAL}
    exposure: assigned
{trigger}    unit: {S_UNIT}
    start: {S_START.date()}
    end: {S_START.date()}
    observation_end: {(S_END - timedelta(days=1)).date()}
    control_group: 'off'
    allocation: {{'off': 0.5, 'on': 0.5}}
{extra}    plan:
      primary: {S_SAVE}
{plan_extra}""",
        encoding="utf-8",
    )


def search_regime(
    name: str, label: str, off_weight: int
) -> tuple[InventoryEntry, OverlapFactor, str]:
    """An archived binary experiment: its inventory entry, factor and archive text."""
    item = OverlapFactor(
        target=name,
        experiment=name,
        revision="v1",
        off="off",
        on="on",
        off_weight=off_weight,
        on_weight=1,
        arm_draw_id=f"{name}-arm-draw",
        layer=None,
    )
    archive = item.model_dump_json()
    listed = InventoryEntry(
        identity=ExperimentIdentity(target=name, experiment_id=name, revision=item.revision),
        archive_sha256=digest(archive),
        unit_namespace=S_UNIT,
        active_from=S_ENTRY,
        active_until=S_END,
        arms=(item.off, item.on),
        display_name=label,
    )
    return listed, item, archive


def search_roster(entries: Sequence[InventoryEntry]) -> dict[str, Any]:
    schedule = [
        item.model_dump(mode="json")
        for item in sorted(entries, key=lambda listed: listed.identity.sort_key)
    ]
    return {
        "universe_id": "search-changes",
        "source_id": S_SOURCE,
        "digest": digest(json.dumps(schedule, sort_keys=True)),
        "covered_from": S_ENTRY,
        "complete_through": S_END,
        "coverage": "complete",
        "entries": tuple(entries),
    }


SEARCH_SQL = """
    CREATE TEMP TABLE unit_ledger AS
    SELECT concat_ws(':', study_id, cell, slot) AS unit_id,
           (cell % 2)::VARCHAR || (cell // 2)::VARCHAR AS assignment,
           [study_id] AS candidates, slot, slot < saves AS saved
    FROM cell_counts, LATERAL range(assigned) AS units(slot)
    UNION ALL
    SELECT concat_ws(':', 'joint', length(assignment), assignment, slot),
           assignment, candidates, slot, slot < saves
    FROM combo_counts, LATERAL range(assigned) AS units(slot);

    CREATE TEMP TABLE pair_units AS
    SELECT unit_id, unnest(candidates) AS study_id, saved,
           starts_with(assignment, '1') AS focal_on,
           substr(assignment, generate_subscripts(candidates, 1) + 1, 1) = '1' AS other_on
    FROM unit_ledger;

    CREATE TABLE analytics.roster AS
    SELECT study_id, unit_id, entry_at, true AS eligible_a, true AS eligible_b,
           entry_at AS eligibility_at_a, entry_at AS eligibility_at_b,
           true AS gate_a, true AS gate_b,
           entry_at + INTERVAL '1 hour' AS gate_at_a,
           entry_at + INTERVAL '2 hours' AS gate_at_b
    FROM pair_units, fixed_look;

    CREATE TABLE analytics.decisions AS
    SELECT study_id, unit_id, factor->>'target' AS target, window_start AS decided_at,
           factor->>'revision' AS revision, sha256(archive_json) AS archive_sha256,
           factor->>'experiment' AS selected_experiment, 'assigned' AS status,
           CASE WHEN arm_on THEN 'on' ELSE 'off' END AS arm,
           (factor->>CASE WHEN arm_on THEN 'on_weight' ELSE 'off_weight' END)::BIGINT
               AS assigned_weight
    FROM pair_units, fixed_look, analytics.assignment_archive,
         LATERAL (SELECT archive_json::JSON AS factor),
         LATERAL (SELECT CASE WHEN experiment_id = focal THEN focal_on ELSE other_on END AS arm_on)
    WHERE experiment_id IN (focal, study_id);

    CREATE TABLE analytics.deliveries AS
    SELECT study_id, concat_ws(':', unit_id, target) AS event_id, unit_id, target,
           selected_experiment AS experiment, revision, arm AS delivered_arm,
           decided_at AS delivered_at
    FROM analytics.decisions;

    CREATE TABLE analytics.event_log AS
    SELECT unit_id AS account_id, window_start AS event_at, 'assignment' AS event,
           CASE WHEN starts_with(assignment, '1') THEN 'on' ELSE 'off' END AS group_id,
           focal AS experiment_id
    FROM unit_ledger, fixed_look
    UNION ALL
    SELECT unit_id, window_start + INTERVAL '1 hour', 'search_opened', NULL, focal
    FROM unit_ledger, fixed_look WHERE slot % 2 = 0
    UNION ALL
    SELECT unit_id, window_end - INTERVAL '1 hour', 'saved', NULL, focal
    FROM unit_ledger, fixed_look WHERE saved
    UNION ALL
    SELECT unit_id, window_end - INTERVAL '1 hour', 'shared', NULL, focal
    FROM unit_ledger, fixed_look WHERE slot % 5 = 0;

    CREATE TABLE analytics.outcomes AS
    SELECT study_id, unit_id, metric, definition_sha256, window_start, window_end,
           saved::DOUBLE AS value, cutoff AS finalized_at
    FROM pair_units CROSS JOIN fixed_look;
"""


def write_search_archive(
    path: Path,
    regimes: Sequence[tuple[InventoryEntry, OverlapFactor, str]],
    primary: OverlapMetric,
    scan_plan: Any,
    *,
    generation: str | None = S_GENERATION,
    after: str = "",
) -> None:
    """Publish the pair inputs, the focal event log and any joint feeds; then checkpoint."""
    writer = ibis.duckdb.connect(path)
    con = writer.con
    try:
        con.execute("CREATE SCHEMA analytics")
        con.execute(
            "CREATE TABLE analytics.assignment_archive "
            "(experiment_id VARCHAR, entry_json VARCHAR, archive_json VARCHAR)"
        )
        con.executemany(
            "INSERT INTO analytics.assignment_archive VALUES (?, ?, ?)",
            [
                (item.experiment, listed.model_dump_json(), archive)
                for listed, item, archive in regimes
            ],
        )
        con.execute(
            "CREATE TEMP TABLE cell_counts (study_id VARCHAR, cell BIGINT, assigned BIGINT, saves BIGINT)"
        )
        con.executemany(
            "INSERT INTO cell_counts VALUES (?, ?, ?, ?)",
            [
                (study, cell, n, saved)
                for study, _, _, cells in S_CANDIDATES
                for cell, (n, saved) in enumerate(cells)
            ],
        )
        con.execute(
            "CREATE TEMP TABLE fixed_look AS SELECT ? AS focal, ? AS metric, "
            "? AS definition_sha256, ? AS entry_at, ? AS window_start, ? AS window_end, ? AS cutoff",
            [S_FOCAL, primary.name, primary.definition_sha256, S_ENTRY, S_START, S_END, S_CUTOFF],
        )
        con.execute(
            "CREATE TEMP TABLE combo_counts "
            "(assignment VARCHAR, candidates VARCHAR[], assigned INTEGER, saves INTEGER)"
        )
        registered = scan_plan.combination_registration
        if registered is not None:
            con.execute(
                "CREATE TABLE main.increment_interaction_combination_registration"
                "(registration_sha256 VARCHAR, registered_at TIMESTAMPTZ)"
            )
            con.execute(
                "INSERT INTO main.increment_interaction_combination_registration VALUES (?, ?)",
                [registered.registration_id, registered.registered_at],
            )
            # The five-experiment cohort has no all-on units.
            for item in registered.combinations:
                n = len(item.candidates) + 1
                size = S_JOINT_SIZES[n]
                names = [candidate.experiment_id for candidate in item.candidates]
                rows = []
                for bits in product((0, 1), repeat=n):
                    if n == 5 and all(bits):
                        continue
                    a, b, c, d, e = (*bits, 0, 0)[:5]
                    percent = (
                        30 + 8 * a + 2 * b + c + 2 * d + e
                        + a * b * (2 - 22 * c) + a * b * c * d + a * b * c * d * e
                    )  # fmt: skip
                    rows.append(("".join(map(str, bits)), names, size, size * percent // 100))
                con.executemany("INSERT INTO combo_counts VALUES (?, ?, ?, ?)", rows)
        con.execute(SEARCH_SQL)
        if registered is not None:
            con.execute(
                "CREATE TEMP TABLE combo_metrics(metric VARCHAR, definition_sha256 VARCHAR)"
            )
            con.executemany(
                "INSERT INTO combo_metrics VALUES (?, ?)",
                [(item.name, item.definition_sha256) for item in scan_plan.metrics],
            )
            for size in S_JOINT_SIZES:
                con.execute(
                    f"CREATE TABLE analytics.combination_{size}_roster AS "
                    f"SELECT unit_id, assignment FROM unit_ledger WHERE length(assignment) = {size}"
                )
                con.execute(
                    f"CREATE TABLE analytics.combination_{size}_outcomes AS "
                    "SELECT unit_id, metric, combo_metrics.definition_sha256, "
                    "(CASE WHEN combo_metrics.metric = 'save_rate' THEN saved ELSE slot % 5 = 0 END)"
                    "::DOUBLE AS value, cutoff AS finalized_at "
                    "FROM unit_ledger CROSS JOIN combo_metrics CROSS JOIN (SELECT cutoff FROM fixed_look) "
                    f"WHERE length(assignment) = {size}"
                )
        if generation is not None:
            con.execute(
                "CREATE TABLE main.increment_interaction_generation AS "
                "SELECT 1 AS version, CAST(? AS VARCHAR) AS generation_id",
                [generation],
            )
        if after:
            con.execute(after)
        con.execute("CHECKPOINT")
    finally:
        writer.disconnect()


class SearchArchive:
    """One published archive opened read-only: plan, receipts, reader and manifest fields."""

    def __init__(self, directory: Path, **options: Any) -> None:
        self.directory = directory
        self.options = options
        self.definitions = directory / "search.yaml"
        self.database = directory / "search.duckdb"
        combinations = options.get("combinations", False)
        search_definitions(
            self.definitions,
            triggered=options.get("triggered", False),
            extra=options.get("definition_extra", ""),
            plan_extra=options.get("plan_extra", ""),
            preferred_direction=options.get("preferred_direction"),
        )
        self.metrics = tuple(
            OverlapMetric(
                name=item.name,
                unit="proportion",
                definition_sha256=interaction_metric_sha256(item),
                kind="binary_mean",
                role="primary" if item.name == S_SAVE else "secondary",
                better="higher",
            )
            for item in load_definitions(self.definitions).metrics
        )
        self.primary = next(item for item in self.metrics if item.name == S_SAVE)
        focal_regime = search_regime(S_FOCAL, "Search layout", 1)
        regimes = (
            focal_regime,
            *(search_regime(name, label, weight) for name, label, weight, _ in S_CANDIDATES),
        )
        if combinations:
            regimes += (
                search_regime("smart_suggestions", "Smart suggestions", 1),
                search_regime("account_prompts", "Account prompts", 1),
            )
        self.regimes = regimes
        self.focal = FocalStudy(
            entry=focal_regime[0],
            population_id="accounts-eligible-for-both-changes",
            eligibility_rule_sha256=digest("eligible accounts in each candidate's search cohort"),
            enrollment_rule_sha256=digest("record both gates before either decision"),
            target="jointly_eligible",
        )
        self.entries = tuple(listed for listed, _, _ in regimes)
        scan_plan = freeze_interaction_scan(
            inventory=InteractionInventory(
                version="schedule-v1", frozen_at=S_REGISTERED, **search_roster(self.entries)
            ),
            focal=self.focal,
            metrics=options.get("scan_metrics", self.metrics),
            entry_open=S_ENTRY,
            start=S_START,
            end=S_END,
            cutoff=S_CUTOFF,
            alpha=0.05,
        )
        self.registration = None
        if combinations:
            joint = (regimes[1][0], regimes[2][0], regimes[4][0], regimes[5][0])
            self.registration = CombinationRegistration(
                registered_at=S_REGISTERED,
                scope=scan_plan.scope,
                metrics=scan_plan.metrics,
                combinations=tuple(
                    InteractionCombination(
                        candidates=tuple(listed.identity for listed in joint[:width]),
                        joint_assignment="independent_unit_bernoulli",
                    )
                    for width in (2, 3, 4)
                ),
            )
            scan_plan = scan_plan.model_copy(update={"combination_registration": self.registration})
        self.plan = scan_plan
        self.pair_plans = tuple(
            OverlapPlan(
                study_id=item.experiment,
                unit_namespace=S_UNIT,
                population_id=self.focal.population_id,
                eligibility_rule_sha256=self.focal.eligibility_rule_sha256,
                enrollment_rule_sha256=self.focal.enrollment_rule_sha256,
                registered_at=S_REGISTERED,
                entry_open=S_ENTRY,
                start=S_START,
                end=S_END,
                target=self.focal.target,
                a=focal_regime[1],
                b=item,
                law=OverlapLaw(
                    scheme="independent_unit_bernoulli",
                    origin="external",
                    archive_sha256=(focal_regime[0].archive_sha256, digest(archive)),
                    gate_basis="preassigned_roster",
                    admission="both_guaranteed",
                    rule_source_id=S_SOURCE,
                    rule_version="v1",
                    serving_barrier_id="both-decisions-before-showing-search",
                ),
                metrics=(self.primary,),
                claims=(claim(self.primary.name, "interaction", "difference"),),
                alpha=0.05,
            )
            for _, item, archive in regimes[1:]
        )
        write_search_archive(
            self.database,
            regimes,
            self.primary,
            scan_plan,
            generation=options.get("generation", S_GENERATION),
            after=options.get("after_sql", ""),
        )
        self.observed = ObservedInventory(
            version="observed-v1",
            cutoff=S_CUTOFF,
            combination_registration_sha256=(
                self.registration.registration_id if self.registration else None
            ),
            **search_roster(self.entries),
        )

    def capture_pair(self, con: Any, study: OverlapPlan) -> OverlapEvidence:
        declared = OverlapCapture(
            generation_id="synthetic-v1",
            origin=study.law.origin,
            law_sha256=study.law_sha256,
            archive_sha256=study.law.archive_sha256,
            cutoff=S_CUTOFF,
            feeds=tuple(
                OverlapFeed(
                    role=role,
                    source_id=f"synthetic-{role}",
                    version="v1",
                    recipe_sha256=digest(f"{role}-from-synthetic-joint-units-v1"),
                    covered_from=first,
                    complete_through=last,
                )
                for role, first, last in S_FEEDS
            ),
        )
        native = {role: con.table(role, database=("search", "analytics")) for role in ROLES}
        return bound_capture(study, native, declared)

    @contextmanager
    def opened(
        self, *, read_only: bool = True, studies: Sequence[str] | None = None
    ) -> Iterator[Any]:
        """The read-only connection, the focal reader and the archive's pair receipts."""
        con = ibis.duckdb.connect(self.database, read_only=read_only)
        try:
            self.con = con
            self.receipts = {
                study.study_id: self.capture_pair(con, study)
                for study in self.pair_plans
                if studies is None or study.study_id in studies
            }
            self.experiment, self.reader = from_definitions(
                self.definitions,
                con,
                source_snapshot_evidence=SourceSnapshotEvidence(
                    observation_cutoff_ts=S_CUTOFF, complete_through_by_feed={"event_log": S_END}
                ),
            )
            try:
                yield self
            finally:
                self.reader.close()
        finally:
            con.disconnect()

    def fact(self, table: str) -> SourceFact:
        return interaction_duckdb_fact(self.con.table(table, database=("search", "analytics")))

    def manifest(self, **fields: Any) -> SourceGenerationManifest:
        """The archive owner's published manifest; ``fields`` replace its entries."""
        event_log = self.fact("event_log")
        with self.database.open("rb") as stream:
            dataset = file_digest(stream, "sha256").hexdigest()
        values: dict[str, Any] = {
            "source_id": S_SOURCE,
            "generation_id": self.options.get("generation", S_GENERATION) or S_GENERATION,
            "dataset_sha256": dataset,
            "cutoff": S_CUTOFF,
            "scan_plan_id": self.plan.plan_id,
            "definition_sha256": self.experiment.hash(),
            "focal_assignments": event_log,
            "focal_outcomes": tuple((item.name, event_log) for item in self.plan.metrics),
            "pair_feeds": tuple(
                StudyFeedFact(
                    study_id=study,
                    role=role,
                    fact=SourceFact(
                        coordinate=("search", "analytics", role),
                        content_sha256=item.capture.feed(role).version.removeprefix(
                            "duckdb-rows-v1:"
                        ),
                    ),
                )
                for study, item in self.receipts.items()
                for role in ROLES
            ),
            "observed_inventory_sha256": self.observed.roster_sha256,
            "combination_feeds": tuple(
                CombinationFeed(
                    candidates=item.candidates,
                    roster=self.fact(f"combination_{len(item.candidates) + 1}_roster"),
                    outcomes=self.fact(f"combination_{len(item.candidates) + 1}_outcomes"),
                )
                for item in self.plan.combinations
            ),
        }
        return SourceGenerationManifest(**(values | fields))

    def capture(self, **fields: Any) -> Any:
        arguments = {
            "observed_inventory": self.observed,
            "evidence_by_study": self.receipts,
            **fields,
        }
        return capture_interaction_scan(arguments.pop("plan", self.plan), **arguments)

    def bind(self, capture: Any = None, **manifest_fields: Any) -> Any:
        source = InteractionDuckDBSource(
            self.experiment, self.reader, self.manifest(**manifest_fields)
        )
        return bind_interaction_scan(self.capture() if capture is None else capture, source=source)


def fragment(markup: str) -> dict[str, Any]:
    """A rendered table: its visible text in order, and a digest of its markup.

    The stylesheet block is left out and the table's random element id is replaced first.
    """
    markup = re.sub(r"<style>.*?</style>", "", markup, flags=re.S)
    for token in sorted(set(re.findall(r'<div id="([a-z]{10})"', markup))):
        markup = markup.replace(token, "table-id")
    text = [unescape(piece).strip() for piece in re.split(r"<[^>]+>", markup)]
    return {
        "text": [piece for piece in text if piece],
        "markup_sha256": sha256(markup.encode("utf-8")).hexdigest(),
    }


def fragments(value: Any) -> Any:
    """Replace every rendered HTML string inside a page payload by its ``fragment``."""
    if isinstance(value, dict):
        return {key: fragments(item) for key, item in value.items()}
    if isinstance(value, list):
        return [fragments(item) for item in value]
    if isinstance(value, str) and re.search(r"<[a-z]+[ >]", value):
        return fragment(value)
    return value


def dashboard_interactions(experiment: Any, snapshot: Any) -> Any:
    """The interaction section of the exported dashboard page, by population."""
    page = dashboard_html(experiment, snapshot=snapshot)
    match = re.search(r'<script type="application/json" id="dashboard-data">(.*?)</script>', page)
    payload = json.loads(match.group(1))
    provenance = re.sub(
        r"(duckdb-history-v1:)[0-9a-f]{64}",
        r"\1<follows the database file>",
        str(payload.get("provenance")),
    )
    views = payload.get("populationViews") or {payload.get("population", "assigned"): payload}
    return {
        "interactions": {name: fragments(view.get("interactions")) for name, view in views.items()},
        "provenance": re.findall(r"<dt>(Interaction [a-z]+)</dt><dd>(.*?)</dd>", provenance),
    }


def generation_scheme(generation_id: str) -> str:
    """A published generation id as it is; one derived from the database file as its scheme."""
    scheme, _, rest = generation_id.partition(":")
    return (
        f"{scheme}:<follows the database file>" if scheme == "duckdb-history-v1" else generation_id
    )


def read_attachment(attachment: Any) -> dict[str, Any]:
    """A verified attachment without what differs between two publications of the same rows.

    Left out: the file digest of the DuckDB database and the automatic route's generation id
    derived from it, and the identities that hash a warehouse receipt (pair evidence digests
    and the capture id built from them).
    """
    receipt_ = attachment.value.focal_receipt
    scan_ = attachment.value.scan
    facts = attachment.facts
    unstable = ("capture_id", "pair_evidence_sha256", "dataset_sha256", "generation_id")
    return {
        "scan": read_scan(scan_, digests=False),
        "plan_id": scan_.plan.plan_id,
        "family_id": scan_.plan.family_id,
        "adjustment_size": scan_.plan.adjustment_size,
        "combination_family_size": scan_.plan.combination_family_size,
        "focal_receipt": {
            name: getattr(receipt_, name)
            for name in type(receipt_).model_fields
            if name not in unstable
        },
        "pair_evidence_count": len(receipt_.pair_evidence_sha256),
        "receipt_names_the_file": (receipt_.dataset_sha256, receipt_.generation_id)
        == (facts.dataset_sha256, facts.generation_id),
        "facts": {
            "generation_id": generation_scheme(facts.generation_id),
            "assignments": facts.assignments,
            "exposures": facts.exposures,
            "outcomes": facts.outcomes,
            "horizons": facts.horizons,
        },
        "proof_kind": attachment.proof.kind,
        "has_request": attachment.request is not None,
    }


def search_dashboard(archive: SearchArchive, attachment: Any, **config: Any) -> Any:
    snapshot = prepare_dashboard(
        archive.experiment,
        archive.reader,
        config=DashboardConfig(
            title="Search layout",
            source_label="Synthetic account history",
            expected_allocation=S_ALLOCATION,
            **config,
        ),
        interactions=attachment,
    )
    return dashboard_interactions(archive.experiment, snapshot)


def format_1_binding(archive: SearchArchive, attachment: Any) -> dict[str, Any]:
    """Bind the same archive with its pair receipts rewritten as format-1 documents."""
    legacy = archive.bind(
        archive.capture(
            evidence_by_study={study: as_format_1(item) for study, item in archive.receipts.items()}
        )
    )
    rows = read_attachment(legacy)["scan"]["rows"]
    return {
        "rows": rows,
        "rows_equal_format_2": rows == read_attachment(attachment)["scan"]["rows"],
        "cells_keep_the_rounded_offset": all(
            hasattr(cell, "mean_delta")
            for detail in legacy.value.scan.details
            for cell in detail.cells
        ),
    }


@call(
    "bind.registered_pairs", "Publish a sealed archive, bind the scan to it, attach to a dashboard"
)
def _bind_registered_pairs() -> Any:
    def run(directory: Path) -> Any:
        with SearchArchive(directory).opened() as archive:
            capture = archive.capture()
            attachment = archive.bind(capture)
            replayed = {
                study: OverlapEvidence.from_json(
                    item.to_json(), expected_sha256=item.evidence_sha256
                )
                for study, item in archive.receipts.items()
            }
            return {
                "family": read_plan_family(archive.plan),
                "capture_coverage": capture.coverage,
                "attachment": read_attachment(attachment),
                "standalone_scan_equal": analyze_interaction_scan(capture) == attachment.value.scan,
                "replayed_pairs_equal": archive.bind(
                    archive.capture(evidence_by_study=replayed)
                ).value
                == attachment.value,
                "format_1_receipts": attempt(lambda: format_1_binding(archive, attachment)),
                "dashboard": search_dashboard(archive, attachment),
                "dashboard_second_metric": search_dashboard(
                    archive, attachment, exploratory_metrics=(S_SHARE,)
                ),
            }

    return in_directory(run)


@call(
    "bind.registered_combinations",
    "Registered sets of three, four and five experiments from joint feeds",
)
def _bind_registered_combinations() -> Any:
    def run(directory: Path) -> Any:
        with SearchArchive(directory, combinations=True).opened() as archive:
            capture = archive.capture()
            attachment = archive.bind(capture)
            unregistered = archive.bind(
                archive.capture(
                    observed_inventory=archive.observed.model_copy(
                        update={"combination_registration_sha256": None}
                    )
                ),
                observed_inventory_sha256=archive.observed.model_copy(
                    update={"combination_registration_sha256": None}
                ).roster_sha256,
            )
            without_feeds = archive.bind(capture, combination_feeds=())
            return {
                "family": read_plan_family(archive.plan),
                "attachment": read_attachment(attachment),
                "standalone_has_no_joint_cells": read_scan(
                    analyze_interaction_scan(capture), digests=False
                )["combinations"],
                "registration_not_in_observed_roster": read_scan(
                    unregistered.value.scan, digests=False
                )["combinations"],
                "no_joint_feeds_published": read_scan(without_feeds.value.scan, digests=False)[
                    "combinations"
                ],
                "dashboard": search_dashboard(archive, attachment),
                "joint_feed_refusals": joint_feed_refusals(archive, capture),
            }

    return in_directory(run)


def joint_feed_refusals(archive: SearchArchive, capture: Any) -> Any:
    """Published joint feeds that do not match the registration or the pair evidence."""
    feeds = archive.manifest().combination_feeds
    first = feeds[0]

    def bound(scan_capture: Any = capture, **fields: Any) -> Any:
        return read_attachment(archive.bind(scan_capture, **fields))["scan"]["coverage"]

    def replaced(**fields: Any) -> tuple[Any, ...]:
        return (first.model_copy(update=fields), *feeds[1:])

    return cases(
        {
            "roster_is_another_table": lambda: bound(
                combination_feeds=replaced(roster=archive.fact("roster"))
            ),
            "roster_content_differs": lambda: bound(
                combination_feeds=replaced(
                    roster=first.roster.model_copy(update={"content_sha256": digest("x")})
                )
            ),
            "outcomes_content_differs": lambda: bound(
                combination_feeds=replaced(
                    outcomes=first.outcomes.model_copy(update={"content_sha256": digest("x")})
                )
            ),
            "feeds_swapped_between_sets": lambda: bound(
                combination_feeds=(
                    first.model_copy(
                        update={"roster": feeds[1].roster, "outcomes": feeds[1].outcomes}
                    ),
                    *feeds[1:],
                )
            ),
            "pair_evidence_missing_for_a_member": lambda: bound(
                archive.capture(
                    evidence_by_study={
                        study: item
                        for study, item in archive.receipts.items()
                        if study != "product_cards"
                    }
                )
            ),
            "same_feed_twice": lambda: archive.manifest(combination_feeds=(first, first)),
        }
    )


@call("bind.refusals", "Manifests, captures and sources the binding does not verify")
def _bind_refusals() -> Any:
    def run(directory: Path) -> Any:
        out: dict[str, Any] = {}
        first = directory / "first"
        first.mkdir()
        with SearchArchive(first).opened() as archive:
            good = archive.capture()
            event_log = archive.fact("event_log")
            roster_fact = archive.fact("roster")
            feeds = archive.manifest().pair_feeds

            def bound(capture: Any = good, **fields: Any) -> Any:
                return read_attachment(archive.bind(capture, **fields))["scan"]["coverage"]

            def frame_evidence() -> dict[str, OverlapEvidence]:
                study = archive.pair_plans[0]
                frames = {
                    role: archive.con.table(role, database=("search", "analytics")).to_pyarrow()
                    for role in ROLES
                }
                item = capture_overlap_frame(
                    study, capture=archive.receipts[study.study_id].capture, **frames
                )
                return archive.receipts | {study.study_id: item}

            table = {
                "accepted": lambda: bound(),
                "manifest_other_source": lambda: bound(source_id="another-archive"),
                "manifest_other_plan": lambda: bound(scan_plan_id=digest("another plan")),
                "manifest_other_definition": lambda: bound(definition_sha256=digest("another")),
                "manifest_other_cutoff": lambda: bound(cutoff=S_CUTOFF + timedelta(seconds=1)),
                "manifest_without_inventory_hash": lambda: bound(observed_inventory_sha256=None),
                "manifest_other_inventory_hash": lambda: bound(
                    observed_inventory_sha256=digest("another roster")
                ),
                "manifest_without_pair_feeds": lambda: bound(pair_feeds=()),
                "manifest_other_generation": lambda: bound(generation_id="another-generation"),
                "manifest_other_dataset": lambda: bound(dataset_sha256=digest("another file")),
                "manifest_other_assignment_table": lambda: bound(focal_assignments=roster_fact),
                "manifest_other_assignment_content": lambda: bound(
                    focal_assignments=event_log.model_copy(update={"content_sha256": digest("x")})
                ),
                "manifest_other_outcome_content": lambda: bound(
                    focal_outcomes=tuple(
                        (item.name, event_log.model_copy(update={"content_sha256": digest("x")}))
                        for item in archive.plan.metrics
                    )
                ),
                "manifest_missing_outcome_metric": lambda: bound(
                    focal_outcomes=((S_SAVE, event_log),)
                ),
                "manifest_separate_exposure_table": lambda: bound(focal_exposures=roster_fact),
                "manifest_same_exposure_table_accepted": lambda: bound(focal_exposures=event_log),
                "manifest_pair_feed_other_content": lambda: bound(
                    pair_feeds=tuple(
                        item.model_copy(
                            update={
                                "fact": item.fact.model_copy(update={"content_sha256": digest("x")})
                            }
                        )
                        if index == 0
                        else item
                        for index, item in enumerate(feeds)
                    )
                ),
                "manifest_pair_feed_other_table": lambda: bound(
                    pair_feeds=tuple(
                        item.model_copy(
                            update={
                                "fact": item.fact.model_copy(
                                    update={"coordinate": ("search", "analytics", "decisions")}
                                )
                            }
                        )
                        if index == 0
                        else item
                        for index, item in enumerate(feeds)
                    )
                ),
                "manifest_unregistered_joint_feed": lambda: bound(
                    combination_feeds=(
                        CombinationFeed(
                            candidates=tuple(item.identity for item in archive.entries[1:3]),
                            roster=roster_fact,
                            outcomes=event_log,
                        ),
                    )
                ),
                "manifest_duplicate_pair_feed": lambda: archive.manifest(
                    pair_feeds=(*feeds, feeds[0])
                ),
                "manifest_duplicate_outcome_metric": lambda: archive.manifest(
                    focal_outcomes=((S_SAVE, event_log), (S_SAVE, event_log))
                ),
                "capture_without_observed_roster": lambda: bound(
                    archive.capture(observed_inventory=None), observed_inventory_sha256=None
                ),
                "capture_without_pair_evidence": lambda: bound(
                    archive.capture(evidence_by_study={})
                ),
                "capture_with_frame_evidence": lambda: bound(
                    archive.capture(evidence_by_study=frame_evidence())
                ),
                "capture_is_a_plan": lambda: archive.bind(archive.plan),
                "source_is_a_reader": lambda: bind_interaction_scan(good, source=archive.reader),
                "source_reader_from_a_dataframe": lambda: (
                    lambda pair: bind_interaction_scan(
                        good,
                        source=InteractionDuckDBSource(
                            *pair, archive.manifest(definition_sha256=pair[0].hash())
                        ),
                    )
                )(
                    from_frame(
                        pl.DataFrame(
                            {
                                S_UNIT: [f"u{i}" for i in range(8)],
                                "arm": ["off", "on"] * 4,
                                S_SAVE: [0.0, 1.0] * 4,
                            }
                        ),
                        shape="summary",
                        unit=S_UNIT,
                        group="arm",
                        control="off",
                        metrics=[MetricSpec(name=S_SAVE, type="conversion")],
                        experiment_id=S_FOCAL,
                    )
                ),
                "fact_of_a_filtered_table": lambda: interaction_duckdb_fact(
                    archive.con.table("roster", database=("search", "analytics")).filter(
                        ibis.literal(True)
                    )
                ),
                "fact_of_a_dataframe": lambda: interaction_duckdb_fact(pa.table({"x": [1]})),
                "fact_repeats": lambda: archive.fact("event_log") == event_log,
            }
            out.update(cases(table))
            out["fact"] = event_log
            other_plan = freeze_interaction_scan(
                inventory=archive.plan.inventory,
                focal=archive.focal,
                metrics=archive.metrics,
                entry_open=S_ENTRY,
                start=S_START,
                end=S_END - timedelta(days=1),
                cutoff=S_CUTOFF,
                alpha=0.05,
            )
            out["scan_window_differs_from_definition"] = attempt(
                lambda: bound(
                    capture_interaction_scan(
                        other_plan, observed_inventory=archive.observed, evidence_by_study={}
                    ),
                    scan_plan_id=other_plan.plan_id,
                )
            )
            wrong_recipe = freeze_interaction_scan(
                inventory=archive.plan.inventory,
                focal=archive.focal,
                metrics=(
                    archive.primary.model_copy(
                        update={"definition_sha256": digest("another recipe")}
                    ),
                ),
                entry_open=S_ENTRY,
                start=S_START,
                end=S_END,
                cutoff=S_CUTOFF,
                alpha=0.05,
            )
            out["scan_metric_recipe_differs"] = attempt(
                lambda: bound(
                    capture_interaction_scan(
                        wrong_recipe, observed_inventory=archive.observed, evidence_by_study={}
                    ),
                    scan_plan_id=wrong_recipe.plan_id,
                )
            )
            mean_kind = freeze_interaction_scan(
                inventory=archive.plan.inventory,
                focal=archive.focal,
                metrics=(archive.primary.model_copy(update={"kind": "mean"}),),
                entry_open=S_ENTRY,
                start=S_START,
                end=S_END,
                cutoff=S_CUTOFF,
                alpha=0.05,
            )
            out["scan_metric_kind_differs"] = attempt(
                lambda: bound(
                    capture_interaction_scan(
                        mean_kind, observed_inventory=archive.observed, evidence_by_study={}
                    ),
                    scan_plan_id=mean_kind.plan_id,
                )
            )
            renamed = archive.focal.model_copy(
                update={
                    "entry": archive.focal.entry.model_copy(
                        update={
                            "identity": ExperimentIdentity(
                                target=S_FOCAL, experiment_id="another_experiment", revision="v1"
                            )
                        }
                    )
                }
            )
            other_focal = freeze_interaction_scan(
                inventory=InteractionInventory(
                    version="schedule-v1",
                    frozen_at=S_REGISTERED,
                    **search_roster(archive.entries[1:]),
                ),
                focal=renamed,
                metrics=archive.metrics,
                entry_open=S_ENTRY,
                start=S_START,
                end=S_END,
                cutoff=S_CUTOFF,
                alpha=0.05,
            )
            out["scan_focal_is_another_experiment"] = attempt(
                lambda: bound(
                    capture_interaction_scan(
                        other_focal, observed_inventory=None, evidence_by_study={}
                    ),
                    scan_plan_id=other_focal.plan_id,
                    observed_inventory_sha256=None,
                )
            )

        def empty_bind(name: str, *, read_only: bool = True, **options: Any) -> Any:
            folder = directory / name
            folder.mkdir()
            with SearchArchive(folder, **options).opened(read_only=read_only, studies=()) as other:
                return read_attachment(other.bind())["scan"]["coverage"]

        out["archive_without_generation_marker"] = attempt(
            lambda: empty_bind("unmarked", generation=None)
        )
        out["archive_opened_read_write"] = attempt(lambda: empty_bind("writable", read_only=False))
        out["archive_with_two_generation_rows"] = attempt(
            lambda: empty_bind(
                "two_rows",
                after_sql="INSERT INTO main.increment_interaction_generation VALUES (1, 'second')",
            )
        )
        out["archive_generation_version_2"] = attempt(
            lambda: empty_bind(
                "version_2",
                after_sql="UPDATE main.increment_interaction_generation SET version = 2",
            )
        )
        out["definition_with_sequential_plan"] = attempt(
            lambda: empty_bind(
                "sequential", plan_extra="      inference:\n        kind: asymptotic_mean\n"
            )
        )
        out["definition_adaptive_allocation"] = attempt(
            lambda: empty_bind("adaptive", definition_extra="    allocation_scheme: adaptive\n")
        )
        out["definition_metric_direction_differs"] = attempt(
            lambda: empty_bind("direction", preferred_direction="decrease")
        )
        out["definition_triggered_population"] = attempt(
            lambda: empty_bind("triggered", triggered=True)
        )
        return out

    return in_directory(run)


# --------------------------------------------------------------------------------------
# Automatic preparation from shared original history
# (docs/reference/overlap-warehouse.md "Prepare reports from shared history")
# --------------------------------------------------------------------------------------

H_NAMES = ("A", "B", "C", "D")
H_COVERED = datetime(2026, 1, 1, tzinfo=UTC)
H_ENTRY = datetime(2026, 1, 8, tzinfo=UTC)
H_START = datetime(2026, 1, 15, tzinfo=UTC)
H_CUTOFF = datetime(2026, 1, 23, tzinfo=UTC)
H_ROLES = ("eligibility", "decisions", "deliveries", "archives")
H_TS = "timestamp('UTC')"
H_SCHEMAS = {
    "eligibility": {
        "unit_id": "string",
        "experiment_id": "string",
        "revision": "string",
        "eligible": "boolean",
        "eligibility_at": H_TS,
        "entry_at": H_TS,
    },
    "decisions": {
        "event_id": "string",
        "unit_id": "string",
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "archive_sha256": "string",
        "status": "string",
        "selected_experiment": "string",
        "arm": "string",
        "assigned_weight": "int64",
        "decided_at": H_TS,
    },
    "deliveries": {
        "event_id": "string",
        "unit_id": "string",
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "delivered_arm": "string",
        "delivered_at": H_TS,
    },
    "archives": {
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "active_from": H_TS,
        "active_until": H_TS,
        "origin": "string",
        "archive_sha256": "string",
        "archive_payload": "binary",
    },
    "assignments": {
        "unit_id": "string",
        "experiment_id": "string",
        "group_id": "string",
        "ts": H_TS,
    },
    "events": {"account": "string", "ts": H_TS, "event": "string", "amount": "float64"},
}
H_ORIGINAL = json.dumps(
    {
        "protocol": 1,
        "revision": "r1",
        "experiments": [
            {
                "key": name,
                "enrollment_bps": 10000,
                "arms": [
                    {"key": "off", "weight_bps": 5000},
                    {"key": "on", "weight_bps": 5000},
                ],
            }
            for name in H_NAMES
        ],
        "layers": [],
        "holdouts": [],
    }
).encode()


def history_rows(n: int = 512) -> dict[str, list[dict[str, Any]]]:
    """The reference page's synthetic records: SDK decisions and logs, then outcomes."""
    evaluator = compile_allocation(json.loads(H_ORIGINAL))
    archive_hash = sha256(H_ORIGINAL).hexdigest()
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in H_SCHEMAS}
    for name in H_NAMES:
        rows["archives"].append(
            {
                "target": name,
                "experiment_id": name,
                "revision": "r1",
                "active_from": H_COVERED,
                "active_until": datetime(2026, 2, 1, tzinfo=UTC),
                "origin": "sdk_v1",
                "archive_sha256": archive_hash,
                "archive_payload": H_ORIGINAL,
            }
        )
    for i in range(n):
        unit = f"account:{i}"
        arms = {}
        for position, name in enumerate(H_NAMES):
            rows["eligibility"].append(
                {
                    "unit_id": unit,
                    "experiment_id": name,
                    "revision": "r1",
                    "eligible": True,
                    "entry_at": H_ENTRY,
                    "eligibility_at": H_ENTRY + timedelta(seconds=position + 1),
                }
            )
            decision = evaluator.decide(name, unit)
            arms[name] = decision["arm"]
            rows["decisions"].append(
                {
                    "event_id": f"{unit}:{name}",
                    "unit_id": unit,
                    "target": name,
                    "experiment_id": name,
                    "revision": decision["revision"],
                    "archive_sha256": archive_hash,
                    "status": decision["status"],
                    "selected_experiment": decision["experiment"],
                    "arm": decision["arm"],
                    "assigned_weight": decision["arm_bps"],
                    "decided_at": H_ENTRY + timedelta(seconds=20 + position),
                }
            )
            rows["assignments"].append(
                {
                    "unit_id": unit,
                    "experiment_id": name,
                    "group_id": decision["arm"],
                    "ts": H_START + timedelta(hours=9),
                }
            )
            rows["deliveries"].append(
                {
                    "event_id": f"delivery:{unit}:{name}",
                    "unit_id": unit,
                    "target": name,
                    "experiment_id": name,
                    "revision": "r1",
                    "delivered_arm": decision["arm"],
                    "delivered_at": H_START + timedelta(hours=9, minutes=1),
                }
            )
        a, b = arms["A"] == "on", arms["B"] == "on"
        rows["events"].append(
            {
                "account": unit,
                "ts": H_START + timedelta(hours=10),
                "event": "spend",
                "amount": float(10 + i % 5 + 4 * a + 3 * b - 5 * a * b),
            }
        )
        if i % 3 == 0:
            rows["events"].append(
                {
                    "account": unit,
                    "ts": H_START + timedelta(hours=11),
                    "event": "purchase",
                    "amount": None,
                }
            )
    return rows


def history_definitions() -> dict[str, Any]:
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM main.events",
                "timestamp_column": "ts",
                "entities": ["account"],
                "facts": [
                    {"name": "spend", "column": "amount", "missing": "skip"},
                    {"name": "purchase"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "sql": "SELECT * FROM main.assignments"}],
        "metrics": [
            {
                "name": "spend",
                "type": "mean",
                "entity": "account",
                "fact": "spend",
                "aggregation": "sum",
                "window_days": 2,
                "preferred_direction": "increase",
            },
            {
                "name": "purchase",
                "type": "conversion",
                "entity": "account",
                "fact": "purchase",
                "window_days": 2,
                "preferred_direction": "increase",
            },
        ],
        "experiments": [
            {
                "name": name,
                "exposure": "assignment",
                "unit": "account",
                "start": "2026-01-15",
                "end": "2026-01-21",
                "control_group": "off",
                "allocation": {"off": 0.5, "on": 0.5},
                "plan": {
                    "alpha": 0.025 if name == "B" else 0.05,
                    "primary": "spend",
                    "secondaries": ["purchase"],
                },
            }
            for name in H_NAMES
        ],
    }


class SharedHistory:
    """One sealed database of original records, its definitions and its history mapping."""

    def __init__(
        self,
        directory: Path,
        *,
        rows: Callable[[dict[str, list[dict[str, Any]]]], Any] | None = None,
        definitions: Callable[[dict[str, Any]], Any] | None = None,
        n: int = 512,
        schemas: Mapping[str, Mapping[str, str]] | None = None,
        after_sql: str = "",
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.database = directory / "shared_history.duckdb"
        self.definitions = directory / "experiments.yaml"
        declared = history_definitions()
        if definitions is not None:
            definitions(declared)
        self.definitions.write_text(json.dumps(declared))
        records = history_rows(n)
        if rows is not None:
            rows(records)
        writer = ibis.duckdb.connect(self.database)
        for name, schema in (H_SCHEMAS | dict(schemas or {})).items():
            writer.create_table(name, ibis.memtable(records[name], schema=schema))
        if after_sql:
            writer.raw_sql(after_sql)
        writer.raw_sql("CHECKPOINT")
        writer.disconnect()
        self.history = InteractionHistory(
            "shared-assignments",
            "account",
            **{
                role: InteractionTable((self.database.stem, "main", role), H_COVERED)
                for role in H_ROLES
            },
        )

    def watermarks(self, cutoff: datetime = H_CUTOFF) -> dict[str, Any]:
        marks: dict[str, Any] = {
            f"interaction:{self.history.source_id}:{role}": cutoff for role in H_ROLES
        }
        marks["events"] = cutoff
        return marks

    @contextmanager
    def reader(
        self,
        focal: str,
        *,
        snapshot_cutoff: datetime = H_CUTOFF,
        watermarks: Mapping[str, Any] | None = None,
        read_only: bool = True,
        snapshot: bool = True,
    ) -> Iterator[tuple[Any, Any]]:
        connection = ibis.duckdb.connect(self.database, read_only=read_only)
        try:
            options: dict[str, Any] = {}
            if snapshot:
                options["source_snapshot_evidence"] = SourceSnapshotEvidence(
                    snapshot_cutoff,
                    self.watermarks(snapshot_cutoff) if watermarks is None else dict(watermarks),
                )
            experiment, reader = from_definitions(
                self.definitions, connection, experiment_name=focal, store="none", **options
            )
            with reader:
                yield experiment, reader
        finally:
            connection.disconnect()

    def prepare(
        self,
        focal: str = "A",
        combinations: Any = (),
        *,
        cutoff: datetime = H_CUTOFF,
        history: Any = None,
        **reader_options: Any,
    ) -> Any:
        with self.reader(focal, **reader_options) as (experiment, reader):
            return prepare_interactions(
                experiment,
                reader,
                history=self.history if history is None else history,
                cutoff=cutoff,
                combinations=combinations,
            )


def others_after(focal: str) -> tuple[tuple[str, ...], ...]:
    return ((focal, *(name for name in H_NAMES if name != focal)),)


@call("guide.interaction_reports", "Reference page: four focal reports from one shared history")
def _guide_interaction_reports() -> Any:
    def run(directory: Path) -> Any:
        shared = SharedHistory(directory)
        out: dict[str, Any] = {}
        source_snapshot = SourceSnapshotEvidence(H_CUTOFF, shared.watermarks())
        connection = ibis.duckdb.connect(shared.database, read_only=True)
        try:
            for focal in H_NAMES:
                experiment, reader = from_definitions(
                    shared.definitions,
                    connection,
                    experiment_name=focal,
                    store="none",
                    source_snapshot_evidence=source_snapshot,
                )
                with reader:
                    attachment = prepare_interactions(
                        experiment,
                        reader,
                        history=shared.history,
                        cutoff=H_CUTOFF,
                        combinations=others_after(focal),
                    )
                    snapshot = prepare_dashboard(
                        experiment,
                        reader,
                        interactions=attachment,
                        config=DashboardConfig(expected_allocation={"off": 1, "on": 1}),
                    )
                out[focal] = {"attachment": read_attachment(attachment)}
                if focal == "A":
                    out[focal]["family"] = read_plan_family(attachment.value.scan.plan)
                    out[focal]["dashboard"] = dashboard_interactions(experiment, snapshot)
        finally:
            connection.disconnect()
        return out

    return in_directory(run)


@call(
    "history.combinations_option", "No requested set, one set of three, and sets of three and four"
)
def _history_combinations_option() -> Any:
    def run(directory: Path) -> Any:
        shared = SharedHistory(directory)
        table = {
            "none": (),
            "three_and_four": (("A", "C", "B"), ("A", "B", "D"), ("A", "D", "C", "B")),
        }
        return each(
            tuple(table),
            lambda name: (
                lambda item: (
                    read_attachment(item) | {"family": read_plan_family(item.value.scan.plan)}
                )
            )(shared.prepare("A", table[name])),
        )

    return in_directory(run)


@call("history.request_refusals", "Requests, mappings and coverage the automatic route refuses")
def _history_request_refusals() -> Any:
    def run(directory: Path) -> Any:
        shared = SharedHistory(directory, n=64)
        history = shared.history
        catalog = shared.database.stem
        naive = H_CUTOFF.replace(tzinfo=None)

        def table(role: str = "eligibility", **fields: Any) -> InteractionTable:
            arguments = {"table": (catalog, "main", role), "covered_from": H_COVERED, **fields}
            return InteractionTable(**arguments)

        def mapping(**fields: Any) -> InteractionHistory:
            arguments = {
                "source_id": "shared-assignments",
                "unit_namespace": "account",
                **{role: table(role) for role in H_ROLES},
                **fields,
            }
            return InteractionHistory(**arguments)

        def refused(**options: Any) -> Any:
            return read_attachment(shared.prepare(**options))["scan"]["coverage"]

        def ratio_only(declared: dict[str, Any]) -> None:
            declared["metrics"] = [
                {
                    "name": "spend_per_purchase",
                    "type": "ratio",
                    "entity": "account",
                    "numerator": {"fact": "spend", "aggregation": "sum", "window_days": 2},
                    "denominator": {"fact": "purchase", "aggregation": "count", "window_days": 2},
                }
            ]
            for experiment in declared["experiments"]:
                experiment["plan"] = {"primary": "spend_per_purchase"}

        def reuse_event_id(rows: dict[str, list[dict[str, Any]]]) -> None:
            rows["deliveries"][1]["event_id"] = rows["deliveries"][0]["event_id"]

        def blank_arm(rows: dict[str, list[dict[str, Any]]]) -> None:
            rows["deliveries"][0]["delivered_arm"] = ""

        return cases(
            {
                "two_experiments": lambda: refused(combinations=(("A", "B"),)),
                "six_experiments": lambda: refused(combinations=(("A", "B", "C", "D", "E", "F"),)),
                "focal_not_first": lambda: refused(combinations=(("B", "A", "C"),)),
                "repeated_experiment": lambda: refused(combinations=(("A", "B", "B"),)),
                "same_set_twice": lambda: refused(combinations=(("A", "B", "C"), ("A", "C", "B"))),
                "unknown_experiment": lambda: refused(combinations=(("A", "B", "Z"),)),
                "set_is_text": lambda: refused(combinations=("ABC",)),
                "combinations_is_text": lambda: refused(combinations="ABC"),
                "name_not_text": lambda: refused(combinations=(("A", "B", 3),)),
                "naive_cutoff": lambda: refused(cutoff=naive),
                "cutoff_differs_from_snapshot": lambda: refused(
                    cutoff=H_CUTOFF + timedelta(days=1)
                ),
                "history_is_a_mapping": lambda: refused(history={"source_id": "x"}),
                "other_unit_namespace": lambda: refused(history=mapping(unit_namespace="device")),
                "no_snapshot_evidence": lambda: refused(snapshot=False),
                "read_write_connection": lambda: refused(read_only=False),
                "table_in_another_catalog": lambda: refused(
                    history=mapping(
                        decisions=table("decisions", table=("elsewhere", "main", "decisions"))
                    )
                ),
                "table_missing": lambda: refused(
                    history=mapping(decisions=table("decisions", table=(catalog, "main", "absent")))
                ),
                "role_renamed_to_missing_column": lambda: refused(
                    history=mapping(decisions=table("decisions", roles={"unit_id": "account_key"}))
                ),
                "mapping_identity": lambda: {
                    "mapping_sha256": history.mapping_sha256,
                    "follows_coverage": mapping(
                        archives=table("archives", covered_from=H_ENTRY)
                    ).mapping_sha256
                    != history.mapping_sha256,
                    "default_roles_equal_explicit": mapping(
                        decisions=table("decisions", roles={"unit_id": "unit_id"})
                    ).mapping_sha256
                    == history.mapping_sha256,
                },
                "table_two_parts": lambda: InteractionTable(("main", "decisions"), H_COVERED),
                "table_blank_part": lambda: InteractionTable(
                    (catalog, " ", "decisions"), H_COVERED
                ),
                "table_naive_coverage": lambda: InteractionTable(
                    (catalog, "main", "decisions"), H_COVERED.replace(tzinfo=None)
                ),
                "table_roles_not_mapping": lambda: table(roles=["unit_id"]),
                "table_unknown_role": lambda: table(roles={"account": "account_key"}),
                "table_blank_column": lambda: table(roles={"unit_id": " "}),
                "table_duplicate_column": lambda: table(
                    roles={"unit_id": "k", "experiment_id": "k"}
                ),
                "history_blank_source": lambda: mapping(source_id=" "),
                "history_empty_unit": lambda: mapping(unit_namespace=""),
                "history_table_is_a_tuple": lambda: mapping(
                    decisions=(catalog, "main", "decisions")
                ),
                "history_role_of_another_table": lambda: mapping(
                    eligibility=table(roles={"decided_at": "when"})
                ),
                "no_supported_metric": lambda: read_attachment(
                    SharedHistory(directory / "ratio_only", n=64, definitions=ratio_only).prepare()
                )["scan"]["coverage"],
                "history_column_of_another_type": lambda: read_attachment(
                    SharedHistory(
                        directory / "retyped",
                        n=64,
                        after_sql="ALTER TABLE decisions ALTER assigned_weight TYPE VARCHAR",
                    ).prepare()
                )["scan"]["coverage"],
                "history_event_id_reused": lambda: read_attachment(
                    SharedHistory(directory / "reused", n=64, rows=reuse_event_id).prepare()
                )["scan"]["coverage"],
                "history_empty_text": lambda: read_attachment(
                    SharedHistory(directory / "blank", n=64, rows=blank_arm).prepare()
                )["scan"]["coverage"],
                "history_rename_collides": lambda: mapping(
                    eligibility=table(roles={"unit_id": "experiment_id"})
                ),
            }
        )

    return in_directory(run)


@call(
    "history.source_refusals", "Readers from other entry points have no original-history operation"
)
def _history_source_refusals() -> Any:
    spec = MetricSpec(name="spend")
    summary = pl.DataFrame(
        {
            "account": [f"u{i}" for i in range(40)],
            "arm": ["off", "on"] * 20,
            "spend": [float(10 + i % 7) for i in range(40)],
        }
    )
    panel = summary.with_columns(day=pl.lit(datetime(2026, 1, 15).date()))
    switchback = pl.DataFrame(
        [
            {
                "unit": f"s{u}",
                "cycle": c,
                "period": p,
                "step": 0,
                "arm": arm,
                "spend": 10.0 + u + c + p,
            }
            for u in range(4)
            for c in range(6)
            for p, arm in enumerate(("off", "on") if (u + c) % 2 else ("on", "off"))
        ]
    )

    def refused(pair: tuple[Any, Any], history: InteractionHistory) -> Any:
        experiment, reader = pair
        try:
            return prepare_interactions(experiment, reader, history=history, cutoff=H_CUTOFF)
        finally:
            reader.close()

    def run(directory: Path) -> Any:
        shared = SharedHistory(directory, n=64)
        history = shared.history

        def moments() -> tuple[Any, Any]:
            path = directory / "moments.parquet"
            workflows.export_moments(
                *from_frame(
                    summary,
                    shape="summary",
                    unit="account",
                    group="arm",
                    control="off",
                    metrics=[spec],
                ),
                path,
            )
            return from_moments(pl.read_parquet(path).to_dicts(), metrics=[spec], control="off")

        def artifact() -> tuple[Any, Any]:
            connection = ibis.duckdb.connect(directory / "artifact.duckdb")
            for name in ("assignments", "events"):
                connection.create_table(
                    name, ibis.memtable(history_rows(64)[name], schema=H_SCHEMAS[name])
                )
            native = from_definitions(
                shared.definitions, connection, experiment_name="A", store="none"
            )
            store = WarehouseArtifactStore(connection, schema_name="artifacts")
            ref = publish_unit_day_artifact(*native, store)
            context = artifact_context(*native)
            native[1].close()
            return from_unit_day_artifact(store, ref, expected_context=context)

        def in_memory() -> tuple[Any, Any]:
            connection = ibis.duckdb.connect()
            for name in ("assignments", "events"):
                connection.create_table(
                    name, ibis.memtable(history_rows(64)[name], schema=H_SCHEMAS[name])
                )
            return from_definitions(
                shared.definitions,
                connection,
                experiment_name="A",
                store="none",
                source_snapshot_evidence=SourceSnapshotEvidence(H_CUTOFF, shared.watermarks()),
            )

        table = {
            "unit_summary_frame": lambda: from_frame(
                summary, shape="summary", unit="account", group="arm", control="off", metrics=[spec]
            ),
            "unit_panel_frame": lambda: from_frame(
                panel,
                shape="panel",
                unit="account",
                group="arm",
                date="day",
                control="off",
                metrics=[spec],
            ),
            "switchback_frame": lambda: from_switchback_frame(
                switchback,
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="arm",
                metrics=[spec],
                identification=Randomized(control_group="off", allocation={"off": 0.5, "on": 0.5}),
                assignment=SwitchbackAssignment(
                    sequence=IndependentBernoulliOrder(probability_ct=0.5),
                    window=SwitchbackWindow(
                        washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
                    ),
                ),
                plan=AnalysisPlan(primary=["spend"]),
            ),
            "moments": moments,
            "unit_day_artifact": artifact,
            "definitions_in_memory_database": in_memory,
        }
        return each(tuple(table), lambda name: refused(table[name](), history))

    return in_directory(run)


@call(
    "history.incomplete_records", "Unknown coverage, ineligible units, a delivery conflict, a ratio"
)
def _history_incomplete_records() -> Any:
    def partial_population(rows: dict[str, list[dict[str, Any]]]) -> None:
        """Every tenth account is ineligible for B; one B delivery disagrees with assignment."""
        dropped = {f"account:{i}" for i in range(0, 512, 10)}
        for row in rows["eligibility"]:
            if row["experiment_id"] == "B" and row["unit_id"] in dropped:
                row["eligible"] = False
        for name in ("decisions", "deliveries", "assignments"):
            rows[name] = [
                row
                for row in rows[name]
                if not (row["experiment_id"] == "B" and row["unit_id"] in dropped)
            ]
        event = next(
            row
            for row in rows["deliveries"]
            if row["experiment_id"] == "B" and row["unit_id"] == "account:1"
        )
        event["delivered_arm"] = "on" if event["delivered_arm"] == "off" else "off"

    def with_ratio_metric(declared: dict[str, Any]) -> None:
        declared["metrics"].append(
            {
                "name": "spend_per_purchase",
                "type": "ratio",
                "entity": "account",
                "numerator": {"fact": "spend", "aggregation": "sum", "window_days": 2},
                "denominator": {"fact": "purchase", "aggregation": "count", "window_days": 2},
            }
        )
        for experiment in declared["experiments"]:
            experiment["plan"]["secondaries"] = ["purchase", "spend_per_purchase"]

    def read(shared: SharedHistory, **options: Any) -> Any:
        attachment = shared.prepare("A", (("A", "B", "C"),), **options)
        return read_attachment(attachment) | {
            "candidates": attachment.value.scan.plan.candidates,
            "roster_coverage": attachment.value.scan.plan.roster_coverage,
        }

    def run(directory: Path) -> Any:
        complete = SharedHistory(directory / "complete")
        return cases(
            {
                "history_watermarks_omitted": lambda: read(
                    complete, watermarks={"events": H_CUTOFF}
                ),
                "outcome_watermark_omitted": lambda: read(
                    complete,
                    watermarks={
                        key: value
                        for key, value in complete.watermarks().items()
                        if key != "events"
                    },
                ),
                "ineligible_units_and_delivery_conflict": lambda: read(
                    SharedHistory(directory / "partial", rows=partial_population)
                ),
                "ratio_metric_declared": lambda: read(
                    SharedHistory(directory / "ratio", definitions=with_ratio_metric)
                ),
            }
        )

    return in_directory(run)


@call("history.external_archive", "One experiment declared by an external publisher's archive")
def _history_external_archive() -> Any:
    def declaration(name: str, **fields: Any) -> dict[str, Any]:
        return {
            "format": 1,
            "scheme": "independent_unit_bernoulli",
            "target": name,
            "experiment_id": name,
            "revision": "r1",
            "unit_namespace": "account",
            "off": "off",
            "on": "on",
            "off_weight": 1,
            "on_weight": 1,
            "arm_draw_id": f"publisher-arm-draw-{name}",
            "layer": None,
            "gate_basis": "preassigned_roster",
            "admission": "both_guaranteed",
            "rule_source_id": "publisher-randomizer",
            "rule_version": "v1",
            "independence_ref": "publisher-independence-note-7",
            **fields,
        }

    gated_schema = {"eligibility": H_SCHEMAS["eligibility"] | {"gate": "boolean", "gate_at": H_TS}}

    def externally_declared(
        rows: dict[str, list[dict[str, Any]]], payloads: Mapping[str, bytes]
    ) -> None:
        """Replace the named experiments' SDK archives by a publisher's declaration."""
        for archive in rows["archives"]:
            raw = payloads.get(archive["experiment_id"])
            if raw is not None:
                archive.update(
                    origin="external", archive_sha256=sha256(raw).hexdigest(), archive_payload=raw
                )
        for row in rows["eligibility"]:
            external = row["experiment_id"] in payloads
            row["gate"] = True if external else None
            row["gate_at"] = row["eligibility_at"] + timedelta(seconds=1) if external else None
        for row in rows["decisions"]:
            raw = payloads.get(row["experiment_id"])
            if raw is not None:
                row.update(archive_sha256=sha256(raw).hexdigest(), assigned_weight=1)

    def read(directory: Path, name: str, payloads: Mapping[str, bytes], n: int = 64) -> Any:
        shared = SharedHistory(
            directory / name,
            n=n,
            rows=lambda rows: externally_declared(rows, payloads),
            schemas=gated_schema,
        )
        attachment = shared.prepare("A", (("A", "B", "D"),))
        return read_attachment(attachment) | {"candidates": attachment.value.scan.plan.candidates}

    def every(**fields: Any) -> dict[str, bytes]:
        """Every experiment external; ``fields`` change what A and D declare."""
        return {
            name: canonical_json_bytes(declaration(name, **(fields if name in "AD" else {})))
            for name in H_NAMES
        }

    def only_d(**fields: Any) -> dict[str, bytes]:
        return {"D": canonical_json_bytes(declaration("D", **fields))}

    table: dict[str, tuple[dict[str, bytes], int]] = {
        "every_experiment_external": (
            {name: canonical_json_bytes(declaration(name)) for name in H_NAMES},
            512,
        ),
        "one_external_among_sdk": (only_d(), 256),
        "format_2": (only_d(format=2), 64),
        "not_canonical_json": ({"D": json.dumps(declaration("D")).encode()}, 64),
        "duplicate_arm": (only_d(on="off"), 64),
        "zero_weight": (only_d(off_weight=0), 64),
        "blank_reference": (only_d(independence_ref=" "), 64),
        "another_experiment": (only_d(experiment_id="E"), 64),
        "admission_open_null": (only_d(admission_open=None), 64),
        "admission_open_outside_validity": (
            only_d(admission_open="2026-03-01T00:00:00.000000Z"),
            64,
        ),
        "joint_gate_impossible": (only_d(admission="joint_gate_impossible"), 64),
        "shared_arm_draw": (every(arm_draw_id="publisher-arm-draw-A"), 64),
        "same_layer": (every(layer="search-layer"), 64),
        "two_independence_notes": (every(independence_ref="another-note"), 64),
        "another_unit_namespace": (every(unit_namespace="visitor"), 64),
        "swapped_arms": (every(off="on", on="off"), 64),
        "unequal_declared_weights": (every(on_weight=3), 64),
    }

    def run(directory: Path) -> Any:
        return each(tuple(table), lambda name: read(directory, name, *table[name]))

    return in_directory(run)


@call(
    "bind.missing_outcomes_health", "Guide: a missing outcome in a completed feed, shown in Health"
)
def _bind_missing_outcomes_health() -> Any:
    def run(directory: Path) -> Any:
        delete = (
            "DELETE FROM analytics.outcomes "
            "WHERE study_id = 'product_cards' AND unit_id = 'product_cards:3:0'"
        )
        with SearchArchive(directory, after_sql=delete).opened(
            studies=("product_cards",)
        ) as archive:
            attachment = archive.bind()
            read = read_attachment(attachment)
            dashboard = search_dashboard(archive, attachment)
            return {
                "rows": read["scan"]["rows"],
                "details": read["scan"]["details"],
                "health": dashboard["interactions"]["assigned"]["health"],
                "status": dashboard["interactions"]["assigned"]["metrics"][S_SAVE]["status"],
                "overview_text": dashboard["interactions"]["assigned"]["metrics"][S_SAVE][
                    "overview"
                ]["text"],
            }

    return in_directory(run)


@call(
    "state.history_recovery",
    "Missing original archive, restored at the same cutoff, then a new look",
)
def _state_history_recovery() -> Any:
    def without_b_archive(rows: dict[str, list[dict[str, Any]]]) -> None:
        rows["archives"] = [row for row in rows["archives"] if row["experiment_id"] != "B"]

    def summary(attachment: Any) -> dict[str, Any]:
        read = read_attachment(attachment)
        return {
            "coverage": read["scan"]["coverage"],
            "rows": {
                key: (row["availability"], row["decision"], row["reasons"])
                for key, row in read["scan"]["rows"].items()
            },
            "details": [
                (item["candidate"], item["status"], item["reasons"])
                for item in read["scan"]["details"]
            ],
            "combinations": [
                (
                    item["metric"],
                    [(row.kind, row.availability, row.reasons) for row in item["rows"]],
                )
                for item in read["scan"]["combinations"]
            ],
            "plan_id": read["plan_id"],
            "family_id": read["family_id"],
        }

    def other_focal_dashboard(shared: SharedHistory, attachment: Any) -> Any:
        with shared.reader("C") as (experiment, reader):
            return prepare_dashboard(
                experiment,
                reader,
                interactions=attachment,
                config=DashboardConfig(expected_allocation={"off": 1, "on": 1}),
            )

    def run(directory: Path) -> Any:
        steps: dict[str, Any] = {}
        missing = SharedHistory(directory / "missing", rows=without_b_archive)
        restored = SharedHistory(directory / "restored")
        sets = others_after("A")
        with missing.reader("A") as (experiment, reader):
            first = prepare_interactions(
                experiment, reader, history=missing.history, cutoff=H_CUTOFF, combinations=sets
            )
            snapshot = prepare_dashboard(
                experiment,
                reader,
                interactions=first,
                config=DashboardConfig(expected_allocation={"off": 1, "on": 1}),
            )
            steps["1_dashboard"] = dashboard_interactions(experiment, snapshot)
            steps["refused_attachment_on_another_focal"] = attempt(
                lambda: other_focal_dashboard(missing, first)
            )
            steps["refused_unverified_attachment"] = attempt(
                lambda: prepare_dashboard(
                    experiment,
                    reader,
                    interactions=first.value,
                    config=DashboardConfig(expected_allocation={"off": 1, "on": 1}),
                )
            )
        steps["1_archive_missing"] = summary(first)
        second = restored.prepare("A", sets)
        steps["2_restored_same_cutoff"] = read_attachment(second)
        steps["2_same_family_as_missing"] = (
            second.value.scan.plan.adjustment_family_id
            == first.value.scan.plan.adjustment_family_id,
            second.value.scan.plan.plan_id == first.value.scan.plan.plan_id,
        )
        third = restored.prepare("A", sets)
        steps["3_prepared_again_equal"] = read_attachment(third) == read_attachment(second)
        # Past the end: a later cutoff is a new look, not a refresh.
        later = H_CUTOFF + timedelta(days=1)
        fourth = restored.prepare("A", sets, cutoff=later, snapshot_cutoff=later)
        steps["4_new_cutoff"] = {
            "plan_id_changed": fourth.value.scan.plan.plan_id != second.value.scan.plan.plan_id,
            "family_id_changed": fourth.value.scan.plan.adjustment_family_id
            != second.value.scan.plan.adjustment_family_id,
            "rows_equal": read_attachment(fourth)["scan"]["rows"]
            == read_attachment(second)["scan"]["rows"],
        }
        steps["refused_cutoff_without_new_snapshot"] = attempt(
            lambda: restored.prepare("A", sets, cutoff=later)
        )
        return steps

    return in_directory(run)


# --------------------------------------------------------------------------------------
# Directed cases: one behaviour each, added where the calls above saw it once or not at all
# --------------------------------------------------------------------------------------


@call("directed.boundary_instants_both_paths", "Every timestamp exactly on its allowed boundary")
def _directed_boundary_instants_both_paths() -> Any:
    study = plan(metrics=(ORDERS,), claims=GUIDE_CLAIMS[:3])
    micro = timedelta(microseconds=1)
    values = standard(SMALL)

    def on_boundaries(cutoff: datetime) -> dict[str, list[dict[str, Any]]]:
        rows = unit_rows(study, values, cutoff=cutoff)
        for row in rows["decisions"]:
            row["decided_at"] = START
        for row in rows["roster"]:
            row.update(
                eligibility_at_a=START - 3 * micro,
                eligibility_at_b=START - 2 * micro,
                gate_at_a=START - 2 * micro,
                gate_at_b=START - micro,
                entry_at=ENTRY,
            )
        for row in rows["outcomes"]:
            row["finalized_at"] = END
        rows["deliveries"] += [
            delivery(study, "account-10-0", "last-instant", delivered_at=END - micro),
            delivery(study, "account-10-1", "at-end", delivered_at=END),
            delivery(study, "account-00-0", "leak-at-end", delivered_at=END),
            delivery(study, "account-00-1", "leak-before-end", delivered_at=END - micro),
        ]
        return rows

    def run(directory: Path) -> Any:
        out = {}
        for name, cutoff in (("cutoff_after_end", CUTOFF), ("cutoff_at_end", END)):
            folder = directory / name
            folder.mkdir()
            out[name] = attempt(
                lambda cutoff=cutoff, folder=folder: both_paths(
                    study, on_boundaries(cutoff), folder, capture=receipt(study, cutoff=cutoff)
                )
            )
        return out

    return in_directory(run)


@call("directed.smallest_value_arrives_last", "The same outcomes with the minimum first and last")
def _directed_smallest_value_last() -> Any:
    ascending = sorted(spread(40, 25.0))
    middle_out = ascending[20:] + ascending[:20]
    return {
        "ascending": orders_only(shifted(ascending)),
        "descending": orders_only(shifted(ascending[::-1])),
        "second_half_first": orders_only(shifted(middle_out)),
        "descending_1e15": orders_only(shifted([value + 1e15 for value in ascending[::-1]])),
    }


@call("directed.sub_microsecond_timestamps", "One timestamp finer than a microsecond, each library")
def _directed_sub_microsecond() -> Any:
    study = plan()
    rows = unit_rows(study, standard())

    def captured(role: str, column: str, backend: str) -> Any:
        frames = tables(rows, gates=preassigned(study))
        frame = frames[role]
        at = frame.schema.get_field_index(column)
        nanos = frame[column].cast(pa.timestamp("ns", "UTC")).cast(pa.int64()).to_pylist()
        finer = pa.array([nanos[0] + 1, *nanos[1:]], pa.int64()).cast(pa.timestamp("ns", "UTC"))
        frames[role] = frame.set_column(at, column, finer)
        return capture_overlap_frame(
            study, capture=receipt(study), **as_backend(frames, backend)
        ).evidence_sha256

    places = {
        "roster": "entry_at",
        "decisions": "decided_at",
        "deliveries": "delivered_at",
        "outcomes": "finalized_at",
    }
    return {
        backend: each(tuple(places), lambda role, b=backend: captured(role, places[role], b))
        for backend in ("pyarrow", "polars", "pandas_numpy", "pandas_arrow")
    }


# A focal definition may read assignments from its own ledger beside its exposure events.
FOCAL_LEDGER = """    assignment_ledger:
      sql: SELECT * FROM analytics.assignments
      roles:
        unit: subject
        experiment: experiment_key
        arm: arm_name
        version: revision
        period: period
        allocated_at: assigned_at
        exposed_at: exposure_at
        triggered_at: trigger_at
"""
LEDGER_TABLE = (
    "CREATE TABLE analytics.assignments AS SELECT account_id AS subject, "
    "experiment_id AS experiment_key, group_id AS arm_name, 'v1' AS revision, 'p1' AS period, "
    "event_at AS assigned_at, event_at AS exposure_at, event_at AS trigger_at "
    "FROM analytics.event_log WHERE event = 'assignment';"
)
LEDGER_CONTRADICTS = (
    "UPDATE analytics.assignments SET arm_name = CASE arm_name WHEN 'on' THEN 'off' ELSE 'on' END "
    "WHERE subject = 'product_cards:3:0';"
)


def ledger_binding(
    directory: Path, name: str, after_sql: str, assignments: str, exposures: str | None = None
) -> Any:
    """Bind one pair when the manifest names these tables as the focal inputs."""
    folder = directory / name
    folder.mkdir()
    options = {"definition_extra": FOCAL_LEDGER, "after_sql": after_sql}
    with SearchArchive(folder, **options).opened(studies=("product_cards",)) as archive:
        facts = {"focal_assignments": archive.fact(assignments)}
        if exposures is not None:
            facts["focal_exposures"] = archive.fact(exposures)
        return read_attachment(archive.bind(**facts))["scan"]["rows"]


@call("directed.assignment_ledger", "A focal ledger whose manifest leaves out the exposure table")
def _directed_assignment_ledger() -> Any:
    def run(directory: Path) -> Any:
        return cases(
            {
                "ledger_agrees": lambda: ledger_binding(
                    directory, "agrees", LEDGER_TABLE, "assignments"
                ),
                "manifest_names_the_exposure_table": lambda: ledger_binding(
                    directory, "exposures", LEDGER_TABLE, "event_log"
                ),
                "ledger_contradicts_the_pair": lambda: ledger_binding(
                    directory, "contradicts", LEDGER_TABLE + LEDGER_CONTRADICTS, "assignments"
                ),
            }
        )

    return in_directory(run)


@call(
    "directed.assignment_ledger_and_exposures", "The same ledger with both tables in the manifest"
)
def _directed_assignment_ledger_and_exposures() -> Any:
    def run(directory: Path) -> Any:
        return cases(
            {
                "ledger_agrees": lambda: ledger_binding(
                    directory, "agrees", LEDGER_TABLE, "assignments", "event_log"
                ),
                "ledger_contradicts_the_pair": lambda: ledger_binding(
                    directory,
                    "contradicts",
                    LEDGER_TABLE + LEDGER_CONTRADICTS,
                    "assignments",
                    "event_log",
                ),
            }
        )

    return in_directory(run)


@call(
    "directed.history_windows", "A candidate with other dates, and one with two archive revisions"
)
def _directed_history_windows() -> Any:
    def later_b(declared: dict[str, Any]) -> None:
        next(item for item in declared["experiments"] if item["name"] == "B")["start"] = (
            "2026-01-16"
        )

    def second_revision(rows: dict[str, list[dict[str, Any]]]) -> None:
        listed = next(row for row in rows["archives"] if row["experiment_id"] == "B")
        half = datetime(2026, 1, 18, tzinfo=UTC)
        rows["archives"].append(listed | {"active_from": half})
        listed["active_until"] = half

    def short_archive(rows: dict[str, list[dict[str, Any]]]) -> None:
        listed = next(row for row in rows["archives"] if row["experiment_id"] == "B")
        listed["active_until"] = datetime(2026, 1, 18, tzinfo=UTC)

    def read(shared: SharedHistory) -> Any:
        attachment = shared.prepare("A", (("A", "B", "C"),))
        return read_attachment(attachment) | {"candidates": attachment.value.scan.plan.candidates}

    def run(directory: Path) -> Any:
        return cases(
            {
                "candidate_starts_a_day_later": lambda: read(
                    SharedHistory(directory / "later", n=64, definitions=later_b)
                ),
                "candidate_archive_split_in_two": lambda: read(
                    SharedHistory(directory / "split", n=64, rows=second_revision)
                ),
                "candidate_archive_ends_early": lambda: read(
                    SharedHistory(directory / "early", n=64, rows=short_archive)
                ),
            }
        )

    return in_directory(run)


def history_dashboard(shared: SharedHistory, combinations: Any = ()) -> Any:
    """The focal experiment's attachment and its dashboard's interaction section."""
    with shared.reader("A") as (experiment, reader):
        attachment = prepare_interactions(
            experiment, reader, history=shared.history, cutoff=H_CUTOFF, combinations=combinations
        )
        snapshot = prepare_dashboard(
            experiment,
            reader,
            interactions=attachment,
            config=DashboardConfig(expected_allocation={"off": 1, "on": 1}),
        )
        return {
            "attachment": read_attachment(attachment),
            "candidates": attachment.value.scan.plan.candidates,
            "dashboard": dashboard_interactions(experiment, snapshot),
        }


@call(
    "directed.history_sdk_gates", "Holdouts, partial enrollment and a layer in the original archive"
)
def _directed_history_sdk_gates() -> Any:
    def archived(b_only: bytes | None = None, **fields: Any) -> tuple[bytes, bytes]:
        """The archive A, C and D were served from, and the one B was served from."""
        raw = json.dumps(json.loads(H_ORIGINAL) | fields).encode()
        return raw, raw if b_only is None else b_only

    def served(rows: dict[str, list[dict[str, Any]]], archives: tuple[bytes, bytes]) -> None:
        """Replace every decision by the archive's own; only assigned units see an arm."""
        raw = {name: archives[name == "B"] for name in H_NAMES}
        evaluators = {name: compile_allocation(json.loads(text)) for name, text in raw.items()}
        # An experiment in a layer is decided under the layer's key.
        targets = {
            name: next(
                (
                    layer["key"]
                    for layer in json.loads(text)["layers"]
                    if any(item["experiment"] == name for item in layer["ranges"])
                ),
                name,
            )
            for name, text in raw.items()
        }
        for table in ("archives", "decisions", "deliveries"):
            for row in rows[table]:
                row["target"] = targets[row["experiment_id"]]
        for row in rows["archives"]:
            text = raw[row["experiment_id"]]
            row.update(archive_sha256=sha256(text).hexdigest(), archive_payload=text)
        assigned = set()
        for row in rows["decisions"]:
            name = row["experiment_id"]
            decision = evaluators[name].decide(targets[name], row["unit_id"])
            row.update(
                archive_sha256=sha256(raw[name]).hexdigest(),
                status=decision["status"],
                selected_experiment=decision["experiment"],
                arm=decision["arm"],
                assigned_weight=decision["arm_bps"],
            )
            if decision["experiment"] == name and decision["arm"] is not None:
                assigned.add((name, row["unit_id"]))
        for table in ("assignments", "deliveries"):
            rows[table] = [
                row for row in rows[table] if (row["experiment_id"], row["unit_id"]) in assigned
            ]

    def holdout(bps: int, targets: Sequence[str] = H_NAMES) -> list[dict[str, Any]]:
        return [{"key": "global", "held_out_bps": bps, "targets": list(targets)}]

    def partial(name: str, bps: int) -> list[dict[str, Any]]:
        return [
            item | {"enrollment_bps": bps} if item["key"] == name else item
            for item in json.loads(H_ORIGINAL)["experiments"]
        ]

    layer = [
        {
            "key": "promo",
            "ranges": [
                {"experiment": "B", "start_bps": 0, "end_bps": 6000},
                {"experiment": "C", "start_bps": 6000, "end_bps": 10000},
            ],
        }
    ]
    table = {
        "shared_holdout": archived(holdouts=holdout(1000)),
        "holdout_on_the_candidate_only": archived(holdouts=holdout(1000, ("B",))),
        "two_sizes_of_one_holdout": archived(
            archived(holdouts=holdout(2000))[0], holdouts=holdout(1000)
        ),
        "candidate_partly_enrolled": archived(experiments=partial("B", 8000)),
        "candidates_share_a_layer": archived(layers=layer),
    }

    def run(directory: Path) -> Any:
        return each(
            tuple(table),
            lambda name: history_dashboard(
                SharedHistory(directory / name, n=512, rows=lambda rows: served(rows, table[name])),
                (("A", "B", "D"),),
            ),
        )

    return in_directory(run)


@call(
    "directed.history_declared_methods", "Saved definitions the automatic comparison does not carry"
)
def _directed_history_declared_methods() -> Any:
    def candidate(**fields: Any) -> Callable[[dict[str, Any]], None]:
        def edit(declared: dict[str, Any]) -> None:
            next(item for item in declared["experiments"] if item["name"] == "B").update(fields)

        return edit

    def everywhere(**plan_fields: Any) -> Callable[[dict[str, Any]], None]:
        def edit(declared: dict[str, Any]) -> None:
            for item in declared["experiments"]:
                item["plan"].update(plan_fields)

        return edit

    def winsorized(declared: dict[str, Any]) -> None:
        declared["metrics"][0]["winsorization"] = {"upper_value": 20.0}

    def broken_out(declared: dict[str, Any]) -> None:
        declared["fact_sources"][0]["properties"] = [
            {"name": "channel", "column": "channel", "as_of": "static"}
        ]
        candidate(breakouts=[{"property": "channel", "source": "events"}])(declared)

    def cuped(declared: dict[str, Any]) -> None:
        method = {"name": "cuped", "variance_reduction": "cuped"}
        for item in declared["experiments"]:
            item["n_pre_periods"] = 7
            item["plan"]["primary"] = {"metric": "spend", "sensitivity_methods": [method]}

    def neutral(declared: dict[str, Any]) -> None:
        for metric in declared["metrics"]:
            metric["preferred_direction"] = "neutral"

    sequential = {"primary": "spend", "inference": {"kind": "asymptotic_mean"}}
    table = {
        "candidate_day_boundary": candidate(day_boundary="UTC-05:00"),
        "candidate_blocked_allocation": candidate(allocation_scheme="blocked"),
        "candidate_sequential_plan": candidate(plan=sequential),
        "candidate_clustered": candidate(cluster="region"),
        "candidate_without_an_end": candidate(end=None),
        "metric_winsorized": winsorized,
        "metric_cuped": cuped,
        "metric_finite_sample": everywhere(
            secondaries=[
                {
                    "metric": "purchase",
                    "decision_method": {"name": "exact", "conversion_inference": "finite_sample"},
                }
            ]
        ),
    }

    def read(attachment: Any) -> Any:
        return read_attachment(attachment) | {"candidates": attachment.value.scan.plan.candidates}

    def run(directory: Path) -> Any:
        out = each(
            tuple(table),
            lambda name: read(
                SharedHistory(directory / name, n=64, definitions=table[name]).prepare("A")
            ),
        )
        with_channel = {"events": H_SCHEMAS["events"] | {"channel": "string"}}
        out["candidate_breakout"] = attempt(
            lambda: read(
                SharedHistory(
                    directory / "breakout",
                    n=64,
                    definitions=broken_out,
                    rows=lambda rows: [row.update(channel="web") for row in rows["events"]],
                    schemas=with_channel,
                ).prepare("A")
            )
        )
        shared = SharedHistory(directory / "neutral", definitions=neutral)
        out["metrics_declared_neutral"] = attempt(lambda: history_dashboard(shared))
        late = InteractionTable((shared.database.stem, "main", "decisions"), H_ENTRY)
        out["decisions_covered_from_the_entry_day"] = attempt(
            lambda: read(
                shared.prepare("A", history=dataclasses.replace(shared.history, decisions=late))
            )
        )
        return out

    return in_directory(run)


@call("directed.history_one_set_of_three", "One requested set of three beside the pairs")
def _directed_history_one_set_of_three() -> Any:
    def run(directory: Path) -> Any:
        prepared = SharedHistory(directory).prepare("A", (("A", "B", "C"),))
        return read_attachment(prepared) | {"family": read_plan_family(prepared.value.scan.plan)}

    return in_directory(run)


@call(
    "directed.sdk_layer_sibling_untouched",
    "A layer's units: those it sends to the sibling experiment get no delivery or outcome here",
)
def _directed_sdk_layer_sibling_untouched() -> Any:
    """``sdk.capture_with_gates`` ``layer_with_sibling`` as it should have been.

    The arms of both experiments of the layer are called ``on``. The older case reads the arm alone,
    so units assigned to the sibling have deliveries of B: it shows deliveries outside the target,
    which are a fault of its input and not something the package makes of a layer.
    """
    archive = OverlapSdkArchive.from_bytes(B_LAYER)
    study = sdk_plan(archive, b_target="promo", target="jointly_eligible_and_enrolled")
    rows = sdk_rows(study, B_LAYER, 900, config=archive)
    evaluator = compile_allocation(json.loads(B_LAYER))
    sibling = {
        unit
        for unit in (row["unit_id"] for row in rows["roster"])
        if evaluator.decide("promo", unit)["experiment"] != study.b.experiment
    }
    rows["deliveries"] = [
        row
        for row in rows["deliveries"]
        if not (row["target"] == "promo" and row["unit_id"] in sibling)
    ]
    rows["outcomes"] = [row for row in rows["outcomes"] if row["unit_id"] not in sibling]
    evidence = capture_overlap_frame(study, capture=receipt(study), **tables(rows, gates=False))
    return {"sent_to_the_sibling": len(sibling)} | read_evidence(evidence)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
