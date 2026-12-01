"""Prepare recorded overlap comparisons and plan two-experiment launches."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from increment._frame_overlap import capture_overlap_frame
from increment._interaction_binding import (
    InteractionDuckDBSource,
    bind_history,
    bind_scan,
)
from increment._interaction_capture import capture_interaction_scan
from increment._overlap_sdk import OverlapSdkArchive, sdk_overlap_decision, sdk_overlap_plan
from increment.estimation.interaction_scan import (
    _evaluate_configured_combinations,
    evaluate_combinations,
    evaluate_interaction_scan,
)
from increment.estimation.overlap import (
    OverlapResult,
    _overlap_joint_decision,
    _overlap_rows,
    analyze_overlap,
)
from increment.power.overlap import (
    OverlapPowerResult,
    evaluate_overlap_scenario,
    prepare_overlap_scenario,
)
from increment.semantics.interaction_history import (
    InteractionHistory,
    InteractionTable,
    interaction_metric_sha256,
)
from increment.semantics.interaction_scan import (
    CombinationFeed,
    CombinationRegistration,
    ExperimentIdentity,
    FocalStudy,
    InteractionCombination,
    InteractionInventory,
    InteractionScanPlan,
    InventoryEntry,
    ObservedInventory,
    SourceFact,
    SourceGenerationManifest,
    StudyFeedFact,
    freeze_interaction_scan,
)
from increment.semantics.overlap import (
    OverlapCapture,
    OverlapClaim,
    OverlapEvidence,
    OverlapFactor,
    OverlapFeed,
    OverlapLaw,
    OverlapMetric,
    OverlapPlan,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import datetime

    from ibis.expr.types import Table
    from narwhals.typing import IntoDataFrame

    from increment._binding import ExperimentReader
    from increment._interaction_binding import VerifiedInteractionAttachment
    from increment._interaction_types import InteractionHistoryCapture
    from increment.estimation.overlap import OverlapRow
    from increment.kernel.experiment import Experiment
    from increment.power.overlap import JointDecision, OverlapDraw
    from increment.semantics.interaction_history import ConfiguredSetKey
    from increment.semantics.interaction_scan import CombinationCell, InteractionScan, ScanCapture
    from increment.semantics.overlap import CellId

__all__ = [
    "CombinationFeed",
    "CombinationRegistration",
    "ExperimentIdentity",
    "FocalStudy",
    "InteractionCombination",
    "InteractionDuckDBSource",
    "InteractionHistory",
    "InteractionInventory",
    "InteractionScanPlan",
    "InteractionTable",
    "InventoryEntry",
    "ObservedInventory",
    "OverlapCapture",
    "OverlapClaim",
    "OverlapEvidence",
    "OverlapFactor",
    "OverlapFeed",
    "OverlapLaw",
    "OverlapMetric",
    "OverlapPlan",
    "OverlapPowerResult",
    "OverlapResult",
    "OverlapSdkArchive",
    "SourceFact",
    "SourceGenerationManifest",
    "StudyFeedFact",
    "analyze_interaction_scan",
    "analyze_overlap",
    "bind_interaction_scan",
    "capture_interaction_scan",
    "capture_overlap_frame",
    "capture_overlap_warehouse",
    "freeze_interaction_scan",
    "interaction_duckdb_fact",
    "interaction_metric_sha256",
    "prepare_interactions",
    "sdk_overlap_decision",
    "sdk_overlap_plan",
    "simulate_overlap",
]


def analyze_interaction_scan(capture: ScanCapture) -> InteractionScan:
    """Analyze the fixed family of concurrent experiment comparisons."""
    result = evaluate_interaction_scan(capture)
    if capture.plan.combinations:
        result = result.model_copy(
            update={
                "combinations": evaluate_combinations(
                    capture.plan, {}, coverage=capture.coverage, observed=None
                )
            }
        )
    return result


def _analyze_history(captured: InteractionHistoryCapture) -> InteractionScan:
    capture = captured.capture
    scan = evaluate_interaction_scan(capture)
    capture_id = captured.capture_id
    combinations = _evaluate_configured_combinations(
        capture.plan,
        captured.combinations,
        coverage=capture.coverage,
        observed=capture.observed_inventory,
    )
    return scan.model_copy(
        update={
            "capture_id": capture_id,
            "combinations": combinations,
            "combination_evidence_sha256": capture_id if captured.combinations else None,
        }
    )


def prepare_interactions(
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    history: InteractionHistory,
    cutoff: datetime,
    combinations: tuple[tuple[str, ...], ...] = (),
) -> VerifiedInteractionAttachment:
    """Prepare adjusted comparisons from shared assignment records on the reader.

    Supports independent on/off experiments at a fixed date and explicitly
    requested three-to-five-experiment combinations. The reader stays open.
    """
    return bind_history(
        experiment,
        reader,
        history=history,
        cutoff=cutoff,
        combinations=combinations,
        evaluate=_analyze_history,
    )


def bind_interaction_scan(
    capture: ScanCapture, *, source: InteractionDuckDBSource
) -> VerifiedInteractionAttachment:
    """Verify the scan's supplied data and prepare its evidence for a dashboard."""
    return bind_scan(
        capture,
        source,
        evaluate_interaction_scan,
        lambda scan, cells, verified: evaluate_combinations(
            scan.plan,
            cast(
                "Mapping[InteractionCombination | ConfiguredSetKey, tuple[CombinationCell, ...]]",
                cells,
            ),
            coverage=scan.coverage,
            observed=scan.observed_inventory if verified else None,
        ),
    )


def interaction_duckdb_fact(table: Table) -> SourceFact:
    """Record a qualified focal table for publication with the sealed DuckDB generation."""
    from increment.query.overlap import interaction_duckdb_fact as fingerprint

    return fingerprint(table)


def capture_overlap_warehouse(
    plan: OverlapPlan,
    *,
    capture: OverlapCapture,
    roster: Table,
    decisions: Table,
    deliveries: Table,
    outcomes: Table,
) -> OverlapEvidence:
    """Capture only aggregates from four verified warehouse relations."""
    from increment.query.overlap import capture_overlap_warehouse as capture_bound

    return capture_bound(
        plan,
        capture=capture,
        roster=roster,
        decisions=decisions,
        deliveries=deliveries,
        outcomes=outcomes,
    )


def _evaluate_overlap_draw(
    plan: OverlapPlan, draw: OverlapDraw
) -> tuple[tuple[OverlapRow, ...], JointDecision]:
    rows = _overlap_rows(plan, draw.cells, target_count=sum(draw.counts))
    return rows, _overlap_joint_decision(rows, delivery_conflicts=False)


def simulate_overlap(
    plan: OverlapPlan,
    *,
    n_target: int,
    cell_outcomes: Mapping[CellId, IntoDataFrame],
    replications: int,
    seed: int,
) -> OverlapPowerResult:
    """Estimate decision rates for a specified design and four outcome distributions."""
    scenario = prepare_overlap_scenario(plan, n_target=n_target, cell_outcomes=cell_outcomes)
    return evaluate_overlap_scenario(
        scenario,
        replications=replications,
        seed=seed,
        evaluate=lambda draw: _evaluate_overlap_draw(plan, draw),
    )
