"""Source-scoped switchback estimates and reasons for unavailable decisions."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from increment._canonical import canonical_digest_bytes, canonical_json_bytes
from increment.estimation.advisory import ReadoutAdvisory
from increment.estimation.assignment_integrity import (
    assignment_integrity,
    fixed_count_integrity,
    window_law_integrity,
)
from increment.estimation.contrast import SwitchbackArmComparisons, WindowArmComparisons
from increment.estimation.contrast_results import ContrastResults
from increment.estimation.readout_types import (
    CellFailure,
    CellKey,
    CellRecord,
    PopulationRoster,
    ReadoutMetadata,
    ReadoutScope,
    SamplingInference,
    SourceReadoutScope,
    cell_order,
)
from increment.readouts._common import _warn
from increment.readouts._metric_type import declared_metric_type, declared_metric_types
from increment.readouts._source_digest import component, composite_source, input_evidence

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from increment.estimation.contrast import (
        ContrastStats,
        SwitchbackMetricStats,
        UnavailableContrastStats,
    )
    from increment.estimation.contrast_results import ContrastResult
    from increment.semantics.models import Metric


def _cell_record(cell: CellKey, row: ContrastResult, snapshot_id: str) -> CellRecord:
    if row.sampling_available:
        note = row.reference_qualification
        advisories = (
            ()
            if note is None
            else (
                ReadoutAdvisory(
                    code="estimation.contrast.approximate_t",
                    context={"reference": row.reference},
                    message=note,
                ),
            )
        )
        return CellRecord(cell=cell, source_snapshot_id=snapshot_id, advisories=advisories)
    code, context = row.sampling_reason_code, row.sampling_reason_context
    assert code is not None and context is not None
    return CellRecord(
        cell=cell,
        source_snapshot_id=snapshot_id,
        failure=CellFailure(hypothesis=cell.hypothesis(), code=code, context=context),
        sampling=SamplingInference(available=False, reason_code=code, reason_context=context),
    )


_MINORITY_WINDOW_THRESHOLD = 40


def _kept_windows(row: ContrastResult) -> tuple[int, int]:
    return row.treated_windows or 0, row.control_windows or 0


def _warn_window_readout(results: Sequence[ContrastResult]) -> None:
    """Warn when an estimated pair's retained windows are thin in one arm or units were left out.

    Pairs with no kept windows in an arm are skipped; the pair with the fewest windows in its
    smaller arm is the one reported.
    """
    rows = [r for r in results if min(_kept_windows(r)) > 0]
    if not rows:
        return
    row = min(rows, key=lambda r: min(_kept_windows(r)))
    treated, control = _kept_windows(row)
    if min(treated, control) < _MINORITY_WINDOW_THRESHOLD:
        minority_arm, retained = (
            (row.treatment_group, treated) if treated < control else (row.control_group, control)
        )
        _warn(
            "readouts.switchback.few_minority_windows",
            minority_arm=minority_arm,
            retained_windows=retained,
            threshold=_MINORITY_WINDOW_THRESHOLD,
        )
    left_out = max(rows, key=lambda r: r.excluded_units or 0)
    if left_out.excluded_units:
        _warn(
            "readouts.switchback.excluded_units",
            excluded_units=left_out.excluded_units,
            units=left_out.n_units + left_out.excluded_units,
        )


def scope_contrast_results(
    results: Sequence[ContrastResult],
    *,
    metrics: Sequence[Metric],
    stats: Mapping[str, ContrastStats | SwitchbackMetricStats | UnavailableContrastStats],
    arm_comparisons: Mapping[str, SwitchbackArmComparisons | WindowArmComparisons],
    procedures: Mapping[str, Any],
    component_source: str | None = None,
    dimension: str | None = None,
    source_identity_record: Mapping[str, Any] | None = None,
    coherence: Literal["captured", "live"] | None = None,
    effective_modes: Mapping[str, Literal["captured", "live", "provider"]] | None = None,
) -> ContrastResults:
    """Stamp every selected contrast, including cells without a decision."""
    components = [
        component(
            kind="unit_evidence_rows",
            metric=metric,
            population="assigned",
            sha256=sha256(
                canonical_digest_bytes(input_evidence(value.model_dump(mode="json")))
            ).hexdigest(),
            source=component_source,
            dimension=dimension,
        )
        for metric, value in {**stats, **arm_comparisons}.items()
    ]
    source = composite_source(components)
    construction_fields = {
        "aggregation",
        "probability_ct",
        "randomization_law",
        "independence_grain",
        "washout_steps",
        "carryover_order",
        "observation_steps",
        "retained_steps",
        "identifying_assumption",
        "control_group",
        "treatment_group",
        "n_units",
        "n_cycles",
        "n_blocks",
        "ct_cycles",
        "tc_cycles",
        "minimum_cycles_per_unit",
        "maximum_cycles_per_unit",
        "periods_per_cycle",
        "treated_periods",
        "treatment_probability",
        "forecast_column",
    }
    every_metric = {**stats, **arm_comparisons}
    request = {
        "kind": "contrast",
        "metrics": sorted(every_metric),
        "procedures": {
            metric: procedures[metric].model_dump(mode="json") for metric in sorted(every_metric)
        },
        "populations": ["assigned"],
        "construction": {
            metric: every_metric[metric].model_dump(mode="json", include=construction_fields)
            for metric in sorted(every_metric)
        },
    }
    snapshot_id = (
        "sha256:"
        + sha256(
            canonical_json_bytes(
                {
                    "kind": "increment.readout.snapshot",
                    "version": 2,
                    "collection": "ContrastResults",
                    "source_identity": source_identity_record,
                    "source": source,
                    "request": request,
                }
            )
        ).hexdigest()
    )

    metric_types = declared_metric_types(metrics)
    unavailable = tuple(sorted({row.metric for row in results if not row.sampling_available}))
    arm_metrics = set(arm_comparisons)
    unavailable_comparisons = tuple(
        sorted(
            (row.metric, row.treatment_group)
            for row in results
            if not row.sampling_available and row.metric in arm_metrics
        )
    )
    complete = not unavailable
    scope_reason = {
        key: value
        for key, value in (
            ("unavailable_metrics", unavailable),
            ("unavailable_comparisons", unavailable_comparisons),
        )
        if value
    } or None
    stamped = [
        row.model_copy(
            update={
                "source_snapshot_id": snapshot_id,
                "metric_type": declared_metric_type(row, metric_types),
                "decision_scope_complete": complete,
                "decision_scope_reason_code": (
                    None if complete else "readout.scope.decision_incomplete"
                ),
                "decision_scope_reason_context": scope_reason,
            }
        )
        for row in results
    ]
    cells = {CellKey.from_row(row): row for row in stamped}
    ordered = tuple(sorted(cells, key=cell_order))
    arms = tuple(
        sorted({group for row in results for group in (row.control_group, row.treatment_group)})
    )
    design = next(iter(stats.values()), None)
    arm = next(iter(arm_comparisons.values()), None)
    if isinstance(arm, SwitchbackArmComparisons):
        integrities = (
            fixed_count_integrity(
                periods=arm.periods_per_cycle,
                treated=arm.treated_periods,
                grain=arm.independence_grain,
                draws=arm.draws,
            ),
        )
    elif isinstance(arm, WindowArmComparisons):
        integrities = tuple(window_law_integrity(row) for row in arm.comparisons)
        _warn_window_readout(results)
    elif design is not None and design.randomization_law == "fixed_count":
        assert design.periods_per_cycle is not None and design.treated_periods is not None
        integrities = (
            fixed_count_integrity(
                periods=design.periods_per_cycle,
                treated=design.treated_periods,
                grain=design.independence_grain,
                draws=design.n_blocks if design.n_blocks is not None else design.n_cycles,
            ),
        )
    elif design is not None and design.randomization_law == "bernoulli_window":
        integrities = (window_law_integrity(design),)
        _warn_window_readout(results)
    else:
        integrities = (assignment_integrity(None, None),)
    source_scope = SourceReadoutScope(
        source_snapshot_id=snapshot_id,
        cells=ordered,
        decision_cells=ordered,
        rosters=(
            PopulationRoster(
                analysis_population="assigned",
                arms=arms,
                source="observed_union",
                complete=True,
            ),
        ),
        decision_complete_by_population={"assigned": complete},
        integrity=integrities,
    )
    scope = ReadoutScope(
        snapshot_id=snapshot_id,
        cells=ordered,
        decision_cells=ordered,
        populations=("assigned",),
        families=(),
        by_source={snapshot_id: source_scope},
    )
    metadata = ReadoutMetadata(
        scope=scope,
        cells=tuple(_cell_record(cell, cells[cell], snapshot_id) for cell in ordered),
        coherence=coherence,
        effective_modes=effective_modes or {},
    )
    return ContrastResults(stamped, metadata=metadata, source=source)
