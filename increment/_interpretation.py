"""Evidence-only interpretation for scoped readout collections."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

from increment._display import format_coverage, format_effect, interval_text
from increment._posterior_projection import _project_posterior_query
from increment.estimation.readout_types import (
    CellKey,
    ReadoutMetadata,
    render_readout_failure,
    row_metric_side,
    unrepresentable_interval_code,
)
from increment.estimation.results import (
    _FAMILY_PROCEDURE_LABELS,
    _selection_qualification,
    contrast_rejection_side,
    contrast_stat_sig,
    row_favorable_side,
    row_rejection_side,
    row_verdict,
)

#: Follows a fixed-horizon ``low_reliability`` row's interpretation; the verdict stands. The
#: row keeps the flag but not the threshold it was configured with, so no number is named.
LOW_RELIABILITY_CAVEAT = (
    "Caveat: low reliability, an arm has fewer units than the configured reliability threshold."
)

#: Note on daily and as-of readout rows: fixed-alpha p-values are not valid under repeated looks.
REPEATED_LOOKS_NOTE = "monitoring readout: fixed-alpha, not valid under repeated looks"


def _assignment_check_warning(
    status: str | None, population: str | None
) -> Literal["failed", "unchecked"] | None:
    """Classify visible assignment warnings, excluding expected post-trigger count gaps."""
    if status in ("not_rejected", "not_applicable"):
        return None
    if population == "triggered" and status == "not_checked_missing_counts":
        return None
    return "failed" if status == "failed" else "unchecked"


@dataclass(frozen=True, slots=True)
class InterpretedCell:
    key: CellKey
    required: bool
    visible: bool
    sampling_available: bool
    point_available: bool
    failure_code: str | None
    failure_message: str | None
    failure_context: Any
    advisories: tuple[Any, ...]
    posterior_available: bool | None
    posterior_reason_code: str | None
    posterior_reason_context: Any

    @property
    def available(self) -> bool:
        return self.sampling_available


@dataclass(frozen=True, slots=True)
class InterpretedGroup:
    source_snapshot_id: str | None
    population: str | None
    control_group: str | None
    treatment_group: str | None
    integrity_status: str
    integrity_code: str | None
    integrity_context: Any
    decision_complete: bool | None
    roster_complete: bool | None
    roster_source: str | None
    source_cells: tuple[InterpretedCell, ...]
    required_cells: tuple[InterpretedCell, ...]
    available_cells: tuple[InterpretedCell, ...]
    unavailable_cells: tuple[InterpretedCell, ...]
    hidden_cells: tuple[InterpretedCell, ...]
    retained_families: tuple[Any, ...]
    partial: bool
    advisories: tuple[Any, ...]
    visible_rows: tuple[Any, ...]
    _json_columns: dict[str, str | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _cells_by_key: dict[CellKey, list[InterpretedCell]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def cells_for(self, key: CellKey) -> Sequence[InterpretedCell]:
        """The source cells with this key, indexed on first use."""
        if not self._cells_by_key:
            for cell in self.source_cells:
                self._cells_by_key.setdefault(cell.key, []).append(cell)
        return self._cells_by_key.get(key, ())

    def json_columns(self) -> Mapping[str, str | None]:
        """The JSON columns every row of this group shares, serialized once per group."""
        if not self._json_columns:
            self._json_columns.update(
                integrity_context=_json(self.integrity_context),
                unavailable_cells=_json(
                    [
                        _cell_summary(entry, hidden=False)
                        for entry in self.unavailable_cells
                        if entry.visible
                    ]
                ),
                hidden_cells=_json(
                    [_cell_summary(entry, hidden=True) for entry in self.hidden_cells]
                ),
                advisories=_json(
                    [advisory.model_dump(mode="json") for advisory in self.advisories]
                ),
                retained_family=_json(
                    [family.model_dump(mode="json") for family in self.retained_families]
                ),
            )
        return self._json_columns


def _cell_summary(entry: InterpretedCell, *, hidden: bool) -> dict[str, Any]:
    return {
        "cell": entry.key.model_dump(mode="json"),
        "code": entry.failure_code,
        "context": _jsonable(entry.failure_context),
        "message": entry.failure_message,
        "available": entry.available,
        "hidden_by_filter": hidden,
    }


@dataclass(frozen=True, slots=True)
class ReadoutInterpretation:
    groups: tuple[InterpretedGroup, ...]
    metadata_known: bool
    partial: bool
    coherence: str | None = None
    provider_owned: bool = False
    effective_modes: Mapping[str, str] | None = None
    independently_captured: bool = False


@dataclass(frozen=True, slots=True)
class EffectEstimate:
    point: float | None
    lower: float | None
    upper: float | None
    alpha: float | None
    value_scale: str
    reason: str | None = None
    geometry: str | None = None
    intervals: tuple[tuple[float | None, float | None], ...] = ()
    qualification: str | None = None


@dataclass(frozen=True, slots=True)
class _Qualification:
    """A rendered qualification; ``weakens`` marks one that limits what the result supports."""

    text: str
    weakens: bool = False


def _failure_text(code: str | None, context: Any, metric: str | None) -> str | None:
    """Explain a failure by its registered template, else by the display text its context holds."""
    if code is None:
        return None
    rendered = render_readout_failure(code, context, identity={"metric": metric})
    if rendered is not None:
        return rendered
    display = context.get("display") if hasattr(context, "get") else None
    return display if isinstance(display, str) and display else None


def _failure_message(code: str | None, context: Any, metric: str | None, row) -> str | None:
    message = _failure_text(code, context, metric)
    if message is None and code is not None:
        return f"{code}: {_json(context) or '{}'}"
    if message is None and getattr(row, "unavailable", None) is not None:
        return f"Unavailable: {row.unavailable}"
    return message


def _unscoped_cell(row) -> InterpretedCell:
    failure_code = getattr(row, "failure_code", None)
    failure_context = getattr(row, "failure_context", None)
    # As in a scoped readout, a row marked sampling-unavailable without a failure says why.
    if failure_code is None and getattr(row, "sampling_available", None) is False:
        failure_code = getattr(row, "sampling_reason_code", None)
        failure_context = getattr(row, "sampling_reason_context", None)
    interval_code = unrepresentable_interval_code(row)
    if failure_code is None and interval_code is not None:
        failure_code = interval_code
    failure_message = _failure_message(
        failure_code, failure_context, getattr(row, "metric", None), row
    )
    return InterpretedCell(
        key=CellKey.from_row(row),
        required=False,
        visible=True,
        sampling_available=_has_sampling_result(row),
        point_available=_has_point(row),
        failure_code=failure_code,
        failure_message=failure_message,
        failure_context=failure_context,
        advisories=(),
        posterior_available=getattr(row, "posterior_available", None),
        posterior_reason_code=getattr(row, "posterior_reason_code", None),
        posterior_reason_context=getattr(row, "posterior_reason_context", None),
    )


def _unscoped_group(source, population, control, treatment, rows):
    cells = tuple(_unscoped_cell(row) for row in rows)
    return InterpretedGroup(
        source_snapshot_id=source,
        population=population,
        control_group=control,
        treatment_group=treatment,
        decision_complete=None,
        roster_complete=None,
        roster_source=None,
        integrity_status="unknown",
        integrity_code=None,
        integrity_context=None,
        source_cells=cells,
        required_cells=(),
        available_cells=tuple(cell for cell in cells if cell.available),
        unavailable_cells=tuple(cell for cell in cells if not cell.available),
        hidden_cells=(),
        retained_families=(),
        partial=False,
        advisories=(),
        visible_rows=tuple(rows),
    )


def _interpret_unscoped(visible_rows):
    grouped: dict[tuple[str | None, str | None, str | None, str | None], list[Any]] = {}
    for row in visible_rows:
        key = (
            getattr(row, "source_snapshot_id", None),
            getattr(row, "analysis_population", None),
            getattr(row, "control_group", None),
            getattr(row, "group_id", getattr(row, "treatment_group", None)),
        )
        grouped.setdefault(key, []).append(row)
    groups = tuple(
        _unscoped_group(source, population, control, treatment, rows)
        for (source, population, control, treatment), rows in sorted(
            grouped.items(), key=lambda item: repr(item[0])
        )
    )
    if not groups:
        groups = (
            InterpretedGroup(
                source_snapshot_id=None,
                population=None,
                control_group=None,
                treatment_group=None,
                decision_complete=None,
                roster_complete=None,
                roster_source=None,
                integrity_status="unknown",
                integrity_code=None,
                integrity_context=None,
                source_cells=(),
                required_cells=(),
                available_cells=(),
                unavailable_cells=(),
                hidden_cells=(),
                retained_families=(),
                partial=False,
                advisories=(),
                visible_rows=(),
            ),
        )
    return ReadoutInterpretation(groups, False, False)


def _failure_and_availability(row, record):
    failure = record.failure
    sampling = record.sampling
    if failure is not None:
        failure_code, failure_context = failure.code, failure.context
    elif row is not None and getattr(row, "sampling_available", None) is False:
        failure_code = getattr(row, "failure_code", None) or getattr(
            row, "sampling_reason_code", None
        )
        failure_context = getattr(row, "failure_context", None) or getattr(
            row, "sampling_reason_context", None
        )
    elif (interval := unrepresentable_interval_code(row)) is not None:
        failure_code, failure_context = interval, None
    elif sampling is not None and not sampling.available:
        failure_code, failure_context = sampling.reason_code, sampling.reason_context
    elif row is not None:
        failure_code = getattr(row, "failure_code", None)
        failure_context = getattr(row, "failure_context", None)
    else:
        failure_code = failure_context = None
    sampling_available = (
        False
        if row is not None and getattr(row, "sampling_available", None) is False
        else sampling.available
        if sampling is not None
        else _has_sampling_result(row)
    )
    return failure_code, failure_context, sampling_available


def interpret_readout(rows, metadata: ReadoutMetadata | None) -> ReadoutInterpretation:
    """Interpret retained collection evidence without recomputing inference."""
    visible_rows = tuple(rows)
    if metadata is None:
        return _interpret_unscoped(visible_rows)

    row_by_key: dict[tuple[str, CellKey], Any] = {}
    for row in visible_rows:
        try:
            key = CellKey.from_row(row)
        except (AttributeError, TypeError, ValueError):
            continue
        source = getattr(row, "source_snapshot_id", None)
        if source is not None:
            row_by_key[(source, key)] = row

    record_by_key = {(record.source_snapshot_id, record.cell): record for record in metadata.cells}
    groups: list[InterpretedGroup] = []
    for source_id, source in sorted(metadata.scope.by_source.items()):
        integrity_by_population = {item.analysis_population: item for item in source.integrity}
        roster_by_population = {item.analysis_population: item for item in source.rosters}
        for population in sorted({cell.analysis_population for cell in source.cells}):
            roster = roster_by_population.get(population)
            by_comparison: dict[tuple[str | None, str | None], list[CellKey]] = {}
            for cell in source.cells:
                if cell.analysis_population != population:
                    continue
                treatment = cell.group_id if cell.kind != "contrast" else cell.treatment_group
                row = row_by_key.get((source_id, cell))
                control = (
                    None
                    if _is_daily_mean_cell(cell) or _is_daily_value(row)
                    else (
                        cell.control_group
                        or getattr(row, "control_group", None)
                        or getattr(roster, "control_group", None)
                    )
                )
                by_comparison.setdefault((control, treatment), []).append(cell)
            for (control, treatment), cells in sorted(
                by_comparison.items(), key=lambda item: repr(item[0])
            ):
                integrity = integrity_by_population.get(population)
                required_keys = {cell for cell in source.decision_cells if cell in cells}
                interpreted: list[InterpretedCell] = []
                for cell in cells:
                    record = record_by_key[(source_id, cell)]
                    row = row_by_key.get((source_id, cell))
                    failure_code, failure_context, sampling_available = _failure_and_availability(
                        row, record
                    )
                    failure_message = _failure_message(
                        failure_code, failure_context, cell.metric, row
                    )
                    posterior = record.posterior
                    interpreted.append(
                        InterpretedCell(
                            key=cell,
                            required=cell in required_keys,
                            visible=row is not None,
                            sampling_available=sampling_available,
                            point_available=_has_point(row),
                            failure_code=failure_code,
                            failure_message=failure_message,
                            failure_context=failure_context,
                            advisories=record.advisories,
                            posterior_available=None if posterior is None else posterior.available,
                            posterior_reason_code=None
                            if posterior is None
                            else posterior.reason_code,
                            posterior_reason_context=None
                            if posterior is None
                            else posterior.reason_context,
                        )
                    )
                all_cells = tuple(interpreted)
                required = tuple(item for item in all_cells if item.required)
                available = tuple(item for item in all_cells if item.available)
                unavailable = tuple(item for item in all_cells if not item.available)
                hidden = tuple(item for item in all_cells if not item.visible)
                families = tuple(
                    family
                    for family in metadata.scope.families
                    if family.source_snapshot_id == source_id
                    and family.analysis_population == population
                    and any(member in cells for member in family.members)
                )
                rows_here = tuple(
                    row_by_key[(source_id, cell)]
                    for cell in cells
                    if (source_id, cell) in row_by_key
                )
                advisories = tuple(
                    sorted(
                        {
                            (
                                advisory.code,
                                json.dumps(advisory.context, sort_keys=True, default=str),
                            ): advisory
                            for item in all_cells
                            for advisory in item.advisories
                        }.values(),
                        key=lambda item: (
                            item.code,
                            json.dumps(item.context, sort_keys=True, default=str),
                        ),
                    )
                )
                groups.append(
                    InterpretedGroup(
                        source_snapshot_id=source_id,
                        population=population,
                        control_group=control,
                        treatment_group=treatment,
                        integrity_status="unknown" if integrity is None else integrity.status.value,
                        integrity_code=None if integrity is None else integrity.code,
                        integrity_context=None if integrity is None else integrity.context,
                        decision_complete=(
                            False
                            if any(
                                not item.available
                                and (item.visible or item.failure_code is not None)
                                for item in required
                            )
                            else source.decision_complete_by_population.get(population)
                        ),
                        roster_complete=None if roster is None else roster.complete,
                        roster_source=None if roster is None else roster.source,
                        source_cells=all_cells,
                        required_cells=required,
                        available_cells=available,
                        unavailable_cells=unavailable,
                        hidden_cells=hidden,
                        retained_families=families,
                        partial=metadata.partial,
                        advisories=advisories,
                        visible_rows=rows_here,
                    )
                )
    return ReadoutInterpretation(
        tuple(groups),
        True,
        metadata.partial,
        metadata.coherence,
        any(
            mode == "provider"
            for capture in metadata.captures
            for mode in capture.effective_modes.values()
        )
        or any(mode == "provider" for mode in metadata.effective_modes.values()),
        dict(metadata.effective_modes),
        len(metadata.captures) > 1
        and all(capture.coherence == "captured" for capture in metadata.captures),
    )


def readout_evidence_columns(
    interpretation: ReadoutInterpretation,
    cell_or_row,
    *,
    source_snapshot_id: str | None = None,
) -> dict[str, str | int | bool | None]:
    """Return portable scalar/JSON qualification columns for a source-qualified cell."""
    row = None
    if isinstance(cell_or_row, CellKey):
        cell = cell_or_row
    else:
        row = cell_or_row
        cell = CellKey.from_row(row)
        source_snapshot_id = source_snapshot_id or getattr(row, "source_snapshot_id", None)
    matches = [
        (group, item)
        for group in interpretation.groups
        if source_snapshot_id is None or group.source_snapshot_id == source_snapshot_id
        for item in group.cells_for(cell)
    ]
    if source_snapshot_id is None and len(matches) != 1:
        matches = []
    if matches:
        group, item = matches[0]
        if row is None:
            row = next(
                (
                    candidate
                    for candidate in group.visible_rows
                    if CellKey.from_row(candidate) == cell
                    and (
                        source_snapshot_id is None
                        or getattr(candidate, "source_snapshot_id", None) == source_snapshot_id
                    )
                ),
                None,
            )
        status = getattr(row, "multiplicity_status", None)
        shared = group.json_columns()
        return {
            "coherence": interpretation.coherence,
            "effective_modes": _json(dict(interpretation.effective_modes or {})),
            "provider_owned": interpretation.provider_owned,
            "source_snapshot_id": group.source_snapshot_id,
            "analysis_population": group.population,
            "control_group": group.control_group,
            "treatment_group": group.treatment_group,
            "comparison": (
                None
                if group.treatment_group is None
                else f"{group.treatment_group} vs {group.control_group}"
                if group.control_group is not None
                else f"arm {group.treatment_group}"
            ),
            "integrity_status": group.integrity_status,
            "integrity_code": group.integrity_code,
            "integrity_context": shared["integrity_context"],
            "required_cell_count": len(group.required_cells),
            "available_cell_count": sum(entry.available for entry in group.required_cells),
            "source_cell_count": len(group.source_cells),
            "unavailable_cell_count": len(group.unavailable_cells),
            "hidden_cell_count": len(group.hidden_cells),
            "decision_scope_complete": group.decision_complete,
            "roster_complete": group.roster_complete,
            "roster_source": group.roster_source,
            "sampling_available": item.available,
            "point_available": item.point_available,
            "posterior_available": item.posterior_available,
            "posterior_reason_code": item.posterior_reason_code,
            "posterior_reason_context": _json(item.posterior_reason_context),
            "failure_code": item.failure_code,
            "failure_context": _json(item.failure_context),
            "failure_message": item.failure_message,
            "unavailable_cells": shared["unavailable_cells"],
            "hidden_cells": shared["hidden_cells"],
            "advisories": shared["advisories"],
            "view_partial": group.partial,
            "multiplicity_status": status
            or (
                "unknown"
                if not group.retained_families
                else "adjusted"
                if any(family.family is not None for family in group.retained_families)
                else "exploratory_unadjusted"
            ),
            "retained_family": shared["retained_family"],
        }
    return {
        "coherence": interpretation.coherence,
        "effective_modes": _json(dict(interpretation.effective_modes or {})),
        "provider_owned": interpretation.provider_owned,
        "source_snapshot_id": source_snapshot_id,
        "analysis_population": getattr(row, "analysis_population", None),
        "control_group": getattr(row, "control_group", None),
        "treatment_group": getattr(row, "treatment_group", None) or getattr(row, "group_id", None),
        "comparison": (
            f"{getattr(row, 'treatment_group', None) or getattr(row, 'group_id', None)} vs "
            f"{getattr(row, 'control_group', None)}"
            if getattr(row, "control_group", None) is not None
            else f"arm {getattr(row, 'group_id', None)}"
            if getattr(row, "group_id", None) is not None
            else None
        ),
        "integrity_status": "unknown",
        "integrity_code": None,
        "integrity_context": None,
        "required_cell_count": 0,
        "available_cell_count": 0,
        "source_cell_count": 0,
        "unavailable_cell_count": 0,
        "hidden_cell_count": 0,
        "decision_scope_complete": None,
        "roster_complete": None,
        "roster_source": None,
        "sampling_available": False,
        "point_available": False,
        "posterior_available": None,
        "posterior_reason_code": None,
        "posterior_reason_context": None,
        "failure_code": None,
        "failure_context": None,
        "failure_message": None,
        "unavailable_cells": "[]",
        "hidden_cells": "[]",
        "advisories": "[]",
        "view_partial": interpretation.partial,
        "multiplicity_status": "unknown",
        "retained_family": "[]",
    }


_ROLE_ORDER = {"primary": 0, "guardrail": 1, "secondary": 2}


def _row_display_order(row):
    role = getattr(row, "role", None) or "outcome"
    return (
        _ROLE_ORDER.get(role, 3),
        getattr(row, "metric", ""),
        getattr(row, "group_id", None) or getattr(row, "treatment_group", None) or "",
        getattr(row, "method", ""),
    )


def _is_daily_value(row) -> bool:
    return hasattr(row, "value") and hasattr(row, "ds") and not hasattr(row, "lift")


def _is_daily_mean_cell(cell: CellKey) -> bool:
    return (
        cell.kind in {"arm", "segment"}
        and cell.ds is not None
        and cell.method is None
        and cell.estimand is None
    )


def _row_identity(row) -> tuple[str, ...]:
    details = []
    for attribute, label in (
        ("dimension_value", getattr(row, "dimension", None) or "segment"),
        ("ds", "date"),
        ("method", "method"),
        ("method_role", "method role"),
        ("estimand", "estimand"),
    ):
        value = getattr(row, attribute, None)
        if value is not None:
            details.append(f"{label} {value}")
    if getattr(row, "discovery", None) is not None:
        details.append("selected" if row.discovery else "not selected")
    return tuple(details)


def _group_comparison(group, *, metadata_known: bool, include_dates: bool = False) -> str:
    daily = (
        bool(group.source_cells)
        and all(_is_daily_mean_cell(cell.key) for cell in group.source_cells)
    ) or (bool(group.visible_rows) and all(_is_daily_value(row) for row in group.visible_rows))
    if daily:
        comparison = f"arm {group.treatment_group or 'unknown'}"
        dates = sorted({str(row.ds) for row in group.visible_rows})
        if include_dates and dates:
            comparison += f"; date {', '.join(dates)}"
        return comparison
    if group.control_group is not None and group.treatment_group is not None:
        return f"{group.treatment_group} vs {group.control_group}"
    if group.treatment_group is not None:
        control = (
            "control identity unknown"
            if not metadata_known
            else "control identity unavailable in retained scope"
        )
        return f"treatment {group.treatment_group}; {control}"
    return (
        "comparison unknown"
        if not metadata_known
        else "comparison not represented by retained scope"
    )


def _render_group_label(group, *, metadata_known: bool, show_source: bool) -> str:
    comparison = _group_comparison(group, metadata_known=metadata_known, include_dates=True)
    source = (
        f" [{_display_source(group.source_snapshot_id)}]"
        if show_source and group.source_snapshot_id is not None
        else ""
    )
    return f"{group.population or 'population unknown'} — {comparison}{source}"


def _label_alpha(row, alpha: float) -> Fraction | float:
    """Return the decision budget a confidence label names.

    A sequential row keeps its exact budget: its float rounds below the binary64
    range, and a label must not recover ``1 - alpha`` from that rounding.
    """
    sequential = getattr(row, "sequential_result", None)
    if sequential is None or getattr(row, "inference", None) not in (
        "asymptotic_mean",
        "always_valid",
    ):
        return alpha
    return sequential.decision_alpha


def render_brief_qualification(row, family=None, *, alpha=None) -> str | None:
    """Return compact confidence and inference labels from retained result evidence."""
    labels = []
    estimate = _effect_estimate(row)
    fallback = alpha if alpha is not None else getattr(estimate, "alpha", None)
    display_alpha = None if fallback is None else _label_alpha(row, fallback)
    family_definition = None if family is None else family.family
    procedure = getattr(row, "family_procedure", None) or getattr(
        family_definition, "correction", None
    )
    family_size = getattr(row, "family_size", None)
    if family_size is None and family is not None:
        family_size = len(family.members)
    if display_alpha is not None:
        labels.append(f"{format_coverage(1 - display_alpha, display_alpha)} confidence")
    if family_size is not None:
        procedure_label = _FAMILY_PROCEDURE_LABELS.get(procedure, "family")
        labels.append(f"{family_size}-member {procedure_label}")
    if getattr(getattr(row, "sequential_result", None), "validity_regime", None) == (
        "asymptotic_sequential"
    ):
        labels.append("asymptotic sequential")
    relative_set = getattr(row, "relative_confidence_set", None)
    if relative_set is not None and relative_set.qualification == "working_approximation":
        labels.append("asymptotic joint confidence set")
    return "; ".join(labels) if labels else None


_VIEW_NAMES = {"asof": "as-of"}


def _cell_view(cell) -> str | None:
    """Name the view a cell was read from, for the view qualifier on its readout line."""
    scope = cell.identity.scope
    if scope is None:
        return None
    return _VIEW_NAMES.get(scope.view, scope.view)


def _readout_cell_labels(cells, interpretation: ReadoutInterpretation) -> tuple[str, ...]:
    source_ids = {cell.source_snapshot_id for cell in cells if cell.source_snapshot_id is not None}
    comparisons = {
        (group.source_snapshot_id, CellKey.from_row(row)): (
            group.control_group,
            group.treatment_group,
        )
        for group in interpretation.groups
        for row in group.visible_rows
    }
    varying = _varying_fields(cell.identity.key for cell in cells)
    coordinates = [_cell_coordinates(cell.identity.key, varying) for cell in cells]
    views_by_coordinate: dict[str, set[str]] = {}
    for coordinate, cell in zip(coordinates, cells, strict=True):
        view = _cell_view(cell)
        if view is not None:
            views_by_coordinate.setdefault(coordinate, set()).add(view)
    labels = []
    for cell, label in zip(cells, coordinates, strict=True):
        key = cell.identity.key
        view = _cell_view(cell)
        if view is not None and len(views_by_coordinate[label]) > 1:
            label += f" / view={view}"
        comparison = comparisons.get((cell.source_snapshot_id, key))
        if comparison is not None and all(comparison):
            label += f", comparison={comparison[1]} vs {comparison[0]}"
        if len(source_ids) > 1 and cell.source_snapshot_id is not None:
            label += f", source={_display_source(cell.source_snapshot_id)}"
        labels.append(label)
    return tuple(labels)


def render_readout_brief(cells, interpretation: ReadoutInterpretation) -> tuple[str, ...]:
    """Project cells and retained disclosures into source-qualified brief lines."""
    rows_by_identity = {
        (row.source_snapshot_id, CellKey.from_row(row)): row
        for group in interpretation.groups
        for row in group.visible_rows
    }
    labels = _readout_cell_labels(cells, interpretation)
    lines = []
    for cell, label in zip(cells, labels, strict=True):
        key = cell.identity.key
        status = cell.components["sampling"][0]
        row = rows_by_identity.get((cell.source_snapshot_id, key))
        text = _brief_summary_text(
            cell.summary,
            row,
            label="mean" if cell.row_kind in ("daily_metric", "asof_metric") else "effect",
        )
        text += f"; status={status.state}"
        if status.code is not None:
            text += f"; code={status.code}"
        reasons = tuple(
            dict.fromkeys(
                reason
                for reason in (status.reason, _reason(status.context))
                if reason and reason != "reason unavailable"
            )
        )
        if reasons:
            text += f"; reason={'; '.join(reasons)}"
        if row is not None:
            discovery = getattr(row, "discovery", None)
            if discovery is not None:
                text += "; " + ("selected" if discovery else "not selected")
            selection = _selection_qualification(row)
            if selection is not None:
                text += f"; {selection}"
            qualification = render_brief_qualification(
                row, cell.family, alpha=None if cell.summary is None else cell.summary.alpha
            )
            if qualification is not None:
                text += f"; {qualification}"
            # The label already names its restriction; `population=` in the cell label is the
            # assigned or triggered analysis population.
            restriction = getattr(row, "population", None)
            if restriction is not None:
                text += f"; {restriction}"
        lines.append(f"{label}: {text}")

    lines.extend(
        _marked(item)
        for item in (
            *_brief_disclosure_lines(interpretation),
            *_readout_qualifications(interpretation),
        )
    )
    for group in interpretation.groups:
        integrity = _render_integrity_disclosure(group)
        if integrity is not None:
            weakens = group.integrity_status == "failed"
            lines.append(_marked(_Qualification(integrity, weakens=weakens)))
    return tuple(lines)


def _marked(item: _Qualification) -> str:
    return f"Warning: {item.text}" if item.weakens else item.text


def _brief_summary_text(summary, row, *, label: str = "effect") -> str:
    if summary is None:
        return "unavailable"
    shown = "; ".join(
        text for text in (_effect_text(summary, label=label), _confidence_set_text(summary)) if text
    )
    details = [summary.value_scale]
    if summary.alpha is not None:
        budget = _label_alpha(row, summary.alpha)
        details.append(f"{format_coverage(1 - budget, budget)} confidence")
    details.extend(text for text in (summary.reason, summary.qualification) if text is not None)
    return f"{shown or label + ' unavailable'} ({', '.join(details)})"


def _brief_disclosure_lines(interpretation: ReadoutInterpretation) -> tuple[_Qualification, ...]:
    """Name each disclosure code once per comparison; every disclosure weakens the claim."""
    source_ids = {group.source_snapshot_id for group in interpretation.groups}
    lines = []
    for group in interpretation.groups:
        warning_codes = {
            cell.failure_code
            for cell in (*group.hidden_cells, *group.unavailable_cells)
            if cell.failure_code is not None
        }
        required_keys = {cell.key for cell in group.required_cells}
        warning_codes.update(
            f"readout.hidden_required_cell:{cell.key.metric}"
            for cell in group.hidden_cells
            if cell.key in required_keys
        )
        if group.integrity_status not in {"not_rejected", "not_applicable"}:
            warning_codes.add(f"integrity.{group.integrity_status}")
        warning_codes.update(advisory.code for advisory in group.advisories)
        if group.partial:
            warning_codes.add("readout.partial_view")
        qualifications = []
        if len(source_ids) > 1 and group.source_snapshot_id is not None:
            qualifications.append(f"source={_display_source(group.source_snapshot_id)}")
        if group.control_group is not None and group.treatment_group is not None:
            qualifications.append(f"comparison={group.treatment_group} vs {group.control_group}")
        suffix = "" if not qualifications else f" ({'; '.join(qualifications)})"
        lines.extend(
            _Qualification(f"{code}{suffix}", weakens=True) for code in sorted(warning_codes)
        )
    if not interpretation.groups and not interpretation.metadata_known:
        lines.append(_Qualification("integrity.unknown", weakens=True))
    if interpretation.partial and not any(group.partial for group in interpretation.groups):
        lines.append(_Qualification("readout.partial_view", weakens=True))
    return tuple(lines)


def _coherence_qualifications(
    interpretation: ReadoutInterpretation, *, include_uniform_capture: bool = False
) -> tuple[_Qualification, ...]:
    """Qualify evidence coherence; one uniform capture is the default guarantee and is
    stated only where every disclosure is listed. Live or provider evidence weakens the claim."""
    modes = interpretation.effective_modes or {}
    uniform_capture = (
        interpretation.coherence == "captured"
        and not interpretation.independently_captured
        and not interpretation.provider_owned
        and all(mode == "captured" for mode in modes.values())
    )
    if uniform_capture and not include_uniform_capture:
        return ()
    qualifications = []
    if interpretation.independently_captured:
        qualifications.append(
            _Qualification("Coherence: captured independently per result family.")
        )
    else:
        if interpretation.provider_owned:
            qualifications.append(
                _Qualification(
                    "Coherence: provider-owned; the kernel does not pin a snapshot.", weakens=True
                )
            )
        if interpretation.coherence == "live":
            qualifications.append(
                _Qualification("Coherence: live; no pinned snapshot is guaranteed.", weakens=True)
            )
        elif interpretation.coherence == "captured" and not interpretation.provider_owned:
            qualifications.append(_Qualification("Coherence: captured."))
    if modes:
        listed = ", ".join(f"{source}={mode}" for source, mode in sorted(modes.items()))
        qualifications.append(
            _Qualification(
                f"Effective evidence modes: {listed}",
                weakens=any(mode != "captured" for mode in modes.values()),
            )
        )
    return tuple(qualifications)


def render_readout_text(interpretation: ReadoutInterpretation) -> str:
    """Render metric evidence first, followed by relevant qualifications."""
    lines = [item.text for item in _coherence_qualifications(interpretation)]
    if not interpretation.groups:
        lines.append("Scope retained; no source-qualified cells recorded.")
        return "\n".join(lines)
    show_source = len({group.source_snapshot_id for group in interpretation.groups}) > 1
    varying = _varying_fields(
        cell.key for group in interpretation.groups for cell in group.source_cells
    )
    for group in interpretation.groups:
        lines.append(
            _render_group_label(
                group,
                metadata_known=interpretation.metadata_known,
                show_source=show_source,
            )
        )
        visible_rows = sorted(group.visible_rows, key=_row_display_order)
        lines.extend(_render_group_rows(group, visible_rows))
        lines.extend(_render_group_scope(group, visible_rows, varying))
    return "\n".join(lines)


def _render_integrity_disclosure(group) -> str | None:
    if group.integrity_status == "failed":
        return f"Integrity: failed ({group.integrity_code or 'mismatch'})."
    if group.integrity_status == "not_rejected":
        return "Integrity: not_rejected — no detected mismatch; not proof of valid randomization."
    if (
        group.integrity_status == "not_checked_missing_declaration"
        and group.integrity_code == "integrity.allocation_missing_or_nonconstant"
    ):
        return (
            "SRM not checked; declare allocation={...} and "
            'allocation_scheme="independent" on Randomized or Encouragement.'
        )
    if (
        group.integrity_status == "not_checked_missing_declaration"
        and group.integrity_code == "integrity.allocation_scheme_missing"
    ):
        return (
            'SRM not checked; declare allocation_scheme="independent" on '
            "Randomized or Encouragement; it must describe how units were actually assigned."
        )
    if group.integrity_status == "not_checked_missing_declaration":
        reason = group.integrity_code or _reason(group.integrity_context)
        return (
            f"SRM not checked ({reason}); declare allocation={{...}} and "
            'allocation_scheme="independent" matching the assignment actually used.'
        )
    if group.integrity_code == "integrity.triggered_population_not_checked":
        return (
            "SRM not checked on the triggered population; post-trigger counts cannot "
            "validate assignment. Check the assigned population instead."
        )
    if group.integrity_status == "not_checked_missing_counts":
        return "SRM not checked; assignment counts are not recorded."
    if group.integrity_status == "unsupported_assignment":
        return "SRM not run for this assignment design."
    if group.integrity_status.startswith("not_checked"):
        reason = group.integrity_code or group.integrity_status
        return f"SRM not checked ({reason})."
    return None


def _render_group_scope(group, visible_rows, varying: frozenset[str]) -> list[str]:
    lines = []
    integrity = _render_integrity_disclosure(group)
    if integrity is not None:
        lines.append(integrity)
    if group.partial:
        lines.append("View: partial; do not treat visible cells as a complete decision.")
    if group.decision_complete is False:
        lines.append("Decision scope completeness: incomplete.")
    if group.roster_complete is False:
        lines.append("Population roster completeness: incomplete.")
    if group.required_cells:
        required_available = sum(item.available for item in group.required_cells)
        if required_available < len(group.required_cells):
            lines.append(
                f"Required cells: {len(group.required_cells)}; available: {required_available}."
            )
    for item in group.unavailable_cells:
        if item.visible:
            lines.append(
                f"Unavailable {_cell_coordinates(item.key, varying)}: "
                f"{item.failure_message or item.failure_code or 'reason unavailable'}"
            )
    for item in group.hidden_cells:
        if item.failure_message:
            lines.append(f"Cell {item.key.metric} hidden by filter; {item.failure_message}")
        else:
            lines.append(f"Cell {item.key.metric} hidden by filter.")
    families_by_id = {family.family_id: family for family in group.retained_families}
    multiplicity = set()
    for row in visible_rows:
        role = getattr(row, "role", None) or "outcome"
        family = families_by_id.get(getattr(row, "family_id", None))
        status = getattr(row, "multiplicity_status", None)
        if status is None and family is not None:
            status = "adjusted" if family.family is not None else "exploratory_unadjusted"
        if status is not None or family is not None:
            multiplicity.add(
                (role, status or "unknown", "retained scope" if family is None else family.name)
            )
    for role, status, family_name in sorted(
        multiplicity, key=lambda item: (_ROLE_ORDER.get(item[0], 3), item[2], item[1])
    ):
        lines.append(f"Multiplicity ({role}): {status}; family {family_name}.")
    if not multiplicity and group.retained_families:
        labels = sorted({family.name for family in group.retained_families})
        lines.append(f"Multiplicity: retained scope; family {', '.join(labels)}.")
    for advisory in group.advisories:
        lines.append(f"Advisory {advisory.code}: {advisory.message}")
    return lines


def _render_group_rows(group, visible_rows) -> list[str]:
    lines = []
    advisory_codes = {item.code for item in group.advisories}
    cells_by_key = {item.key: item for item in group.source_cells}
    methods_by_metric: dict[str, set[tuple[str | None, str | None]]] = {}
    for row in visible_rows:
        methods_by_metric.setdefault(row.metric, set()).add(
            (getattr(row, "method", None), getattr(row, "method_role", None))
        )
    for row in visible_rows:
        if not _is_daily_value(row):
            lines.append(
                _decision_line(
                    row,
                    control_group=group.control_group,
                    treatment_group=group.treatment_group,
                )
            )
        if getattr(row, "posterior_available", False) is True:
            posterior_estimate = getattr(row, "posterior_estimate", None)
            relative = (
                not hasattr(row, "control_group")
                and getattr(row, "value_scale", "relative") == "relative"
            )
            estimate = (
                _number_text(posterior_estimate, percent=True)
                if relative and posterior_estimate is not None
                else repr(posterior_estimate)
            )
            operation = (
                "chance_to_beat" if row_favorable_side(row) is None else "chance_to_beat_favorable"
            )
            query = _project_posterior_query(row, operation=operation, parameters={})
            chance = (
                f"{operation}={query.value!r}"
                if query.code is None
                else f"{operation} unavailable {query.code}: {_reason(query.context)}"
            )
            lines.append(f"{row.metric} posterior: estimate={estimate}; {chance}")
        cell = cells_by_key.get(CellKey.from_row(row))
        if cell is not None and cell.posterior_available is False:
            lines.append(
                f"{row.metric} posterior unavailable {cell.posterior_reason_code}: "
                f"{_reason(cell.posterior_reason_context)}"
            )
        if getattr(row, "note", None) and not any(code in row.note for code in advisory_codes):
            lines.append(f"{row.metric} qualification: {row.note}")
        selection_qualification = _selection_qualification(row)
        if selection_qualification is not None:
            lines.append(f"{row.metric} selection qualification: {selection_qualification}.")
        lines.extend(
            _render_effect(
                row,
                qualify_method=len(methods_by_metric[row.metric]) > 1,
            )
        )
        identity = _row_identity(row)
        if identity:
            lines.append(f"{row.metric} result identity: {'; '.join(identity)}.")
        if getattr(row, "role", None) == "secondary":
            discovery = getattr(row, "discovery", None)
            selection = (
                "selected"
                if discovery is True
                else "not selected"
                if discovery is False
                else "not recorded"
            )
            lines.append(f"{row.metric} selection: {selection}; separate from interval evidence.")
    return lines


def _decision_line(row, *, control_group: str | None, treatment_group: str | None) -> str:
    projection = project_effect(row)
    control = control_group if control_group is not None else "control identity unknown"
    treatment = treatment_group if treatment_group is not None else "treatment identity unknown"
    parts = [f"{row.metric}: {control} → {treatment}"]
    for name, label in (
        ("n_control", "n control"),
        ("n_treat", "n treatment"),
        ("mean_control", "mean control"),
        ("mean_treat", "mean treatment"),
    ):
        value = getattr(row, name, None)
        if value is not None:
            parts.append(f"{label}={value:.6g}" if name.startswith("mean_") else f"{label}={value}")
    effect = _effect_text(projection)
    if effect is not None:
        parts.append(effect)
    if projection.qualification is not None:
        parts.append(f"scale qualification={projection.qualification}")
    estimand = getattr(row, "estimand", None)
    if estimand is not None:
        parts.append(f"estimand={estimand}")
    dimension = getattr(row, "dimension", None)
    dimension_value = getattr(row, "dimension_value", None)
    if dimension is not None and dimension_value is not None:
        parts.append(f"{dimension}={dimension_value}")
    if hasattr(row, "control_group") and hasattr(row, "estimate"):
        verdict = contrast_stat_sig(row)
    else:
        verdict = row_verdict(row)
    parts.append(f"stat_sig={verdict if verdict is not None else 'unavailable'}")
    return "; ".join(parts)


def _effect_text(projection: EffectEstimate, *, label: str = "effect") -> str | None:
    """Format a retained point and contiguous interval, relative values in percent."""
    if projection.point is None:
        return None
    percent = projection.value_scale == "relative"
    text = f"{label}={_number_text(projection.point, percent=percent)}"
    intervals = projection.intervals
    if len(intervals) == 1:
        lower, upper = intervals[0]
        text += f" {_bounds_text(lower, upper, percent=percent)}"
    elif not intervals and (projection.lower is not None or projection.upper is not None):
        text += f" {_bounds_text(projection.lower, projection.upper, percent=percent)}"
    return text


def _confidence_set_text(projection: EffectEstimate) -> str | None:
    """Format a retained confidence set and its geometry when no point interval shows it."""
    if projection.point is not None and (
        projection.lower is not None or projection.upper is not None
    ):
        return None
    intervals = projection.intervals or (
        ((projection.lower, projection.upper),)
        if projection.lower is not None or projection.upper is not None
        else ()
    )
    if not intervals and projection.geometry in (None, "unavailable"):
        return None
    percent = projection.value_scale == "relative"
    pieces = " ∪ ".join(_bounds_text(low, high, percent=percent) for low, high in intervals)
    text = f"set={pieces}" if intervals else "set=∅"
    return text if projection.geometry is None else f"{text} ({projection.geometry})"


def _retained_set_text(row, value_scale: str) -> str | None:
    """Format a set whose bounds cannot show it: every value, none, or typed endpoints.

    An unavailable sequential set is also stored as the whole line; it is not named here.
    """
    sequential = getattr(row, "sequential_result", None)
    if sequential is not None:
        status = sequential.bounds.status
        return (
            "set=all values"
            if status in ("full", "full-domain")
            else "set=empty"
            if status == "empty"
            else None
        )
    typed = getattr(row, "confidence_set", None)
    if typed is not None:
        interval = typed.additive if value_scale == "absolute" else typed.relative
        lower, upper = interval.lower, interval.upper
        if lower.status == upper.status == "unbounded":
            return "set=all values"
        percent = value_scale == "relative"
        return "set=" + interval_text(
            _endpoint_text(lower, percent=percent), _endpoint_text(upper, percent=percent)
        )
    relative = getattr(row, "relative_confidence_set", None)
    if relative is not None and getattr(row, "value_scale", "relative") == "relative":
        return (
            "set=all values"
            if relative.geometry == "all_real"
            else "set=empty"
            if relative.geometry == "empty"
            else None
        )
    return None


def _retained_unavailable_reason(row) -> str | None:
    """Return why a row with no point keeps no usable confidence set; None when it keeps either."""
    if row is None or _has_point(row) or getattr(row, "failure_code", None) is not None:
        return None
    if any(
        getattr(row, name, None) is not None
        for name in ("binomial_set", "confidence_set", "abs_diff", "abs_lb", "abs_ub")
    ):
        return None
    reasons = []
    sequential = getattr(row, "sequential_result", None)
    if sequential is not None:
        if getattr(sequential.bounds, "available", True):
            return None
        reasons.append(sequential.bounds.reason)
    relative = getattr(row, "relative_confidence_set", None)
    if relative is not None:
        if relative.geometry != "unavailable":
            return None
        reasons.append(relative.reason)
    if not reasons:
        return None
    return next((reason for reason in reasons if reason), "confidence set unavailable")


def _display_source(source_id: str | None) -> str | None:
    if source_id is None:
        return None
    prefix, separator, digest = source_id.partition(":")
    if not separator:
        return source_id[:12]
    return f"{prefix}:{digest[:12]}"


def render_readout_qualifications(interpretation: ReadoutInterpretation) -> tuple[str, ...]:
    """Return compact, source-attributed qualifications for a rendered table header."""
    return tuple(item.text for item in _readout_qualifications(interpretation))


def _readout_qualifications(interpretation: ReadoutInterpretation) -> tuple[_Qualification, ...]:
    """Qualify each comparison; rejected integrity and incomplete or partial scope weaken it."""
    if not interpretation.groups:
        return (
            *_coherence_qualifications(interpretation, include_uniform_capture=True),
            _Qualification("Scope and integrity unknown."),
        )
    comparisons = [
        _group_comparison(group, metadata_known=interpretation.metadata_known)
        for group in interpretation.groups
    ]
    attribution_count = len(
        {
            (group.population, group.source_snapshot_id, comparison)
            for group, comparison in zip(interpretation.groups, comparisons, strict=True)
        }
    )
    repeat_attribution = attribution_count > 1
    bullets: list[_Qualification] = []
    for group, comparison in zip(interpretation.groups, comparisons, strict=True):
        attribution = [
            value
            for value in (
                group.population,
                _display_source(group.source_snapshot_id),
                comparison if repeat_attribution else None,
            )
            if value
        ]
        suffix = "" if not attribution else f" [{', '.join(attribution)}]"

        def add_bullet(text: str, *, weakens: bool = False, group_suffix: str = suffix) -> None:
            attribution_suffix = group_suffix if repeat_attribution or not bullets else ""
            bullets.append(_Qualification(text + attribution_suffix, weakens=weakens))

        add_bullet(f"Comparison: {comparison}")
        integrity = f"Integrity: {group.integrity_status}"
        if group.integrity_code:
            integrity += f" ({group.integrity_code})"
        if group.integrity_status == "not_rejected":
            integrity += "; no detected mismatch, not proof of valid randomization"
        add_bullet(integrity, weakens=group.integrity_status == "failed")
        decision = (
            "unknown"
            if group.decision_complete is None
            else "complete"
            if group.decision_complete
            else "incomplete"
        )
        roster = (
            "unknown"
            if group.roster_complete is None
            else "complete"
            if group.roster_complete
            else "incomplete"
        )
        if group.roster_source:
            roster += f" ({group.roster_source})"
        counts = ""
        if group.required_cells:
            required_available = sum(item.available for item in group.required_cells)
            counts = (
                f"; Required cells: {len(group.required_cells)}; "
                f"available: {required_available}; hidden: {len(group.hidden_cells)}; "
                f"unavailable: {len(group.unavailable_cells)}"
            )
        add_bullet(
            f"Scope: decision {decision}; roster {roster}"
            f"{'; partial view' if group.partial else ''}{counts}",
            weakens=group.decision_complete is False
            or group.roster_complete is False
            or group.partial,
        )
        for item in group.unavailable_cells:
            if not item.visible:
                continue
            identity = _cell_label(item.key)
            reason = item.failure_message or item.failure_code or "reason unavailable"
            add_bullet(f"Unavailable {identity}: {reason}")
        for item in group.hidden_cells:
            identity = _cell_label(item.key)
            reason = item.failure_message or (
                "availability unknown" if not item.available else "result retained in scope"
            )
            add_bullet(f"Hidden by filter {identity}: {reason}")
        family_by_id = {family.family_id: family for family in group.retained_families}
        multiplicity = set()
        for row in group.visible_rows:
            role = getattr(row, "role", None) or "outcome"
            family = family_by_id.get(getattr(row, "family_id", None))
            status = getattr(row, "multiplicity_status", None)
            if status is None and family is not None:
                status = "adjusted" if family.family is not None else "exploratory_unadjusted"
            if status is not None or family is not None:
                multiplicity.add(
                    (role, status or "unknown", "retained scope" if family is None else family.name)
                )
        if multiplicity:
            for role, status, family_name in sorted(
                multiplicity,
                key=lambda item: (_ROLE_ORDER.get(item[0], 3), item[2], item[1]),
            ):
                add_bullet(f"Multiplicity ({role}): {status}; family {family_name}")
        elif group.retained_families:
            family_names = ", ".join(sorted({family.name for family in group.retained_families}))
            add_bullet(f"Multiplicity: retained scope; family {family_names}")
        for advisory in group.advisories:
            context = _json(advisory.context)
            detail = "" if not context else f"; context {context}"
            add_bullet(f"Advisory {advisory.code}: {advisory.message}{detail}")
        cells_by_key = {item.key: item for item in group.source_cells}
        advisory_codes = {advisory.code for advisory in group.advisories}
        for row in group.visible_rows:
            cell = cells_by_key.get(CellKey.from_row(row))
            if cell is not None and cell.posterior_available is False:
                add_bullet(
                    f"Posterior unavailable {cell.posterior_reason_code}: "
                    f"{_reason(cell.posterior_reason_context)}"
                )
            note = getattr(row, "note", None)
            if note and not any(code in note for code in advisory_codes):
                add_bullet(f"Qualification: {note}")
    return (*_coherence_qualifications(interpretation, include_uniform_capture=True), *bullets)


def _cell_label(cell: CellKey) -> str:
    parts = [cell.metric]
    if cell.kind == "contrast":
        if cell.control_group is not None:
            parts.append(f"control={cell.control_group}")
        if cell.treatment_group is not None:
            parts.append(f"treatment={cell.treatment_group}")
    elif cell.group_id is not None:
        parts.append(f"arm={cell.group_id}")
    if cell.dimension is not None:
        parts.append(f"dimension={cell.dimension}")
    if cell.dimension_value is not None:
        parts.append(f"segment={cell.dimension_value}")
    for attribute, label in (
        (cell.method, "method"),
        (cell.method_role, "role"),
        (cell.estimand, "estimand"),
        (cell.analysis_population, "population"),
        (cell.value_scale, "scale"),
        (cell.inference, "inference"),
        (cell.alternative, "alternative"),
        (cell.ds, "date"),
        (cell.ds_basis, "date basis"),
    ):
        if attribute is not None:
            parts.append(f"{label}={attribute}")
    return " / ".join(parts)


# Coordinates a cell label shows only when they take several values among the labelled cells.
_VARYING_COORDINATES = (
    ("method", "method"),
    ("method_role", "role"),
    ("estimand", "estimand"),
    ("aggregation", "aggregation"),
    ("analysis_population", "population"),
    ("value_scale", "scale"),
    ("inference", "inference"),
    ("alternative", "alternative"),
    ("source", "source"),
    ("ds_basis", "date basis"),
)


def _varying_fields(keys) -> frozenset[str]:
    """Return the optional coordinates that take more than one value among ``keys``."""
    keys = tuple(keys)
    return frozenset(
        name for name, _ in _VARYING_COORDINATES if len({getattr(key, name) for key in keys}) > 1
    )


def _cell_coordinates(key: CellKey, varying: frozenset[str]) -> str:
    """Label a cell by metric, arm, segment and day, plus the coordinates in ``varying``.

    With ``varying`` from ``_varying_fields`` over every labelled cell, distinct keys
    get distinct labels and coordinates shared by all of them are omitted.
    """
    parts = [key.metric]
    if key.kind == "contrast":
        parts.append(f"control={key.control_group}")
        parts.append(f"treatment={key.treatment_group}")
    elif key.group_id is not None:
        parts.append(f"arm={key.group_id}")
    if key.dimension_value is not None:
        parts.append(f"{key.dimension or 'segment'}={key.dimension_value}")
    if key.ds is not None:
        parts.append(f"date={key.ds}")
    for name, label in _VARYING_COORDINATES:
        value = getattr(key, name)
        if name in varying and value is not None:
            parts.append(f"{label}={value}")
    return " / ".join(parts)


def _retained_intervals(row, estimate, scale: str):
    """Return ``(intervals, level, alpha)`` from the carrier that retained the interval."""
    if (
        getattr(row, "failure_code", None) is not None
        or getattr(row, "sampling_available", None) is False
    ):
        return (), None, None
    sequential = getattr(row, "sequential_result", None)
    if sequential is not None:
        bounds = sequential.bounds
        if bounds.status == "unavailable":
            return (), None, None
        components = getattr(bounds, "components", None)
        ratio_intervals = (
            tuple((component.lower, component.upper) for component in components)
            if components is not None
            else ((bounds.lower, bounds.upper),)
        )
        return (
            tuple(
                (
                    None if lower is None else lower - 1,
                    None if upper is None else upper - 1,
                )
                for lower, upper in ratio_intervals
            ),
            getattr(bounds, "level", None),
            bounds.alpha,
        )
    confidence_set = getattr(row, "confidence_set", None)
    if confidence_set is not None:
        interval = getattr(confidence_set, "additive" if scale == "absolute" else "relative", None)
        if interval is not None:
            lower = interval.lower
            upper = interval.upper
            level = getattr(confidence_set, "level", None)
            alpha = getattr(confidence_set, "alpha", None)
            if (
                getattr(lower, "status", None) == "undefined"
                or getattr(upper, "status", None) == "undefined"
            ):
                return (), level, alpha
            return (
                (
                    (
                        getattr(lower, "value", None)
                        if getattr(lower, "status", None) == "finite"
                        else None,
                        getattr(upper, "value", None)
                        if getattr(upper, "status", None) == "finite"
                        else None,
                    ),
                ),
                level,
                alpha,
            )
    level = getattr(estimate, "level", None)
    alpha = getattr(estimate, "alpha", None)
    if scale == "absolute":
        if hasattr(row, "control_group"):
            if estimate is None or (estimate.lb is None and estimate.ub is None):
                return (), level, alpha
            return ((estimate.lb, estimate.ub),), level, alpha
        if getattr(row, "null_abs", None) is not None:
            lower = getattr(row, "abs_lb", None)
            upper = getattr(row, "abs_ub", None)
        elif estimate is not None:
            lower, upper = estimate.lb, estimate.ub
        else:
            lower = upper = None
        if lower is None and upper is None:
            return (), level, alpha
        return ((lower, upper),), level, alpha
    relative_set = getattr(row, "relative_confidence_set", None)
    if relative_set is not None:
        return (
            tuple(relative_set.intervals),
            getattr(relative_set, "level", None),
            getattr(relative_set, "alpha", None),
        )
    binomial = getattr(row, "binomial_set", None)
    if binomial is not None:
        return ((binomial.lower, binomial.upper),), binomial.level, binomial.alpha
    if estimate is None or (estimate.lb is None and estimate.ub is None):
        return (), None, None
    return ((estimate.lb, estimate.ub),), level, alpha


def _adverse_rejection(row, direction_side) -> bool:
    """Whether a rejection lies on the side its metric does not declare favorable."""
    favorable = row_favorable_side(row)
    return (
        favorable is not None
        and direction_side in ("greater", "less")
        and direction_side != favorable
    )


def _control_reversed(row, direction_side, *, contrast: bool) -> bool:
    """Whether a negative control turned the ratio's rejection side into the metric's side.

    Only a relative row's metric side can differ from its ratio side, and only by the sign
    of the control; a contrast decides on its own side.
    """
    if contrast or direction_side not in ("greater", "less"):
        return False
    ratio_side = row_rejection_side(row)
    return ratio_side in ("greater", "less") and ratio_side != direction_side


def _ratio_directions(intervals, *, reversed_control: bool) -> set[str]:
    """The directions the ratio-scale intervals establish against zero, on the metric's scale."""
    directions = set()
    for lower, upper in intervals:
        if lower is not None and lower > 0:
            directions.add("increase")
        elif upper is not None and upper < 0:
            directions.add("decrease")
        else:
            directions.add("undetermined")
    if reversed_control:
        flipped = {"increase": "decrease", "decrease": "increase"}
        directions = {flipped.get(direction, direction) for direction in directions}
    return directions


def negative_control_reverses(row) -> bool:
    """Whether a negative control flipped a relative row's metric-scale rejection side."""
    contrast = hasattr(row, "control_group")
    return _control_reversed(row, row_metric_side(row), contrast=contrast)


def _interval_interpretation(row, estimate, scale: str, *, contrast: bool):
    null_abs = getattr(row, "null_abs", None)
    null_lift = getattr(row, "null_lift", None)
    absolute_native = scale == "absolute" and null_abs is None
    null = null_abs if null_abs is not None else 0 if absolute_native or contrast else null_lift
    alternative = getattr(row, "alternative", None)
    if null is None or alternative is None:
        return None
    intervals, level, alpha = _retained_intervals(row, estimate, scale)
    if not intervals:
        if null_abs is not None:
            return "Interpretation: unavailable; the additive interval is not retained."
        return None
    contains_null = any(
        (lower is None or lower <= null) and (upper is None or null <= upper)
        for lower, upper in intervals
    )
    # A contrast decides on its own verdict and side: an envelope's outward-rounded
    # interval can still reach the null its p-value rejects.
    rejection_side = contrast_rejection_side(row) if contrast else None
    # A relative row's direction follows the metric's own preference order; its ratio-scale
    # side can point the other way under a negative control.
    direction_side = rejection_side if contrast else row_metric_side(row)
    # A negative control reverses the ratio's sign: the metric's null is then the negation of
    # the ratio null, and the ratio-scale interval points the other way.
    reversed_control = _control_reversed(row, direction_side, contrast=contrast)
    metric_null = -null if reversed_control else null
    sequential_result = getattr(row, "sequential_result", None)
    if sequential_result is not None and not sequential_result.rejects():
        return (
            "Interpretation: does not reject; the retained sequential procedure has not rejected."
        )
    verdict = rejection_side is not None if contrast else getattr(row, "stat_sig", None)
    if sequential_result is None and verdict is False and not contains_null:
        return (
            "Interpretation: does not reject; the retained statistical verdict "
            "does not support an inferential claim."
        )
    if contains_null and rejection_side is None:
        return "Interpretation: does not reject; inconclusive, not evidence of no effect."
    level_note = "" if level is None else f" at {format_coverage(level, alpha)} confidence"
    adverse_side = _adverse_rejection(row, direction_side)
    if contains_null:
        # Only a contrast that rejects on its p-value gets here; its bounds do not exclude
        # the null, so the outcome is stated as the rejection, never as an exclusion.
        tested = "zero" if null == 0 else "the null"
        margin = "" if null == 0 else (" on the adverse side" if adverse_side else " (margin met)")
        outcome = (
            f"rejects {tested}{level_note}{margin}; the displayed interval is rounded outward "
            f"and still includes {tested}"
        )
    elif null == 0:
        outcome = f"excludes zero{level_note}"
    elif adverse_side:
        outcome = f"rejects the null{level_note} on the adverse side"
    else:
        outcome = f"rejects the null{level_note} (margin met)"

    alternative_direction = {"greater": "increase", "less": "decrease"}.get(alternative)
    if alternative_direction is not None and direction_side is None:
        sides = []
        for lower, upper in intervals:
            if lower is not None and lower > null:
                sides.append("above")
            elif upper is not None and upper < null:
                sides.append("below")
            else:
                sides.append("contains")
        supported_side = "above" if alternative_direction == "increase" else "below"
        if not all(side == supported_side for side in sides):
            if set(sides) == {"above", "below"}:
                return (
                    "Interpretation: confidence set spans both sides of the tested null; "
                    "effect direction not established."
                )
            opposite_side = "below" if supported_side == "above" else "above"
            return (
                f"Interpretation: does not support the declared alternative; "
                f"interval lies entirely {opposite_side} the tested null."
            )
    elif alternative_direction is not None and not contrast and direction_side == "split":
        return (
            "Interpretation: confidence set spans both sides of the tested null; "
            "effect direction not established."
        )

    zero_directions = _ratio_directions(intervals, reversed_control=reversed_control)
    # A rejection above a null at or above zero establishes an increase, and below one at
    # or below zero a decrease, whatever the displayed interval shows.
    if direction_side == "greater" and metric_null >= 0:
        zero_directions = {"increase"}
    elif direction_side == "less" and metric_null <= 0:
        zero_directions = {"decrease"}
    elif not contrast and direction_side == "split":
        zero_directions = {"undetermined"}
    if zero_directions == {"increase"}:
        direction_note = "effect direction supported (increase)"
    elif zero_directions == {"decrease"}:
        direction_note = "effect direction supported (decrease)"
    else:
        direction_note = "effect direction not established"
    return f"Interpretation: {outcome}; {direction_note}."


def _effect_estimate(row):
    """Additive estimate for a contrast; otherwise the lift, falling back to the estimate."""
    if hasattr(row, "control_group"):
        return getattr(row, "estimate", None)
    return getattr(row, "lift", None) or getattr(row, "estimate", None)


def _percent_lift_sentence(row) -> str | None:
    """State a contrast's percent lift, with its interval when one is retained."""
    lift = row.lift
    if lift is None:
        return None
    point = f"{lift.value:.1%}"
    if lift.lb is None and lift.ub is None:
        sentence = f"Percent lift {point}; no interval retained."
    else:
        level = format_coverage(lift.level, lift.alpha)
        if lift.lb is None:
            sentence = f"Percent lift {point}; {level} interval up to {lift.ub:.1%}."
        elif lift.ub is None:
            sentence = f"Percent lift {point}; {level} interval from {lift.lb:.1%} upward."
        else:
            sentence = f"Percent lift {point}; {level} interval {lift.lb:.1%} to {lift.ub:.1%}."
    if row.null_abs:
        sentence += f" Additive null {row.null_abs:.6g} is tested on the additive scale."
    return sentence


def render_effect_interpretation(row) -> str | None:
    """Render a restrained interpretation from a row's retained interval and null."""
    if hasattr(row, "value") and not hasattr(row, "lift") and not hasattr(row, "estimate"):
        return None
    contrast = hasattr(row, "control_group")
    scale = (
        "absolute"
        if contrast
        or getattr(row, "null_abs", None) is not None
        or getattr(row, "value_scale", "relative") == "absolute"
        else "relative"
    )
    estimate = _effect_estimate(row)
    interpretation = _interval_interpretation(row, estimate, scale, contrast=contrast)
    if (
        interpretation is not None
        and getattr(row, "sequential_result", None) is None
        and bool(getattr(row, "low_reliability", False))
    ):
        interpretation = f"{interpretation} {LOW_RELIABILITY_CAVEAT}"
    percent = _percent_lift_sentence(row) if contrast else None
    if interpretation is None:
        return percent
    if percent is None:
        return interpretation
    return f"{interpretation} {percent}"


def _reason(context):
    # An empty mapping records no reason, like a missing one.
    if not context:
        return "reason unavailable"
    if hasattr(context, "get"):
        return str(context.get("reason", context.get("display", context)))
    return str(context)


def _json(value):
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    elif hasattr(value, "items"):
        value = {key: _jsonable(item) for key, item in value.items()}
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))


def _jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "items"):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _sequential_lift_bound(value, *, lower: bool) -> float | None:
    if value is None:
        return None
    exact = Fraction(value) - 1
    try:
        result = float(exact)
    except OverflowError:
        return None
    if not math.isfinite(result):
        return None
    if (lower and Fraction(result) > exact) or (not lower and Fraction(result) < exact):
        result = math.nextafter(result, -math.inf if lower else math.inf)
    return result if math.isfinite(result) else None


def project_effect(row) -> EffectEstimate:
    """Choose one retained estimate on the row's requested scale."""
    sequential = (
        row.require_asymptotic_sequential_result()
        if getattr(row, "inference", None) == "asymptotic_mean"
        and getattr(row, "sequential_result", None) is not None
        and hasattr(row, "require_asymptotic_sequential_result")
        else None
    )
    if sequential is not None:
        bounds = sequential.bounds
        available = bounds.available
        point = row.lift.value if sequential.point_reason is None and row.lift is not None else None
        disconnected = available and len(bounds.components) > 1
        return EffectEstimate(
            point,
            None
            if not available or disconnected
            else _sequential_lift_bound(bounds.lower, lower=True),
            None
            if not available or disconnected
            else _sequential_lift_bound(bounds.upper, lower=False),
            float(sequential.decision_alpha),
            getattr(row, "value_scale", "relative"),
            sequential.point_reason
            or (
                "disconnected sequential confidence set"
                if disconnected
                else None
                if available
                else bounds.reason
            ),
            "disconnected" if disconnected else None,
            tuple(
                (
                    _sequential_lift_bound(item.lower, lower=True),
                    _sequential_lift_bound(item.upper, lower=False),
                )
                for item in bounds.components
            )
            if disconnected
            else (),
        )
    if (
        getattr(row, "inference", None) == "always_valid"
        and getattr(row, "sequential_result", None) is not None
        and hasattr(row, "require_sequential_result")
    ):
        sequential = row.require_sequential_result()
        bounds = sequential.bounds
        lower = _sequential_lift_bound(bounds.lower, lower=True)
        upper = _sequential_lift_bound(bounds.upper, lower=False)
        return EffectEstimate(
            row.lift.value if sequential.point_reason is None and row.lift is not None else None,
            lower,
            upper,
            float(sequential.decision_alpha),
            getattr(row, "value_scale", "relative"),
            sequential.point_reason,
            intervals=() if bounds.empty else ((lower, upper),),
        )

    contrast = hasattr(row, "control_group") and hasattr(row, "estimate")
    requested = (
        "absolute"
        if contrast
        else getattr(row, "value_scale", "absolute" if hasattr(row, "control") else "relative")
    )
    lift = getattr(row, "lift", None)
    relative_set = getattr(row, "relative_confidence_set", None)
    if requested == "relative" and relative_set is not None:
        intervals = relative_set.intervals
        lower, upper = intervals[0] if len(intervals) == 1 else (None, None)
        point = lift.value if lift is not None else None
        reason = None
        if point is None:
            reason = (
                getattr(row, "relative_unavailable_reason", None)
                or relative_set.point_unavailable_reason
                or getattr(row, "relative_error_code", None)
            )
        if relative_set.geometry == "unavailable":
            reason = reason or relative_set.reason
        return EffectEstimate(
            point,
            lower,
            upper,
            relative_set.alpha,
            "relative",
            reason,
            relative_set.geometry,
            intervals,
        )

    binomial = getattr(row, "binomial_set", None)
    if requested == "relative" and binomial is not None:
        point = None if lift is None else lift.value
        reason = (
            None
            if point is not None
            else (
                getattr(row, "relative_unavailable_reason", None)
                or getattr(row, "failure_code", None)
            )
        )
        return EffectEstimate(
            point,
            binomial.lower,
            binomial.upper,
            binomial.alpha,
            "relative",
            reason,
            binomial.geometry,
            ((binomial.lower, binomial.upper),),
        )

    if contrast:
        estimate = row.estimate
        failure = getattr(row, "sampling_reason_context", None) or getattr(
            row, "failure_context", None
        )
        if failure:
            return EffectEstimate(
                None if estimate is None else estimate.value,
                None,
                None,
                None,
                "absolute",
                str(failure["reason"]),
            )
        return EffectEstimate(estimate.value, estimate.lb, estimate.ub, estimate.alpha, "absolute")

    if requested == "absolute":
        absolute = getattr(row, "abs_diff", None)
        if (
            absolute is None
            and getattr(row, "value_scale", None) == "absolute"
            and lift is not None
        ):
            return EffectEstimate(
                lift.value,
                lift.lb,
                lift.ub,
                lift.alpha,
                "absolute",
                getattr(row, "relative_unavailable_reason", None),
            )
        if absolute is not None:
            return EffectEstimate(
                absolute,
                row.abs_lb,
                row.abs_ub,
                row.abs_alpha,
                "absolute",
                getattr(row, "absolute_error_code", None),
            )
        if lift is not None and getattr(row, "value_scale", "relative") == "relative":
            reason = getattr(row, "absolute_error_code", None) or "absolute interval unavailable"
            return EffectEstimate(
                lift.value,
                lift.lb,
                lift.ub,
                lift.alpha,
                "relative",
                None,
                qualification=f"requested absolute scale unavailable; showing relative ({reason})",
            )

    if requested == "relative" and lift is not None:
        absolute = getattr(row, "abs_diff", None)
        if (
            absolute is not None
            and lift.lb is None
            and lift.ub is None
            and (
                getattr(row, "abs_lb", None) is not None or getattr(row, "abs_ub", None) is not None
            )
        ):
            reason = getattr(row, "relative_error_code", None) or getattr(
                row, "relative_unavailable_reason", None
            )
            return EffectEstimate(
                absolute,
                row.abs_lb,
                row.abs_ub,
                row.abs_alpha,
                "absolute",
                reason,
                qualification=(
                    "requested relative scale unavailable; showing absolute "
                    f"({reason or 'relative interval unavailable'})"
                ),
            )
        return EffectEstimate(
            lift.value,
            lift.lb,
            lift.ub,
            lift.alpha,
            "relative",
            getattr(row, "relative_unavailable_reason", None)
            or getattr(row, "relative_error_code", None),
        )

    absolute = getattr(row, "abs_diff", None)
    if absolute is not None:
        reason = getattr(row, "relative_unavailable_reason", None) or getattr(
            row, "relative_error_code", None
        )
        return EffectEstimate(
            absolute,
            row.abs_lb,
            row.abs_ub,
            row.abs_alpha,
            "absolute",
            reason,
            qualification=f"requested relative scale unavailable; showing absolute ({reason or 'relative interval unavailable'})",
        )
    reason = (
        getattr(row, "relative_unavailable_reason", None)
        or getattr(row, "relative_error_code", None)
        or getattr(row, "failure_code", None)
    )
    return EffectEstimate(None, None, None, None, requested, reason)


def _has_point(row) -> bool:
    if row is None:
        return False
    return (
        getattr(row, "lift", None) is not None
        or getattr(row, "estimate", None) is not None
        or getattr(row, "value", None) is not None
    )


def _has_sampling_result(row) -> bool:
    if (
        row is None
        or getattr(row, "failure_code", None) is not None
        or getattr(row, "sampling_available", None) is False
    ):
        return False
    if unrepresentable_interval_code(row) is not None:
        return False
    if _has_point(row):
        return True
    if any(
        getattr(row, name, None) is not None
        for name in (
            "binomial_set",
            "relative_confidence_set",
            "confidence_set",
            "sequential_result",
        )
    ):
        return True
    return any(getattr(row, name, None) is not None for name in ("abs_diff", "abs_lb", "abs_ub"))


def _number_text(value, *, percent: bool = False) -> str:
    """Six significant digits; a relative effect reads in percent, as the readout table shows it."""
    return format_effect(value, relative=percent, digits=6)


def _bounds_text(lower, upper, *, percent: bool = False) -> str:
    """An interval of numeric endpoints, where ``None`` is an infinite end."""
    return interval_text(
        None if lower is None else _number_text(lower, percent=percent),
        None if upper is None else _number_text(upper, percent=percent),
    )


def _endpoint_text(endpoint, *, percent: bool = False) -> str | None:
    """A typed or plain endpoint as text; ``None`` for an infinite end."""
    status = getattr(endpoint, "status", None)
    if status == "undefined":
        return f"undefined ({getattr(endpoint, 'reason', None) or 'reason unavailable'})"
    value = endpoint if status is None else getattr(endpoint, "value", None)
    if status == "unbounded" or value is None:
        return None
    return _number_text(value, percent=percent)


def _render_effect(row, *, qualify_method: bool = False):
    lines = []
    role = getattr(row, "role", None) or "outcome"
    if _is_daily_value(row):
        value = getattr(row, "value", None)
        if value is not None:
            effect = (
                f"{row.metric} (absolute mean, arm {row.group_id}, date {row.ds}): "
                f"{value.value:.6g}"
            )
            if value.lb is not None or value.ub is not None:
                effect += f", set {_bounds_text(value.lb, value.ub)}"
                if value.level is not None:
                    effect += f" at {format_coverage(value.level, value.alpha)} confidence"
            elif unrepresentable_interval_code(row) is not None:
                effect += ", interval unavailable: its bounds are too extreme to represent"
            lines.append(effect + ".")
        return lines
    contrast = hasattr(row, "control_group")
    projection = project_effect(row)
    scale = projection.value_scale
    label = (
        "absolute contrast" if contrast else "absolute" if scale == "absolute" else "relative lift"
    )
    if projection.point is not None:
        method = getattr(row, "method", None)
        method_role = getattr(row, "method_role", None)
        method_label = (
            f", method {method or 'unknown'}, method role {method_role or 'unknown'}"
            if qualify_method
            else ""
        )
        percent = scale == "relative"
        point = _number_text(projection.point, percent=percent)
        effect = f"{row.metric} ({role}, {label}{method_label}): {point}"
        if projection.lower is not None or projection.upper is not None:
            effect += f", set {_bounds_text(projection.lower, projection.upper, percent=percent)}"
            if projection.alpha is not None:
                budget = _label_alpha(row, projection.alpha)
                effect += f" at {format_coverage(1 - budget, budget)} confidence"
        lines.append(effect + ".")
    if projection.qualification is not None:
        lines.append(f"{row.metric} scale qualification: {projection.qualification}.")
    interpretation = render_effect_interpretation(row)
    if interpretation is not None:
        lines.append(f"{row.metric} {interpretation[0].lower()}{interpretation[1:]}")
    # Contrast rows saved before percent lift read as the "not_recorded" sentinel: nothing to say.
    relative_reason = getattr(row, "relative_unavailable_reason", None)
    if relative_reason and not (contrast and relative_reason == "not_recorded"):
        lines.append(f"{row.metric} relative unavailable: {relative_reason}.")
    if getattr(row, "abs_diff", None) is not None:
        low = getattr(row, "abs_lb", None)
        high = getattr(row, "abs_ub", None)
        typed_additive = getattr(getattr(row, "confidence_set", None), "additive", None)
        if low is not None and high is not None:
            lines.append(
                f"{row.metric} additive effect: {row.abs_diff:.6g}, set {_bounds_text(low, high)}."
            )
        elif typed_additive is not None:
            # The typed confidence set below carries the endpoint states.
            lines.append(f"{row.metric} additive effect: {row.abs_diff:.6g}.")
        else:
            lines.append(
                f"{row.metric} additive effect: {row.abs_diff:.6g}; additive interval unavailable."
            )

    lines.extend(_render_confidence_geometry(row))
    lines.extend(_render_test_null(row, contrast=contrast, scale=scale))
    return lines


def _render_confidence_geometry(row) -> list[str]:
    lines = []
    binomial = getattr(row, "binomial_set", None)
    if binomial is not None:
        lines.append(
            f"{row.metric} binomial set {binomial.geometry}: "
            f"{_bounds_text(binomial.lower, binomial.upper, percent=True)} "
            f"at {format_coverage(binomial.level, binomial.alpha)} confidence."
        )
    relative = getattr(row, "relative_confidence_set", None)
    if relative is not None:
        intervals = (
            " ∪ ".join(
                _bounds_text(lower, upper, percent=True) for lower, upper in relative.intervals
            )
            or "∅"
        )
        lines.append(
            f"{row.metric} relative confidence set: "
            f"{getattr(relative, 'geometry', 'unknown')} {intervals}."
        )
    sequential = getattr(row, "sequential_result", None)
    if sequential is not None:
        bounds = sequential.bounds
        components = getattr(bounds, "components", None)
        intervals = (
            " ∪ ".join(_bounds_text(component.lower, component.upper) for component in components)
            if components is not None
            else _bounds_text(bounds.lower, bounds.upper)
        ) or "∅"
        lines.append(f"{row.metric} sequential ratio confidence set {bounds.status}: {intervals}.")
    confidence_set = getattr(row, "confidence_set", None)
    if confidence_set is not None:
        geometry = getattr(confidence_set, "geometry", None)
        if geometry is not None:
            lines.append(
                f"{row.metric} confidence set {geometry}; "
                f"qualification {confidence_set.qualification}."
            )
        else:
            for scale_name in ("relative", "additive"):
                interval = getattr(confidence_set, scale_name, None)
                if interval is not None:
                    percent = scale_name == "relative"
                    endpoints = interval_text(
                        _endpoint_text(interval.lower, percent=percent),
                        _endpoint_text(interval.upper, percent=percent),
                    )
                    lines.append(
                        f"{row.metric} {scale_name} confidence interval: {endpoints}; "
                        f"qualification {confidence_set.qualification}."
                    )
    return lines


def _render_test_null(row, *, contrast: bool, scale: str) -> list[str]:
    null_abs = getattr(row, "null_abs", None)
    null_lift = getattr(row, "null_lift", None)
    null = null_abs if null_abs is not None else null_lift
    if not getattr(row, "alternative", None) or null is None:
        return []
    unit = (
        "absolute units"
        if null_abs is not None or contrast
        else "relative lift"
        if null_lift is not None and getattr(row, "value_scale", None) == "relative"
        else "absolute units"
        if scale == "absolute" or getattr(row, "value_scale", None) == "absolute"
        else "relative lift"
    )
    shown = _number_text(null, percent=unit == "relative lift")
    return [f"{row.metric} test alternative: {row.alternative}; null ({unit}): {shown}."]
