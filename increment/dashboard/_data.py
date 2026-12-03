"""Immutable dashboard state prepared from a caller-owned experiment binding.

Every number comes from the readout operations: this module builds no
warehouse query, owns no connection, and computes no statistics itself.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import datetime as dt
import hashlib
import io
import json
import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast, get_args

from pydantic import BaseModel

from increment._binding import binding_for
from increment._breakout_readouts import run_breakout
from increment._canonical import canonical_json_bytes, declaration_value
from increment._dashboard_capture import (
    DashboardBreakoutReads,
    capture_dashboard,
    dashboard_breakout_reads,
    dashboard_group_data,
)
from increment._day_axis import run_asof, run_asof_lift, run_asof_lift_together_and_alone, run_daily
from increment._evidence_refusals import CONTRAST_UNAVAILABLE
from increment._execute import run_whole_window
from increment._exploratory import available_metrics
from increment._interaction_binding import (
    interaction_pin_metrics,
    verify_dashboard_interaction,
)
from increment._interpretation import (
    interpret_readout,
    readout_evidence_columns,
    render_readout_text,
)
from increment._source_diagnostics import (
    _allocation_history_binding,
    _health_check_binding,
    _srm_binding,
)
from increment._source_operations import (
    BreakoutChoice,
    DashboardExploreCapture,
    DashboardGroupData,
    DashboardSnapshotPayload,
    ExploreKey,
)
from increment._source_workflows import _experiment_definition_binding
from increment.breakout.estimates import (
    BreakoutEstimate,
    BreakoutEstimates,
    DailyLiftEstimates,
    DailyMetricValues,
    LiftEstimates,
)
from increment.dashboard._format import (
    allocation_evidence,
    allocation_verdict,
    is_switchback_contrast_row,
)
from increment.dashboard._theme import MIDNIGHT, DashboardTheme, require_theme
from increment.errors import (
    PACKAGE_FRAMES,
    CapabilityError,
    CodedError,
    IncrementRuntimeWarning,
    InvalidRequestError,
    RefusalSpec,
    WarningSpec,
    _freeze,
    refuse,
    warn,
)
from increment.estimation.diagnostics import SRMResult
from increment.estimation.exploratory_family import (
    exploratory_family_exclusion,
    select_exploratory_family,
)
from increment.estimation.health import ExperimentHealth
from increment.estimation.interaction_scan import retain_relative_rows
from increment.estimation.readout_types import CellKey, partial_metadata
from increment.tables import _retained_coverage_alpha, estimates_to_readout

if TYPE_CHECKING:
    import pyarrow as pa

    from increment._binding import ExperimentReader, SourceBinding
    from increment._dashboard_capture import DashboardCapture
    from increment._evidence_types import RowValue
    from increment._interaction_binding import VerifiedInteractionAttachment
    from increment.estimation.results import LiftEstimate
    from increment.kernel.experiment import Experiment
    from increment.semantics.interaction_scan import InteractionScan
    from increment.semantics.models import Experiment as ExperimentDefinition
    from increment.semantics.models import Metric, MultiplicitySpec
    from increment.tables import ReadoutValue

ExploreView = Literal["cumulative_lift", "daily_values", "cumulative_values", "segments"]

__all__ = [
    "DashboardConfig",
    "DashboardSnapshot",
    "ExploreView",
    "group_data_csv",
    "group_data_rows",
    "load_explore",
    "prepare_dashboard",
    "readout_csv",
]


_INVALID_CONFIG = RefusalSpec(
    "dashboard.invalid_config",
    InvalidRequestError,
    template="dashboard configuration is unusable: {reason}",
)

_UNAVAILABLE_POPULATION = RefusalSpec(
    "dashboard.population_unavailable",
    InvalidRequestError,
    template="dashboard population {population!r} was not captured",
)

_INVALID_SNAPSHOT = RefusalSpec(
    "dashboard.invalid_snapshot",
    InvalidRequestError,
    template="dashboard snapshot is inconsistent: {reason}",
)

_INVALID_VIEW = RefusalSpec(
    "dashboard.invalid_view",
    InvalidRequestError,
    template="this dashboard view is unavailable: {reason}",
)

_UNSUPPORTED_EXPERIMENT = RefusalSpec(
    "dashboard.unsupported_experiment",
    CapabilityError,
    template="the dashboard supports ordinary two-arm randomized experiments: {reason}",
)

# An allocation check the source declines is not a passing check; the caller
# sees the original code and reason instead of a fabricated SRMResult.
_ALLOCATION_NOT_APPLICABLE = "dashboard.allocation_not_applicable"
# A source with no saved definitions offers no metrics to add.
_EXPLORATORY_SOURCE_LIMITED = "facade.analysis.exploratory_metrics_source_limited"


def _validated_allocation(raw: object) -> Mapping[str, float]:
    if not isinstance(raw, Mapping):
        refuse(
            _INVALID_CONFIG,
            reason="expected_allocation must be a mapping of arm label to target weight",
        )
    weights: dict[str, float] = {}
    for label, weight in raw.items():
        if not isinstance(label, str) or not label.strip():
            refuse(_INVALID_CONFIG, reason="every arm label must be a non-empty string")
        if isinstance(weight, bool) or not isinstance(weight, int | float):
            refuse(
                _INVALID_CONFIG,
                reason=f"arm {label!r} needs a numeric target weight",
                arm=label,
            )
        value = float(weight)
        if not math.isfinite(value) or value <= 0.0:
            refuse(
                _INVALID_CONFIG,
                reason=f"arm {label!r} needs a finite positive target weight",
                arm=label,
                weight=value,
            )
        weights[label] = value
    if len(weights) != 2:
        refuse(
            _INVALID_CONFIG,
            reason="expected_allocation must declare exactly two distinct arms",
            arms=tuple(weights),
        )
    return MappingProxyType(weights)


def _validated_provenance(raw: object) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        refuse(_INVALID_CONFIG, reason="provenance must be a mapping of label to value")
    entries: dict[str, str] = {}
    for label, value in raw.items():
        if not isinstance(label, str) or not label.strip():
            refuse(_INVALID_CONFIG, reason="every provenance label must be a non-empty string")
        if not isinstance(value, str):
            refuse(
                _INVALID_CONFIG,
                reason=f"provenance value for {label!r} must be a string",
                label=label,
            )
        entries[label] = value
    return MappingProxyType(entries)


def _validated_units(raw: object) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        refuse(_INVALID_CONFIG, reason="metric_units must be a mapping")
    values: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            refuse(_INVALID_CONFIG, reason="metric unit names must be non-empty strings")
        if not isinstance(value, str) or not value.strip():
            refuse(_INVALID_CONFIG, reason="metric units must be non-empty strings", metric=key)
        values[key] = value
    return MappingProxyType(values)


@dataclass(frozen=True, slots=True)
class DashboardConfig:
    """Display configuration a caller supplies alongside their experiment.

    ``exploratory_metrics`` are the added metrics shown. The overview's exploratory family counts
    every saved metric the definitions offer whether shown or not, so choosing what to display,
    before or after seeing results, never changes the correction.
    """

    expected_allocation: Mapping[str, float]
    title: str | None = None
    source_label: str = ""
    provenance: Mapping[str, str] = field(default_factory=dict)
    metric_units: Mapping[str, str] = field(default_factory=dict)
    theme: DashboardTheme = MIDNIGHT
    exploratory_metrics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "expected_allocation", _validated_allocation(self.expected_allocation)
        )
        object.__setattr__(self, "provenance", _validated_provenance(self.provenance))
        object.__setattr__(self, "metric_units", _validated_units(self.metric_units))
        require_theme(self.theme)
        if self.title is not None and not self.title.strip():
            refuse(_INVALID_CONFIG, reason="title must be a non-empty string when supplied")
        names = self.exploratory_metrics
        if isinstance(names, str) or not all(isinstance(n, str) and n.strip() for n in names):
            refuse(_INVALID_CONFIG, reason="exploratory_metrics must be a sequence of metric names")
        if len(set(names)) != len(tuple(names)):
            refuse(_INVALID_CONFIG, reason="exploratory_metrics repeats a metric name")
        object.__setattr__(self, "exploratory_metrics", tuple(names))


@dataclass(frozen=True, slots=True)
class _OverviewExclusion:
    source_snapshot_id: str | None
    cell: CellKey
    reason: str


@dataclass(frozen=True, slots=True)
class DashboardOverview:
    """The Explore overview's exploratory cells, captured with the headline.

    ``exploratory`` holds the added metrics' whole-window rows and ``segments`` each declared
    breakout's segment rows, all corrected as one BH family of
    ``family_size`` cells at ``family_q``. When the family itself is refused, ``family_refusal``
    holds that refusal and no exploratory cell is shown. ``refusals`` names each metric whose
    read was refused as ``(metric, place, refusal)``. Exclusions retain their source and cell
    coordinates with the reason they were not used. Their stored intervals are retained,
    rather than receiving this group's correction. Offered metrics are kept, shown or not.
    """

    exploratory: tuple[LiftEstimate, ...]
    segments: Mapping[BreakoutChoice, tuple[BreakoutEstimate, ...]]
    family_size: int
    family_q: float
    family_refusal: CodedError | None = None
    refusals: tuple[tuple[str, str, CodedError], ...] = ()
    exclusions: tuple[_OverviewExclusion, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "exploratory", tuple(self.exploratory))
        object.__setattr__(
            self,
            "segments",
            MappingProxyType({key: tuple(rows) for key, rows in self.segments.items()}),
        )


@dataclass(frozen=True, slots=True)
class DashboardSnapshot:
    """One prepared reading of an experiment: metadata, allocation, results, Explore views.

    Read-only by construction. It holds no connection, reader or source and is not a
    portable analysis format; reprepare from the source instead of persisting it.
    ``binding_fingerprint`` identifies the experiment declarations it was prepared from, so
    a later lookup can refuse another experiment without reading anything.
    ``explore`` maps ``(view, metric or None, completed windows only, breakout)`` to the
    capture taken inside the same pinned read as the headline, where ``breakout`` is a
    declared ``(source, property)`` choice or ``None`` for the whole experiment;
    ``load_explore`` only looks these up. A hand-built snapshot with no captures refuses
    every Explore request. ``offered_metrics`` are every saved metric read and counted in the
    overview's family; ``exploratory_metrics`` are the ones shown. ``view_multiplicity`` is
    the plan's declared correction for segmented views, or ``None`` for route defaults.
    """

    experiment_name: str
    binding_fingerprint: str
    title: str
    description: str | None
    start: dt.datetime
    end: dt.datetime | None
    control_group: str
    treatment_group: str
    primary_metric: str
    metrics: tuple[Metric, ...]
    breakouts: tuple[tuple[str | None, str], ...]
    estimates: tuple[LiftEstimate, ...]
    readout_rows: tuple[Mapping[str, ReadoutValue], ...]
    display_readout_rows: tuple[Mapping[str, ReadoutValue], ...] = field(
        init=False, repr=False, compare=False
    )
    allocation: SRMResult | None
    allocation_refusal: tuple[str, str] | None
    allocation_history: tuple[Mapping[str, RowValue], ...]
    allocation_history_refusal: tuple[str, str] | None
    config: DashboardConfig
    computed_at: dt.datetime
    group_data: tuple[DashboardGroupData, ...]
    explore: Mapping[ExploreKey, DashboardExploreCapture] = field(default_factory=dict)
    overview: DashboardOverview | None = None
    overviews: Mapping[Literal["assigned", "triggered"], DashboardOverview] = field(
        default_factory=dict
    )
    population_estimates: Mapping[Literal["assigned", "triggered"], tuple[LiftEstimate, ...]] = (
        field(default_factory=dict)
    )
    exploratory_metrics: tuple[Metric, ...] = ()
    offered_metrics: tuple[Metric, ...] = ()
    triggered_allocation: SRMResult | None = None
    triggered_allocation_refusal: tuple[str, str] | None = None
    triggered_allocation_history: tuple[Mapping[str, RowValue], ...] = ()
    triggered_allocation_history_refusal: tuple[str, str] | None = None
    health: ExperimentHealth | None = None
    readout_collection: LiftEstimates | None = None
    population_collections: Mapping[Literal["assigned", "triggered"], LiftEstimates] = field(
        default_factory=dict
    )
    view_multiplicity: MultiplicitySpec | None = None
    interactions: InteractionScan | None = None
    interaction_source_unverified: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", tuple(self.metrics))
        object.__setattr__(self, "exploratory_metrics", tuple(self.exploratory_metrics))
        object.__setattr__(self, "offered_metrics", tuple(self.offered_metrics))
        object.__setattr__(self, "estimates", tuple(self.estimates))
        object.__setattr__(self, "breakouts", tuple(self.breakouts))
        object.__setattr__(
            self,
            "readout_rows",
            tuple(_freeze(row) for row in self.readout_rows),
        )
        object.__setattr__(
            self,
            "display_readout_rows",
            tuple(_freeze(_dashboard_row(row)) for row in self.readout_rows),
        )
        object.__setattr__(self, "group_data", tuple(self.group_data))
        object.__setattr__(self, "explore", MappingProxyType(dict(self.explore)))
        object.__setattr__(self, "overviews", MappingProxyType(dict(self.overviews)))
        object.__setattr__(
            self,
            "population_estimates",
            MappingProxyType(
                {key: tuple(value) for key, value in self.population_estimates.items()}
            ),
        )
        object.__setattr__(
            self, "population_collections", MappingProxyType(dict(self.population_collections))
        )
        object.__setattr__(
            self,
            "allocation_history",
            tuple(_freeze(row) for row in self.allocation_history),
        )
        if self.allocation_history_refusal is not None:
            object.__setattr__(
                self, "allocation_history_refusal", tuple(self.allocation_history_refusal)
            )
            if self.allocation_history:
                refuse(_INVALID_SNAPSHOT, reason="allocation history cannot also be refused")
        object.__setattr__(
            self,
            "triggered_allocation_history",
            tuple(_freeze(row) for row in self.triggered_allocation_history),
        )
        if self.triggered_allocation_history_refusal is not None:
            object.__setattr__(
                self,
                "triggered_allocation_history_refusal",
                tuple(self.triggered_allocation_history_refusal),
            )
            if self.triggered_allocation_history:
                refuse(
                    _INVALID_SNAPSHOT,
                    reason="triggered allocation history cannot also be refused",
                )
        if (self.allocation is None) == (self.allocation_refusal is None):
            refuse(
                _INVALID_SNAPSHOT,
                reason="exactly one of allocation or allocation_refusal must be present",
            )
        if len(self.readout_rows) != len(self.estimates):
            refuse(
                _INVALID_SNAPSHOT,
                reason="readout_rows must correspond one-to-one with estimates",
                rows=len(self.readout_rows),
                estimates=len(self.estimates),
            )
        populations = set(self.population_estimates) or (
            {estimate.analysis_population for estimate in self.estimates}
            or {item.analysis_population for item in self.group_data}
            or {"assigned"}
        )
        expected = {
            (metric.name, arm, population)
            for metric in self.metrics
            for population in populations
            for arm in (self.control_group, self.treatment_group)
        }
        keys = [(item.metric, item.group_id, item.analysis_population) for item in self.group_data]
        if len(keys) != len(set(keys)) or set(keys) != expected:
            refuse(
                _INVALID_SNAPSHOT,
                reason="group evidence must cover each declared metric, arm, and population",
            )
        for item in self.group_data:
            if item.source_kind not in ("pinned_warehouse", "retained_checkpoint"):
                refuse(_INVALID_SNAPSHOT, reason="group evidence has an unknown source kind")
            if any(
                not isinstance(reason, str) or not reason.strip()
                for reason in item.unavailable.values()
            ):
                refuse(
                    _INVALID_SNAPSHOT, reason="unavailable group evidence requires nonempty reasons"
                )
            counts = (
                item.eligible_units,
                item.assigned_units,
                item.event_count,
                item.retained_units,
                item.excluded_not_mature,
                item.excluded_no_observed_day,
                item.excluded_other,
            )
            if type(item.eligible_units) is not int or any(
                value is not None and (type(value) is not int or value < 0) for value in counts
            ):
                refuse(_INVALID_SNAPSHOT, reason="group evidence contains an invalid count")
            if item.retained_units is not None and item.retained_units > item.eligible_units:
                refuse(_INVALID_SNAPSHOT, reason="retained units exceed eligible units")
            if item.source_kind == "pinned_warehouse":
                excluded = (
                    item.excluded_not_mature,
                    item.excluded_no_observed_day,
                    item.excluded_other,
                )
                if item.assigned_units is None or any(value is None for value in excluded):
                    refuse(
                        _INVALID_SNAPSHOT,
                        reason="native group evidence requires complete accounting",
                    )
                if item.assigned_units != item.eligible_units + sum(
                    value for value in excluded if value is not None
                ):
                    refuse(
                        _INVALID_SNAPSHOT,
                        reason="group exclusions do not reconcile with assigned units",
                    )
            elif not item.prefix_id:
                refuse(
                    _INVALID_SNAPSHOT,
                    reason="retained group evidence requires its checkpoint prefix",
                )
            for name in (
                "observed_value",
                "analysis_input_value",
                "sum_value",
                "numerator",
                "denominator",
            ):
                value = getattr(item, name)
                if value is not None and not math.isfinite(value):
                    refuse(
                        _INVALID_SNAPSHOT,
                        reason=f"group evidence {name} must be finite or unavailable",
                    )
                if value is None and name not in item.unavailable:
                    refuse(
                        _INVALID_SNAPSHOT,
                        reason=f"unavailable group evidence {name} requires a reason",
                    )
            for name in (
                "assigned_units",
                "event_count",
                "retained_units",
                "excluded_not_mature",
                "excluded_no_observed_day",
                "excluded_other",
                "observation_end",
                "window_start_days",
                "window_end_days",
                "prefix_id",
            ):
                if getattr(item, name) is None and name not in item.unavailable:
                    refuse(
                        _INVALID_SNAPSHOT,
                        reason=f"unavailable group evidence {name} requires a reason",
                    )


def _csv_human_value(value: Any, *, name: str) -> Any:
    """Encode nested result evidence as portable JSON and neutralize spreadsheet formulas."""
    if isinstance(value, BaseModel):
        if name in (
            "confidence_set",
            "relative_confidence_set",
            "binomial_set",
            "delta_evidence",
        ):
            value = value.model_dump(exclude={"raw", "reference"})
        else:
            value = value.model_dump(mode="json")
    if isinstance(value, Mapping | list | tuple):
        value = canonical_json_bytes(value).decode("utf-8")
    if isinstance(value, str):
        for char in value:
            if not char.isprintable() or char in "=+-@":
                return "'" + value
            if not char.isspace():
                break
    return value


def readout_csv(snapshot: DashboardSnapshot) -> bytes:
    """Export every unrounded headline row; unavailable numbers stay empty.

    Formula markers after leading whitespace and control-prefixed strings
    receive an apostrophe for safe human-facing downloads.
    """
    rows = snapshot.readout_rows

    if len(rows) == len(snapshot.estimates):
        rows = tuple(
            {**row, "coverage_alpha": _retained_coverage_alpha(estimate)}
            for row, estimate in zip(rows, snapshot.estimates, strict=True)
        )
    collection = snapshot.readout_collection
    if collection is not None and len(collection) == len(rows) == len(snapshot.estimates):
        interpretation = interpret_readout(collection, collection.metadata)
        rows = tuple(
            {
                **row,
                **readout_evidence_columns(interpretation, estimate),
            }
            for row, estimate in zip(rows, snapshot.estimates, strict=True)
        )
    fields = dict.fromkeys(key for row in rows for key in row)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(fields))
    writer.writeheader()
    writer.writerows(
        {key: _csv_human_value(value, name=key) for key, value in row.items()} for row in rows
    )
    return output.getvalue().encode("utf-8")


def _display_unit(snapshot: DashboardSnapshot, metric: str) -> str:
    model = metric_model(snapshot, metric)
    if model is not None and model.type in ("conversion", "retention"):
        return "%"
    return snapshot.config.metric_units.get(metric, "value")


def group_data_rows(
    snapshot: DashboardSnapshot, *, metric: str | None = None
) -> tuple[Mapping[str, Any], ...]:
    """Return deterministic, identifier-free observed group rows."""
    if metric is not None:
        require_metric(snapshot, metric)
    metric_order = {model.name: index for index, model in enumerate(snapshot.metrics)}
    arm_order = {snapshot.control_group: 0, snapshot.treatment_group: 1}
    selected = [item for item in snapshot.group_data if metric is None or item.metric == metric]
    selected.sort(
        key=lambda item: (
            metric_order.get(item.metric, len(metric_order)),
            item.analysis_population,
            arm_order.get(item.group_id, 2),
            item.group_id,
        )
    )
    rows: list[Mapping[str, Any]] = []
    for item in selected:
        row = {
            name: getattr(item, name)
            for name in DashboardGroupData.__dataclass_fields__
            if name != "unavailable"
        }
        row["unit"] = _display_unit(snapshot, item.metric)
        row["unavailable"] = dict(item.unavailable)
        row["experiment"] = snapshot.experiment_name
        row["computed_at"] = snapshot.computed_at.isoformat()
        row["binding_fingerprint"] = snapshot.binding_fingerprint
        rows.append(row)
    return tuple(cast("Mapping[str, Any]", _freeze(row)) for row in rows)


def group_data_csv(snapshot: DashboardSnapshot, *, metric: str | None = None) -> bytes:
    """Export exactly the rows returned by :func:`group_data_rows`."""
    rows = group_data_rows(snapshot, metric=metric)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(
        {
            key: _csv_human_value(
                json.dumps(dict(value), sort_keys=True) if key == "unavailable" else value,
                name=key,
            )
            for key, value in row.items()
        }
        for row in rows
    )
    return output.getvalue().encode("utf-8")


def _binding_fingerprint(definition: Mapping[str, object], metrics: Mapping[str, object]) -> str:
    """Identify an experiment definition and its metrics, independently of selected views."""
    payload = {"experiment": definition, "metrics": metrics}
    return hashlib.sha256(canonical_json_bytes(declaration_value(payload))).hexdigest()


_STATISTICAL_CAUTION_CODES = frozenset(
    {
        "estimation.engine.ratio_denominator_skew",
        "estimation.engine.ratio_denominator_precision",
    }
)
_STATISTICAL_CAUTIONS = WarningSpec(
    "dashboard.statistical_cautions",
    IncrementRuntimeWarning,
    lambda *, metrics, codes: (
        "Some dashboard results have statistical cautions for "
        f"{', '.join(metric.replace('_', ' ') for metric in metrics)}. "
        "Inspect the affected results for their dates, segments, arms and recorded checks."
    ),
)


@contextlib.contextmanager
def _each_warning_once() -> Iterator[None]:
    """Summarize ratio cautions; show each unrelated warning once.

    The caller's filters apply at the original warning. A successful preparation emits
    one summary for the cautions that were shown; ignored warnings stay ignored and
    warnings promoted to errors still abort immediately.
    """
    caught: list[warnings.WarningMessage] = []
    metrics: set[str] = set()
    codes: set[str] = set()
    try:
        with warnings.catch_warnings(record=True) as caught:
            yield
    finally:
        shown: set[tuple[object, ...]] = set()
        for record in caught:
            context = getattr(record.message, "context", None)
            metric = context.get("metric") if isinstance(context, Mapping) else None
            code = getattr(record.message, "code", None)
            if code in _STATISTICAL_CAUTION_CODES and metric is not None:
                metrics.add(str(metric))
                codes.add(code)
                continue
            key = (record.category, str(record.message), None if metric is None else str(metric))
            if key not in shown:
                shown.add(key)
                warnings.showwarning(
                    record.message,
                    record.category,
                    record.filename,
                    record.lineno,
                    record.file,
                    record.line,
                )
    if metrics:
        # Python 3.12 skips strict prefixes, not a complete filename.
        warn(
            _STATISTICAL_CAUTIONS,
            context={"metrics": tuple(sorted(metrics)), "codes": tuple(sorted(codes))},
            skip_file_prefixes=(
                *PACKAGE_FRAMES,
                contextlib.__file__.removesuffix(".py"),
            ),
        )


def prepare_dashboard(
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    config: DashboardConfig,
    interactions: VerifiedInteractionAttachment | None = None,
) -> DashboardSnapshot:
    """Run the headline readout once and capture it as a read-only snapshot.

    This is the only place the dashboard computes results. The reader's source is verified
    against ``experiment`` and pinned once; the headline, allocation, health, group data and
    every Explore view a caller can later load are read from that pin, so ``load_explore``
    never touches the warehouse and a later source change cannot make the views disagree
    with the headline; reexecuting the source cell is an intentional new snapshot. The caller
    keeps ownership of ``reader`` and its connection: nothing here closes or replaces them,
    and the snapshot retains neither. Repeated ratio cautions become one summary;
    each distinct unrelated warning is shown once. Details remain on affected results.

    ``interactions`` comes from ``prepare_interactions`` or ``bind_interaction_scan``.
    It is checked against the pinned inputs and never replaces or recomputes the headline.
    """
    with _each_warning_once():
        return _prepare_dashboard(experiment, reader, config=config, interactions=interactions)


def _prepare_dashboard(
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    config: DashboardConfig,
    interactions: VerifiedInteractionAttachment | None,
) -> DashboardSnapshot:
    binding = binding_for(experiment, reader)
    definition = _supported_experiment(binding)
    populations: tuple[Literal["assigned", "triggered"], ...] = (
        ("assigned", "triggered") if definition.trigger is not None else ("assigned",)
    )
    primary_metric = _declared_primary(definition)
    control_group, treatment_group = _declared_arms(definition, config)
    metrics = _declared_metrics(binding, definition)
    offered = _offered_metrics(binding, config)
    shown_models = _shown_metrics(offered, config.exploratory_metrics)
    added = tuple(model.name for model in offered)
    # Units may name any offered metric, shown or not.
    known = {metric.name for metric in metrics} | set(added)
    unknown_units = set(config.metric_units) - known
    if unknown_units:
        refuse(
            _INVALID_CONFIG,
            reason=f"metric_units names metrics the dashboard does not read: {sorted(unknown_units)!r}",
        )

    def _read(
        capture: DashboardCapture,
    ) -> tuple[
        DashboardSnapshotPayload,
        ExperimentHealth,
        dict[Literal["assigned", "triggered"], LiftEstimates],
        InteractionScan | None,
    ]:
        pinned = capture.binding
        scan = None if interactions is None else verify_dashboard_interaction(pinned, interactions)
        if scan is not None:
            scan = retain_relative_rows(scan)
        allocation, allocation_refusal = _allocation_check(capture, config)
        allocation_history, allocation_history_refusal = _allocation_history(
            pinned, allocation_refusal
        )
        triggered_allocation = None
        triggered_allocation_refusal = None
        triggered_allocation_history = None
        triggered_allocation_history_refusal = None
        if "triggered" in populations:
            triggered_allocation, triggered_allocation_refusal = _allocation_check(
                capture, config, population="triggered"
            )
            (
                triggered_allocation_history,
                triggered_allocation_history_refusal,
            ) = _allocation_history(
                pinned,
                triggered_allocation_refusal,
                population="triggered",
            )
        health_report = _health_check_binding(
            pinned,
            expected_allocation=config.expected_allocation,
            observations=capture.observations,
        )
        raw_population_results = {
            population: run_whole_window(pinned, population=population)
            for population in populations
        }
        if any(not isinstance(rows, LiftEstimates) for rows in raw_population_results.values()):
            refuse(
                _UNSUPPORTED_EXPERIMENT,
                reason="this experiment returns contrast results rather than lift estimates",
            )
        population_results = cast(
            "dict[Literal['assigned', 'triggered'], LiftEstimates]", raw_population_results
        )
        population_estimates = {
            population: tuple(row for row in rows if row.analysis_population == population)
            for population, rows in population_results.items()
        }
        population_collections = {
            population: LiftEstimates(
                population_estimates[population],
                metadata=population_results[population].metadata,
                sequential_snapshot=population_results[population].sequential_snapshot,
            )
            for population in populations
        }
        estimates = population_estimates["assigned"]
        _require_treatment_arm(estimates, treatment=treatment_group)
        checkpoints = {
            population: {
                estimate.metric: estimate.sequential_result.checkpoint
                for estimate in population_estimates[population]
                if estimate.method_role == "decision" and estimate.sequential_result is not None
            }
            for population in populations
        }
        group_data = tuple(
            row
            for population in populations
            for row in dashboard_group_data(
                pinned,
                metrics=metrics,
                checkpoints=checkpoints[population] or None,
                population=population,
            )
        )
        explore = _capture_explore(
            pinned,
            populations=populations,
            names=tuple(metric.name for metric in metrics),
            added=added,
            scopes=tuple(
                ((b.source, b.property), dashboard_breakout_reads(pinned, b))
                for b in definition.breakouts
            ),
        )
        payload = DashboardSnapshotPayload(
            allocation=allocation,
            allocation_refusal=allocation_refusal,
            allocation_history=allocation_history,
            allocation_history_refusal=allocation_history_refusal,
            triggered_allocation=triggered_allocation,
            triggered_allocation_refusal=triggered_allocation_refusal,
            triggered_allocation_history=triggered_allocation_history,
            triggered_allocation_history_refusal=triggered_allocation_history_refusal,
            estimates=tuple(estimates),
            group_data=group_data,
            population_estimates=population_estimates,
            explore=explore,
        )
        return payload, health_report, population_collections, scan

    payload, health_report, population_collections, scan = capture_dashboard(
        binding,
        _read,
        metrics=interaction_pin_metrics(
            interactions,
            experiment,
            binding,
            (control_group, treatment_group),
            (*metrics, *offered),
        ),
        interaction_facts=interactions is not None,
    )
    allocation = payload.allocation
    allocation_refusal = payload.allocation_refusal
    allocation_history = (
        () if payload.allocation_history is None else tuple(payload.allocation_history.to_pylist())
    )
    allocation_history_refusal = payload.allocation_history_refusal
    triggered_allocation = payload.triggered_allocation
    triggered_allocation_refusal = payload.triggered_allocation_refusal
    triggered_allocation_history = (
        ()
        if payload.triggered_allocation_history is None
        else tuple(payload.triggered_allocation_history.to_pylist())
    )
    triggered_allocation_history_refusal = payload.triggered_allocation_history_refusal
    default_population = "triggered" if definition.trigger is not None else "assigned"
    population_estimates = dict(payload.population_estimates) or {"assigned": payload.estimates}
    estimates = population_estimates[default_population]
    readout_collection = population_collections[default_population]
    captures = {capture.key: capture for capture in payload.explore}
    overviews: dict[Literal["assigned", "triggered"], DashboardOverview] = {}
    for population in populations:
        read = {
            key: capture
            for key, capture in captures.items()
            if key[0] == population and key[1] in (_OVERVIEW_WHOLE, _OVERVIEW_SEGMENTS)
        }
        refusals = tuple(
            (
                str(key[2]),
                "whole experiment" if key[4] is None else str(key[4][1]),
                copy.copy(capture.refusal),
            )
            for key, capture in read.items()
            if key[2] is not None and capture.refusal is not None
        )
        overviews[population] = _overview(
            read.get((population, _OVERVIEW_WHOLE, None, False, None)),
            {
                key[4]: capture
                for key, capture in read.items()
                if key[1] == _OVERVIEW_SEGMENTS and key[2] is None and key[4] is not None
            },
            refusals=refusals,
            q=definition.plan.q,
        )
    overview = overviews[default_population]
    return DashboardSnapshot(
        experiment_name=definition.name,
        binding_fingerprint=_binding_fingerprint(
            _recorded_definition(experiment), experiment.metrics
        ),
        title=config.title or definition.name,
        description=definition.description,
        start=definition.start,
        end=definition.end,
        control_group=control_group,
        treatment_group=treatment_group,
        primary_metric=primary_metric,
        metrics=metrics,
        breakouts=tuple((b.source, b.property) for b in definition.breakouts),
        estimates=estimates,
        readout_collection=readout_collection,
        population_collections=population_collections,
        population_estimates=population_estimates,
        readout_rows=enriched_rows(readout_collection),
        allocation=allocation,
        allocation_refusal=allocation_refusal,
        allocation_history=allocation_history,
        allocation_history_refusal=allocation_history_refusal,
        triggered_allocation=triggered_allocation,
        triggered_allocation_refusal=triggered_allocation_refusal,
        triggered_allocation_history=triggered_allocation_history,
        triggered_allocation_history_refusal=triggered_allocation_history_refusal,
        group_data=payload.group_data,
        explore=captures,
        overview=overview,
        overviews=overviews,
        exploratory_metrics=shown_models,
        offered_metrics=offered,
        health=health_report,
        config=config,
        computed_at=dt.datetime.now(dt.UTC),
        view_multiplicity=definition.plan.view_multiplicity,
        interactions=scan,
        interaction_source_unverified=interactions is not None and scan is None,
    )


def dashboard_interaction_scan(
    snapshot: DashboardSnapshot,
    *,
    metric: str,
    population: Literal["assigned", "triggered"],
) -> InteractionScan | None:
    """Look up a planned interaction metric from the assigned population only."""
    scan = snapshot.interactions
    if population != "assigned" or scan is None:
        return None
    return scan if any(item.name == metric for item in scan.plan.metrics) else None


_DEFINITION_REQUIRED = "the dashboard needs an experiment built by from_definitions"


def _refuse_design(mechanism: str) -> NoReturn:
    refuse(
        _UNSUPPORTED_EXPERIMENT,
        reason=(
            f"the experiment declares a {mechanism} design; read its estimates with "
            "run(experiment, reader)"
        ),
        mechanism=mechanism,
    )


def _supported_experiment(binding: SourceBinding) -> ExperimentDefinition:
    try:
        definition: ExperimentDefinition | None = _experiment_definition_binding(binding)
    except AttributeError:
        definition = None
    if definition is None:
        refuse(_UNSUPPORTED_EXPERIMENT, reason=_DEFINITION_REQUIRED)
    if definition.design is not None:
        _refuse_design(definition.design.mechanism)
    return definition


def _recorded_definition(experiment: Experiment) -> Mapping[str, object]:
    """The experiment definition ``experiment`` records, refused as preparation refuses it."""
    if experiment.analysis_context.get("family") == "contrast":
        refuse(CONTRAST_UNAVAILABLE, method="experiment")
    recorded = experiment.analysis_context.get("experiment")
    if not isinstance(recorded, Mapping):
        refuse(_UNSUPPORTED_EXPERIMENT, reason=_DEFINITION_REQUIRED)
    design = recorded.get("design")
    if isinstance(design, Mapping):
        _refuse_design(str(design.get("mechanism")))
    # A recorded definition is a JSON object, so its keys are already strings.
    return {str(key): value for key, value in recorded.items()}


def _entry_name(entry: object) -> str:
    return entry if isinstance(entry, str) else str(getattr(entry, "metric", entry))


def _declared_primary(definition: ExperimentDefinition) -> str:
    primaries = [_entry_name(entry) for entry in definition.plan.primaries]
    if len(primaries) != 1:
        refuse(
            _UNSUPPORTED_EXPERIMENT,
            reason="exactly one declared primary metric is required",
            primaries=tuple(primaries),
        )
    return primaries[0]


def _declared_arms(definition: ExperimentDefinition, config: DashboardConfig) -> tuple[str, str]:
    control = definition.control_group
    labels = tuple(config.expected_allocation)
    if control not in labels:
        refuse(
            _INVALID_CONFIG,
            reason=(f"expected_allocation must include the experiment's control arm {control!r}"),
            control=control,
            arms=labels,
        )
    treatment = next(label for label in labels if label != control)
    return control, treatment


def _declared_metrics(
    binding: SourceBinding, definition: ExperimentDefinition
) -> tuple[Metric, ...]:
    """Declared metric models in plan order: primary, secondaries, guardrails."""
    by_name = {metric.name: metric for metric in binding.metrics}
    ordered = [by_name.pop(name) for name in definition.metric_names if name in by_name]
    return tuple(ordered) + tuple(by_name.values())


def _allocation_check(
    capture: DashboardCapture,
    config: DashboardConfig,
    *,
    population: Literal["assigned", "triggered"] = "assigned",
) -> tuple[SRMResult | None, tuple[str, str] | None]:
    """Return one population's allocation check, preserving NotApplicable as a refusal."""
    try:
        result = _srm_binding(
            capture.binding,
            expected=dict(config.expected_allocation),
            population=population,
            observations=capture.observations,
        )
    except CapabilityError as exc:
        return None, (exc.code, str(exc))
    if isinstance(result, SRMResult):
        return result, None
    return None, (_ALLOCATION_NOT_APPLICABLE, str(getattr(result, "reason", result)))


def _allocation_history(
    binding: SourceBinding,
    allocation_refusal: tuple[str, str] | None,
    *,
    population: Literal["assigned", "triggered"] = "assigned",
) -> tuple[pa.Table | None, tuple[str, str] | None]:
    """The assigned-population daily/cumulative allocation history, or its refusal.

    Skipped entirely when the allocation check itself was refused: a caller
    that could not run that check gets no history query either, and the
    snapshot inherits the same code/reason instead of a second, redundant
    refusal. A source that declines the history capability yields a
    non-passing health item, exactly like the allocation check itself; the
    exception is not retained, only its coded message.
    """
    if allocation_refusal is not None:
        return None, allocation_refusal
    try:
        table = _allocation_history_binding(binding, population=population)
    except CapabilityError as exc:
        return None, (exc.code, str(exc))
    return table, None


def _require_treatment_arm(estimates: Sequence[LiftEstimate], *, treatment: str) -> None:
    arms = {estimate.group_id for estimate in estimates}
    if len(arms) > 1:
        refuse(
            _UNSUPPORTED_EXPERIMENT,
            reason="more than one treatment arm was estimated",
            arms=tuple(sorted(arms)),
        )
    if arms and arms != {treatment}:
        refuse(
            _INVALID_CONFIG,
            reason=f"expected_allocation names treatment arm {treatment!r}, results name another",
            configured=treatment,
            observed=tuple(sorted(arms)),
        )


def _dashboard_row(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """The dashboard's view of a readout row.

    Only switchback contrast rows are affected. A saved row from before percent lift carries
    the ``not_recorded`` sentinel, which is not a reason to show. A switchback row with no
    percent point shows its additive effect on the absolute scale.
    """
    switchback = is_switchback_contrast_row(row)
    if row.get("relative_unavailable_reason") == "not_recorded":
        row = {**row, "relative_unavailable_reason": None}
    if not switchback or row.get("lift") is not None or row.get("abs_diff") is None:
        return row
    alpha = row.get("abs_alpha")
    return {
        **row,
        "lift": row["abs_diff"],
        "value_scale": "absolute",
        "lower": row.get("abs_lb"),
        "higher": row.get("abs_ub"),
        "level": None if alpha is None else 1.0 - float(alpha),
        "open_side": row.get("abs_open_side"),
    }


def enriched_rows(
    estimates: Sequence[LiftEstimate | BreakoutEstimate],
) -> tuple[Mapping[str, ReadoutValue], ...]:
    """Convert estimates while carrying their retained collection qualifications."""
    rows = estimates_to_readout(estimates)
    if len(rows) != len(estimates):
        refuse(
            _INVALID_SNAPSHOT,
            reason="the readout adapter returned a different row count than estimates",
            rows=len(rows),
            estimates=len(estimates),
        )
    metadata = getattr(estimates, "metadata", None)
    interpretation = interpret_readout(estimates, metadata)
    return tuple(
        MappingProxyType(
            {
                **row,
                "alternative": estimate.alternative,
                **readout_evidence_columns(interpretation, estimate),
            }
        )
        for row, estimate in zip(rows, estimates, strict=True)
    )


def _analysis_integrity_qualification(group) -> str:
    status = group.integrity_status
    population = group.population or "unknown"
    label = (
        "Analysis assignment check (assigned population)"
        if population == "assigned"
        else f"Analysis integrity check ({population} population)"
    )
    if status == "not_checked_missing_declaration":
        if group.integrity_code == "integrity.allocation_scheme_missing":
            detail = "the allocation scheme is not declared on the analysis design"
        elif group.integrity_code == "integrity.allocation_missing_or_nonconstant":
            detail = "the declared target allocation weights are missing or nonconstant"
        else:
            detail = "the required assignment declaration is incomplete"
        text = f"{label}: not checked — {detail}"
    elif status == "unknown":
        text = f"{label}: unknown; missing integrity metadata is not a pass"
    else:
        text = f"{label}: {status}"
    if group.integrity_code:
        text += f" (code {group.integrity_code})"
    return text + "."


def _dashboard_allocation_qualification(
    snapshot: DashboardSnapshot, population: str | None
) -> tuple[str, bool]:
    selected = population or _default_population(snapshot)
    if selected == "triggered":
        allocation = snapshot.triggered_allocation
        refusal = snapshot.triggered_allocation_refusal
        name = "Dashboard triggered-population balance check"
    else:
        allocation = snapshot.allocation
        refusal = snapshot.allocation_refusal
        name = "Dashboard allocation check"
    expected_weights = snapshot.config.expected_allocation
    total_weight = sum(expected_weights.values())
    expected = " / ".join(
        f"{arm} {100 * weight / total_weight:g}%" for arm, weight in expected_weights.items()
    )
    prefix = f"{name} ({selected}, configured expected {expected})"
    if allocation is None:
        code, reason = refusal or ("", "")
        state = "not run" if code == _ALLOCATION_NOT_APPLICABLE else "unavailable"
        detail = f": {reason} (code {code})" if code else f": {reason}" if reason else ""
        return f"{prefix}: {state}{detail}.", False
    state = "mismatch detected" if allocation.is_srm else "no mismatch detected"
    detail = allocation_verdict(
        allocation, population=cast(Literal["assigned", "triggered"], selected)
    )
    evidence = allocation_evidence(allocation)
    return f"{prefix}: {state}. {detail}. {evidence}", allocation.is_srm


def readout_interpretation_text(
    snapshot: DashboardSnapshot,
    *,
    rows: Sequence[Any] | None = None,
    collection: LiftEstimates | None = None,
) -> str:
    """Render source, analysis-integrity, and dashboard allocation qualifications."""
    collection = snapshot.readout_collection if collection is None else collection
    rows = (snapshot.estimates if collection is None else collection) if rows is None else rows
    metadata = None if collection is None else collection.metadata
    interpretation = interpret_readout(rows, metadata)
    selected_population = (
        next(iter(snapshot.population_estimates))
        if len(snapshot.population_estimates) == 1
        else _default_population(snapshot)
    )
    groups = [
        group for group in interpretation.groups if group.population in (None, selected_population)
    ]
    rendered = []
    if selected_population == "triggered":
        assigned_collection = snapshot.population_collections.get("assigned")
        assigned_metadata = None if assigned_collection is None else assigned_collection.metadata
        assigned_rows = (
            snapshot.population_estimates.get("assigned", ())
            if assigned_collection is None
            else assigned_collection
        )
        assigned = interpret_readout(assigned_rows, assigned_metadata)
        assignment_groups = {
            group.source_snapshot_id: group
            for group in assigned.groups
            if group.population == "assigned"
        }
        if assignment_groups:
            for source_id, group in assignment_groups.items():
                rendered.append(
                    f"Source snapshot: {source_id or 'unknown'}\n"
                    + _analysis_integrity_qualification(group)
                )
        else:
            rendered.append(
                "Source snapshot: unknown\n"
                "Analysis assignment check (assigned population): unknown; "
                "missing integrity metadata is not a pass."
            )
    for group in groups:
        population = group.population or selected_population
        allocation_text, mismatch = _dashboard_allocation_qualification(snapshot, population)
        analysis_text = _analysis_integrity_qualification(group)
        qualifications = (
            (allocation_text, analysis_text) if mismatch else (analysis_text, allocation_text)
        )
        rendered.append(
            f"Source snapshot: {group.source_snapshot_id or 'unknown'}\n"
            + "\n".join(qualifications)
            + "\n"
            + render_readout_text(replace(interpretation, groups=(group,)))
        )
    return "\n\n".join(rendered)


# Shared read-only accessors for the rendering layer.


def decision_rows(
    snapshot: DashboardSnapshot, *, population: str | None = None
) -> tuple[Mapping[str, Any], ...]:
    """Decision rows for one population; triggered is the default when captured."""
    selected = population or _default_population(snapshot)
    rows = snapshot.display_readout_rows
    if selected != _default_population(snapshot):
        rows = enriched_rows(
            snapshot.population_collections.get(
                selected, snapshot.population_estimates.get(selected, ())
            )
        )
    return tuple(
        row
        for row in rows
        if row.get("method_role") == "decision"
        and row.get("analysis_population", "assigned") == selected
    )


def _default_population(snapshot: DashboardSnapshot) -> Literal["assigned", "triggered"]:
    return "triggered" if "triggered" in snapshot.population_estimates else "assigned"


def _population_snapshot(
    snapshot: DashboardSnapshot, population: Literal["assigned", "triggered"]
) -> DashboardSnapshot:
    """Return the captured state scoped to one population for a standalone section."""
    if population not in snapshot.population_estimates and not (
        population == "assigned" and not snapshot.population_estimates
    ):
        refuse(_UNAVAILABLE_POPULATION, population=population)
    is_default = population == _default_population(snapshot)
    estimates = snapshot.population_estimates.get(population, snapshot.estimates)
    collection = snapshot.population_collections.get(population, snapshot.readout_collection)
    if collection is None:
        collection = LiftEstimates(estimates)
    allocation = snapshot.triggered_allocation if population == "triggered" else snapshot.allocation
    allocation_refusal = (
        snapshot.triggered_allocation_refusal
        if population == "triggered"
        else snapshot.allocation_refusal
    )
    history = (
        snapshot.triggered_allocation_history
        if population == "triggered"
        else snapshot.allocation_history
    )
    history_refusal = (
        snapshot.triggered_allocation_history_refusal
        if population == "triggered"
        else snapshot.allocation_history_refusal
    )
    overview = snapshot.overviews.get(population, snapshot.overview)
    return replace(
        snapshot,
        estimates=tuple(estimates),
        readout_collection=collection,
        population_collections=snapshot.population_collections or {population: collection},
        population_estimates={population: tuple(estimates)},
        readout_rows=snapshot.readout_rows if is_default else enriched_rows(collection),
        allocation=allocation,
        allocation_refusal=allocation_refusal,
        allocation_history=history,
        allocation_history_refusal=history_refusal,
        group_data=tuple(
            row for row in snapshot.group_data if row.analysis_population == population
        ),
        explore={key: capture for key, capture in snapshot.explore.items() if key[0] == population},
        overview=overview,
        overviews={population: overview} if overview is not None else {},
    )


def row_for_metric(
    snapshot: DashboardSnapshot, metric: str, *, population: str | None = None
) -> Mapping[str, Any] | None:
    """The selected population's decision row for one metric, or ``None``."""
    return next(
        (
            row
            for row in decision_rows(snapshot, population=population)
            if row.get("metric") == metric
        ),
        None,
    )


def estimate_for_metric(
    snapshot: DashboardSnapshot, metric: str, *, population: str | None = None
) -> LiftEstimate | None:
    """The selected population's original decision estimate for one metric, or ``None``."""
    selected = population or _default_population(snapshot)
    return next(
        (
            estimate
            for estimate in snapshot.population_estimates.get(selected, snapshot.estimates)
            if estimate.metric == metric and estimate.method_role == "decision"
        ),
        None,
    )


def added_row(snapshot: DashboardSnapshot, metric: str) -> Mapping[str, Any] | None:
    """An added metric's whole-experiment decision row from the overview, or ``None``.

    The row carries the overview family's correction: its discovery flag and, when selected,
    its FCR-adjusted interval. ``None`` when the metric's read was refused or left no row.
    """
    overview = snapshot.overview
    if overview is None:
        return None
    rows = [row for row in overview.exploratory if row.metric == metric]
    return next((row for row in enriched_rows(rows) if row.get("method_role") == "decision"), None)


def metric_model(snapshot: DashboardSnapshot, metric: str) -> Metric | None:
    """The declared or added metric definition for one metric name, or ``None``."""
    return next((model for model in all_metrics(snapshot) if model.name == metric), None)


def all_metrics(snapshot: DashboardSnapshot) -> tuple[Metric, ...]:
    """Declared metrics in plan order, then the added exploratory metrics."""
    return (*snapshot.metrics, *snapshot.exploratory_metrics)


def metric_names(snapshot: DashboardSnapshot) -> tuple[str, ...]:
    """Declared metric names in plan order."""
    return tuple(model.name for model in snapshot.metrics)


def require_metric(snapshot: DashboardSnapshot, metric: str | None) -> Metric:
    """The declared metric definition, refusing a missing or undeclared name."""
    if metric is None:
        refuse(_INVALID_VIEW, reason="this view needs one explicit metric")
    model = metric_model(snapshot, metric)
    if model is None:
        refuse(
            _INVALID_VIEW,
            reason=f"metric {metric!r} is not declared on this experiment",
            metric=metric,
            declared=metric_names(snapshot),
        )
    return model


# Optional exploration: every view is captured with the headline, then only looked up.

# Each state the dashboard can ask of the source: (view, completed windows only). The completed
# gate is a cumulative maturity rule, so daily values and segments have only the open state.
_CAPTURED_STATES: tuple[tuple[str, bool], ...] = (
    ("cumulative_lift", False),
    ("cumulative_lift", True),
    ("cumulative_values", False),
    ("cumulative_values", True),
    ("daily_values", False),
    ("segments", False),
)
# Absolute per-arm values are computed per metric, with no cross-metric correction.
_INDEPENDENT_VIEWS = frozenset({"cumulative_values", "daily_values"})
# Views whose correction never spans metrics, so one read serves every added metric: values have
# none, and the segmented as-of Bonferroni divisor counts segments only (BH there is refused).
# Segments are excluded: under a BH breakout policy one read is one metric x arm x segment family.
_BATCHED_VIEWS = frozenset({"cumulative_lift", "cumulative_values", "daily_values"})
# The overview's inputs, read for its exploratory family and never served by ``load_explore``:
# the added metrics' whole-window rows, and every metric's uncorrected segment rows for one
# declared breakout.
_OVERVIEW_WHOLE = "overview_whole"
_OVERVIEW_SEGMENTS = "overview_segments"


def _offered_metrics(binding: SourceBinding, config: DashboardConfig) -> tuple[Metric, ...]:
    """Every saved metric the definitions offer; all are read and counted, shown or not.

    A source with no saved definitions offers none; asking it to show a metric is refused with
    its coded reason.
    """
    try:
        return tuple(available_metrics(binding))
    except CodedError as exc:
        if config.exploratory_metrics or exc.code != _EXPLORATORY_SOURCE_LIMITED:
            raise
        return ()


def _shown_metrics(offered: Sequence[Metric], names: Sequence[str]) -> tuple[Metric, ...]:
    """The offered metrics named to show, refused unless each is offered."""
    available = {metric.name: metric for metric in offered}
    unknown = [name for name in names if name not in available]
    if unknown:
        refuse(
            _INVALID_CONFIG,
            reason=(
                f"exploratory metrics name metrics the definitions do not offer beyond the "
                f"experiment's own: {unknown!r}"
            ),
            unknown=tuple(unknown),
            available=tuple(available),
        )
    return tuple(available[name] for name in names)


def show_exploratory_metrics(
    snapshot: DashboardSnapshot, names: Sequence[str]
) -> DashboardSnapshot:
    """``snapshot`` showing ``names`` among its offered metrics.

    Every offered metric was read and corrected with the headline, so this reads nothing and
    recomputes nothing: the results, family and captures are the snapshot's own.
    """
    config = replace(snapshot.config, exploratory_metrics=tuple(names))
    shown = _shown_metrics(snapshot.offered_metrics, config.exploratory_metrics)
    return replace(snapshot, config=config, exploratory_metrics=shown)


def _decisions(capture: DashboardExploreCapture | None) -> list[Any]:
    if capture is None:
        return []
    return [row for row in capture.rows if row.method_role == "decision"]


def _overview(
    whole: DashboardExploreCapture | None,
    segments: Mapping[BreakoutChoice, DashboardExploreCapture],
    *,
    refusals: tuple[tuple[str, str, CodedError], ...],
    q: float,
) -> DashboardOverview:
    """Correct the added whole-window rows and every answered segment row as one BH family.

    A metric whose read was refused keeps its own refusal and adds no cells. A cell the family
    cannot take is left out with its reason rather than refusing every other cell.
    """
    exploratory = _decisions(whole)
    scoped = {breakout: _decisions(capture) for breakout, capture in segments.items()}
    cells = [*exploratory, *(row for rows in scoped.values() for row in rows)]
    reasons = [exploratory_family_exclusion(cell) for cell in cells]
    exclusions = tuple(
        _OverviewExclusion(cell.source_snapshot_id, CellKey.from_row(cell), reason)
        for cell, reason in zip(cells, reasons, strict=True)
        if reason is not None
    )
    admitted = [cell for cell, reason in zip(cells, reasons, strict=True) if reason is None]
    try:
        corrected = iter(select_exploratory_family(admitted, q=q))
    except CodedError as exc:
        return DashboardOverview(
            exploratory=(),
            segments={},
            family_size=len(admitted),
            family_q=q,
            family_refusal=copy.copy(exc),
            refusals=refusals,
            exclusions=exclusions,
        )
    results = [
        cell if reason is not None else next(corrected)
        for cell, reason in zip(cells, reasons, strict=True)
    ]
    sizes = {row.family_size for row in results if row.family_size is not None}
    rows = iter(results)
    added = tuple(cast("LiftEstimate", next(rows)) for _ in exploratory)
    captured = {
        breakout: tuple(cast("BreakoutEstimate", next(rows)) for _ in scoped[breakout])
        for breakout in segments
    }
    return DashboardOverview(
        exploratory=added,
        segments=captured,
        family_size=next(iter(sizes), 0),
        family_q=q,
        refusals=refusals,
        exclusions=exclusions,
    )


def _cell_place(cell: Any) -> str:
    dimension = getattr(cell, "dimension", None)
    if dimension is None:
        return "whole experiment"
    return f"{dimension} = {cell.dimension_value}"


def _collection_with_metadata(collection, metadata, rows, **scope):
    rows = tuple(rows)
    return cast(Any, collection)(rows, metadata=partial_metadata(metadata, rows, "filter"), **scope)


def _captured_collection(data):
    scope = (
        {
            "envelope_view": data._envelope_view,
            "completion_policy": data._envelope_completion_policy,
        }
        if isinstance(data, (DailyMetricValues, DailyLiftEstimates))
        else {}
    )
    return partial(_collection_with_metadata, type(data), data.metadata, **scope)


def _capture_explore(
    pinned: SourceBinding,
    *,
    populations: tuple[Literal["assigned", "triggered"], ...],
    names: tuple[str, ...],
    added: tuple[str, ...] = (),
    scopes: tuple[tuple[BreakoutChoice, DashboardBreakoutReads], ...],
) -> tuple[DashboardExploreCapture, ...]:
    return tuple(
        capture
        for population in populations
        for capture in _capture_explore_population(
            pinned,
            population=population,
            names=names,
            added=added,
            scopes=scopes,
        )
    )


def _capture_overview(
    captures: dict[ExploreKey, DashboardExploreCapture],
    *,
    population: Literal["assigned", "triggered"],
    view: str,
    breakout: BreakoutChoice | None,
    declared: tuple[str, ...],
    added: tuple[str, ...],
    read: Callable[[list[str], list[str]], Sequence[Any]],
    collection: Callable[[Iterable[Any]], Sequence[Any]],
) -> None:
    """Capture overview rows and preserve their own readout metadata."""
    key = (population, view, None, False, breakout)
    try:
        answered = read(list(declared), list(added))
    except CodedError:
        parts: list[LiftEstimates | BreakoutEstimates] = []
        for name in (*declared, *added):
            one = (population, view, name, False, breakout)
            try:
                part = cast(
                    LiftEstimates | BreakoutEstimates,
                    read([name] if name in declared else [], [name] if name in added else []),
                )
            except CodedError as exc:
                captures[one] = DashboardExploreCapture.refused(one, exc)
            else:
                part = part.filter(
                    lambda row: getattr(row, "analysis_population", population) == population
                )
                captures[one] = DashboardExploreCapture.answered(
                    one,
                    part,
                    collection=_captured_collection(part),
                )
                parts.append(part)
        if parts:
            merged = parts[0]
            for part in parts[1:]:
                merged = merged.concat(part)
            rows = list(merged)
            metadata = copy.copy(merged.metadata)
        else:
            rows = []
            metadata = None
    else:
        rows = [
            row for row in answered if getattr(row, "analysis_population", population) == population
        ]
        metadata = copy.copy(getattr(answered, "metadata", None))
    collection_factory = partial(_collection_with_metadata, collection, metadata)
    captures[key] = DashboardExploreCapture.answered(key, rows, collection=collection_factory)


def _capture_explore_population(
    pinned: SourceBinding,
    *,
    population: Literal["assigned", "triggered"],
    names: tuple[str, ...],
    added: tuple[str, ...] = (),
    scopes: tuple[tuple[BreakoutChoice, DashboardBreakoutReads], ...],
) -> tuple[DashboardExploreCapture, ...]:
    """Every Explore request ``load_explore`` can serve, answered from the pinned binding.

    The declared metrics' lift is read once per state and scope: that read answers every
    declared metric together and each metric alone, each selection scoped as its own request,
    so each carries its own source snapshot and families. Only when the joint request is
    refused is each metric asked alone. Segment estimates are read for every declared metric
    together and for each alone, because a BH breakout family spans every metric a read
    selects. Absolute values are independent per metric, so one call over every metric serves
    them all; only when that call is refused is each metric asked alone, so one metric's
    refusal never hides another's series. Temporal views are read for the whole experiment and
    through each declared breakout's own reads, as are segments, so one breakout's refusal never
    hides another source of the same property. Source refusals are kept as the original coded
    errors. ``added`` metrics are never read inside the declared metrics' joint family. Where a
    view's correction never spans metrics (``_BATCHED_VIEWS``) one read per scope serves them
    all, and a refused read, or a metric it returns nothing for, is asked alone; segments, whose
    BH family would span every metric in the read, are read one metric at a time. Each declared
    breakout also captures uncorrected segment rows for every declared and ``added`` metric, the
    overview's exploratory family.
    """
    captures: dict[ExploreKey, DashboardExploreCapture] = {}

    def ask(
        reader: SourceBinding | DashboardBreakoutReads,
        view: str,
        metric: str | None,
        *,
        complete: bool,
        breakout: BreakoutChoice | None,
    ) -> DashboardExploreCapture:
        key = (population, view, metric, complete, breakout)
        selected = list(names) if metric is None else [metric]
        try:
            data = _read_view(
                reader, view, selected, complete=complete, added=added, population=population
            )
        except CodedError as exc:
            captures[key] = DashboardExploreCapture.refused(key, exc)
        else:
            captures[key] = DashboardExploreCapture.answered(
                key,
                data,
                collection=_captured_collection(data),
            )
        return captures[key]

    def ask_together_and_alone(
        reader: SourceBinding | DashboardBreakoutReads,
        *,
        complete: bool,
        breakout: BreakoutChoice | None,
    ) -> bool:
        """Capture the declared lift together and per metric from one read; False if refused."""
        binding, dimension = _reader_scope(reader)
        try:
            answered = run_asof_lift_together_and_alone(
                binding,
                metrics=names,
                dimension=dimension,
                completed_windows_only=complete,
                population=population,
            )
        except CodedError:
            return False
        for metric, data in zip((None, *names), answered, strict=True):
            key = (population, "cumulative_lift", metric, complete, breakout)
            captures[key] = DashboardExploreCapture.answered(
                key,
                data,
                collection=_captured_collection(data),
            )
        return True

    whole: tuple[tuple[BreakoutChoice | None, SourceBinding | DashboardBreakoutReads], ...] = (
        (None, pinned),
    )
    for view, complete in _CAPTURED_STATES:
        for breakout, reader in scopes if view == "segments" else (*whole, *scopes):
            shared = (
                view == "cumulative_lift"
                and len(names) > 1
                and ask_together_and_alone(reader, complete=complete, breakout=breakout)
            )
            if not shared:
                joint = ask(reader, view, None, complete=complete, breakout=breakout)
                independent = view in _INDEPENDENT_VIEWS and joint.refusal is None
                for name in names:
                    key = (population, view, name, complete, breakout)
                    if len(names) == 1:
                        captures[key] = replace(joint, metric=name)
                    elif independent:
                        assert joint.collection is not None
                        captures[key] = DashboardExploreCapture.answered(
                            key,
                            [row for row in joint.rows if row.metric == name],
                            collection=joint.collection,
                        )
                    else:
                        ask(reader, view, name, complete=complete, breakout=breakout)
            if not added:
                continue
            if view not in _BATCHED_VIEWS:
                for name in added:
                    ask(reader, view, name, complete=complete, breakout=breakout)
                continue
            # One read serves every added metric; a refused read, or a metric it returns nothing
            # for, is asked alone to keep that metric's own answer.
            try:
                batch = _read_view(
                    reader, view, list(added), complete=complete, added=added, population=population
                )
            except CodedError:
                batch = None
            for name in added:
                rows = [] if batch is None else [row for row in batch if row.metric == name]
                if batch is None or not rows:
                    ask(reader, view, name, complete=complete, breakout=breakout)
                else:
                    key = (population, view, name, complete, breakout)
                    captures[key] = DashboardExploreCapture.answered(
                        key,
                        rows,
                        collection=_captured_collection(batch),
                    )

    if added:
        _capture_overview(
            captures,
            population=population,
            view=_OVERVIEW_WHOLE,
            breakout=None,
            declared=(),
            added=added,
            read=lambda _, added_names: run_whole_window(
                pinned,
                metrics=[],
                population=population,
                **({"exploratory_metrics": added_names} if added_names else {}),
            ),
            collection=LiftEstimates,
        )
    for breakout, reader in scopes:
        _capture_overview(
            captures,
            population=population,
            view=_OVERVIEW_SEGMENTS,
            breakout=breakout,
            declared=names,
            added=added,
            read=lambda declared, added_names, reader=reader: reader.uncorrected_segments(
                metrics=declared,
                population=population,
                **({"exploratory_metrics": added_names} if added_names else {}),
            ),
            collection=BreakoutEstimates,
        )
    return tuple(captures.values())


def _reader_scope(
    reader: SourceBinding | DashboardBreakoutReads,
) -> tuple[SourceBinding, str | None]:
    """The binding a scope reads and its breakout property, ``None`` for the whole experiment.

    A breakout reader reads its own narrowed binding by its property; the whole experiment
    reads the pinned binding undivided.
    """
    if isinstance(reader, DashboardBreakoutReads):
        return reader.binding, reader.breakout.property
    return reader, None


def _read_view(
    reader: SourceBinding | DashboardBreakoutReads,
    view: str,
    selected: list[str],
    *,
    complete: bool,
    added: tuple[str, ...],
    population: Literal["assigned", "triggered"],
) -> Any:
    """One view for ``selected``; added metrics go through ``exploratory_metrics``."""
    binding, dimension = _reader_scope(reader)
    declared = [name for name in selected if name not in added]
    extra = [name for name in selected if name in added]
    kwargs: dict[str, Any] = ({"exploratory_metrics": extra} if extra else {}) | {
        "population": population
    }
    if view == "cumulative_lift":
        return run_asof_lift(
            binding,
            metrics=declared,
            dimension=dimension,
            completed_windows_only=complete,
            **kwargs,
        )
    if view == "daily_values":
        return run_daily(binding, metrics=declared, dimension=dimension, **kwargs)
    if view == "cumulative_values":
        return run_asof(
            binding,
            metrics=declared,
            dimension=dimension,
            completed_windows_only=complete,
            **kwargs,
        )
    return run_breakout(binding, metrics=declared, **kwargs)


def _captured(snapshot: DashboardSnapshot, key: ExploreKey, *, metric: str | None) -> Any:
    """A fresh collection of one captured view, or a fresh copy of its original refusal."""
    capture = snapshot.explore.get(key)
    if capture is None:
        _, view, _, complete, breakout = key
        refuse(
            _INVALID_VIEW,
            reason="this snapshot did not capture that view; prepare a new snapshot",
            view=view,
            metric=metric,
            completed_windows_only=complete,
            breakout=breakout,
        )
    return capture.load()


def load_explore(
    experiment: Experiment,
    *,
    snapshot: DashboardSnapshot,
    metric: str | None,
    view: ExploreView,
    completed_windows_only: bool = False,
    breakout: tuple[str | None, str] | None = None,
    population: Literal["assigned", "triggered"] | None = None,
) -> DailyLiftEstimates | DailyMetricValues | BreakoutEstimates:
    """Load exactly the one advanced view a caller asked for.

    A lookup into the views captured with the headline by :func:`prepare_dashboard`: it
    reads no warehouse, never reruns the headline family, the allocation check, or
    materialization, and so cannot disagree with the snapshot or change a verdict.
    ``experiment`` only proves the caller still holds the experiment the snapshot was
    prepared from; nothing is resolved or read through it. Each call returns a fresh
    collection; a state the source refused at capture raises its original coded error.
    ``metric=None`` selects every declared metric in snapshot order; a metric name selects
    just that metric.

    ``breakout`` names one declared ``(source, dimension)`` choice. Segment
    views require it when breakouts are declared; the temporal views break
    their series out by it. Each choice was read through that declared
    breakout alone, so another source of the same property, or its refusal,
    never appears in it. Without it a temporal view is the whole experiment.
    """
    if view not in get_args(ExploreView):
        refuse(_INVALID_VIEW, reason=f"unknown view {view!r}", view=view, metric=metric)
    if metric is not None:
        require_metric(snapshot, metric)
    _require_same_experiment(experiment, snapshot, metric=metric, view=view)
    if view in ("daily_values", "segments") and completed_windows_only:
        refuse(
            _INVALID_VIEW,
            reason=(
                f"completed windows only is a cumulative maturity gate; {view} cannot honour it"
            ),
            view=view,
            metric=metric,
        )
    selected_population = population or _default_population(snapshot)
    if view == "segments":
        return _load_segments(
            snapshot=snapshot,
            metric=metric,
            breakout=breakout,
            population=selected_population,
        )
    if breakout is not None:
        breakout = _declared_breakout(snapshot, breakout, view=view, metric=metric)
    return _captured(
        snapshot,
        (selected_population, view, metric, completed_windows_only, breakout),
        metric=metric,
    )


def _require_same_experiment(
    experiment: Experiment, snapshot: DashboardSnapshot, *, metric: str | None, view: str
) -> None:
    """Refuse an experiment whose definition or metrics differ from the snapshot's."""
    definition = _recorded_definition(experiment)
    if (
        definition.get("name") != snapshot.experiment_name
        or _binding_fingerprint(definition, experiment.metrics) != snapshot.binding_fingerprint
    ):
        refuse(
            _INVALID_VIEW,
            reason="the supplied analysis binding differs from the prepared snapshot",
            snapshot_experiment=snapshot.experiment_name,
            analysis_experiment=definition.get("name"),
            metric=metric,
            view=view,
        )


def _declared_breakout(
    snapshot: DashboardSnapshot,
    breakout: tuple[str | None, str],
    *,
    view: str,
    metric: str | None,
) -> BreakoutChoice:
    """The caller's choice, refused unless the experiment declares exactly it."""
    source, dimension = breakout
    requested = (source, dimension)
    if requested not in snapshot.breakouts:
        refuse(
            _INVALID_VIEW,
            reason=f"{requested!r} is not a declared breakout of this experiment",
            view=view,
            metric=metric,
            requested=requested,
            declared=snapshot.breakouts,
        )
    return requested


def _load_segments(
    *,
    snapshot: DashboardSnapshot,
    metric: str | None,
    breakout: tuple[str | None, str] | None,
    population: Literal["assigned", "triggered"],
) -> BreakoutEstimates:
    if not snapshot.breakouts:
        # A truthful empty state: no declared breakouts, so nothing was captured or needed.
        return BreakoutEstimates()
    if breakout is None:
        refuse(
            _INVALID_VIEW,
            reason="a segment view needs one declared (source, dimension) choice",
            view="segments",
            metric=metric,
            declared=snapshot.breakouts,
        )
    choice = _declared_breakout(snapshot, breakout, view="segments", metric=metric)
    source, dimension = choice
    estimates = _captured(snapshot, (population, "segments", metric, False, choice), metric=metric)
    # A registered sequential readout answers its registered dimension whatever the scope.
    return BreakoutEstimates(
        estimate
        for estimate in estimates
        if estimate.dimension == dimension
        and estimate.method_role == "decision"
        and (source is None or estimate.source == source)
    )
