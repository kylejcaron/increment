"""Immutable source-scoped readout identities and portable result metadata.

This module intentionally has no query-layer dependencies.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from datetime import date, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, NoReturn, cast

from pydantic import Field, PrivateAttr, field_serializer, field_validator, model_validator
from pydantic_core import PydanticCustomError

from increment._canonical import _jcs_float, canonical_digest_bytes, canonical_json_bytes
from increment._immutable import _FrozenMapping
from increment._multiplicity import MultiplicityFamily
from increment.declarations import (
    _CELL_KEY_INVALID_REFUSAL,
    CellKey,
    HypothesisKey,
    IntegrityResult,
    Population,
    PopulationRoster,
    _ReadoutModel,
    freeze,
    serialize_day_axis,
    thaw,
)
from increment.declarations import (
    ArmHypothesisKey as ArmHypothesisKey,
)
from increment.declarations import (
    ContrastHypothesisKey as ContrastHypothesisKey,
)
from increment.declarations import (
    IntegrityStatus as IntegrityStatus,
)
from increment.declarations import (
    SegmentHypothesisKey as SegmentHypothesisKey,
)
from increment.errors import (
    InvalidRequestError,
    UnsupportedRequestError,
    WireFormatError,
    refusals,
    refuse,
)
from increment.estimation._readout_refusals import LEGACY_SAMPLING_UNRECONSTRUCTIBLE
from increment.estimation._readout_refusals import (
    refuse_legacy_sampling as refuse_legacy_sampling,
)
from increment.estimation._relative_posterior import RelativeStudentTState
from increment.estimation._sequential_likelihood import LikelihoodCertificate
from increment.estimation.advisory import ReadoutAdvisory
from increment.estimation.decision_types import (
    AdvisoryKey,
    AsymptoticSequentialEvidence,
    DecisionComputation,
    EValueEvidence,
    MethodHypothesisKey,
    PValueEvidence,
)
from increment.estimation.priors import Prior, prior_from_payload
from increment.estimation.results import RelativePosteriorModel
from increment.estimation.sequential_result import AsymptoticSequentialResult
from increment.sequential_state import SequentialCheckpoint, SequentialSnapshot

if TYPE_CHECKING:
    from increment.kernel.contracts import View


@dataclass(frozen=True, slots=True)
class ScopedReadout:
    collection: Any
    scope: View | None
    options: Mapping[str, object]
    analysis_spec_hash: str | None = None


@dataclass(frozen=True, slots=True)
class ReadoutAssembly:
    rows: tuple[Any, ...]
    metadata: Any
    source: Any
    sequential_snapshot: Any = None

    def __iter__(self):
        return iter(self.rows)


def row_metric_side(row: object) -> str | None:
    """The row's rejection side in its metric's preference order. ``None`` when the
    row has no such method, or when its sampling reference is refused as legacy; such a
    row keeps the reading its interval alone supports.
    """
    method = getattr(row, "metric_rejection_side", None)
    if method is None:
        return None
    try:
        return method()
    except InvalidRequestError:
        return None


_UNREPRESENTABLE_INTERVAL = "readout.cell.interval_not_representable"


def unrepresentable_interval_code(row: object) -> str | None:
    """Return the code a daily mean carries when its log-scale interval is unrepresentable.

    Other rows may set ``interval_unavailable_reason`` to codes of their own, so only this
    code counts.
    """
    code = getattr(row, "interval_unavailable_reason", None)
    return code if code == _UNREPRESENTABLE_INTERVAL else None


_REFUSALS = refusals(
    InvalidRequestError,
    {
        "readout.cell.key_invalid": _CELL_KEY_INVALID_REFUSAL,
        "readout.collection.mutation_unsupported": "Collection mutation {operation} is unsupported for {model}",
        "readout.collection.concat_type_mismatch": "Cannot concatenate {left} and {right}",
        "readout.collection.concat_cell_collision": "Conflicting cell {cell_key} across snapshots {snapshot_ids}",
        "readout.collection.duplicate_cell_key": "Duplicate cell {cell_key} in source {source_snapshot_id}",
        "readout.failure.hypothesis_key_collision": "Failure hypothesis {hypothesis} maps to multiple cells {cell_keys}",
        "readout.collection.concat_metadata_mismatch": "Metadata differs for snapshots {snapshot_ids}: {fields}",
        "readout.legacy.sampling_unreconstructible": LEGACY_SAMPLING_UNRECONSTRUCTIBLE,
    },
)
_UNSUPPORTED_REFUSALS = refusals(
    UnsupportedRequestError,
    {
        "readout.scope.source_digest_unavailable": "No source digest for {source} via {route}",
        "readout.scope.request_not_canonical": "Request cannot be canonicalized: {fields}",
        "readout.legacy.scope_unreconstructible": "Legacy scope cannot be reconstructed for {source}: {missing_fields}; {remedy}",
    },
)
_CELL_FAILURE_REFUSALS = refusals(
    InvalidRequestError,
    {
        # Templates name {observed_arms} (and {unobserved_arm}) so only producers that know which
        # arm lacks observations render them; other contexts fall back to code and context.
        "readout.cell.missing_arm": (
            "Metric {metric} has no observations for requested arm {group_id} (observed arms: "
            "{observed_arms}); check the observed group label and control spelling, then "
            "correct the source or requested contrast and rerun"
        ),
        "readout.cell.missing_metric_observations": (
            "Metric {metric} has no usable observations for arm {unobserved_arm} (arms with "
            "observations: {observed_arms}); check the metric's missing-value policy and the "
            "values available in that arm, then correct the data or policy and rerun"
        ),
        "readout.cell.unsupported_request": "Requested cell is unsupported: {reason}",
        "readout.cell.interval_not_representable": (
            "The interval for this daily arm mean is unavailable: its log-scale bounds are "
            "outside the representable float range; the point estimate is kept"
        ),
    },
)
_WIRE_REFUSALS = refusals(
    WireFormatError,
    {
        "readout.serialization.unsupported_version": "Unsupported envelope {kind} version {received}; supported {supported}. {remedy}",
        "readout.serialization.model_mismatch": "Collection {collection} does not contain row model {row_model}{route_suffix}",
        "readout.serialization.duplicate_cell_key": "Duplicate serialized cell {cell_key} in {source_snapshot_id}",
        "readout.serialization.noncanonical_order": "Serialized {section} is not canonically ordered",
        "readout.serialization.identity_mismatch": "Serialized identity mismatch for {source_snapshot_id}: {reason} ({cell_key})",
        "readout.serialization.duplicate_object_key": "Duplicate JSON object key {key}",
        "readout.serialization.sequential_snapshot_required": "Serialized checkpoints require sequential snapshot {checkpoint_ids}",
    },
)

SamplingEvidence = PValueEvidence | EValueEvidence | AsymptoticSequentialEvidence


class CellFailure(_ReadoutModel):
    hypothesis: HypothesisKey
    code: str
    context: Mapping[str, Any]


class SamplingInference(_ReadoutModel):
    available: bool
    evidence: SamplingEvidence | None = None
    reason_code: str | None = None
    reason_context: Mapping[str, Any] | None = None

    @field_validator("evidence", mode="before")
    @classmethod
    def _decode_infinite_evidence(cls, value):
        if isinstance(value, Mapping) and isinstance(value.get("log_e"), Mapping):
            marker = value["log_e"]
            if marker == {"special": "negative_infinity"}:
                return {**value, "log_e": float("-inf")}
            if marker == {"special": "positive_infinity"}:
                return {**value, "log_e": float("inf")}
        return value

    @field_serializer("evidence", mode="wrap", when_used="json")
    def _serialize_infinite_evidence(self, value, handler):
        from math import isinf

        payload = handler(value)
        if isinstance(value, EValueEvidence) and isinf(value.log_e):
            payload = dict(payload)
            payload["log_e"] = {
                "special": "negative_infinity" if value.log_e < 0 else "positive_infinity"
            }
        return payload


SamplingInference.model_rebuild(
    _types_namespace={
        "HypothesisKey": HypothesisKey,
        "LikelihoodCertificate": LikelihoodCertificate,
        "SequentialCheckpoint": SequentialCheckpoint,
        "AsymptoticSequentialResult": AsymptoticSequentialResult,
    }
)


class PosteriorInference(_ReadoutModel):
    available: bool | None = None
    model: Literal["normal", "mixture", "student_t_normal"] | None = None
    scale: Literal["log", "linear"] | None = None
    prior: Prior | None = None
    reason_code: str | None = None
    reason_context: Mapping[str, Any] | None = None
    relative_model: RelativePosteriorModel | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    student_t_state: RelativeStudentTState | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore declared defaults while retaining the recorded posterior state."""
        values = cast("dict[str, Any]", state["__dict__"])
        restored = type(self).model_validate(values)
        super().__setstate__({**state, "__dict__": {**values, **restored.__dict__}})

    @field_validator("prior", mode="before")
    @classmethod
    def _decode_prior(cls, value: object) -> object:
        return None if value is None else prior_from_payload(value)


class CellRecord(_ReadoutModel):
    cell: CellKey
    source_snapshot_id: str
    failure: CellFailure | None = None
    sampling: SamplingInference | None = None
    posterior: PosteriorInference | None = None
    advisories: tuple[ReadoutAdvisory, ...] = ()
    source_content_digest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    artifact_manifest_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    artifact_relation_digests: tuple[tuple[str, str], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def _canonical_advisories(self):
        ordered = tuple(
            sorted(
                self.advisories,
                key=lambda item: (
                    item.code,
                    canonical_json_bytes(thaw(item.context)),
                    item.severity,
                    item.message,
                ),
            )
        )
        object.__setattr__(self, "advisories", ordered)
        return self


#: Typed advisories keyed by the full retained identity of the cell they qualify.
CellAdvisories = Mapping[CellKey, tuple[ReadoutAdvisory, ...]]


def _advisory_identity(key: AdvisoryKey) -> list[tuple[str, Any]]:
    """The row fields, with their values, that an advisory key names."""
    if isinstance(key, MethodHypothesisKey):
        return [*_advisory_identity(key.hypothesis), ("method", key.method)]
    return [(item.name, getattr(key, item.name)) for item in fields(key)]


def cell_advisories[K: AdvisoryKey](
    rows: Iterable[Any], advisories: Mapping[K, Iterable[ReadoutAdvisory]]
) -> dict[CellKey, tuple[ReadoutAdvisory, ...]]:
    """Key advisories by the full cell of each row they qualify.

    A row takes the advisories of every key whose fields it carries with equal
    values: a key bound to a method reaches that method's rows, a key bound to no
    method qualifies a failure rather than a row and reaches none, and an unbound
    hypothesis key, local to one invocation, reaches all of its method siblings.
    """
    produced = tuple(rows)
    keyed: dict[CellKey, dict[str, ReadoutAdvisory]] = {}
    for key, items in advisories.items():
        identity = _advisory_identity(key)
        for row in produced:
            if all(getattr(row, name, None) == value for name, value in identity):
                keyed.setdefault(CellKey.from_row(row), {}).update(
                    (item.model_dump_json(), item) for item in items
                )
    return {cell: tuple(values.values()) for cell, values in keyed.items()}


def result_methods(results: Iterable[Any]) -> set[str]:
    """The methods named by an invocation's result rows."""
    return {method for row in results if (method := getattr(row, "method", None)) is not None}


def collect_advisories[K: AdvisoryKey](
    collected: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]],
    advisories: Mapping[K, Iterable[ReadoutAdvisory]],
    methods: Iterable[str],
) -> None:
    """Add one estimator invocation's advisories, bound to each of *methods*, the
    methods it ran.

    A key already bound keeps its binding. With no method named, the invocation
    produced no rows, so its keys are bound to no method: they qualify its failure,
    not any method's rows.
    """
    names: tuple[str | None, ...] = tuple(sorted(set(methods))) or (None,)
    for key, items in advisories.items():
        targets = (
            [key]
            if isinstance(key, MethodHypothesisKey)
            else [MethodHypothesisKey(key, name) for name in names]
        )
        for target in targets:
            collected[target] = (*collected.get(target, ()), *items)


#: Advisories by cell identity ``(metric, group_id, estimand, dimension,
#: dimension_value, method)``; a ``None`` method holds those bound to no method.
AdvisoryIndex = dict[tuple[Any, ...], dict[str, ReadoutAdvisory]]


def index_advisories(computations: Iterable[DecisionComputation[Any]]) -> AdvisoryIndex:
    """Every computation's advisories by cell identity, each bound to the methods of
    the rows its computation produced, or to no method when it produced none."""
    index: AdvisoryIndex = {}
    for computation in computations:
        bound: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]] = {}
        collect_advisories(bound, computation.advisories, result_methods(computation.results))
        for key, items in bound.items():
            method_key = cast(MethodHypothesisKey, key)
            hypothesis = method_key.hypothesis
            identity = (
                hypothesis.metric,
                getattr(hypothesis, "group_id", None),
                getattr(hypothesis, "estimand", None),
                getattr(hypothesis, "dimension", None),
                getattr(hypothesis, "dimension_value", None),
                method_key.method,
            )
            index.setdefault(identity, {}).update((item.model_dump_json(), item) for item in items)
    return index


def indexed_advisories(
    index: AdvisoryIndex, cell: CellKey, *, failed: bool
) -> tuple[ReadoutAdvisory, ...]:
    """A cell's advisories: those bound to its own method and, when the cell is *failed*
    (it carries a failure its computations reported), those bound to no method, which
    qualify that failure."""
    identity = (cell.metric, cell.group_id, cell.estimand, cell.dimension, cell.dimension_value)
    of_failure = index.get((*identity, None), {}) if failed else {}
    return tuple({**of_failure, **index.get((*identity, cell.method), {})}.values())


def carried_advisories(
    advisories: CellAdvisories, rows: Iterable[tuple[Any, Any]]
) -> dict[CellKey, tuple[ReadoutAdvisory, ...]]:
    """*advisories* re-keyed from each ``(row, successor)`` pair's cell to its successor's.

    A row becomes its successor at a population, day or view boundary.
    """
    return {
        CellKey.from_row(successor): advisories[cell]
        for row, successor in rows
        if (cell := CellKey.from_row(row)) in advisories
    }


class FamilyScope(_ReadoutModel):
    family_id: str
    analysis_population: Population
    source_snapshot_id: str
    view: Literal["run", "breakout", "daily", "asof"]
    dimension: str | None
    source: str | None
    name: str
    family: MultiplicityFamily | None = None
    identity_metric: str | None = Field(default=None, exclude_if=lambda value: value is None)
    identity_look: date | datetime | str | int | float | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decision_snapshot_id: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Decision-only input snapshot when the readout also captures companion evidence.",
    )
    members: tuple[CellKey, ...]
    complete: bool

    @field_validator("identity_look", mode="before")
    @classmethod
    def _decode_identity_look(cls, value):
        if isinstance(value, Mapping) and set(value) == {"type", "value"}:
            kind = value["type"]
            encoded = value["value"]
            if kind == "date":
                return date.fromisoformat(encoded)
            if kind == "datetime":
                return datetime.fromisoformat(encoded["datetime"])
            if kind == "str" and isinstance(encoded, Mapping) and set(encoded) == {"label"}:
                return encoded["label"]
            if kind in ("int", "float"):
                return encoded
            return value
        if isinstance(value, str):
            if "T" in value or " " in value:
                try:
                    return datetime.fromisoformat(value)
                except ValueError:
                    return value
            try:
                return date.fromisoformat(value)
            except ValueError:
                return value
        return value

    @field_serializer("identity_look", when_used="json")
    def _encode_identity_look(self, value):
        if value is None:
            return None
        return {"type": type(value).__name__, "value": serialize_day_axis(value)}

    @model_validator(mode="after")
    def _canonical_members(self):
        if tuple(sorted(set(self.members), key=cell_order)) != self.members:
            refuse_readout("readout.serialization.noncanonical_order", section="family members")
        expected = family_identity(
            self.source_snapshot_id,
            self.analysis_population,
            self.view,
            self.dimension,
            self.source,
            self.name,
            identity_metric=self.identity_metric,
            identity_look=self.identity_look,
            decision_snapshot_id=self.decision_snapshot_id,
        )
        if self.family_id != expected:
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=self.source_snapshot_id,
                cell_key=None,
                reason="family id mismatch",
            )
        return self


def _same_family_scope(left: FamilyScope, right: FamilyScope) -> bool:
    """Compare decision scopes independently of companion-dependent readout snapshots."""
    if (left.decision_snapshot_id or left.source_snapshot_id) != (
        right.decision_snapshot_id or right.source_snapshot_id
    ):
        return False
    excluded = {"source_snapshot_id", "decision_snapshot_id", "members"}
    return left.model_dump(exclude=excluded) == right.model_dump(exclude=excluded) and tuple(
        member for member in left.members if member.method_role != "sensitivity"
    ) == tuple(member for member in right.members if member.method_role != "sensitivity")


def family_identity(
    source_snapshot_id,
    analysis_population,
    view,
    dimension,
    source,
    name,
    *,
    identity_metric: str | None = None,
    identity_look: date | datetime | str | int | float | None = None,
    decision_snapshot_id: str | None = None,
):
    payload = {
        "kind": "increment.readout.family",
        "version": 2 if identity_metric is not None or identity_look is not None else 1,
        "source_snapshot_id": source_snapshot_id
        if decision_snapshot_id is None
        else decision_snapshot_id,
        "analysis_population": analysis_population,
        "view": view,
        "dimension": dimension,
        "source": source,
        "name": name,
    }
    if identity_metric is not None:
        payload["metric"] = identity_metric
    if identity_look is not None:
        serialized_look = serialize_day_axis(identity_look)
        payload["look"] = (
            serialized_look
            if isinstance(identity_look, date) and not isinstance(identity_look, datetime)
            else {
                "type": type(identity_look).__name__,
                "value": serialized_look,
            }
        )
    return "sha256:" + sha256(canonical_json_bytes(payload)).hexdigest()


class SourceReadoutScope(_ReadoutModel):
    source_snapshot_id: str
    source: Any = None
    cells: tuple[CellKey, ...]
    decision_cells: tuple[CellKey, ...]
    rosters: tuple[PopulationRoster, ...]
    decision_complete_by_population: Mapping[Population, bool]
    integrity: tuple[IntegrityResult, ...] = ()


class CheckpointAccounting(NamedTuple):
    """A registered checkpoint's assigned-population integrity and rosters.

    An as-of projection carries these forward so the projected collection reports
    the checkpoint's own assignment check and declared roster.
    """

    integrity: tuple[IntegrityResult, ...]
    rosters: tuple[PopulationRoster, ...]


class ReadoutScope(_ReadoutModel):
    snapshot_id: str
    cells: tuple[CellKey, ...]
    decision_cells: tuple[CellKey, ...]
    populations: tuple[Population, ...]
    families: tuple[FamilyScope, ...] = ()
    by_source: Mapping[str, SourceReadoutScope]
    # Sampling records qualify completion without changing the stored scope flags.
    _unavailable_cells: frozenset[tuple[str, CellKey]] = PrivateAttr(
        default_factory=lambda: frozenset[tuple[str, CellKey]]()
    )

    @model_validator(mode="after")
    def _scope_membership(self):
        if tuple(sorted(set(self.cells), key=cell_order)) != self.cells:
            refuse_readout("readout.serialization.noncanonical_order", section="scope cells")
        if tuple(sorted(set(self.decision_cells), key=cell_order)) != self.decision_cells:
            refuse_readout("readout.serialization.noncanonical_order", section="decision cells")
        all_cells = set()
        all_decisions = set()
        for source_id, source in self.by_source.items():
            if source_id != source.source_snapshot_id:
                refuse_readout(
                    "readout.serialization.identity_mismatch",
                    source_snapshot_id=source_id,
                    cell_key=None,
                    reason="source key mismatch",
                )
            if (
                tuple(sorted(set(source.cells), key=cell_order)) != source.cells
                or tuple(sorted(set(source.decision_cells), key=cell_order))
                != source.decision_cells
            ):
                refuse_readout("readout.serialization.noncanonical_order", section="source cells")
            if not set(source.decision_cells) <= set(source.cells):
                refuse_readout(
                    "readout.serialization.identity_mismatch",
                    source_snapshot_id=source_id,
                    cell_key=None,
                    reason="decision cell outside scope",
                )
            all_cells.update(source.cells)
            all_decisions.update(source.decision_cells)
        if all_cells != set(self.cells) or all_decisions != set(self.decision_cells):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=self.snapshot_id,
                cell_key=None,
                reason="scope union mismatch",
            )
        if (
            tuple(
                sorted(
                    self.families, key=lambda family: (family.family_id, family.source_snapshot_id)
                )
            )
            != self.families
        ):
            refuse_readout("readout.serialization.noncanonical_order", section="families")
        if len({(family.family_id, family.source_snapshot_id) for family in self.families}) != len(
            self.families
        ):
            refuse_readout(
                "readout.serialization.duplicate_cell_key",
                source_snapshot_id=self.snapshot_id,
                cell_key="duplicate family id",
            )
        families_by_id: dict[str, FamilyScope] = {}
        for family in self.families:
            previous = families_by_id.get(family.family_id)
            if previous is not None and not _same_family_scope(previous, family):
                refuse_readout(
                    "readout.serialization.identity_mismatch",
                    source_snapshot_id=self.snapshot_id,
                    cell_key=None,
                    reason="conflicting family scope",
                )
            families_by_id[family.family_id] = family
        return self

    def decision_complete(self, population: Population) -> bool:
        values = [
            source.decision_complete_by_population[population]
            for source in self.by_source.values()
            if population in source.decision_complete_by_population
        ]
        return (
            bool(values)
            and all(values)
            and not any(
                (source_id, cell) in self._unavailable_cells
                for source_id, source in self.by_source.items()
                for cell in source.decision_cells
                if cell.analysis_population == population
            )
        )


class ReadoutCapture(_ReadoutModel):
    snapshot_id: str
    coherence: Literal["captured", "live"] | None = None
    effective_modes: Mapping[str, Literal["captured", "live", "provider"]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @field_validator("effective_modes", mode="before")
    @classmethod
    def _freeze_capture_modes(
        cls, value: object
    ) -> Mapping[str, Literal["captured", "live", "provider"]]:
        if not isinstance(value, Mapping):
            raise PydanticCustomError("effective_modes_type", "effective_modes must be a mapping")
        return _FrozenMapping(cast(Mapping[str, Literal["captured", "live", "provider"]], value))


class ReadoutMetadata(_ReadoutModel):
    scope: ReadoutScope
    cells: tuple[CellRecord, ...]
    partial: bool = False
    partial_reason: tuple[Literal["slice", "filter", "cross_snapshot_concat"], ...] = ()
    run_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    analysis_spec_hash: str | None = Field(default=None, exclude_if=lambda value: value is None)
    source_content_digest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    source_content_digest_unavailable_reason: Literal["method_fit_input_unavailable"] | None = (
        Field(default=None, exclude_if=lambda value: value is None)
    )
    artifact_manifest_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    artifact_relation_digests: tuple[tuple[str, str], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    coherence: Literal["captured", "live"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    effective_modes: Mapping[str, Literal["captured", "live", "provider"]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    captures: tuple[ReadoutCapture, ...] = Field(default=(), exclude_if=lambda value: not value)

    def _qualify_sampling_scope(self, unavailable_cells: Iterable[tuple[str, CellKey]] = ()):
        scope = self.scope.model_copy()
        assert scope.__pydantic_private__ is not None
        scope.__pydantic_private__["_unavailable_cells"] = frozenset(unavailable_cells) | frozenset(
            (record.source_snapshot_id, record.cell)
            for record in self.cells
            if record.failure is not None
            or (record.sampling is not None and not record.sampling.available)
        )
        object.__setattr__(self, "scope", scope)
        return self

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False):
        """Copy metadata, refreshing sampling qualifications when records or scope change."""
        copied = super().model_copy(update=update, deep=deep)
        if update is not None and ("scope" in update or "cells" in update):
            copied._qualify_sampling_scope()
        return copied

    @field_validator("effective_modes", mode="before")
    @classmethod
    def _freeze_effective_modes(
        cls, value: object
    ) -> Mapping[str, Literal["captured", "live", "provider"]]:
        if not isinstance(value, Mapping):
            raise PydanticCustomError("effective_modes_type", "effective_modes must be a mapping")
        return _FrozenMapping(cast(Mapping[str, Literal["captured", "live", "provider"]], value))

    def with_execution_context(
        self,
        *,
        snapshot_id: str,
        coherence: Literal["captured", "live"] | None,
        effective_modes: Mapping[str, Literal["captured", "live", "provider"]],
        shared_capture: bool,
    ) -> ReadoutMetadata:
        return self.model_copy(
            update={
                "coherence": coherence,
                "effective_modes": _FrozenMapping(effective_modes),
                "captures": (
                    (
                        ReadoutCapture(
                            snapshot_id=snapshot_id,
                            coherence=coherence,
                            effective_modes=effective_modes,
                        ),
                    )
                    if shared_capture
                    else self.captures
                ),
            }
        )

    def __repr__(self) -> str:
        return (
            "ReadoutMetadata(\n"
            f"  snapshot_id={self.scope.snapshot_id!r}, cells={len(self.cells)}, "
            f"partial={self.partial}, partial_reason={self.partial_reason!r}, "
            f"coherence={self.coherence!r}\n"
            ")"
        )

    @property
    def sampling(self):
        return _FrozenMapping(
            {
                (record.source_snapshot_id, record.cell): record.sampling
                for record in self.cells
                if record.sampling is not None
            }
        )

    @property
    def posterior(self):
        return _FrozenMapping(
            {
                (record.source_snapshot_id, record.cell): record.posterior
                for record in self.cells
                if record.posterior is not None
            }
        )

    @classmethod
    def from_saved_payload(cls, payload: object) -> ReadoutMetadata:
        """Decode canonical metadata, normalizing the prior snapshot-first record order."""
        return cls.model_validate(_normalize_saved_metadata_order(payload))

    @model_validator(mode="after")
    def _records_are_unique_and_scoped(self):
        scoped_cells = {
            source_id: set(source.cells) for source_id, source in self.scope.by_source.items()
        }
        seen = set()
        for record in self.cells:
            key = (record.source_snapshot_id, record.cell)
            if key in seen:
                refuse_readout(
                    "readout.serialization.duplicate_cell_key",
                    source_snapshot_id=record.source_snapshot_id,
                    cell_key=record.cell.model_dump(mode="json"),
                )
            seen.add(key)
            source = self.scope.by_source.get(record.source_snapshot_id)
            if source is None or record.cell not in scoped_cells[record.source_snapshot_id]:
                refuse_readout(
                    "readout.serialization.identity_mismatch",
                    source_snapshot_id=record.source_snapshot_id,
                    cell_key=record.cell.model_dump(mode="json"),
                    reason="record outside scope",
                )
            if record.failure is not None:
                if record.failure.hypothesis != record.cell.hypothesis():
                    refuse_readout(
                        "readout.serialization.identity_mismatch",
                        source_snapshot_id=record.source_snapshot_id,
                        cell_key=record.cell.model_dump(mode="json"),
                        reason="failure hypothesis mismatch",
                    )
                if record.failure.context.get("method") not in (None, record.cell.method):
                    refuse_readout(
                        "readout.serialization.identity_mismatch",
                        source_snapshot_id=record.source_snapshot_id,
                        cell_key=record.cell.model_dump(mode="json"),
                        reason="failure method mismatch",
                    )
        expected = {
            (source_id, cell)
            for source_id, source in self.scope.by_source.items()
            for cell in source.cells
        }
        if seen != expected and not (
            self.partial and "filter" in self.partial_reason and seen.issubset(expected)
        ):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=self.scope.snapshot_id,
                cell_key=None,
                reason="metadata record union mismatch",
            )
        if tuple(sorted(self.cells, key=_record_order)) != self.cells:
            refuse_readout("readout.serialization.noncanonical_order", section="metadata cells")
        return self._qualify_sampling_scope()

    @property
    def failures(self):
        return _FrozenMapping(
            {
                (record.source_snapshot_id, record.cell): record.failure
                for record in self.cells
                if record.failure is not None
            }
        )

    def record(self, source_snapshot_id, cell):
        return next(
            record
            for record in self.cells
            if record.source_snapshot_id == source_snapshot_id and record.cell == cell
        )

    def family_of(self, source_snapshot_id, cell):
        return next(
            (
                family
                for family in self.scope.families
                if family.source_snapshot_id == source_snapshot_id and cell in family.members
            ),
            None,
        )


def _frame_float(value: float) -> object:
    """Digest value of a frame float: NaN is missing and infinities carry a marker."""
    if value != value:
        return None
    if math.isinf(value):
        return {"__float__": "+inf" if value > 0 else "-inf"}
    return value


def _digest_mapping_rows(
    rows: Iterable[Mapping[str, object]], *, normalize_frame_floats: bool = False
) -> tuple[int, int]:
    layouts: dict[tuple[str, ...], tuple[tuple[str, ...], tuple[bytes, ...]]] = {}
    total = 0
    count = 0
    for row in rows:
        payload = None
        if isinstance(row, dict) and type(row) is dict:
            order = tuple(row)
            layout = layouts.get(order)
            if layout is None:
                keys = tuple(sorted(order, key=lambda key: canonical_json_bytes(key)))
                prefixes = tuple(
                    b"[" + json.dumps(key, ensure_ascii=False).encode("utf-8") + b","
                    for key in keys
                )
                layout = layouts[order] = (keys, prefixes)
            keys, prefixes = layout
            parts = []
            for key, prefix in zip(keys, prefixes, strict=True):
                value = row[key]
                if normalize_frame_floats and type(value) is float and not math.isfinite(value):
                    break
                scalar = _digest_scalar_bytes(value)
                if scalar is None:
                    break
                parts.append(prefix + scalar + b"]")
            else:
                payload = b'["mapping",[' + b",".join(parts) + b"]]"
        if payload is None:
            if normalize_frame_floats and any(
                isinstance(value, float) and not math.isfinite(value) for value in row.values()
            ):
                row = {
                    name: _frame_float(value) if isinstance(value, float) else value
                    for name, value in row.items()
                }
            payload = _digest_json_bytes(row)
        total += int.from_bytes(sha256(payload).digest(), "big")
        count += 1
    return total, count


def _digest_positional_rows(
    rows: Iterable[tuple[object, ...]],
    columns: tuple[str, ...],
    *,
    normalize_frame_floats: bool,
) -> tuple[int, int]:
    keys = tuple(sorted(columns, key=lambda key: canonical_json_bytes(key)))
    indices = tuple(columns.index(key) for key in keys)
    prefixes = tuple(
        b"[" + json.dumps(key, ensure_ascii=False).encode("utf-8") + b"," for key in keys
    )
    total = 0
    count = 0
    for row in rows:
        parts = []
        generic_row = None
        for prefix, index in zip(prefixes, indices, strict=True):
            value = row[index]
            if normalize_frame_floats and isinstance(value, float):
                value = _frame_float(value)
                if isinstance(value, dict):
                    generic_row = dict(zip(columns, row, strict=True))
                    break
            scalar = _digest_scalar_bytes(value)
            if scalar is None:
                generic_row = dict(zip(columns, row, strict=True))
                break
            parts.append(prefix + scalar + b"]")
        if generic_row is not None:
            if normalize_frame_floats:
                for name, value in generic_row.items():
                    if isinstance(value, float):
                        generic_row[name] = _frame_float(value)
            payload = _digest_json_bytes(generic_row)
        else:
            payload = b'["mapping",[' + b",".join(parts) + b"]]"
        total += int.from_bytes(sha256(payload).digest(), "big")
        count += 1
    return total, count


class StreamingDigest:
    """Order-independent row multiset digest with constant additional state."""

    __slots__ = ("count", "accumulator")

    def __init__(self):
        self.count = 0
        self.accumulator = 0

    def update(self, row):
        self.accumulator = (
            self.accumulator + int.from_bytes(sha256(_digest_json_bytes(row)).digest(), "big")
        ) % (1 << 256)
        self.count += 1

    def update_rows(
        self, rows: Iterable[Mapping[str, object]], *, normalize_frame_floats: bool = False
    ) -> None:
        """Digest a batch of mapping rows; *normalize_frame_floats* as for positional rows."""
        total, count = _digest_mapping_rows(rows, normalize_frame_floats=normalize_frame_floats)
        self.accumulator = (self.accumulator + total) % (1 << 256)
        self.count += count

    def update_positional_rows(
        self,
        rows: Iterable[tuple[object, ...]],
        *,
        columns: tuple[str, ...],
        normalize_frame_floats: bool = False,
    ) -> None:
        """Digest frame rows without constructing one mapping per row."""
        total, count = _digest_positional_rows(
            rows, columns, normalize_frame_floats=normalize_frame_floats
        )
        self.accumulator = (self.accumulator + total) % (1 << 256)
        self.count += count

    def hexdigest(self):
        return sha256(
            canonical_json_bytes(
                {
                    "kind": "increment.readout.rows",
                    "version": 1,
                    "count": self.count,
                    "accumulator": f"{self.accumulator:064x}",
                }
            )
        ).hexdigest()


def render_readout_failure(
    code: str | None,
    context: Mapping[str, Any] | None,
    *,
    identity: Mapping[str, Any] | None = None,
) -> str | None:
    """Render a registered readout refusal without changing its stored identity.

    ``identity`` supplies the cell's own coordinates (for example ``metric``) for
    templates whose stored context omits them; stored context wins. Sequences
    render as comma-separated text (``none`` when empty). Returns ``None`` when
    the code is unregistered or its template still lacks a required key, so
    callers fall back to the code and context.
    """
    if code is None:
        return None
    spec = next(
        (
            registry[code]
            for registry in (
                _CELL_FAILURE_REFUSALS,
                _REFUSALS,
                _UNSUPPORTED_REFUSALS,
                _WIRE_REFUSALS,
            )
            if code in registry
        ),
        None,
    )
    if spec is None:
        return None
    known_identity = {key: value for key, value in (identity or {}).items() if value is not None}
    values = {
        key: (", ".join(map(str, value)) or "none") if isinstance(value, list | tuple) else value
        for key, value in {**known_identity, **thaw(context or {})}.items()
    }
    if not spec.keys <= values.keys():
        return None
    try:
        return spec.render(**values)
    except (KeyError, TypeError, ValueError):
        return None


def refuse_readout(code: str, **context: object) -> NoReturn:
    registry = (
        _WIRE_REFUSALS
        if code in _WIRE_REFUSALS
        else _UNSUPPORTED_REFUSALS
        if code in _UNSUPPORTED_REFUSALS
        else _CELL_FAILURE_REFUSALS
        if code in _CELL_FAILURE_REFUSALS
        else _REFUSALS
    )
    refuse(registry[code], **context)


def _restore_collection(
    collection_type,
    rows,
    metadata,
    source,
    sequential_snapshot,
    default_backend,
    envelope_view=None,
    completion_policy=False,  # noqa: FBT002 - legacy pickle restoration uses positional arguments.
    persisted_cells=None,
):
    collection_scope = (
        {"envelope_view": envelope_view, "completion_policy": completion_policy}
        if collection_type.__name__ in {"DailyMetricValues", "DailyLiftEstimates"}
        else {}
    )
    collection = collection_type(
        rows,
        metadata=metadata,
        source=source,
        sequential_snapshot=sequential_snapshot,
        default_backend=default_backend,
        **collection_scope,
    )
    if persisted_cells is not None:
        collection._persisted_cells = tuple(persisted_cells)
    return collection


def _digest_json_bytes(value):
    from increment.estimation.cuped.encoding import categorical_missing_wire_value

    def normalize(item):
        if (missing_category := categorical_missing_wire_value(item)) is not None:
            return missing_category
        if isinstance(item, Mapping):
            return {key: normalize(nested) for key, nested in item.items()}
        if isinstance(item, (tuple, list)):
            return [normalize(nested) for nested in item]
        return item

    return canonical_digest_bytes(normalize(value))


def _digest_scalar_bytes(value: object) -> bytes | None:
    """Canonical digest bytes of a plain scalar, or None when it is not one.

    Mirrors ``canonical_digest_bytes`` for ``None``, ``bool``, ``int``, ``float``
    and ``str`` exactly: integers are typed full-width, a zero float renders as
    ``0``, strings are UTF-8 JSON. Subclasses and other types defer to the
    generic encoder.
    """
    if value is None:
        return b"null"
    kind = type(value)
    if kind is str and isinstance(value, str):
        # JSON escapes only quotes, backslashes and control characters; a string
        # that cannot be encoded takes the generic path and its canonical refusal.
        try:
            if value.isprintable() and '"' not in value and "\\" not in value:
                return b'"' + value.encode("utf-8") + b'"'
            return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except UnicodeEncodeError:
            return None
    if kind is bool:
        return b"true" if value else b"false"
    if kind is int:
        return b'["integer","' + str(value).encode() + b'"]'
    if kind is float and isinstance(value, float):
        return b"0" if value == 0.0 else _jcs_float(value)
    return None


def cell_order(cell):
    return canonical_json_bytes(cell.model_dump(mode="json"))


def validate_collection(rows, metadata):
    if metadata is None:
        return
    scoped_cells = {
        source_id: set(source.cells) for source_id, source in metadata.scope.by_source.items()
    }
    records = {(record.source_snapshot_id, record.cell): record for record in metadata.cells}
    seen = set()
    for row in rows:
        cell = CellKey.from_row(row)
        source_id = getattr(row, "source_snapshot_id", None)
        pair = (source_id, cell)
        if pair in seen:
            refuse_readout(
                "readout.collection.duplicate_cell_key",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
            )
        seen.add(pair)
        source = metadata.scope.by_source.get(source_id)
        if source is None or cell not in scoped_cells[source_id]:
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
                reason="row outside source scope",
            )
        if hasattr(row, "sampling_available") and row.sampling_available is None:
            refuse_readout(
                "readout.legacy.sampling_unreconstructible",
                cell_key=cell.model_dump(mode="json"),
                missing_fields=("prior_free_reference_kind", "prior_free_reference_df"),
                remedy="recompute_from_source",
            )
        record = records.get(pair)
        if record is None:
            record = metadata.record(source_id, cell)
        failure = record.failure
        if cell.method is not None and (
            getattr(row, "failure_code", None) != (None if failure is None else failure.code)
            or getattr(row, "failure_context", None)
            != (None if failure is None else failure.context)
        ):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
                reason="failure status mismatch",
            )
        sampling = record.sampling
        if sampling is not None and (
            row.sampling_available,
            row.sampling_reason_code,
            row.sampling_reason_context,
        ) != (sampling.available, sampling.reason_code, sampling.reason_context):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
                reason="sampling status mismatch",
            )
        posterior = record.posterior
        if posterior is not None and (
            row.posterior_available,
            row.posterior_model,
            row.posterior_scale,
            row.posterior_reason_code,
            row.posterior_reason_context,
        ) != (
            posterior.available,
            posterior.model,
            posterior.scale,
            posterior.reason_code,
            posterior.reason_context,
        ):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
                reason="posterior status mismatch",
            )
        complete = source.decision_complete_by_population.get(cell.analysis_population)
        if hasattr(row, "decision_scope_complete") and row.decision_scope_complete != complete:
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
                reason="decision completeness mismatch",
            )
        family = metadata.family_of(source_id, cell)
        if getattr(row, "family_id", None) != (None if family is None else family.family_id):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=source_id,
                cell_key=cell.model_dump(mode="json"),
                reason="family mismatch",
            )
    required = {(record.source_snapshot_id, record.cell) for record in metadata.cells}
    if not metadata.partial and seen != required:
        refuse_readout(
            "readout.serialization.identity_mismatch",
            source_snapshot_id=metadata.scope.snapshot_id,
            cell_key=None,
            reason="collection rows do not cover complete scope",
        )


def partial_metadata(metadata, rows, reason):
    if metadata is None:
        return None
    visible = {(row.source_snapshot_id, CellKey.from_row(row)) for row in rows}
    required = {(record.source_snapshot_id, record.cell) for record in metadata.cells}
    partial = visible != required
    reasons = (
        tuple(
            item
            for item in ("slice", "filter", "cross_snapshot_concat")
            if item in (*metadata.partial_reason, reason)
        )
        if partial
        else ()
    )
    return metadata.model_copy(update={"partial": partial, "partial_reason": reasons})


def rekeyed_metadata(metadata: ReadoutMetadata, keys: Mapping[CellKey, CellKey]) -> ReadoutMetadata:
    """``metadata`` with each cell key in ``keys`` replaced by its value, in canonical order."""

    def cells(items: tuple[CellKey, ...]) -> tuple[CellKey, ...]:
        return tuple(sorted({keys.get(cell, cell) for cell in items}, key=cell_order))

    scope = metadata.scope
    by_source = {
        source_id: source.model_copy(
            update={"cells": cells(source.cells), "decision_cells": cells(source.decision_cells)}
        )
        for source_id, source in scope.by_source.items()
    }
    records = sorted(
        (
            record.model_copy(update={"cell": keys.get(record.cell, record.cell)})
            for record in metadata.cells
        ),
        key=_record_order,
    )
    return ReadoutMetadata.model_validate(
        metadata.model_copy(
            update={
                "scope": scope.model_copy(
                    update={
                        "cells": cells(scope.cells),
                        "decision_cells": cells(scope.decision_cells),
                        "by_source": by_source,
                        "families": tuple(
                            family.model_copy(update={"members": cells(family.members)})
                            for family in scope.families
                        ),
                    }
                ),
                "cells": tuple(records),
            }
        )
    )


def _merge_source_scopes(left, right, ids):
    sources: dict[str, SourceReadoutScope] = {}
    source_descriptors = {}
    descriptor_keys = {}
    for collection, metadata in ((left, left.metadata), (right, right.metadata)):
        for source_id, scope in metadata.scope.by_source.items():
            descriptor = scope.source
            if (
                descriptor is not None
                and collection.source is not None
                and canonical_digest_bytes(descriptor) != canonical_digest_bytes(collection.source)
            ):
                refuse_readout(
                    "readout.collection.concat_metadata_mismatch",
                    snapshot_ids=ids,
                    fields=("source",),
                )
            if descriptor is None:
                descriptor = collection.source
            descriptor_key = canonical_digest_bytes(descriptor)
            if source_id not in sources:
                sources[source_id] = scope
                source_descriptors[source_id] = descriptor
                descriptor_keys[source_id] = descriptor_key
                continue
            if descriptor_keys[source_id] != descriptor_key:
                refuse_readout(
                    "readout.collection.concat_metadata_mismatch",
                    snapshot_ids=ids,
                    fields=("source",),
                )
            existing = sources[source_id]
            if existing.model_copy(update={"source": None}) != scope.model_copy(
                update={"source": None}
            ):
                refuse_readout(
                    "readout.collection.concat_metadata_mismatch",
                    snapshot_ids=ids,
                    fields=("by_source",),
                )
            if existing.source is None and scope.source is not None:
                sources[source_id] = scope
    result_source = (
        left.source
        if left.source is not None
        and right.source is not None
        and canonical_digest_bytes(left.source) == canonical_digest_bytes(right.source)
        else None
    )
    if result_source is None:
        for source_id, descriptor in source_descriptors.items():
            if descriptor is not None and sources[source_id].source is None:
                sources[source_id] = sources[source_id].model_copy(
                    update={"source": freeze(descriptor)}
                )
    return sources, result_source


def _record_order(record: CellRecord) -> tuple[int, str, bytes]:
    population_rank = 0 if record.cell.analysis_population == "assigned" else 1
    return population_rank, record.source_snapshot_id, cell_order(record.cell)


def _normalize_saved_metadata_order(payload: object) -> object:
    """Normalize saved metadata cells from the previous snapshot-first order."""
    if not isinstance(payload, Mapping):
        return payload
    raw_records = payload.get("cells")
    if not isinstance(raw_records, (list, tuple)):
        return payload
    old_entries: list[tuple[str, bytes, Mapping[str, object]]] = []
    new_entries: list[tuple[int, str, bytes, Mapping[str, object]]] = []
    for raw_record in raw_records:
        if not isinstance(raw_record, Mapping):
            return payload
        record = cast(Mapping[str, object], raw_record)
        source_id, raw_cell = record.get("source_snapshot_id"), record.get("cell")
        if not isinstance(source_id, str) or not isinstance(raw_cell, Mapping):
            return payload
        cell = cast(Mapping[str, object], raw_cell)
        population = cell.get("analysis_population")
        if population == "assigned":
            population_rank = 0
        elif population == "triggered":
            population_rank = 1
        else:
            return payload
        encoded_cell = canonical_json_bytes(cell)
        old_entries.append((source_id, encoded_cell, record))
        new_entries.append((population_rank, source_id, encoded_cell, record))
    new_order = [entry[3] for entry in sorted(new_entries, key=lambda entry: entry[:3])]
    if list(raw_records) == new_order:
        return payload
    old_order = [entry[2] for entry in sorted(old_entries, key=lambda entry: entry[:2])]
    if list(raw_records) != old_order:
        return payload
    return {**payload, "cells": new_order}


def _merge_cell_identities(
    left, right, ids
) -> tuple[dict[tuple[str, CellKey], CellRecord], dict[tuple[str, CellKey], Any]]:
    records: dict[tuple[str, CellKey], CellRecord] = {
        (record.source_snapshot_id, record.cell): record for record in left.metadata.cells
    }
    for record in right.metadata.cells:
        key = (record.source_snapshot_id, record.cell)
        if key in records and records[key] != record:
            refuse_readout(
                "readout.collection.concat_cell_collision",
                snapshot_ids=ids,
                cell_key=record.cell.model_dump(mode="json"),
            )
        records[key] = record
    rows = {}
    for row in (*left, *right):
        key = (row.source_snapshot_id, CellKey.from_row(row))
        if key in rows and rows[key] != row:
            refuse_readout(
                "readout.collection.concat_cell_collision",
                snapshot_ids=ids,
                cell_key=key[1].model_dump(mode="json"),
            )
        rows[key] = row
    return records, rows


def _daily_collection_scope(collection):
    view = getattr(collection, "_envelope_view", None)
    if view not in {"daily", "asof"} and collection.metadata is not None:
        views = {family.view for family in collection.metadata.scope.families}
        view = next(iter(views)) if len(views) == 1 else None
    return ("daily" if view not in {"daily", "asof"} else view), getattr(
        collection, "_envelope_completion_policy", False
    )


def merge_collection_metadata(left, right, *, scoped_assembly: bool = False):
    """Combine existing cell, family and source records without converting row types."""
    left_snapshot = left.sequential_snapshot
    right_snapshot = right.sequential_snapshot
    if left_snapshot != right_snapshot and (
        not scoped_assembly or (left_snapshot is not None and right_snapshot is not None)
    ):
        refuse_readout(
            "readout.collection.concat_metadata_mismatch",
            snapshot_ids=tuple(
                sorted((left.metadata.scope.snapshot_id, right.metadata.scope.snapshot_id))
            ),
            fields=("sequential_snapshot",),
        )
    if left.metadata.scope.snapshot_id != right.metadata.scope.snapshot_id and (
        (left_snapshot is not None or right_snapshot is not None) and not scoped_assembly
    ):
        refuse_readout(
            "readout.collection.concat_metadata_mismatch",
            snapshot_ids=tuple(
                sorted((left.metadata.scope.snapshot_id, right.metadata.scope.snapshot_id))
            ),
            fields=("sequential_snapshot",),
        )
    a: ReadoutMetadata = left.metadata
    b: ReadoutMetadata = right.metadata
    left_captures = a.captures or (
        ReadoutCapture(
            snapshot_id=a.scope.snapshot_id,
            coherence=a.coherence,
            effective_modes=a.effective_modes,
        ),
    )
    right_captures = b.captures or (
        ReadoutCapture(
            snapshot_id=b.scope.snapshot_id,
            coherence=b.coherence,
            effective_modes=b.effective_modes,
        ),
    )
    captures_by_id = {capture.snapshot_id: capture for capture in left_captures}
    for capture in right_captures:
        previous = captures_by_id.get(capture.snapshot_id)
        if previous is not None and previous != capture:
            refuse_readout(
                "readout.collection.concat_metadata_mismatch",
                snapshot_ids=(capture.snapshot_id,),
                fields=("captures",),
            )
        captures_by_id[capture.snapshot_id] = capture
    captures = tuple(captures_by_id[key] for key in sorted(captures_by_id))
    capture_coherences = {capture.coherence for capture in captures}
    coherence = (
        "live"
        if "live" in capture_coherences
        else "captured"
        if capture_coherences == {"captured"}
        else None
    )
    mode_rank = {"captured": 0, "live": 1, "provider": 2}
    effective_modes: dict[str, Literal["captured", "live", "provider"]] = {}
    for capture in captures:
        for identity, mode in capture.effective_modes.items():
            previous = effective_modes.get(identity)
            if previous is None or mode_rank[mode] > mode_rank[previous]:
                effective_modes[identity] = mode
    ids = sorted([a.scope.snapshot_id, b.scope.snapshot_id])
    cross = a.scope.snapshot_id != b.scope.snapshot_id
    sources, result_source = _merge_source_scopes(left, right, ids)
    records, rows = _merge_cell_identities(left, right, ids)
    families = {
        (family.family_id, family.source_snapshot_id): family for family in a.scope.families
    }
    families_by_id = {family.family_id: family for family in a.scope.families}
    for family in b.scope.families:
        previous = families_by_id.get(family.family_id)
        if previous is not None and not _same_family_scope(previous, family):
            refuse_readout(
                "readout.collection.concat_metadata_mismatch",
                snapshot_ids=ids,
                fields=("families",),
            )
        families_by_id[family.family_id] = family
        families[family.family_id, family.source_snapshot_id] = family
    snapshot = (
        a.scope.snapshot_id
        if not cross
        else "sha256:"
        + sha256(
            canonical_json_bytes(
                {"kind": "increment.readout.concat", "version": 1, "sources": sorted(sources)}
            )
        ).hexdigest()
    )
    scope = ReadoutScope(
        snapshot_id=snapshot,
        cells=tuple(sorted(set(a.scope.cells) | set(b.scope.cells), key=cell_order)),
        decision_cells=tuple(
            sorted(set(a.scope.decision_cells) | set(b.scope.decision_cells), key=cell_order)
        ),
        populations=tuple(sorted(set(a.scope.populations) | set(b.scope.populations))),
        families=tuple(families[key] for key in sorted(families)),
        by_source=dict(sorted(sources.items())),
    )
    ordered_records = sorted(records.values(), key=_record_order)
    same_artifact = (a.artifact_manifest_sha256, a.artifact_relation_digests) == (
        b.artifact_manifest_sha256,
        b.artifact_relation_digests,
    )
    metadata = ReadoutMetadata(
        scope=scope,
        cells=tuple(ordered_records),
        source_content_digest_unavailable_reason=(
            a.source_content_digest_unavailable_reason or b.source_content_digest_unavailable_reason
        ),
        artifact_manifest_sha256=a.artifact_manifest_sha256 if same_artifact else None,
        artifact_relation_digests=a.artifact_relation_digests if same_artifact else (),
        coherence=coherence,
        effective_modes=dict(sorted(effective_modes.items())),
        captures=captures if a.captures or b.captures or len(captures) > 1 else (),
    )
    metadata = partial_metadata(
        metadata,
        rows.values(),
        "cross_snapshot_concat" if cross else "slice",
    )
    return metadata, result_source, rows


def concat_collection(left, right):
    if type(left) is not type(right):
        refuse_readout(
            "readout.collection.concat_type_mismatch",
            left=type(left).__name__,
            right=type(right).__name__,
        )
    collection_scope = {}
    if type(left).__name__ in {"DailyMetricValues", "DailyLiftEstimates"}:
        left_scope = _daily_collection_scope(left)
        right_scope = _daily_collection_scope(right)
        if left_scope != right_scope:
            refuse_readout(
                "readout.collection.concat_metadata_mismatch",
                snapshot_ids=tuple(
                    sorted(
                        metadata.scope.snapshot_id
                        for metadata in (left.metadata, right.metadata)
                        if metadata is not None
                    )
                ),
                fields=("envelope_view", "completion_policy"),
            )
        collection_scope = {
            "envelope_view": left_scope[0],
            "completion_policy": left_scope[1],
        }
    if left.metadata is None and right.metadata is None:
        if left.source != right.source or left.sequential_snapshot != right.sequential_snapshot:
            refuse_readout(
                "readout.collection.concat_metadata_mismatch",
                snapshot_ids=(),
                fields=("source", "sequential_snapshot"),
            )
        return type(left)(
            [*left, *right],
            source=left.source,
            sequential_snapshot=left.sequential_snapshot,
            default_backend=(
                left._default_backend if left._default_backend == right._default_backend else None
            ),
            **collection_scope,
        )
    if left.metadata is None or right.metadata is None:
        refuse_readout(
            "readout.collection.concat_metadata_mismatch",
            snapshot_ids=tuple(
                sorted(
                    metadata.scope.snapshot_id
                    for metadata in (left.metadata, right.metadata)
                    if metadata is not None
                )
            ),
            fields=("metadata",),
        )
    metadata, result_source, rows = merge_collection_metadata(left, right)
    if type(left).__name__ in {"DailyMetricValues", "DailyLiftEstimates"}:
        collection_scope = {
            "envelope_view": left_scope[0],
            "completion_policy": left_scope[1],
        }
    return type(left)(
        rows.values(),
        metadata=metadata,
        source=result_source,
        sequential_snapshot=getattr(left, "sequential_snapshot", None),
        default_backend=(
            left._default_backend if left._default_backend == right._default_backend else None
        ),
        **collection_scope,
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            refuse_readout("readout.serialization.duplicate_object_key", key=key)
        result[key] = value
    return result


_COLLECTION_TYPES: dict[str, Any] = {}


def register_collection_types(*collection_types: type) -> None:
    for collection_type in collection_types:
        _COLLECTION_TYPES[collection_type.__name__] = collection_type


def registered_collection(model: type) -> Any | None:
    """Return the registered result collection whose rows are ``model``, if any.

    A collection's defining module registers it on import; this module never loads it.
    """
    return next(
        (collection for collection in _COLLECTION_TYPES.values() if collection._model is model),
        None,
    )


class ReadoutResults:
    """Versioned saved-result boundary; decoding returns the existing collection.

    ``increment.results.ReadoutResults`` loads the modules that register collections.
    """

    @staticmethod
    def model_validate_json(text):
        import json
        from importlib import import_module

        # Upward: the saved-result boundary returns ContrastResults, whose concat and
        # validation build this module's ReadoutMetadata.
        contrast_results = import_module("increment.estimation.contrast_results")
        ContrastResult = contrast_results.ContrastResult
        ContrastResults = contrast_results.ContrastResults

        payload = json.loads(text, object_pairs_hook=_unique_object)
        if payload.get("kind") != "increment.readout" or payload.get("schema_version") != 2:
            refuse_readout(
                "readout.serialization.unsupported_version",
                kind=payload.get("kind"),
                received=payload.get("schema_version"),
                supported=(2,),
                remedy="Recompute results with the current version from the original analysis inputs.",
            )
        collection_name = payload.get("collection")
        collection_type: Any = (
            ContrastResults
            if collection_name == "ContrastResults"
            else _COLLECTION_TYPES.get(collection_name)
        )
        model = (
            ContrastResult
            if collection_name == "ContrastResults"
            else (None if collection_type is None else collection_type._model)
        )
        if model is None or model.__name__ != payload.get("row_model"):
            refuse_readout(
                "readout.serialization.model_mismatch",
                collection=collection_name,
                row_model=payload.get("row_model"),
                route=("increment.results.ReadoutResults" if collection_type is None else ""),
                route_suffix=(
                    "; decode saved collections via increment.results.ReadoutResults"
                    if collection_type is None
                    else ""
                ),
            )
        metadata = (
            None
            if payload.get("metadata") is None
            else ReadoutMetadata.from_saved_payload(payload["metadata"])
        )
        if metadata is not None and metadata.scope.snapshot_id != payload.get("snapshot_id"):
            refuse_readout(
                "readout.serialization.identity_mismatch",
                source_snapshot_id=payload.get("snapshot_id"),
                cell_key=None,
                reason="snapshot mismatch",
            )
        sequential = (
            None
            if payload.get("sequential_snapshot") is None
            else SequentialSnapshot.model_validate_json(json.dumps(payload["sequential_snapshot"]))
        )
        rows: list[Any] = [model.model_validate_json(json.dumps(row)) for row in payload["rows"]]
        checkpoints = []
        for row in rows:
            result = getattr(row, "sequential_result", None)
            if result is not None:
                checkpoints.append(result.checkpoint)
        if metadata is not None:
            for record in metadata.cells:
                evidence = None if record.sampling is None else record.sampling.evidence
                checkpoint = getattr(evidence, "checkpoint", None)
                if checkpoint is not None:
                    checkpoints.append(checkpoint)
        if checkpoints and sequential is None:
            refuse_readout(
                "readout.serialization.sequential_snapshot_required",
                checkpoint_ids=tuple(
                    sorted(checkpoint.checkpoint_id for checkpoint in checkpoints)
                ),
            )
        if sequential is not None:
            for checkpoint in checkpoints:
                checkpoint.verify_snapshot(sequential)
        kwargs = {
            "metadata": metadata,
            "source": payload.get("source"),
            "sequential_snapshot": sequential,
        }
        if collection_name in {"DailyMetricValues", "DailyLiftEstimates"}:
            kwargs["envelope_view"] = payload.get("envelope_view")
            kwargs["completion_policy"] = payload.get("completion_policy", False)
        collection = collection_type(rows, **kwargs)
        persisted = payload.get("persisted_cells")
        if persisted is not None:
            # Upward: persisted cells decode through ResultCell, which rebuilds this metadata.
            ResultCell = import_module("increment.result_envelope").ResultCell
            persisted_cells = tuple(ResultCell.from_payload(cell) for cell in persisted)
            if len(persisted_cells) != len(rows):
                refuse_readout(
                    "readout.serialization.identity_mismatch",
                    source_snapshot_id=None if metadata is None else metadata.scope.snapshot_id,
                    cell_key=None,
                    reason="persisted-cell roster differs from collection rows",
                )
            if metadata is None or metadata.run_id is None or metadata.analysis_spec_hash is None:
                refuse_readout(
                    "readout.serialization.identity_mismatch",
                    source_snapshot_id=None if metadata is None else metadata.scope.snapshot_id,
                    cell_key=None,
                    reason="persisted cells require run metadata",
                )
            for row, cell in zip(rows, persisted_cells, strict=True):
                cell_key = cell.identity.key.model_dump(mode="json")
                if (
                    cell.identity.key != CellKey.from_row(row)
                    or cell.source_snapshot_id != getattr(row, "source_snapshot_id", None)
                    or cell.identity.experiment_id is None
                    or cell.identity.analysis_spec_hash is None
                    or cell.provenance.run_id != metadata.run_id
                    or cell.provenance.source_content_digest != cell.identity.source_content_digest
                ):
                    refuse_readout(
                        "readout.serialization.identity_mismatch",
                        source_snapshot_id=cell.source_snapshot_id,
                        cell_key=cell_key,
                        reason="persisted cell identity or provenance disagrees with collection",
                    )
                if (
                    cell.row_kind == "lift_estimate"
                    and getattr(row, "confidence_set", None) is not None
                ):
                    expected = ResultCell.from_row(
                        row,
                        metadata,
                        created_at=cell.provenance.created_at,
                    )
                    row_matches = (
                        cell.projection_fields == expected.projection_fields
                        and cell.components == expected.components
                        and cell.summary == expected.summary
                    )
                else:
                    retained_row = cell._projection_row()
                    row_matches = retained_row.model_dump(mode="json") == row.model_dump(
                        mode="json"
                    )
                if not row_matches:
                    refuse_readout(
                        "readout.serialization.identity_mismatch",
                        source_snapshot_id=cell.source_snapshot_id,
                        cell_key=cell_key,
                        reason="persisted retained row disagrees with collection row",
                    )
            collection._persisted_cells = persisted_cells
        return collection


def dump_collection(results):
    import json

    metadata = results.metadata
    payload = {
        "kind": "increment.readout",
        "schema_version": 2,
        "collection": type(results).__name__,
        "row_model": results._model.__name__,
        "snapshot_id": None if metadata is None else metadata.scope.snapshot_id,
        "source": results.source,
        "metadata": None if metadata is None else metadata.model_dump(mode="json"),
        "sequential_snapshot": None
        if results.sequential_snapshot is None
        else results.sequential_snapshot.model_dump(mode="json"),
        "rows": [
            row.model_dump(
                mode="json",
                exclude={"allocation_alpha"}
                if getattr(row, "allocation_alpha", None) is None
                else None,
            )
            for row in results
        ],
    }
    if getattr(results, "_persisted_cells", None) is not None:
        payload["persisted_cells"] = [cell.to_payload() for cell in results._persisted_cells]
    if type(results).__name__ in {"DailyMetricValues", "DailyLiftEstimates"}:
        payload["envelope_view"] = results._envelope_view
        payload["completion_policy"] = results._envelope_completion_policy
    return json.dumps(payload, allow_nan=False)
