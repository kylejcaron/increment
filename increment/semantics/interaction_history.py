"""Shared assignment-history declarations, independent of a live connection."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NoReturn, Self, cast

from pydantic import StrictBytes, StrictInt, TypeAdapter, ValidationError

from increment._canonical import canonical_json_bytes, declaration_value
from increment._overlap_evidence import Identity, Instant, OverlapModel, Sha256, _instant_json
from increment._overlap_refusals import SCAN_INVALID
from increment._overlap_sdk import OverlapSdkArchive, _factor
from increment.assignment._archive import describe_archived_factor
from increment.errors import CodedError, refuse
from increment.semantics.interaction_scan import (
    ConfiguredExperiment,
    ConfiguredFactorLaw,
    ConfiguredInteractionFamily,
    ConfiguredJointLaw,
    ConfiguredJointStudy,
    ConfiguredPairKey,
    ConfiguredPairStudy,
    ConfiguredSetKey,
    ConfiguredSetStudy,
    ExperimentIdentity,
    InteractionCombination,
    InventoryEntry,
    PairKey,
    ResolvedConfiguredAssignment,
    ScanReason,
    _configured_concurrent,
)
from increment.semantics.models import ConversionMetric, MeanMetric
from increment.semantics.overlap import OverlapFactor, OverlapLaw, OverlapMetric, OverlapStudy

if TYPE_CHECKING:
    from increment.semantics.models import Definitions, Experiment, Metric


HistoryRole = Literal["eligibility", "decisions", "deliveries", "archives"]
HISTORY_ROLES: Mapping[HistoryRole, tuple[str, ...]] = MappingProxyType(
    {
        "eligibility": (
            "unit_id",
            "experiment_id",
            "revision",
            "eligible",
            "eligibility_at",
            "entry_at",
            "gate",
            "gate_at",
        ),
        "decisions": (
            "event_id",
            "unit_id",
            "target",
            "experiment_id",
            "revision",
            "archive_sha256",
            "status",
            "selected_experiment",
            "arm",
            "assigned_weight",
            "decided_at",
        ),
        "deliveries": (
            "event_id",
            "unit_id",
            "target",
            "experiment_id",
            "revision",
            "delivered_arm",
            "delivered_at",
        ),
        "archives": (
            "target",
            "experiment_id",
            "revision",
            "active_from",
            "active_until",
            "origin",
            "archive_sha256",
            "archive_payload",
        ),
    }
)
HISTORY_REQUIRED_ROLES: Mapping[HistoryRole, tuple[str, ...]] = MappingProxyType(
    {
        role: tuple(
            name for name in names if role != "eligibility" or name not in {"gate", "gate_at"}
        )
        for role, names in HISTORY_ROLES.items()
    }
)
_ALL_ROLES = frozenset(role for roles in HISTORY_ROLES.values() for role in roles)
_IDENTITY = TypeAdapter(Identity)
_COORDINATE = TypeAdapter(tuple[Identity, Identity, Identity])
_INSTANT = TypeAdapter(Instant)


def _invalid(field: str, reason: str) -> NoReturn:
    refuse(SCAN_INVALID, field=field, reason=reason)


def _validated[T](adapter: TypeAdapter[T], value: object, field: str) -> T:
    try:
        return adapter.validate_python(value)
    except ValidationError:
        pass
    _invalid(field, "invalid_value")


@dataclass(frozen=True, slots=True)
class InteractionTable:
    """One qualified history relation, its lower coverage bound and column names."""

    table: tuple[str, str, str]
    covered_from: datetime
    roles: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        coordinate = _validated(_COORDINATE, self.table, "table")
        if any(not part.strip() for part in coordinate):
            _invalid("table", "blank_coordinate")
        covered_from = _validated(_INSTANT, self.covered_from, "covered_from")
        if not isinstance(self.roles, Mapping):
            _invalid("roles", "invalid_value")
        roles = dict(self.roles)
        if any(
            type(role) is not str
            or role not in _ALL_ROLES
            or type(column) is not str
            or not column.strip()
            for role, column in roles.items()
        ):
            _invalid("roles", "unknown_or_blank_role")
        if len(set(roles.values())) != len(roles):
            _invalid("roles", "duplicate_column")
        for role, column in roles.items():
            roles[role] = _validated(_IDENTITY, column, "roles")
        object.__setattr__(self, "table", coordinate)
        object.__setattr__(self, "covered_from", covered_from)
        object.__setattr__(self, "roles", MappingProxyType(roles))


@dataclass(frozen=True, slots=True)
class InteractionHistory:
    """A reusable mapping of shared eligibility, decisions, deliveries and archives."""

    source_id: str
    unit_namespace: str
    eligibility: InteractionTable
    decisions: InteractionTable
    deliveries: InteractionTable
    archives: InteractionTable
    _mapping_sha256: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("source_id", "unit_namespace"):
            value = _validated(_IDENTITY, getattr(self, name), name)
            if not value.strip():
                _invalid(name, "blank_identity")
            object.__setattr__(self, name, value)
        for role, allowed in HISTORY_ROLES.items():
            table = getattr(self, role)
            if not isinstance(table, InteractionTable):
                _invalid(role, "invalid_table")
            if table.roles.keys() - set(allowed):
                _invalid(f"{role}.roles", "unknown_role")
            used = (
                *HISTORY_REQUIRED_ROLES[role],
                *(
                    name
                    for name in allowed
                    if name in table.roles and name not in HISTORY_REQUIRED_ROLES[role]
                ),
            )
            columns = tuple(table.roles.get(name, name) for name in used)
            if len(set(columns)) != len(columns):
                _invalid(f"{role}.roles", "duplicate_column")
        object.__setattr__(
            self,
            "_mapping_sha256",
            sha256(canonical_json_bytes(_mapping_payload(self))).hexdigest(),
        )

    @property
    def mapping_sha256(self) -> str:
        """Identify the exact coordinates, resolved roles and coverage declarations."""
        return self._mapping_sha256


def history_feed_key(history: InteractionHistory, role: HistoryRole) -> str:
    """The existing snapshot-completeness key for one mapped history feed."""
    return f"interaction:{history.source_id}:{role}"


def _mapping_payload(history: InteractionHistory) -> dict[str, object]:
    tables = {}
    for role, allowed in HISTORY_ROLES.items():
        table = getattr(history, role)
        tables[role] = {
            "table": table.table,
            "covered_from": _instant_json(table.covered_from),
            "roles": {name: table.roles.get(name, name) for name in allowed},
        }
    return {
        "kind": "interaction_history.mapping.v1",
        "source_id": history.source_id,
        "unit_namespace": history.unit_namespace,
        "tables": tables,
    }


def interaction_metric_sha256(metric: Metric) -> str:
    """Identify the exact saved outcome recipe, even when not shown on the dashboard."""
    return sha256(canonical_json_bytes(declaration_value(metric))).hexdigest()


class _HistoryModel(OverlapModel):
    @classmethod
    def _invalid_field(cls, field: str, reason: str) -> NoReturn:
        _invalid(field, reason)


class _ExternalArchive(_HistoryModel):
    """Original publisher declaration of a binary independent assignment law."""

    format: StrictInt
    scheme: Literal["independent_unit_bernoulli"]
    target: Identity
    experiment_id: Identity
    revision: Identity
    unit_namespace: Identity
    off: Identity
    on: Identity
    off_weight: StrictInt
    on_weight: StrictInt
    arm_draw_id: Identity
    layer: Identity | None
    gate_basis: Literal["preassigned_roster"]
    admission: Literal["both_guaranteed", "joint_gate_required", "joint_gate_impossible"]
    rule_source_id: Identity
    rule_version: Identity
    independence_ref: Identity
    admission_open: Instant | None = None

    def _validate_overlap(self) -> Self:
        if self.format != 1:
            _invalid("archive_payload", "unsupported_format")
        if "admission_open" in self.model_fields_set and self.admission_open is None:
            _invalid("admission_open", "invalid_value")
        if any(
            not value.strip()
            for value in (
                self.target,
                self.experiment_id,
                self.revision,
                self.unit_namespace,
                self.off,
                self.on,
                self.arm_draw_id,
                self.rule_source_id,
                self.rule_version,
                self.independence_ref,
            )
        ) or (self.layer is not None and not self.layer.strip()):
            _invalid("archive_payload", "blank_identity")
        if self.off == self.on:
            _invalid("archive_payload", "duplicate_arm")
        if not all(0 < value < 2**53 for value in (self.off_weight, self.on_weight)):
            _invalid("archive_payload", "invalid_weight")
        return self

    def factor(self) -> OverlapFactor:
        """Retain the original declared integer weights, without normalization."""
        return OverlapFactor(
            target=self.target,
            experiment=self.experiment_id,
            revision=self.revision,
            off=self.off,
            on=self.on,
            off_weight=self.off_weight,
            on_weight=self.on_weight,
            arm_draw_id=self.arm_draw_id,
            layer=self.layer,
        )


def _unique_archive_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _invalid("archive_payload", "duplicate_key")
        result[key] = value
    return result


def _archive_nonfinite(_: str) -> NoReturn:
    _invalid("archive_payload", "nonfinite_number")


def _external_archive(raw: bytes) -> _ExternalArchive:
    decoded: object = None
    valid = False
    try:
        decoded = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_archive_object,
            parse_constant=_archive_nonfinite,
        )
        valid = canonical_json_bytes(decoded) == raw
    except CodedError:
        raise
    except (ValueError, RecursionError):
        pass
    if not valid:
        _invalid("archive_payload", "noncanonical_json")
    return _ExternalArchive.model_validate(decoded)


class InteractionArchiveRecord(_HistoryModel):
    """One bounded original archive row, retaining its exact source bytes."""

    target: Identity
    experiment_id: Identity
    revision: Identity
    active_from: Instant
    active_until: Instant
    origin: Literal["sdk_v1", "external"]
    archive_sha256: Sha256
    archive_payload: StrictBytes

    def _validate_overlap(self) -> Self:
        if any(not value.strip() for value in (self.target, self.experiment_id, self.revision)):
            _invalid("archives", "blank_identity")
        if self.active_from >= self.active_until:
            _invalid("active_until", "invalid_active_window")
        if sha256(self.archive_payload).hexdigest() != self.archive_sha256:
            _invalid("archive_sha256", "archive_hash_mismatch")
        if self.origin == "external":
            original = _external_archive(self.archive_payload)
            if (original.target, original.experiment_id, original.revision) != (
                self.target,
                self.experiment_id,
                self.revision,
            ):
                _invalid("archives", "archive_identity_mismatch")
            if original.admission_open is not None and not (
                self.active_from <= original.admission_open < self.active_until
            ):
                _invalid("admission_open", "archive_date_mismatch")
        else:
            archive = OverlapSdkArchive.from_bytes(self.archive_payload)
            descriptor = describe_archived_factor(
                archive._evaluator, self.target, self.experiment_id
            )
            if isinstance(descriptor, str) or descriptor.revision != self.revision:
                _invalid("archives", "archive_identity_mismatch")
        return self

    def _baseline_arm(self, control: str) -> str | None:
        if self.origin == "external":
            return _external_archive(self.archive_payload).off
        archive = OverlapSdkArchive.from_bytes(self.archive_payload)
        descriptor = describe_archived_factor(archive._evaluator, self.target, self.experiment_id)
        if isinstance(descriptor, str):
            return None
        return control if any(arm == control for arm, _ in descriptor.arms) else None


def _parse_archive_record(row: Mapping[str, object]) -> InteractionArchiveRecord:
    """Validate one normalized source row without accepting undeclared columns."""
    return InteractionArchiveRecord.model_validate(row)


def _digest(kind: str, **facts: object) -> str:
    return sha256(canonical_json_bytes({"kind": kind, **facts})).hexdigest()


def _scientific_definition(experiment: Experiment) -> dict[str, object]:
    payload = cast("dict[str, object]", declaration_value(experiment))
    payload.pop("description", None)
    plan = cast("dict[str, object]", payload["plan"])
    for role in ("primary", "secondaries", "guardrails"):
        entries = plan[role]
        if isinstance(entries, list):
            plan[role] = sorted(entries, key=canonical_json_bytes)
    return payload


def interaction_definition_sha256(experiment: Experiment) -> str:
    """Fingerprint the saved experiment declaration, not a compiled readout."""
    return sha256(canonical_json_bytes(_scientific_definition(experiment))).hexdigest()


def _definitions_sha256(definitions: Definitions) -> str:
    payload = cast("dict[str, object]", declaration_value(definitions))
    payload["experiments"] = [
        _scientific_definition(item)
        for item in sorted(definitions.experiments, key=lambda item: item.name)
    ]
    for key in ("metrics", "fact_sources", "dim_sources", "exposures"):
        payload[key] = sorted(
            cast("list[dict[str, object]]", payload[key]), key=lambda item: str(item["name"])
        )
    return sha256(canonical_json_bytes(payload)).hexdigest()


def _reasons(*groups: tuple[ScanReason, ...]) -> tuple[ScanReason, ...]:
    return tuple(
        sorted({reason for group in groups for reason in group}, key=lambda reason: reason.code)
    )


def _reason(code: str) -> tuple[ScanReason, ...]:
    return (ScanReason(code=code),)


def _saved_metrics(
    definitions: Definitions, saved: Experiment
) -> tuple[
    tuple[OverlapMetric, ...],
    tuple[tuple[str, Literal["primary", "guardrail", "secondary", "unassigned"]], ...],
    tuple[tuple[str, str], ...],
]:
    recipes = []
    roles = []
    unsupported = []
    by_name = {metric.name: metric for metric in definitions.metrics}
    declared_roles = saved.plan.role_names()
    for name in sorted(saved.metric_names):
        metric = by_name.get(name)
        roles.append(
            (
                name,
                cast(
                    'Literal["primary", "guardrail", "secondary", "unassigned"]',
                    declared_roles.get(name, "unassigned"),
                ),
            )
        )
        issue = None
        if not isinstance(metric, (MeanMetric, ConversionMetric)):
            issue = "unsupported_metric_kind"
        elif metric.entity != saved.unit:
            issue = "metric_unit_mismatch"
        elif isinstance(metric, MeanMetric) and metric.winsorization is not None:
            issue = "unsupported_winsorization"
        else:
            binding = saved.plan.entry(name)
            if binding is not None and (
                binding.wants_cuped
                or binding.wants_cuped_multicovariate
                or binding.wants_finite_sample
            ):
                issue = "unsupported_metric_method"
        if issue is not None:
            unsupported.append((name, issue))
            continue
        assert isinstance(metric, (MeanMetric, ConversionMetric))
        recipes.append(
            OverlapMetric(
                name=name,
                unit="probability" if isinstance(metric, ConversionMetric) else metric.fact,
                definition_sha256=interaction_metric_sha256(metric),
                kind="binary_mean" if isinstance(metric, ConversionMetric) else "mean",
                role="secondary",
                better="lower" if metric.preferred_direction == "decrease" else "higher",
                margin_abs=0.0,
            )
        )
    return tuple(recipes), tuple(roles), tuple(unsupported)


def _configured_law(
    saved: Experiment, row: InteractionArchiveRecord, history: InteractionHistory
) -> tuple[ConfiguredFactorLaw | None, datetime, tuple[str, ...], tuple[ScanReason, ...]]:
    admission_open = row.active_from
    if row.origin == "external":
        original = _external_archive(row.archive_payload)
        factor = original.factor()
        admission_open = original.admission_open or row.active_from
        law = ConfiguredFactorLaw(
            factor=factor,
            archive_sha256=row.archive_sha256,
            origin="external",
            gate_basis=original.gate_basis,
            admission=original.admission,
            rule_source_id=original.rule_source_id,
            rule_version=original.rule_version,
            independence_ref=original.independence_ref,
        )
        if original.unit_namespace != history.unit_namespace:
            return law, admission_open, (factor.off, factor.on), _reason("unit_namespace_mismatch")
    else:
        archive = OverlapSdkArchive.from_bytes(row.archive_payload)
        original_sdk = describe_archived_factor(archive._evaluator, row.target, row.experiment_id)
        assert not isinstance(original_sdk, str)
        arms = tuple(key for key, _ in original_sdk.arms)
        if len(arms) != 2:
            return None, admission_open, arms, _reason("unsupported_arms")
        if saved.control_group not in arms:
            return None, admission_open, arms, _reason("definition_control_mismatch")
        on = next(arm for arm in arms if arm != saved.control_group)
        factor, descriptor = _factor(
            "A", archive, row.target, row.experiment_id, saved.control_group, on
        )
        admission = (
            "joint_gate_impossible"
            if not descriptor.can_assign
            else "both_guaranteed"
            if descriptor.always_assign
            else "joint_gate_required"
        )
        law = ConfiguredFactorLaw(
            factor=factor,
            archive_sha256=row.archive_sha256,
            origin="sdk_v1",
            gate_basis="common_entry_archived_draws",
            admission=admission,
            rule_source_id="increment.assignment.protocol-v1",
            rule_version="1",
            holdout_domain=(
                None
                if descriptor.holdout_domain is None
                else sha256(descriptor.holdout_domain).hexdigest()
            ),
            held_out_bps=descriptor.held_out_bps,
        )
    reasons = ()
    if factor.off != saved.control_group:
        reasons = _reason("definition_control_mismatch")
    allocation = saved.allocation
    if allocation is not None:
        # The saved declaration is floating-point; round each exact archived probability once.
        if set(allocation) != {factor.off, factor.on} or any(
            allocation[arm] != float(probability)
            for arm, probability in zip(
                (factor.off, factor.on), factor.arm_probabilities, strict=True
            )
        ):
            reasons = _reasons(reasons, _reason("definition_allocation_mismatch"))
    return law, admission_open, (factor.off, factor.on), reasons


def _role_projection(history: InteractionHistory, role: HistoryRole) -> dict[str, object]:
    table = getattr(history, role)
    return {
        "table": table.table,
        "roles": {name: table.roles.get(name, name) for name in HISTORY_ROLES[role]},
    }


def _study_facts(
    assignments: tuple[ResolvedConfiguredAssignment, ...],
    history: InteractionHistory,
    *,
    start: datetime,
    end: datetime,
) -> dict[str, object]:
    ordered = sorted(assignments, key=lambda item: item.entry.identity.sort_key)
    entry_open = max(item.admission_open for item in ordered)
    target = (
        "jointly_eligible"
        if all(item.law.admission == "both_guaranteed" for item in ordered)
        else "jointly_eligible_and_enrolled"
    )
    factors = tuple(
        {
            "identity": item.entry.identity.model_dump(mode="json"),
            "archive_sha256": item.entry.archive_sha256,
            "admission_open": item.admission_open,
            "law": item.law.model_dump(mode="json"),
        }
        for item in ordered
    )
    return _population_facts(
        history, factors, entry_open=entry_open, start=start, end=end, target=target
    )


def _population_facts(
    history: InteractionHistory,
    factors: tuple[Mapping[str, object], ...],
    *,
    entry_open: datetime,
    start: datetime,
    end: datetime | None,
    target: str,
) -> dict[str, object]:
    eligibility = _digest(
        "interaction_history.eligibility.v1",
        unit_namespace=history.unit_namespace,
        factors=factors,
        entry_open=entry_open,
        projection=_role_projection(history, "eligibility"),
        predicate="all_eligible_before_any_first_decision",
    )
    enrollment = _digest(
        "interaction_history.enrollment.v1",
        unit_namespace=history.unit_namespace,
        factors=factors,
        entry_open=entry_open,
        projection=_role_projection(history, "decisions"),
        predicate="original_first_decisions_and_all_preassigned_gates_before_any_decision",
    )
    population = _digest(
        "interaction_history.population.v1",
        source_id=history.source_id,
        unit_namespace=history.unit_namespace,
        factors=factors,
        entry_open=entry_open,
        start=start,
        end=end,
        target=target,
        eligibility_rule_sha256=eligibility,
        enrollment_rule_sha256=enrollment,
    )
    return {
        "unit_namespace": history.unit_namespace,
        "entry_open": entry_open,
        "start": start,
        "end": end,
        "target": target,
        "eligibility_rule_sha256": eligibility,
        "enrollment_rule_sha256": enrollment,
        "population_id": population,
    }


def _configured_experiment(
    definitions: Definitions,
    saved: Experiment,
    rows: tuple[InteractionArchiveRecord, ...],
    history: InteractionHistory,
) -> ConfiguredExperiment:
    start = datetime.combine(saved.start_day, time.min, UTC)
    horizon = saved.observation_horizon_day
    end = None if horizon is None else datetime.combine(horizon + timedelta(days=1), time.min, UTC)
    metrics, roles, unsupported = _saved_metrics(definitions, saved)
    reasons = ()
    if saved.unit != history.unit_namespace:
        reasons = _reasons(reasons, _reason("unit_namespace_mismatch"))
    if saved.day_boundary != "UTC":
        reasons = _reasons(reasons, _reason("unsupported_day_boundary"))
    if saved.design is not None or saved.cluster is not None:
        reasons = _reasons(reasons, _reason("unsupported_design"))
    if saved.allocation_scheme not in (None, "independent"):
        reasons = _reasons(reasons, _reason("unsupported_allocation_scheme"))
    if saved.plan.inference is not None:
        reasons = _reasons(reasons, _reason("unsupported_sequential_inference"))
    if saved.breakouts or saved.factors:
        reasons = _reasons(reasons, _reason("unsupported_breakouts"))
    declaration = {
        "name": saved.name,
        "definition_sha256": interaction_definition_sha256(saved),
        "unit_namespace": saved.unit,
        "start": start,
        "end": end,
        "alpha": saved.plan.alpha,
        "metrics": metrics,
        "metric_roles": roles,
        "unsupported_metrics": unsupported,
    }
    matching = tuple(row for row in rows if row.experiment_id == saved.name)
    if not matching:
        return ConfiguredExperiment.model_validate(
            {
                **declaration,
                "reasons": _reasons(reasons, _reason("archive_missing")),
            }
        )
    relevant = tuple(
        row
        for row in matching
        if (end is None or row.active_from < end) and start < row.active_until
    )
    selected = min(
        relevant or matching,
        key=lambda row: (row.active_from, row.target, row.revision, row.archive_sha256),
    )
    law, opening, arms, law_reasons = _configured_law(saved, selected, history)
    reasons = _reasons(reasons, law_reasons)
    if end is not None and len(relevant) > 1:
        reasons = _reasons(reasons, _reason("allocation_switch"))
    if opening >= start or (end is not None and selected.active_until < end):
        reasons = _reasons(reasons, _reason("incompatible_window"))
    entry = InventoryEntry(
        identity=ExperimentIdentity(
            target=selected.target, experiment_id=selected.experiment_id, revision=selected.revision
        ),
        archive_sha256=selected.archive_sha256,
        unit_namespace=(
            _external_archive(selected.archive_payload).unit_namespace
            if selected.origin == "external"
            else history.unit_namespace
        ),
        active_from=selected.active_from,
        active_until=selected.active_until,
        arms=arms,
        display_name=saved.name,
        reasons=tuple(reason.code for reason in reasons),
    )
    assignment = None
    if (
        law is not None
        and entry.unit_namespace == history.unit_namespace
        and saved.unit == history.unit_namespace
    ):
        facts = {
            "identity": entry.identity.model_dump(mode="json"),
            "archive_sha256": entry.archive_sha256,
            "law": law.model_dump(mode="json"),
            "admission_open": opening,
        }
        target = (
            "jointly_eligible"
            if law.admission == "both_guaranteed"
            else "jointly_eligible_and_enrolled"
        )
        population = _population_facts(
            history, (facts,), entry_open=opening, start=start, end=end, target=target
        )
        assignment = ResolvedConfiguredAssignment.model_validate(
            {
                **{
                    name: population[name]
                    for name in (
                        "population_id",
                        "eligibility_rule_sha256",
                        "enrollment_rule_sha256",
                        "target",
                    )
                },
                "entry": entry,
                "admission_open": opening,
                "law": law,
            }
        )
    return ConfiguredExperiment.model_validate(
        {
            **declaration,
            "assignment": assignment,
            "archive_entry": entry,
            "reasons": reasons,
        }
    )


def _law_issues(experiments: tuple[ConfiguredExperiment, ...]) -> tuple[ScanReason, ...]:
    reasons = _reasons(*(item.reasons for item in experiments))
    laws = tuple(None if item.assignment is None else item.assignment.law for item in experiments)
    if any(law is None for law in laws):
        return reasons or _reason("assignment_law_unavailable")
    available = tuple(law for law in laws if law is not None)
    if len({law.origin for law in available}) != 1:
        reasons = _reasons(reasons, _reason("mixed_archive_origins"))
    if any(law.admission == "joint_gate_impossible" for law in available):
        reasons = _reasons(reasons, _reason("joint_gate_impossible"))
    for factor_field, code in (
        ("target", "duplicate_target"),
        ("experiment", "duplicate_experiment"),
        ("arm_draw_id", "shared_arm_draw"),
    ):
        if len({getattr(law.factor, factor_field) for law in available}) != len(available):
            reasons = _reasons(reasons, _reason(code))
    layers = [law.factor.layer for law in available if law.factor.layer is not None]
    if len(set(layers)) != len(layers):
        reasons = _reasons(reasons, _reason("same_layer"))
    external = tuple(law for law in available if law.origin == "external")
    if external and len({law.independence_ref for law in external}) != 1:
        reasons = _reasons(reasons, _reason("independence_declaration_mismatch"))
    holdouts: dict[str, int] = {}
    for law in available:
        if law.holdout_domain is not None:
            previous = holdouts.setdefault(law.holdout_domain, law.held_out_bps)
            if previous != law.held_out_bps:
                reasons = _reasons(reasons, _reason("shared_gate_mismatch"))
    return reasons


def _revision_issues(
    experiments: tuple[ConfiguredExperiment, ...],
    archives: tuple[InteractionArchiveRecord, ...],
    *,
    start: datetime,
    end: datetime | None,
) -> tuple[ScanReason, ...]:
    if end is None:
        return ()
    for experiment in experiments:
        relevant = sum(
            row.experiment_id == experiment.name
            and row.active_from < end
            and start < row.active_until
            for row in archives
        )
        if relevant > 1:
            return _reason("allocation_switch")
    return ()


def _law_facts(
    assignments: tuple[ResolvedConfiguredAssignment, ...], facts: Mapping[str, object]
) -> dict[str, object]:
    available = tuple(item.law for item in assignments)
    first = available[0]
    original_sources = tuple((law.rule_source_id, law.rule_version) for law in available)
    return {
        "scheme": "independent_unit_bernoulli",
        "origin": first.origin,
        "archive_sha256": tuple(law.archive_sha256 for law in available),
        "gate_basis": first.gate_basis,
        "admission": (
            "both_guaranteed"
            if all(law.admission == "both_guaranteed" for law in available)
            else "joint_gate_required"
        ),
        "rule_source_id": (
            first.rule_source_id
            if first.origin == "sdk_v1"
            else _digest("interaction_history.rule_sources.v1", sources=original_sources)
        ),
        "rule_version": (
            first.rule_version
            if first.origin == "sdk_v1"
            else _digest("interaction_history.rule_versions.v1", sources=original_sources)
        ),
        "serving_barrier_id": _digest(
            "interaction_history.barrier.v1",
            predicate="all_eligibility_and_required_gates_before_any_first_decision",
            laws=tuple(law.model_dump(mode="json") for law in available),
            entry_open=facts["entry_open"],
            eligibility_rule_sha256=facts["eligibility_rule_sha256"],
            enrollment_rule_sha256=facts["enrollment_rule_sha256"],
        ),
    }


def _study_id(
    assignments: tuple[ResolvedConfiguredAssignment, ...],
    metrics: tuple[OverlapMetric, ...],
    facts: Mapping[str, object],
) -> str:
    ordered = sorted(assignments, key=lambda item: item.entry.identity.sort_key)
    return _digest(
        "interaction_history.study.v1",
        population_id=facts["population_id"],
        factors=tuple(item.entry.identity.model_dump(mode="json") for item in ordered),
        archive_sha256=tuple(item.entry.archive_sha256 for item in ordered),
        metric_definition_sha256=tuple(sorted(metric.definition_sha256 for metric in metrics)),
    )


def _pair_study(
    focal: ConfiguredExperiment,
    candidate: ConfiguredExperiment,
    *,
    history: InteractionHistory,
    universe_id: str,
    archives: tuple[InteractionArchiveRecord, ...],
) -> ConfiguredPairStudy:
    experiments = (focal, candidate)
    reasons = _reasons(
        _law_issues(experiments),
        _revision_issues(experiments, archives, start=focal.start, end=focal.end),
    )
    if not focal.metrics:
        reasons = _reasons(
            reasons,
            tuple(ScanReason(code=code) for _, code in focal.unsupported_metrics)
            or _reason("unsupported_metrics"),
        )
    if focal.end is None:
        reasons = _reasons(reasons, _reason("fixed_window_unavailable"))
    elif candidate.start != focal.start or (
        candidate.end is not None and candidate.end != focal.end
    ):
        reasons = _reasons(reasons, _reason("incompatible_window"))
    entries = tuple(item.archive_entry for item in experiments if item.archive_entry is not None)
    key = None
    entry_open = None
    if len(entries) == 2:
        key = PairKey(
            universe_id=universe_id,
            source_id=history.source_id,
            focal=entries[0].identity,
            candidate=entries[1].identity,
        )
        if all(item.assignment is not None for item in experiments):
            entry_open = max(
                item.assignment.admission_open
                for item in experiments
                if item.assignment is not None
            )
        if (entry_open is not None and entry_open >= focal.start) or (
            focal.end is not None and any(entry.active_until < focal.end for entry in entries)
        ):
            reasons = _reasons(reasons, _reason("incompatible_window"))
    study = None
    if not reasons and focal.end is not None:
        assignments = tuple(
            sorted(
                (item.assignment for item in experiments if item.assignment is not None),
                key=lambda item: item.entry.identity.sort_key,
            )
        )
        facts = _study_facts(assignments, history, start=focal.start, end=focal.end)
        study = OverlapStudy.model_validate(
            {
                **facts,
                "study_id": _study_id(assignments, focal.metrics, facts),
                "a": assignments[0].law.factor,
                "b": assignments[1].law.factor,
                "law": OverlapLaw.model_validate(_law_facts(assignments, facts)),
                "metrics": focal.metrics,
            }
        )
    return ConfiguredPairStudy(
        declaration=ConfiguredPairKey(
            universe_id=universe_id,
            source_id=history.source_id,
            focal=focal.ref,
            candidate=candidate.ref,
        ),
        key=key,
        entry_open=entry_open,
        study=study,
        reasons=reasons,
    )


def _set_study(
    names: tuple[str, ...],
    by_name: Mapping[str, ConfiguredExperiment],
    history: InteractionHistory,
    *,
    archives: tuple[InteractionArchiveRecord, ...],
) -> ConfiguredSetStudy:
    if not isinstance(names, tuple) or not 3 <= len(names) <= 5:
        _invalid("combinations", "requires_three_to_five_names")
    if any(type(name) is not str or name not in by_name for name in names):
        _invalid("combinations", "unknown_experiment")
    if len(set(names)) != len(names):
        _invalid("combinations", "duplicate_experiment")
    experiments = tuple(by_name[name] for name in names)
    focal = experiments[0]
    request = ConfiguredSetKey(
        focal=focal.ref, candidates=tuple(item.ref for item in experiments[1:])
    )
    reasons = _reasons(
        _law_issues(experiments),
        _revision_issues(experiments, archives, start=focal.start, end=focal.end),
    )
    if not focal.metrics:
        reasons = _reasons(
            reasons,
            tuple(ScanReason(code=code) for _, code in focal.unsupported_metrics)
            or _reason("unsupported_metrics"),
        )
    if focal.end is None:
        reasons = _reasons(reasons, _reason("fixed_window_unavailable"))
    elif any(
        item.start != focal.start or (item.end is not None and item.end != focal.end)
        for item in experiments
    ):
        reasons = _reasons(reasons, _reason("incompatible_window"))
    entries = tuple(item.archive_entry for item in experiments if item.archive_entry is not None)
    declaration: InteractionCombination | ConfiguredSetKey = request
    identity = None if focal.archive_entry is None else focal.archive_entry.identity
    entry_open = None
    if len(entries) == len(experiments):
        declaration = InteractionCombination(
            candidates=tuple(entry.identity for entry in entries[1:]),
            joint_assignment="independent_unit_bernoulli",
        )
        if all(item.assignment is not None for item in experiments):
            entry_open = max(
                item.assignment.admission_open
                for item in experiments
                if item.assignment is not None
            )
        if (entry_open is not None and entry_open >= focal.start) or (
            focal.end is not None and any(entry.active_until < focal.end for entry in entries)
        ):
            reasons = _reasons(reasons, _reason("incompatible_window"))
    study = None
    if not reasons and focal.end is not None:
        assignments = tuple(item.assignment for item in experiments if item.assignment is not None)
        facts = _study_facts(assignments, history, start=focal.start, end=focal.end)
        study = ConfiguredJointStudy.model_validate(
            {
                **facts,
                "study_id": _study_id(assignments, focal.metrics, facts),
                "factors": tuple(item.law.factor for item in assignments),
                "law": ConfiguredJointLaw.model_validate(_law_facts(assignments, facts)),
                "metrics": focal.metrics,
            }
        )
    return ConfiguredSetStudy(
        request=request,
        focal=identity,
        declaration=declaration,
        entry_open=entry_open,
        study=study,
        reasons=reasons,
    )


def _configured_family(
    definitions: Definitions,
    archives: tuple[InteractionArchiveRecord, ...],
    *,
    history: InteractionHistory,
    complete_through_by_feed: Mapping[str, datetime | None],
    cutoff: datetime,
    combinations: tuple[tuple[str, ...], ...] = (),
) -> ConfiguredInteractionFamily:
    """Derive a fixed exploratory family solely from saved metadata and original laws.

    Each directed concurrent pair contributes three slots per supported focal recipe.
    Unavailable candidates retain those slots; explicit sets use a separate family.
    The family budget is the minimum saved alpha, never a secondary discovery level.
    """
    cutoff = _validated(_INSTANT, cutoff, "cutoff")
    if not definitions.experiments:
        _invalid("definitions", "missing_experiments")
    if len({item.name for item in definitions.experiments}) != len(definitions.experiments):
        _invalid("definitions", "duplicate_experiment")
    if len({item.name for item in definitions.metrics}) != len(definitions.metrics):
        _invalid("definitions", "duplicate_metric")
    if not isinstance(archives, tuple) or any(
        not isinstance(row, InteractionArchiveRecord) for row in archives
    ):
        _invalid("archives", "invalid_value")
    unique: dict[tuple[str, str, str, datetime, datetime], InteractionArchiveRecord] = {}
    for row in archives:
        key = (row.target, row.experiment_id, row.revision, row.active_from, row.active_until)
        prior = unique.setdefault(key, row)
        if prior != row:
            _invalid("archives", "conflicting_archive")
    rows = tuple(unique.values())
    experiments = tuple(
        _configured_experiment(definitions, saved, rows, history)
        for saved in sorted(definitions.experiments, key=lambda saved: saved.name)
    )
    # A later or unbounded member remains in the family; only its focal preparation refuses.
    definitions_sha256 = _definitions_sha256(definitions)
    universe_id = _digest(
        "interaction_history.universe.v1",
        source_id=history.source_id,
        unit_namespace=history.unit_namespace,
        declarations=tuple(item.ref.model_dump(mode="json") for item in experiments),
    )
    pairs = tuple(
        _pair_study(focal, candidate, history=history, universe_id=universe_id, archives=rows)
        for focal in experiments
        for candidate in experiments
        if focal is not candidate and _configured_concurrent(focal, candidate)
    )
    if not isinstance(combinations, tuple):
        _invalid("combinations", "invalid_value")
    by_name = {item.name: item for item in experiments}
    sets = tuple(_set_study(names, by_name, history, archives=rows) for names in combinations)
    marks = tuple(
        complete_through_by_feed.get(history_feed_key(history, role)) for role in HISTORY_ROLES
    )
    complete_through = None
    if all(mark is not None for mark in marks):
        complete_through = min(
            cutoff, *(_validated(_INSTANT, mark, "complete_through") for mark in marks)
        )
    if any(item.archive_entry is None for item in experiments):
        complete_through = None
    return ConfiguredInteractionFamily(
        source_id=history.source_id,
        universe_id=universe_id,
        unit_namespace=history.unit_namespace,
        definitions_sha256=definitions_sha256,
        mapping_sha256=history.mapping_sha256,
        cutoff=cutoff,
        covered_from=max(getattr(history, role).covered_from for role in HISTORY_ROLES),
        complete_through=complete_through,
        experiments=experiments,
        pair_studies=pairs,
        set_studies=sets,
    )
