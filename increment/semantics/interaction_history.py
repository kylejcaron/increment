"""Shared assignment-history declarations, independent of a live connection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NoReturn

from pydantic import TypeAdapter, ValidationError

from increment._canonical import canonical_json_bytes, declaration_value
from increment._overlap_evidence import Identity, Instant, _instant_json
from increment._overlap_refusals import SCAN_INVALID
from increment.errors import refuse

if TYPE_CHECKING:
    from increment.semantics.models import Metric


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
