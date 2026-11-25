"""Declarations-backed switchback source over warehouse relations."""

from __future__ import annotations

from typing import Any

from increment._evidence_refusals import OPERATION_UNAVAILABLE
from increment._source_types import EvidenceCapabilities
from increment.errors import refuse
from increment.query._relation_resolver import resolve_relation_table
from increment.semantics.models import SwitchbackDeclaration


class SwitchbackWarehouseSource:
    """Switchback relation owner with a run-wide warehouse capture."""

    _RELATION_KEYS = ("switchback:roster", "switchback:schedule", "switchback:observations")

    def __init__(self, session: Any, declaration: SwitchbackDeclaration, context: Any) -> None:
        self._session = session
        self._declaration = declaration
        self.context = context

    @property
    def evidence(self) -> EvidenceCapabilities:
        return EvidenceCapabilities(
            kind="switchback",
            grains=frozenset(),
            breakouts=(),
            shape=None,
            operations=frozenset(),
            unit_rows=False,
            raw_outcomes=False,
            method_fit="none",
            compliance_axis="none",
            count_grains=frozenset(),
            populations=frozenset({"assigned"}),
            sequential_capture="none",
            scalar=None,
            available_covariates=None,
            assignment_relation="none",
            capture="snapshot",
        )

    def close(self) -> None:
        self._session.drop_materialized()

    def declaration_identity(self) -> dict[str, object]:
        return self._declaration.model_dump(mode="json", by_alias=True)

    def resolve_relations(self) -> tuple[Any, Any, Any]:
        """Resolve the declared names through Ibis' identifier-aware table API."""
        return (
            resolve_relation_table(self._session.con, self._declaration.roster),
            resolve_relation_table(self._session.con, self._declaration.schedule),
            resolve_relation_table(self._session.con, self._declaration.observations),
        )

    def pin_sources(self) -> tuple[Any, tuple[Any, Any, Any]]:
        """Capture the declared switchback relations in one warehouse statement."""
        relations = self.resolve_relations()
        pinned = self._session.pin_sources(
            (),
            extra_relations=dict(zip(self._RELATION_KEYS, relations, strict=True)),
        )
        try:
            return pinned, tuple(pinned.source_sql(key) for key in self._RELATION_KEYS)
        except BaseException:
            pinned.drop_materialized()
            raise

    def contrast_stats(self, metric: Any) -> Any:
        refuse(
            OPERATION_UNAVAILABLE,
            constructor=type(self).__name__,
            requested="switchback contrast statistics",
            offered=(),
            route="use from_switchback_frame with a consistent extract until warehouse contrast support is available",
            request=metric.name,
        )

    def planning_baseline(self, metric: Any) -> Any:
        return self.contrast_stats(metric)
