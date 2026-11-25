"""Declarations-backed switchback source over warehouse relations."""

from __future__ import annotations

from typing import Any

from increment._evidence_refusals import OPERATION_UNAVAILABLE
from increment._source_types import EvidenceCapabilities
from increment.errors import refuse
from increment.semantics.artifact import RelationLocator
from increment.semantics.models import SwitchbackDeclaration


class SwitchbackWarehouseSource:
    """Switchback relation owner; contrast acquisition is added by the warehouse reducer."""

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
        )

    def close(self) -> None:
        self._session.drop_materialized()

    def declaration_identity(self) -> dict[str, object]:
        return self._declaration.model_dump(mode="json", by_alias=True)

    def resolve_relations(self) -> tuple[Any, Any, Any]:
        """Resolve the three declared names through Ibis' identifier-aware table API."""
        return tuple(
            _resolve_relation(self._session.con, relation)
            for relation in (
                self._declaration.roster,
                self._declaration.schedule,
                self._declaration.observations,
            )
        )  # type: ignore[return-value]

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
        self.contrast_stats(metric)


def _resolve_relation(con: Any, locator: RelationLocator) -> Any:
    parts = tuple(part for part in (locator.catalog, locator.schema_name) if part is not None)
    database: str | tuple[str, ...] | None
    if len(parts) == 0:
        database = None
    elif len(parts) == 1:
        database = parts[0]
    else:
        database = parts
    return con.table(locator.name, database=database)
