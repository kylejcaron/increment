"""Resolve qualified warehouse relation names through Ibis identifiers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from increment.semantics.models import RelationLocator

if TYPE_CHECKING:
    from ibis import Table
    from ibis.backends.sql import SQLBackend


def relation_table_arguments(
    relation: str | RelationLocator,
) -> tuple[str, str | tuple[str, str] | None]:
    """Split a qualified relation into Ibis' table name and database argument."""
    if isinstance(relation, str):
        parts = relation.split(".")
        if not 1 <= len(parts) <= 3 or any(not part for part in parts):
            raise ValueError("relation must have one to three non-empty identifier parts")
        if len(parts) == 1:
            catalog, schema, name = None, None, parts[0]
        elif len(parts) == 2:
            catalog, schema, name = None, parts[0], parts[1]
        else:
            catalog, schema, name = parts
    else:
        catalog, schema, name = relation.catalog, relation.schema_name, relation.name
    namespaces = tuple(part for part in (catalog, schema) if part is not None)
    database = (
        None
        if not namespaces
        else namespaces[0]
        if len(namespaces) == 1
        else (namespaces[0], namespaces[1])
    )
    return name, database


def resolve_relation_table(con: SQLBackend, relation: str | RelationLocator) -> Table:
    """Resolve a locator through Ibis without interpolating SQL identifiers."""
    name, database = relation_table_arguments(relation)
    return con.table(name, database=database)
