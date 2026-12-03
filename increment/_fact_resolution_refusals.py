"""Fact-resolution refusal specifications shared across query modules."""

from __future__ import annotations

from increment.errors import InvalidRequestError, RefusalSpec

FACT_DECLARED_ANY = RefusalSpec(
    "query.fact_resolution.fact_declared_any",
    InvalidRequestError,
    template=(
        "Fact '{fact_name}' is not declared in any fact source in the definitions. "
        "Available facts: {available}"
    ),
)
