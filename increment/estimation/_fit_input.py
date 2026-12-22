"""Validation shared by fits to experiments' estimates and standard errors."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

from increment.errors import InvalidRequestError, RefusalSpec, refuse

INVALID_FIT_INPUT = RefusalSpec(
    "synthesis.invalid_fit_input",
    InvalidRequestError,
    template="Invalid replication fit input: {reason}.",
)


def validate_estimates(y: Sequence[float], se: Sequence[float]) -> None:
    """Refuse fewer than two pairs, non-finite estimates or non-positive standard errors."""
    if len(y) != len(se) or len(y) < 2:
        refuse(
            INVALID_FIT_INPUT,
            reason="at least two paired estimates and standard errors are required",
        )
    if any(not isfinite(value) for value in y) or any(
        not isfinite(error) or error <= 0.0 for error in se
    ):
        refuse(
            INVALID_FIT_INPUT,
            reason="estimates must be finite and standard errors finite and positive",
        )
