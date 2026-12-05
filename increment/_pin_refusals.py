"""Coded refusals shared by the ledger, program report, archive and historical prior."""

from __future__ import annotations

from datetime import UTC, datetime

from increment.errors import InvalidRequestError, RefusalSpec

RUN_MISMATCH = RefusalSpec(
    "portfolio.corpus.run_mismatch",
    InvalidRequestError,
    template="Experiment {experiment_id!r} does not match its archived run: {reason}.",
)
INVALID_CHRONOLOGY = RefusalSpec(
    "portfolio.event.invalid_chronology",
    InvalidRequestError,
    template="The {event} time {occurred_at} for {experiment_id!r} must {limit}.",
)
DUPLICATE_ARCHIVE = RefusalSpec(
    "portfolio.program.duplicate_archive",
    InvalidRequestError,
    template=(
        "More than one archive entry for {experiment_id!r} is visible at the cutoff: {reason}."
    ),
)

NEEDS_TIME_ZONE = "include a time zone"


def utc_iso(moment: datetime) -> str:
    """Render an aware time as ISO 8601 in UTC."""
    return moment.astimezone(UTC).isoformat()


def on_or_after(moment: datetime, when: str) -> str:
    """Describe a lower bound for an ordering refusal's ``limit``."""
    return f"be on or after {utc_iso(moment)}, {when}"


def on_or_before(moment: datetime, when: str) -> str:
    """Describe an upper bound for an ordering refusal's ``limit``."""
    return f"be on or before {utc_iso(moment)}, {when}"
