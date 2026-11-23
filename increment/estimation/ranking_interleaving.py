"""Replay logged two-ranker displays and summarize descriptive credit."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from increment.errors import InvalidRequestError, raiser, refusals

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.ranking_interleaving.invalid_request": (
            "Supply eligible query records and a positive display limit."
        ),
        "estimation.ranking_interleaving.invalid_query": (
            "Query {unit_id!r} needs an ID, a recorded first chooser and ordered lists "
            "with no repeated or empty candidate IDs."
        ),
        "estimation.ranking_interleaving.duplicate_unit": (
            "Unit {unit_id!r} is listed twice. Use one query per independent unit."
        ),
        "estimation.ranking_interleaving.display_mismatch": (
            "Query {unit_id!r} does not match the display reconstructed from the two "
            "candidate lists, first chooser and display limit."
        ),
        "estimation.ranking_interleaving.click_not_displayed": (
            "The recorded first click for query {unit_id!r} is not on a displayed item."
        ),
    },
)
_raise = raiser(_REFUSALS)


@dataclass(frozen=True, slots=True)
class InterleavedQuery:
    """One eligible query unit, its two frozen candidate orders and logged display."""

    unit_id: str
    candidates_a: tuple[str, ...]
    candidates_b: tuple[str, ...]
    first_chooser: Literal["A", "B"]
    displayed: tuple[str, ...]
    first_click: str | None


@dataclass(frozen=True, slots=True)
class RankingCredit:
    """Credit per eligible unit, with no inferred p-value or conversion effect."""

    a_credits: int
    b_credits: int
    neutral: int
    mean_credit: float
    a_fraction_among_credited: float | None
    credited_fraction_unavailable_reason: Literal["no_credited_queries"] | None
    inference_unavailable_reason: Literal["credit_symmetry_not_established"] = (
        "credit_symmetry_not_established"
    )


def _next_unshown(candidates: Iterator[str], shown: set[str]) -> str | None:
    return next((item for item in candidates if item not in shown), None)


def _verify_display(query: InterleavedQuery, positions: int) -> set[str]:
    streams = (iter(query.candidates_a), iter(query.candidates_b))
    picker = 0 if query.first_chooser == "A" else 1
    shown: set[str] = set()
    for i in range(positions):
        item = _next_unshown(streams[picker], shown)
        if item is None:
            item = _next_unshown(streams[1 - picker], shown)
        if item is None:
            break
        if i >= len(query.displayed) or query.displayed[i] != item:
            _raise("estimation.ranking_interleaving.display_mismatch", unit_id=query.unit_id)
        shown.add(item)
        picker = 1 - picker
    if len(shown) != len(query.displayed):
        _raise("estimation.ranking_interleaving.display_mismatch", unit_id=query.unit_id)
    return shown


def _credit(query: InterleavedQuery, positions: int) -> int:
    a, b = set(query.candidates_a), set(query.candidates_b)
    if (
        not query.unit_id
        or query.first_chooser not in ("A", "B")
        or "" in a
        or "" in b
        or len(a) != len(query.candidates_a)
        or len(b) != len(query.candidates_b)
    ):
        _raise("estimation.ranking_interleaving.invalid_query", unit_id=query.unit_id)
    shown = _verify_display(query, positions)
    click = query.first_click
    if click is None:
        return 0
    if click not in shown:
        _raise("estimation.ranking_interleaving.click_not_displayed", unit_id=query.unit_id)
    return int(click in a) - int(click in b)


def estimate_ranking_credit(
    queries: Sequence[InterleavedQuery], *, positions: int
) -> RankingCredit:
    """Verify recorded mixed rankings and count first clicks on exclusive candidates.

    Args:
        queries: One record per independent eligible unit. Use the same pair of
            ranker versions and the same click rule and horizon for all records.
        positions: The registered maximum number of displayed candidates.

    Returns:
        RankingCredit: Descriptive credit for the displayed rankings. A fair
            choice of starting ranker is not enough to infer a p-value.
    """
    if not queries or type(positions) is not int or positions < 1:
        _raise("estimation.ranking_interleaving.invalid_request")
    seen: set[str] = set()
    a = b = 0
    for query in queries:
        if query.unit_id in seen:
            _raise("estimation.ranking_interleaving.duplicate_unit", unit_id=query.unit_id)
        seen.add(query.unit_id)
        credit = _credit(query, positions)
        a += credit == 1
        b += credit == -1
    credited = a + b
    return RankingCredit(
        a_credits=a,
        b_credits=b,
        neutral=len(queries) - credited,
        mean_credit=(a - b) / len(queries),
        a_fraction_among_credited=a / credited if credited else None,
        credited_fraction_unavailable_reason=None if credited else "no_credited_queries",
    )
