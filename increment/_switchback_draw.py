"""Deterministic switchback schedule draws, procedure version 1.

Every draw is a SHA-256 of a length-framed input, so a schedule can be redrawn from
its seed alone. The draw for each assignment law is registered in ``_DRAWS``; a law
without an entry refuses rather than drawing silently.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import count
from typing import cast

import numpy as np

from increment._switchback_refusals import SWITCHBACK_ASSIGNMENT
from increment.errors import refuse
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
)

PROCEDURE = "increment.switchback.schedule.v1"
MAX_ATTEMPTS = 100

_WORD_SCALE = 2**64

Draw = Callable[[SwitchbackAssignment, Sequence[str], int, int, int], np.ndarray]


def draw_frame(seed: int, stage: str, unit: str, cycle: int, attempt: int, counter: int) -> bytes:
    """Frame one draw input: the procedure label, length-prefixed fields, fixed-width counters."""
    return (
        PROCEDURE.encode()
        + b"\x00"
        + _field(str(seed).encode())
        + _field(stage.encode())
        + _field(unit.encode())
        + struct.pack(">QII", cycle, attempt, counter)
    )


def _field(value: bytes) -> bytes:
    return struct.pack(">I", len(value)) + value


def draw_word(seed: int, stage: str, unit: str, cycle: int, attempt: int, counter: int) -> int:
    """The first eight bytes of the framed input's SHA-256 digest, read big-endian."""
    digest = hashlib.sha256(draw_frame(seed, stage, unit, cycle, attempt, counter)).digest()
    return int.from_bytes(digest[:8], "big")


def _uniform_index(words: Iterable[int], n: int) -> int:
    """Map the first word below the last whole multiple of ``n`` to an index in ``[0, n)``."""
    limit = (_WORD_SCALE // n) * n
    return next(word % n for word in words if word < limit)


def _below(word: int, probability: float) -> bool:
    """Exact threshold test: the word's position in [0, 2**64) falls below ``probability``."""
    numerator, denominator = probability.as_integer_ratio()
    return word * denominator < numerator * _WORD_SCALE


def bernoulli_control_first(word: int, probability_ct: float) -> bool:
    """True when a paired cycle is control-then-treated (CT); the coin for a paired order."""
    return _below(word, probability_ct)


def _unrank_combination(index: int, n: int, m: int) -> tuple[int, ...]:
    """The ``index``-th m-subset of ``range(n)`` in lexicographic order, computed in O(n) steps."""
    chosen: list[int] = []
    remaining = m
    element = 0
    while remaining:
        # Subsets whose next element is ``element`` number C(n - element - 1, remaining - 1).
        block = math.comb(n - element - 1, remaining - 1)
        if index < block:
            chosen.append(element)
            remaining -= 1
        else:
            index -= block
        element += 1
    return tuple(chosen)


def _label(unit: str, *, shared: bool) -> str:
    return "" if shared else unit


def _paired_draw(
    assignment: SwitchbackAssignment, units: Sequence[str], cycles: int, seed: int, attempt: int
) -> np.ndarray:
    sequence = cast("IndependentBernoulliOrder | SharedScheduleOrder", assignment.sequence)
    shared = sequence.independence_unit == "shared_block"
    treated = np.zeros((len(units), cycles, 2), dtype=bool)
    for row, unit in enumerate(units):
        for cycle in range(cycles):
            word = draw_word(seed, sequence.scheme, _label(unit, shared=shared), cycle, attempt, 0)
            control_first = bernoulli_control_first(word, sequence.probability_ct)
            treated[row, cycle] = (not control_first, control_first)
    return treated


def refuse_per_arm_schedule_draw(assignment: SwitchbackAssignment) -> None:
    """Refuse a per-arm fixed-count schedule: no schedule draw is registered for it."""
    sequence = assignment.sequence
    if isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, dict):
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message="A per-arm fixed-count schedule has no schedule draw yet.",
            reason="no_schedule_draw",
            scheme=sequence.scheme,
        )


def _fixed_count_draw(
    assignment: SwitchbackAssignment, units: Sequence[str], cycles: int, seed: int, attempt: int
) -> np.ndarray:
    sequence = cast("FixedCountOrder", assignment.sequence)
    shared = sequence.independence_unit == "shared_block"
    periods = assignment.periods_per_cycle
    refuse_per_arm_schedule_draw(assignment)
    treated_periods = sequence.single_count
    orders = math.comb(periods, treated_periods)
    if orders > _WORD_SCALE:
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message=(
                f"A fixed-count schedule with {periods} periods per cycle and {treated_periods} "
                f"treated periods has {orders} possible orders, too many to draw. "
                "Use fewer periods per cycle or a different treated-period count."
            ),
            reason="fixed_count_orders_exceed_draw_space",
            scheme=sequence.scheme,
            periods_per_cycle=periods,
            treated_periods=treated_periods,
        )
    treated = np.zeros((len(units), cycles, periods), dtype=bool)
    for row, unit in enumerate(units):
        label = _label(unit, shared=shared)
        for cycle in range(cycles):
            words = (
                draw_word(seed, sequence.scheme, label, cycle, attempt, counter)
                for counter in count()
            )
            index = _uniform_index(words, orders)
            chosen = _unrank_combination(index, periods, treated_periods)
            treated[row, cycle, list(chosen)] = True
    return treated


def _bernoulli_window_draw(
    assignment: SwitchbackAssignment, units: Sequence[str], cycles: int, seed: int, attempt: int
) -> np.ndarray:
    sequence = cast("BernoulliWindowOrder", assignment.sequence)
    shared = sequence.independence_unit == "shared_block"
    treated = np.zeros((len(units), cycles, 1), dtype=bool)
    for row, unit in enumerate(units):
        for cycle in range(cycles):
            word = draw_word(seed, sequence.scheme, _label(unit, shared=shared), cycle, attempt, 0)
            treated[row, cycle, 0] = _below(word, sequence.probability_treated)
    return treated


_DRAWS: Mapping[str, Draw] = {
    "independent_bernoulli_order": _paired_draw,
    "shared_schedule": _paired_draw,
    "fixed_count": _fixed_count_draw,
    "bernoulli_window": _bernoulli_window_draw,
}


def draw_treated(
    assignment: SwitchbackAssignment,
    units: Iterable[str],
    cycles: int,
    seed: int,
    attempt: int,
) -> np.ndarray:
    """Boolean treated mask shaped ``(units, cycles, periods_per_cycle)``, units in sorted order."""
    scheme = assignment.sequence.scheme
    draw = _DRAWS.get(scheme)
    if draw is None:
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message=f"No schedule draw is defined for the {scheme!r} assignment law.",
            reason="no_schedule_draw",
            scheme=scheme,
        )
    return draw(assignment, sorted(units), cycles, seed, attempt)
