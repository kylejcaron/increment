"""Deterministic switchback schedule draws, procedure version 1.

Every draw is a SHA-256 of a length-framed input, so a schedule can be redrawn from
its seed alone. The draw for each assignment law is registered in ``_DRAWS``; a law
without an entry refuses rather than drawing silently.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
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
MULTI_ARM_PROCEDURE = "increment.switchback.multi_arm_schedule.v1"
WINDOW_MULTI_ARM_PROCEDURE = "increment.switchback.multi_arm_window.v1"
MAX_ATTEMPTS = 100

_WORD_SCALE = 2**64

Draw = Callable[[SwitchbackAssignment, Sequence[str], int, int, int], np.ndarray]


def draw_frame(
    seed: int,
    stage: str,
    unit: str,
    cycle: int,
    attempt: int,
    counter: int,
    procedure: str = PROCEDURE,
) -> bytes:
    """Frame one draw input: the procedure label, length-prefixed fields, fixed-width counters."""
    return (
        procedure.encode()
        + b"\x00"
        + _field(str(seed).encode())
        + _field(stage.encode())
        + _field(unit.encode())
        + struct.pack(">QII", cycle, attempt, counter)
    )


def _field(value: bytes) -> bytes:
    return struct.pack(">I", len(value)) + value


def draw_word(
    seed: int,
    stage: str,
    unit: str,
    cycle: int,
    attempt: int,
    counter: int,
    procedure: str = PROCEDURE,
) -> int:
    """The first eight bytes of the framed input's SHA-256 digest, read big-endian."""
    digest = hashlib.sha256(
        draw_frame(seed, stage, unit, cycle, attempt, counter, procedure)
    ).digest()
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


def _fixed_count_draw(
    assignment: SwitchbackAssignment, units: Sequence[str], cycles: int, seed: int, attempt: int
) -> np.ndarray:
    sequence = cast("FixedCountOrder", assignment.sequence)
    shared = sequence.independence_unit == "shared_block"
    periods = assignment.periods_per_cycle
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


def _arrangement_count(counts: Iterable[int]) -> int:
    """The number of distinct arrangements of labels with these counts, a multinomial."""
    total = 0
    ways = 1
    for n in counts:
        total += n
        ways *= math.comb(total, n)
    return ways


def _arrangement(
    index: int, counts: Mapping[str, int], control: str, *, positions: int
) -> tuple[str, ...]:
    """The ``index``-th arrangement of arm labels over ``positions`` slots.

    Treatment arms, in sorted key order, each take their count of the slots still free;
    the first arm is the most significant mixed-radix digit. The control takes what is left.
    """
    labels = [control] * positions
    free = list(range(positions))
    treatment = sorted(arm for arm in counts if arm != control)
    for position, arm in enumerate(treatment):
        later = [counts[other] for other in treatment[position + 1 :]] + [counts[control]]
        ways_after = _arrangement_count(later)
        chosen = _unrank_combination(index // ways_after, len(free), counts[arm])
        index %= ways_after
        taken = {free[slot] for slot in chosen}
        for slot in taken:
            labels[slot] = arm
        free = [slot for slot in free if slot not in taken]
    return tuple(labels)


def draw_arm_labels(
    rng_words: Iterable[int], counts: Mapping[str, int], control: str, *, positions: int
) -> tuple[str, ...]:
    """One cycle's arm labels, uniform over every arrangement of ``counts`` across ``positions``.

    ``rng_words`` is the word stream a fixed-count cycle draws from; the first word below the
    draw-space limit picks the arrangement. ``control`` must be a key of ``counts``, and
    ``positions`` must equal the total of ``counts``.
    """
    if control not in counts:
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message=f"The control arm {control!r} is not one of the arms.",
            reason="control_not_an_arm",
            control=control,
            arms=tuple(sorted(counts)),
        )
    arm_total = sum(counts.values())
    if positions != arm_total:
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message=f"The cycle has {positions} periods but the arms total {arm_total}.",
            reason="positions_differ_from_arm_total",
            positions=positions,
            arm_total=arm_total,
        )
    arrangements = _arrangement_count(counts.values())
    if arrangements > _WORD_SCALE:
        refuse(
            SWITCHBACK_ASSIGNMENT,
            message=(
                f"The arm counts have {arrangements} arrangements, too many to draw. "
                "Use fewer periods per cycle or fewer arms."
            ),
            reason="fixed_count_orders_exceed_draw_space",
            arm_counts=tuple(sorted(counts.items())),
            arrangements=arrangements,
        )
    index = _uniform_index(rng_words, arrangements)
    return _arrangement(index, counts, control, positions=positions)


def _bernoulli_window_draw(
    assignment: SwitchbackAssignment, units: Sequence[str], cycles: int, seed: int, attempt: int
) -> np.ndarray:
    sequence = cast("BernoulliWindowOrder", assignment.sequence)
    probability = sequence.two_arm_probability()
    shared = sequence.independence_unit == "shared_block"
    treated = np.zeros((len(units), cycles, 1), dtype=bool)
    for row, unit in enumerate(units):
        for cycle in range(cycles):
            word = draw_word(seed, sequence.scheme, _label(unit, shared=shared), cycle, attempt, 0)
            treated[row, cycle, 0] = _below(word, probability)
    return treated


def _per_arm_window_law(assignment: SwitchbackAssignment) -> bool:
    sequence = assignment.sequence
    return isinstance(sequence, BernoulliWindowOrder) and isinstance(
        sequence.probability_treated, dict
    )


def draw_procedure(assignment: SwitchbackAssignment, arms: Sequence[str]) -> str:
    """Procedure label written with each draw; a per-arm window law names its own."""
    if _per_arm_window_law(assignment):
        return WINDOW_MULTI_ARM_PROCEDURE
    return PROCEDURE if len(arms) == 1 else MULTI_ARM_PROCEDURE


def _window_thresholds(
    probability_treated: Mapping[str, float],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Arms in name order and the cumulative word thresholds that split one window.

    Arm ``k`` takes words in ``[T[k-1], T[k])`` with ``T[-1] = 0``; the control takes the rest.
    Thresholds are exact floors of the cumulative probabilities, so no float rounding enters.
    """
    arms = tuple(sorted(probability_treated))
    cumulative = Fraction(0)
    thresholds: list[int] = []
    for arm in arms:
        cumulative += Fraction(probability_treated[arm])
        thresholds.append(math.floor(cumulative * _WORD_SCALE))
    return arms, tuple(thresholds)


def _window_multi_arm_draw(
    assignment: SwitchbackAssignment, units: Sequence[str], cycles: int, seed: int, attempt: int
) -> dict[str, np.ndarray]:
    sequence = cast("BernoulliWindowOrder", assignment.sequence)
    arms, thresholds = _window_thresholds(cast("dict[str, float]", sequence.probability_treated))
    shared = sequence.independence_unit == "shared_block"
    treated = {arm: np.zeros((len(units), cycles, 1), dtype=bool) for arm in arms}
    for row, unit in enumerate(units):
        label = _label(unit, shared=shared)
        for cycle in range(cycles):
            word = draw_word(
                seed, sequence.scheme, label, cycle, attempt, 0, WINDOW_MULTI_ARM_PROCEDURE
            )
            index = bisect.bisect_right(thresholds, word)
            if index < len(arms):
                treated[arms[index]][row, cycle, 0] = True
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


def _per_arm_fixed_count_draw(
    assignment: SwitchbackAssignment,
    units: Sequence[str],
    cycles: int,
    seed: int,
    attempt: int,
    *,
    control: str,
    treatments: Sequence[str],
) -> dict[str, np.ndarray]:
    sequence = cast("FixedCountOrder", assignment.sequence)
    per_arm = cast("dict[str, int]", sequence.treated_periods)
    shared = sequence.independence_unit == "shared_block"
    periods = assignment.periods_per_cycle
    counts = {arm: per_arm[arm] for arm in sorted(treatments)}
    counts[control] = periods - sum(counts.values())
    treated = {arm: np.zeros((len(units), cycles, periods), dtype=bool) for arm in treatments}
    procedure = draw_procedure(assignment, treatments)
    for row, unit in enumerate(units):
        label = _label(unit, shared=shared)
        for cycle in range(cycles):
            words = (
                draw_word(seed, sequence.scheme, label, cycle, attempt, counter, procedure)
                for counter in count()
            )
            arms = draw_arm_labels(words, counts, control, positions=periods)
            for position, arm in enumerate(arms):
                if arm != control:
                    treated[arm][row, cycle, position] = True
    return treated


def draw_treated_by_arm(
    assignment: SwitchbackAssignment,
    units: Iterable[str],
    cycles: int,
    seed: int,
    attempt: int,
    *,
    control: str,
    treatments: Sequence[str],
) -> dict[str, np.ndarray]:
    """Boolean treated mask per treatment arm, shaped ``(units, cycles, periods_per_cycle)``."""
    sequence = assignment.sequence
    if isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, dict):
        return _per_arm_fixed_count_draw(
            assignment, sorted(units), cycles, seed, attempt, control=control, treatments=treatments
        )
    if _per_arm_window_law(assignment):
        return _window_multi_arm_draw(assignment, sorted(units), cycles, seed, attempt)
    (treatment,) = treatments
    return {treatment: draw_treated(assignment, units, cycles, seed, attempt)}
