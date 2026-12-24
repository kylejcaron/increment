"""Prospective schedule-only refusal probabilities for switchback orders."""

from __future__ import annotations

import math
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, DecimalException, localcontext
from itertools import accumulate
from typing import NoReturn

from scipy.stats import binom

from increment._unit_cycle import unit_cycle_admission_rule
from increment.errors import InvalidRequestError
from increment.power._switchback_guards import _invalid, planned_treated_count
from increment.power._validation import _as_count
from increment.power.switchback import _check_n, _window_law_refusal
from increment.power.switchback_windows import window_schedule_refusal_probability
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    SwitchbackAssignment,
)


def _fixed_count_probability(k: int, m: int, draws: int) -> float:
    precision = math.ceil(k * math.log10(3)) + 30
    exponent_limit = max(999999, k * draws + precision)
    if exponent_limit > min(MAX_EMAX, -MIN_EMIN):
        _invalid("n", "The draw count exceeds the decimal exponent range.", value=draws)
    with localcontext(Context(prec=precision, Emin=-exponent_limit, Emax=exponent_limit)):
        denominator = Decimal(math.comb(k, m))
        probability = Decimal(0)
        for a in range(k - m + 1):
            choose_control = math.comb(k, a)
            for b in range(m + 1):
                if a == b == 0:
                    continue
                mass = (Decimal(math.comb(k - a - b, m - b)) / denominator) ** draws
                term = choose_control * math.comb(k - a, b) * mass
                probability += term if (a + b) % 2 else -term
        result = float(probability)
        if not math.isfinite(result) or not 0 <= result <= 1:
            _invalid("n", "The schedule refusal probability could not be resolved.", value=draws)
        return result


def _factorials(n: int) -> list[int]:
    fact = [1] * (n + 1)
    for i in range(1, n + 1):
        fact[i] = fact[i - 1] * i
    return fact


def _checked(probability: Decimal, draws: int) -> float:
    result = float(probability)
    if not math.isfinite(result) or not 0 <= result <= 1:
        _invalid("n", "The schedule refusal probability could not be resolved.", value=draws)
    return result


def _pair_refusal(k: int, mj: int, mc: int, draws: int) -> float:
    """Refusal chance for the control (mc periods) against one arm (mj periods).

    Expand over positions: x positions forbid both labels (weight 2), y forbid only
    the arm, z forbid only the control, and w = k - x - y - z are unrestricted.
    Refusal = -sum of (-1)^(y+z) * multinomial * 2^x * (ways/T)^D over (x, y, z) != 0.
    The absolute weights total (1+1+1+2)^k, so precision = ceil(k log10 5) + 30.
    """
    precision = math.ceil(k * math.log10(5)) + 30
    exponent_limit = max(999999, k * draws + precision)
    if exponent_limit > min(MAX_EMAX, -MIN_EMIN):
        _invalid("n", "The draw count exceeds the decimal exponent range.", value=draws)
    with localcontext(Context(prec=precision, Emin=-exponent_limit, Emax=exponent_limit)):
        arrangements = Decimal(math.comb(k, mj) * math.comb(k - mj, mc))
        inverse = 1 / arrangements
        fact = _factorials(k)
        probability = Decimal(0)
        for x in range(k + 1):
            for y in range(k - x + 1):
                for z in range(k - x - y + 1):
                    if x == y == z == 0:
                        continue
                    w = k - x - y - z
                    lo = max(0, mj - w)
                    hi = min(z, mj)
                    ways = sum(
                        math.comb(z, i) * math.comb(w, mj - i) * math.comb(y + w - (mj - i), mc)
                        for i in range(lo, hi + 1)
                    )
                    if not ways:
                        continue
                    multinomial = fact[k] // (fact[x] * fact[y] * fact[z] * fact[w])
                    term = Decimal(multinomial << x) * (Decimal(ways) * inverse) ** draws
                    probability += term if (y + z) % 2 else -term
    return _checked(probability, draws)


def _bounded_splits(total: int, caps: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Every way to write total as parts c_i with 0 <= c_i <= caps[i]."""
    if not caps:
        return [()] if total == 0 else []
    return [
        (part, *tail)
        for part in range(min(total, caps[0]) + 1)
        for tail in _bounded_splits(total - part, caps[1:])
    ]


def _extend_states(
    states: dict[tuple[int, ...], int],
    forbidden: int,
    positions: int,
    labels: int,
    fact: list[int],
) -> dict[tuple[int, ...], int]:
    """Label `positions` new positions with labels outside `forbidden`, tracking the remaining counts."""
    allowed = [label for label in range(labels) if not (forbidden >> label) & 1]
    extended: dict[tuple[int, ...], int] = {}
    for remaining, ways in states.items():
        for split in _bounded_splits(positions, tuple(remaining[label] for label in allowed)):
            used = list(remaining)
            weight = ways * fact[positions]
            for label, part in zip(allowed, split, strict=True):
                used[label] -= part
                weight //= fact[part]
            key = tuple(used)
            extended[key] = extended.get(key, 0) + weight
    return extended


def _design_refusal(counts: tuple[int, ...], draws: int) -> float:
    """Refusal chance that some position lacks a label in every draw.

    Expand over the forbidden (position, label) cells: each position takes a forbidden
    label set F, weight (-1)^|F|; the full label set has zero arrangements. A composition
    with k_F positions per type has multinomial K!/prod k_F! and N(k) single-draw
    arrangements, so refusal = -sum over compositions (not all positions unrestricted)
    of sign * multinomial * (N/T)^D with T = K!/prod n_l!. The absolute weights total
    (2^L - 1)^K, so precision = ceil(K log10(2^L - 1)) + 30.
    """
    counts = tuple(sorted(counts, reverse=True))  # symmetric in labels; largest first is cheapest
    labels = len(counts)
    k = sum(counts)
    precision = math.ceil(k * math.log10(2**labels - 1)) + 30
    exponent_limit = max(999999, k * draws + precision)
    if exponent_limit > min(MAX_EMAX, -MIN_EMIN):
        _invalid("n", "The draw count exceeds the decimal exponent range.", value=draws)
    fact = _factorials(k)
    arrangements = fact[k]
    for count in counts:
        arrangements //= fact[count]
    zero = (0,) * labels
    probability = Decimal(0)

    def visit(
        index: int,
        left: int,
        states: dict[tuple[int, ...], int],
        sign: int,
        denominator: int,
        empty: int,
    ) -> None:
        nonlocal probability
        if not states:
            return
        if index == 2**labels - 1:
            if left == 0 and empty != k:
                ways = states.get(zero, 0)
                if ways:
                    multinomial = fact[k] // denominator
                    term = (
                        Decimal(sign * multinomial)
                        * (Decimal(ways) / Decimal(arrangements)) ** draws
                    )
                    probability -= term
            return
        size = index.bit_count()
        for count in range(left + 1):
            extended = states if count == 0 else _extend_states(states, index, count, labels, fact)
            flip = -1 if (count * size) % 2 else 1
            visit(
                index + 1,
                left - count,
                extended,
                sign * flip,
                denominator * fact[count],
                empty + count if index == 0 else empty,
            )

    with localcontext(Context(prec=precision, Emin=-exponent_limit, Emax=exponent_limit)):
        visit(0, k, {tuple(counts): 1}, 1, 1, 0)
    return _checked(probability, draws)


# Work caps, counted before any exact computation runs (see _pair_work and _design_work).
_PAIR_WORK_LIMIT = 100_000_000
_DESIGN_WORK_LIMIT = 8_000_000
_DESIGN_MAX_LABELS = 5


def _pair_work(k: int, mj: int, draws: int) -> int:
    """Upper bound pair work, including precision-sized Decimal powers.

    Every (x, y, z) triple is charged for loop overhead and for a Decimal power,
    even when its ways sum is zero. The inner summation is also charged. Decimal
    cost scales with precision and the exponent's bit length.
    """
    digits = math.ceil(k * math.log10(5)) + 30
    bits = max(1, draws.bit_length())
    triples = (k + 1) * (k + 2) * (k + 3) // 6 - 1
    inner_terms = 0
    for z in range(k + 1):
        for w in range(k - z + 1):
            if z == 0 and w == k:
                continue
            lo = max(0, mj - w)
            hi = min(z, mj)
            inner_terms += (k - z - w + 1) * max(0, hi - lo + 1)
    return triples * (1 + digits * bits) + inner_terms * digits


def _coefficients(caps: list[int]) -> list[int]:
    """Coefficients of prod_l (1 + x + ... + x^caps[l]): tuples 0 <= c_l <= caps[l] per total."""
    coefficients = [1]
    for cap in caps:
        prefix = [0, *accumulate(coefficients)]
        last = len(coefficients) - 1
        coefficients = [
            prefix[min(s, last) + 1] - prefix[max(0, s - cap)] for s in range(last + cap + 1)
        ]
    return coefficients


def _design_work(counts: tuple[int, ...]) -> int:
    """Upper bound on _design_refusal's operations: visits plus state-by-split extension terms.

    Designs with more than five labels are refused before coefficient or mask work; the
    exact design evaluator supports up to five labels.
    """
    if len(counts) > _DESIGN_MAX_LABELS:
        return _DESIGN_WORK_LIMIT + 1
    counts = tuple(sorted(counts, reverse=True))
    labels = len(counts)
    k = sum(counts)
    subsets = 2**labels - 1
    states = _coefficients(list(counts))
    work = math.comb(k + subsets + 1, k + 1)
    for mask in range(subsets):
        allowed = [counts[label] for label in range(labels) if not (mask >> label) & 1]
        splits = list(accumulate(_coefficients(allowed)))
        for placed in range(k + 1):
            left = k - placed
            visits = math.comb(placed + mask - 1, mask - 1) if mask else int(placed == 0)
            split_terms = splits[min(left, len(splits) - 1)] - 1
            work += visits * states[left] * split_terms
    return work


def _design_too_costly(
    k: int, control: int, treated: dict[str, int], draws: int, work: int
) -> NoReturn:
    """Refuse a design above the work cap with bounds from pairs and the union bound.

    The lower bound is the largest exact pair refusal among arms whose pair work fits a budget
    of _PAIR_WORK_LIMIT shared across arms. The design event contains each pair event, and the
    union bound over positions and labels contains the design event.
    """
    lower = 0.0
    budget = _PAIR_WORK_LIMIT
    for count in treated.values():
        pair_work = _pair_work(k, count, draws)
        if pair_work <= budget:
            budget -= pair_work
            lower = max(lower, _pair_refusal(k, count, control, draws))
    labels = (control, *treated.values())
    upper = min(1.0, k * sum(math.exp(draws * math.log1p(-n / k)) for n in labels))
    _invalid(
        "n",
        "The design refusal estimate exceeds its work limit; lower and upper bound it.",
        value=draws,
        route="Use fewer positions or labels, or name one treated arm with arm= for its pairs.",
        reason="design_refusal_too_costly",
        positions=k,
        counts=labels,
        draws=draws,
        work=work,
        work_limit=_DESIGN_WORK_LIMIT,
        lower=lower,
        upper=upper,
    )


def _per_arm_refusal(k: int, treated: dict[str, int], arm: str | None, draws: int) -> float:
    counts: dict[str, int] = {}
    for name, value in treated.items():
        count = _as_count(value)
        if count is None or count < 1:
            _invalid(
                "baseline",
                "Provide 3 to 512 positions, a positive count per treated arm, and a control period.",
                field="treated_periods",
                value=treated,
            )
        counts[name] = count
    control = k - sum(counts.values())
    if not 3 <= k <= 512 or control < 1:
        _invalid(
            "baseline",
            "Provide 3 to 512 positions, a positive count per treated arm, and a control period.",
            field="treated_periods",
            value=treated,
        )
    try:
        if arm is None:
            labels = (control, *counts.values())
            work = _design_work(labels)
            if work > _DESIGN_WORK_LIMIT:
                _design_too_costly(k, control, counts, draws, work)
            return _design_refusal(labels, draws)
        if arm not in counts:
            _invalid(
                "baseline", "Name a treated arm of the per-arm schedule.", field="arm", value=arm
            )
        work = _pair_work(k, counts[arm], draws)
        if work > _PAIR_WORK_LIMIT:
            _invalid(
                "n",
                "The pairwise refusal estimate exceeds its work limit.",
                value=draws,
                route="Use fewer positions or fewer treated periods for this arm.",
                reason="pair_refusal_too_costly",
                positions=k,
                counts=(control, counts[arm]),
                draws=draws,
                work=work,
                work_limit=_PAIR_WORK_LIMIT,
            )
        return _pair_refusal(k, counts[arm], control, draws)
    except (DecimalException, OverflowError):
        _invalid("n", "The draw count cannot be represented by this calculation.", value=draws)


def _unnamed_arms(arm: str) -> NoReturn:
    _invalid("baseline", "Name an arm only for a per-arm schedule.", field="arm", value=arm)


def _fixed_count_refusal(
    k: int, treated: int | dict[str, int], arm: str | None, draws: int
) -> float:
    if isinstance(treated, dict) and len(treated) == 1 and arm in (None, *treated):
        # One treatment arm is a two-arm design: the exact scalar path, with no work cap.
        (value,) = treated.values()
        count = _as_count(value)
        if count is not None:
            treated, arm = count, None
    if isinstance(treated, dict):
        return _per_arm_refusal(k, treated, arm, draws)
    if arm is not None:
        _unnamed_arms(arm)
    m = planned_treated_count(treated)
    if not 3 <= k <= 512 or not 0 < m < k:
        _invalid(
            "baseline",
            "Provide 3 to 512 positions and an interior treated count.",
            field="periods_per_cycle/treated_periods",
            value=(k, m),
        )
    try:
        return _fixed_count_probability(k, m, draws)
    except (DecimalException, OverflowError):
        _invalid("n", "The draw count cannot be represented by this calculation.", value=draws)


def switchback_schedule_refusal_probability(
    assignment: SwitchbackAssignment,
    n: int,
    *,
    cycles_per_unit: int = 1,
    arm: str | None = None,
) -> float:
    """Schedule-only refusal for n units or blocks; N=n*cycles_per_unit at unit grain.

    Per-window coin-flip orders need n >= 1 units with cycles_per_unit >= 4 windows each,
    or n >= 4 windows for a shared schedule.

    Two labels: sum (-1)^(a+b+1) C(K,a)C(K-a,b)[C(K-a-b,m-b)/C(K,m)]^N for 3<=K<=512,
    with precision ceil(K log10(3))+30. Several labels: arm="B" gives the (control, B)
    pair; arm=None gives the design-level probability that some pair refuses.
    Work above _PAIR_WORK_LIMIT or _DESIGN_WORK_LIMIT is refused before computing; a design
    refusal then carries lower and upper bounds on its probability in the error context.
    A per-arm mapping with one treated arm is the two-arm design: it is exact and uncapped.
    """
    if not isinstance(assignment, SwitchbackAssignment):
        _invalid("baseline", "Provide a switchback assignment with its window.", field="assignment")
    if isinstance(assignment.sequence, BernoulliWindowOrder):
        if arm is not None and not isinstance(assignment.sequence.probability_treated, dict):
            _unnamed_arms(arm)
        return window_schedule_refusal_probability(assignment.sequence, n, cycles_per_unit, arm)
    n = _check_n(n)
    cycles = _as_count(cycles_per_unit)
    shared = assignment.sequence.independence_unit == "shared_block"
    if cycles is None or not 1 <= cycles <= 2**53 or (shared and cycles != 1):
        _invalid(
            "n",
            "Provide a positive integer cycle count, equal to one for a shared schedule.",
            field="cycles_per_unit",
            value=cycles_per_unit,
        )
    draws = _check_n(n * cycles)
    sequence = assignment.sequence
    if isinstance(sequence, FixedCountOrder):
        return _fixed_count_refusal(
            assignment.periods_per_cycle, sequence.treated_periods, arm, draws
        )
    if isinstance(sequence, BernoulliWindowOrder):
        _window_law_refusal()
    if arm is not None:
        _unnamed_arms(arm)
    try:
        rule = unit_cycle_admission_rule(draws, sequence.probability_ct)
        minimum = max(rule.minimum_ct, 1) if shared else rule.minimum_ct
        maximum = min(rule.maximum_ct, draws - 1) if shared else rule.maximum_ct
        probability = float(
            binom.cdf(minimum - 1, draws, sequence.probability_ct)
            + binom.sf(maximum, draws, sequence.probability_ct)
        )
    except (InvalidRequestError, OverflowError, ValueError, TypeError):
        _invalid("n", "The draw count cannot be represented by this calculation.", value=draws)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        _invalid("n", "The schedule refusal probability could not be resolved.", value=draws)
    return probability


__all__ = ["switchback_schedule_refusal_probability"]
