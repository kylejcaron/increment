"""Standardize a randomized absolute mean effect to an independent target sample."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, hypot, isfinite, sqrt
from typing import Literal

from increment.errors import InvalidRequestError, raiser, refusals
from increment.estimation._fixed_horizon import _joint_additive_bounds

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.transport.invalid_design": (
            "Supply a named target snapshot and distinct strata with fixed treatment probabilities."
        ),
        "estimation.transport.invalid_sample": (
            "Supply at least two target units and an error probability strictly between zero and one."
        ),
        "estimation.transport.invalid_unit": (
            "Unit {unit_id!r} needs a nonempty ID and a stratum in the declared partition. "
            "Source units also need a treatment indicator and a finite outcome."
        ),
        "estimation.transport.duplicate_unit": "Unit {unit_id!r} occurs twice in the {sample} sample.",
        "estimation.transport.shared_unit": (
            "Unit {unit_id!r} appears in both samples. Supply an independent target sample."
        ),
        "estimation.transport.no_source_overlap": (
            "Target stratum {stratum!r} has no trial units. Do not extrapolate to this stratum."
        ),
        "estimation.transport.no_assignment_support": (
            "Stratum {stratum!r} did not allow both trial assignments. Use a comparison with both."
        ),
        "estimation.transport.propensity_mismatch": (
            "Unit {unit_id!r} in stratum {stratum!r} has a different treatment probability "
            "from the registered value. Use a partition with constant assignment within each stratum."
        ),
        "estimation.transport.too_few_units": (
            "Target stratum {stratum!r} has {control} controls and {treatment} treated trial units. "
            "Supply at least two of each."
        ),
        "estimation.transport.numeric_range": (
            "A stratum effect or its sampling variance exceeds the supported numeric range."
        ),
    },
)
_raise = raiser(_REFUSALS)


@dataclass(frozen=True, slots=True)
class TransportDesign:
    """Named target and prespecified (stratum, treatment probability) pairs."""

    target_population: str
    target_snapshot: str
    strata: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class SourceUnit:
    """Assigned trial unit with a complete additive outcome and optional logged probability."""

    unit_id: str
    stratum: str
    treated: bool
    outcome: float
    treatment_probability: float | None = None


@dataclass(frozen=True, slots=True)
class TargetUnit:
    """A unit drawn independently from the named target population."""

    unit_id: str
    stratum: str


@dataclass(frozen=True, slots=True)
class TransportStratum:
    """Observed trial and target counts, stratum effect and contribution to the target mean."""

    stratum: str
    control_count: int
    treatment_count: int
    target_count: int
    effect: float | None
    contribution: float | None


@dataclass(frozen=True, slots=True)
class TransportedEffect:
    """Target population effect and two independent sources of sampling uncertainty."""

    design: TransportDesign
    strata: tuple[TransportStratum, ...]
    effect: float
    source_variance: float
    target_variance: float
    standard_error: float
    alpha: float
    lower: float | None
    upper: float | None
    interval_unavailable_reason: (
        Literal["zero_estimated_sampling_variance", "interval_endpoints_unrepresentable"] | None
    )


def _assignments(
    source: Sequence[SourceUnit], probabilities: dict[str, float]
) -> tuple[dict[str, tuple[list[float], list[float]]], set[str]]:
    groups: dict[str, tuple[list[float], list[float]]] = {name: ([], []) for name in probabilities}
    seen: set[str] = set()
    for row in source:
        cell = groups.get(row.stratum)
        if (
            not row.unit_id
            or cell is None
            or type(row.treated) is not bool
            or not isfinite(row.outcome)
        ):
            _raise("estimation.transport.invalid_unit", unit_id=row.unit_id)
        if row.unit_id in seen:
            _raise("estimation.transport.duplicate_unit", unit_id=row.unit_id, sample="trial")
        seen.add(row.unit_id)
        probability = probabilities[row.stratum]
        logged = row.treatment_probability
        if logged is not None and logged != probability:
            _raise(
                "estimation.transport.propensity_mismatch", unit_id=row.unit_id, stratum=row.stratum
            )
        if (row.treated and probability == 0.0) or (not row.treated and probability == 1.0):
            _raise("estimation.transport.no_assignment_support", stratum=row.stratum)
        cell[row.treated].append(row.outcome)
    return groups, seen


def _target_counts(
    target: Sequence[TargetUnit], probabilities: dict[str, float], source_ids: set[str]
) -> Counter[str]:
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for row in target:
        if not row.unit_id or row.stratum not in probabilities:
            _raise("estimation.transport.invalid_unit", unit_id=row.unit_id)
        if row.unit_id in source_ids:
            _raise("estimation.transport.shared_unit", unit_id=row.unit_id)
        if row.unit_id in seen:
            _raise("estimation.transport.duplicate_unit", unit_id=row.unit_id, sample="target")
        seen.add(row.unit_id)
        counts[row.stratum] += 1
    return counts


def _mean_and_error(values: list[float]) -> tuple[Fraction, float]:
    n = len(values)
    mean = sum((Fraction(value) for value in values), Fraction()) / n
    center = float(mean)
    correction = float(mean - Fraction(center))
    # These lists are private to the calculation. Keep residuals instead of copying the rows.
    for i, value in enumerate(values):
        values[i] = fsum((value, -center, -correction))
    scale = max(map(abs, values))
    if scale == 0.0:
        return mean, 0.0
    ss = fsum((residual / scale) ** 2 for residual in values)
    return mean, scale * sqrt(ss / n) / sqrt(n - 1)


def _contrast(control: list[float], treatment: list[float]) -> tuple[Fraction, float]:
    try:
        c, error_c = _mean_and_error(control)
        t, error_t = _mean_and_error(treatment)
    except (OverflowError, ValueError):
        _raise("estimation.transport.numeric_range")
    return t - c, hypot(error_c, error_t)


def _variance(root: float) -> float:
    variance = root * root
    if not isfinite(variance) or (variance == 0.0 and root != 0.0):
        _raise("estimation.transport.numeric_range")
    return variance


def _stratum_estimates(
    groups: dict[str, tuple[list[float], list[float]]],
    probabilities: dict[str, float],
    counts: Counter[str],
    n_target: int,
) -> tuple[tuple[TransportStratum, ...], list[tuple[Fraction, int]], float]:
    rows: list[TransportStratum] = []
    exact_effects: list[tuple[Fraction, int]] = []
    source_errors = []
    for name, (control, treatment) in groups.items():
        n_target_stratum = counts[name]
        nc, nt = len(control), len(treatment)
        estimate = contribution = None
        if n_target_stratum:
            if not nc + nt:
                _raise("estimation.transport.no_source_overlap", stratum=name)
            if not 0.0 < probabilities[name] < 1.0:
                _raise("estimation.transport.no_assignment_support", stratum=name)
            if min(nc, nt) < 2:
                _raise("estimation.transport.too_few_units", stratum=name, control=nc, treatment=nt)
            exact, error = _contrast(control, treatment)
            estimate = float(exact)
            contribution = float(exact * n_target_stratum / n_target)
            exact_effects.append((exact, n_target_stratum))
            source_errors.append(error * (n_target_stratum / n_target))
        rows.append(TransportStratum(name, nc, nt, n_target_stratum, estimate, contribution))
    return tuple(rows), exact_effects, hypot(*source_errors)


def transport_effect(
    source: Sequence[SourceUnit],
    target: Sequence[TargetUnit],
    *,
    design: TransportDesign,
    alpha: float = 0.05,
) -> TransportedEffect:
    """Standardize independent trial arm differences to the target's observed stratum mix.

    Args:
        source: Complete trial outcomes with constant randomization within each stratum.
        target: A separate simple random sample, with the same stratum definitions.
        design: Target identity and assignment law declared before reading outcomes.
        alpha: Two-sided error probability for the approximate normal interval.

    Returns:
        TransportedEffect: The additive target contrast and source and target sampling uncertainty.
    """
    probabilities = dict(design.strata)
    if (
        not design.target_population
        or not design.target_snapshot
        or not probabilities
        or len(probabilities) != len(design.strata)
        or any(not name or not 0.0 <= p <= 1.0 for name, p in probabilities.items())
    ):
        _raise("estimation.transport.invalid_design")
    n = len(target)
    if n < 2 or not 0.0 < alpha < 1.0 or alpha / 2 == 0.0:
        _raise("estimation.transport.invalid_sample")
    groups, source_ids = _assignments(source, probabilities)
    counts = _target_counts(target, probabilities, source_ids)
    try:
        rows, effects, source_error = _stratum_estimates(groups, probabilities, counts, n)
        exact_point = sum((effect * count for effect, count in effects), Fraction()) / n
        estimate = float(exact_point)
        target_error = hypot(
            *(
                float(effect - exact_point) * (sqrt(count / n) / sqrt(n - 1))
                for effect, count in effects
            )
        )
        source_var, target_var = _variance(source_error), _variance(target_error)
        se = hypot(source_error, target_error)
    except OverflowError:
        _raise("estimation.transport.numeric_range")
    lower, upper = _joint_additive_bounds(estimate, se, alpha, "two-sided", None)
    reason: Literal["zero_estimated_sampling_variance", "interval_endpoints_unrepresentable"] | None
    if se == 0.0:
        reason = "zero_estimated_sampling_variance"
    elif lower is None or upper is None or not lower < estimate < upper:
        lower = upper = None
        reason = "interval_endpoints_unrepresentable"
    else:
        reason = None
    return TransportedEffect(
        design,
        rows,
        estimate,
        source_var,
        target_var,
        se,
        alpha,
        lower,
        upper,
        reason,
    )
