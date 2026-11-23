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
    interval_unavailable_reason: Literal["zero_estimated_sampling_variance"] | None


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
    center = values[0]
    shift = fsum((value - center) / n for value in values)
    mean = Fraction(center) + Fraction(shift)
    scale = max(abs((value - center) - shift) for value in values)
    if scale == 0.0:
        return mean, 0.0
    ss = fsum((((value - center) - shift) / scale) ** 2 for value in values)
    return mean, scale * sqrt(ss / n) / sqrt(n - 1)


def _contrast(control: list[float], treatment: list[float], weight: float) -> tuple[float, float]:
    try:
        c, error_c = _mean_and_error(control)
        t, error_t = _mean_and_error(treatment)
        effect = float(t - c)
    except (OverflowError, ValueError):
        _raise("estimation.transport.numeric_range")
    return effect, hypot(weight * error_c, weight * error_t)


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
) -> tuple[tuple[TransportStratum, ...], float]:
    rows: list[TransportStratum] = []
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
            weight = n_target_stratum / n_target
            estimate, error = _contrast(control, treatment, weight)
            contribution = weight * estimate
            source_errors.append(error)
        rows.append(TransportStratum(name, nc, nt, n_target_stratum, estimate, contribution))
    return tuple(rows), hypot(*source_errors)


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
        rows, source_error = _stratum_estimates(groups, probabilities, counts, n)
        estimate = fsum(r.contribution for r in rows if r.contribution is not None)
        target_error = hypot(
            *(
                (r.effect - estimate) * (sqrt(r.target_count / n) / sqrt(n - 1))
                for r in rows
                if r.effect is not None
            )
        )
        source_var, target_var = _variance(source_error), _variance(target_error)
        se = hypot(source_error, target_error)
    except OverflowError:
        _raise("estimation.transport.numeric_range")
    lower, upper = _joint_additive_bounds(estimate, se, alpha, "two-sided", None)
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
        "zero_estimated_sampling_variance" if se == 0.0 else None,
    )
