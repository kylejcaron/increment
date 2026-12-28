"""Assignment-integrity classification over already-consumed source counts.

No source reads or metric sample-size substitution belong in this producer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from increment._labels import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL
from increment.errors import CapabilityError, RefusalSpec
from increment.estimation.diagnostics import sample_ratio_mismatch
from increment.semantics.design import Encouragement, Observational, Randomized

if TYPE_CHECKING:
    from increment.estimation.contrast import SingleContrastEvidenceStats
    from increment.estimation.readout_types import IntegrityResult
    from increment.semantics.assignment import BernoulliWindowOrder
    from increment.switchback import SwitchbackAssignmentDiagnostic

ALLOCATION_SCHEME_MISSING_REFUSAL = RefusalSpec(
    "integrity.allocation_scheme_missing",
    CapabilityError,
    template=(
        "SRM requires a declared target allocation for population "
        "{population!r}. Declare Randomized(control_group=..., "
        "allocation={{...}}, allocation_scheme=...) and retry."
    ),
    keys=frozenset({"population"}),
)
ALLOCATION_MISSING_OR_NONCONSTANT_REFUSAL = RefusalSpec(
    "integrity.allocation_missing_or_nonconstant",
    CapabilityError,
    template=(
        "SRM requires a declared target allocation for population "
        "{population!r}. Declare Randomized(control_group=..., "
        "allocation={{...}}, allocation_scheme=...) and retry."
    ),
    keys=frozenset({"population"}),
)


def fixed_count_integrity(
    *,
    periods: int,
    treated: int | Mapping[str, int],
    grain: Literal["unit_cycle", "shared_block"],
    draws: int,
) -> IntegrityResult:
    """Fixed arm counts cannot diagnose bias in how the positions were selected."""
    from increment.estimation.readout_types import IntegrityResult

    if isinstance(treated, int):
        treated_periods: int | dict[str, int] = treated
        treatment_probability: float | dict[str, float] = treated / periods
    else:
        treated_periods = dict(treated)
        treatment_probability = {arm: count / periods for arm, count in treated.items()}

    return IntegrityResult(
        status="not_applicable",
        analysis_population="assigned",
        construction="none",
        alpha=None,
        observed=None,
        expected=None,
        code=None,
        randomization_grain=grain,
        context={
            "randomization_law": "fixed_count",
            "treated_periods": treated_periods,
            "treatment_probability": treatment_probability,
            "periods_per_cycle": periods,
            "order_draws": draws,
        },
    )


def _window_probabilities(probability_treated: float) -> dict[str, float]:
    """Each window is an independent draw, so the law is the declared arm probabilities."""
    return {"control": 1.0 - probability_treated, "treatment": probability_treated}


def _switchback_gate(
    *,
    scheme: str,
    grain: str,
    population: Literal["assigned", "triggered"],
    constant_allocation: bool,
    expected: Mapping[str, float] | None,
) -> IntegrityResult | None:
    """The not-checked result when a switchback law's allocation or population rules out a check."""
    from increment.estimation.readout_types import IntegrityResult

    context = {"randomization_law": scheme}
    if not constant_allocation:
        return IntegrityResult(
            analysis_population=population,
            construction="none",
            alpha=None,
            observed=None,
            expected=expected,
            randomization_grain=grain,
            status="not_checked_missing_declaration",
            code="integrity.allocation_missing_or_nonconstant",
            context=context,
        )
    if population == "triggered":
        return IntegrityResult(
            analysis_population=population,
            construction="none",
            alpha=None,
            observed=None,
            expected=expected,
            randomization_grain=grain,
            status="not_checked_missing_counts",
            code="integrity.triggered_population_not_checked",
            context=context,
        )
    return None


def _switchback_law_integrity(
    *,
    scheme: str,
    grain: str,
    probabilities: Mapping[str, float],
    observed: Mapping[str, int] | None,
    population: Literal["assigned", "triggered"],
    counts_available: bool,
    constant_allocation: bool,
    context: Mapping[str, object] | None = None,
) -> IntegrityResult:
    """Check observed switchback arm counts against the declared law.

    Every switchback law goes through this one path, so the gates and the
    always-valid SRM test cannot drift apart between laws.
    """
    from increment.estimation.readout_types import IntegrityResult

    gated = _switchback_gate(
        scheme=scheme,
        grain=grain,
        population=population,
        constant_allocation=constant_allocation,
        expected=probabilities,
    )
    if gated is not None:
        return gated
    law_context = {"randomization_law": scheme}
    if not counts_available or observed is None:
        return IntegrityResult(
            analysis_population=population,
            construction="none",
            alpha=None,
            observed=observed,
            expected=probabilities,
            randomization_grain=grain,
            status="not_checked_missing_counts",
            code="integrity.counts_missing",
            context=law_context,
        )
    result = sample_ratio_mismatch(
        observed,
        expected=probabilities,
        inference="always_valid",
        alpha=0.001,
        grain="unit",
    )
    return IntegrityResult(
        status="failed" if result.is_srm else "not_rejected",
        analysis_population=population,
        construction="always_valid",
        alpha=result.alpha,
        observed=result.observed,
        expected=result.expected,
        randomization_grain=grain,
        code=None,
        context={
            **law_context,
            **(context or {}),
            "log_e_value": result.log_e_value,
            "unassigned_units": result.unassigned_units,
            "mixed_assignment_units": result.mixed_assignment_units,
        },
    )


def _window_law_integrity(
    sequence: BernoulliWindowOrder,
    counts: Mapping[str, int] | None,
    *,
    population: Literal["assigned", "triggered"],
    cumulative: bool,
    constant_allocation: bool,
) -> IntegrityResult:
    """Check the per-window law's assigned window counts against its declared probability."""
    return _switchback_law_integrity(
        scheme=sequence.scheme,
        grain=sequence.independence_unit,
        probabilities=_window_probabilities(sequence.two_arm_probability()),
        observed=counts,
        population=population,
        counts_available=cumulative and counts is not None,
        constant_allocation=constant_allocation,
    )


def window_law_integrity(
    stats: SingleContrastEvidenceStats | SwitchbackAssignmentDiagnostic,
) -> IntegrityResult:
    """Check a per-window law's assigned window counts over the whole schedule.

    Units the estimate leaves out still count: each window is an independent draw. Accepts the
    readout's contrast stats or a switchback source's assignment diagnostic; both carry the counts.
    """
    assert stats.treatment_probability is not None
    treated, control = stats.assigned_treated_windows, stats.assigned_control_windows
    counts = (
        None if treated is None or control is None else {"control": control, "treatment": treated}
    )
    return _switchback_law_integrity(
        scheme=stats.randomization_law,
        grain=stats.independence_grain,
        probabilities=_window_probabilities(stats.treatment_probability),
        observed=counts,
        population="assigned",
        counts_available=counts is not None,
        constant_allocation=True,
    )


def assignment_integrity(
    design: object,
    counts: Mapping[str, int] | None,
    *,
    population: Literal["assigned", "triggered"] = "assigned",
    randomization_grain: Literal["unit", "cluster"] | None = None,
    cumulative: bool = True,
    constant_allocation: bool = True,
    order_draws: tuple[tuple[str, str], ...] = (),
) -> IntegrityResult:
    """Classify a declared assignment law using only its matching randomization grain."""
    from increment.estimation.readout_types import IntegrityResult

    allocation = getattr(design, "allocation", None)
    scheme = getattr(design, "allocation_scheme", None)
    common: dict[str, Any] = {
        "analysis_population": population,
        "construction": "none",
        "alpha": None,
        "observed": counts,
        "expected": allocation,
        "randomization_grain": randomization_grain,
        "context": {},
    }
    from increment.semantics.assignment import (
        BernoulliWindowOrder,
        FixedCountOrder,
        SwitchbackAssignment,
    )

    if isinstance(design, SwitchbackAssignment):
        sequence = design.sequence
        if isinstance(sequence, FixedCountOrder):
            gated = _switchback_gate(
                scheme=sequence.scheme,
                grain=sequence.independence_unit,
                population=population,
                constant_allocation=constant_allocation,
                expected=None,
            )
            if gated is not None:
                return gated
            return fixed_count_integrity(
                periods=design.periods_per_cycle,
                treated=sequence.single_count,
                grain=sequence.independence_unit,
                draws=len(order_draws),
            )
        if isinstance(sequence, BernoulliWindowOrder):
            return _window_law_integrity(
                sequence,
                counts,
                population=population,
                cumulative=cumulative,
                constant_allocation=constant_allocation,
            )
        probabilities = {"ct": sequence.probability_ct, "tc": 1.0 - sequence.probability_ct}
        observed = {name: sum(order == name for _, order in order_draws) for name in probabilities}
        return _switchback_law_integrity(
            scheme=sequence.scheme,
            grain=sequence.independence_unit,
            probabilities=probabilities,
            observed=observed,
            population=population,
            counts_available=cumulative and bool(order_draws),
            constant_allocation=constant_allocation,
            context={"order_draws": len(order_draws)},
        )
    if isinstance(design, Observational):
        return IntegrityResult(**common, status="not_applicable", code=None)
    if not isinstance(design, (Randomized, Encouragement)):
        return IntegrityResult(
            **common,
            status="unsupported_assignment",
            code="integrity.switchback_assignment_law",
        )
    if population == "triggered":
        common["observed"] = None
        common["context"] = {
            "allocation_scheme": scheme,
            "reason": "post_assignment_selection",
        }
        return IntegrityResult(
            **common,
            status="not_checked_missing_counts",
            code="integrity.triggered_population_not_checked",
        )
    if scheme is None:
        common["context"] = {"allocation_scheme": None}
        return IntegrityResult(
            **common,
            status="not_checked_missing_declaration",
            code="integrity.allocation_scheme_missing",
        )
    if scheme != "independent":
        common["context"] = {"allocation_scheme": scheme}
        return IntegrityResult(
            **common,
            status="unsupported_assignment",
            code="integrity.allocation_scheme_unsupported",
        )
    if allocation is None or not constant_allocation:
        return IntegrityResult(
            **common,
            status="not_checked_missing_declaration",
            code="integrity.allocation_missing_or_nonconstant",
        )
    if counts is None or not cumulative:
        return IntegrityResult(
            **common,
            status="not_checked_missing_counts",
            code="integrity.counts_missing",
        )
    if not _enrolled_arm_units(counts):
        common["observed"] = {}
        return IntegrityResult(
            **common,
            status="not_checked_missing_counts",
            code="integrity.counts_missing",
        )
    result = sample_ratio_mismatch(
        counts,
        expected=allocation,
        inference="always_valid",
        alpha=0.001,
        grain=randomization_grain or "unit",
    )
    return IntegrityResult(
        status="failed" if result.is_srm else "not_rejected",
        analysis_population=population,
        construction="always_valid",
        alpha=result.alpha,
        observed=result.observed,
        expected=result.expected,
        randomization_grain=result.grain,
        code=None,
        context={
            "allocation_scheme": scheme,
            "log_e_value": result.log_e_value,
            "unassigned_units": result.unassigned_units,
            "mixed_assignment_units": result.mixed_assignment_units,
        },
    )


def _enrolled_arm_units(counts: Mapping[str, int]) -> int:
    """Units assigned to a named arm; accounting entries do not count toward a ratio."""
    return sum(
        int(value)
        for key, value in counts.items()
        if key not in (UNASSIGNED_LABEL, MIXED_ASSIGNMENT_LABEL)
    )
