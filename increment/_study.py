"""Private normalized study envelopes used by each evidence family."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Annotated, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, model_validator

from increment._switchback_refusals import SWITCHBACK_IDENTIFICATION
from increment.errors import (
    CodedModel,
    InvalidRequestError,
    raiser,
    refusals,
    refuse,
)
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    ParallelAssignment,
    SwitchbackAssignment,
)
from increment.semantics.design import Design, Randomized

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "facade.study.switchback_study.identification_allocation_exactly": "switchback identification requires allocation with exactly one treatment arm",
        "facade.study.switchback_study.allocation_include_its": "switchback allocation must include its declared control_group",
        "facade.study.switchback_study.identification_exactly_one": "switchback identification requires exactly one treatment arm",
    },
)
_raise = raiser(_REFUSALS)


AllocationDefect = Literal[
    "invalid_allocation", "not_finite_nonnegative", "not_normalized", "unequal_allocation"
]


def _weight(value: object) -> float | None:
    """A finite, nonnegative allocation weight, or None when the value is not one."""
    if not isinstance(value, Real):
        return None
    weight = float(value)
    return weight if math.isfinite(weight) and weight >= 0.0 else None


def allocation_defect(
    allocation: Mapping[str, object], control: str, assignment: SwitchbackAssignment
) -> AllocationDefect | None:
    """Check that the declared allocation agrees with the schedule's exposure."""
    sequence = assignment.sequence
    if isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, dict):
        return _arm_map_defect(allocation, control, assignment, sequence.treated_periods)
    if isinstance(sequence, BernoulliWindowOrder) and isinstance(
        sequence.probability_treated, dict
    ):
        return _arm_map_defect(allocation, control, assignment, sequence.probability_treated)
    treatments = [arm for arm in allocation if arm != control]
    if control not in allocation or len(treatments) != 1:
        return "invalid_allocation"
    return _two_arm_defect(allocation[control], allocation[treatments[0]], assignment)


def _arm_map_defect(
    allocation: Mapping[str, object],
    control: str,
    assignment: SwitchbackAssignment,
    treated: Mapping[str, float],
) -> AllocationDefect | None:
    # exposure_by_arm runs first, so a control that also carries a per-arm weight refuses
    # before the allocation checks.
    expected = assignment.exposure_by_arm(control)
    if control not in allocation or set(allocation) != {control, *treated}:
        return "invalid_allocation"
    weights: dict[str, float] = {}
    for arm, value in allocation.items():
        weight = _weight(value)
        if weight is None:
            return "not_finite_nonnegative"
        weights[arm] = weight
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        return "not_normalized"
    if isinstance(assignment.sequence, BernoulliWindowOrder):
        # A treatment weight is its declared probability exactly; the control weight is the
        # remainder, already bounded by the normalization check above.
        if any(weights[arm] != probability for arm, probability in treated.items()):
            return "unequal_allocation"
        return None
    # Each exposure is count / K computed once in exposure_by_arm; allow at most one ulp of drift.
    if all(
        abs(weights[arm] - exposure) <= math.ulp(exposure) for arm, exposure in expected.items()
    ):
        return None
    return "unequal_allocation"


def _two_arm_defect(
    control_weight: object, treatment_weight: object, assignment: SwitchbackAssignment
) -> AllocationDefect | None:
    control = _weight(control_weight)
    treatment = _weight(treatment_weight)
    if control is None or treatment is None:
        return "not_finite_nonnegative"
    if not math.isclose(control + treatment, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return "not_normalized"
    expected_control, expected_treatment = assignment.exposure
    if assignment.sequence.scheme == "fixed_count":
        # Accept either m/K or its floating-point complement for each arm.
        if not (
            control > 0
            and treatment > 0
            and control in (expected_control, 1 - expected_treatment)
            and treatment in (expected_treatment, 1 - expected_control)
        ):
            return "unequal_allocation"
    elif assignment.sequence.scheme == "bernoulli_window":
        # The treatment weight is p exactly; control + p must equal 1.0 in floats.
        if treatment != expected_treatment or control + treatment != 1.0:
            return "unequal_allocation"
    elif control != expected_control or treatment != expected_treatment:
        return "unequal_allocation"
    return None


def refuse_allocation_defect(
    defect: AllocationDefect,
    *,
    allocation: Mapping[str, object],
    control_group: str,
    assignment: SwitchbackAssignment,
) -> NoReturn:
    """Raise ``source.frame.switchback.identification`` for *defect*."""
    if defect == "invalid_allocation":
        refuse(
            SWITCHBACK_IDENTIFICATION,
            message=(
                "switchback allocation must name the control and each treatment arm of its "
                "schedule exactly once"
            ),
            allocation=allocation,
            control_group=control_group,
            reason="invalid_allocation",
        )
    if defect == "not_finite_nonnegative":
        refuse(
            SWITCHBACK_IDENTIFICATION,
            message="switchback allocation weights must be finite and nonnegative",
            allocation=allocation,
            reason="invalid_allocation",
        )
    if defect == "not_normalized":
        refuse(
            SWITCHBACK_IDENTIFICATION,
            message="switchback allocation weights must sum to one",
            allocation=allocation,
            reason="invalid_allocation",
        )
    sequence = assignment.sequence
    if assignment.per_arm_allocation:
        refuse(
            SWITCHBACK_IDENTIFICATION,
            message=(
                "switchback allocation weights must equal each arm's exposure; copy "
                "expected_weights exactly, or omit the allocation so it is derived"
            ),
            allocation=allocation,
            control_group=control_group,
            expected_weights=assignment.exposure_by_arm(control_group),
            reason="unequal_allocation",
        )
    treatment_group = next(arm for arm in allocation if arm != control_group)
    if sequence.scheme in ("fixed_count", "bernoulli_window"):
        expected_control_weight, expected_treatment_weight = assignment.exposure
        refuse(
            SWITCHBACK_IDENTIFICATION,
            message=(
                f"switchback allocation requires control weight {expected_control_weight!r} "
                f"for {control_group!r} and treatment weight {expected_treatment_weight!r} "
                f"for {treatment_group!r}; use these weights without rounding"
            ),
            allocation=allocation,
            control_group=control_group,
            treatment_group=treatment_group,
            expected_control_weight=expected_control_weight,
            expected_treatment_weight=expected_treatment_weight,
            reason="unequal_allocation",
        )
    refuse(
        SWITCHBACK_IDENTIFICATION,
        message="switchback allocation requires exact 0.5/0.5 control/treatment weights",
        allocation=allocation,
        control_group=control_group,
        treatment_group=treatment_group,
        reason="unequal_allocation",
    )


def with_derived_allocation(
    identification: Randomized, assignment: SwitchbackAssignment
) -> Randomized:
    """Declare the per-arm exposure when the allocation is omitted; otherwise keep it."""
    allocation = assignment.derived_allocation(
        identification.control_group, identification.allocation
    )
    if allocation is None:
        return identification
    return Randomized(
        control_group=identification.control_group,
        allocation=allocation,
        allocation_scheme=identification.allocation_scheme,
    )


def derive_window_allocation(
    probability_treated: float, control_group: str, realized_labels: Iterable[str]
) -> dict[str, float] | None:
    """Derive a window law's allocation from the labels its schedule realized.

    The treatment label is the single non-control label. Zero, or two or more,
    non-control labels give ``None``, which the caller refuses.
    """
    others = {label for label in realized_labels if label != control_group}
    if len(others) != 1:
        return None
    (treatment_group,) = others
    return {control_group: 1 - probability_treated, treatment_group: probability_treated}


class ParallelStudyEnvelope(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["parallel"] = "parallel"
    identification: Design
    assignment: ParallelAssignment = ParallelAssignment()


class SwitchbackObservationDesign(CodedModel, BaseModel):
    """Expected roster, observation horizon, and complete event feeds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    units: tuple[str, ...] | None
    cycles: int = Field(ge=1, strict=True)
    complete_event_metrics: tuple[str, ...]


class SwitchbackStudyEnvelope(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["switchback"] = "switchback"
    identification: Randomized
    assignment: SwitchbackAssignment
    observation_design: SwitchbackObservationDesign | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _exactly_one_treatment_arm(self) -> SwitchbackStudyEnvelope:
        object.__setattr__(
            self,
            "identification",
            with_derived_allocation(self.identification, self.assignment),
        )
        allocation = self.identification.allocation
        if allocation is None:
            _raise("facade.study.switchback_study.identification_allocation_exactly")
        control = self.identification.control_group
        if control not in allocation:
            _raise("facade.study.switchback_study.allocation_include_its")
        per_arm = self.assignment.per_arm_allocation
        if not per_arm and sum(arm != control for arm in allocation) != 1:
            _raise("facade.study.switchback_study.identification_exactly_one")
        defect = allocation_defect(allocation, control, self.assignment)
        if defect is not None:
            refuse_allocation_defect(
                defect,
                allocation=allocation,
                control_group=str(control),
                assignment=self.assignment,
            )
        return self


StudyEnvelope = Annotated[
    ParallelStudyEnvelope | SwitchbackStudyEnvelope,
    Field(discriminator="kind"),
]


__all__ = [
    "ParallelStudyEnvelope",
    "StudyEnvelope",
    "SwitchbackStudyEnvelope",
    "allocation_defect",
    "refuse_allocation_defect",
]
