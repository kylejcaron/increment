"""Pydantic wire DTOs for compiled decision plans.

The wire model carries declaration-safe method names, legacy Normal priors
and explicitly tagged relative priors, but never callable learners, fold
state or other runtime-only prior implementations. New fixed
horizon plans use wire version 4; sequential plans use version 5. Versions 2/3
are read only for legacy configurations whose covariate meaning is recoverable.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal, NoReturn, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from increment._immutable import _FrozenMapping
from increment._literals import (
    Alternative,
    ConversionInference,
    MultiplicityCorrection,
    PreferredDirection,
    Role,
    ValueScale,
)
from increment._multiplicity import guarantee_for_correction
from increment.decision import (
    AbsoluteArmDecisionProcedure,
    CompiledDecisionPlan,
    CompiledViewPolicies,
    ContrastDecisionProcedure,
    DecisionProcedure,
    FamilyMembership,
    FixedInference,
    MultiplicityFamily,
    NoFamily,
    RelativeArmDecisionProcedure,
)
from increment.declarations import Method
from increment.errors import CodedError, CodedModel, WireFormatError
from increment.estimation.priors import Normal, Prior, RelativeLiftPrior, prior_from_payload
from increment.estimation.sequential import (
    ASYMPTOTIC_PROCEDURE_POLICIES,
    SEQUENTIAL_POLICIES,
    AlwaysValid,
    AsymptoticMean,
    MixedFamily,
    compose_asymptotic_or_mixed,
)
from increment.semantics.models import (
    CupedCovariate,
    CupedCovariateBinding,
    NormalPriorSpec,
    RelativeLiftPriorSpec,
    _validate_relative_prior_tag,
)
from increment.semantics.rational import _JSON_RATIONAL_CONTEXT, RATIONAL_INVALID
from increment.semantics.sequential import (
    SequentialCompliancePolicy,
    SequentialRegistration,
    refuse_legacy_asymptotic_family,
)
from increment.semantics.unit_cycle import UnitCycleReference


class _WireBase(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WireMethod(_WireBase):
    """A decision or sensitivity method on the wire.

    The encoder always emits ``conversion_inference``. A payload written before the field existed
    lacks it, and ``compiled_plan_from_dict`` / ``compiled_plan_from_json`` fill it from the
    route that method ran under (see ``_legacy_conversion_inference``) before validation, so a
    stored plan keeps its meaning; ``"auto"`` is the default of newly constructed ``Method`` and
    ``MethodSpec`` objects, not of stored plans."""

    name: str = Field(min_length=1)
    variance_reduction: str = "none"
    conversion_inference: ConversionInference
    covariates: tuple[CupedCovariateBinding | CupedCovariate, ...] | None = None
    procedure: Literal["unadjusted"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class WireFixedInference(_WireBase):
    kind: Literal["fixed"] = "fixed"


class WireAlwaysValid(_WireBase):
    kind: Literal["always_valid"] = "always_valid"
    registration: SequentialRegistration
    triggered_registration: SequentialRegistration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class WireAsymptoticMean(_WireBase):
    kind: Literal["asymptotic_mean"] = "asymptotic_mean"
    registration: SequentialRegistration
    triggered_registration: SequentialRegistration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


WireInference = Annotated[
    WireFixedInference | WireAsymptoticMean | WireAlwaysValid,
    Field(discriminator="kind"),
]


class WireNoFamily(_WireBase):
    kind: Literal["none"] = "none"


class WireMultiplicityFamily(_WireBase):
    kind: Literal["multiplicity"] = "multiplicity"
    name: str = Field(min_length=1)
    correction: MultiplicityCorrection = "none"
    q: float | None = Field(default=None, gt=0, lt=1)
    axes: tuple[str, ...] = ()
    guarantee: Literal["none", "fwer", "fdr"] = "none"
    validity_regime: Literal["finite_sample", "asymptotic_sequential"] = Field(
        default="finite_sample", exclude_if=lambda value: value == "finite_sample"
    )

    @model_validator(mode="after")
    def _validate_policy(self) -> WireMultiplicityFamily:
        if self.validity_regime == "asymptotic_sequential" and self.correction not in (
            "none",
            "bonferroni",
            "e_bh",
        ):
            from increment.sequential_state import sequential_refuse

            sequential_refuse(
                "route.unsupported",
                "asymptotic families support fixed-roster Bonferroni or e-BH selection only",
            )
        uses_q = self.correction in ("bh", "e_bh") or (
            self.correction == "bonferroni" and self.validity_regime == "asymptotic_sequential"
        )
        if uses_q and self.q is None:
            _raise(
                "wire.multiplicity.validate_policy",
                f"{self.correction} multiplicity requires q",
                correction=self.correction,
            )
        if not uses_q and self.q is not None:
            _raise(
                "wire.multiplicity.bh",
                f"q is only valid for BH multiplicity, got {self.correction!r}",
                correction=self.correction,
            )
        expected_guarantee = guarantee_for_correction(self.correction)
        if self.guarantee != expected_guarantee:
            _raise(
                "wire.multiplicity.guarantee_mismatch",
                f"multiplicity guarantee {self.guarantee!r} does not match "
                f"correction {self.correction!r}",
                correction=self.correction,
                guarantee=self.guarantee,
            )
        return self

    @classmethod
    def from_runtime(cls, family: MultiplicityFamily) -> WireMultiplicityFamily:
        return cls(
            name=family.name,
            correction=family.correction,
            q=family.q,
            axes=family.axes,
            guarantee=family.guarantee,
            validity_regime=family.validity_regime,
        )


WireFamily = Annotated[WireNoFamily | WireMultiplicityFamily, Field(discriminator="kind")]


class WireFamilyMembership(_WireBase):
    family: WireFamily = WireNoFamily()
    member: bool = False


class _WireArmProcedure(_WireBase):
    kind: ValueScale
    metric: str = Field(min_length=1)
    role: Role
    decision_method: WireMethod
    sensitivity_methods: tuple[WireMethod, ...] = ()
    methods_explicitly_empty: bool = False
    alternative: Alternative
    prior: NormalPriorSpec | RelativeLiftPriorSpec | None = None
    prior_is_global: bool = True
    alpha: float = Field(gt=0, lt=1, allow_inf_nan=False)
    family: WireFamilyMembership = WireFamilyMembership()
    inference: WireInference
    # Absent when the metric declares no direction under a two-sided test, and from every
    # plan compiled before favorable sides were recorded.
    favorable_side: Literal["greater", "less"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("prior", mode="before")
    @classmethod
    def _explicit_relative_prior_tag(cls, value: object) -> object:
        if isinstance(value, Mapping) and ("type" in value or "distribution" in value):
            _validate_relative_prior_tag(value)
        return value


class WireRelativeArmProcedure(_WireArmProcedure):
    kind: Literal["relative"] = "relative"
    axis: Literal["relative"] = "relative"
    scale: Literal["relative"] = "relative"
    null_lift: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _null_domain(self):
        if self.null_lift <= -1 and not isinstance(self.inference, WireAsymptoticMean):
            _raise(
                "wire.procedure.invalid_inference", "this inference requires a positive null ratio"
            )
        return self


class WireAbsoluteArmProcedure(_WireArmProcedure):
    kind: Literal["absolute"] = "absolute"
    axis: Literal["absolute"] = "absolute"
    scale: Literal["absolute"] = "absolute"
    inference: WireFixedInference
    null_abs: float = Field(allow_inf_nan=False)


class WireContrastProcedure(_WireBase):
    kind: Literal["contrast"] = "contrast"
    metric: str = Field(min_length=1)
    role: Role
    alternative: Alternative
    null_abs: float = Field(allow_inf_nan=False)
    alpha: float = Field(gt=0, lt=1, allow_inf_nan=False)
    preferred_direction: PreferredDirection | None = None
    reference: UnitCycleReference | None = None
    forecast_column: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    family: WireNoFamily = WireNoFamily()
    inference: WireFixedInference = WireFixedInference()


WireProcedure = Annotated[
    WireRelativeArmProcedure | WireAbsoluteArmProcedure | WireContrastProcedure,
    Field(discriminator="kind"),
]


class WireViewPolicies(_WireBase):
    asof: WireMultiplicityFamily
    randomized_breakout: WireMultiplicityFamily
    encouragement_breakout: WireMultiplicityFamily


def _refuse_legacy_cuped_covariates(procedures: Mapping[str, Any]) -> None:
    for procedure in procedures.values():
        if not isinstance(procedure, (WireRelativeArmProcedure, WireAbsoluteArmProcedure)):
            continue
        methods = (
            procedure.decision_method,
            *procedure.sensitivity_methods,
        )
        for method in methods:
            if method.variance_reduction == "cuped_multicovariate" or method.covariates is not None:
                _raise(
                    "wire.payload.invalid",
                    "legacy decision wire versions cannot recover method-owned CUPED covariates; "
                    "re-export the plan using wire version 4 or 5",
                )


class WireCompiledDecisionPlan(_WireBase):
    wire_version: Literal[2, 3, 4, 5] = 4
    declared: bool
    alpha: float = Field(gt=0, lt=1, allow_inf_nan=False)
    q: float = Field(gt=0, lt=1, allow_inf_nan=False)
    q_explicit: bool = False
    path: Literal["warehouse", "frame", "frame/contrast"]
    arm_count: int = Field(default=1, ge=1, exclude_if=lambda value: value == 1)
    inference: WireInference
    compliance: SequentialCompliancePolicy | None = None
    procedures: Mapping[str, WireProcedure]
    view_policies: WireViewPolicies

    @field_validator("procedures")
    @classmethod
    def _freeze_procedures(cls, value: Mapping[str, WireProcedure]) -> Mapping[str, WireProcedure]:
        return _FrozenMapping(value)

    @field_serializer("procedures")
    def _serialize_procedures(self, value: Mapping[str, WireProcedure]) -> dict[str, WireProcedure]:
        return dict(value)

    @model_validator(mode="before")
    @classmethod
    def _wire_version_matches_inference(cls, value):
        if isinstance(value, Mapping):
            inference = value.get("inference")
            kind = (
                inference.get("kind")
                if isinstance(inference, Mapping)
                else getattr(inference, "kind", None)
            )
            wire_version = value.get("wire_version", 2)
            if kind == "fixed" and wire_version not in (2, 4):
                _raise("wire.payload.invalid", "fixed-horizon plans require wire version 2 or 4")
            if kind in ("always_valid", "asymptotic_mean") and wire_version not in (3, 5):
                from increment.sequential_state import sequential_refuse

                sequential_refuse(
                    "continuation.legacy",
                    "legacy sequential plans cannot replay without the current observation mapping and compliance policy",
                )
            if kind == "asymptotic_mean" and isinstance(inference, Mapping):
                refuse_legacy_asymptotic_family(inference.get("registration"))
        return value

    @model_validator(mode="after")
    def _sequential_wire_version(self) -> WireCompiledDecisionPlan:
        if isinstance(self.inference, (WireAsymptoticMean, WireAlwaysValid)):
            if self.wire_version not in (3, 5):
                from increment.sequential_state import sequential_refuse

                sequential_refuse(
                    "continuation.legacy",
                    "sequential plans require wire version 3 or 5",
                )
            if self.wire_version == 3:
                _refuse_legacy_cuped_covariates(self.procedures)
        elif self.wire_version not in (2, 4):
            _raise("wire.payload.invalid", "fixed-horizon plans require wire version 2 or 4")
        elif self.wire_version == 2:
            _refuse_legacy_cuped_covariates(self.procedures)
        return self

    @model_validator(mode="after")
    def _validate_compiled_invariants(self) -> WireCompiledDecisionPlan:
        if isinstance(self.inference, (WireAsymptoticMean, WireAlwaysValid)):
            from increment.errors import CapabilityError
            from increment.sequential_state import validate_compliance_allocation

            try:
                validate_compliance_allocation(
                    self.inference.registration, self.compliance, self.alpha, self.q
                )
            except CapabilityError as exc:
                _raise("wire.compiled_plan.compliance_mismatch", str(exc))
        primary_count = sum(procedure.role == "primary" for procedure in self.procedures.values())
        if primary_count:
            from increment.compatibility import _primary_arm_level

            primary_expected = _primary_arm_level(self.alpha, primary_count, self.arm_count)
        else:
            primary_expected = None
        for procedure in self.procedures.values():
            expected = primary_expected if procedure.role == "primary" else self.alpha
            if expected is not None and procedure.alpha != expected:
                _raise(
                    "wire.compiled_plan.procedure_alpha_mismatch",
                    "procedure alpha does not match compiled plan allocation",
                )
        top_inference = self.inference.model_dump(mode="json")
        for procedure in self.procedures.values():
            if procedure.inference.model_dump(mode="json") != top_inference:
                _raise(
                    "wire.compiled_plan.procedure_inference_mismatch",
                    "procedure inference does not match compiled plan inference",
                )
        expected_kind = "contrast" if self.path == "frame/contrast" else None
        if expected_kind is not None:
            if any(procedure.kind != expected_kind for procedure in self.procedures.values()):
                _raise(
                    "wire.compiled_plan.frame_contrast_requires_contrast",
                    "frame/contrast plans require contrast procedures",
                )
        elif any(procedure.kind == "contrast" for procedure in self.procedures.values()):
            _raise(
                "wire.compiled_plan.arm_plan_requires_arm",
                "arm plans require arm procedures",
            )
        return self


def _raise(code: str, message: str, **context: object) -> NoReturn:
    raise WireFormatError(message, code=code, context=context)


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _method_to_wire(method: Method, *, metric: str, role: str) -> WireMethod:
    if (
        method.propensity_learner is not None
        or method.outcome_learner is not None
        or method.folds is not None
    ):
        _raise(
            "wire.procedure.runtime_method",
            "runtime method configuration cannot be carried through the moments wire format",
            metric=metric,
            role=role,
            method=method.name,
        )
    return WireMethod(
        name=method.name,
        conversion_inference=method.conversion_inference,
        variance_reduction=method.variance_reduction,
        covariates=method.covariates,
        procedure=method.procedure,
    )


def _method_from_wire(method: WireMethod, *, metric: str, role: str) -> Method:
    try:
        return Method(
            name=method.name,
            conversion_inference=method.conversion_inference,
            variance_reduction=method.variance_reduction,
            covariates=method.covariates,
            procedure=method.procedure,
        )
    except (TypeError, ValueError) as exc:
        _raise(
            "wire.procedure.invalid_method",
            f"invalid {role} method for metric {metric!r}: {exc}",
            metric=metric,
            role=role,
            method=method.name,
        )


def _prior_to_wire(
    prior: object, *, metric: str, role: str
) -> NormalPriorSpec | RelativeLiftPriorSpec:
    if isinstance(prior, Normal):
        if not _finite(prior.mu) or not _finite(prior.sigma) or prior.sigma <= 0:
            _raise(
                "wire.procedure.invalid_prior",
                "Normal prior parameters must be finite and sigma must be positive",
                metric=metric,
                role=role,
            )
        return NormalPriorSpec(mu=prior.mu, sigma=prior.sigma)
    if isinstance(prior, RelativeLiftPrior):
        return RelativeLiftPriorSpec.model_validate(prior.model_dump(mode="json"))
    _raise(
        "wire.procedure.runtime_prior",
        "runtime-only priors cannot be carried through the moments wire format",
        metric=metric,
        role=role,
        prior=type(prior).__name__,
    )


def _prior_from_wire(prior: NormalPriorSpec | RelativeLiftPriorSpec) -> Prior:
    return prior_from_payload(prior.model_dump())


def _inference_to_wire(inference: object) -> WireInference:
    if isinstance(inference, FixedInference):
        return WireFixedInference()
    if isinstance(inference, ASYMPTOTIC_PROCEDURE_POLICIES):
        return WireAsymptoticMean(
            registration=inference.registration,
            triggered_registration=inference.triggered_registration,
        )
    if isinstance(inference, AlwaysValid):
        return WireAlwaysValid(
            registration=inference.registration,
            triggered_registration=inference.triggered_registration,
        )
    _raise(
        "wire.procedure.invalid_inference",
        f"unsupported runtime inference {type(inference).__name__}",
        inference=type(inference).__name__,
    )


def _inference_from_wire(
    inference: WireInference,
) -> FixedInference | AsymptoticMean | AlwaysValid | MixedFamily:
    try:
        if isinstance(inference, WireFixedInference):
            return FixedInference()
        if isinstance(inference, WireAsymptoticMean):
            return compose_asymptotic_or_mixed(
                inference.registration, triggered_registration=inference.triggered_registration
            )
        if isinstance(inference, WireAlwaysValid):
            return AlwaysValid(
                registration=inference.registration,
                triggered_registration=inference.triggered_registration,
            )
    except (TypeError, ValueError) as exc:
        _raise(
            "wire.procedure.invalid_inference",
            f"invalid inference payload: {exc}",
            inference=getattr(inference, "kind", None),
        )
    _raise(
        "wire.procedure.invalid_inference",
        f"unsupported wire inference {type(inference).__name__}",
        inference=getattr(inference, "kind", None),
    )


def _family_to_wire(family: FamilyMembership) -> WireFamilyMembership:
    if isinstance(family.family, NoFamily):
        return WireFamilyMembership(family=WireNoFamily(), member=family.member)
    return WireFamilyMembership(
        family=WireMultiplicityFamily.from_runtime(family.family), member=family.member
    )


def _family_from_wire(family: WireFamilyMembership) -> FamilyMembership:
    if isinstance(family.family, WireNoFamily):
        return FamilyMembership(family=NoFamily(), member=family.member)
    return FamilyMembership(
        family=MultiplicityFamily(
            name=family.family.name,
            correction=family.family.correction,
            q=family.family.q,
            axes=family.family.axes,
            guarantee=family.family.guarantee,
            validity_regime=family.family.validity_regime,
        ),
        member=family.member,
    )


def _procedure_to_wire(procedure: object) -> WireProcedure:
    if isinstance(procedure, (RelativeArmDecisionProcedure, AbsoluteArmDecisionProcedure)):
        common: dict[str, Any] = {
            "metric": procedure.metric,
            "role": procedure.role,
            "decision_method": _method_to_wire(
                procedure.decision_method, metric=procedure.metric, role="decision"
            ),
            "sensitivity_methods": tuple(
                _method_to_wire(method, metric=procedure.metric, role="sensitivity")
                for method in procedure.sensitivity_methods
            ),
            "methods_explicitly_empty": procedure.methods_explicitly_empty,
            "alternative": procedure.alternative,
            "prior": (
                _prior_to_wire(procedure.prior, metric=procedure.metric, role="prior")
                if procedure.prior is not None
                else None
            ),
            "prior_is_global": procedure.prior_is_global,
            "alpha": procedure.alpha,
            "family": _family_to_wire(procedure.family),
            "inference": _inference_to_wire(procedure.inference),
            "favorable_side": procedure.favorable_side,
        }
        if isinstance(procedure, RelativeArmDecisionProcedure):
            return WireRelativeArmProcedure(
                **common,
                null_lift=procedure.null_lift,
            )
        return WireAbsoluteArmProcedure(**common, null_abs=procedure.null_abs)
    if isinstance(procedure, ContrastDecisionProcedure):
        return WireContrastProcedure(
            metric=procedure.metric,
            role=procedure.role,
            alternative=procedure.alternative,
            null_abs=procedure.null_abs,
            alpha=procedure.alpha,
            preferred_direction=procedure.preferred_direction,
            reference=procedure.reference,
            forecast_column=procedure.forecast_column,
        )
    _raise(
        "wire.procedure.invalid",
        f"unsupported runtime decision procedure {type(procedure).__name__}",
        procedure=type(procedure).__name__,
    )


def _procedure_from_wire(procedure: WireProcedure) -> DecisionProcedure:
    if isinstance(procedure, WireContrastProcedure):
        return ContrastDecisionProcedure(
            metric=procedure.metric,
            role=procedure.role,
            alternative=procedure.alternative,
            null_abs=procedure.null_abs,
            alpha=procedure.alpha,
            preferred_direction=procedure.preferred_direction,
            reference=procedure.reference,
            forecast_column=procedure.forecast_column,
        )
    method_names = [
        procedure.decision_method.name,
        *(m.name for m in procedure.sensitivity_methods),
    ]
    if len(method_names) != len(set(method_names)):
        _raise(
            "wire.procedure.invalid_method",
            f"duplicate method names for metric {procedure.metric!r}",
            metric=procedure.metric,
            role="decision/sensitivity",
        )
    common: dict[str, Any] = {
        "metric": procedure.metric,
        "role": procedure.role,
        "decision_method": _method_from_wire(
            procedure.decision_method, metric=procedure.metric, role="decision"
        ),
        "sensitivity_methods": tuple(
            _method_from_wire(method, metric=procedure.metric, role="sensitivity")
            for method in procedure.sensitivity_methods
        ),
        "methods_explicitly_empty": procedure.methods_explicitly_empty,
        "alternative": procedure.alternative,
        "prior": _prior_from_wire(procedure.prior) if procedure.prior is not None else None,
        "prior_is_global": procedure.prior_is_global,
        "alpha": procedure.alpha,
        "family": _family_from_wire(procedure.family),
        "inference": _inference_from_wire(procedure.inference),
        "favorable_side": procedure.favorable_side,
    }
    if isinstance(procedure, WireRelativeArmProcedure):
        return RelativeArmDecisionProcedure(**common, null_lift=procedure.null_lift)
    return AbsoluteArmDecisionProcedure(**common, null_abs=procedure.null_abs)


def compiled_plan_to_dto(plan: CompiledDecisionPlan) -> WireCompiledDecisionPlan:
    return WireCompiledDecisionPlan(
        wire_version=5 if isinstance(plan.inference, SEQUENTIAL_POLICIES) else 4,
        declared=plan.declared,
        alpha=plan.alpha,
        q=plan.q,
        q_explicit=plan.q_explicit,
        path=plan.path,
        arm_count=plan.arm_count,
        inference=_inference_to_wire(plan.inference),
        compliance=plan.compliance,
        procedures={
            name: _procedure_to_wire(procedure) for name, procedure in plan.procedures.items()
        },
        view_policies=WireViewPolicies(
            asof=WireMultiplicityFamily.from_runtime(plan.view_policies.asof),
            randomized_breakout=WireMultiplicityFamily.from_runtime(
                plan.view_policies.randomized_breakout
            ),
            encouragement_breakout=WireMultiplicityFamily.from_runtime(
                plan.view_policies.encouragement_breakout
            ),
        ),
    )


def compiled_plan_from_dto(dto: WireCompiledDecisionPlan) -> CompiledDecisionPlan:
    try:
        dto = type(dto).model_validate(dto.model_dump(warnings=False))
        procedures = {
            name: _procedure_from_wire(procedure) for name, procedure in dto.procedures.items()
        }
        for name, procedure in procedures.items():
            if name != procedure.metric:
                _raise(
                    "wire.procedure.metric_mismatch",
                    f"procedure mapping key {name!r} does not match metric {procedure.metric!r}",
                    name=name,
                    metric=procedure.metric,
                )
        return CompiledDecisionPlan(
            declared=dto.declared,
            alpha=dto.alpha,
            q=dto.q,
            q_explicit=dto.q_explicit,
            path=dto.path,
            arm_count=dto.arm_count,
            inference=_inference_from_wire(dto.inference),
            compliance=dto.compliance,
            procedures=procedures,
            view_policies=CompiledViewPolicies(
                asof=MultiplicityFamily(**dto.view_policies.asof.model_dump(exclude={"kind"})),
                randomized_breakout=MultiplicityFamily(
                    **dto.view_policies.randomized_breakout.model_dump(exclude={"kind"})
                ),
                encouragement_breakout=MultiplicityFamily(
                    **dto.view_policies.encouragement_breakout.model_dump(exclude={"kind"})
                ),
            ),
        )
    except WireFormatError:
        raise
    except (TypeError, ValueError, ValidationError) as exc:
        if isinstance(exc, CodedError) and exc.code == RATIONAL_INVALID.code:
            raise
        _raise("wire.payload.invalid", f"invalid compiled decision plan: {exc}", error=str(exc))


def compiled_plan_to_dict(plan: CompiledDecisionPlan) -> dict[str, object]:
    dto = compiled_plan_to_dto(plan)
    payload = dto.model_dump(mode="json")
    if not dto.q_explicit:
        payload.pop("q_explicit")
    return payload


def plan_binding_version(payload: Mapping[str, object]) -> Literal[1, 2]:
    """The lowest compiled-plan binding version that represents ``payload``: 2 once a
    procedure records its favorable side, otherwise 1, the version every earlier plan has."""
    procedures = payload.get("procedures")
    if isinstance(procedures, Mapping) and any(
        isinstance(procedure, Mapping) and "favorable_side" in procedure
        for procedure in procedures.values()
    ):
        return 2
    return 1


def registration_payload(plan: CompiledDecisionPlan) -> dict[str, object]:
    """Identify decision declarations, including in-memory learner settings."""
    from increment._canonical import declaration_value

    runtime: dict[str, object] = {}

    def capture(method: Method, role: str, name: str) -> Method:
        fields = {
            field: getattr(method, field)
            for field in ("propensity_learner", "outcome_learner", "folds")
        }
        if any(value is not None for value in fields.values()):
            runtime[f"{name}:{role}"] = declaration_value(fields)
        return method.model_copy(update=dict.fromkeys(fields))

    procedures = {}
    for name, procedure in plan.procedures.items():
        if isinstance(procedure, (RelativeArmDecisionProcedure, AbsoluteArmDecisionProcedure)):
            procedure = procedure.model_copy(
                update={
                    "decision_method": capture(procedure.decision_method, "decision", name),
                    "sensitivity_methods": tuple(
                        capture(method, f"sensitivity:{index}", name)
                        for index, method in enumerate(procedure.sensitivity_methods)
                    ),
                }
            )
        procedures[name] = procedure
    payload = compiled_plan_to_dict(plan.model_copy(update={"procedures": procedures}))
    if runtime:
        payload["runtime_methods"] = runtime
    return payload


def _refuse_legacy_plan(payload: Mapping[str, object]) -> None:
    inference = payload.get("inference")
    kind = inference.get("kind") if isinstance(inference, Mapping) else None
    if kind == "group_sequential":
        _raise(
            "wire.procedure.invalid_inference",
            "group-sequential inference was removed; an always-valid plan monitors every look",
            inference="group_sequential",
        )
    if kind in ("always_valid", "asymptotic_mean") and payload.get("wire_version") not in (3, 5):
        from increment.sequential_state import sequential_refuse

        sequential_refuse(
            "continuation.legacy",
            "unsupported sequential plan wire version",
        )
    if kind == "asymptotic_mean" and isinstance(inference, Mapping):
        refuse_legacy_asymptotic_family(inference.get("registration"))


# The observational estimators that adjusted before ``conversion_inference`` existed. Frozen at
# that wire shape: the live ``ADJUSTMENTS`` registry is mutable plugin state, and decoding a
# stored plan must mean the same thing whatever is registered when it is read.
_HISTORICAL_ADJUSTMENT_NAMES = frozenset(("iptw", "dml", "aipw"))


def _legacy_conversion_inference(
    procedure: Mapping[str, Any], method: Mapping[str, Any], metric_type: str | None
) -> ConversionInference:
    """The ``conversion_inference`` a stored method lacking the field ran under.

    Before the field existed a fixed-horizon, prior-free conversion or retention row ran the
    finite-sample route on either value scale (an absolute margin reads the same binomial set
    through its additive sidecar) unless its method adjusted: only CUPED
    (``variance_reduction == "cuped"``) and the observational estimators in
    ``_HISTORICAL_ADJUSTMENT_NAMES`` did. ``Method.name`` is otherwise a free-form label that
    never gated the route, so a method of that kind is ``"finite_sample"`` whatever it is
    called, including a name an adjustment plugin registers later. Every other stored method
    never had that route (a CUPED method, an observational adjustment, an informative prior,
    sequential inference, or a metric that is not a conversion or retention rate) and is
    ``"auto"``, which leaves it on the route it always took. ``metric_type`` is the stored
    metric's declared type when the caller knows it; without it a metric is taken to be a
    conversion rate. The wire carries no design, so a legacy method named for a plugin
    estimator reads as a free-form label; a stored ``conversion_inference`` always wins."""
    inference = procedure.get("inference")
    kind = inference.get("kind", "fixed") if isinstance(inference, Mapping) else "fixed"
    name = method.get("name")
    historically_exact = (
        procedure.get("prior") is None
        and kind == "fixed"
        and method.get("variance_reduction", "none") != "cuped"
        and not (isinstance(name, str) and name in _HISTORICAL_ADJUSTMENT_NAMES)
        and metric_type in (None, "conversion", "retention")
    )
    return "finite_sample" if historically_exact else "auto"


def _with_legacy_conversion_inference(
    payload: Mapping[str, object], metric_types: Mapping[str, str] | None
) -> Mapping[str, object]:
    """``payload`` with every method that lacks ``conversion_inference`` given the route it ran
    under; a payload whose methods all carry it is returned unchanged."""
    procedures = payload.get("procedures")
    if not isinstance(procedures, Mapping):
        return payload
    resolved: dict[str, object] = {}
    for name, stored in cast("Mapping[str, Any]", procedures).items():
        if not isinstance(stored, Mapping):
            resolved[name] = stored
            continue
        procedure = cast("Mapping[str, Any]", stored)
        metric_type = (metric_types or {}).get(str(procedure.get("metric", name)))

        def fill(method: object, procedure=procedure, metric_type=metric_type) -> object:
            if not isinstance(method, Mapping) or "conversion_inference" in method:
                return method
            return {
                **method,
                "conversion_inference": _legacy_conversion_inference(
                    procedure, cast("Mapping[str, Any]", method), metric_type
                ),
            }

        sensitivity = procedure.get("sensitivity_methods")
        resolved[name] = {
            **procedure,
            **(
                {"decision_method": fill(procedure["decision_method"])}
                if "decision_method" in procedure
                else {}
            ),
            **(
                {"sensitivity_methods": [fill(method) for method in sensitivity]}
                if isinstance(sensitivity, (list, tuple))
                else {}
            ),
        }
    return {**payload, "procedures": resolved}


def _decode_plan(
    payload: Mapping[str, object],
    *,
    json_input: bool = False,
    metric_types: Mapping[str, str] | None = None,
) -> CompiledDecisionPlan:
    _refuse_legacy_plan(payload)
    payload = _with_legacy_conversion_inference(payload, metric_types)
    try:
        dto = WireCompiledDecisionPlan.model_validate(
            payload, context=_JSON_RATIONAL_CONTEXT if json_input else None
        )
    except WireFormatError:
        raise
    except (TypeError, ValueError, ValidationError) as exc:
        if isinstance(exc, CodedError) and exc.code == RATIONAL_INVALID.code:
            raise
        _raise("wire.payload.invalid", f"invalid compiled decision plan payload: {exc}")
    return compiled_plan_from_dto(dto)


def compiled_plan_from_dict(
    payload: Mapping[str, object], *, metric_types: Mapping[str, str] | None = None
) -> CompiledDecisionPlan:
    """Decode one compiled plan from its dictionary form. ``metric_types`` maps metric names to
    their declared types, for a stored plan whose methods predate ``conversion_inference``."""
    return _decode_plan(payload, metric_types=metric_types)


def compiled_plan_to_json(
    plan: CompiledDecisionPlan, *, legacy_prior_exclusions: frozenset[str] = frozenset()
) -> str:
    """Encode a compiled plan, retaining recognized legacy membership omissions."""
    payload = compiled_plan_to_dict(plan)
    procedures = payload.get("procedures")
    if isinstance(procedures, dict):
        for name in legacy_prior_exclusions:
            procedure = procedures.get(name)
            if not isinstance(procedure, dict):
                continue
            family = procedure.get("family")
            if not isinstance(family, dict) or family.get("member") is not False:
                continue
            family_definition = family.get("family")
            if (
                isinstance(family_definition, dict)
                and family_definition.get("kind") == "multiplicity"
            ):
                family.pop("member", None)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _raise("wire.payload.duplicate_key", f"duplicate JSON key {key!r}", key=key)
        result[key] = value
    return result


def compiled_plan_from_json(
    payload: str, *, metric_types: Mapping[str, str] | None = None
) -> CompiledDecisionPlan:
    """Decode one compiled plan from its JSON text.

    Structural guards reject duplicate keys, group-sequential inference,
    sequential plans whose ``wire_version`` is not 3, and e-BH-selected
    asymptotic registrations without ``asymptotic_family`` before validation.
    The immutable context retains JSON numeric provenance without parsing twice.
    ``metric_types`` maps metric names to their declared types, for a stored plan whose methods
    predate ``conversion_inference``.
    """
    try:
        raw = json.loads(payload, object_pairs_hook=_reject_duplicate_pairs)
    except WireFormatError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        _raise("wire.payload.invalid", f"invalid compiled decision plan JSON: {exc}")
    if not isinstance(raw, Mapping):
        _raise("wire.payload.invalid", "compiled decision plan JSON must be an object")
    return _decode_plan(raw, json_input=True, metric_types=metric_types)


def _legacy_prior_exclusion_metrics(payload: str) -> frozenset[str]:
    """Return secondaries whose absent wire membership used the legacy prior exclusion."""
    try:
        raw = json.loads(payload, object_pairs_hook=_reject_duplicate_pairs)
    except WireFormatError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        _raise("wire.payload.invalid", f"invalid compiled decision plan JSON: {exc}")
    if not isinstance(raw, Mapping):
        _raise("wire.payload.invalid", "compiled decision plan JSON must be an object")
    procedures = raw.get("procedures")
    if not isinstance(procedures, Mapping):
        return frozenset()
    return frozenset(
        name
        for name, procedure in procedures.items()
        if isinstance(name, str)
        and isinstance(procedure, Mapping)
        and procedure.get("role") == "secondary"
        and procedure.get("prior") is not None
        and isinstance(procedure.get("family"), Mapping)
        and "member" not in procedure["family"]
        and isinstance(procedure["family"].get("family"), Mapping)
        and procedure["family"]["family"].get("kind") == "multiplicity"
    )


__all__ = [
    "WireAlwaysValid",
    "WireAsymptoticMean",
    "WireCompiledDecisionPlan",
    "WireContrastProcedure",
    "WireFamilyMembership",
    "WireFixedInference",
    "WireMethod",
    "WireMultiplicityFamily",
    "WireNoFamily",
    "WireProcedure",
    "WireRelativeArmProcedure",
    "WireAbsoluteArmProcedure",
    "WireViewPolicies",
    "compiled_plan_from_dict",
    "compiled_plan_from_dto",
    "compiled_plan_from_json",
    "compiled_plan_to_dict",
    "compiled_plan_to_dto",
    "compiled_plan_to_json",
    "plan_binding_version",
]
