from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, cast

from increment._multiplicity import registered_cell, registered_member_cell
from increment.errors import CodedError
from increment.kernel.contracts import CompiledPlanBinding, Registration, contract_hash
from increment.kernel.ports import RunHandlePort, RunRecord
from increment.kernel.program_refusals import refuse_store
from increment.result_envelope import ComponentStatus, combine_family_evidence, family_evidence

if TYPE_CHECKING:
    from increment.estimation.results import LiftEstimate


@dataclass(frozen=True, slots=True)
class Verdict:
    identity_hash: str
    role: str | None
    status: Literal["reject", "retain", "not_evaluated"]
    discovery: bool | None
    reason_codes: tuple[str, ...]
    family_id: str | None
    membership: Literal["member", "nonmember"]
    direction: Literal["favorable", "adverse", "not_established", "unspecified"] | None = None


def _direction(
    side: Literal["greater", "less", "split"] | None, favorable_side: str | None
) -> Literal["favorable", "adverse", "not_established", "unspecified"] | None:
    """Orient a rejection against the favorable side its compiled procedure records."""
    if side is None:
        return None
    if favorable_side is None:
        return "unspecified"
    if side == "split":
        return "not_established"
    return "favorable" if side == favorable_side else "adverse"


@dataclass(frozen=True, slots=True)
class FamilyVerdict:
    family_id: str
    source_snapshot_id: str
    analysis_population: str
    procedure: str
    members: tuple[Verdict, ...]
    status: Literal["reject", "retain", "not_evaluated"]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProgramVerdict:
    status: Literal["pass", "block", "not_evaluated"]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Decisions:
    cells: tuple[Verdict, ...]
    families: tuple[FamilyVerdict, ...]
    program: ProgramVerdict
    registration_hash: str
    run_id: str


def _integrity_by_scope(metadata: object, source_id: str | None) -> tuple[str, ...]:
    scope = getattr(metadata, "scope", None)
    source = (
        getattr(scope, "by_source", {}).get(source_id)
        if scope is not None and source_id is not None
        else None
    )
    if source is None:
        return ("integrity.unknown",)
    matches = [item for item in source.integrity if item.analysis_population == "assigned"]
    if not matches:
        return ("integrity.unknown",)
    bad = tuple(
        sorted({item.status.value for item in matches if item.status.value != "not_rejected"})
    )
    return tuple(f"integrity.{status}" for status in bad)


class _DecisionPlan(Protocol):
    alpha: float
    inference: Any
    procedures: Mapping[str, Any]


def _validated_plan(
    run: RunRecord,
    registration: Registration,
    plan: object | None,
) -> _DecisionPlan:
    if run.decision_plan is not None:
        bound_plan = run.decision_plan.validate(registration)
        if plan is not None and (
            CompiledPlanBinding.from_plan(registration, plan).canonical_payload()
            != run.decision_plan.canonical_payload()
        ):
            refuse_store(
                "store.decision.reference_invalid",
                "Supplied plan differs from the run's bound compiled plan",
                run_id=run.run_id,
            )
        return cast(_DecisionPlan, bound_plan)

    reason = run.decision_plan_unavailable_reason
    model_dump = getattr(plan, "model_dump", None)
    contrast = hasattr(plan, "study") and hasattr(plan, "procedures") and callable(model_dump)
    if reason == "wire.procedure.contrast_context" or (reason is None and contrast):
        # A switchback run keeps no portable plan; the contrast context its run supplies
        # must be the one the registration names.
        matches = (
            contrast
            and callable(model_dump)
            and registration.registration_hash
            == contract_hash("registration", model_dump(mode="json"))
        )
    else:
        matches = (
            reason == "wire.procedure.runtime_method"
            and plan is not None
            and registration.matches(plan)
        )
    if not matches:
        refuse_store(
            "store.decision.reference_invalid",
            "Run has no bound compiled decision plan",
            run_id=run.run_id,
        )
    return cast(_DecisionPlan, plan)


def _scope_blocked(result: Any) -> bool:
    """Whether the unavailable measurements a result's scope record names block its test.

    A metric split by arm is blocked only for the arms its scope record names. Any other
    unavailable metric blocks each of its rows.
    """
    context = result.decision_scope_reason_context or {}
    arm_missing = {tuple(pair) for pair in context.get("unavailable_comparisons", ())}
    if any(metric == result.metric for metric, _ in arm_missing):
        return (result.metric, result.treatment_group) in arm_missing
    return result.metric in context.get("unavailable_metrics", ())


def _selection_level(plan: _DecisionPlan, family: Any) -> float | Fraction | None:
    """The level a family's selection runs at, or None when none is declared.

    A registered whole-window or breakout e-BH family runs at the exact rational ``q`` of its
    population registration. The display float on the family is that ``q`` rounded, and the
    rounding can cross a selection boundary. As-of families, other procedures, and populations
    without a registration keep their declared float level.
    """
    multiplicity = family.family
    if multiplicity is None or multiplicity.q is None:
        return None
    if multiplicity.correction != "e_bh" or family.view not in {"run", "breakout"}:
        return multiplicity.q
    if not family.members:
        return multiplicity.q
    registration = _family_registration(plan, family)
    return multiplicity.q if registration is None else registration.q


def family_alpha_budget(plan: _DecisionPlan, family: Any, procedure: str) -> float:
    """The alpha a family spends, derived from its bound compiled plan alone.

    Benjamini-Hochberg and e-BH families spend the level their selection runs at, the
    family's ``q``. A Bonferroni family spends, in order: its registration's own
    allocation (``q`` when asymptotic, otherwise the sum of the registered cell
    allocations its members occupy); the plan's alpha for a breakout, which the
    eligible-cell split divides per cell; the procedure's alpha for a primary or
    exploratory metric, and the plan's alpha for a secondary one. No family falls
    back to a fixed level.
    """
    multiplicity = family.family
    if procedure in {"bh", "e_bh"}:
        if multiplicity is None or multiplicity.q is None:
            _refuse_undeclared_budget(family)
        return float(multiplicity.q)
    if procedure != "bonferroni" or multiplicity is None or not family.members:
        _refuse_undeclared_budget(family)
    registration = _family_registration(plan, family)
    if registration is not None:
        if multiplicity.validity_regime == "asymptotic_sequential":
            return float(multiplicity.q)
        members = {registered_member_cell(member) for member in family.members}
        allocations = [
            cell.alpha for cell in registration.roster if registered_cell(cell) in members
        ]
        if not allocations:
            _refuse_undeclared_budget(family)
        return float(sum(allocations))
    if family.view == "breakout":
        return float(plan.alpha)
    cell_procedure = plan.procedures[family.members[0].metric]
    if cell_procedure.role == "secondary":
        return float(plan.alpha)
    return float(cell_procedure.alpha)


def _family_registration(plan: _DecisionPlan, family: Any) -> Any:
    """The registration a family's population carries, read from the plan's inference.

    Every procedure shares the plan's inference, and a registered uptake cell has no procedure
    of its own, so the registration is not looked up by metric.
    """
    if str(family.analysis_population) == "triggered":
        return getattr(plan.inference, "triggered_registration", None)
    return getattr(plan.inference, "registration", None)


def _refuse_undeclared_budget(family: Any) -> NoReturn:
    refuse_store(
        "store.decision.reference_invalid",
        "Decision family alpha budget is not declared by its bound compiled plan",
        family_id=family.family_id,
    )


def _contrast_verdict(cell: Any, procedures: Mapping[str, Any]) -> Verdict:
    from importlib import import_module

    payload = cell.row_payload
    data = None if payload is None else payload.get("data")
    if not isinstance(data, Mapping):
        refuse_store(
            "store.decision.reference_invalid",
            "Contrast result payload is unavailable",
            run_id=cell.provenance.run_id,
        )
    result_type = cast(Any, import_module("increment.estimation.contrast_results")).ContrastResult
    result = result_type.model_validate(data)
    procedure = procedures.get(cell.identity.key.metric)
    if procedure is None or (
        result.metric != procedure.metric
        or result.role != procedure.role
        or result.alternative != procedure.alternative
        or result.null_abs != procedure.null_abs
        or result.alpha != procedure.alpha
        or result.forecast_column != procedure.forecast_column
        or result.reference_spec != procedure.reference
    ):
        refuse_store(
            "store.decision.reference_invalid",
            "Contrast result differs from its registered decision procedure",
            run_id=cell.provenance.run_id,
        )
    contrast = import_module("increment.estimation.contrast")
    available = contrast.contrast_evidence_available(result)
    # An unavailable measurement on another metric or another arm cannot alter this test.
    context = result.decision_scope_reason_context or {}
    in_scope = result.decision_scope_complete is not False or (
        result.decision_scope_reason_code == "readout.scope.decision_incomplete"
        and bool(context.get("unavailable_metrics"))
        and not _scope_blocked(result)
    )
    status: Literal["reject", "retain", "not_evaluated"] = (
        "not_evaluated"
        if not available or not in_scope
        else "reject"
        if contrast.contrast_stat_sig(result)
        else "retain"
    )
    reason_codes = (
        (result.failure_code,)
        if result.failure_code is not None
        else (result.decision_scope_reason_code or "decision.scope.incomplete",)
        if not in_scope
        else ("evidence.p_value.unavailable",)
        if not available
        else ()
    )
    side = contrast.contrast_rejection_side(result) if status == "reject" else None
    return Verdict(
        cell.identity.hash(),
        str(getattr(procedure.role, "value", procedure.role)),
        status,
        None,
        reason_codes,
        None,
        "nonmember",
        _direction(side, procedure.favorable_side),
    )


def _special_verdict(cell: Any, procedures: Mapping[str, Any]) -> Verdict | None:
    if cell.identity.key.kind == "contrast":
        return _contrast_verdict(cell, procedures)
    return None


def _scope_verdict(cell: Any, procedures: Mapping[str, Any]) -> Verdict | None:
    key = cell.identity.key
    scope = cell.identity.scope
    if scope is not None and scope.view in {"daily", "asof", "breakout"}:
        reason = "decision.not_evaluated.monitoring_view"
    elif key.estimand == "compliance":
        reason = "decision.not_evaluated.monitoring_view"
    elif key.method_role != "decision":
        reason = "decision.not_evaluated.exploratory_view"
    elif key.metric not in procedures:
        reason = "decision.not_evaluated.exploratory_view"
    else:
        return None

    payload = cell.row_payload
    data = None if payload is None else payload.get("data")
    role = key.method_role
    if isinstance(data, Mapping) and "role" in data:
        role = data["role"]
    elif cell.row_kind == "lift_estimate":
        retained = cell.components["sampling"][1]
        if retained is not None and "role" in retained.fields:
            role = retained.fields["role"]
    role = getattr(role, "value", role)
    return Verdict(
        cell.identity.hash(),
        None if role is None else str(role),
        "not_evaluated",
        None,
        (reason,),
        None if cell.family is None else cell.family.family_id,
        "nonmember" if cell.family is None else "member",
    )


def _validated_envelope(run: RunRecord, handle: RunHandlePort) -> Any:
    envelope = handle.envelope()
    if tuple(cell.identity.hash() for cell in envelope.cells) != tuple(
        cell.identity.hash() for cell in run.cells
    ):
        refuse_store(
            "store.run.roster_mismatch",
            "Run handle envelope differs from its pinned manifest",
            run_id=run.run_id,
        )
    if any(
        cell.identity.experiment_id != run.experiment_id
        or cell.identity.analysis_spec_hash not in run.scope_analysis_hashes
        or cell.provenance.run_id != run.run_id
        or cell.provenance.execution_identity_hash != run.execution_identity_hash
        for cell in envelope.cells
    ):
        refuse_store(
            "store.run.provenance_mismatch",
            "Run handle contains evidence outside its pinned manifest",
            run_id=run.run_id,
        )
    return envelope


def _canonical_program_key(key: Any) -> Any:
    """The key whose verdict the program gates on.

    A relative LATE row restates the additive LATE null on a different scale, so the
    program gates on the additive hypothesis alone; the relative row stays auxiliary.
    """
    if key.estimand == "late" and key.value_scale == "relative":
        return key.model_copy(update={"value_scale": "absolute"})
    return key


def _missing_decision_roles(
    metadata: Any, cells: tuple[Any, ...], procedures: Mapping[str, Any]
) -> set[str]:
    whole_window_sources = {
        cell.identity.source_snapshot_id
        for cell in cells
        if cell.identity.key.method_role == "decision"
        and cell.identity.key.estimand != "compliance"
        and (cell.identity.scope is None or cell.identity.scope.view in {"run", "switchback"})
    }
    if not whole_window_sources or metadata is None or metadata.scope is None:
        return set()

    source_ids = whole_window_sources
    decision_roles = {
        metric: str(getattr(procedure.role, "value", procedure.role))
        for metric, procedure in procedures.items()
        if str(getattr(procedure.role, "value", procedure.role)) in {"primary", "guardrail"}
    }
    cells_by_source_population: dict[tuple[str | None, str], set[str]] = {}
    for cell in cells:
        key = cell.identity.key
        if (
            key.method_role != "decision"
            or key.estimand == "compliance"
            or _canonical_program_key(key) != key
        ):
            continue
        cells_by_source_population.setdefault(
            (cell.identity.source_snapshot_id, key.analysis_population), set()
        ).add(key.metric)

    present = {(cell.identity.source_snapshot_id, cell.identity.key) for cell in cells}
    missing_roles: set[str] = set()
    decision_populations: set[tuple[str | None, str]] = set()
    for source_id in source_ids:
        source_scope = metadata.scope.by_source.get(source_id)
        source_keys = (
            source_scope.decision_cells
            if source_scope is not None
            else tuple(
                cell.identity.key for cell in cells if cell.identity.source_snapshot_id == source_id
            )
        )
        relevant_keys = tuple(
            key
            for key in source_keys
            if key.method_role == "decision"
            and key.estimand != "compliance"
            and key.metric in decision_roles
        )
        if not relevant_keys:
            relevant_keys = tuple(
                cell.identity.key
                for cell in cells
                if cell.identity.source_snapshot_id == source_id
                and cell.identity.key.method_role == "decision"
                and cell.identity.key.estimand != "compliance"
                and cell.identity.key.metric in decision_roles
            )
        decision_populations.update((source_id, key.analysis_population) for key in relevant_keys)
        if source_scope is not None:
            for key in source_scope.decision_cells:
                if (
                    key.method_role != "decision"
                    or key.estimand == "compliance"
                    or (source_id, key) in present
                ):
                    continue
                role = decision_roles.get(key.metric)
                if role is not None:
                    missing_roles.add(role)

    for source_id, population in decision_populations:
        actual_metrics = cells_by_source_population.get((source_id, population), set())
        for metric, role in decision_roles.items():
            if metric not in actual_metrics:
                missing_roles.add(role)
    return missing_roles


def _decision_integrity_reasons(
    metadata: Any,
    cells: tuple[Any, ...],
    verdicts: Mapping[tuple[str | None, str], Verdict],
) -> tuple[str, ...]:
    decision_sources = set()
    for cell in cells:
        key = cell.identity.key
        scope = cell.identity.scope
        if (
            key.method_role != "decision"
            or key.estimand == "compliance"
            or (scope is not None and scope.view not in {"run", "switchback"})
        ):
            continue
        verdict = verdicts.get((cell.identity.source_snapshot_id, cell.identity.hash()))
        if verdict is not None and verdict.role in {"primary", "guardrail"}:
            decision_sources.add(cell.identity.source_snapshot_id)
    return tuple(
        sorted(
            {
                reason
                for source_id in decision_sources
                for reason in _integrity_by_scope(metadata, source_id)
            }
        )
    )


def _unavailable_reasons(row: Any) -> list[str]:
    """Why a retained row decides nothing: its sampling reason alone, else its construction
    cause with the generic evidence code, else the generic code alone."""
    sampling = getattr(row, "sampling_reason_code", None)
    if sampling:
        return [sampling]
    cause = row.construction_cause()
    if cause is None:
        return ["decision.evidence.unavailable"]
    return [cause, "decision.evidence.unavailable"]


def _cell_evidence(
    status: ComponentStatus, row: LiftEstimate | None
) -> tuple[bool | None, list[str]]:
    """The verdict on a cell's retained row, ``None`` when the row decides nothing, and the
    reasons it decides nothing. A ``False`` verdict without a decision construction is the
    absence of a test, not a genuine non-rejection."""
    if status.state == "unavailable":
        return None, [status.code or "results.component.unavailable"]
    if row is None:
        return None, ["decision.evidence.unavailable"]
    stat = row.stat_sig()
    if row.decision_available(verdict=stat):
        return stat, []
    return None, _unavailable_reasons(row)


def decide(  # noqa: PLR0915
    handle: RunHandlePort, registration: Registration, plan: object | None = None
) -> Decisions:
    """Evaluate only the immutable evidence and manifest pinned by a RunHandle."""
    run = handle.run
    if run.registration_hash != registration.registration_hash:
        refuse_store(
            "store.decision.reference_invalid",
            "Run registration differs from decision registration",
            run_id=run.run_id,
        )
    plan = _validated_plan(run, registration, plan)
    envelope = _validated_envelope(run, handle)

    verdicts: dict[tuple[str | None, str], Verdict] = {}
    for cell in envelope.cells:
        verdict = _scope_verdict(cell, plan.procedures)
        if verdict is not None:
            verdicts[(cell.identity.source_snapshot_id, cell.identity.hash())] = verdict
            continue
        key = cell.identity.key
        procedure = plan.procedures[key.metric]
        special = _special_verdict(cell, plan.procedures)
        if special is not None:
            verdicts[(cell.identity.source_snapshot_id, cell.identity.hash())] = special
            continue

        status, retained = cell.components["sampling"]
        row = cell.retained_row() if retained is not None else None
        declared_role = getattr(procedure.role, "value", procedure.role)
        role = (
            declared_role
            if row is None or row.role is None
            else getattr(row.role, "value", row.role)
        )
        stat, reasons = _cell_evidence(status, row)
        result = "not_evaluated" if stat is None else "reject" if stat else "retain"
        family_id = None if cell.family is None else cell.family.family_id
        verdicts[(cell.identity.source_snapshot_id, cell.identity.hash())] = Verdict(
            cell.identity.hash(),
            None if role is None else str(role),
            result,
            None if row is None else row.discovery,
            tuple(reasons),
            family_id,
            "nonmember" if family_id is None else "member",
            _direction(
                row.metric_rejection_side() if row is not None and result == "reject" else None,
                procedure.favorable_side,
            ),
        )
    metadata = envelope.metadata
    families: list[FamilyVerdict] = []
    if metadata is not None and metadata.scope is not None:
        ordered_families = sorted(
            metadata.scope.families,
            key=lambda family: (
                family.source_snapshot_id,
                str(family.analysis_population),
                family.family_id,
            ),
        )
        for family in ordered_families:
            members: list[Verdict] = []
            for key in family.members:
                match = next(
                    (
                        cell
                        for cell in envelope.cells
                        if cell.identity.source_snapshot_id == family.source_snapshot_id
                        and cell.identity.key == key
                    ),
                    None,
                )
                if match is None:
                    members.append(
                        Verdict(
                            "",
                            None,
                            "not_evaluated",
                            None,
                            ("decision.family.member_missing",),
                            family.family_id,
                            "member",
                        )
                    )
                else:
                    existing = verdicts[(match.identity.source_snapshot_id, match.identity.hash())]
                    members.append(
                        replace(existing, family_id=family.family_id, membership="member")
                    )
            procedure = "none" if family.family is None else family.family.correction
            selection_failed = False
            if procedure in {"bh", "e_bh"}:
                selection_evidence = ()
                selection_level = _selection_level(plan, family)
                if selection_level is None:
                    selection_error = "decision.family.level_missing"
                    selected_hashes = None
                else:
                    matching_cells = [
                        next(
                            (
                                cell
                                for cell in envelope.cells
                                if cell.identity.source_snapshot_id == family.source_snapshot_id
                                and cell.identity.key == key
                            ),
                            None,
                        )
                        for key in family.members
                    ]
                    if any(cell is None for cell in matching_cells):
                        selection_error = "decision.family.member_missing"
                        selected_hashes = None
                    else:
                        try:
                            selection_evidence = tuple(
                                family_evidence(cell) for cell in matching_cells if cell is not None
                            )
                            selected_hashes = combine_family_evidence(
                                selection_evidence,
                                procedure=procedure,
                                level=selection_level,
                            )
                            selection_error = None
                        except CodedError as exc:
                            selected_hashes = None
                            selection_error = exc.code
                failure_codes = {
                    item.identity_hash: item.reason_code
                    for item in selection_evidence
                    if item.evidence is None and item.reason_code is not None
                }
                if selection_error is None and selected_hashes is not None:
                    # An outcome-excluded member is a non-rejection that keeps its own reason.
                    members = [
                        replace(
                            member,
                            discovery=member.identity_hash in selected_hashes,
                            reason_codes=tuple(
                                sorted(
                                    {
                                        *member.reason_codes,
                                        *(
                                            code
                                            for code in (failure_codes.get(member.identity_hash),)
                                            if code is not None
                                        ),
                                    }
                                )
                            ),
                        )
                        for member in members
                    ]
                else:
                    selection_failed = True
                    members = [
                        replace(
                            member,
                            status="not_evaluated",
                            reason_codes=tuple(
                                sorted(
                                    {
                                        *member.reason_codes,
                                        selection_error or "decision.family.unavailable",
                                        *(
                                            code
                                            for code in (failure_codes.get(member.identity_hash),)
                                            if code is not None
                                        ),
                                    }
                                )
                            ),
                        )
                        for member in members
                    ]
            elif procedure == "bonferroni":
                members = [
                    replace(member, discovery=member.status == "reject") for member in members
                ]
            family_reasons = tuple(
                sorted({code for member in members for code in member.reason_codes})
            )
            # A registered uptake member counts toward a whole-window family's size and
            # rejections, but its own cell stays a diagnostic, so its verdict does not hold
            # the family back; in a monitoring view it does, like every other member.
            evaluated = [
                member
                for key, member in zip(family.members, members, strict=True)
                if family.view != "run" or key.estimand != "compliance"
            ]
            state = (
                "not_evaluated"
                if selection_failed or any(member.status == "not_evaluated" for member in evaluated)
                else "reject"
                if (
                    any(member.status == "reject" for member in members)
                    if procedure in {"none", "bonferroni"}
                    else any(member.discovery is True for member in members)
                )
                else "retain"
            )
            families.append(
                FamilyVerdict(
                    family.family_id,
                    family.source_snapshot_id,
                    str(family.analysis_population),
                    procedure,
                    tuple(members),
                    state,
                    family_reasons,
                )
            )

    roles = {
        str(getattr(procedure.role, "value", procedure.role))
        for procedure in plan.procedures.values()
    }
    decision_hashes = {
        cell.identity.hash()
        for cell in envelope.cells
        if cell.identity.key.method_role == "decision"
        and cell.identity.key.estimand != "compliance"
        and (cell.identity.scope is None or cell.identity.scope.view in {"run", "switchback"})
    }
    # The program gates on canonical hypotheses only: a relative LATE row restates the
    # additive null, so it keeps its own verdict as an auxiliary result.
    canonical_hashes = {
        cell.identity.hash()
        for cell in envelope.cells
        if _canonical_program_key(cell.identity.key) == cell.identity.key
    }
    primary = [
        verdict
        for verdict in verdicts.values()
        if verdict.role == "primary"
        and verdict.identity_hash in decision_hashes
        and verdict.identity_hash in canonical_hashes
    ]
    # A LATE row carries no margin verdict (the margin applies to the ITT row), so it does not
    # certify a guardrail and is not evaluated for the guardrail decision.
    late_hashes = {
        cell.identity.hash() for cell in envelope.cells if cell.identity.key.estimand == "late"
    }
    guardrails = [
        verdict
        for verdict in verdicts.values()
        if verdict.role == "guardrail"
        and verdict.identity_hash in decision_hashes
        and verdict.identity_hash not in late_hashes
    ]
    missing_roles = _missing_decision_roles(metadata, envelope.cells, plan.procedures)
    integrity_reasons = _decision_integrity_reasons(metadata, envelope.cells, verdicts)
    reasons = list(integrity_reasons)
    primary_causes = {
        code for v in primary if v.status == "not_evaluated" for code in v.reason_codes
    }
    guardrail_causes = {
        code for v in guardrails if v.status == "not_evaluated" for code in v.reason_codes
    }
    if (
        "primary" not in roles
        or not primary
        or "primary" in missing_roles
        or any(v.status == "not_evaluated" for v in primary)
    ):
        program = ProgramVerdict(
            "not_evaluated",
            tuple(sorted(set(reasons) | primary_causes | {"decision.primary.not_evaluated"})),
        )
    elif primary_codes := (
        {"decision.primary.adverse" for v in primary if v.direction == "adverse"}
        | {"decision.primary.not_rejected" for v in primary if v.status == "retain"}
        | {
            "decision.primary.direction_not_established"
            for v in primary
            if v.direction == "not_established"
        }
    ):
        program = ProgramVerdict("block", tuple(sorted(set(reasons) | primary_codes)))
    elif any(v.direction == "unspecified" for v in primary):
        program = ProgramVerdict(
            "not_evaluated",
            tuple(sorted(set(reasons) | {"decision.primary.direction_unspecified"})),
        )
    elif "guardrail" in roles and (
        not guardrails
        or "guardrail" in missing_roles
        or any(v.status == "not_evaluated" for v in guardrails)
    ):
        program = ProgramVerdict(
            "not_evaluated",
            tuple(sorted(set(reasons) | guardrail_causes | {"decision.guardrail.not_evaluated"})),
        )
    elif any(
        v.status != "reject" or v.direction in ("adverse", "not_established") for v in guardrails
    ):
        program = ProgramVerdict(
            "block", tuple(sorted(set(reasons + ["decision.guardrail.not_certified"])))
        )
    elif reasons:
        program = ProgramVerdict("block", tuple(sorted(set(reasons))))
    else:
        program = ProgramVerdict("pass", ())
    return Decisions(
        tuple(verdicts.values()),
        tuple(families),
        program,
        registration.registration_hash,
        run.run_id,
    )


__all__ = ["Decisions", "FamilyVerdict", "ProgramVerdict", "Verdict", "decide"]
