"""Fixed-look interaction contrasts in a frozen cross-pair family."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from fractions import Fraction
from itertools import batched

from increment._interaction_capture import PairInferenceInput, _pair_inference_input
from increment._interaction_types import CapturedCombinationCells
from increment._overlap_evidence import OverlapCellValue
from increment._overlap_refusals import NUMERIC_RANGE, SCAN_INVALID
from increment.errors import CodedError, refuse
from increment.estimation._tails import student_t_isf, two_sided_critical_value
from increment.estimation.overlap import (
    _availability,
    _cell_groups,
    _delivery_conflicts,
    _exact_point,
    _ExactWeights,
    _factor_weights,
    _float_weights,
    _member_tail,
    _reasons,
    _required_cells,
    _rounded,
    _simultaneous_interval,
    _welch,
)
from increment.estimation.results import _fraction_endpoint, _quadratic_intervals
from increment.semantics.interaction_scan import (
    SCAN_CONTRASTS,
    CombinationCell,
    CombinationKind,
    CombinationReason,
    CombinationResult,
    CombinationRow,
    ConfiguredSetKey,
    InteractionCombination,
    InteractionScan,
    InteractionScanPlan,
    ObservedInventory,
    PairDetail,
    PairInput,
    ScanCapture,
    ScanCellCounts,
    ScanCoverage,
    ScanDecision,
    ScanMemberKey,
    ScanReason,
    ScanRow,
    UnavailablePair,
)
from increment.semantics.overlap import CONTRAST_IDS

__all__ = ["evaluate_combinations", "evaluate_interaction_scan", "retain_relative_rows"]

_FOCAL_INDICES = {
    "A": tuple(CONTRAST_IDS.index(key) for key in ("a_given_b_off", "a_given_b_on", "interaction")),
    "B": tuple(CONTRAST_IDS.index(key) for key in ("b_given_a_off", "b_given_a_on", "interaction")),
}
_INTERVAL_REFUSALS = frozenset((NUMERIC_RANGE.code, "estimation.tails.unresolvable"))


def _unavailable_row(
    key: ScanMemberKey,
    reasons: tuple[ScanReason, ...],
    *,
    cells: tuple[ScanCellCounts, ...] = (),
    evidence_sha256: str | None = None,
) -> ScanRow:
    return ScanRow(
        key=key,
        estimate=None,
        se=None,
        df=None,
        lower=None,
        upper=None,
        availability="unavailable",
        reasons=reasons,
        cells=cells,
        evidence_sha256=evidence_sha256,
        decision=None,
    )


def _contrast(
    key: ScanMemberKey,
    group: tuple[OverlapCellValue, ...],
    exact_weights: _ExactWeights,
    *,
    target_count: int,
    tail: float | None,
    evidence_sha256: str,
) -> ScanRow:
    support = _required_cells(exact_weights, group)
    counts = tuple(
        ScanCellCounts(
            cell=cell.cell,
            n_assigned=cell.n_assigned,
            n_observed=cell.n_observed,
            n_missing=cell.n_missing,
            n_pending=cell.n_pending,
        )
        for cell in support
    )
    raw_reasons = _reasons(support, target_count=target_count, claimed=tail is not None)
    availability = _availability(raw_reasons, claimed=tail is not None)
    reasons = tuple(ScanReason(code=code, cell=cell) for cell, code in raw_reasons)
    if availability == "unavailable":
        return _unavailable_row(key, reasons, cells=counts, evidence_sha256=evidence_sha256)

    weights = _float_weights(exact_weights)
    try:
        exact_estimate = _exact_point(group, exact_weights)
        estimate = _rounded(exact_estimate, metric=key.metric, quantity="estimate")
    except CodedError as exc:
        if exc.code != NUMERIC_RANGE.code:
            raise
        return _unavailable_row(
            key,
            (*reasons, ScanReason(code=exc.code)),
            cells=counts,
            evidence_sha256=evidence_sha256,
        )

    se = df = lower = upper = None
    decision: ScanDecision | None = None
    if availability != "point_only":
        se, df = _welch(weights, group)
        if tail is None:
            reasons = (*reasons, ScanReason(code="incomplete_inventory"))
        else:
            try:
                lower, upper = _simultaneous_interval(
                    exact_estimate, se, df, tail=tail, metric=key.metric
                )
            except CodedError as exc:
                if exc.code not in _INTERVAL_REFUSALS:
                    raise
                availability = "descriptive"
                reasons = (*reasons, ScanReason(code=exc.code))
            else:
                if availability == "decided":
                    decision = "detected" if lower > 0.0 or upper < 0.0 else "none_detected"

    return ScanRow(
        key=key,
        estimate=estimate,
        se=se,
        df=df,
        lower=lower,
        upper=upper,
        availability=availability,
        reasons=reasons,
        cells=counts,
        evidence_sha256=evidence_sha256,
        decision=decision,
    )


def _relative_unavailable(row: ScanRow, *reasons: ScanReason) -> ScanRow:
    return _unavailable_row(
        row.key,
        tuple(dict.fromkeys((*row.reasons, *reasons))),
        cells=row.cells,
        evidence_sha256=row.evidence_sha256,
    )


def _relative_result(
    row: ScanRow, estimate: float, lower: float | None = None, upper: float | None = None
) -> ScanRow:
    decision = None
    if row.availability == "decided" and lower is not None and upper is not None:
        decision = "detected" if lower > 0.0 or upper < 0.0 else "none_detected"
    return row.model_copy(
        update={
            "estimate": estimate,
            "lower": lower,
            "upper": upper,
            "se": None,
            "df": None,
            "decision": decision,
        }
    )


def _relative_effect(
    row: ScanRow,
    control: OverlapCellValue | None,
    treated: OverlapCellValue | None,
    *,
    tail: float | None,
) -> tuple[ScanRow, Fraction | None]:
    if row.estimate is None:
        return row, None
    if control is None or control.anchor is None:
        return _relative_unavailable(row, ScanReason(code="relative_moments_unavailable")), None
    baseline = control.mean_fraction()
    if baseline <= 0:
        reason = ScanReason(code="relative_baseline_nonpositive", cell=control.cell)
        return _relative_unavailable(row, reason), None
    if treated is None or treated.anchor is None:
        return _relative_unavailable(row, ScanReason(code="relative_moments_unavailable")), None
    effect = treated.mean_fraction() - baseline
    lift = effect / baseline
    try:
        estimate = _rounded(lift, metric=row.key.metric, quantity="relative_lift")
        if not tail or row.lower is None or control.m2 is None or treated.m2 is None:
            return _relative_result(row, estimate), lift
        nc, nt = control.n_observed, treated.n_observed
        critical = two_sided_critical_value(
            student_t_isf, 2.0 * tail, min(nc, nt) - 1, what="relative interaction interval"
        )
        squared = Fraction(critical) ** 2
        vc = squared * Fraction(control.m2) / (nc * (nc - 1))
        vt = squared * Fraction(treated.m2) / (nt * (nt - 1))
        # Invert (effect - lift * baseline)^2 <= q² Var(treated - (1 + lift) * control).
        a = baseline**2 - vc
        if a <= 0:
            reason = ScanReason(code="relative_baseline_uncertain", cell=control.cell)
            return _relative_unavailable(row, reason), None
        ((lower, upper),) = _quadratic_intervals(
            a, -2 * (effect * baseline + vc), effect**2 - vc - vt
        )
    except ArithmeticError:
        return _relative_unavailable(row, ScanReason(code=NUMERIC_RANGE.code)), None
    except CodedError as exc:
        if exc.code not in _INTERVAL_REFUSALS:
            raise
        return _relative_unavailable(row, ScanReason(code=exc.code)), None
    return _relative_result(row, estimate, lower, upper), lift


def _relative_difference(
    row: ScanRow, off_fit: tuple[ScanRow, Fraction | None], on_fit: tuple[ScanRow, Fraction | None]
) -> ScanRow:
    off, off_lift = off_fit
    on, on_lift = on_fit
    if row.estimate is None or off_lift is None or on_lift is None:
        return _relative_unavailable(row, *off.reasons, *on.reasons)
    lower = upper = None
    try:
        estimate = _rounded(
            on_lift - off_lift,
            metric=row.key.metric,
            quantity="relative_interaction",
        )
        # Either simultaneous simple-effect interval missing means no bound on their difference.
        if (
            row.lower is not None
            and on.lower is not None
            and on.upper is not None
            and off.lower is not None
            and off.upper is not None
        ):
            lower = _fraction_endpoint(Fraction(on.lower) - Fraction(off.upper), upper=False)
            upper = _fraction_endpoint(Fraction(on.upper) - Fraction(off.lower), upper=True)
    except ArithmeticError:
        return _relative_unavailable(row, ScanReason(code=NUMERIC_RANGE.code))
    except CodedError as exc:
        if exc.code != NUMERIC_RANGE.code:
            raise
        return _relative_unavailable(row, ScanReason(code=exc.code))
    return _relative_result(row, estimate, lower, upper)


def _relative_interaction_rows(scan: InteractionScan, metric: str) -> tuple[ScanRow, ...]:
    """Project adjusted simple lifts to their difference, separately from the absolute view."""
    rows = (row for row in scan.rows if row.key.metric == metric)
    members = scan.plan.adjustment_size
    tail = (
        _member_tail(scan.plan.scope.alpha, members)
        if scan.coverage == "complete" and members
        else None
    )
    result = []
    for detail, (off, on, direct) in zip(
        scan.details, batched(rows, len(SCAN_CONTRASTS)), strict=True
    ):
        cells = {cell.cell: cell for cell in detail.cells if cell.metric == metric}
        off_treated, on_control = ("01", "10") if detail.focal_side == "B" else ("10", "01")
        off_fit = _relative_effect(off, cells.get("00"), cells.get(off_treated), tail=tail)
        on_fit = _relative_effect(on, cells.get(on_control), cells.get("11"), tail=tail)
        result.extend((off_fit[0], on_fit[0], _relative_difference(direct, off_fit, on_fit)))
    return tuple(result)


def retain_relative_rows(scan: InteractionScan) -> InteractionScan:
    """Compute relative comparisons once, preserving the absolute rows' order."""
    if scan.relative_rows or not scan.rows:
        return scan
    projected = {
        row.key: row
        for metric in scan.plan.metrics
        for row in _relative_interaction_rows(scan, metric.name)
    }
    return scan.model_copy(update={"relative_rows": tuple(projected[row.key] for row in scan.rows)})


def _detail(pair: PairInput, data: PairInferenceInput | None) -> PairDetail:
    value = pair.value
    if isinstance(value, UnavailablePair):
        return PairDetail(
            candidate=pair.candidate,
            status="unavailable",
            reasons=value.reasons,
            focal_side=None,
            evidence=None,
            eligibility_counts=None,
            gate_counts=None,
            delivery_counts=(),
            cells=(),
        )

    assert data is not None
    return PairDetail(
        candidate=pair.candidate,
        status="captured",
        reasons=(ScanReason(code="delivery_conflicts"),)
        if _delivery_conflicts(data.delivery_counts)
        else (),
        focal_side=data.focal_side,
        evidence=data.reference,
        eligibility_counts=data.eligibility_counts,
        gate_counts=data.gate_counts,
        delivery_counts=data.delivery_counts,
        cells=data.cells,
    )


def _pair_rows(
    pair: PairInput,
    plan: InteractionScanPlan,
    detail: PairDetail,
    data: PairInferenceInput | None,
    *,
    tail: float | None,
) -> Iterator[ScanRow]:
    value = pair.value
    digest = detail.evidence.evidence_sha256 if detail.evidence is not None else None
    if isinstance(value, UnavailablePair) or pair.candidate.reasons:
        acquisition_reasons = value.reasons if isinstance(value, UnavailablePair) else ()
        pair_reasons = tuple(dict.fromkeys((*pair.candidate.reasons, *acquisition_reasons)))
        for metric in plan.metrics:
            for contrast in SCAN_CONTRASTS:
                key = ScanMemberKey(pair=pair.candidate.key, metric=metric.name, contrast=contrast)
                yield _unavailable_row(key, pair_reasons, evidence_sha256=digest)
        return

    assert data is not None
    assert digest is not None
    groups = {group[0].metric: group for group in _cell_groups(data.cells)}
    issues = {issue.metric: issue.reasons for issue in data.metric_issues}
    weights = _factor_weights(data.a, data.b)
    indices = _FOCAL_INDICES[data.focal_side]
    for metric in plan.metrics:
        group = groups.get(metric.name)
        reasons = issues.get(metric.name, ())
        for contrast, index in zip(SCAN_CONTRASTS, indices, strict=True):
            key = ScanMemberKey(pair=pair.candidate.key, metric=metric.name, contrast=contrast)
            if reasons or group is None:
                yield _unavailable_row(
                    key, reasons or (ScanReason(code="metric_missing"),), evidence_sha256=digest
                )
            else:
                yield _contrast(
                    key,
                    group,
                    weights[index],
                    target_count=data.target_count,
                    tail=tail,
                    evidence_sha256=digest,
                )


def evaluate_interaction_scan(capture: ScanCapture) -> InteractionScan:
    """Estimate the focal simple effects and their difference from qualified pairs.

    The contrast is a signed sum of four as-assigned group means, with zero
    weight on groups irrelevant to a simple effect. Independent units within
    each pair give a diagonal covariance of those means. The intervals use
    the Welch–Satterthwaite approximation and two tails per planned slot,
    including unavailable slots. Bonferroni does not require independent pairs.
    Neither the intervals nor the support floors certify the assignment law.
    """
    if not isinstance(capture, ScanCapture):
        refuse(SCAN_INVALID, field="capture", reason="typed_capture_required")
    plan = capture.plan
    members = plan.adjustment_size
    tail = (
        _member_tail(plan.scope.alpha, members)
        if capture.coverage == "complete" and members
        else None
    )
    details = []
    rows = []
    for pair in capture.pairs:
        data = _pair_inference_input(pair)
        detail = _detail(pair, data)
        details.append(detail)
        rows.extend(_pair_rows(pair, plan, detail, data, tail=tail))
    scan = InteractionScan(
        plan=plan,
        capture_id=capture.capture_id,
        observed_inventory=capture.observed_inventory,
        coverage=capture.coverage,
        rows=tuple(rows),
        details=tuple(details),
    )
    return retain_relative_rows(scan)


def _combination_support(
    cells: tuple[CombinationCell, ...], kind: CombinationKind, assignment: str | None
) -> tuple[CombinationCell, ...]:
    if kind == "effect":
        return tuple(cell for cell in cells if cell.cell[1:] == assignment)
    if kind == "change":
        return cells
    fixed = "1" if kind == "with" else "0"
    return tuple(cell for cell in cells if cell.cell.endswith(fixed))


def _combination_fit(
    cells: tuple[CombinationCell, ...],
    kind: CombinationKind,
    assignment: str | None,
    *,
    target_count: int,
    tail: float | None,
    unverified_reason: str | None,
    unavailable_reasons: tuple[CombinationReason, ...] = (),
) -> CombinationRow:
    if not cells:
        return CombinationRow(
            kind,
            assignment,
            reasons=unavailable_reasons or (CombinationReason("joint_feed_missing"),),
        )
    support = _combination_support(cells, kind, assignment)
    relevant = tuple(
        reason
        for reason in unavailable_reasons
        if reason.cell is None or any(cell.cell == reason.cell for cell in support)
    )
    raw = _reasons(support, target_count=target_count, claimed=tail is not None)
    availability = _availability(raw, claimed=tail is not None)
    reasons = tuple(
        dict.fromkeys((*relevant, *(CombinationReason(code, key) for key, code in raw)))
    )
    # Delivery noncompliance does not invalidate the randomized as-assigned contrast.
    if (
        any(reason.code != "delivery_conflicts" for reason in relevant)
        or availability == "unavailable"
    ):
        return CombinationRow(kind, assignment, reasons=reasons)
    if unverified_reason is not None:
        reasons += (CombinationReason(unverified_reason),)
    half = len(support) // 2
    # Pair the two focal settings. The other varied factors determine the sign.
    end = None if kind == "change" else -1
    signs = tuple(
        (-1) ** cell.cell[1:end].count("0") if kind != "effect" else 1 for cell in support[:half]
    )
    exact = (*(-sign for sign in signs), *signs)
    weights = tuple(map(float, exact))
    metric = support[0].metric
    try:
        exact_estimate = _exact_point(support, exact)
        estimate = _rounded(exact_estimate, metric=metric, quantity="estimate")
    except CodedError as exc:
        if exc.code != NUMERIC_RANGE.code:
            raise
        return CombinationRow(kind, assignment, reasons=(*reasons, CombinationReason(exc.code)))
    lower = upper = None
    decision: ScanDecision | None = None
    if tail and availability != "point_only":
        try:
            se, df = _welch(weights, support)
            lower, upper = _simultaneous_interval(exact_estimate, se, df, tail=tail, metric=metric)
        except CodedError as exc:
            if exc.code not in _INTERVAL_REFUSALS:
                raise
            availability = "descriptive"
            reasons += (CombinationReason(exc.code),)
        else:
            if availability == "decided":
                decision = "detected" if lower > 0 or upper < 0 else "none_detected"
    return CombinationRow(kind, assignment, estimate, lower, upper, availability, reasons, decision)


def _combination_results(
    plan: InteractionScanPlan,
    captured: Mapping[InteractionCombination | ConfiguredSetKey, tuple[CombinationCell, ...]],
    *,
    issues: Mapping[InteractionCombination | ConfiguredSetKey, tuple[CombinationReason, ...]],
    reason: str | None,
) -> tuple[CombinationResult, ...]:
    """Fit one fixed family from bounded cells, independent of its declaration basis."""
    if captured.keys() - set(plan.combinations):
        refuse(SCAN_INVALID, field="combination_feeds", reason="unknown_combination")
    if not plan.combinations:
        return ()
    family_size = plan.combination_family_size
    tail = _member_tail(plan.scope.alpha, family_size) if reason is None else None
    if tail == 0.0:
        tail, reason = None, "estimation.tails.unresolvable"
    results = []
    for declared in plan.combinations:
        by_metric = {}
        cells = captured.get(declared)
        assignments = declared.assignments
        if cells is not None:
            by_metric = {(cell.metric, cell.cell): cell for cell in cells}
            expected = {(metric.name, bits) for metric in plan.metrics for bits in assignments}
            if by_metric.keys() != expected or len(by_metric) != len(cells):
                refuse(
                    SCAN_INVALID, field="combination_cells", reason="incomplete_or_duplicate_cells"
                )
        for metric in plan.metrics:
            group = tuple(by_metric[metric.name, bits] for bits in assignments) if by_metric else ()
            for cell in group:
                cell.validate_metric_kind(binary=metric.kind == "binary_mean")
            target_count = sum(cell.n_assigned for cell in group)
            rows = tuple(
                _combination_fit(
                    group,
                    kind,
                    assignment,
                    target_count=target_count,
                    tail=tail,
                    unverified_reason=reason,
                    unavailable_reasons=issues.get(declared, ()),
                )
                for kind, assignment in declared.contrasts
            )
            results.append(CombinationResult(declared, metric, rows, group, family_size))
    return tuple(results)


def _configured_combination_issues(
    plan: InteractionScanPlan,
) -> dict[InteractionCombination | ConfiguredSetKey, tuple[CombinationReason, ...]]:
    family = plan.configured_family
    if family is None:
        refuse(SCAN_INVALID, field="configured_family", reason="configured_family_required")
    declarations = set(plan.combinations)
    return {
        item.declaration: tuple(
            CombinationReason(reason.code, reason.cell) for reason in item.reasons
        )
        for item in family.set_studies
        if item.declaration in declarations
    }


def _configured_combination_coverage(
    plan: InteractionScanPlan,
    coverage: ScanCoverage,
    observed: ObservedInventory | None,
) -> str | None:
    if observed is not None:
        plan.scope.require_cutoff(observed.cutoff)
    if (
        coverage != "complete"
        or plan.roster_coverage != "complete"
        or observed is None
        or observed.coverage_for(plan.scope) != "complete"
        or not plan.matches_observed_roster(observed)
    ):
        return "incomplete_inventory"
    return None


def _evaluate_configured_combinations(
    plan: InteractionScanPlan,
    captured: tuple[CapturedCombinationCells, ...],
    *,
    coverage: ScanCoverage,
    observed: ObservedInventory | None,
) -> tuple[CombinationResult, ...]:
    """Evaluate explicit configured sets without a prospective launch registration.

    Each setting is a difference of its two focal means. Higher-order rows
    use the signed inclusion–exclusion contrast of the required cell means.
    Independent-unit variances and Welch degrees of freedom use those same
    supports; every requested row reserves its separate combination tail.
    The approximation and assignment assumptions are those of the pair fit.
    """
    issues = _configured_combination_issues(plan)
    family = plan.configured_family
    assert family is not None
    descriptors = {
        item.declaration: item for item in family.set_studies if item.declaration in issues
    }
    cells = {}
    seen: set[InteractionCombination | ConfiguredSetKey] = set()
    for item in captured:
        if not isinstance(item, CapturedCombinationCells):
            refuse(SCAN_INVALID, field="combination_cells", reason="typed_capture_required")
        declaration = item.declaration
        descriptor = descriptors.get(declaration)
        if descriptor is None:
            refuse(SCAN_INVALID, field="combination_cells", reason="unknown_combination")
        if declaration in seen:
            refuse(SCAN_INVALID, field="combination_cells", reason="duplicate_combination")
        seen.add(declaration)
        study = descriptor.study
        if study is None:
            if item.study_sha256 is not None or item.cells or not item.reasons:
                refuse(SCAN_INVALID, field="combination_cells", reason="unavailable_study_mismatch")
        elif item.study_sha256 != study.study_sha256:
            refuse(SCAN_INVALID, field="combination_cells", reason="study_mismatch")
        elif not item.cells and not item.reasons:
            refuse(SCAN_INVALID, field="combination_cells", reason="missing_cell")
        if item.cells:
            cells[declaration] = item.cells
        issues[declaration] = tuple(dict.fromkeys((*issues[declaration], *item.reasons)))
    return _combination_results(
        plan,
        cells,
        issues=issues,
        reason=_configured_combination_coverage(plan, coverage, observed),
    )


def evaluate_combinations(
    plan: InteractionScanPlan,
    captured: Mapping[InteractionCombination | ConfiguredSetKey, tuple[CombinationCell, ...]],
    *,
    coverage: ScanCoverage,
    observed: ObservedInventory | None,
) -> tuple[CombinationResult, ...]:
    """Estimate every declared row, keeping unavailable comparisons in its family."""
    if plan.configured_family is not None:
        return _combination_results(
            plan,
            captured,
            issues=_configured_combination_issues(plan),
            reason=_configured_combination_coverage(plan, coverage, observed),
        )
    registration = plan.combination_registration
    if captured.keys() - set(plan.combinations):
        refuse(SCAN_INVALID, field="combination_feeds", reason="unknown_combination")
    if registration is None:
        return ()
    if observed is not None:
        plan.scope.require_cutoff(observed.cutoff)
    reason = None
    if coverage != "complete" or plan.roster_coverage != "complete":
        reason = "incomplete_inventory"
    elif (
        observed is None or observed.combination_registration_sha256 != registration.registration_id
    ):
        reason = "joint_registration_unverified"
    elif observed.coverage_for(plan.scope) != "complete" or not plan.matches_observed_roster(
        observed
    ):
        reason = "incomplete_inventory"
    return _combination_results(plan, captured, issues={}, reason=reason)
