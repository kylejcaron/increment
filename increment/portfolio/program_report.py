"""Describe registered experiments using their original saved sampling intervals."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from math import isfinite
from typing import TYPE_CHECKING, Literal

from increment._pin_refusals import (
    DUPLICATE_ARCHIVE,
    INVALID_CHRONOLOGY,
    NEEDS_TIME_ZONE,
    RUN_MISMATCH,
    on_or_after,
    utc_iso,
)
from increment._replication_evidence import outcomes_incomplete
from increment.errors import InvalidRequestError, raiser, refusals
from increment.portfolio.corpus import _is_paired_cell, _matches_comparison
from increment.portfolio.ledger import summarize_decisions
from increment.store import Run

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from increment.declarations import IntegrityResult
    from increment.estimation.readout_types import FamilyScope
    from increment.kernel.contracts import CellIdentity
    from increment.portfolio.corpus import EvidenceCorpus, TrialEvidence, TrialRegistration
    from increment.portfolio.ledger import DecisionRow, DecisionSummary, PortfolioExperiment
    from increment.result_envelope import ComponentStatus, ResultCell

_REFUSALS = refusals(
    InvalidRequestError,
    {
        RUN_MISMATCH.code: RUN_MISMATCH,
        INVALID_CHRONOLOGY.code: INVALID_CHRONOLOGY,
        DUPLICATE_ARCHIVE.code: DUPLICATE_ARCHIVE,
        "portfolio.program.invalid_archive": (
            "The archive entry for {experiment_id!r} needs a saved run, expected manifest,"
            " and pin time, or a reason the run is missing."
        ),
        "portfolio.program.ambiguous_cell": (
            "Experiment {experiment_id!r} has multiple assigned results for {metric!r}."
            " Use the original run with one registered result for that comparison."
        ),
        "portfolio.program.invalid_metric": "Choose a nonempty metric name for the program report.",
        "portfolio.program.invalid_replication": (
            "The replication from {original!r} to {replication!r} must link distinct"
            " experiments, name the original result and planned comparison,"
            " and declare a positive or negative sign."
        ),
        "portfolio.program.duplicate_replication": (
            "More than one prior declaration links {original!r} to {replication!r}."
            " Supply the designated declaration."
        ),
    },
)
_raise = raiser(_REFUSALS)

_Sign = Literal["positive", "negative"]
_Cohort = tuple[str, str, str, str]
_ReplicationStatus = Literal[
    "reversed",
    "sign_change_only",
    "no_sign_change",
    "original_not_in_expected_direction",
    "original_not_available_at_declaration",
    "replication_captured_before_registration",
    "unavailable",
    "source_mismatch",
    "not_comparable",
    "shared_group",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class TrialAvailability:
    """Record a manifest pin and first archive availability independently of the run."""

    experiment_id: str
    available_at: datetime
    pinned_at: datetime | None = None
    manifest_hash: str | None = None
    run: Run | None = None
    unavailable_reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplicationComparison:
    """Pin an original result and register a later comparison before it runs."""

    original_experiment_id: str
    original_cell_hash: str
    replication_experiment_id: str
    replication_metric: str
    replication_control: str
    replication_treatment: str
    expected_sign: _Sign
    available_at: datetime
    replication_alternative: Literal["two-sided", "greater", "less"] = "two-sided"


@dataclass(frozen=True, slots=True)
class ProgramEvidenceRow:
    """One eligible experiment's original additive interval or its unavailable reason."""

    experiment_id: str
    status: Literal["observed", "missing", "invalid"]
    reason_code: str | None = None
    reason: str | None = None
    reason_context: Mapping[str, object] | None = None
    registration: TrialRegistration | None = None
    identity: CellIdentity | None = None
    captured_at: datetime | None = None
    pinned_at: datetime | None = None
    available_at: datetime | None = None
    estimate: float | None = None
    standard_error: float | None = None
    lower: float | None = None
    upper: float | None = None
    confidence_level: float | None = None
    reference: str | None = None
    degrees_of_freedom: float | None = None
    sampling_population: str | None = None
    sampling_status: ComponentStatus | None = None
    family: FamilyScope | None = None
    family_discovery: bool | None = None
    family_procedure: str | None = None
    family_guarantee: str | None = None
    has_covariance: bool = False
    assignment_integrity: IntegrityResult | None = None

    @property
    def interval_width(self) -> float | None:
        """Return the width of a bounded two-sided interval, when representable."""
        if self.identity is None or self.identity.key.alternative != "two-sided":
            return None
        if self.lower is None or self.upper is None:
            return None
        width = self.upper - self.lower
        return width if isfinite(width) else None

    @property
    def point_sign(self) -> Literal["positive", "negative", "zero", "unavailable"]:
        """Return the sign of the original point estimate, regardless of precision."""
        if self.estimate is None:
            return "unavailable"
        if self.estimate > 0:
            return "positive"
        return "negative" if self.estimate < 0 else "zero"

    @property
    def direction(self) -> Literal["positive", "negative", "inconclusive", "unavailable"]:
        """Describe the sign supported by the original interval, not a new test."""
        if not self.has_qualified_inference or self.identity is None:
            return "unavailable"
        alternative = self.identity.key.alternative
        if alternative != "less" and self.lower is not None and self.lower > 0:
            return "positive"
        if alternative != "greater" and self.upper is not None and self.upper < 0:
            return "negative"
        return "inconclusive"

    @property
    def has_qualified_inference(self) -> bool:
        """Whether the saved interval can support a direction for assigned units."""
        return (
            self.status == "observed"
            and self.reason_code is None
            and self.confidence_level is not None
            and self.reference is not None
            and (self.reference != "t" or self.degrees_of_freedom is not None)
        )


@dataclass(frozen=True, slots=True)
class ReplicationResult:
    """The original and replication rows and what their prespecified comparison showed."""

    declaration: ReplicationComparison
    original: ProgramEvidenceRow
    replication: ProgramEvidenceRow
    status: _ReplicationStatus


@dataclass(frozen=True, slots=True)
class ProgramReport:
    """Original decisions and descriptive sampling evidence at a historical cutoff."""

    decisions: DecisionSummary
    metric: str
    rows: tuple[ProgramEvidenceRow, ...]
    n_observed: int
    n_missing_evidence: int
    n_invalid_evidence: int
    n_with_covariance: int
    n_qualified_inference: int
    has_independent_opposite_directions: bool
    shared_independence_groups: tuple[str, ...]
    replications: tuple[ReplicationResult, ...]

    @property
    def replication_status(self) -> Literal["no_prior_declaration", "declared_comparisons"]:
        """Distinguish an undeclared comparison from finding no reversal."""
        return "declared_comparisons" if self.replications else "no_prior_declaration"


def _checked_time(value: datetime, eid: str, event: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        _raise(
            INVALID_CHRONOLOGY.code,
            event=event,
            occurred_at=value.isoformat(),
            experiment_id=eid,
            limit=NEEDS_TIME_ZONE,
        )
    return value.astimezone(UTC)


def _visible_archives(
    archives: Sequence[TrialAvailability], roster: dict[str, DecisionRow], cutoff: datetime
) -> dict[str, TrialAvailability]:
    visible: dict[str, TrialAvailability] = {}
    for archive in archives:
        eid = archive.experiment_id
        if eid not in roster:
            continue
        if _checked_time(archive.available_at, eid, "archive availability") >= cutoff:
            continue
        pin = archive.pinned_at
        if pin is not None and _checked_time(pin, eid, "archive pin") >= cutoff:
            continue
        if eid in visible:
            _raise(
                DUPLICATE_ARCHIVE.code,
                experiment_id=eid,
                reason="supply the designated historical entry",
            )
        if archive.run is None:
            if (
                not archive.unavailable_reason
                or pin is not None
                or archive.manifest_hash is not None
            ):
                _raise("portfolio.program.invalid_archive", experiment_id=eid)
        elif (
            not isinstance(archive.run, Run)
            or pin is None
            or not archive.manifest_hash
            or archive.unavailable_reason is not None
        ):
            _raise("portfolio.program.invalid_archive", experiment_id=eid)
        visible[eid] = archive
    return visible


def _verify_run(trial: TrialEvidence, archive: TrialAvailability, run: Run) -> None:
    registration = trial.registration
    eid = registration.experiment_id
    manifest = registration.expected_manifest
    if manifest is None or archive.manifest_hash != manifest or run.manifest_hash != manifest:
        _raise(
            RUN_MISMATCH.code,
            experiment_id=eid,
            reason="supply the run with the expected manifest hash",
        )
    if (
        run.experiment_id != eid
        or (run.analysis_spec_hash, run.run_id, run.execution_identity_hash)
        != (trial.analysis_spec_hash, trial.run_id, trial.execution_identity_hash)
        or (run.captured_at, run.committed_at) != (trial.captured_at, trial.committed_at)
        or not _matches_comparison(registration, run)
    ):
        _raise(
            RUN_MISMATCH.code,
            experiment_id=eid,
            reason="the saved run does not match the registered result",
        )
    times = ((archive.available_at, "archive availability"), (archive.pinned_at, "archive pin"))
    for value, event in times:
        if value is not None and _checked_time(value, eid, event) < run.committed_at:
            _raise(
                INVALID_CHRONOLOGY.code,
                event=event,
                occurred_at=utc_iso(value),
                experiment_id=eid,
                limit=on_or_after(run.committed_at, "when the run was saved"),
            )


def _matches_cell(identity: CellIdentity, registration: TrialRegistration, metric: str) -> bool:
    key, scope = identity.key, identity.scope
    return (
        scope is not None
        and scope.view == "run"
        and not scope.segment
        and not scope.values
        and key.kind == "arm"
        and key.metric == metric
        and key.group_id == registration.treatment
        and key.estimand == "itt"
        and key.analysis_population == "assigned"
        and key.method_role == "decision"
        and key.ds is None
    )


def _original_cell(trial: TrialEvidence, run: Run, metric: str) -> ResultCell | None:
    registration = trial.registration
    retained = [
        effect.identity
        for effect in trial.effects
        if _matches_cell(effect.identity, registration, metric)
    ]
    native = [cell for cell in run.cells if _matches_cell(cell.identity, registration, metric)]
    if len(retained) > 1 or len(native) > 1:
        _raise("portfolio.program.ambiguous_cell", experiment_id=run.experiment_id, metric=metric)
    if len(retained) != len(native) or (native and native[0].identity != retained[0]):
        _raise(
            RUN_MISMATCH.code,
            experiment_id=run.experiment_id,
            reason="the original result cell does not match",
        )
    return native[0] if native else None


def _assigned_integrity(run: Run, cell: ResultCell) -> IntegrityResult | None:
    snapshot = cell.identity.source_snapshot_id
    if run.metadata is None or snapshot is None:
        return None
    source = run.metadata.scope.by_source.get(snapshot)
    if source is None:
        return None
    checks = tuple(check for check in source.integrity if check.analysis_population == "assigned")
    return checks[0] if len(checks) == 1 else None


def _assignment_issue(
    check: IntegrityResult | None,
    control: str,
    treatment: str,
    counts: tuple[int | None, int | None],
    population_label: str | None,
    *,
    unfinished: bool,
) -> tuple[str, str] | None:
    if check is not None and check.status == "failed":
        return "assignment_integrity_failed", "The saved assignment balance check failed."
    assigned = None if check is None or check.randomization_grain != "unit" else check.observed
    if (
        assigned is not None
        and control in assigned
        and treatment in assigned
        and None not in counts
    ):
        if any(
            analyzed is not None
            and outcomes_incomplete(assigned[arm], analyzed, unfinished=unfinished)
            for arm, analyzed in zip((control, treatment), counts, strict=True)
        ):
            return (
                "incomplete_assigned_outcomes",
                "The saved interval does not include every assigned unit in these arms.",
            )
    elif population_label is not None:
        return (
            "assigned_outcome_counts_unavailable",
            "The recorded population could not be checked against the assigned counts.",
        )
    return None


def _read_sampling(
    base: ProgramEvidenceRow,
    trial: TrialEvidence,
    run: Run,
    cell: ResultCell,
    open_window_metric_hash: str | None,
) -> ProgramEvidenceRow:
    sampling, state = cell.components["sampling"]
    check = _assigned_integrity(run, cell)
    base = replace(
        base,
        identity=cell.identity,
        family=cell.family,
        sampling_status=sampling,
        assignment_integrity=check,
        has_covariance=(
            run.joint_evidence_sha256 is not None
            and trial.covariance is not None
            and cell.identity.key.metric in (trial.paired_metrics or ())
            and _is_paired_cell(cell.identity)
        ),
    )
    if (
        sampling.state == "unavailable"
        or state is None
        or state.kind != "lift_sampling"
        or cell.row_kind != "lift_estimate"
    ):
        return replace(
            base,
            reason_code=sampling.code or "assigned_interval_not_retained",
            reason=sampling.reason or "No original assigned sampling interval was saved.",
            reason_context=sampling.context,
        )
    row = cell.retained_row()
    alternative = row.alternative
    if row.value_scale == "absolute" and row.lift is not None:
        additive = row.lift
        estimate, error, lower, upper = additive.value, additive.log_se, additive.lb, additive.ub
        confidence, reference, df = additive.level, row.reference_kind, row.reference_df
    else:
        estimate, error, lower, upper = row.abs_diff, row.abs_se, row.abs_lb, row.abs_ub
        alpha, reference, df = row.abs_alpha, row.abs_reference_kind, row.abs_reference_df
        if alpha is not None and alternative != "two-sided":
            alpha /= 2
        confidence = None if alpha is None else 1 - alpha
        if reference is None and row.confidence_set is not None:
            reference = row.reference_kind
    has_interval = (lower is not None or alternative == "less") and (
        upper is not None or alternative == "greater"
    )
    issue = _assignment_issue(
        check,
        trial.registration.control,
        trial.registration.treatment,
        (row.n_control, row.n_treat),
        row.population,
        # A row observed for only some units has lost outcomes, whatever its windows.
        unfinished=(
            cell.identity.key.inference != "fixed"
            or open_window_metric_hash == cell.identity.metric_hash
        )
        and row.population is None,
    )
    return replace(
        base,
        status="observed" if has_interval else "missing",
        reason_code=(None if issue is None else issue[0])
        if has_interval
        else row.absolute_error_code or "assigned_interval_not_retained",
        reason=(
            (None if issue is None else issue[1])
            if has_interval
            else (cell.summary.reason if cell.summary is not None else None)
            or "No original additive interval was saved."
        ),
        reason_context=(None if check is None or issue is None else check.context)
        if has_interval
        else row.absolute_error_context,
        estimate=estimate,
        standard_error=error,
        lower=lower,
        upper=upper,
        confidence_level=confidence,
        reference=reference,
        degrees_of_freedom=df,
        sampling_population=row.population,
        family_discovery=row.discovery,
        family_procedure=row.family_procedure,
        family_guarantee=row.family_guarantee,
    )


def _evidence_row(
    decision: DecisionRow,
    trial: TrialEvidence | None,
    archive: TrialAvailability | None,
    metric: str,
    selection: str,
    open_window_metric_hash: str | None,
) -> ProgramEvidenceRow:
    base = ProgramEvidenceRow(decision.experiment_id, "missing")
    if decision.integrity_finding is not None:
        return replace(
            base,
            status="invalid",
            reason_code="integrity_finding",
            reason=decision.integrity_finding.reason,
        )
    if selection != "outcome_independent":
        return replace(
            base,
            status="invalid",
            reason_code="outcome_selected",
            reason="The corpus was selected using trial outcomes.",
        )
    if archive is not None:
        base = replace(base, available_at=archive.available_at, pinned_at=archive.pinned_at)
        if archive.unavailable_reason is not None:
            return replace(
                base, reason_code="archive_unavailable", reason=archive.unavailable_reason
            )
    if trial is None:
        return replace(
            base,
            reason_code="trial_not_in_corpus",
            reason="The experiment is missing from the historical corpus.",
        )
    if archive is None or archive.run is None:
        return replace(
            base,
            reason_code="archive_not_available",
            reason="No pinned saved run was available before the cutoff.",
        )
    run = archive.run
    _verify_run(trial, archive, run)
    registration = trial.registration
    base = replace(base, registration=registration, captured_at=run.captured_at)
    if registration.definition_version is None:
        return replace(
            base,
            status="invalid",
            reason_code="unknown_definition_version",
            reason="The original catalog definition version is unknown.",
        )
    if registration.intervention_class != decision.intervention_class:
        return replace(
            base,
            status="invalid",
            reason_code="intervention_class_mismatch",
            reason="The ledger and historical corpus list different intervention classes.",
        )
    cell = _original_cell(trial, run, metric)
    if cell is None:
        return replace(
            base,
            reason_code="assigned_cell_not_found",
            reason="The saved run has no original assigned result for this metric and comparison.",
        )
    if cell.identity.metric_hash is None:
        return replace(
            base,
            status="invalid",
            identity=cell.identity,
            reason_code="unknown_metric_definition",
            reason="The saved result does not identify its metric definition.",
        )
    return _read_sampling(base, trial, run, cell, open_window_metric_hash)


def _cohort(row: ProgramEvidenceRow) -> _Cohort | None:
    registration, identity = row.registration, row.identity
    if (
        row.status != "observed"
        or row.reason_code is not None
        or registration is None
        or identity is None
        or identity.metric_hash is None
    ):
        return None
    return (
        registration.intervention_class,
        registration.population,
        registration.observation_window,
        identity.metric_hash,
    )


@dataclass(slots=True)
class _Directions:
    positive: set[str] = field(default_factory=set)
    negative: set[str] = field(default_factory=set)

    @property
    def has_independent_opposites(self) -> bool:
        return bool(self.positive and self.negative) and (
            len(self.positive) > 1 or self.positive != self.negative
        )


def _describe_groups(rows: tuple[ProgramEvidenceRow, ...]) -> tuple[bool, tuple[str, ...]]:
    counts: Counter[str] = Counter()
    directions: defaultdict[_Cohort, _Directions] = defaultdict(_Directions)
    for row in rows:
        cohort = _cohort(row)
        if cohort is None or row.registration is None:
            continue
        group = row.registration.independence_group
        counts[group] += 1
        if row.direction == "positive":
            directions[cohort].positive.add(group)
        elif row.direction == "negative":
            directions[cohort].negative.add(group)
    return (
        any(group.has_independent_opposites for group in directions.values()),
        tuple(sorted(group for group, count in counts.items() if count > 1)),
    )


def _compare_replication(
    declaration: ReplicationComparison,
    original: ProgramEvidenceRow,
    replication: ProgramEvidenceRow,
    declared_at: datetime,
    registered_at: datetime,
) -> ReplicationResult:
    status: _ReplicationStatus
    if (
        original.status != "observed"
        or replication.status != "observed"
        or original.identity is None
        or replication.identity is None
        or original.registration is None
        or replication.registration is None
    ):
        status = "unavailable"
    elif any(
        time is None or time.astimezone(UTC) > declared_at
        for time in (original.captured_at, original.pinned_at, original.available_at)
    ):
        status = "original_not_available_at_declaration"
    elif replication.captured_at is None:
        status = "unavailable"
    elif replication.captured_at.astimezone(UTC) < registered_at.astimezone(UTC):
        status = "replication_captured_before_registration"
    elif not _matches_replication(
        declaration, original.identity, replication.identity, replication.registration
    ):
        status = "source_mismatch"
    elif original.reason_code is not None or replication.reason_code is not None:
        status = "unavailable"
    elif _cohort(original) != _cohort(replication):
        status = "not_comparable"
    elif original.registration.independence_group == replication.registration.independence_group:
        status = "shared_group"
    else:
        expected = declaration.expected_sign
        opposite = "negative" if expected == "positive" else "positive"
        if original.direction == expected and replication.direction == opposite:
            status = "reversed"
        elif original.point_sign == "unavailable" or replication.point_sign == "unavailable":
            status = "unavailable"
        elif original.point_sign != expected:
            status = "original_not_in_expected_direction"
        elif replication.point_sign == opposite:
            status = "sign_change_only"
        else:
            status = "no_sign_change"
    return ReplicationResult(declaration, original, replication, status)


def _matches_replication(
    declaration: ReplicationComparison,
    original: CellIdentity,
    replication: CellIdentity,
    registration: TrialRegistration,
) -> bool:
    key = replication.key
    return original.hash() == declaration.original_cell_hash and (
        key.metric,
        registration.control,
        registration.treatment,
        key.alternative,
    ) == (
        declaration.replication_metric,
        declaration.replication_control,
        declaration.replication_treatment,
        declaration.replication_alternative,
    )


def _replication_results(
    declarations: Sequence[ReplicationComparison],
    roster: dict[str, DecisionRow],
    rows: tuple[ProgramEvidenceRow, ...],
    cutoff: datetime,
) -> tuple[ReplicationResult, ...]:
    by_id = {row.experiment_id: row for row in rows}
    results: dict[tuple[str, str], ReplicationResult] = {}
    for declaration in declarations:
        original = declaration.original_experiment_id
        replication = declaration.replication_experiment_id
        target = roster.get(replication)
        if target is None or original not in by_id:
            continue
        available = _checked_time(declaration.available_at, replication, "replication declaration")
        if available >= cutoff or available >= target.registered_at:
            continue
        if (
            original == replication
            or not declaration.original_cell_hash
            or not declaration.replication_metric.strip()
            or not declaration.replication_control.strip()
            or not declaration.replication_treatment.strip()
            or declaration.replication_control == declaration.replication_treatment
            or declaration.replication_alternative not in ("two-sided", "greater", "less")
            or declaration.expected_sign not in ("positive", "negative")
        ):
            _raise(
                "portfolio.program.invalid_replication", original=original, replication=replication
            )
        key = original, replication
        if key in results:
            _raise(
                "portfolio.program.duplicate_replication",
                original=original,
                replication=replication,
            )
        results[key] = _compare_replication(
            declaration, by_id[original], by_id[replication], available, target.registered_at
        )
    return tuple(
        sorted(
            results.values(),
            key=lambda result: (
                result.declaration.available_at.astimezone(UTC),
                result.original.experiment_id,
                result.replication.experiment_id,
            ),
        )
    )


def summarize_program(
    experiments: Sequence[PortfolioExperiment],
    corpus: EvidenceCorpus,
    *,
    cutoff: datetime,
    archives: Sequence[TrialAvailability],
    metric: str,
    replications: Sequence[ReplicationComparison] = (),
) -> ProgramReport:
    """Join original declarations and saved sampling evidence for one metric.

    Args:
        experiments: Complete eligible roster for the registered intervention class.
        corpus: Historical comparison declarations and original result identities.
        cutoff: Time-zone-aware boundary; archive availability and pins must precede it.
        archives: Independently dated manifest pins and runs opened with the original locators.
        metric: Name of the additive outcome to describe.
        replications: Comparisons made available before replication registration.

    Returns:
        ProgramReport: Descriptive evidence and separate counts for decisions and launches.
    """
    return _summarize_program(
        experiments,
        corpus,
        cutoff=cutoff,
        archives=archives,
        metric=metric,
        replications=replications,
        open_windows={},
    )


def _summarize_program(
    experiments: Sequence[PortfolioExperiment],
    corpus: EvidenceCorpus,
    *,
    cutoff: datetime,
    archives: Sequence[TrialAvailability],
    metric: str,
    replications: Sequence[ReplicationComparison],
    open_windows: Mapping[str, str],
) -> ProgramReport:
    """``summarize_program``, where ``open_windows`` maps an experiment to the digest of a
    ``metric`` definition whose assigned units lack an outcome only while their window is
    open; a fixed run's cell with that digest leaves such units out as a monitored one does."""
    decisions = summarize_decisions(experiments, as_of=cutoff)
    cutoff = decisions.as_of
    if not isinstance(metric, str) or not metric.strip():
        _raise("portfolio.program.invalid_metric")
    roster = {row.experiment_id: row for row in decisions.rows}
    visible = _visible_archives(archives, roster, cutoff)
    trials = {trial.registration.experiment_id: trial for trial in corpus.trials}
    ordered = sorted(
        decisions.rows,
        key=lambda row: (row.registered_at, row.registration_available_at, row.experiment_id),
    )
    rows = tuple(
        _evidence_row(
            row,
            trials.get(row.experiment_id),
            visible.get(row.experiment_id),
            metric,
            corpus.selection,
            open_windows.get(row.experiment_id),
        )
        for row in ordered
    )
    counts = Counter(row.status for row in rows)
    opposite, shared = _describe_groups(rows)
    return ProgramReport(
        decisions=decisions,
        metric=metric,
        rows=rows,
        n_observed=counts["observed"],
        n_missing_evidence=counts["missing"],
        n_invalid_evidence=counts["invalid"],
        n_with_covariance=sum(row.has_covariance for row in rows),
        n_qualified_inference=sum(row.has_qualified_inference for row in rows),
        has_independent_opposite_directions=opposite,
        shared_independence_groups=shared,
        replications=_replication_results(replications, roster, rows, cutoff),
    )
