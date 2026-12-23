"""Record each program and experiment once, in one archive file the team commits."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import secrets
import stat
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, NoReturn, Self, cast

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from increment._analysis_config import identity_method
from increment._canonical import canonical_json_bytes, canonical_json_loads
from increment._pin_refusals import (
    DUPLICATE_ARCHIVE,
    INVALID_CHRONOLOGY,
    NEEDS_TIME_ZONE,
    RUN_MISMATCH,
    on_or_after,
    on_or_before,
    utc_iso,
)
from increment._replication_evidence import (
    _DECLARATION_REASONS,
    _IDENTITY,
    _TARGET,
    _UNSUPPORTED,
    RUN_NOT_ADDED,
    SUMMARY_MISSING,
    SUMMARY_NOT_ADJUSTED,
    DeclaredMethod,
    EvidenceReason,
    _method_label,
    admit_roster,
    capture_record,
    classify_declaration,
    declare_method,
    declared_ordinary_mean,
    run_not_added_reason,
    select_declared,
    unadjusted_alternative,
)
from increment._source_types import merges_alias_overrides, scalar_input_anonymous
from increment._study import DeclaredArms, declared_arms
from increment.decide import Registration, decide
from increment.decision import ArmDecisionProcedure, CompiledDecisionPlan
from increment.declarations import Method
from increment.errors import (
    MODEL_FIELD_REFUSALS,
    PACKAGE_FRAMES,
    CodedError,
    CodedModel,
    IncrementWarning,
    InvalidRequestError,
    RefusalSpec,
    WarningSpec,
    WireFormatError,
    refuse,
    warn,
)
from increment.historical_prior import (
    _require_frozen,
    _require_qualified,
    evaluate_prior,
    fit_prior,
    update_prior,
)
from increment.historical_prior_evidence import (
    PinnedRun,
    check_receipt_time,
    phase_roster,
)
from increment.kernel.contracts import contract_hash, method_estimator_id
from increment.kernel.experiment import Experiment
from increment.kernel.ports import RunRecord
from increment.portfolio._archive_frames import (
    DUPLICATE_ENTRY,
    MISSING_ENTRY,
    FrameRow,
    check_rows,
    frame_rows,
    require_aware,
    require_row_times,
)
from increment.portfolio._archive_history import (
    _decision_arms_match,
    _declared_availability,
    _derivable,
    _derived_decision,
    _derived_outcome,
    _effective_rule,
    _on_record,
    _pinned_run,
    _portfolio_experiment,
    _recorded_events,
    _timeline,
    _trial_availability,
)
from increment.portfolio._archive_summaries import SummaryRow, read_summaries, summary_record
from increment.portfolio.corpus import (
    EvidenceCorpus,
    TrialEvidence,
    TrialRegistration,
    _matches_comparison,
)
from increment.portfolio.joint import _REPLAY, JointCapture
from increment.portfolio.ledger import (
    DeploymentEvent,
    ExperimentStop,
    IntegrityFinding,
    PortfolioExperiment,
    TerminalDecision,
    _check_experiment,
    _check_registration,
    _check_timeline,
    _registered_by,
    deployment_status,
    summarize_decisions,
)
from increment.portfolio.program_report import _summarize_program
from increment.portfolio.track_record import (
    TrackRecord,
    needs_unadjusted,
    summarize_track_record,
)
from increment.store import SavedRun
from increment.synthesis import (
    Member,
    Replication,
    ReplicationSet,
    SummaryRows,
    SynthesisResult,
    _note_summary_rows,
    synthesize,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from increment.historical_prior import FrozenPrior, PriorEvaluation, PriorHeader, PriorUpdate
    from increment.historical_prior_evidence import History
    from increment.portfolio._archive_history import _OnRecord
    from increment.portfolio.program_report import (
        ProgramReport,
        ReplicationComparison,
        TrialAvailability,
    )
    from increment.result_envelope import AnalysisEnvelope
    from increment.store import ResultsStore, RunHandle

_VERSION = 2

_Name = Annotated[str, StringConstraints(strict=True, min_length=1)]
_Hash = Annotated[str, StringConstraints(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]
_Count = Annotated[int, Field(strict=True, ge=0)]
_Time = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]

_REGISTER_DUPLICATE = "pass replace=True to correct its declared fields"
_FRAME_DUPLICATE = (
    "remove the repeated row, or correct that experiment with register(..., replace=True)"
)
_RECORD_DUPLICATE = "remove it with remove_event first"
# A refused import keeps none of its rows, so the repeated row is the one to drop.
_EVENT_FRAME_DUPLICATE = "remove the repeated row, or remove the recorded event with remove_event"
_SET_MISMATCH = RefusalSpec(
    "portfolio.archive.replication_set_mismatch",
    InvalidRequestError,
    template=(
        "The replication set does not match the archive: {reason}. "
        "Build the set with ExperimentArchive.replication_set."
    ),
)
_SCHEMA = RefusalSpec(
    "portfolio.archive.unsupported_schema",
    WireFormatError,
    template=(
        "Cannot read the experiment archive {path}: {reason}. A file from a newer "
        "version needs a newer Increment; restore a damaged file from version control."
    ),
)
_CHANGED = RefusalSpec(
    "portfolio.archive.changed_on_disk",
    InvalidRequestError,
    template=(
        "The experiment archive {path} changed on disk after it was opened; "
        "open it again, repeat your change and save."
    ),
)
_SEEN_EXCLUSION = RefusalSpec(
    "portfolio.archive.outcome_dependent_exclusion",
    InvalidRequestError,
    template=(
        "Experiments {experiments!r} were excluded after a run was removed, so leaving "
        "them out depends on results already seen, and the program each belongs to can no "
        "longer be combined. To build the set for inspection, call replication_set with "
        'selection="outcome_selected"; to read them as corpus evidence, call corpus with '
        'selection="outcome_selected" or an as_of no later than their earliest exclusion; '
        "to report their intervention class, call program_report with "
        'selection="outcome_selected" or a cutoff no later than their earliest exclusion. '
        "An exclusion cannot be undone: to combine again, declare a new program version "
        "with add_program and register its experiments before their results."
    ),
)
_PLACEHOLDER = RefusalSpec(
    "portfolio.archive.placeholder_experiment_id",
    InvalidRequestError,
    template=(
        "{experiment_id!r} is the ID a dataframe or moments builder uses when none is given, "
        "so it cannot tell this experiment apart from others in the archive; pass "
        "experiment_id= to the builder. A run already saved under this ID can be registered "
        "by passing the ID as a string."
    ),
)
_METHOD_FIXED = RefusalSpec(
    "portfolio.archive.method_fixed",
    InvalidRequestError,
    template=(
        "Experiment {name!r} has had a run, so the methods it declares cannot change; {action}."
    ),
)
_METHOD_FIXED_ROUTE = (
    "register the rerun under a new experiment ID with the method wanted, and leave this ID "
    "out of sets with experiments= and an inclusion_rule"
)


def _render_run_method_mismatch(
    *,
    experiment_id: str,
    metric: str,
    declared: str,
    run_method: str | None,
    code: str,
    reason: str,
) -> str:
    phrase, route = _DECLARATION_REASONS[reason]
    ran = "" if run_method is None else f"; the run decided with {_method_label(run_method)}"
    return (
        f"Sets of metric {metric!r} will refuse the run added for experiment "
        f"{experiment_id!r} with {code}: {phrase} (declared {_method_label(declared)}{ran}). "
        f"{route}"
    )


_RUN_METHOD_MISMATCH = WarningSpec(
    "portfolio.archive.run_method_mismatch", IncrementWarning, _render_run_method_mismatch
)
# The IDs dataframe and moments builders assign when given none.
_DEFAULT_EXPERIMENT_IDS = frozenset({"frame", "moments"})
_REPLACE_WITH_RUN = (
    "it has a recorded run; only registration_available_at and the decision rule can change, "
    "so remove the run with remove_run first"
)
# Facts recorded on an experiment after it was registered, kept when it is corrected.
_RECORDED = (
    "run",
    "removed_runs",
    "excluded",
    "decision",
    "stops",
    "deployments",
    "integrity_findings",
)
_CLOCK_SKEW = timedelta(minutes=5)  # tolerated lead of a run's save time over this clock
_EXCLUDED = "excluded experiment"
_SAME_ARMS = "same treatment and control"
_OWNER_ONLY = 0o600


class _Record(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ArchivedMetric(_Record):
    """One metric a program measures, with the assumptions synthesis relies on."""

    definition: _Name
    unit: _Name
    untransformed: bool
    finite_variance: bool | None = None
    positive_ratio_scale: bool | None = None

    def __init__(
        self,
        definition: str,
        unit: str,
        *,
        untransformed: bool,
        finite_variance: bool | None = None,
        positive_ratio_scale: bool | None = None,
    ) -> None:
        CodedModel.__init__(
            self,
            definition=definition,
            unit=unit,
            untransformed=untransformed,
            finite_variance=finite_variance,
            positive_ratio_scale=positive_ratio_scale,
        )


def _require_whole_rule(rule_id: str | None, version: str | None, at: datetime | None) -> None:
    """Refuse a decision rule missing its ID, version or adoption time."""
    parts = (rule_id, version, at)
    if any(part is None for part in parts) and any(part is not None for part in parts):
        raise PydanticCustomError(
            "rule_triple", "rule_id, rule_version and rule_available_at are set together"
        )


class _Program(_Record):
    intervention_class: _Name
    intervention: _Name
    comparator: _Name
    population: _Name
    observation_window: _Name
    randomization_unit: _Name
    control: _Name
    treatment: _Name
    one_fixed_look: bool
    independent_units: bool
    metrics: dict[_Name, ArchivedMetric]
    rule_id: _Name | None = None
    rule_version: _Name | None = None
    rule_available_at: _Time | None = None

    @model_validator(mode="after")
    def _whole_rule(self) -> Self:
        _require_whole_rule(self.rule_id, self.rule_version, self.rule_available_at)
        return self


class _RunRow(_Record):
    analysis_spec_hash: _Name
    run_id: _Name
    manifest_hash: _Hash
    pinned_at: _Time


class _RemovedRun(_RunRow):
    removed_at: _Time
    note: _Name


class _Exclusion(_Record):
    at: _Time
    reason: _Name


class _TimedRecord(_Record):
    occurred_at: _Time
    available_at: _Time


class _EvidenceRecord(_TimedRecord):
    experiment_id: _Name
    digest: _Hash
    family_id: _Name | None = None
    run_id: _Name | None = None

    @model_validator(mode="after")
    def _whole_reference(self) -> Self:
        if (self.family_id is None) != (self.run_id is None):
            raise PydanticCustomError(
                "native_reference_pair", "family_id and run_id are set together"
            )
        return self


class _DecisionRecord(_TimedRecord):
    outcome: Literal["win", "loss", "inconclusive"]
    rule_id: _Name
    rule_version: _Name
    reason: _Name | None = None
    validation_link: _Name | None = None
    evidence: tuple[_EvidenceRecord, ...] = ()

    @model_validator(mode="after")
    def _sorted_evidence(self) -> Self:
        # The order ``TerminalDecision`` gives its evidence.
        evidence = _sorted_once(
            self.evidence,
            lambda item: (
                item.occurred_at,
                item.available_at,
                item.digest,
                item.experiment_id,
                item.family_id or "",
                item.run_id or "",
            ),
        )
        object.__setattr__(self, "evidence", evidence)
        return self


class _StopRecord(_TimedRecord):
    reason: _Name


class _FindingRecord(_TimedRecord):
    reason: _Name


class _DeploymentRecord(_TimedRecord):
    launched: bool


type _Event = TerminalDecision | ExperimentStop | DeploymentEvent | IntegrityFinding
# Each event ``record`` takes: the row it is saved as, the entry field holding it, and
# its ledger label.
_EVENT_TYPES: dict[type[_Event], tuple[type[_TimedRecord], str, str]] = {
    TerminalDecision: (_DecisionRecord, "decision", "decision"),
    ExperimentStop: (_StopRecord, "stops", "stop"),
    IntegrityFinding: (_FindingRecord, "integrity_findings", "integrity finding"),
    DeploymentEvent: (_DeploymentRecord, "deployments", "deployment"),
}
# The table record_frame reads: an ID, the event's ledger label, its times and the
# fields of every event, and each label's saved row and ledger type.
_EVENT_COLUMNS = (
    "experiment_id",
    "event",
    "occurred_at",
    "available_at",
    "outcome",
    "rule_id",
    "rule_version",
    "reason",
    "validation_link",
    "launched",
)
_EVENT_REQUIRED = ("experiment_id", "event", "occurred_at", "available_at")
_EVENT_TIMES = ("occurred_at", "available_at")
_EVENT_ROWS: dict[str, type[_TimedRecord]] = {
    label: row_type for row_type, _, label in _EVENT_TYPES.values()
}
_EVENT_LABELS: dict[str, type[_Event]] = {
    label: kind for kind, (_, _, label) in _EVENT_TYPES.items()
}


def _sorted_once[RowT: _Record](
    rows: tuple[RowT, ...], key: Callable[[RowT], tuple[object, ...]]
) -> tuple[RowT, ...]:
    """Sort recorded rows by ``key``, refusing two equal rows."""
    ordered = tuple(sorted(rows, key=key))
    if len(set(ordered)) != len(ordered):
        raise PydanticCustomError("duplicate_event", "the same fact is recorded twice")
    return ordered


def _event_key(row: _TimedRecord) -> tuple[datetime, datetime, bytes]:
    return row.occurred_at, row.available_at, canonical_json_bytes(row.model_dump(mode="json"))


class _Entry(_Record):
    program: _Name
    setting: _Name
    independence_group: _Name
    protocol_id: _Name | None = None
    registered_at: _Time
    registration_available_at: _Time | None = None
    planned_control: _Count | None = None
    planned_treatment: _Count | None = None
    enrollment_start: _Time | None = None
    control: _Name | None = None
    treatment: _Name | None = None
    rule_id: _Name | None = None
    rule_version: _Name | None = None
    rule_available_at: _Time | None = None
    backfilled: bool = False
    # Scalar CUPED declarations by metric; a metric left out is unadjusted.
    methods: dict[_Name, DeclaredMethod] = {}
    # Metrics whose assigned units lack an outcome only while their window is open, each
    # with the definition digest a run's cell of that metric keeps.
    unmeasured_only_while_open: dict[_Name, _Name] = {}
    run: _RunRow | None = None
    removed_runs: tuple[_RemovedRun, ...] = ()
    excluded: _Exclusion | None = None
    decision: _DecisionRecord | None = None
    stops: tuple[_StopRecord, ...] = ()
    deployments: tuple[_DeploymentRecord, ...] = ()
    integrity_findings: tuple[_FindingRecord, ...] = ()

    @model_validator(mode="after")
    def _sorted_records_and_no_run_when_excluded(self) -> Self:
        removed = tuple(sorted(self.removed_runs, key=lambda row: (row.removed_at, row.run_id)))
        keys = {(row.removed_at, row.run_id) for row in removed}
        if len(keys) != len(removed):
            raise PydanticCustomError(
                "duplicate_removal", "a run is removed twice at the same time"
            )
        object.__setattr__(self, "removed_runs", removed)
        for field in ("stops", "deployments", "integrity_findings"):
            object.__setattr__(self, field, _sorted_once(getattr(self, field), _event_key))
        if self.excluded is not None and self.run is not None:
            raise PydanticCustomError("excluded_with_run", "an excluded experiment has a run")
        _require_whole_rule(self.rule_id, self.rule_version, self.rule_available_at)
        return self


class _File(_Record):
    schema_version: Annotated[int, Field(strict=True, ge=1, le=_VERSION)]
    programs: dict[_Name, _Program]
    experiments: dict[_Name, _Entry]


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read(path: Path) -> tuple[_File, str]:
    payload = path.read_bytes()
    try:
        data = canonical_json_loads(payload.decode("utf-8"))
    except ValueError as exc:
        refuse(_SCHEMA, path=str(path), reason=str(exc))
    if not isinstance(data, dict):
        refuse(_SCHEMA, path=str(path), reason="the file is not a JSON object")
    try:
        archive = _File.model_validate_json(json.dumps(data, allow_nan=False), strict=True)
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(str(part) for part in error["loc"])
        refuse(_SCHEMA, path=str(path), reason=f"{location}: {error['msg']}")
    except (CodedError, ValueError) as exc:
        refuse(_SCHEMA, path=str(path), reason=str(exc))
    for experiment_id, entry in archive.experiments.items():
        if entry.program not in archive.programs:
            reason = f"experiment {experiment_id!r} names program {entry.program!r}, which is not in the file"
            refuse(_SCHEMA, path=str(path), reason=reason)
        undeclared = sorted(entry.methods.keys() - archive.programs[entry.program].metrics.keys())
        if undeclared:
            reason = (
                f"experiment {experiment_id!r} declares a method for metric {undeclared[0]!r}, "
                f"which program {entry.program!r} does not measure"
            )
            refuse(_SCHEMA, path=str(path), reason=reason)
    return archive, _digest(payload)


def _require_name(model: str, field: str, value: object) -> None:
    """Refuse a program name or experiment ID the file cannot store, before any change."""
    if not isinstance(value, str):
        refuse(
            MODEL_FIELD_REFUSALS["model.field.type"],
            model=model,
            field=field,
            value=value,
            constraint="a string",
        )
    if not value:
        refuse(
            MODEL_FIELD_REFUSALS["model.field.length"],
            model=model,
            field=field,
            value=value,
            constraint="at least one character",
        )


def _build[RecordT: _Record](record: type[RecordT], method: str, **fields: object) -> RecordT:
    """Build an internal record; a field refusal names the public ``method``, not the record."""
    try:
        return record(**fields)
    except InvalidRequestError as exc:
        if exc.code not in MODEL_FIELD_REFUSALS or exc.context.get("model") != record.__name__:
            raise
        refuse(MODEL_FIELD_REFUSALS[exc.code], **(dict(exc.context) | {"model": method}))


def _now() -> datetime:
    return datetime.now(UTC)


def _aware_cutoff(cutoff: datetime, subject: str) -> datetime:
    """``cutoff`` in UTC, refusing one without a time zone as ``summarize_program`` does."""
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        refuse(
            INVALID_CHRONOLOGY,
            event="cutoff",
            occurred_at=cutoff.isoformat(),
            experiment_id=subject,
            limit=NEEDS_TIME_ZONE,
        )
    return cutoff.astimezone(UTC)


def _excluded(entry: _Entry, at: datetime | None) -> bool:
    """Whether ``entry`` was excluded before ``at``, or at all when it is None."""
    return entry.excluded is not None and (at is None or entry.excluded.at < at)


class _ReadSet(NamedTuple):
    """A program's set and one record, or the refusal that replaced it, per member."""

    roster: ReplicationSet
    records: tuple[Replication | CodedError, ...]
    # The runs opened, by experiment ID, so none is opened again.
    handles: Mapping[str, RunHandle]
    summary_rows: SummaryRows


def _run_not_added(removal: _RemovedRun) -> EvidenceReason:
    """The reason for an experiment whose latest run was removed, with its date and note."""
    removed_at = removal.removed_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return run_not_added_reason(removed_at, removal.note)


def _require_past(model: str, field: str, value: datetime) -> None:
    """Refuse a time later than now: a pin, removal or exclusion states what has happened."""
    now = _now()
    if value > now:
        refuse(
            MODEL_FIELD_REFUSALS["model.field.range"],
            model=model,
            field=field,
            value=value,
            constraint=f"on or before {utc_iso(now)}, the current time",
        )


type _Rule = tuple[str | None, str | None, datetime | None]
_NO_RULE: _Rule = (None, None, None)


def _declared_rule(
    method: str,
    current: _Rule,
    rule_id: str | None,
    rule_version: str | None,
    rule_available_at: datetime | None,
) -> _Rule:
    """The decision rule a call declares: ``(rule_id, rule_version, rule_available_at)``.

    Omitted arguments keep ``current``. A rule restated equal keeps its adoption time
    unless ``rule_available_at`` re-dates it; a new or changed rule is adopted at
    ``rule_available_at``, else now.
    """
    if (rule_id is None) != (rule_version is None):
        missing = "rule_id" if rule_id is None else "rule_version"
        refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=method, field=missing)
    if rule_available_at is not None:
        require_aware(method, "rule_available_at", rule_available_at)
        _require_past(method, "rule_available_at", rule_available_at)
    if rule_id is None:
        kept_id, kept_version, kept_at = current
        if kept_id is None:
            if rule_available_at is not None:
                refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=method, field="rule_id")
            return _NO_RULE
        return kept_id, kept_version, (kept_at if rule_available_at is None else rule_available_at)
    if rule_available_at is None:
        restated = (rule_id, rule_version) == current[:2]
        rule_available_at = current[2] if restated else _now()
    return rule_id, rule_version, rule_available_at


def _rule_of(record: _Program | _Entry) -> _Rule:
    return record.rule_id, record.rule_version, record.rule_available_at


def _out_of_order(experiment_id: str, event: str, occurred_at: datetime, limit: str) -> NoReturn:
    refuse(
        INVALID_CHRONOLOGY,
        event=event,
        occurred_at=utc_iso(occurred_at),
        experiment_id=experiment_id,
        limit=limit,
    )


def _required_rule(
    experiment_id: str, entry: _Entry, program: _Program, method: str
) -> tuple[str, str, datetime]:
    """The experiment's effective decision rule, refusing an experiment without one."""
    rule = _effective_rule(entry, program)
    if rule is None:
        refuse(
            MISSING_ENTRY,
            model=method,
            kind="decision rule for experiment",
            name=experiment_id,
            action=(
                f"add a rule with add_program({entry.program!r}, ..., replace=True, "
                "rule_id=..., rule_version=..., rule_available_at=...), or override it with "
                f"register({experiment_id!r}, ..., replace=True, rule_id=..., "
                "rule_version=..., rule_available_at=...)"
            ),
        )
    return rule


def _refuse_redating(
    experiment_id: str,
    entry: _Entry,
    before: tuple[str, str, datetime] | None,
    after: tuple[str, str, datetime] | None,
) -> None:
    """Refuse moving the adoption time of the rule a recorded decision was made under."""
    if entry.decision is None or before is None or after is None:
        return
    if before != after and before[:2] == after[:2]:
        refuse(
            DUPLICATE_ENTRY,
            kind=f"decision recorded under rule {after[0]!r} for experiment",
            name=experiment_id,
            action=("remove that decision with remove_event, or keep the rule's rule_available_at"),
        )


def _event_row(method: str, event: object) -> tuple[_TimedRecord, str, str]:
    """The row ``event`` is saved as, the entry field holding it, and its ledger label."""
    for kind, (row_type, field, label) in _EVENT_TYPES.items():
        if isinstance(event, kind):
            return _build(row_type, method, **event.model_dump()), field, label
    refuse(
        MODEL_FIELD_REFUSALS["model.field.type"],
        model=method,
        field="event",
        value=event,
        constraint="a TerminalDecision, ExperimentStop, DeploymentEvent or IntegrityFinding",
    )


class ExperimentArchive:
    """Programs and experiments recorded once, saved as deterministic JSON.

    Start one with ``create`` or load one with ``open``. The file holds declarations,
    run references and final decisions, no measured outcomes; final decisions are
    declarations, so it can be committed. ``paired_dir`` (default ``paired/`` beside
    the file) is where paired outcome summaries are kept; it is never written into the
    file.
    """

    __slots__ = ("_digest", "_entries", "_paired_dir", "_path", "_programs")

    def __init__(
        self,
        *,
        _path: Path,
        _paired_dir: Path,
        _programs: dict[str, _Program],
        _entries: dict[str, _Entry],
        _digest: str | None,
    ) -> None:
        self._path = _path
        self._paired_dir = _paired_dir
        self._programs = _programs
        self._entries = _entries
        self._digest = _digest

    @staticmethod
    def _paths(path: Path | str, paired_dir: Path | str | None) -> tuple[Path, Path]:
        resolved = Path(path).resolve()
        paired = resolved.parent / "paired" if paired_dir is None else Path(paired_dir).resolve()
        return resolved, paired

    @classmethod
    def create(cls, path: Path | str, *, paired_dir: Path | str | None = None) -> ExperimentArchive:
        """Start an empty archive at ``path``, which must not exist yet."""
        resolved, paired = cls._paths(path, paired_dir)
        if resolved.exists():
            refuse(
                DUPLICATE_ENTRY,
                kind="file",
                name=str(resolved),
                action="open it with ExperimentArchive.open",
            )
        return cls(_path=resolved, _paired_dir=paired, _programs={}, _entries={}, _digest=None)

    @classmethod
    def open(cls, path: Path | str, *, paired_dir: Path | str | None = None) -> ExperimentArchive:
        """Load a saved archive; files any earlier version wrote open, and save as the current one.

        A file holding facts that recording them would refuse, out of order or under
        another rule, is refused with the code recording gives.
        """
        resolved, paired = cls._paths(path, paired_dir)
        try:
            archive, digest = _read(resolved)
        except FileNotFoundError:
            refuse(
                MISSING_ENTRY,
                model="ExperimentArchive.open",
                kind="file",
                name=str(resolved),
                action="start it with ExperimentArchive.create",
            )
        for experiment_id, entry in sorted(archive.experiments.items(), key=lambda item: item[0]):
            cls._check_candidate(
                experiment_id,
                entry,
                archive.programs[entry.program],
                method="ExperimentArchive.open",
            )
        return cls(
            _path=resolved,
            _paired_dir=paired,
            _programs=dict(archive.programs),
            _entries=dict(archive.experiments),
            _digest=digest,
        )

    def add_program(  # noqa: PLR0913
        self,
        name: str,
        *,
        intervention_class: str,
        intervention: str,
        comparator: str,
        population: str,
        observation_window: str,
        randomization_unit: str,
        control: str,
        treatment: str,
        one_fixed_look: bool,
        independent_units: bool,
        metrics: Mapping[str, ArchivedMetric],
        rule_id: str | None = None,
        rule_version: str | None = None,
        rule_available_at: datetime | None = None,
        replace: bool = False,
    ) -> None:
        """Record the facts every experiment of one program shares.

        ``name`` is the definition version; ``intervention_class`` groups its revisions.
        ``rule_id`` and ``rule_version`` name the decision rule its experiments are
        decided under, both or neither; ``rule_available_at`` is when the rule was
        adopted, now when unset, and cannot be in the future.

        ``replace=True`` corrects a program none of whose experiments has a run; with a
        run recorded, it may only add metrics or set the rule. Omitted rule arguments
        keep the current rule and its adoption time, and ``rule_available_at`` given
        alone re-dates that rule, as does restating the same rule with a different
        ``rule_available_at``. Every other argument restates the program. A rule an
        experiment's recorded decision was made under cannot be re-dated or changed. A
        metric an experiment declares a method for cannot be dropped.
        """
        method = "ExperimentArchive.add_program"
        _require_name(method, "name", name)
        current = self._programs.get(name)
        rule = _declared_rule(
            method,
            _NO_RULE if current is None else _rule_of(current),
            rule_id,
            rule_version,
            rule_available_at,
        )
        program = _build(
            _Program,
            method,
            intervention_class=intervention_class,
            intervention=intervention,
            comparator=comparator,
            population=population,
            observation_window=observation_window,
            randomization_unit=randomization_unit,
            control=control,
            treatment=treatment,
            one_fixed_look=one_fixed_look,
            independent_units=independent_units,
            metrics=dict(metrics),
            rule_id=rule[0],
            rule_version=rule[1],
            rule_available_at=rule[2],
        )
        if control == treatment:
            refuse(
                _TARGET,
                experiment_id=name,
                reason=f"program {name} declares the same treatment and control",
            )
        if current is not None:
            if not replace:
                refuse(
                    DUPLICATE_ENTRY,
                    kind="program",
                    name=name,
                    action="pass replace=True to correct its declared fields",
                )
            dropped = current.metrics.keys() - program.metrics.keys()
            for experiment_id, entry in sorted(self._entries.items()):
                declared_dropped = sorted(dropped & entry.methods.keys())
                if entry.program == name and declared_dropped:
                    refuse(
                        DUPLICATE_ENTRY,
                        kind="program",
                        name=name,
                        action=_dropped_declaration(experiment_id, entry, declared_dropped[0]),
                    )
            has_run = any(
                entry.run is not None for entry in self._entries.values() if entry.program == name
            )
            if has_run and not _only_adds_metrics_or_rule(current, program):
                refuse(
                    DUPLICATE_ENTRY,
                    kind="program",
                    name=name,
                    action=(
                        "an experiment of it has a recorded run; remove that run with "
                        "remove_run first, or change only by adding metrics or setting "
                        "its decision rule"
                    ),
                )
        experiments = sorted(
            (item for item in self._entries.items() if item[1].program == name),
            key=lambda item: item[0],
        )
        for experiment_id, entry in experiments:
            if len(set(_arms(program, entry))) == 1:
                refuse(_TARGET, experiment_id=experiment_id, reason=_SAME_ARMS)
        if current is not None:
            for experiment_id, entry in experiments:
                _refuse_redating(
                    experiment_id,
                    entry,
                    _effective_rule(entry, current),
                    _effective_rule(entry, program),
                )
            for experiment_id, entry in experiments:
                if entry.rule_id is None:
                    self._check_candidate(experiment_id, entry, program, method=method)
        self._programs[name] = program

    def register(  # noqa: PLR0913
        self,
        experiment: str | Experiment,
        *,
        program: str,
        setting: str,
        independence_group: str,
        protocol_id: str | None = None,
        registered_at: datetime,
        planned_control: int | None = None,
        planned_treatment: int | None = None,
        enrollment_start: datetime | None = None,
        control: str | None = None,
        treatment: str | None = None,
        registration_available_at: datetime | None = None,
        rule_id: str | None = None,
        rule_version: str | None = None,
        rule_available_at: datetime | None = None,
        backfilled: bool = False,
        methods: Mapping[str, Method] | None = None,
        replace: bool = False,
    ) -> None:
        """Record one experiment of a program, without a run.

        ``experiment`` is an experiment ID or the ``Experiment`` a builder returned. From an
        ``Experiment``, its ID and the arms it declares are read from it and stored with the
        entry; otherwise arms come from ``control=`` and ``treatment=``, else the program's.
        ``protocol_id`` names the document that states the experiment's protocol, when
        there is one.

        ``registered_at`` is when the experiment was registered and
        ``registration_available_at`` when the registration became available to the
        team, ``registered_at`` when unset and never before it; neither can be in the
        future. ``rule_id`` and ``rule_version`` override the program's decision rule for
        this experiment, both or neither, and ``rule_available_at`` is when the override
        was adopted, now when unset. Passing the program's own ``rule_id`` and
        ``rule_version`` stores no override; a ``rule_available_at`` given with them must be
        that rule's own (re-date the program's rule with ``add_program``).
        ``backfilled=True`` marks a registration entered after the experiment's results,
        as from a catalog: ``registered_at`` is the registration date when the catalog
        holds it, else the time it is entered. Its run pins, exclusion and recorded facts
        may then precede ``registered_at`` and the registration's availability, but the
        decision roster includes the experiment only from ``registered_at``; a derived
        decision also respects the run pin and effective rule date.
        ``replace=True`` corrects an experiment and keeps its runs, exclusion and
        recorded facts; ``registered_at`` then cannot fall after a removed run's pin or
        the exclusion, unless the registration is backfilled, and a rule its recorded
        decision was made under cannot be re-dated or changed. Omitted
        ``registration_available_at`` and rule arguments keep their current values and
        times, and ``rule_available_at`` given alone re-dates the kept override (pass
        ``registration_available_at=registered_at`` or the program's rule to return to the
        default); every other argument restates the registration. With a run recorded,
        only ``registration_available_at`` and the rule can change.

        ``methods`` declares, by metric, the estimate an experiment registered before it
        exists contributes to replication synthesis, or confirms what an ``Experiment``'s
        decision plan gives: ``Method.unadjusted()``, or CUPED with one named covariate. A
        metric left out is unadjusted. With ``replace=True``, omitted ``methods`` keeps the
        declarations, a mapping replaces them and ``{}`` clears them; once the experiment
        has had a run, recorded or removed, they cannot change. From an ``Experiment``, each
        program metric's method is read from its decision plan: scalar CUPED with a named
        covariate on a mean or conversion, analyzed without clustering and uncapped or
        capped at fixed values, is declared, and any other method or analysis leaves the
        metric unadjusted. A ``methods`` entry that differs refuses with the code
        ``records`` would give its run: ``synthesis.target_mismatch`` for another method
        than the experiment decides with,
        ``synthesis.unsupported_evidence`` for an analysis synthesis cannot combine, and
        ``synthesis.identity_conflict`` for a metric the experiment does not analyze.
        """
        self._register(
            experiment,
            method="ExperimentArchive.register",
            program=program,
            setting=setting,
            independence_group=independence_group,
            protocol_id=protocol_id,
            registered_at=registered_at,
            planned_control=planned_control,
            planned_treatment=planned_treatment,
            enrollment_start=enrollment_start,
            control=control,
            treatment=treatment,
            registration_available_at=registration_available_at,
            rule_id=rule_id,
            rule_version=rule_version,
            rule_available_at=rule_available_at,
            backfilled=backfilled,
            methods=methods,
            replace=replace,
        )

    def register_frame(self, frame: IntoDataFrame, *, replace: bool = False) -> None:
        """Register every experiment in a table, one row per experiment, or none when a row refuses.

        Columns are ``experiment_id`` and ``register``'s keywords but ``replace``; a null
        cell is an omitted keyword. A row registers as ``register`` would register it by ID.
        With ``replace=True``, every row's experiment must already be registered, once per
        table, and each row replaces its registration as ``register(..., replace=True)``
        does, with the same refusals. Every row is checked: the refusal is the first
        refusing row's, and its context's ``rows`` lists each refusing row's ``position``,
        ``experiment_id``, ``code`` and ``field``.
        """
        method = "ExperimentArchive.register_frame"
        rows = frame_rows(
            frame, method=method, columns=_REGISTER_COLUMNS, required=_REGISTER_REQUIRED
        )
        replaced: set[object] = set()

        def register_row(model: str, row: FrameRow, refused: Collection[str]) -> None:
            fields = dict(row.cells)
            if "experiment_id" not in fields:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.missing"], model=model, field="experiment_id"
                )
            experiment_id = fields.pop("experiment_id")
            _require_name(model, "experiment_id", experiment_id)
            if replace:
                if experiment_id in replaced:
                    refuse(
                        DUPLICATE_ENTRY,
                        kind="experiment",
                        name=experiment_id,
                        field="experiment_id",
                        action="remove the repeated row",
                    )
                replaced.add(experiment_id)
                if experiment_id not in self._entries:
                    refuse(
                        MISSING_ENTRY,
                        model=model,
                        field="experiment_id",
                        kind="experiment",
                        name=experiment_id,
                        action="register it with register_frame without replace=True first",
                    )
            for name in _REGISTER_REQUIRED:
                if name != "experiment_id" and name not in fields:
                    refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=model, field=name)
            require_row_times(row, model, _REGISTER_TIMES)
            self._register(
                cast(str, experiment_id),
                method=model,
                replace=replace,
                table_row=True,
                **cast(dict[str, Any], fields),
            )
            if experiment_id in refused:
                # An earlier row with this ID refused, so its repeat is caught here.
                refuse(
                    DUPLICATE_ENTRY,
                    kind="experiment",
                    name=experiment_id,
                    field="experiment_id",
                    action=_FRAME_DUPLICATE,
                )

        before = dict(self._entries)
        try:
            check_rows(method, rows, register_row, kept="registered")
        except BaseException:
            # ``_register`` changes only the experiments, so this restores the archive.
            self._entries = before
            raise

    def _require_program(self, model: str, program: object) -> None:
        _require_name(model, "program", program)
        if program not in self._programs:
            refuse(
                MISSING_ENTRY,
                model=model,
                field="program",
                kind="program",
                name=program,
                action="add it with add_program first",
            )

    def _register(  # noqa: PLR0913
        self,
        experiment: str | Experiment,
        *,
        method: str,
        program: str,
        setting: str,
        independence_group: str,
        protocol_id: str | None = None,
        registered_at: datetime,
        planned_control: int | None = None,
        planned_treatment: int | None = None,
        enrollment_start: datetime | None = None,
        control: str | None = None,
        treatment: str | None = None,
        registration_available_at: datetime | None = None,
        rule_id: str | None = None,
        rule_version: str | None = None,
        rule_available_at: datetime | None = None,
        backfilled: bool = False,
        methods: Mapping[str, Method] | None = None,
        replace: bool = False,
        table_row: bool = False,
    ) -> None:
        """Record one experiment; every refusal of a field names ``method`` as its model."""
        self._require_program(method, program)
        if not isinstance(experiment, str | Experiment):
            refuse(
                MODEL_FIELD_REFUSALS["model.field.type"],
                model=method,
                field="experiment",
                value=experiment,
                constraint="an experiment ID or an Experiment",
            )
        experiment_id = experiment if isinstance(experiment, str) else experiment.experiment_id
        _require_name(method, "experiment", experiment_id)
        if isinstance(experiment, Experiment):
            if experiment_id in _DEFAULT_EXPERIMENT_IDS:
                refuse(_PLACEHOLDER, experiment_id=experiment_id)
            arms = declared_arms(experiment.design)
            if arms is None:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.type"],
                    model=method,
                    field="experiment",
                    value=experiment_id,
                    constraint=(
                        "a design naming its control arm as a non-empty string and any "
                        "allocation as a mapping keyed by arm name"
                    ),
                )
            control, treatment = _experiment_arms(
                self._programs[program],
                arms,
                experiment_id,
                method=method,
                control=control,
                treatment=treatment,
            )
        require_aware(method, "registered_at", registered_at)
        for field, value in (
            ("enrollment_start", enrollment_start),
            ("registration_available_at", registration_available_at),
        ):
            if value is not None:
                require_aware(method, field, value)
        _require_past(method, "registered_at", registered_at)
        if registration_available_at is not None:
            _require_past(method, "registration_available_at", registration_available_at)
        current = self._entries.get(experiment_id)
        if current is not None and not replace:
            refuse(
                DUPLICATE_ENTRY,
                kind="experiment",
                name=experiment_id,
                field="experiment_id" if table_row else "experiment",
                action=_FRAME_DUPLICATE if table_row else _REGISTER_DUPLICATE,
            )
        declared = self._programs[program]
        stored_methods = _stored_methods(
            method,
            experiment_id,
            declared,
            methods,
            {} if current is None or isinstance(experiment, Experiment) else current.methods,
        )
        open_only = {} if current is None else current.unmeasured_only_while_open
        if isinstance(experiment, Experiment):
            stored_methods = _experiment_methods(experiment, declared, methods)
            open_only = _unmeasured_only_while_open(experiment, declared)
        override = _declared_rule(
            method,
            _NO_RULE if current is None else _rule_of(current),
            rule_id,
            rule_version,
            rule_available_at,
        )
        if rule_id is not None and (rule_id, rule_version) == (
            declared.rule_id,
            declared.rule_version,
        ):
            # The route to drop an override; only add_program dates the program's rule.
            if rule_available_at is not None and rule_available_at != declared.rule_available_at:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.range"],
                    model=method,
                    field="rule_available_at",
                    value=rule_available_at,
                    constraint=(
                        "unset when restating the program's rule; re-date that rule "
                        "with add_program"
                    ),
                )
            override = _NO_RULE
        if registration_available_at is None and current is not None:
            registration_available_at = current.registration_available_at
        recorded = (
            {} if current is None else {field: getattr(current, field) for field in _RECORDED}
        )
        entry = _build(
            _Entry,
            method,
            program=program,
            setting=setting,
            independence_group=independence_group,
            protocol_id=protocol_id,
            registered_at=registered_at,
            registration_available_at=registration_available_at,
            planned_control=planned_control,
            planned_treatment=planned_treatment,
            enrollment_start=enrollment_start,
            control=control,
            treatment=treatment,
            rule_id=override[0],
            rule_version=override[1],
            rule_available_at=override[2],
            backfilled=backfilled,
            methods=stored_methods,
            unmeasured_only_while_open=open_only,
            **recorded,
        )
        if len(set(_arms(declared, entry))) == 1:
            # A table row names itself and the arm column it set.
            arm_column = "treatment" if treatment is not None else "control"
            row = {"model": method, "field": arm_column} if table_row else {}
            refuse(_TARGET, experiment_id=experiment_id, reason=_SAME_ARMS, **row)
        if current is not None:
            _refuse_redating(
                experiment_id,
                current,
                _effective_rule(current, self._programs[current.program]),
                _effective_rule(entry, declared),
            )
        self._check_candidate(
            experiment_id, entry, declared, method=method, registration_moved=current is not None
        )
        if current is not None:
            seen = current.run is not None or bool(current.removed_runs)
            if seen and entry.methods != current.methods:
                refuse(_METHOD_FIXED, name=experiment_id, action=_METHOD_FIXED_ROUTE)
            if current.run is not None and not _only_corrects_availability_or_rule(current, entry):
                refuse(
                    DUPLICATE_ENTRY, kind="experiment", name=experiment_id, action=_REPLACE_WITH_RUN
                )
            if program != current.program and (current.excluded or current.removed_runs):
                # Its exclusion or removed runs belong to the original program's record.
                refuse(
                    DUPLICATE_ENTRY,
                    kind="experiment",
                    name=experiment_id,
                    action="its history stays with its program; register it under a new ID",
                )
        self._entries[experiment_id] = entry

    def add_run(
        self,
        store: ResultsStore,
        run: RunRecord | SavedRun,
        *,
        paired: JointCapture | None = None,
        pinned_at: datetime | None = None,
    ) -> None:
        """Check a saved run against its experiment and record it, pinned now or at ``pinned_at``.

        ``run`` is a run record or an item from ``store.saved_runs``. The run is
        reopened from ``store`` by its key, so it must be saved there; the reopened run
        is the one checked and recorded. A listed item whose stored run changed since it
        was listed is refused; list the store's runs again.

        Pass ``paired`` exactly when the run was saved with paired outcomes: the
        ``JointCapture`` it was saved from, or one replayed from the payload that
        ``capture.to_payload()`` exported when it was saved. Its summary is written to
        ``paired_dir``.

        ``pinned_at`` declares when the run's result became available to decisions, as
        an existing catalog recorded it; leave it unset to pin the run now, or at its
        ``committed_at`` if the saving machine's clock ran slightly ahead (a run saved
        more than a few minutes ahead of the current time is refused). A run from a
        catalog takes the catalog's pin, never the run's ``committed_at``, which is only
        when it was saved. The pin must have a time zone and fall on or after the
        run's ``committed_at``, the experiment's ``registered_at`` unless the registration
        is backfilled, and its latest run removal, and not in the future (an undated pin
        set to ``committed_at`` may sit up to a few minutes ahead). When no decision, stop or
        integrity finding is recorded, ``decision_roster`` derives the decision from this
        run's plan and dates it no earlier than the pin.

        Each program metric the experiment declares CUPED for must have that estimate in
        the run; otherwise the run is refused with the code ``records`` would give. A
        metric left unadjusted whose run ``records`` will refuse with
        ``synthesis.target_mismatch`` is recorded with a
        ``portfolio.archive.run_method_mismatch`` warning.
        """
        experiment_id = run.experiment_id
        entry = self._entries.get(experiment_id)
        if entry is None:
            refuse(
                MISSING_ENTRY,
                model="ExperimentArchive.add_run",
                kind="experiment",
                name=experiment_id,
                action="register it first",
            )
        if entry.excluded is not None:
            refuse(
                DUPLICATE_ENTRY,
                kind=_EXCLUDED,
                name=experiment_id,
                action="it is excluded, so a run cannot be added to it",
            )
        if entry.run is not None:
            refuse(
                DUPLICATE_ENTRY,
                kind="run for experiment",
                name=experiment_id,
                action="remove it with remove_run before adding another",
            )
        if pinned_at is not None:
            require_aware("ExperimentArchive.add_run", "pinned_at", pinned_at)
            _require_past("ExperimentArchive.add_run", "pinned_at", pinned_at)
        pin = _now() if pinned_at is None else pinned_at
        if entry.removed_runs and pin < entry.removed_runs[-1].removed_at:
            latest = entry.removed_runs[-1]
            when = f"when run {latest.run_id} was removed"
            _out_of_order(experiment_id, "archive pin", pin, on_or_after(latest.removed_at, when))
        handle = store.open_run(experiment_id, run.analysis_spec_hash, run.run_id)
        reopened = handle.run
        if isinstance(run, SavedRun) and reopened.manifest_hash != run.manifest_hash:
            refuse(
                RUN_MISMATCH,
                experiment_id=experiment_id,
                reason=(
                    f"the run stored at this key has manifest hash {reopened.manifest_hash}, "
                    f"not the listed {run.manifest_hash}; list the store's runs again"
                ),
            )
        if pinned_at is None:
            now = _now()
            if reopened.committed_at - now > _CLOCK_SKEW:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.range"],
                    model="ExperimentArchive.add_run",
                    field="pinned_at",
                    value=reopened.committed_at,
                    constraint=(
                        f"on or before {utc_iso(now + _CLOCK_SKEW)}, the current time "
                        "plus the clock difference allowed; the run was saved later than that"
                    ),
                )
            pin = max(pin, reopened.committed_at)
        elif pin < reopened.committed_at:
            saved = on_or_after(reopened.committed_at, "when the run was saved")
            _out_of_order(experiment_id, "archive pin", pin, saved)
        if (paired is None) != (reopened.joint_evidence_sha256 is None):
            reason = (
                "the run was saved with paired outcomes; pass the JointCapture it was saved "
                "from, or one replayed from the payload it exported, as paired="
                if paired is None
                else "the run was saved without paired outcomes; omit paired="
            )
            refuse(RUN_MISMATCH, experiment_id=experiment_id, reason=reason)
        payload = None if paired is None else paired.to_payload()
        joint = None if payload is None else JointCapture.replay(payload, run=handle)
        registration = self._registration(experiment_id, reopened.manifest_hash)
        TrialEvidence.capture(registration, reopened, joint=joint)
        members = [
            self._members(
                entry.program, [(experiment_id, entry)], metric, "ExperimentArchive.add_run"
            )[0]
            for metric in self._programs[entry.program].metrics
        ]
        mismatches = _declared_mismatches(members, handle.envelope())
        row = _RunRow(
            analysis_spec_hash=reopened.analysis_spec_hash,
            run_id=reopened.run_id,
            manifest_hash=reopened.manifest_hash,
            pinned_at=pin,
        )
        candidate = entry.model_copy(update={"run": row})
        self._check_candidate(
            experiment_id,
            candidate,
            self._programs[entry.program],
            method="ExperimentArchive.add_run",
        )
        for context in mismatches:
            warn(_RUN_METHOD_MISMATCH, context=context, skip_file_prefixes=PACKAGE_FRAMES)
        if payload is not None:
            self._write_paired(payload, reopened.manifest_hash)
        self._entries[experiment_id] = candidate

    def remove_run(self, experiment_id: str, *, at: datetime, note: str) -> None:
        """Move an experiment's run to its removed runs; the experiment stays, without a run.

        ``at`` and ``note`` record when and why; ``at`` cannot precede the time the run
        was pinned or be in the future. A run removed by mistake can be added again and
        removed later; the same run cannot be removed twice at one ``at``.
        """
        require_aware("ExperimentArchive.remove_run", "at", at)
        _require_past("ExperimentArchive.remove_run", "at", at)
        _require_name("ExperimentArchive.remove_run", "note", note)
        entry = self._entries.get(experiment_id)
        if entry is None:
            refuse(
                MISSING_ENTRY,
                model="ExperimentArchive.remove_run",
                kind="experiment",
                name=experiment_id,
                action="register it first",
            )
        if entry.run is None:
            refuse(
                MISSING_ENTRY,
                model="ExperimentArchive.remove_run",
                kind="run for experiment",
                name=experiment_id,
                action="add it with add_run first",
            )
        removed = _RemovedRun(**dict(entry.run), removed_at=at, note=note)
        if any(
            (row.removed_at, row.run_id) == (removed.removed_at, removed.run_id)
            for row in entry.removed_runs
        ):
            refuse(
                DUPLICATE_ENTRY,
                kind="removed run",
                name=removed.run_id,
                action="it was already removed at that time; pass a different at=",
            )
        candidate = _Entry.model_validate(
            dict(entry) | {"run": None, "removed_runs": (*entry.removed_runs, removed)}
        )
        self._check_candidate(
            experiment_id,
            candidate,
            self._programs[entry.program],
            method="ExperimentArchive.remove_run",
        )
        self._entries[experiment_id] = candidate

    def exclude(self, experiment_id: str, *, reason: str, at: datetime) -> None:
        """Leave an experiment out of every replication set and corpus.

        ``reason`` and ``at`` record why and when; each set states them in its
        ``inclusion_rule``. ``at`` cannot precede the registration, unless it is
        backfilled, or the latest run removal, or be in the future. The decision roster
        adds the exclusion as a stop at ``at`` with ``reason``; a recorded decision or an
        earlier stop takes precedence. A recorded run must be removed first; once a
        removed run exists its result was seen, so the program's sets and corpus can no
        longer claim ``selection="outcome_independent"``.
        An exclusion cannot be undone.
        """
        require_aware("ExperimentArchive.exclude", "at", at)
        _require_past("ExperimentArchive.exclude", "at", at)
        _require_name("ExperimentArchive.exclude", "reason", reason)
        entry = self._entries.get(experiment_id)
        if entry is None:
            refuse(
                MISSING_ENTRY,
                model="ExperimentArchive.exclude",
                kind="experiment",
                name=experiment_id,
                action="register it first",
            )
        if entry.run is not None:
            refuse(
                DUPLICATE_ENTRY,
                kind="run for experiment",
                name=experiment_id,
                action="remove it with remove_run first, which records when and why",
            )
        if entry.excluded is not None:
            refuse(
                DUPLICATE_ENTRY,
                kind=_EXCLUDED,
                name=experiment_id,
                action=f"it was excluded on {entry.excluded.at.date().isoformat()}",
            )
        candidate = entry.model_copy(update={"excluded": _Exclusion(at=at, reason=reason)})
        self._check_candidate(
            experiment_id,
            candidate,
            self._programs[entry.program],
            method="ExperimentArchive.exclude",
        )
        self._entries[experiment_id] = candidate

    @staticmethod
    def _check_entry_order(
        experiment_id: str, entry: _Entry, *, registration_moved: bool = False
    ) -> None:
        """Refuse an entry whose pins, removals and exclusion are out of order.

        Reads no store, so a pin before its run was saved is left to ``add_run``, as is
        a pin before the previous removal, which files from earlier versions can hold.
        ``registration_moved`` names a corrected ``registered_at`` as the late fact. A
        backfilled registration may follow its pins and exclusion.
        """
        registered_at = entry.registered_at
        registration = "when the experiment was registered"
        current = () if entry.run is None else (entry.run,)
        for row in (*entry.removed_runs, *current):
            if row.pinned_at < registered_at and not entry.backfilled:
                if registration_moved:
                    added = on_or_before(row.pinned_at, f"when run {row.run_id} was pinned")
                    _out_of_order(experiment_id, "registration", registered_at, added)
                limit = on_or_after(registered_at, registration)
                _out_of_order(experiment_id, "archive pin", row.pinned_at, limit)
        for row in entry.removed_runs:
            if row.removed_at < row.pinned_at:
                added = on_or_after(row.pinned_at, f"when run {row.run_id} was pinned")
                _out_of_order(experiment_id, "run removal", row.removed_at, added)
        excluded = entry.excluded
        if excluded is None:
            return
        if excluded.at < registered_at and not entry.backfilled:
            if registration_moved:
                recorded = on_or_before(excluded.at, "when its exclusion was recorded")
                _out_of_order(experiment_id, "registration", registered_at, recorded)
            limit = on_or_after(registered_at, registration)
            _out_of_order(experiment_id, "exclusion", excluded.at, limit)
        if entry.removed_runs and excluded.at < entry.removed_runs[-1].removed_at:
            latest = entry.removed_runs[-1]
            removed = on_or_after(latest.removed_at, f"when run {latest.run_id} was removed")
            _out_of_order(experiment_id, "exclusion", excluded.at, removed)

    @staticmethod
    def _check_candidate(
        experiment_id: str,
        candidate: _Entry,
        program: _Program,
        *,
        method: str,
        registration_moved: bool = False,
    ) -> None:
        """Refuse an entry that recording its facts would refuse; ``method`` names the caller.

        Runs the archive's own ordering check, then the checks ``summarize_decisions``
        makes, so the archive in memory always passes both. Only an entry holding a
        decision needs a decision rule.
        """
        ExperimentArchive._check_entry_order(
            experiment_id, candidate, registration_moved=registration_moved
        )
        if candidate.registration_available_at is not None:
            # The declared time; the effective one can be raised by the rule's adoption.
            _check_registration(
                experiment_id=experiment_id,
                registered_at=candidate.registered_at,
                registration_available_at=candidate.registration_available_at,
            )
        decision = candidate.decision
        if decision is None:
            _check_timeline(_timeline(experiment_id, candidate, program))
            return
        rule_id, rule_version, adopted_at = _required_rule(
            experiment_id, candidate, program, method
        )
        declared = _declared_availability(candidate)
        if (
            (decision.rule_id, decision.rule_version) == (rule_id, rule_version)
            and decision.occurred_at < adopted_at
            and (adopted_at > declared or candidate.backfilled)
        ):
            adopted = on_or_after(
                adopted_at, "when its decision rule was adopted (rule_available_at)"
            )
            _out_of_order(experiment_id, "decision", decision.occurred_at, adopted)
        _check_experiment(_portfolio_experiment(experiment_id, candidate, program))

    def _registered(self, experiment_id: str, method: str) -> _Entry:
        entry = self._entries.get(experiment_id)
        if entry is None:
            refuse(
                MISSING_ENTRY,
                model=method,
                kind="experiment",
                name=experiment_id,
                action="register it first",
            )
        return entry

    def record(
        self,
        experiment_id: str,
        event: TerminalDecision | ExperimentStop | DeploymentEvent | IntegrityFinding,
    ) -> None:
        """Record a decision, stop, launch or integrity finding of a registered experiment.

        ``event`` is a ``TerminalDecision``, ``ExperimentStop``, ``DeploymentEvent`` or
        ``IntegrityFinding``; neither its ``occurred_at`` nor its ``available_at`` can be
        in the future, and both must fall in the order ``summarize_decisions`` requires.
        An experiment holds at most one decision, which must be under its decision rule
        (the program's, or its own override); stops, launches and findings need no rule.
        An event equal to a recorded one is refused. To correct a fact, remove it with
        ``remove_event`` and record it again.
        """
        self._record_event(experiment_id, event, method="ExperimentArchive.record")

    def record_frame(self, frame: IntoDataFrame) -> None:
        """Record every event in a table, one row per event, or none when a row refuses.

        Columns are ``experiment_id``; ``event``, one of ``"decision"``, ``"stop"``,
        ``"integrity finding"`` and ``"deployment"``; ``occurred_at``; ``available_at``;
        and the fields of the events: ``outcome``, ``rule_id``, ``rule_version``,
        ``reason`` and ``validation_link`` for a decision, ``reason`` for a stop or
        finding, ``launched`` for a deployment. A null cell is an omitted field. A row
        records as ``record`` would record it. A decision with evidence is recorded with
        ``record``. Every row is checked: the refusal is the first refusing row's, and
        its context's ``rows`` lists each refusing row's ``position``, ``experiment_id``,
        ``code`` and ``field``.
        """
        method = "ExperimentArchive.record_frame"
        rows = frame_rows(frame, method=method, columns=_EVENT_COLUMNS, required=_EVENT_REQUIRED)
        # Each experiment's earlier rows: "decision" for a decision row, read or not, since
        # an experiment holds one; the event itself for any other row that was read.
        earlier: dict[str, list[object]] = {}

        def record_row(model: str, row: FrameRow, refused: Collection[str]) -> None:
            fields = dict(row.cells)
            if "experiment_id" not in fields:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.missing"], model=model, field="experiment_id"
                )
            experiment_id = fields.pop("experiment_id")
            _require_name(model, "experiment_id", experiment_id)
            if "event" not in fields:
                refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=model, field="event")
            label = fields.pop("event")
            if not isinstance(label, str) or label not in _EVENT_LABELS:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.literal"],
                    model=model,
                    field="event",
                    value=label,
                    constraint="'decision', 'stop', 'integrity finding' or 'deployment'",
                )
            seen = earlier.setdefault(cast(str, experiment_id), [])
            repeated = label in seen
            if label == "decision":
                seen.append(label)
            require_row_times(row, model, _EVENT_TIMES)
            for name in _EVENT_TIMES:
                if name in fields:
                    # The row's own check would raise a zone-less time uncoded.
                    require_aware(model, name, fields[name])
            kind = _EVENT_LABELS[label]
            event = kind.model_validate(_build(_EVENT_ROWS[label], model, **fields).model_dump())
            if label != "decision":
                repeated = event in seen
                seen.append(event)
            self._record_event(cast(str, experiment_id), event, method=model, table_row=True)
            if repeated and experiment_id in refused:
                # An earlier row of this event refused, so its repeat is caught here.
                refuse(
                    DUPLICATE_ENTRY,
                    kind=f"{label} recorded for experiment",
                    name=experiment_id,
                    action=_EVENT_FRAME_DUPLICATE,
                )

        before = dict(self._entries)
        try:
            check_rows(method, rows, record_row, kept="recorded")
        except BaseException:
            # ``_record_event`` changes only the experiments, so this restores the archive.
            self._entries = before
            raise

    def _record_event(
        self,
        experiment_id: str,
        event: TerminalDecision | ExperimentStop | DeploymentEvent | IntegrityFinding,
        *,
        method: str,
        table_row: bool = False,
    ) -> None:
        """Record one event; every refusal of a field names ``method`` as its model."""
        entry = self._registered(experiment_id, method)
        row, field, label = _event_row(method, event)
        _require_past(method, "occurred_at", row.occurred_at)
        _require_past(method, "available_at", row.available_at)
        recorded = getattr(entry, field)
        if field == "decision":
            repeated, kept = recorded is not None, row
        else:
            repeated, kept = row in recorded, (*recorded, row)
        if repeated:
            refuse(
                DUPLICATE_ENTRY,
                kind=f"{label} recorded for experiment",
                name=experiment_id,
                action=_EVENT_FRAME_DUPLICATE if table_row else _RECORD_DUPLICATE,
            )
        candidate = _Entry.model_validate(dict(entry) | {field: kept})
        self._check_candidate(
            experiment_id, candidate, self._programs[entry.program], method=method
        )
        self._entries[experiment_id] = candidate

    def remove_event(
        self,
        experiment_id: str,
        event: TerminalDecision | ExperimentStop | DeploymentEvent | IntegrityFinding,
    ) -> None:
        """Remove the recorded event equal to ``event``, as ``recorded_events`` lists it.

        Times are compared as instants, whatever their time zone. The stop the decision
        roster shows for an exclusion is not a recorded event.
        """
        method = "ExperimentArchive.remove_event"
        entry = self._registered(experiment_id, method)
        row, field, label = _event_row(method, event)
        recorded = getattr(entry, field)
        if field == "decision":
            found, kept = recorded == row, None
        else:
            found, kept = row in recorded, tuple(item for item in recorded if item != row)
        if not found:
            refuse(
                MISSING_ENTRY,
                model=method,
                kind=f"recorded {label} equal to the one given for experiment",
                name=experiment_id,
                action="list the recorded events with recorded_events",
            )
        candidate = _Entry.model_validate(dict(entry) | {field: kept})
        self._check_candidate(
            experiment_id, candidate, self._programs[entry.program], method=method
        )
        self._entries[experiment_id] = candidate

    def recorded_events(
        self, experiment_id: str
    ) -> tuple[TerminalDecision | ExperimentStop | DeploymentEvent | IntegrityFinding, ...]:
        """The experiment's recorded decision, then its stops, integrity findings and launches.

        Each kind is listed in file order, as the ledger types ``remove_event`` takes. Needs
        no decision rule and reads no store.
        """
        return _recorded_events(
            self._registered(experiment_id, "ExperimentArchive.recorded_events")
        )

    def _with_derived(
        self,
        store: ResultsStore,
        experiment_id: str,
        *,
        row: _RunRow | None,
        handle: RunHandle | None = None,
        method: str,
        at: datetime | None = None,
    ) -> PortfolioExperiment:
        """Build a roster entry, deriving a decision from its eligible saved run.

        ``at`` is the cutoff whose visible facts decide eligibility; ``None`` uses them all.
        """
        entry = self._entries[experiment_id]
        program = self._programs[entry.program]
        if not _derivable(entry, program, row, at):
            return _portfolio_experiment(experiment_id, entry, program)
        if handle is None:
            handle, _ = self._open_checked(
                store,
                experiment_id,
                row=cast("_RunRow", row),
                arms=None,
                paired=False,
                method=method,
            )
        run = handle.run
        plan = run.decision_plan
        if plan is None:
            return _portfolio_experiment(experiment_id, entry, program)
        control, treatment = _arms(program, entry)
        if not _decision_arms_match(run, control, treatment):
            return _portfolio_experiment(experiment_id, entry, program)
        verdict = decide(handle, Registration(registration_hash=plan.registration_hash)).program
        derived = _derived_outcome(verdict)
        if derived is None:
            return _portfolio_experiment(experiment_id, entry, program)
        decision = _derived_decision(
            experiment_id,
            entry,
            program,
            cast("_RunRow", row),
            run,
            derived[0],
            derived[1],
        )
        return _portfolio_experiment(experiment_id, entry, program, derived=(decision, run.run_id))

    def decision_roster(
        self, store: ResultsStore, intervention_class: str
    ) -> tuple[PortfolioExperiment, ...]:
        """Every experiment of an intervention class as ``summarize_decisions`` takes it.

        One entry per experiment of every program of the class, sorted by ID, with its
        decision rule and recorded facts; an excluded experiment also carries its exclusion
        as a stop. ``registration_available_at`` is the later of the declared one and the
        decision rule's ``rule_available_at``. Every experiment needs a rule. An undecided
        experiment's current saved run supplies a derived decision when its plan yields one.
        """
        method = "ExperimentArchive.decision_roster"
        programs = self._class_programs(intervention_class, method)
        entries = sorted(
            (item for item in self._entries.items() if item[1].program in programs),
            key=lambda item: item[0],
        )
        for experiment_id, entry in entries:
            _required_rule(experiment_id, entry, programs[entry.program], method)
        return tuple(
            self._with_derived(
                store,
                experiment_id,
                row=entry.run,
                method=method,
            )
            for experiment_id, entry in entries
        )

    def _class_programs(self, intervention_class: str, method: str) -> dict[str, _Program]:
        """The programs of ``intervention_class``, refusing a class the archive lacks."""
        programs = {
            name: program
            for name, program in self._programs.items()
            if program.intervention_class == intervention_class
        }
        if not programs:
            refuse(
                MISSING_ENTRY,
                model=method,
                kind="intervention class",
                name=intervention_class,
                action="add a program of that class with add_program first",
            )
        return programs

    def program_report(
        self,
        store: ResultsStore,
        intervention_class: str,
        *,
        metric: str,
        cutoff: datetime,
        selection: Literal["outcome_independent", "outcome_selected"],
        replications: Sequence[ReplicationComparison] = (),
    ) -> ProgramReport:
        """``summarize_program`` for an intervention class as the archive stood at ``cutoff``.

        The roster is every experiment of every program of the class whose registration
        was available by ``cutoff``, as ``decision_roster`` builds it. Each one's evidence
        is the run on record just before ``cutoff``: pinned before it and not removed
        before it. An experiment with no decision, stop, exclusion or integrity finding
        recorded by ``cutoff`` takes the decision that same run's plan gives, so a run
        added or a decision recorded later does not change the report. Every experiment
        counted needs a decision rule and its program needs ``metric``. Refused before
        any run is read: a cutoff without a time zone, two runs on record at once, and
        ``selection="outcome_independent"`` once a counted experiment was excluded, before
        ``cutoff``, after a run was removed.
        """
        method = "ExperimentArchive.program_report"
        cutoff = _aware_cutoff(cutoff, "the report")
        programs = self._class_programs(intervention_class, method)
        visible = self._visible_at(
            [eid for eid, entry in self._entries.items() if entry.program in programs], cutoff
        )
        for name in sorted({self._entries[eid].program for eid in visible}):
            self._declared_metric(name, metric, method)
        for eid in visible:
            entry = self._entries[eid]
            _required_rule(eid, entry, programs[entry.program], method)
        # Refuse an unsupported or contradicted selection before any run is read.
        EvidenceCorpus(trials=(), selection=selection)
        if selection == "outcome_independent":
            self._refuse_seen_exclusions(visible, cutoff)
        roster = []
        trials = []
        archives = []
        for eid, resolved in self._resolved_at(visible, cutoff):
            trial, availability, handle = self._trial_at(store, eid, resolved, method=method)
            row = None if handle is None else resolved.rows[0]
            roster.append(
                self._with_derived(store, eid, row=row, handle=handle, method=method, at=cutoff)
            )
            if trial is not None:
                trials.append(trial)
            if availability is not None:
                archives.append(availability)
        return _summarize_program(
            roster,
            EvidenceCorpus(trials=tuple(trials), selection=selection),
            cutoff=cutoff,
            archives=archives,
            metric=metric,
            replications=replications,
            open_windows={
                eid: digest
                for eid in visible
                if (digest := self._entries[eid].unmeasured_only_while_open.get(metric))
            },
        )

    def _visible_at(self, experiment_ids: Sequence[str], cutoff: datetime) -> tuple[str, ...]:
        """The experiments whose effective registration was available by ``cutoff``, by ID."""
        visible = []
        for eid in experiment_ids:
            entry = self._entries[eid]
            if _registered_by(_timeline(eid, entry, self._programs[entry.program]), cutoff):
                visible.append(eid)
        return tuple(sorted(visible))

    def _resolved_at(
        self, experiment_ids: Sequence[str], cutoff: datetime | None
    ) -> tuple[tuple[str, _OnRecord], ...]:
        """What is on record just before ``cutoff``, or now when it is None; refuses two runs
        at once, reads no store."""
        resolved = []
        for eid in experiment_ids:
            on_record = _on_record(self._entries[eid], cutoff, inclusive=False)
            if len(on_record.rows) > 1:
                self._refuse_overlap(eid, on_record, inclusive=False)
            resolved.append((eid, on_record))
        return tuple(resolved)

    def _trial_at(
        self, store: ResultsStore, experiment_id: str, resolved: _OnRecord, *, method: str
    ) -> tuple[TrialEvidence | None, TrialAvailability | None, RunHandle | None]:
        """The corpus trial, report entry and opened run for what is on record at a cutoff.

        No trial once excluded, ``run_not_added`` without a run on record; the run on
        record is opened once, and its handle returned for the decision it derives.
        """
        if resolved.exclusion is not None:
            return None, _trial_availability(experiment_id, resolved, None), None
        if not resolved.rows:
            trial = TrialEvidence(
                registration=self._registration(experiment_id, None),
                unavailable_reason=RUN_NOT_ADDED,
            )
            return trial, _trial_availability(experiment_id, resolved, None), None
        handle, trial = self._open_checked(
            store, experiment_id, row=resolved.rows[0], arms=None, paired=True, method=method
        )
        return trial, _trial_availability(experiment_id, resolved, handle.run), handle

    def combine(  # noqa: PLR0913
        self,
        program: str,
        *,
        store: ResultsStore | None = None,
        summaries: IntoDataFrame | None = None,
        metric: str | None = None,
        model: Literal["common", "exchangeable"] = "exchangeable",
        scale: Literal["difference", "percent"],
        selection: Literal["outcome_independent"] = "outcome_independent",
        experiments: Sequence[str] | None = None,
        inclusion_rule: str | None = None,
        independence_basis: str | None = None,
        model_rationale: str | None = None,
        setting_effects: Literal["approximately_normal", "unspecified"] | None = None,
        setting_effects_rationale: str | None = None,
        new_setting_independent_draw: bool | None = None,
        planned_split: tuple[int, int] | Mapping[str, tuple[int, int]] | None = None,
    ) -> SynthesisResult:
        """Combine a program's recorded runs, summary table rows, or both into one result.

        Builds the set ``replication_set`` builds, with ``dependence="independent"``
        because each experiment's ``independence_group`` states it, and refuses the
        set's own hazards before reading any run or row. ``metric`` defaults to the
        program's only metric. ``selection`` is your claim that the experiments were
        chosen without using results. ``result.roster`` and ``result.records`` hold the
        set and the records read. Pass ``store``, ``summaries`` or both.

        ``summaries`` is a table with one row per experiment: ``experiment_id``,
        ``n_control`` and ``n_treatment`` (units analyzed per arm, at least 2), then
        either ``mean_*`` and ``sd_*`` (sample SD, n - 1) or, for a metric whose values
        are 0 or 1, ``successes_*``. ``assigned_control`` and ``assigned_treatment``,
        given together and at least the analyzed counts, are the units assigned; without
        them every assigned unit is taken to be analyzed. ``stopped_early=True`` names the
        experiment in the caution ``synthesis.monitored``, also when its run is used in
        place of the row, and treats its assigned units without an outcome as those of an
        experiment checked as it ran. A ``metric`` column keeps only
        rows for the combined metric. Rows for experiments outside the set are ignored.
        Every kept row is checked before any run is read: the refusal is the first
        refusing row's, with every refusing row in its context's ``rows``. Every
        experiment's evidence is then chosen before any run is read or row computed.

        An experiment's record is its run when ``store`` is given and a run is recorded;
        its row is then ignored. Without ``store``, rows are used and recorded runs are
        not read. Otherwise its row is computed as a run of the same moments would be,
        allocated by the registered planned counts when both are set; an experiment
        declaring CUPED is unavailable with reason ``summary_not_adjusted``, since a row
        holds no covariate. Without a run or row it is missing: with reason
        ``run_not_added`` and the removal's date and note when its run was removed, else
        ``summary_missing`` when ``summaries`` is given, whose context's
        ``table_metrics`` lists the metrics of the table's rows for it, else
        ``run_not_added``. The result notes, for this session only, the experiments
        computed from rows, those without assigned counts, the rows ignored for a run
        and how many rows matched no experiment; ``to_json`` leaves the notes out and
        ``from_json`` returns none.

        ``planned_split`` is the planned (control, treatment) ratio of units, such as
        ``(1, 9)``, that a row's assignment is checked against when its experiment has
        no registered planned counts; a mapping gives one per experiment ID. Registered
        planned counts take precedence, and a run is checked against its own design.
        Without either, the row's assignment is not checked and ``result.cautions``
        names the experiment.

        For ``model="exchangeable"``, leaving ``setting_effects`` or
        ``new_setting_independent_draw`` unset assumes roughly Normal setting effects
        and a new setting like a random draw from these; ``result.cautions`` names each
        assumption an interval relies on. Pass ``"unspecified"`` or ``False`` to
        withhold the intervals that need it.
        """
        read = self._read_set(
            program,
            method="ExperimentArchive.combine",
            model=model,
            scale=scale,
            selection=selection,
            keep_refusals=False,
            store=store,
            summaries=summaries,
            metric=metric,
            experiments=experiments,
            inclusion_rule=inclusion_rule,
            independence_basis=independence_basis,
            model_rationale=model_rationale,
            setting_effects=setting_effects,
            setting_effects_rationale=setting_effects_rationale,
            new_setting_independent_draw=new_setting_independent_draw,
            planned_split=planned_split,
        )
        # Without kept refusals, every member has its record.
        result = synthesize(read.roster, cast("tuple[Replication, ...]", read.records))
        _note_summary_rows(result, read.summary_rows)
        return result

    def track_record(
        self,
        program: str,
        *,
        store: ResultsStore | None = None,
        summaries: IntoDataFrame | None = None,
        metric: str | None = None,
        experiments: Sequence[str] | None = None,
        inclusion_rule: str | None = None,
        planned_split: tuple[int, int] | Mapping[str, tuple[int, int]] | None = None,
        as_of: datetime | None = None,
        scale: Literal["difference", "percent"] = "difference",
    ) -> TrackRecord:
        """What a program's experiments achieved, what the next similar one may do, and
        how often they won.

        Selects and reads the experiments as ``combine`` does, from ``store``, ``summaries``
        or both, on ``scale``, and judges each one alone. One that cannot be
        used is left out and named with its reason: no run or row, no estimate, a failed
        assignment check, units lost after assignment, or a run ``combine`` would refuse.
        One whose result is less certain is included and named in a caution: assignment
        not checked, fewer than 2,000 units in the smaller group, a covariate that differs
        between groups under CUPED, CUPED with unequal groups, checked as it ran or
        stopped early, or a recorded stop. A CUPED experiment with unequal groups uses its
        unadjusted estimate when the smaller group has fewer than 1,000 units, or when too
        many such experiments would bias the average; one without that estimate is left
        out. A metric not declared with ``finite_variance`` is assumed to have it;
        declared infinite, both lines are unavailable. An experiment whose outcome is
        capped unlike most of those with an estimate, no cap counting as one cap, is left
        out; with no single most common cap the set refuses, and ``experiments`` chooses.
        Other problems of the whole set refuse as in ``combine``.

        ``scale="percent"`` gives each effect as a log ratio of the group means, shown by
        ``track_record_table`` as a percent change. The two lines then use each unadjusted
        lift less its small-sample bias, the average's range is widened for skewed
        outcomes, and it is withheld, keeping the estimate, when the bias left after the
        correction is too large for it; read it with ``scale="difference"`` then. Every
        CUPED experiment whose slope was fitted to unequal groups uses its unadjusted
        estimate. A metric not
        declared with ``positive_ratio_scale`` is assumed to have it; declared without it,
        both lines are unavailable. ``shipped_impact`` needs the difference scale.

        ``as_of`` gives the record as the archive stood then: the experiments registered
        by then, each with the run on record just before it, and the decisions, launches
        and stops available by then. An imported run counts from its ``pinned_at``.
        Summary rows carry no date and are named in a caution. Without ``as_of`` the
        record is taken now, and ``as_of`` holds that time. Decisions derived from saved
        runs need ``store``; experiments without a decision rule are left out of
        ``decisions`` and named in a caution.
        """
        method = "ExperimentArchive.track_record"
        cutoff = _now() if as_of is None else _aware_cutoff(as_of, "the track record")
        at = None if as_of is None else cutoff
        read = self._read_set(
            program,
            method=method,
            model="exchangeable",
            scale=scale,
            selection="outcome_independent",
            keep_refusals=True,
            store=store,
            summaries=summaries,
            metric=metric,
            experiments=experiments,
            inclusion_rule=inclusion_rule,
            planned_split=planned_split,
            at=at,
        )
        members = read.roster.members
        resolved = dict(self._resolved_at([member.experiment_id for member in members], at))
        roster: list[PortfolioExperiment] = []
        without_rule: list[str] = []
        launches = {}
        stopped = []
        alternatives = {}
        for member, record in zip(members, read.records, strict=True):
            eid = member.experiment_id
            entry = self._entries[eid]
            declared = self._programs[entry.program]
            handle = read.handles.get(eid)
            if _effective_rule(entry, declared) is None:
                without_rule.append(eid)
            else:
                # Only a run already opened derives a decision, so none is opened twice.
                row = None if handle is None else resolved[eid].rows[0]
                roster.append(
                    self._with_derived(
                        cast("ResultsStore", store),
                        eid,
                        row=row,
                        handle=handle,
                        method=method,
                        at=cutoff,
                    )
                )
            launches[eid] = deployment_status(_timeline(eid, entry, declared), cutoff)
            if any(stop.available_at <= cutoff for stop in entry.stops):
                stopped.append(eid)
            if handle is not None and isinstance(record, Replication) and needs_unadjusted(record):
                alternatives[eid] = unadjusted_alternative(
                    member,
                    handle.envelope(),
                    scale=scale,
                    stopped_early=record.monitored,
                    open_window_metric_hash=entry.unmeasured_only_while_open.get(member.metric),
                )
        return summarize_track_record(
            read.roster,
            read.records,
            alternatives=alternatives,
            decisions=summarize_decisions(roster, as_of=cutoff),
            launches=launches,
            stopped=stopped,
            without_rule=without_rule,
            undated=() if as_of is None else read.summary_rows.used,
            window=self._programs[program].observation_window,
            unit=self._programs[program].randomization_unit,
            as_of=cutoff,
        )

    def _read_set(  # noqa: PLR0913
        self,
        program: str,
        *,
        method: str,
        model: Literal["common", "exchangeable"],
        scale: Literal["difference", "percent"],
        selection: Literal["outcome_independent"],
        keep_refusals: bool,
        store: ResultsStore | None = None,
        summaries: IntoDataFrame | None = None,
        metric: str | None = None,
        experiments: Sequence[str] | None = None,
        inclusion_rule: str | None = None,
        independence_basis: str | None = None,
        model_rationale: str | None = None,
        setting_effects: Literal["approximately_normal", "unspecified"] | None = None,
        setting_effects_rationale: str | None = None,
        new_setting_independent_draw: bool | None = None,
        planned_split: tuple[int, int] | Mapping[str, tuple[int, int]] | None = None,
        at: datetime | None = None,
    ) -> _ReadSet:
        """Build ``program``'s set and read one record per member, as ``combine`` does.

        The set's own hazards refuse before any run or row is read. A member whose run
        or row refuses raises that refusal, or with ``keep_refusals`` has it in place of
        its record. ``at`` reads the archive as it stood then: the experiments registered
        and not excluded by then, each with the run on record just before it. Each run is
        opened once.
        """
        if store is None and summaries is None:
            refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=method, field="store")
        if at is not None:
            at = _aware_cutoff(at, "the set")
        roster = self._replication_set(
            program,
            method=method,
            metric=metric,
            experiments=experiments,
            model=model,
            scale=scale,
            selection=selection,
            inclusion_rule=inclusion_rule,
            dependence="independent",
            independence_basis=independence_basis,
            model_rationale=model_rationale,
            setting_effects=setting_effects,
            setting_effects_rationale=setting_effects_rationale,
            new_setting_independent_draw=new_setting_independent_draw,
            at=at,
        )
        splits = self._planned_splits(program, planned_split, roster.members, method)
        admit_roster(roster)
        resolved = dict(self._resolved_at([member.experiment_id for member in roster.members], at))
        table = (
            None
            if summaries is None
            else read_summaries(
                summaries, method=method, members=roster.members, duplicate=DUPLICATE_ENTRY
            )
        )
        # Every experiment's evidence is chosen before any run is read or row computed:
        # a record decided here, its row, or None for its run.
        chosen: list[Replication | SummaryRow | None] = []
        from_table: list[str] = []
        without_assigned: list[str] = []
        superseded: list[str] = []
        for member in roster.members:
            experiment_id = member.experiment_id
            on_record = resolved[experiment_id]
            row = None if table is None else table.rows.get(experiment_id)
            if store is not None and (table is None or on_record.rows):
                chosen.append(None)
                if row is not None:
                    superseded.append(experiment_id)
                continue
            assert table is not None  # without a store, a table is given
            if row is None:
                # A removed run's date and note say more than that no row was given.
                reason = (
                    EvidenceReason(
                        code=SUMMARY_MISSING,
                        context={"table_metrics": table.other_metrics.get(experiment_id, ())},
                    )
                    if on_record.removal is None
                    else _run_not_added(on_record.removal)
                )
                chosen.append(
                    Replication(member=member, scale=roster.scale, status="missing", reason=reason)
                )
            elif member.method is not None:
                chosen.append(
                    Replication(
                        member=member,
                        scale=roster.scale,
                        status="unavailable",
                        reason=EvidenceReason(code=SUMMARY_NOT_ADJUSTED),
                    )
                )
            else:
                chosen.append(row)
                from_table.append(experiment_id)
                if not row.assigned:
                    without_assigned.append(experiment_id)
        records: list[Replication | CodedError] = []
        handles: dict[str, RunHandle] = {}
        for member, source in zip(roster.members, chosen, strict=True):
            experiment_id = member.experiment_id
            try:
                if source is None:
                    assert store is not None  # a run is chosen only with a store
                    row = None if table is None else table.rows.get(experiment_id)
                    on_record = resolved[experiment_id]
                    handle = self._open_on_record(store, experiment_id, on_record, method)
                    if handle is not None:
                        handles[experiment_id] = handle
                    source = self._record(
                        member,
                        roster.scale,
                        on_record,
                        handle,
                        stopped_early=row is not None and row.stopped_early,
                    )
                elif isinstance(source, SummaryRow):
                    split = splits.get(experiment_id)
                    source = summary_record(member, source, roster.scale, split)
            except CodedError as error:
                if not keep_refusals:
                    raise
                records.append(error)
            else:
                records.append(source)
        return _ReadSet(
            roster,
            tuple(records),
            handles,
            SummaryRows()
            if table is None
            else SummaryRows(
                tuple(from_table), tuple(without_assigned), tuple(superseded), table.unmatched
            ),
        )

    def replication_set(  # noqa: PLR0913
        self,
        program: str,
        *,
        metric: str | None = None,
        experiments: Sequence[str] | None = None,
        model: Literal["common", "exchangeable"],
        scale: Literal["difference", "percent"],
        selection: Literal["outcome_independent", "outcome_selected", "unknown"],
        inclusion_rule: str | None = None,
        dependence: Literal["independent", "dependent", "unknown"] = "independent",
        independence_basis: str | None = None,
        model_rationale: str | None = None,
        setting_effects: Literal["approximately_normal", "unspecified"] | None = None,
        setting_effects_rationale: str | None = None,
        new_setting_independent_draw: bool | None = None,
    ) -> ReplicationSet:
        """Build the ``ReplicationSet`` that ``synthesize`` takes, one member per experiment.

        Members are the program's experiments other than excluded ones, or the listed
        ones, and stay the same as runs are added or removed. ``metric`` defaults to the
        program's only metric. Each excluded experiment is appended to
        ``inclusion_rule`` with its reason and date. ``target_settings`` is the
        program's population; the other arguments are your judgments, passed to
        ``ReplicationSet`` as given, except that ``selection="outcome_independent"``
        refuses once an experiment was excluded after a run was removed.
        """
        return self._replication_set(
            program,
            method="ExperimentArchive.replication_set",
            metric=metric,
            experiments=experiments,
            model=model,
            scale=scale,
            selection=selection,
            inclusion_rule=inclusion_rule,
            dependence=dependence,
            independence_basis=independence_basis,
            model_rationale=model_rationale,
            setting_effects=setting_effects,
            setting_effects_rationale=setting_effects_rationale,
            new_setting_independent_draw=new_setting_independent_draw,
        )

    def _replication_set(  # noqa: PLR0913
        self,
        program: str,
        *,
        method: str,
        metric: str | None,
        experiments: Sequence[str] | None,
        model: Literal["common", "exchangeable"],
        scale: Literal["difference", "percent"],
        selection: Literal["outcome_independent", "outcome_selected", "unknown"],
        inclusion_rule: str | None,
        dependence: Literal["independent", "dependent", "unknown"],
        independence_basis: str | None,
        model_rationale: str | None,
        setting_effects: Literal["approximately_normal", "unspecified"] | None,
        setting_effects_rationale: str | None,
        new_setting_independent_draw: bool | None,
        at: datetime | None = None,
    ) -> ReplicationSet:
        """Build a program's set; ``method`` is the public method its refusals name.

        ``at`` builds it from the experiments registered by then and their exclusions
        before it.
        """
        declared, entries = self._select(program, experiments, method, at)
        metric = self._program_metric(program, metric, method)
        if selection == "outcome_independent":
            self._refuse_seen_exclusions(self._program_ids(program, at), at)
        for experiment_id, entry in entries:
            if _excluded(entry, at):
                refuse(
                    DUPLICATE_ENTRY,
                    kind=_EXCLUDED,
                    name=experiment_id,
                    action="leave it out of experiments=; the set records its exclusion",
                )
        if self._leaves_out_registered(program, {eid for eid, _ in entries}, at) and (
            inclusion_rule is None
        ):
            # A registered experiment left out of the set must be accounted for in writing.
            refuse(
                MODEL_FIELD_REFUSALS["model.field.missing"], model=method, field="inclusion_rule"
            )
        exclusions = self._exclusions(program, at)
        if exclusions:
            stated = "" if inclusion_rule is None else f"{inclusion_rule}; "
            inclusion_rule = stated + exclusions
        return ReplicationSet(
            members=self._members(program, entries, metric, method),
            model=model,
            scale=scale,
            target_settings=declared.population,
            inclusion_rule=inclusion_rule,
            selection=selection,
            dependence=dependence,
            independence_basis=independence_basis,
            model_rationale=model_rationale,
            setting_effects=setting_effects,
            setting_effects_rationale=setting_effects_rationale,
            new_setting_independent_draw=new_setting_independent_draw,
        )

    def _planned_splits(
        self,
        program: str,
        planned_split: tuple[int, int] | Mapping[str, tuple[int, int]] | None,
        members: Sequence[Member],
        method: str,
    ) -> dict[str, tuple[int, int]]:
        """Each member's checked ``planned_split``; a mapping names only program experiments."""
        if planned_split is None:
            return {}
        given: list[tuple[str, str, tuple[int, int]]]
        if isinstance(planned_split, Mapping):
            by_id = cast("Mapping[str, tuple[int, int]]", planned_split)
            for experiment_id in by_id:
                entry = self._entries.get(experiment_id)
                if entry is None or entry.program != program:
                    refuse(
                        MISSING_ENTRY,
                        model=method,
                        kind=f"experiment in program {program!r} named",
                        name=experiment_id,
                        action="register it in that program, or leave it out of planned_split=",
                    )
            given = [(eid, f"planned_split[{eid!r}]", split) for eid, split in by_id.items()]
        else:
            given = [(member.experiment_id, "planned_split", planned_split) for member in members]
        splits: dict[str, tuple[int, int]] = {}
        for experiment_id, field, split in given:
            if not (
                isinstance(split, tuple)
                and len(split) == 2
                and all(isinstance(n, int) and not isinstance(n, bool) for n in split)
            ):
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.type"],
                    model=method,
                    field=field,
                    value=split,
                    constraint="a (control, treatment) pair of whole numbers",
                )
            if min(split) <= 0:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.range"],
                    model=method,
                    field=field,
                    value=split,
                    constraint="a positive number of units in each arm",
                )
            splits[experiment_id] = split
        return splits

    def _program_metric(self, program: str, metric: str | None, method: str) -> str:
        """``metric``, or the program's only metric when it is ``None``."""
        if metric is not None:
            return metric
        metrics = self._programs[program].metrics
        if len(metrics) != 1:
            refuse(MODEL_FIELD_REFUSALS["model.field.missing"], model=method, field="metric")
        return next(iter(metrics))

    def records(self, store: ResultsStore, replications: ReplicationSet) -> tuple[Replication, ...]:
        """Read each member's recorded run from ``store``, for ``synthesize``.

        ``replications`` must be a set this archive builds, without excluded experiments.
        An experiment without a run is missing with reason ``run_not_added``, whose
        context names the latest removed run's ``removed_at`` and ``note``. Paired
        summaries are not read.
        """
        return self._records(store, replications, method="ExperimentArchive.records")

    def _records(
        self, store: ResultsStore, replications: ReplicationSet, *, method: str
    ) -> tuple[Replication, ...]:
        members = replications.members
        programs: set[str] = set()
        for member in members:
            entry = self._entries.get(member.experiment_id)
            if entry is None:
                refuse(
                    MISSING_ENTRY,
                    model=method,
                    kind="experiment",
                    name=member.experiment_id,
                    action="register it first",
                )
            programs.add(entry.program)
        if not programs:
            return ()
        if len(programs) > 1:
            names = ", ".join(repr(name) for name in sorted(programs))
            refuse(_SET_MISMATCH, reason=f"its experiments belong to the programs {names}")
        program = programs.pop()
        if replications.target_settings != self._programs[program].population:
            refuse(_SET_MISMATCH, reason="its target settings are not the program's population")
        if replications.selection == "outcome_independent":
            experiment_ids = tuple(
                sorted(
                    experiment_id
                    for experiment_id, entry in self._entries.items()
                    if entry.program == program
                )
            )
            self._refuse_seen_exclusions(experiment_ids, at=None)
        members_ids = {member.experiment_id for member in members}
        stated = self._stated_rule(program, replications.inclusion_rule)
        if self._leaves_out_registered(program, members_ids) and stated is None:
            refuse(
                _SET_MISMATCH,
                reason="it leaves out a registered experiment without an inclusion_rule",
            )
        _, entries = self._select(program, [member.experiment_id for member in members], method)
        for experiment_id, entry in entries:
            if entry.excluded is not None:
                refuse(_SET_MISMATCH, reason=f"member {experiment_id!r} is excluded")
        for member, built in zip(
            members, self._members(program, entries, members[0].metric, method), strict=True
        ):
            if member != built:
                reason = f"member {member.experiment_id!r} differs from its registration"
                refuse(_SET_MISMATCH, reason=reason)
        records = []
        for member in members:
            resolved = _on_record(self._entries[member.experiment_id], None, inclusive=False)
            handle = self._open_on_record(store, member.experiment_id, resolved, method)
            records.append(self._record(member, replications.scale, resolved, handle))
        return tuple(records)

    def _exclusions(self, program: str, at: datetime | None = None) -> str:
        """The text each set of ``program`` appends for its experiments excluded before ``at``."""
        return "; ".join(
            _exclusion_text(experiment_id, entry)
            for experiment_id, entry in sorted(self._entries.items())
            if entry.program == program and _excluded(entry, at)
        )

    def _stated_rule(self, program: str, inclusion_rule: str | None) -> str | None:
        """The part of ``inclusion_rule`` the analyst wrote, without the generated exclusions.

        A set built before the program's latest exclusion lacks its current note; it
        refuses, so an outdated note is never read as the analyst's reason.
        """
        generated = self._exclusions(program)
        if not generated:
            return inclusion_rule
        if inclusion_rule == generated:
            return None
        suffix = f"; {generated}"
        if inclusion_rule is None or not inclusion_rule.endswith(suffix):
            refuse(_SET_MISMATCH, reason="it was built before a later exclusion")
        return inclusion_rule.removesuffix(suffix)

    def _receipts(
        self,
        store: ResultsStore,
        history: History,
        phase: Literal["training", "holdout", "target"],
        *,
        method: str,
        qualification_at: datetime | None = None,
        update_at: datetime | None = None,
    ) -> dict[str, PinnedRun]:
        members, deadline = phase_roster(
            history,
            phase,
            qualification_at=qualification_at,
            update_at=update_at,
        )
        pending: list[tuple[Member, _RunRow]] = []
        for member in sorted(members, key=lambda item: item.experiment_id):
            experiment_id = member.experiment_id
            entry = self._entries.get(experiment_id)
            if entry is None:
                refuse(
                    MISSING_ENTRY,
                    model=method,
                    kind="experiment",
                    name=experiment_id,
                    action="register it first",
                )
            resolved = _on_record(entry, deadline, inclusive=True)
            if len(resolved.rows) > 1:
                self._refuse_overlap(experiment_id, resolved, inclusive=True)
            if resolved.exclusion is not None or not resolved.rows:
                continue
            row = resolved.rows[0]
            check_receipt_time(member, row.pinned_at)
            pending.append((member, row))
        receipts = {}
        for member, row in pending:
            experiment_id = member.experiment_id
            handle, _ = self._open_checked(
                store,
                experiment_id,
                row=row,
                arms=(member.control, member.treatment),
                paired=False,
                method=method,
            )
            receipts[experiment_id] = _pinned_run(row, handle.run)
        return receipts

    def _refuse_overlap(self, experiment_id: str, resolved: _OnRecord, *, inclusive: bool) -> None:
        rows = sorted(resolved.rows, key=lambda row: (row.pinned_at, row.run_id))
        earlier, later = rows[0], rows[1]
        removed_at = next(row for row in rows if isinstance(row, _RemovedRun)).removed_at
        boundary = (
            f"before {utc_iso(later.pinned_at)} or at or after {utc_iso(removed_at)}"
            if inclusive
            else f"at or before {utc_iso(later.pinned_at)} or after {utc_iso(removed_at)}"
        )
        refuse(
            DUPLICATE_ARCHIVE,
            experiment_id=experiment_id,
            reason=(
                f"run {earlier.run_id!r} and run {later.run_id!r} overlap; "
                f"the later pin is {utc_iso(later.pinned_at)} and the earlier removal is "
                f"{utc_iso(removed_at)}; use a cutoff {boundary}"
            ),
        )

    def fit_prior(self, store: ResultsStore, header: PriorHeader) -> FrozenPrior:
        """``fit_prior`` for the training runs on record at the training cutoff.

        Each member's run is the one pinned on or before the phase deadline and not yet
        removed. A missing member, two runs on record, or a pin that differs from the
        member's ``evidence_available_at`` refuse before any run is read; a run captured
        before the member's enrollment began refuses once it is read.
        """
        receipts = self._receipts(
            store, header.history, "training", method="ExperimentArchive.fit_prior"
        )
        return fit_prior(header, receipts)

    def evaluate_prior(
        self,
        store: ResultsStore,
        frozen: FrozenPrior,
        *,
        expected_identity: str,
        evaluated_at: datetime,
    ) -> PriorEvaluation:
        """``evaluate_prior`` for the holdout runs on record at ``evaluated_at``.

        The frozen prior is checked first; members, overlaps and pins are checked before any
        run is read, as in ``fit_prior``.
        """
        _require_frozen(frozen, expected_identity)
        receipts = self._receipts(
            store,
            frozen.header.history,
            "holdout",
            method="ExperimentArchive.evaluate_prior",
            qualification_at=evaluated_at,
        )
        return evaluate_prior(
            frozen,
            receipts,
            expected_identity=expected_identity,
            evaluated_at=evaluated_at,
        )

    def update_prior(
        self,
        store: ResultsStore,
        evaluation: PriorEvaluation,
        *,
        expected_identity: str,
        updated_at: datetime,
    ) -> PriorUpdate:
        """``update_prior`` for the target runs on record at ``updated_at``.

        The evaluation is checked first; members, overlaps and pins are checked before any
        run is read, as in ``fit_prior``.
        """
        _require_qualified(evaluation, expected_identity)
        receipts = self._receipts(
            store,
            evaluation.frozen.header.history,
            "target",
            method="ExperimentArchive.update_prior",
            qualification_at=evaluation.evaluated_at,
            update_at=updated_at,
        )
        return update_prior(
            evaluation,
            receipts,
            expected_identity=expected_identity,
            updated_at=updated_at,
        )

    def corpus(
        self,
        store: ResultsStore,
        program: str,
        *,
        selection: Literal["outcome_independent", "outcome_selected"],
        as_of: datetime | None = None,
    ) -> EvidenceCorpus:
        """Read each experiment's recorded run from ``store`` into an ``EvidenceCorpus``.

        Trials are the program's experiments other than excluded ones. A run saved with
        paired outcomes is replayed against its summary in ``paired_dir``. An experiment
        without a run is unavailable with reason ``run_not_added``.
        ``selection="outcome_independent"`` refuses once an experiment was excluded after
        a run was removed, because its result was seen.

        ``as_of`` reads the archive as it stood then, as ``program_report`` does at its
        cutoff: the experiments whose registration was available by ``as_of`` and not
        excluded before it, each with the run on record just before ``as_of``, and only
        exclusions before ``as_of`` count against the selection. Without ``as_of``, it
        reads current runs, as ``records`` does.
        """
        method = "ExperimentArchive.corpus"
        if as_of is not None:
            as_of = _aware_cutoff(as_of, "the corpus")
            self._require_program(method, program)
            EvidenceCorpus(trials=(), selection=selection)
            visible = self._visible_at(
                [eid for eid, entry in self._entries.items() if entry.program == program], as_of
            )
            if selection == "outcome_independent":
                self._refuse_seen_exclusions(visible, as_of)
            trials = (
                self._trial_at(store, eid, resolved, method=method)[0]
                for eid, resolved in self._resolved_at(visible, as_of)
            )
            return EvidenceCorpus(
                trials=tuple(trial for trial in trials if trial is not None),
                selection=selection,
            )
        _, entries = self._select(program, None, method)
        # Refuse an unsupported or contradicted selection before any run is read.
        EvidenceCorpus(trials=(), selection=selection)
        if selection == "outcome_independent":
            experiment_ids = tuple(
                sorted(
                    experiment_id
                    for experiment_id, entry in self._entries.items()
                    if entry.program == program
                )
            )
            self._refuse_seen_exclusions(experiment_ids, at=None)
        trials = []
        for experiment_id, entry in entries:
            resolved = _on_record(entry, None, inclusive=False)
            if not resolved.rows:
                trials.append(
                    TrialEvidence(
                        registration=self._registration(experiment_id, None),
                        unavailable_reason=RUN_NOT_ADDED,
                    )
                )
            else:
                trials.append(
                    self._open_checked(
                        store,
                        experiment_id,
                        row=resolved.rows[0],
                        arms=None,
                        paired=True,
                        method=method,
                    )[1]
                )
        return EvidenceCorpus(trials=tuple(trials), selection=selection)

    def _refuse_seen_exclusions(self, experiment_ids: Sequence[str], at: datetime | None) -> None:
        """Refuse an outcome-independent claim when an excluded experiment's result was seen."""
        seen = tuple(
            experiment_id
            for experiment_id in experiment_ids
            if (
                (
                    resolved := _on_record(self._entries[experiment_id], at, inclusive=False)
                ).exclusion
                is not None
                and resolved.removal is not None
            )
        )
        if seen:
            refuse(_SEEN_EXCLUSION, experiments=seen)

    def _open_on_record(
        self, store: ResultsStore, experiment_id: str, resolved: _OnRecord, method: str
    ) -> RunHandle | None:
        """The run on record, opened and checked against its pin; None without one."""
        if not resolved.rows:
            return None
        handle, _ = self._open_checked(
            store, experiment_id, row=resolved.rows[0], arms=None, paired=False, method=method
        )
        return handle

    def _record(
        self,
        member: Member,
        scale: Literal["difference", "percent"],
        resolved: _OnRecord,
        handle: RunHandle | None,
        *,
        stopped_early: bool = False,
    ) -> Replication:
        """The member's record from its opened run, else missing with the latest removal."""
        if handle is None:
            reason = (
                run_not_added_reason()
                if resolved.removal is None
                else _run_not_added(resolved.removal)
            )
            return Replication(member=member, scale=scale, status="missing", reason=reason)
        entry = self._entries[member.experiment_id]
        return capture_record(
            member,
            handle.envelope(),
            scale=scale,
            stopped_early=stopped_early,
            open_window_metric_hash=entry.unmeasured_only_while_open.get(member.metric),
        )

    def _program_ids(self, program: str, at: datetime | None) -> tuple[str, ...]:
        """The program's experiments by ID; with ``at``, those registered by then."""
        owned = [eid for eid, entry in self._entries.items() if entry.program == program]
        return tuple(sorted(owned)) if at is None else self._visible_at(owned, at)

    def _leaves_out_registered(
        self, program: str, included: set[str], at: datetime | None = None
    ) -> bool:
        """Whether an experiment of ``program`` registered and not excluded by ``at`` (or now)
        is not ``included``."""
        return any(
            eid not in included and not _excluded(self._entries[eid], at)
            for eid in self._program_ids(program, at)
        )

    def _select(
        self,
        program: str,
        experiments: Sequence[str] | None,
        method: str,
        at: datetime | None = None,
    ) -> tuple[_Program, tuple[tuple[str, _Entry], ...]]:
        """Return a program and its experiments, or the listed ones, refusing any it lacks.

        Without a list, excluded experiments are left out. ``experiments`` must list each
        ID once, as a sequence rather than one string. With ``at``, the experiments are
        those registered by then, and exclusions count from before it.
        """
        declared = self._programs.get(program)
        if declared is None:
            refuse(
                MISSING_ENTRY,
                model=method,
                kind="program",
                name=program,
                action="add it with add_program first",
            )
        if experiments is None:
            return declared, tuple(
                (eid, entry)
                for eid in self._program_ids(program, at)
                if not _excluded(entry := self._entries[eid], at)
            )
        if isinstance(experiments, str):
            refuse(
                MODEL_FIELD_REFUSALS["model.field.type"],
                model=method,
                field="experiments",
                value=experiments,
                constraint="a sequence of experiment IDs, not one string",
            )
        selected: dict[str, _Entry] = {}
        for experiment_id in experiments:
            entry = self._entries.get(experiment_id)
            if entry is None or entry.program != program:
                refuse(
                    MISSING_ENTRY,
                    model=method,
                    kind=f"experiment in program {program!r} named",
                    name=experiment_id,
                    action="register it in that program, or leave it out of experiments=",
                )
            if at is not None and not _registered_by(_timeline(experiment_id, entry, declared), at):
                refuse(
                    MISSING_ENTRY,
                    model=method,
                    kind=f"experiment registered by {utc_iso(at)} named",
                    name=experiment_id,
                    action="leave it out of experiments=, or read the archive at a later time",
                )
            if experiment_id in selected:
                refuse(
                    DUPLICATE_ENTRY,
                    kind="selected experiment",
                    name=experiment_id,
                    action="list each experiment once in experiments=",
                )
            selected[experiment_id] = entry
        return declared, tuple(selected.items())

    def _members(
        self, program: str, entries: Sequence[tuple[str, _Entry]], metric: str, method: str
    ) -> tuple[Member, ...]:
        declared = self._programs[program]
        measure = self._declared_metric(program, metric, method)
        members = []
        for experiment_id, entry in entries:
            control, treatment = _arms(declared, entry)
            members.append(
                Member(
                    experiment_id=experiment_id,
                    metric=metric,
                    method=entry.methods.get(metric),
                    treatment=treatment,
                    control=control,
                    setting=entry.setting,
                    independence_group=entry.independence_group,
                    protocol_id=entry.protocol_id,
                    intervention=declared.intervention,
                    comparator=declared.comparator,
                    metric_definition=measure.definition,
                    metric_unit=measure.unit,
                    observation_window=declared.observation_window,
                    randomization_unit=declared.randomization_unit,
                    fixed_terminal=declared.one_fixed_look,
                    independent_units=declared.independent_units,
                    untransformed=measure.untransformed,
                    finite_variance=measure.finite_variance,
                    positive_ratio_scale=measure.positive_ratio_scale,
                    planned_n_control=entry.planned_control,
                    planned_n_treat=entry.planned_treatment,
                    enrollment_start=entry.enrollment_start,
                    intervention_class=declared.intervention_class,
                )
            )
        return tuple(members)

    def _declared_metric(self, program: str, metric: str, method: str) -> ArchivedMetric:
        measure = self._programs[program].metrics.get(metric)
        if measure is None:
            refuse(
                MISSING_ENTRY,
                model=method,
                kind=f"metric in program {program!r} named",
                name=metric,
                action="declare it with add_program(..., replace=True), adding it to metrics",
            )
        return measure

    def _registration(
        self,
        experiment_id: str,
        expected_manifest: str | None,
        *,
        arms: tuple[str, str] | None = None,
    ) -> TrialRegistration:
        entry = self._entries[experiment_id]
        declared = self._programs[entry.program]
        control, treatment = _arms(declared, entry) if arms is None else arms
        return TrialRegistration(
            experiment_id=experiment_id,
            definition_version=entry.program,
            expected_manifest=expected_manifest,
            intervention_class=declared.intervention_class,
            population=declared.population,
            observation_window=declared.observation_window,
            independence_group=entry.independence_group,
            control=control,
            treatment=treatment,
        )

    def _open_checked(
        self,
        store: ResultsStore,
        experiment_id: str,
        row: _RunRow,
        *,
        arms: tuple[str, str] | None,
        paired: bool,
        method: str,
    ) -> tuple[RunHandle, TrialEvidence]:
        """Open a specific archived run and validate it against the registration."""
        handle = store.open_run(experiment_id, row.analysis_spec_hash, row.run_id)
        if handle.run.manifest_hash != row.manifest_hash:
            refuse(
                RUN_MISMATCH,
                experiment_id=experiment_id,
                reason=(
                    "the stored run no longer has the manifest hash the archive recorded; "
                    "remove the run with remove_run and add the stored one"
                ),
            )
        registration = self._registration(experiment_id, row.manifest_hash, arms=arms)
        # A removed run on record at a cutoff may predate the registration's corrected arms.
        if (
            arms is None
            and isinstance(row, _RemovedRun)
            and not _matches_comparison(registration, handle.run)
        ):
            removed_at = utc_iso(row.removed_at)
            refuse(
                RUN_MISMATCH,
                experiment_id=experiment_id,
                reason=(
                    f"run {row.run_id}, removed {removed_at} ({row.note}), was saved for "
                    "other arms than the corrected registration; choose a cutoff after "
                    f"{removed_at}"
                ),
            )
        joint = None
        if paired and handle.run.joint_evidence_sha256 is not None:
            path = self._paired_path(row.manifest_hash)
            try:
                payload = canonical_json_loads(path.read_bytes().decode("utf-8"))
            except FileNotFoundError:
                refuse(
                    MISSING_ENTRY,
                    model=method,
                    kind="paired summary for experiment",
                    name=experiment_id,
                    action=f"restore {path} from backup, or capture it again and replace the run",
                )
            except (OSError, ValueError):
                refuse(_REPLAY, reason=f"the paired summary {path} cannot be read as JSON")
            joint = JointCapture.replay(cast("Mapping[str, object]", payload), run=handle)
        return handle, TrialEvidence.capture(registration, handle.run, joint=joint)

    def _paired_path(self, manifest_hash: str) -> Path:
        return self._paired_dir / f"{manifest_hash.removeprefix('sha256:')}.json"

    def _write_paired(self, payload: Mapping[str, object], manifest_hash: str) -> None:
        """Write a replayed paired summary; the manifest hash fixes its only valid content."""
        path = self._paired_path(manifest_hash)
        content = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        try:
            if path.read_bytes() == content:
                return
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, content, mode=_OWNER_ONLY)

    def save(self) -> None:
        """Write the archive, refusing if it changed on disk or its directory is missing."""
        try:
            on_disk = _digest(self._path.read_bytes())
            mode = stat.S_IMODE(self._path.stat().st_mode)
        except FileNotFoundError:
            on_disk, mode = None, None
        if on_disk != self._digest:
            refuse(_CHANGED, path=str(self._path))
        if not self._path.parent.is_dir():
            refuse(
                MISSING_ENTRY,
                model="ExperimentArchive.save",
                kind="directory",
                name=str(self._path.parent),
                action="create the directory first, then save again",
            )
        data = _File(
            schema_version=_VERSION, programs=self._programs, experiments=self._entries
        ).model_dump(mode="json")
        payload = (
            json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        _write_atomic(self._path, payload, mode=mode)
        self._digest = _digest(payload)


# The table register_frame reads: an ID column and register's keywords, read once here,
# and the keywords that take a time.
_REGISTER_KEYWORDS = tuple(
    parameter
    for parameter in inspect.signature(
        ExperimentArchive.register, eval_str=True
    ).parameters.values()
    if parameter.kind is parameter.KEYWORD_ONLY and parameter.name != "replace"
)
_REGISTER_COLUMNS = ("experiment_id", *(parameter.name for parameter in _REGISTER_KEYWORDS))
_REGISTER_REQUIRED = (
    "experiment_id",
    *(parameter.name for parameter in _REGISTER_KEYWORDS if parameter.default is parameter.empty),
)
_REGISTER_TIMES = tuple(
    parameter.name
    for parameter in _REGISTER_KEYWORDS
    if parameter.annotation in (datetime, datetime | None)
)


def _exclusion_text(experiment_id: str, entry: _Entry) -> str:
    exclusion = cast(_Exclusion, entry.excluded)
    text = (
        f"Excluded: {experiment_id} ({exclusion.reason}, excluded {exclusion.at.date().isoformat()}"
    )
    if entry.removed_runs:
        removed = entry.removed_runs[-1]
        text += (
            f", after its run {removed.run_id} was removed {removed.removed_at.date().isoformat()}"
        )
    return text + ")"


def _stored_methods(
    model: str,
    experiment_id: str,
    program: _Program,
    methods: Mapping[str, Method] | None,
    kept: Mapping[str, DeclaredMethod],
) -> dict[str, DeclaredMethod]:
    """The declarations an experiment stores: ``methods``, or ``kept`` when it is ``None``.

    Each key must be a metric of ``program``; an unadjusted method stores no declaration.
    """
    if methods is not None and (
        not isinstance(methods, Mapping)
        or not all(
            isinstance(key, str) and isinstance(value, Method) for key, value in methods.items()
        )
    ):
        refuse(
            MODEL_FIELD_REFUSALS["model.field.type"],
            model=model,
            field="methods",
            value=methods,
            constraint="a mapping of metric name to Method",
        )
    for metric in kept if methods is None else methods:
        if metric not in program.metrics:
            route = (
                "declares a method for it in methods; correct that key"
                if methods is not None
                else "keeps its declared method for it; clear it with methods={}"
            )
            refuse(
                MISSING_ENTRY,
                model=model,
                kind="metric",
                name=metric,
                action=(
                    f"experiment {experiment_id!r} {route}, or add the metric to the program "
                    "with add_program(..., replace=True)"
                ),
            )
    if methods is None:
        return dict(kept)
    declared = {
        metric: declare_method(value, experiment_id=experiment_id, metric=metric)
        for metric, value in methods.items()
    }
    return {metric: value for metric, value in declared.items() if value is not None}


def _dropped_declaration(experiment_id: str, entry: _Entry, metric: str) -> str:
    """The route when a program replacement drops ``metric``, which ``entry`` declares."""
    lead = f"experiment {experiment_id!r} declares a method for metric {metric!r}, which it drops"
    if entry.run is None and not entry.removed_runs:
        return (
            f"{lead}; clear that declaration first with "
            f"register({experiment_id!r}, ..., replace=True, methods={{}})"
        )
    return (
        f"{lead}, and that method is fixed because the experiment has had a run; keep the "
        "metric, or add the changed program under a new name and register its experiments "
        "under new IDs"
    )


def _read_method(
    method: Method, *, retained: Sequence[Method], merges: bool, anonymous: bool
) -> DeclaredMethod | None:
    """A method's scalar CUPED declaration, its covariate named as the run's estimates name it."""
    classified = classify_declaration(
        identity_method(
            method, retained=retained, merges_alias_overrides=merges, anonymous=anonymous
        )
    )
    return classified if isinstance(classified, DeclaredMethod) else None


def _experiment_methods(
    experiment: Experiment, program: _Program, methods: Mapping[str, Method] | None
) -> dict[str, DeclaredMethod]:
    """The scalar CUPED declaration of each program metric, read from ``experiment``.

    Each metric's decision method is read from the recorded decision plan. A metric
    stores nothing without an arm procedure, when synthesis cannot combine its method,
    or when its declared type or plan cannot give the ordinary mean or conversion
    synthesis combines (``declared_ordinary_mean``). A ``methods`` entry, read with the
    same covariate bindings, must equal what its metric stores; one that differs refuses
    with the code and reason ``records`` would give its run under that declaration.
    """
    context = experiment.analysis_context
    recorded = context.get("plan")
    procedures = (
        {}
        if recorded is None
        else CompiledDecisionPlan.model_validate(
            dict(cast("Mapping[str, object]", recorded))
        ).procedures
    )
    declarations = [
        ref.capabilities for ref in experiment.source_refs if ref.capabilities is not None
    ]
    merges = any(merges_alias_overrides(capabilities) for capabilities in declarations)
    declared: dict[str, DeclaredMethod] = {}
    for metric in program.metrics:
        procedure = procedures.get(metric)
        decided = None
        retained: tuple[Method, ...] = ()
        run_method = None
        anonymous = False
        ordinary = True
        if isinstance(procedure, ArmDecisionProcedure):
            retained = (procedure.decision_method, *procedure.sensitivity_methods)
            run_method = method_estimator_id(procedure.decision_method)
            decided = _read_method(
                procedure.decision_method, retained=retained, merges=merges, anonymous=False
            )
            anonymous = any(
                scalar_input_anonymous(capabilities, metric) for capabilities in declarations
            )
            stored = _read_method(
                procedure.decision_method, retained=retained, merges=merges, anonymous=anonymous
            )
            ordinary = declared_ordinary_mean(
                cast("Mapping[str, object]", experiment.metrics.get(metric, {})),
                clustered=context.get("cluster") is not None,
            )
            if stored is not None and ordinary:
                declared[metric] = stored
        if methods is None or metric not in methods:
            continue
        given = _read_method(methods[metric], retained=retained, merges=merges, anonymous=False)
        if metric in experiment.metrics and given == declared.get(metric):
            continue
        spec, reason = _TARGET, "declared_method_not_in_run"
        if metric not in experiment.metrics:
            spec, reason = _IDENTITY, "no_cell_for_member"
        elif given == decided and not ordinary:
            spec, reason = _UNSUPPORTED, "no_supported_comparison"
        elif given == decided and anonymous:
            reason = "covariate_not_named"
        refuse(
            spec,
            experiment_id=experiment.experiment_id,
            reason=reason,
            metric=metric,
            declared="randomized.unadjusted" if given is None else "randomized.cuped",
            covariate=None if given is None else given.covariate.name,
            run_method=run_method,
        )
    return declared


# Aggregations that give every unit whose window ended a value: a unit with no event sums
# and counts to 0, and its min, max and distinct count are 0. ``avg_event`` drops it.
_VALUED_AGGREGATIONS = frozenset(
    {"sum", "count", "count_distinct", "min", "max", "avg_calendar_day"}
)


def _unmeasured_only_while_open(experiment: Experiment, program: _Program) -> dict[str, str]:
    """The program metrics of ``experiment`` whose assigned units lack an outcome only while
    their measurement window is open, each with its definition digest.

    Such a metric has a window and is a conversion or uses an aggregation in
    ``_VALUED_AGGREGATIONS``; skipping a missing value then leaves the unit in place. The
    digest, the one a run's cell keeps as ``metric_hash``, changes with the window and the
    aggregation.
    """
    found = {}
    for name in program.metrics:
        metric = cast("Mapping[str, object]", experiment.metrics.get(name, {}))
        if isinstance(metric.get("window_days"), int) and (
            metric.get("type") == "conversion" or metric.get("aggregation") in _VALUED_AGGREGATIONS
        ):
            found[name] = contract_hash("metric", metric)
    return found


def _declared_mismatches(
    members: Iterable[Member], envelope: AnalysisEnvelope
) -> list[dict[str, object]]:
    """Check a run against each member's declaration before it is recorded.

    A member declared CUPED refuses as ``records`` would. For a member left unadjusted,
    returns the warning context of each ``synthesis.target_mismatch`` ``records`` will give;
    its other refusals concern only synthesis of metrics the corpus may still use.
    """
    mismatches: list[dict[str, object]] = []
    for member in members:
        if member.method is not None:
            select_declared(member, envelope)
            continue
        try:
            select_declared(member, envelope)
        except CodedError as refusal:
            if refusal.code != _TARGET.code:
                continue
            context = refusal.context
            mismatches.append(
                {
                    "experiment_id": member.experiment_id,
                    "metric": member.metric,
                    "declared": context["declared"],
                    "run_method": context["run_method"],
                    "code": refusal.code,
                    "reason": context["reason"],
                }
            )
    return mismatches


def _arms(program: _Program, entry: _Entry) -> tuple[str, str]:
    """Return an experiment's control and treatment; each defaults to its program's."""
    control = program.control if entry.control is None else entry.control
    treatment = program.treatment if entry.treatment is None else entry.treatment
    return control, treatment


def _experiment_arms(
    program: _Program,
    arms: DeclaredArms,
    experiment_id: str,
    *,
    method: str,
    control: str | None,
    treatment: str | None,
) -> tuple[str | None, str | None]:
    """Return the control and treatment to store for an experiment registered from its object.

    An arm the experiment declares, or a treatment chosen among its allocation, is stored
    even when it equals the program's, so a program correction cannot re-point it. An arm
    it does not declare is stored as given, so when unset it follows the program.
    """
    if arms.control is not None and control is not None and control != arms.control:
        reason = f"control={control!r} is not the experiment's control {arms.control!r}"
        refuse(_TARGET, experiment_id=experiment_id, reason=reason)
    stored_control = control if arms.control is None else arms.control
    if arms.allocation is None:
        return stored_control, treatment
    compared = program.control if stored_control is None else stored_control
    candidates = [arm for arm in arms.allocation if arm != compared]
    if not candidates:
        reason = "its allocation declares no arm besides the control"
        refuse(_TARGET, experiment_id=experiment_id, reason=reason)
    if treatment is not None:
        if treatment not in candidates:
            reason = f"treatment={treatment!r} is not an arm its allocation declares"
            refuse(_TARGET, experiment_id=experiment_id, reason=reason)
        return stored_control, treatment
    if len(candidates) == 1:
        return stored_control, candidates[0]
    if program.treatment in candidates:
        return stored_control, program.treatment
    refuse(
        MODEL_FIELD_REFUSALS["model.field.missing"],
        model=method,
        field="treatment",
    )


def _only_adds_metrics_or_rule(current: _Program, proposed: _Program) -> bool:
    """Whether ``proposed`` keeps every declared fact of ``current`` but its rule and new metrics."""
    changeable = {"metrics", "rule_id", "rule_version", "rule_available_at"}
    unchanged_fields = current.model_dump(exclude=changeable) == proposed.model_dump(
        exclude=changeable
    )
    kept_metrics = all(
        proposed.metrics.get(name) == metric for name, metric in current.metrics.items()
    )
    return unchanged_fields and kept_metrics


def _only_corrects_availability_or_rule(current: _Entry, proposed: _Entry) -> bool:
    """Whether ``proposed`` changes only the registration's availability and decision rule."""
    correctable = {"registration_available_at", "rule_id", "rule_version", "rule_available_at"}
    return current.model_dump(exclude=correctable) == proposed.model_dump(exclude=correctable)


def _write_atomic(path: Path, payload: bytes, *, mode: int | None) -> None:
    """Replace ``path`` with ``payload``, giving it ``mode``, or the umask default for ``None``."""
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    # Start owner-only and set ``mode`` before writing, so no one outside it sees the content.
    descriptor = os.open(temporary, flags, 0o666 if mode is None else _OWNER_ONLY)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if mode is not None:
                os.chmod(temporary, mode)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
