"""Record each program and experiment once, in one archive file the team commits."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Self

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

from increment._canonical import canonical_json_loads
from increment.errors import (
    MODEL_FIELD_REFUSALS,
    CodedError,
    CodedModel,
    InvalidRequestError,
    RefusalSpec,
    WireFormatError,
    refuse,
)

_VERSION = 1

_Name = Annotated[str, StringConstraints(strict=True, min_length=1)]
_Hash = Annotated[str, StringConstraints(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]
_Count = Annotated[int, Field(strict=True, ge=0)]
_Time = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]

_MISSING = RefusalSpec(
    "portfolio.archive.missing_entry",
    InvalidRequestError,
    template="The experiment archive has no {kind} {name!r}; {action}.",
)
_DUPLICATE = RefusalSpec(
    "portfolio.archive.duplicate_entry",
    InvalidRequestError,
    template="The experiment archive already has {kind} {name!r}; {action}.",
)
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
_REPLACE_WITH_RUN = "it has a recorded run; remove the run with remove_run first"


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


class _RunRow(_Record):
    analysis_spec_hash: _Name
    run_id: _Name
    manifest_hash: _Hash
    pinned_at: _Time


class _RemovedRun(_RunRow):
    removed_at: _Time
    note: _Name


class _Entry(_Record):
    program: _Name
    setting: _Name
    independence_group: _Name
    protocol_id: _Name
    registered_at: _Time
    planned_control: _Count | None = None
    planned_treatment: _Count | None = None
    enrollment_start: _Time | None = None
    control: _Name | None = None
    treatment: _Name | None = None
    run: _RunRow | None = None
    removed_runs: tuple[_RemovedRun, ...] = ()

    @model_validator(mode="after")
    def _sorted_unique_removals(self) -> Self:
        removed = tuple(sorted(self.removed_runs, key=lambda row: (row.removed_at, row.run_id)))
        keys = {(row.removed_at, row.run_id) for row in removed}
        if len(keys) != len(removed):
            raise ValueError("a run is removed twice at the same time")
        object.__setattr__(self, "removed_runs", removed)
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
        if not isinstance(data, dict):
            raise ValueError("the file is not a JSON object")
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


class ExperimentArchive:
    """Programs and experiments recorded once, saved as deterministic JSON.

    The file holds declarations and run references, never outcomes, so it can be
    committed. ``paired_dir`` (default ``paired/`` beside the file) is where paired
    outcome summaries are kept; it is never written into the file.
    """

    __slots__ = ("_digest", "_entries", "_paired_dir", "_path", "_programs")

    def __init__(
        self,
        path: Path,
        paired_dir: Path,
        programs: dict[str, _Program],
        entries: dict[str, _Entry],
        digest: str | None,
    ) -> None:
        self._path = path
        self._paired_dir = paired_dir
        self._programs = programs
        self._entries = entries
        self._digest = digest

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
                _DUPLICATE,
                kind="file",
                name=str(resolved),
                action="open it with ExperimentArchive.open",
            )
        return cls(resolved, paired, {}, {}, None)

    @classmethod
    def open(cls, path: Path | str, *, paired_dir: Path | str | None = None) -> ExperimentArchive:
        """Load a saved archive; files any earlier version wrote open unchanged."""
        resolved, paired = cls._paths(path, paired_dir)
        archive, digest = _read(resolved)
        return cls(resolved, paired, dict(archive.programs), dict(archive.experiments), digest)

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
        replace: bool = False,
    ) -> None:
        """Record the facts every experiment of one program shares.

        ``name`` is the definition version; ``intervention_class`` groups its revisions.
        ``replace=True`` corrects a program none of whose experiments has a run; with a
        run recorded, it may only add metrics.
        """
        _require_name("ExperimentArchive.add_program", "name", name)
        program = _Program(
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
        )
        current = self._programs.get(name)
        if current is not None:
            if not replace:
                refuse(
                    _DUPLICATE,
                    kind="program",
                    name=name,
                    action="pass replace=True to correct its declared fields",
                )
            has_run = any(
                entry.run is not None for entry in self._entries.values() if entry.program == name
            )
            if has_run and not _only_adds_metrics(current, program):
                refuse(
                    _DUPLICATE,
                    kind="program",
                    name=name,
                    action=(
                        "an experiment of it has a recorded run; remove that run with "
                        "remove_run first, or change only by adding metrics"
                    ),
                )
        self._programs[name] = program

    def register(
        self,
        experiment_id: str,
        *,
        program: str,
        setting: str,
        independence_group: str,
        protocol_id: str,
        registered_at: datetime,
        planned_control: int | None = None,
        planned_treatment: int | None = None,
        enrollment_start: datetime | None = None,
        control: str | None = None,
        treatment: str | None = None,
        replace: bool = False,
    ) -> None:
        """Record one experiment of a program, without a run.

        Arms default to the program's. ``replace=True`` corrects an experiment that has
        no recorded run and keeps its removed runs.
        """
        _require_name("ExperimentArchive.register", "experiment_id", experiment_id)
        for field, value in (
            ("registered_at", registered_at),
            ("enrollment_start", enrollment_start),
        ):
            if value is not None and (not isinstance(value, datetime) or value.utcoffset() is None):
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.type"],
                    model="ExperimentArchive.register",
                    field=field,
                    value=value,
                    constraint="a timezone-aware datetime",
                )
        current = self._entries.get(experiment_id)
        entry = _Entry(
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
            removed_runs=() if current is None else current.removed_runs,
        )
        if program not in self._programs:
            refuse(
                _MISSING,
                kind="program",
                name=program,
                action="add it with add_program first",
            )
        if current is not None:
            if not replace:
                refuse(
                    _DUPLICATE,
                    kind="experiment",
                    name=experiment_id,
                    action="pass replace=True to correct its declared fields",
                )
            if current.run is not None:
                refuse(_DUPLICATE, kind="experiment", name=experiment_id, action=_REPLACE_WITH_RUN)
        self._entries[experiment_id] = entry

    def save(self) -> None:
        """Write the archive, refusing if the file changed since it was opened or saved."""
        try:
            on_disk = _digest(self._path.read_bytes())
        except FileNotFoundError:
            on_disk = None
        if on_disk != self._digest:
            refuse(_CHANGED, path=str(self._path))
        data = _File(
            schema_version=_VERSION, programs=self._programs, experiments=self._entries
        ).model_dump(mode="json")
        payload = (
            json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        _write_atomic(self._path, payload)
        self._digest = _digest(payload)


def _only_adds_metrics(current: _Program, proposed: _Program) -> bool:
    unchanged_fields = current.model_dump(exclude={"metrics"}) == proposed.model_dump(
        exclude={"metrics"}
    )
    kept_metrics = all(
        proposed.metrics.get(name) == metric for name, metric in current.metrics.items()
    )
    return unchanged_fields and kept_metrics


def _write_atomic(path: Path, payload: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
