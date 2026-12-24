from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

import pyarrow as pa
import pyarrow.parquet as pq

from increment._canonical import canonical_json_bytes
from increment.errors import CodedError
from increment.kernel.contracts import CellIdentity, CompiledPlanBinding
from increment.kernel.program_refusals import refuse_store, refuse_unsupported_run_manifest
from increment.result_envelope import AnalysisEnvelope
from increment.store.types import (
    HistorySelector,
    Run,
    RunHandle,
    SavedRun,
    _is_sha256_digest,
    _listing_key,
    _matches_contrast,
    _require_identity,
    history_table,
    latest_run,
    pinned_run,
    run_record_key,
)

_MANIFEST_KEY_PREFIX = b"increment.run_manifest."
_LEGACY_MANIFEST_KEY = b"increment.run_manifest.v2"
_JOINT_MANIFEST_KEY = b"increment.run_manifest.v4"
_MANIFEST_VERSIONS = {_LEGACY_MANIFEST_KEY: (2, 3), _JOINT_MANIFEST_KEY: (4,)}
# A format this release cannot read keeps its own code rather than reporting corruption.
_UNSUPPORTED_FORMAT_CODES = frozenset(
    {
        "store.run.manifest_unsupported",
        "results.cell.schema_unsupported",
        "estimation.contrast.legacy_envelope",
    }
)


def _raise_unsupported_format(exc: Exception) -> None:
    """Re-raise ``exc`` when it refuses a stored format this release cannot read."""
    if isinstance(exc, CodedError) and exc.code in _UNSUPPORTED_FORMAT_CODES:
        raise exc


def _refuse_unreadable(run_id: str, exc: Exception, *, path: Path | None = None) -> NoReturn:
    _raise_unsupported_format(exc)
    context = {} if path is None else {"path": str(path)}
    refuse_store(
        "store.run.corrupt",
        "Committed run record is unreadable or inconsistent",
        run_id=run_id,
        error=type(exc).__name__,
        **context,
    )


def _decode_manifest(metadata: Mapping[bytes, bytes]) -> dict[str, Any] | None:
    """Decode a supported manifest, or return None for an inconsistent schema."""
    keys = [key for key in metadata if key.startswith(_MANIFEST_KEY_PREFIX)]
    if not keys:
        raise KeyError(_MANIFEST_KEY_PREFIX)
    if not any(key in _MANIFEST_VERSIONS for key in keys):
        refuse_unsupported_run_manifest(
            sorted(key.decode(errors="replace") for key in keys),
            [key.decode() for key in _MANIFEST_VERSIONS],
        )
    if len(keys) != 1:
        return None
    key = keys[0]
    manifest = json.loads(metadata[key])
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("manifest_version")) is not int
        or manifest["manifest_version"] not in _MANIFEST_VERSIONS[key]
        or ("joint_evidence_sha256" in manifest) != (key == _JOINT_MANIFEST_KEY)
        or (
            key == _LEGACY_MANIFEST_KEY
            and manifest["manifest_version"] == 2
            and manifest.get("decision_plan") is not None
        )
    ):
        return None
    return manifest


def _encode_manifest(run: Run) -> tuple[bytes, bytes]:
    manifest = {
        "experiment_id": run.experiment_id,
        "run_id": run.run_id,
        "analysis_spec_hash": run.analysis_spec_hash,
        "execution_identity_hash": run.execution_identity_hash,
        "registration_hash": run.registration_hash,
        "source_content_digest": run.source_content_digest,
        "source_content_digest_unavailable_reason": run.source_content_digest_unavailable_reason,
        "artifact_manifest_sha256": run.artifact_manifest_sha256,
        "artifact_relation_digests": [list(item) for item in run.artifact_relation_digests],
        "scope_analysis_hashes": list(run.scope_analysis_hashes),
        "cell_scope_hashes": [list(item) for item in run.cell_scope_hashes],
        "expected_roster": [item.model_dump(mode="json") for item in run.expected_roster],
        "captured_at": run.captured_at.isoformat(),
        "committed_at": run.committed_at.isoformat(),
        "manifest_version": run.manifest_version,
        "decision_plan": None if run.decision_plan is None else run.decision_plan.to_payload(),
        "manifest_hash": run._current_manifest_hash(),
    }
    key = _LEGACY_MANIFEST_KEY
    if run.manifest_version == 4:
        key = _JOINT_MANIFEST_KEY
        manifest["joint_evidence_sha256"] = run.joint_evidence_sha256
    return key, json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def _read_manifest(
    metadata: Mapping[bytes, bytes] | None, *, run_id: str, path: Path | None = None
) -> dict[str, Any]:
    """A saved run's manifest with its routing coordinates; anything else refuses."""
    try:
        manifest = _decode_manifest(metadata or {})
    except Exception as exc:
        _refuse_unreadable(run_id, exc, path=path)
    if manifest is None or any(
        not isinstance(manifest.get(field), str) or not manifest[field]
        for field in ("experiment_id", "analysis_spec_hash", "run_id")
    ):
        context = {} if path is None else {"path": str(path)}
        refuse_store(
            "store.run.corrupt",
            "Committed run record is unreadable or inconsistent",
            run_id=run_id,
            error="ValueError",
            **context,
        )
    return manifest


def _read_routed_manifest(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:  # an OS error says nothing about the record
        try:
            metadata = pq.read_schema(handle).metadata
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno is not None:
                raise
            _refuse_unreadable(path.stem, exc, path=path)
    manifest = _read_manifest(metadata, run_id=path.stem, path=path)
    if path.stem != run_record_key(
        manifest["experiment_id"], manifest["analysis_spec_hash"], manifest["run_id"]
    ):
        refuse_store(
            "store.run.corrupt",
            "Committed run routing coordinates do not match its record key",
            run_id=path.stem,
            path=str(path),
        )
    return manifest


def _saved_run(manifest: Mapping[str, Any], *, record: Mapping[str, str]) -> SavedRun:
    """A listing item from a routed manifest; ``record`` names the record in a refusal."""
    if "joint_evidence_sha256" in manifest and not _is_sha256_digest(
        manifest["joint_evidence_sha256"]
    ):
        refuse_store(
            "store.run.corrupt",
            "Run manifest does not have a valid paired evidence digest for its version",
            **record,
        )
    try:
        roster = tuple(CellIdentity.from_payload(item) for item in manifest["expected_roster"])
        return SavedRun(
            experiment_id=manifest["experiment_id"],
            analysis_spec_hash=manifest["analysis_spec_hash"],
            run_id=manifest["run_id"],
            committed_at=datetime.fromisoformat(manifest["committed_at"]),
            manifest_hash=manifest["manifest_hash"],
            metrics=tuple(sorted({item.key.metric for item in roster})),
            methods=tuple(
                sorted({item.key.method for item in roster if item.key.method is not None})
            ),
            paired=manifest["manifest_version"] == 4,
        )
    except Exception as exc:
        _raise_unsupported_format(exc)
        refuse_store(
            "store.run.corrupt",
            "Committed run record is unreadable or inconsistent",
            **record,
            error=type(exc).__name__,
        )


class ParquetResultsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def _path(self, experiment_id: str, analysis_spec_hash: str, run_id: str) -> Path:
        return self.path / f"{run_record_key(experiment_id, analysis_spec_hash, run_id)}.parquet"

    def put(self, run: Run) -> None:
        if run.empty_selection_reason is not None:
            refuse_store(
                "store.run.empty",
                "An empty metric selection cannot be saved",
                reason=run.empty_selection_reason,
            )
        table = AnalysisEnvelope(run.cells, run.metadata).to_arrow(include_capture_metadata=True)
        metadata = dict(table.schema.metadata or {})
        key, encoded_manifest = _encode_manifest(run)
        metadata[key] = encoded_manifest
        table = table.replace_schema_metadata(metadata)
        target = self._path(run.experiment_id, run.analysis_spec_hash, run.run_id)
        fd, temporary = tempfile.mkstemp(dir=self.path, prefix=".run-")
        os.close(fd)
        try:
            pq.write_table(table, temporary)
            try:
                os.link(temporary, target)
            except FileExistsError:
                refuse_store(
                    "store.run.duplicate",
                    "Run IDs are immutable and already committed",
                    run_id=run.run_id,
                )
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @staticmethod
    def _load(table: pa.Table, *, run_id: str) -> Run:
        manifest = _read_manifest(table.schema.metadata, run_id=run_id)
        encoded_metadata = (table.schema.metadata or {}).get(b"increment.readout_metadata")
        stored_metadata_sha256 = (
            None
            if encoded_metadata is None
            else "sha256:"
            + hashlib.sha256(canonical_json_bytes(json.loads(encoded_metadata))).hexdigest()
        )
        envelope = AnalysisEnvelope.from_arrow(table)
        normalized_metadata_sha256 = (
            None
            if envelope.metadata is None
            else "sha256:"
            + hashlib.sha256(
                canonical_json_bytes(envelope.metadata.model_dump(mode="json"))
            ).hexdigest()
        )
        run = Run(
            experiment_id=manifest["experiment_id"],
            run_id=manifest["run_id"],
            analysis_spec_hash=manifest["analysis_spec_hash"],
            execution_identity_hash=manifest["execution_identity_hash"],
            registration_hash=manifest["registration_hash"],
            expected_roster=tuple(
                CellIdentity.from_payload(v) for v in manifest["expected_roster"]
            ),
            cells=envelope.cells,
            metadata=envelope.metadata,
            captured_at=datetime.fromisoformat(manifest["captured_at"]),
            committed_at=datetime.fromisoformat(manifest["committed_at"]),
            scope_analysis_hashes=tuple(manifest["scope_analysis_hashes"]),
            cell_scope_hashes=tuple(tuple(item) for item in manifest["cell_scope_hashes"]),
            manifest_version=manifest["manifest_version"],
            joint_evidence_sha256=manifest.get("joint_evidence_sha256"),
            decision_plan=(
                None
                if manifest.get("decision_plan") is None
                else CompiledPlanBinding.from_payload(manifest["decision_plan"])
            ),
            _stored_metadata_sha256=stored_metadata_sha256,
            _normalized_metadata_sha256=normalized_metadata_sha256,
        )
        if (
            run.manifest_hash != manifest["manifest_hash"]
            or run.source_content_digest != manifest["source_content_digest"]
            or run.artifact_manifest_sha256 != manifest["artifact_manifest_sha256"]
            or [list(item) for item in run.artifact_relation_digests]
            != manifest["artifact_relation_digests"]
        ):
            refuse_store(
                "store.run.corrupt", "Stored run manifest does not match payload", run_id=run.run_id
            )
        return run

    @staticmethod
    def _is_committed_path(path: Path) -> bool:
        return path.suffix == ".parquet" and re.fullmatch(r"[0-9a-f]{64}", path.stem) is not None

    def _load_committed(self, path: Path) -> Run:
        with path.open("rb") as handle:  # an OS error says nothing about the record
            try:
                table = pq.read_table(handle)
            except Exception as exc:
                if isinstance(exc, OSError) and exc.errno is not None:
                    raise
                _refuse_unreadable(path.stem, exc, path=path)
        try:
            return self._load(table, run_id=path.stem)
        except Exception as exc:
            _refuse_unreadable(path.stem, exc, path=path)

    def saved_runs(self, experiment_id: str) -> tuple[SavedRun, ...]:
        """List an experiment's saved runs, oldest first, from their manifests alone."""
        _require_identity({"experiment_id": experiment_id})
        listed = []
        for path in self.path.glob("*.parquet"):
            if not self._is_committed_path(path):
                continue
            manifest = _read_routed_manifest(path)
            if manifest["experiment_id"] != experiment_id:
                continue
            listed.append(_saved_run(manifest, record={"run_id": path.stem, "path": str(path)}))
        return tuple(sorted(listed, key=_listing_key))

    def open_run(
        self, experiment_id: str, analysis_spec_hash: str, run_id: str | None = None
    ) -> RunHandle:
        if run_id is not None:
            path = self._path(experiment_id, analysis_spec_hash, run_id)
            if path.exists():
                run = self._load_committed(path)
                if (
                    run.experiment_id != experiment_id
                    or run.analysis_spec_hash != analysis_spec_hash
                    or run.run_id != run_id
                ):
                    refuse_store(
                        "store.run.corrupt",
                        "Committed run identity does not match the requested key",
                        run_id=run_id,
                    )
                matches = [run]
            else:
                matches = []
        else:
            matches = []
            for path in self.path.glob("*.parquet"):
                if not self._is_committed_path(path):
                    continue
                manifest = _read_routed_manifest(path)
                if (
                    manifest.get("experiment_id") != experiment_id
                    or manifest.get("analysis_spec_hash") != analysis_spec_hash
                ):
                    continue
                matches.append(self._load_committed(path))
        if not matches:
            refuse_store(
                "store.run.not_found",
                "No completed run matches the request",
                experiment_id=experiment_id,
                analysis_spec_hash=analysis_spec_hash,
                run_id=run_id,
            )
        return pinned_run(latest_run(matches))

    def query(self, experiment_id: str, analysis_spec_hash: str, run_id: str | None = None):
        return self.open_run(experiment_id, analysis_spec_hash, run_id).envelope().to_arrow()

    def history(self, experiment_id: str, selector: HistorySelector):
        records = []
        for path in self.path.glob("*.parquet"):
            if not self._is_committed_path(path):
                continue
            if _read_routed_manifest(path).get("experiment_id") != experiment_id:
                continue
            run = self._load_committed(path)
            found = [
                cell
                for cell in run.cells
                if (
                    cell.identity.metric_hash == selector.metric_hash
                    and cell.identity.estimator_id == selector.estimator_id
                    and cell.identity.method_config_hash == selector.method_config_hash
                    and cell.identity.method_instance_id == selector.method_instance_id
                    and cell.identity.scope is not None
                    and cell.identity.scope.hash() == selector.scope_hash
                )
                and (selector.contrast is None or _matches_contrast(run, cell, selector.contrast))
                and (selector.role is None or cell.identity.key.method_role == selector.role)
            ]
            if len(found) > 1:
                refuse_store(
                    "store.history.ambiguous",
                    "History selector resolves ambiguously",
                    run_id=run.run_id,
                    matches=len(found),
                )
            if found:
                records.append((run, found[0]))
        return history_table(records)
