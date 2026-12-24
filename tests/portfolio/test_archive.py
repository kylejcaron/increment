"""The experiment archive file: programs, registrations, runs, saving and synthesis."""

import copy
import hashlib
import inspect
import json
import os
import pickle
import shutil
import stat
import warnings
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import increment
import increment.portfolio.archive as archive_module
from increment import (
    Experiment,
    Method,
    MetricSpec,
    Randomized,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.decide import Registration, decide
from increment.errors import CodedError, IncrementWarning, InvalidRequestError
from increment.estimation.readout_types import cell_order
from increment.historical_prior import Baseline, PriorHeader
from increment.historical_prior import fit_prior as fit_historical_prior
from increment.historical_prior_evidence import Cohort, History, PinnedRun
from increment.kernel.contracts import scalar_cuped_config_hash
from increment.portfolio import (
    ArchivedMetric,
    DecisionEvidence,
    DeploymentEvent,
    EvidenceCorpus,
    ExperimentArchive,
    ExperimentStop,
    IntegrityFinding,
    JointCapture,
    JointProtocol,
    PortfolioExperiment,
    ReplicationComparison,
    TerminalDecision,
    TrialAvailability,
    TrialEvidence,
    TrialRegistration,
    capture_joint,
    estimate_trial_relationship,
    summarize_decisions,
    summarize_program,
)
from increment.results import AnalysisEnvelope
from increment.semantics.design import (
    AdjustmentSet,
    Encouragement,
    ExclusionRestriction,
    Observational,
    UptakeSpec,
)
from increment.semantics.models import CupedCovariateBinding, Measure
from increment.store import ParquetResultsStore, ResultsStore, Run
from increment.synthesis import (
    Member,
    Replication,
    ReplicationSet,
    SynthesisResult,
    capture,
    synthesize,
)
from increment.workflows import export_moments
from tests._unit_boundary import backend_fixture
from tests.covariate_cases import allow_tenure_imbalance
from tests.warning_codes import allow_warning_codes

FIXTURE = Path(__file__).parents[1] / "fixtures" / "experiment_archive_v1.json"
FIXTURE_V2 = FIXTURE.with_name("experiment_archive_v2.json")
MARKETS = ("east", "north", "south", "west")
REGISTERED = datetime(2026, 1, 5, tzinfo=UTC)
# Runs are saved from SAVED_AT; BASE dates pins and removals after every save, before today.
SAVED_AT = datetime(2026, 1, 10, tzinfo=UTC)
BASE = datetime(2026, 2, 1, tzinfo=UTC)
DAY = timedelta(days=1)
MINUTE = timedelta(minutes=1)
SECOND = timedelta(seconds=1)
# LATER follows every pin and event the tests date, before today: rosters are read and
# backfilled experiments registered there.
LATER = BASE + 20 * DAY
RULE: dict[str, Any] = {
    "rule_id": "checkout-ship",
    "rule_version": "1",
    "rule_available_at": REGISTERED,
}
# The version 2 fields every program and experiment written today carries, at their defaults.
PROGRAM_RULE_DEFAULTS = {"rule_id": None, "rule_version": None, "rule_available_at": None}
ENTRY_V2_DEFAULTS = {
    "registration_available_at": None,
    "rule_id": None,
    "rule_version": None,
    "rule_available_at": None,
    "backfilled": False,
    "methods": {},
    "unmeasured_only_while_open": {},
    "decision": None,
    "stops": [],
    "deployments": [],
    "integrity_findings": [],
}
PROGRAM_FILE = {
    "intervention_class": "checkout",
    "intervention": "new checkout",
    "comparator": "current checkout",
    "population": "eligible checkout accounts",
    "observation_window": "first seven days after assignment",
    "randomization_unit": "account",
    "control": "current",
    "treatment": "new",
    "one_fixed_look": True,
    "independent_units": True,
    "metrics": {
        "revenue": {
            "definition": "seven-day revenue per assigned account v1",
            "unit": "USD",
            "untransformed": True,
            "finite_variance": True,
            "positive_ratio_scale": True,
        }
    },
} | PROGRAM_RULE_DEFAULTS


def _canonical(data):
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


REVENUE = ArchivedMetric(
    "seven-day revenue per assigned account v1",
    "USD",
    untransformed=True,
    finite_variance=True,
    positive_ratio_scale=True,
)
ORDERS = ArchivedMetric("seven-day orders per assigned account v1", "orders", untransformed=True)
CUPED = increment.Method.cuped(
    covariates=increment.CupedCovariate(name="pre_revenue", kind="continuous")
)
MULTICOVARIATE = increment.Method.cuped_multicovariate(covariates=["pre_revenue", "pre_orders"])
# The saved JSON of CUPED's declaration: the covariate with its default missing policy.
CUPED_FILE = {
    "variance_reduction": "cuped",
    "covariate": {"name": "pre_revenue", "kind": "continuous", "missing": "refuse"},
}


def _add_program(archive, name="checkout-v1", **changes):
    fields = {
        "intervention_class": "checkout",
        "intervention": "new checkout",
        "comparator": "current checkout",
        "population": "eligible checkout accounts",
        "observation_window": "first seven days after assignment",
        "randomization_unit": "account",
        "control": "current",
        "treatment": "new",
        "one_fixed_look": True,
        "independent_units": True,
        "metrics": {"revenue": REVENUE},
    }
    archive.add_program(name, **(fields | changes))


def _registration_fields(eid):
    return {
        "program": "checkout-v1",
        "setting": eid,
        "independence_group": eid,
        "protocol_id": f"registry/{eid}/v1",
        "registered_at": REGISTERED,
        "planned_control": 200,
        "planned_treatment": 200,
    }


def _register(archive, eid, **changes):
    archive.register(eid, **(_registration_fields(eid) | changes))


def _register_experiment(archive, experiment, **changes):
    archive.register(experiment, **(_registration_fields(experiment.experiment_id) | changes))


def _entry_file(eid, **changes):
    entry = {
        "program": "checkout-v1",
        "setting": eid,
        "independence_group": eid,
        "protocol_id": f"registry/{eid}/v1",
        "registered_at": "2026-01-05T00:00:00Z",
        "planned_control": 200,
        "planned_treatment": 200,
        "enrollment_start": None,
        "excluded": None,
        "control": None,
        "treatment": None,
        "run": None,
        "removed_runs": [],
    } | ENTRY_V2_DEFAULTS
    return entry | changes


def _reregister_fixture_east(archive, **changes):
    """Restate the version 1 fixture's east, which has a recorded run and a removed run."""
    fields = _registration_fields("east") | {"enrollment_start": REGISTERED + DAY}
    archive.register("east", **(fields | changes), replace=True)


def _code(excinfo):
    return excinfo.value.code


def _utc(moment):
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_saved_archive_reopens_equal_from_another_directory(tmp_path, monkeypatch):
    path = tmp_path / "repo" / "archive.json"
    path.parent.mkdir()
    monkeypatch.chdir(tmp_path)
    archive = ExperimentArchive.create("repo/archive.json", paired_dir="secure/paired")
    _add_program(archive)
    for eid in MARKETS[:3]:
        _register(archive, eid)
    plus_two = timezone(timedelta(hours=2))
    _register(
        archive,
        "west",
        registered_at=datetime(2026, 1, 5, 1, tzinfo=plus_two),
        enrollment_start=datetime(2026, 1, 6, tzinfo=plus_two),
        control="legacy",
        treatment="fast",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    archive.save()

    west = _entry_file(
        "west",
        registered_at="2026-01-04T23:00:00Z",
        enrollment_start="2026-01-05T22:00:00Z",
        control="legacy",
        treatment="fast",
    )
    expected = {
        "schema_version": 2,
        "programs": {"checkout-v1": PROGRAM_FILE},
        "experiments": {eid: _entry_file(eid) for eid in MARKETS[:3]} | {"west": west},
    }
    saved = path.read_bytes()
    assert saved.decode() == _canonical(expected)
    assert str(tmp_path) not in saved.decode()

    reopened = ExperimentArchive.open("../repo/archive.json", paired_dir="../secure/paired")
    reopened.save()
    assert path.read_bytes() == saved


def test_create_refuses_existing_path(tmp_path):
    path = tmp_path / "archive.json"
    path.write_text("{}\n")
    with pytest.raises(CodedError) as excinfo:
        ExperimentArchive.create(path)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    assert path.read_text() == "{}\n"


def test_open_refuses_a_missing_path(tmp_path):
    path = tmp_path / "archive.json"
    with pytest.raises(CodedError) as excinfo:
        ExperimentArchive.open(path)
    assert (_code(excinfo), excinfo.value.context["model"]) == (
        "portfolio.archive.missing_entry",
        "ExperimentArchive.open",
    )
    assert not path.exists()


def test_register_refuses_unknown_program_and_duplicate_id(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    with pytest.raises(CodedError) as excinfo:
        _register(archive, "east", registered_at=datetime(2026, 1, 5), planned_control=-1)
    assert (_code(excinfo), excinfo.value.context["model"]) == (
        "portfolio.archive.missing_entry",
        "ExperimentArchive.register",
    )

    _add_program(archive)
    _register(archive, "east")
    with pytest.raises(CodedError) as excinfo:
        _register(archive, "east", setting="east coast")
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"

    _register(archive, "east", setting="east coast", replace=True)
    archive.save()
    assert json.loads(path.read_text())["experiments"] == {
        "east": _entry_file("east", setting="east coast")
    }


def test_registration_times_must_be_aware(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for field in ("registered_at", "enrollment_start"):
        with pytest.raises(InvalidRequestError) as excinfo:
            _register(archive, "east", **{field: datetime(2026, 1, 5)})
        assert (_code(excinfo), excinfo.value.context["field"]) == ("model.field.type", field)


@pytest.mark.parametrize(("name", "code"), [("", "model.field.length"), (7, "model.field.type")])
def test_unusable_program_name_or_experiment_id_refuses_before_recording(tmp_path, name, code):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    _register(archive, "east")

    with pytest.raises(InvalidRequestError) as excinfo:
        _add_program(archive, name)
    assert (_code(excinfo), excinfo.value.context["model"]) == (
        code,
        "ExperimentArchive.add_program",
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, name, setting="east", independence_group="east")
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        code,
        "ExperimentArchive.register",
        "experiment",
    )

    archive.save()
    assert path.read_text() == _canonical(
        {
            "schema_version": 2,
            "programs": {"checkout-v1": PROGRAM_FILE},
            "experiments": {"east": _entry_file("east")},
        }
    )


def test_bad_field_refusal_names_the_public_method(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)

    with pytest.raises(InvalidRequestError) as excinfo:
        _add_program(archive, "checkout-v2", intervention="")
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        "model.field.length",
        "ExperimentArchive.add_program",
        "intervention",
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "east", planned_control=-1)
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        "model.field.range",
        "ExperimentArchive.register",
        "planned_control",
    )


def test_rule_is_declared_whole(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    archive.save()
    before = path.read_bytes()
    # A minute ahead: any time after the current time refuses.
    future = datetime.now(UTC) + MINUTE
    attempts = (
        (lambda: _add_program(archive, "checkout-v2", rule_id="checkout-ship"), "add_program"),
        (lambda: _register(archive, "east", rule_version="1"), "register"),
        (lambda: _add_program(archive, "checkout-v2", rule_available_at=REGISTERED), "add_program"),
        (
            lambda: _add_program(archive, "checkout-v2", **RULE | {"rule_available_at": future}),
            "add_program",
        ),
        (lambda: _register(archive, "east", registration_available_at=future), "register"),
        (lambda: _register(archive, "east", registered_at=future), "register"),
    )
    expected = (
        ("model.field.missing", "rule_version"),
        ("model.field.missing", "rule_id"),
        ("model.field.missing", "rule_id"),
        ("model.field.range", "rule_available_at"),
        ("model.field.range", "registration_available_at"),
        ("model.field.range", "registered_at"),
    )
    for (attempt, method), (code, field) in zip(attempts, expected, strict=True):
        with pytest.raises(InvalidRequestError) as excinfo:
            attempt()
        context = excinfo.value.context
        assert (_code(excinfo), context["model"], context["field"]) == (
            code,
            f"ExperimentArchive.{method}",
            field,
        )
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(pl.DataFrame([_registry_row("east", registered_at=future)]))
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        "model.field.range",
        "ExperimentArchive.register_frame[row 0, 'east']",
        "registered_at",
    )
    archive.save()
    assert path.read_bytes() == before


def test_replacement_keeps_omitted_rule_and_availability_with_their_times(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive, **RULE)
    _register(
        archive,
        "east",
        registration_available_at=REGISTERED + DAY,
        rule_id="checkout-ship",
        rule_version="2",
        rule_available_at=REGISTERED + 4 * DAY,
    )

    def saved_east():
        archive.save()
        east = json.loads(path.read_text())["experiments"]["east"]
        fields = ("registration_available_at", "rule_id", "rule_version", "rule_available_at")
        return tuple(east[field] for field in fields)

    override_at_9 = ("2026-01-06T00:00:00Z", "checkout-ship", "2", "2026-01-09T00:00:00Z")
    _register(archive, "east", setting="East", replace=True)
    assert saved_east() == override_at_9
    _register(archive, "east", rule_id="checkout-ship", rule_version="2", replace=True)
    assert saved_east() == override_at_9
    _register(archive, "east", rule_available_at=REGISTERED + 3 * DAY, replace=True)
    assert saved_east() == override_at_9[:3] + ("2026-01-08T00:00:00Z",)
    # The program's rule now equals the kept override; an edit that omits the rule keeps
    # the override and its time rather than falling back to the program's earlier one.
    _add_program(archive, replace=True, **RULE | {"rule_version": "2"})
    _register(archive, "east", setting="East side", replace=True)
    assert saved_east() == override_at_9[:3] + ("2026-01-08T00:00:00Z",)
    _register(archive, "east", rule_id="checkout-ship", rule_version="2", replace=True)
    assert saved_east() == ("2026-01-06T00:00:00Z", None, None, None)


def test_register_refuses_dating_the_programs_rule(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive, **RULE)
    _register(archive, "east", rule_id="checkout-ship", rule_version="2")
    archive.save()
    before = path.read_bytes()
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "east", replace=True, **RULE | {"rule_available_at": REGISTERED + DAY})
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        "model.field.range",
        "ExperimentArchive.register",
        "rule_available_at",
    )
    archive.save()
    assert path.read_bytes() == before


# The digest of the canonical JSON of the four markets' set, written before a protocol
# reference could be omitted; the set leaves both setting declarations unstated (null).
FOUR_MARKET_SET_SHA256 = "b851be4a8fe7f58a2867c6f61f06c2cf9eeaba1e8b9b02e51d09d6581b99cdfe"


def test_protocol_id_is_optional(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    with_protocols = _replication_set(archive)
    digest = hashlib.sha256(with_protocols.to_json().encode()).hexdigest()
    assert digest == FOUR_MARKET_SET_SHA256

    fields = _registration_fields("central")
    del fields["protocol_id"]
    archive.register("central", **fields)
    archive.save()
    assert json.loads(path.read_text())["experiments"]["central"]["protocol_id"] is None
    central = _replication_set(archive, experiments=["central"], inclusion_rule="central only")
    assert central.members[0].protocol_id is None
    assert ReplicationSet.from_json(central.to_json()) == central


def test_equal_arms_refuse_before_recording(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    _register(archive, "east")
    _register(archive, "north", control="old")

    for arms in ({"control": "new"}, {"treatment": "old"}):
        with pytest.raises(InvalidRequestError) as excinfo:
            _add_program(archive, replace=True, **arms)
        assert _code(excinfo) == "synthesis.target_mismatch"
    for arms in ({"control": "new"}, {"treatment": "current"}, {"control": "a", "treatment": "a"}):
        with pytest.raises(InvalidRequestError) as excinfo:
            _register(archive, "east", replace=True, **arms)
        assert _code(excinfo) == "synthesis.target_mismatch"

    archive.save()
    assert path.read_text() == _canonical(
        {
            "schema_version": 2,
            "programs": {"checkout-v1": PROGRAM_FILE},
            "experiments": {
                "east": _entry_file("east"),
                "north": _entry_file("north", control="old"),
            },
        }
    )


def test_save_keeps_the_file_mode_and_creates_with_the_umask_default(tmp_path):
    path = tmp_path / "archive.json"
    previous = os.umask(0o027)
    try:
        ExperimentArchive.create(path).save()
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640

    path.chmod(0o664)
    archive = ExperimentArchive.open(path)
    _add_program(archive)
    archive.save()
    assert stat.S_IMODE(path.stat().st_mode) == 0o664


def test_save_into_a_missing_directory_refuses_naming_it(tmp_path):
    directory = tmp_path.resolve() / "missing"
    archive = ExperimentArchive.create(directory / "archive.json")
    _add_program(archive)
    with pytest.raises(CodedError) as excinfo:
        archive.save()
    assert (_code(excinfo), excinfo.value.context["name"]) == (
        "portfolio.archive.missing_entry",
        str(directory),
    )
    assert not directory.exists()

    directory.mkdir()
    archive.save()
    assert "checkout-v1" in json.loads((directory / "archive.json").read_text())["programs"]


def test_remove_run_refusals_leave_the_archive_unchanged(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    _register(archive, "east")
    archive.save()
    written = path.read_bytes()
    attempts = (
        (BASE, "no run was added", "portfolio.archive.missing_entry"),
        (datetime(2026, 2, 1), "naive time", "model.field.type"),
        (BASE, "", "model.field.length"),
    )
    for at, note, code in attempts:
        with pytest.raises(InvalidRequestError) as excinfo:
            archive.remove_run("east", at=at, note=note)
        assert _code(excinfo) == code
    archive.save()
    assert path.read_bytes() == written


def _with_version(version):
    def change(data):
        data["schema_version"] = version
        return json.dumps(data)

    return change


def _extra_key(data):
    data["experiments"]["north"]["notes"] = "kept by hand"
    return json.dumps(data)


def _short_manifest(data):
    data["experiments"]["east"]["run"]["manifest_hash"] = "sha256:abc"
    return json.dumps(data)


def _duplicate_id(data):
    north = json.dumps(data["experiments"]["north"])
    east = json.dumps(data["experiments"]["east"])
    program = json.dumps(data["programs"])
    return (
        f'{{"schema_version": 1, "programs": {program}, '
        f'"experiments": {{"north": {north}, "east": {east}, "north": {north}}}}}'
    )


def _duplicate_removal(data):
    removed = data["experiments"]["east"]["removed_runs"]
    removed.append(dict(removed[0], note="removed twice in a merge"))
    return json.dumps(data)


def _unknown_program(data):
    data["experiments"]["north"]["program"] = "checkout-v2"
    return json.dumps(data)


def _excluded_with_run(data):
    data["experiments"]["east"]["excluded"] = data["experiments"]["west"]["excluded"]
    return json.dumps(data)


def _rule_without_time(data):
    data["programs"]["checkout-v1"] |= RULE | {"rule_available_at": None}
    return json.dumps(data)


STOP_FILE = {
    "occurred_at": "2026-01-10T00:00:00Z",
    "available_at": "2026-01-11T00:00:00Z",
    "reason": "paused for a pricing incident",
}


def _duplicate_stop(data):
    data["experiments"]["north"]["stops"] = [STOP_FILE, dict(STOP_FILE)]
    return json.dumps(data)


EVIDENCE_FILE = {
    "experiment_id": "east",
    "digest": "sha256:" + "c4" * 32,
    "family_id": None,
    "run_id": None,
    "occurred_at": "2026-01-21T00:00:00Z",
    "available_at": "2026-01-22T00:00:00Z",
}


def _with_evidence(*evidence):
    def change(data):
        data["experiments"]["east"]["decision"] = {
            "outcome": "win",
            "rule_id": "checkout-ship",
            "rule_version": "1",
            "occurred_at": "2026-01-22T00:00:00Z",
            "available_at": "2026-01-23T00:00:00Z",
            "reason": None,
            "validation_link": None,
            "evidence": list(evidence),
        }
        return json.dumps(data)

    return change


@pytest.mark.grid("one file per distinct way a hand-edited archive is unreadable")
@pytest.mark.parametrize(
    "change",
    [
        _with_version(0),
        _with_version(True),
        _with_version(3),
        _extra_key,
        _short_manifest,
        _duplicate_id,
        _duplicate_removal,
        _unknown_program,
        _excluded_with_run,
        _rule_without_time,
        _duplicate_stop,
        _with_evidence(EVIDENCE_FILE, dict(EVIDENCE_FILE)),
        _with_evidence(EVIDENCE_FILE | {"family_id": "checkout"}),
    ],
    ids=[
        "version-0",
        "version-true",
        "version-3",
        "extra-key",
        "short-manifest",
        "duplicate-id",
        "duplicate-removal",
        "unknown-program",
        "excluded-with-run",
        "rule-without-time",
        "duplicate-stop",
        "duplicate-evidence",
        "evidence-family-without-run",
    ],
)
def test_unreadable_versions_fields_and_hashes_refuse(tmp_path, change):
    path = tmp_path / "archive.json"
    path.write_text(change(json.loads(FIXTURE.read_text())))
    with pytest.raises(CodedError) as excinfo:
        ExperimentArchive.open(path)
    assert _code(excinfo) == "portfolio.archive.unsupported_schema"


def test_version_one_fixture_saves_as_version_two(tmp_path):
    written = json.loads(FIXTURE.read_text())
    expected = copy.deepcopy(written)
    expected["schema_version"] = 2
    for program in expected["programs"].values():
        program |= {"rule_id": None, "rule_version": None, "rule_available_at": None}
    for entry in expected["experiments"].values():
        entry |= {
            "registration_available_at": None,
            "rule_id": None,
            "rule_version": None,
            "rule_available_at": None,
            "backfilled": False,
            "decision": None,
            "stops": [],
            "deployments": [],
            "integrity_findings": [],
            "methods": {},
            "unmeasured_only_while_open": {},
        }
    # A version 2 file saved before these fields existed reads them at the same defaults.
    for version in (1, 2):
        path = tmp_path / f"archive-{version}.json"
        path.write_text(_canonical(written | {"schema_version": version}))
        ExperimentArchive.open(path).save()
        assert path.read_text() == _canonical(expected)


def _resaved(path, data):
    """Write ``data`` as an archive file at ``path``, open it, save it and return the text."""
    path.write_text(_canonical(data))
    ExperimentArchive.open(path).save()
    return path.read_text()


def test_archive_version_2_reads_and_writes(tmp_path):
    path = tmp_path / "archive.json"
    fixture = json.loads(FIXTURE_V2.read_text())
    assert _resaved(path, fixture) == FIXTURE_V2.read_text()
    # A version 2 file saved before experiments declared methods reads them as none.
    undeclared = copy.deepcopy(fixture)
    for entry in undeclared["experiments"].values():
        del entry["methods"]
    assert _resaved(path, undeclared) == FIXTURE_V2.read_text()
    declared = copy.deepcopy(fixture)
    declared["experiments"]["north"]["methods"] = {"revenue": CUPED_FILE}
    # A binding with a pre-period measure, the richer member of the covariate union.
    declared["experiments"]["west"]["methods"] = {
        "revenue": {
            "variance_reduction": "cuped",
            "covariate": PRE_PERIOD_REVENUE.model_dump(mode="json"),
        }
    }
    assert _resaved(path, declared) == _canonical(declared)
    version_one = json.loads(FIXTURE.read_text())
    version_one["experiments"]["north"]["methods"] = {"revenue": CUPED_FILE}
    saved = json.loads(_resaved(path, version_one))
    assert saved["experiments"]["north"]["methods"] == {"revenue": CUPED_FILE}

    unreadable = (
        {"orders": CUPED_FILE},
        {"revenue": CUPED_FILE | {"variance_reduction": "cuped_multicovariate"}},
    )
    for methods in unreadable:
        declared["experiments"]["north"]["methods"] = methods
        path.write_text(_canonical(declared))
        with pytest.raises(CodedError) as excinfo:
            ExperimentArchive.open(path)
        assert _code(excinfo) == "portfolio.archive.unsupported_schema"


def test_save_after_another_save_refuses_and_keeps_theirs(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    archive.save()
    first = ExperimentArchive.open(path)
    second = ExperimentArchive.open(path)
    _register(first, "east")
    first.save()
    theirs = path.read_bytes()
    _register(second, "north")
    with pytest.raises(CodedError) as excinfo:
        second.save()
    assert _code(excinfo) == "portfolio.archive.changed_on_disk"
    assert path.read_bytes() == theirs

    other = tmp_path / "other.json"
    mine, yours = ExperimentArchive.create(other), ExperimentArchive.create(other)
    _add_program(mine)
    mine.save()
    kept = other.read_bytes()
    with pytest.raises(CodedError) as excinfo:
        yours.save()
    assert _code(excinfo) == "portfolio.archive.changed_on_disk"
    assert other.read_bytes() == kept


def test_archive_refusals_survive_pickle_and_deepcopy(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    stale = ExperimentArchive.create(path)
    archive.save()
    path_bad = tmp_path / "bad.json"
    path_bad.write_text('{"schema_version": 3, "programs": {}, "experiments": {}}')
    seen_path = tmp_path / "seen.json"
    shutil.copyfile(FIXTURE, seen_path)
    seen = ExperimentArchive.open(seen_path)
    attempts = (
        lambda: ExperimentArchive.create(path),
        lambda: _register(archive, "east"),
        lambda: ExperimentArchive.open(path_bad),
        stale.save,
        lambda: _reregister_fixture_east(seen, methods={"revenue": CUPED}),
    )
    codes = set()
    for attempt in attempts:
        with pytest.raises(CodedError) as excinfo:
            attempt()
        error = excinfo.value
        codes.add(error.code)
        for copied in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
            assert type(copied) is type(error)
            assert (copied.code, dict(copied.context), str(copied)) == (
                error.code,
                dict(error.context),
                str(error),
            )
    assert codes == {
        "portfolio.archive.duplicate_entry",
        "portfolio.archive.missing_entry",
        "portfolio.archive.unsupported_schema",
        "portfolio.archive.changed_on_disk",
        "portfolio.archive.method_fixed",
    }


def _reordered(value):
    if isinstance(value, dict):
        return {key: _reordered(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reordered(item) for item in reversed(value)]
    return value


def test_hand_merged_file_opens_in_any_order(tmp_path):
    data = json.loads(FIXTURE_V2.read_text())
    east = data["experiments"]["east"]
    first = east["removed_runs"][0]
    later = "2026-01-22T08:00:00Z"
    east["removed_runs"] = [
        first,
        dict(first, run_id="run-0", removed_at=later, note="merged from a branch"),
        dict(first, run_id="run-3", removed_at=later, note="merged from main"),
    ]
    east["stops"].append(
        {
            "occurred_at": "2026-01-17T00:00:00Z",
            "available_at": "2026-01-18T00:00:00Z",
            "reason": "paused for a data outage",
        }
    )
    east["decision"]["evidence"].insert(
        0,
        {
            "experiment_id": "east",
            "digest": "sha256:" + "d5" * 32,
            "family_id": None,
            "run_id": None,
            "occurred_at": "2026-01-20T00:00:00Z",
            "available_at": "2026-01-21T00:00:00Z",
        },
    )
    data["experiments"]["south"] = _entry_file("south")
    sorted_path, merged_path = tmp_path / "sorted.json", tmp_path / "merged.json"
    sorted_path.write_text(_canonical(data))
    merged_path.write_text(json.dumps(_reordered(data), indent=1))

    ExperimentArchive.open(sorted_path).save()
    ExperimentArchive.open(merged_path).save()
    assert sorted_path.read_text() == _canonical(data)
    assert merged_path.read_bytes() == sorted_path.read_bytes()


METRICS = ("revenue", "latency", "sessions")
EFFECTS = ((0.6, -0.2, 0.1), (-0.4, 0.5, 0.3), (0.5, 0.4, -0.3), (-0.3, -0.5, -0.2))


def _market(eid, effect, control="current", treatment="new"):
    revenue, latency, sessions = effect
    units = pl.DataFrame(
        {
            "unit": [f"{eid}/{i}" for i in range(400)],
            "arm": [control] * 200 + [treatment] * 200,
            "revenue": [10.0 + i % 4 + (revenue if i >= 200 else 0) for i in range(400)],
            "latency": [60.0 + i % 5 + (latency if i >= 200 else 0) for i in range(400)],
            "sessions": [2.0 + i % 2 + (sessions if i >= 200 else 0) for i in range(400)],
        }
    )
    return from_frame(
        units,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=eid,
        metrics=[MetricSpec(name=name) for name in METRICS],
        design=Randomized(
            control_group=control,
            allocation={control: 1, treatment: 1},
            allocation_scheme="independent",
        ),
    )


def _key(saved_run):
    return [saved_run.experiment_id, saved_run.analysis_spec_hash, saved_run.run_id]


def _save_at(store, record, committed_at, payload=None):
    """Save ``record`` as committed at ``committed_at``; its paired ``payload`` follows the run."""
    shift = committed_at - record.committed_at
    moved = replace(record, captured_at=record.captured_at + shift, committed_at=committed_at)
    store.put(moved)
    handle = store.open_run(*_key(moved))
    if payload is not None:
        payload = payload | {"run_manifest_hash": handle.run.manifest_hash}
    return handle, payload


@pytest.fixture(scope="module")
def market_template(tmp_path_factory):
    """Four paired markets, paired and unpaired re-runs of east, west with other arms; never written."""
    root = tmp_path_factory.mktemp("markets")
    store = ParquetResultsStore(root / "runs")
    keys = {}
    paired_runs = (*zip(MARKETS, EFFECTS, strict=True), ("east-paired-rerun", EFFECTS[0]))
    saved_at = (SAVED_AT + i * MINUTE for i in range(len(paired_runs) + 2))
    for name, effect in paired_runs:
        experiment, reader = _market(name.removesuffix("-paired-rerun"), effect)
        with reader:
            paired = capture_joint(experiment, reader, protocol=JointProtocol(metrics=METRICS))
        handle, payload = _save_at(store, paired.run, next(saved_at), paired.to_payload())
        keys[name] = _key(handle.run)
        (root / f"{name}.json").write_text(json.dumps(payload))
    unpaired = (
        ("east-rerun", _market("east", EFFECTS[0])),
        ("west-arms", _market("west", EFFECTS[3], control="legacy", treatment="fast")),
    )
    for name, (experiment, reader) in unpaired:
        with reader:
            keys[name] = _key(_save_at(store, run(experiment, reader).run, next(saved_at))[0].run)
    experiment, reader = _market("west", EFFECTS[3])
    with reader:
        late = run(experiment, reader, run_id="west-late").run
    keys["west-late"] = _key(_save_at(store, late, BASE + 12 * DAY)[0].run)
    (root / "keys.json").write_text(json.dumps(keys))
    return root


@dataclass(frozen=True)
class _Saved:
    root: Path
    store: ParquetResultsStore
    runs: dict[str, Run]
    paired: dict[str, JointCapture]


@pytest.fixture
def saved(market_template, tmp_path):
    root = tmp_path / "markets"
    shutil.copytree(market_template, root)
    store = ParquetResultsStore(root / "runs")
    keys = json.loads((root / "keys.json").read_text())
    handles = {name: store.open_run(*key) for name, key in keys.items()}
    paired = {
        name: JointCapture.replay(
            json.loads((root / f"{name}.json").read_text()), run=handles[name]
        )
        for name in (*MARKETS, "east-paired-rerun")
    }
    return _Saved(root, store, {name: handle.run for name, handle in handles.items()}, paired)


def _archive(saved):
    archive = ExperimentArchive.create(saved.root / "archive.json")
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    return archive


def _row(saved_run):
    return {
        "analysis_spec_hash": saved_run.analysis_spec_hash,
        "run_id": saved_run.run_id,
        "manifest_hash": saved_run.manifest_hash,
    }


def _summary_path(saved, saved_run):
    return saved.root / "paired" / f"{saved_run.manifest_hash.removeprefix('sha256:')}.json"


def _saved_experiments(saved):
    return json.loads((saved.root / "archive.json").read_text())["experiments"]


@pytest.mark.integration
def test_add_run_records_the_run_and_writes_its_paired_summary(saved):
    archive = _archive(saved)
    east, paired = saved.runs["east"], saved.paired["east"]
    before = datetime.now(UTC)
    archive.add_run(saved.store, east, paired=paired)
    after = datetime.now(UTC)
    archive.save()

    row = _saved_experiments(saved)["east"]["run"]
    pinned_at = datetime.fromisoformat(row.pop("pinned_at"))
    assert row == _row(east)
    assert before <= pinned_at <= after

    payload = json.loads(_summary_path(saved, east).read_text())
    assert payload == paired.to_payload()
    JointCapture.replay(payload, run=saved.store.open_run(*_key(east)))

    path = saved.root / "archive.json"
    written = path.read_bytes()
    ExperimentArchive.open(path).save()
    assert path.read_bytes() == written


def _east_item(saved):
    return next(
        item for item in saved.store.saved_runs("east") if item.run_id == saved.runs["east"].run_id
    )


@pytest.mark.integration
def test_add_run_takes_a_listed_run(saved):
    archive = _archive(saved)
    east = saved.runs["east"]
    archive.add_run(saved.store, _east_item(saved), paired=saved.paired["east"])
    archive.save()

    row = _saved_experiments(saved)["east"]["run"]
    row.pop("pinned_at")
    assert row == _row(east)
    assert json.loads(_summary_path(saved, east).read_text()) == saved.paired["east"].to_payload()


@pytest.mark.integration
def test_add_run_refuses_a_listed_run_whose_stored_manifest_differs(saved):
    archive = _archive(saved)
    stale = replace(_east_item(saved), manifest_hash=saved.runs["north"].manifest_hash)
    # A pin before the new save still names the changed run, not the order of times.
    before_saved = stale.committed_at - SECOND
    attempts = ((None, None), (saved.paired["east"], None), (None, before_saved))
    for paired, pinned_at in attempts:
        with pytest.raises(CodedError) as excinfo:
            archive.add_run(saved.store, stale, paired=paired, pinned_at=pinned_at)
        assert _code(excinfo) == "portfolio.corpus.run_mismatch"
    assert not (saved.root / "paired").exists()
    archive.save()
    assert _saved_experiments(saved)["east"]["run"] is None


@pytest.mark.integration
def test_paired_run_listed_later_is_added_by_replaying_its_kept_payload(saved):
    archive = _archive(saved)
    east = saved.runs["east"]
    item = _east_item(saved)
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(saved.store, item, paired=saved.paired["north"])
    assert _code(excinfo) == "portfolio.joint.replay_mismatch"
    assert not (saved.root / "paired").exists()
    archive.save()
    assert _saved_experiments(saved)["east"]["run"] is None

    kept = [
        json.loads((saved.root / f"{name}.json").read_text())
        for name in (*MARKETS, "east-paired-rerun")
    ]
    payload = {p["run_manifest_hash"]: p for p in kept}[item.manifest_hash]
    opened = saved.store.open_run(item.experiment_id, item.analysis_spec_hash, item.run_id)
    archive.add_run(saved.store, item, paired=JointCapture.replay(payload, run=opened))
    archive.save()

    row = _saved_experiments(saved)["east"]["run"]
    row.pop("pinned_at")
    assert row == _row(east)
    assert json.loads(_summary_path(saved, east).read_text()) == saved.paired["east"].to_payload()


@pytest.mark.integration
def test_add_run_refuses_a_run_with_other_arms(saved):
    archive = _archive(saved)
    _register(archive, "east", treatment="other", replace=True)
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"])
    assert _code(excinfo) == "portfolio.corpus.run_mismatch"
    assert not (saved.root / "paired").exists()


@pytest.mark.integration
def test_remove_run_refuses_a_time_before_the_run_was_pinned(saved):
    archive = _archive(saved)
    archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"])
    archive.save()
    path = saved.root / "archive.json"
    written = path.read_bytes()
    pinned_at = datetime.fromisoformat(_saved_experiments(saved)["east"]["run"]["pinned_at"])
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.remove_run("east", at=pinned_at - SECOND, note="removed too early")
    assert (_code(excinfo), excinfo.value.context["event"]) == (
        "portfolio.event.invalid_chronology",
        "run removal",
    )
    archive.save()
    assert path.read_bytes() == written


@pytest.mark.integration
def test_add_run_refuses_a_run_from_another_store(saved, tmp_path):
    archive = _archive(saved)
    elsewhere = ParquetResultsStore(tmp_path / "elsewhere")
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(elsewhere, saved.runs["east"], paired=saved.paired["east"])
    assert _code(excinfo) == "store.run.not_found"

    experiment, reader = _market("north", EFFECTS[1])
    with reader:
        unsaved = run(experiment, reader).run
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(saved.store, unsaved)
    assert _code(excinfo) == "store.run.not_found"

    assert not (saved.root / "paired").exists()
    archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"])
    archive.add_run(saved.store, saved.runs["north"], paired=saved.paired["north"])


@pytest.mark.integration
def test_add_run_refuses_paired_evidence_that_disagrees_with_the_run(saved):
    archive = _archive(saved)
    east, rerun = saved.runs["east"], saved.runs["east-rerun"]
    attempts = (
        (east, saved.paired["north"], "portfolio.joint.replay_mismatch"),
        (east, None, "portfolio.corpus.run_mismatch"),
        (rerun, saved.paired["east"], "portfolio.corpus.run_mismatch"),
    )
    for saved_run, paired, code in attempts:
        with pytest.raises(CodedError) as excinfo:
            archive.add_run(saved.store, saved_run, paired=paired)
        assert _code(excinfo) == code
        assert not (saved.root / "paired").exists()
    archive.add_run(saved.store, east, paired=saved.paired["east"])


@pytest.mark.integration
def test_add_run_replaces_a_truncated_paired_summary(saved):
    archive = _archive(saved)
    east, paired = saved.runs["east"], saved.paired["east"]
    summary = _summary_path(saved, east)
    summary.parent.mkdir()
    complete = json.dumps(paired.to_payload())
    summary.write_text(complete[: len(complete) // 2])
    archive.add_run(saved.store, east, paired=paired)
    assert json.loads(summary.read_text()) == paired.to_payload()


@pytest.mark.integration
def test_second_run_refuses_until_removed(saved):
    archive = _archive(saved)
    east, rerun = saved.runs["east"], saved.runs["east-rerun"]
    archive.add_run(saved.store, east, paired=saved.paired["east"], pinned_at=BASE)
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(saved.store, rerun)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"

    first, mistake, again = (BASE + day * DAY for day in (1, 3, 5))
    archive.remove_run("east", at=first, note="window was misconfigured")
    archive.add_run(saved.store, rerun, pinned_at=BASE + 2 * DAY)
    archive.remove_run("east", at=mistake, note="removed by mistake")
    archive.add_run(saved.store, rerun, pinned_at=BASE + 4 * DAY)
    archive.remove_run("east", at=again, note="superseded")
    archive.add_run(saved.store, rerun)
    archive.save()

    entry = _saved_experiments(saved)["east"]
    assert entry["run"]["run_id"] == rerun.run_id
    removed = entry["removed_runs"]
    assert [(row["removed_at"], row["note"]) for row in removed] == [
        (_utc(first), "window was misconfigured"),
        (_utc(mistake), "removed by mistake"),
        (_utc(again), "superseded"),
    ]
    assert [{key: row[key] for key in _row(east)} for row in removed] == [
        _row(east),
        _row(rerun),
        _row(rerun),
    ]

    path = saved.root / "archive.json"
    written = path.read_bytes()
    reopened = ExperimentArchive.open(path)
    with pytest.raises(CodedError) as excinfo:
        reopened.remove_run("east", at=again, note="superseded twice")
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    reopened.save()
    assert path.read_bytes() == written


MINUS_FIVE = timezone(timedelta(hours=-5))
LOCAL_BASE = BASE.astimezone(MINUS_FIVE)


def _pin(archive, saved, name, pinned_at):
    paired = saved.paired.get(name)
    archive.add_run(saved.store, saved.runs[name], paired=paired, pinned_at=pinned_at)


def _remove(archive, at):
    archive.remove_run("east", at=at, note="window misconfigured")


def _exclude(archive, eid, at):
    archive.exclude(eid, reason="canceled before launch", at=at)


def _reregister(archive, eid, registered_at):
    _register(archive, eid, registered_at=registered_at, replace=True)


def _before_saved(saved):
    return saved.runs["east"].committed_at.astimezone(MINUS_FIVE) - SECOND


def _local(days, seconds=0):
    moment = LOCAL_BASE + days * DAY + seconds * SECOND
    return lambda _saved: moment


def _stop(occurred_at, available_at=None, reason="paused for a pricing incident"):
    available_at = occurred_at if available_at is None else available_at
    return ExperimentStop(occurred_at=occurred_at, available_at=available_at, reason=reason)


def _decision(occurred_at, outcome="win", rule_id="checkout-ship", rule_version="1"):
    return TerminalDecision(
        outcome=outcome,
        rule_id=rule_id,
        rule_version=rule_version,
        occurred_at=occurred_at,
        available_at=occurred_at,
    )


def _at_time(moment):
    return lambda _saved: moment


@pytest.mark.integration
@pytest.mark.grid("one case per row of the spec's ordering label table")
@pytest.mark.parametrize(
    ("act", "event", "eid", "at"),
    [
        pytest.param(
            lambda a, s: _pin(a, s, "east", _before_saved(s)),
            "archive pin",
            "east",
            _before_saved,
            id="pin-before-saved",
        ),
        pytest.param(
            lambda a, s: (
                _reregister(a, "east", LOCAL_BASE + 2 * DAY),
                _pin(a, s, "east", LOCAL_BASE + DAY),
            ),
            "archive pin",
            "east",
            _local(1),
            id="pin-before-registration",
        ),
        pytest.param(
            lambda a, s: (
                _pin(a, s, "east", LOCAL_BASE + DAY),
                _remove(a, LOCAL_BASE + 3 * DAY),
                _pin(a, s, "east-rerun", LOCAL_BASE + 2 * DAY),
            ),
            "archive pin",
            "east",
            _local(2),
            id="pin-before-removal",
        ),
        pytest.param(
            lambda a, s: (
                _pin(a, s, "east", LOCAL_BASE + 2 * DAY),
                _remove(a, LOCAL_BASE + DAY),
            ),
            "run removal",
            "east",
            _local(1),
            id="removal-before-pin",
        ),
        pytest.param(
            lambda a, s: _exclude(a, "north", REGISTERED.astimezone(MINUS_FIVE) - DAY),
            "exclusion",
            "north",
            lambda _saved: REGISTERED - DAY,
            id="exclusion-before-registration",
        ),
        pytest.param(
            lambda a, s: (
                _pin(a, s, "east", LOCAL_BASE + DAY),
                _remove(a, LOCAL_BASE + 3 * DAY),
                _exclude(a, "east", LOCAL_BASE + 2 * DAY),
            ),
            "exclusion",
            "east",
            _local(2),
            id="exclusion-before-removal",
        ),
        pytest.param(
            lambda a, s: (
                _exclude(a, "west", LOCAL_BASE + DAY),
                _reregister(a, "west", LOCAL_BASE + 2 * DAY),
            ),
            "registration",
            "west",
            _local(2),
            id="registration-after-exclusion",
        ),
        pytest.param(
            lambda a, s: (
                _pin(a, s, "east", LOCAL_BASE + DAY),
                _remove(a, LOCAL_BASE + 2 * DAY),
                _reregister(a, "east", LOCAL_BASE + DAY + SECOND),
            ),
            "registration",
            "east",
            _local(1, seconds=1),
            id="registration-after-removed-pin",
        ),
        pytest.param(
            lambda a, s: a.record("east", _stop(REGISTERED - DAY)),
            "stop",
            "east",
            _at_time(REGISTERED - DAY),
            id="stop-before-registration",
        ),
        pytest.param(
            lambda a, s: a.record(
                "east",
                IntegrityFinding(
                    occurred_at=BASE + 2 * DAY, available_at=BASE + DAY, reason="logs missing"
                ),
            ),
            "integrity finding",
            "east",
            _at_time(BASE + 2 * DAY),
            id="finding-available-before-it-occurred",
        ),
        pytest.param(
            lambda a, s: (
                _register(
                    a, "east", replace=True, registration_available_at=REGISTERED + 2 * DAY, **RULE
                ),
                a.record("east", _decision(REGISTERED + DAY)),
            ),
            "decision",
            "east",
            _at_time(REGISTERED + DAY),
            id="decision-before-registration-available",
        ),
        pytest.param(
            # The rule's adoption at registration lifts the effective availability, so
            # only the declared time shows the error.
            lambda a, s: _register(
                a, "east", replace=True, registration_available_at=REGISTERED - DAY, **RULE
            ),
            "registration",
            "east",
            _at_time(REGISTERED),
            id="registration-available-before-registered",
        ),
        pytest.param(
            lambda a, s: (
                a.record("east", _stop(REGISTERED + DAY)),
                _reregister(a, "east", REGISTERED + 2 * DAY),
            ),
            "stop",
            "east",
            _at_time(REGISTERED + DAY),
            id="registration-moved-after-a-stop",
        ),
    ],
)
def test_every_ordering_hazard_raises_one_code_naming_its_bound(saved, act, event, eid, at):
    archive = _archive(saved)
    with pytest.raises(InvalidRequestError) as excinfo:
        act(archive, saved)
    context = excinfo.value.context
    assert _code(excinfo) == "portfolio.event.invalid_chronology"
    assert set(context) == {"event", "occurred_at", "experiment_id", "limit"}
    assert (context["event"], context["experiment_id"]) == (event, eid)
    assert context["occurred_at"] == at(saved).astimezone(UTC).isoformat()


@pytest.mark.integration
def test_pin_before_registration_leaves_no_paired_summary(saved):
    archive = _archive(saved)
    _reregister(archive, "east", LOCAL_BASE + 2 * DAY)
    with pytest.raises(InvalidRequestError) as excinfo:
        _pin(archive, saved, "east", LOCAL_BASE + DAY)
    assert _code(excinfo) == "portfolio.event.invalid_chronology"
    assert not _summary_path(saved, saved.runs["east"]).exists()


def _paired_east_saved_at(saved, committed_at):
    """East's paired run saved again, in its own store, as committed at ``committed_at``."""
    store = ParquetResultsStore(saved.root / "retimed")
    handle, payload = _save_at(
        store, saved.runs["east"], committed_at, saved.paired["east"].to_payload()
    )
    return store, handle.run, JointCapture.replay(payload, run=handle)


@pytest.mark.integration
def test_default_pin_follows_a_run_saved_on_a_clock_that_runs_ahead(saved):
    store, east, paired = _paired_east_saved_at(saved, datetime.now(UTC) + MINUTE)
    archive = _archive(saved)
    archive.add_run(store, east, paired=paired)
    archive.save()

    row = _saved_experiments(saved)["east"]["run"]
    assert datetime.fromisoformat(row["pinned_at"]) == east.committed_at


@pytest.mark.integration
def test_default_pin_refuses_a_run_saved_a_day_ahead_of_the_archiving_clock(saved):
    path = saved.root / "archive.json"
    store, east, paired = _paired_east_saved_at(saved, datetime.now(UTC) + DAY)
    archive = _archive(saved)
    archive.save()
    written = path.read_bytes()
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.add_run(store, east, paired=paired)
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        "model.field.range",
        "ExperimentArchive.add_run",
        "pinned_at",
    )
    assert not _summary_path(saved, east).exists()
    archive.save()
    assert path.read_bytes() == written


@pytest.mark.integration
def test_dates_in_the_future_refuse(saved):
    path = saved.root / "archive.json"
    archive = _archive(saved)
    archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"], pinned_at=BASE)
    archive.save()
    written = path.read_bytes()
    # A minute ahead: any pin, removal or exclusion after the current time refuses.
    future = datetime.now(UTC) + MINUTE
    attempts = (
        (lambda: _pin(archive, saved, "north", future), "add_run", "pinned_at"),
        (lambda: _remove(archive, future), "remove_run", "at"),
        (lambda: _exclude(archive, "north", future), "exclude", "at"),
    )
    for attempt, method, field in attempts:
        with pytest.raises(InvalidRequestError) as excinfo:
            attempt()
        context = excinfo.value.context
        assert (_code(excinfo), context["model"], context["field"]) == (
            "model.field.range",
            f"ExperimentArchive.{method}",
            field,
        )
    archive.save()
    assert path.read_bytes() == written


@pytest.mark.integration
def test_registration_with_a_run_accepts_only_availability_and_rule_changes(saved):
    path = saved.root / "archive.json"
    archive = _archive(saved)
    archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"], pinned_at=BASE)
    archive.save()
    run_row = _saved_experiments(saved)["east"]["run"]

    _register(
        archive,
        "east",
        replace=True,
        registration_available_at=REGISTERED + DAY,
        rule_id="checkout-ship",
        rule_version="2",
        rule_available_at=REGISTERED,
    )
    archive.save()
    east = _saved_experiments(saved)["east"]
    assert east["run"] == run_row
    fields = ("registration_available_at", "rule_id", "rule_version", "rule_available_at")
    assert [east[field] for field in fields] == [
        "2026-01-06T00:00:00Z",
        "checkout-ship",
        "2",
        "2026-01-05T00:00:00Z",
    ]
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "east", setting="East", replace=True)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"

    _add_program(archive, replace=True, **RULE)
    archive.save()
    written = path.read_bytes()
    with pytest.raises(InvalidRequestError) as excinfo:
        _add_program(archive, replace=True, comparator="old checkout")
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    archive.save()
    assert path.read_bytes() == written


@pytest.mark.integration
def test_backfilled_runs_keep_their_catalog_dates(saved):
    path = saved.root / "archive.json"
    archive = _archive(saved)
    _pin(archive, saved, "east", BASE + DAY)
    archive.remove_run("east", at=BASE + 2 * DAY, note="wrong window")
    _pin(archive, saved, "east-rerun", BASE + 3 * DAY)
    archive.save()
    ExperimentArchive.open(path).save()

    entry = _saved_experiments(saved)["east"]
    assert [(row["pinned_at"], row["removed_at"]) for row in entry["removed_runs"]] == [
        (_utc(BASE + DAY), _utc(BASE + 2 * DAY))
    ]
    assert entry["run"]["pinned_at"] == _utc(BASE + 3 * DAY)


@pytest.mark.integration
def test_replace_refuses_while_a_run_is_recorded(saved):
    archive = _archive(saved)
    east = saved.runs["east"]
    archive.add_run(saved.store, east, paired=saved.paired["east"], pinned_at=BASE)
    euros = ArchivedMetric(REVENUE.definition, "EUR", untransformed=True)
    corrections = (
        lambda: _register(archive, "east", setting="east coast", replace=True),
        lambda: _add_program(archive, comparator="previous checkout", replace=True),
        lambda: _add_program(archive, metrics={"revenue": euros}, replace=True),
    )
    for correct in corrections:
        with pytest.raises(CodedError) as excinfo:
            correct()
        assert _code(excinfo) == "portfolio.archive.duplicate_entry"

    archive.remove_run("east", at=BASE + DAY, note="wrong setting")
    for correct in corrections:
        correct()
    archive.save()
    entry = _saved_experiments(saved)["east"]
    assert entry["setting"] == "east coast"
    assert [{key: row[key] for key in _row(east)} for row in entry["removed_runs"]] == [_row(east)]


@pytest.mark.integration
def test_adding_a_metric_keeps_recorded_runs(saved):
    archive = _archive(saved)
    for eid in MARKETS:
        archive.add_run(saved.store, saved.runs[eid], paired=saved.paired[eid], pinned_at=BASE)
    archive.remove_run("east", at=BASE + DAY, note="window was misconfigured")
    archive.add_run(saved.store, saved.runs["east-rerun"])
    archive.save()
    recorded = _saved_experiments(saved)

    latency = ArchivedMetric("seven-day mean page latency v1", "ms", untransformed=True)
    _add_program(archive, metrics={"revenue": REVENUE, "latency": latency}, replace=True)
    archive.save()
    saved_file = json.loads((saved.root / "archive.json").read_text())
    assert "latency" in saved_file["programs"]["checkout-v1"]["metrics"]
    assert saved_file["experiments"] == recorded


JUDGMENTS: dict[str, Any] = {
    "model": "exchangeable",
    "scale": "difference",
    "selection": "outcome_independent",
}
NOTES: dict[str, Any] = {
    "inclusion_rule": "all four registered markets",
    "dependence": "independent",
    "independence_basis": "disjoint assigned accounts and controls",
    "model_rationale": "the size of the checkout effect can vary across markets",
}
LATENCY = ArchivedMetric("seven-day mean page latency v1", "ms", untransformed=True)


def _member(eid, **changes):
    """The reuse guide's roster member, with the program's intervention class."""
    fields: dict[str, Any] = {
        "experiment_id": eid,
        "metric": "revenue",
        "control": "current",
        "treatment": "new",
        "setting": eid,
        "independence_group": eid,
        "protocol_id": f"registry/{eid}/v1",
        "intervention": "new checkout",
        "comparator": "current checkout",
        "metric_definition": "seven-day revenue per assigned account v1",
        "metric_unit": "USD",
        "observation_window": "first seven days after assignment",
        "randomization_unit": "account",
        "fixed_terminal": True,
        "independent_units": True,
        "untransformed": True,
        "finite_variance": True,
        "positive_ratio_scale": True,
        "planned_n_control": 200,
        "planned_n_treat": 200,
        "intervention_class": "checkout",
    }
    return Member(**(fields | changes))


def _declared(method):
    """The declaration a roster member stores for ``method``."""
    return _member("declared", method=method).method


DECLARED_CUPED = _declared(CUPED)


def _roster(members=None, target_settings="eligible checkout accounts", **notes):
    return ReplicationSet(
        members=tuple(_member(eid) for eid in MARKETS) if members is None else members,
        target_settings=target_settings,
        **JUDGMENTS,
        **(NOTES | notes),
    )


def _captured(member, saved_run):
    return capture(
        member, AnalysisEnvelope(saved_run.cells, saved_run.metadata), scale="difference"
    )


def _expected(saved, roster):
    return tuple(_captured(member, saved.runs[member.experiment_id]) for member in roster.members)


def _with_runs(saved, markets=MARKETS, pinned_at=None):
    archive = _archive(saved)
    for eid in markets:
        archive.add_run(saved.store, saved.runs[eid], paired=saved.paired[eid], pinned_at=pinned_at)
    return archive


def _replication_set(archive, **changes):
    arguments = {"metric": "revenue"} | JUDGMENTS | NOTES | changes
    return archive.replication_set("checkout-v1", **arguments)


def test_leaving_out_a_registered_experiment_requires_an_inclusion_rule(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    with pytest.raises(InvalidRequestError) as excinfo:
        _replication_set(archive, experiments=MARKETS[:3], inclusion_rule=None)
    assert _code(excinfo) == "model.field.missing"
    assert excinfo.value.context["field"] == "inclusion_rule"

    listed = _replication_set(archive, experiments=MARKETS[:3], inclusion_rule="west canceled")
    assert [m.experiment_id for m in listed.members] == list(MARKETS[:3])
    complete = _replication_set(archive, inclusion_rule=None)
    assert len(complete.members) == len(MARKETS)

    # A set built before another experiment was registered now leaves it out unexplained.
    _register(archive, "central")
    with pytest.raises(CodedError) as excinfo:
        archive.records(ParquetResultsStore(tmp_path / "runs"), complete)
    assert _code(excinfo) == "portfolio.archive.replication_set_mismatch"


def test_correcting_an_excluded_registration_cannot_date_it_after_the_exclusion(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    _register(archive, "west")
    excluded_at = datetime(2026, 1, 10, tzinfo=UTC)
    archive.exclude("west", reason="canceled before launch", at=excluded_at)
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "west", registered_at=datetime(2026, 1, 11, tzinfo=UTC), replace=True)
    assert (_code(excinfo), excinfo.value.context["event"]) == (
        "portfolio.event.invalid_chronology",
        "registration",
    )
    _register(archive, "west", setting="West", replace=True)


def test_excluded_experiments_leave_the_set_and_are_named_in_its_inclusion_rule(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    minus_five = timezone(timedelta(hours=-5))
    west_at = datetime(2026, 1, 9, 21, tzinfo=minus_five)
    archive.exclude("west", reason="canceled before launch", at=west_at)
    archive.exclude("north", reason="registered by mistake", at=datetime(2026, 1, 7, tzinfo=UTC))
    generated = (
        "Excluded: north (registered by mistake, excluded 2026-01-07); "
        "Excluded: west (canceled before launch, excluded 2026-01-10)"
    )
    kept = (_member("east"), _member("south"))
    assert _replication_set(archive, inclusion_rule=None) == _roster(kept, inclusion_rule=generated)
    stated = _replication_set(archive, inclusion_rule="markets that launched")
    assert stated == _roster(kept, inclusion_rule=f"markets that launched; {generated}")

    with pytest.raises(InvalidRequestError) as excinfo:
        _replication_set(archive, experiments=["east", "west"], inclusion_rule="east and west")
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    with pytest.raises(InvalidRequestError) as excinfo:
        _replication_set(archive, experiments=["east"], inclusion_rule=None)
    assert (_code(excinfo), excinfo.value.context["field"]) == (
        "model.field.missing",
        "inclusion_rule",
    )

    # Generated exclusion text is not a reason for leaving out a later registration.
    generated_only = _replication_set(archive, inclusion_rule=None)
    _register(archive, "central")
    with pytest.raises(CodedError) as excinfo:
        archive.records(ParquetResultsStore(tmp_path / "runs"), generated_only)
    assert _code(excinfo) == "portfolio.archive.replication_set_mismatch"

    # A set built before a later exclusion cannot pass its old note off as a reason.
    _register(archive, "zz")
    archive.exclude("zz", reason="registered by mistake", at=BASE)
    with pytest.raises(CodedError) as excinfo:
        archive.records(ParquetResultsStore(tmp_path / "runs"), generated_only)
    assert _code(excinfo) == "portfolio.archive.replication_set_mismatch"

    # Even when every left-out experiment is excluded, an outdated note refuses.
    archive.exclude("central", reason="registered by mistake", at=BASE)
    current = _replication_set(archive, inclusion_rule=None)
    archive.records(ParquetResultsStore(tmp_path / "runs"), current)
    _register(archive, "zzz")
    archive.exclude("zzz", reason="registered by mistake", at=BASE)
    with pytest.raises(CodedError) as excinfo:
        archive.records(ParquetResultsStore(tmp_path / "runs"), current)
    assert _code(excinfo) == "portfolio.archive.replication_set_mismatch"


def test_exclusion_is_saved_in_utc_and_survives_correcting_the_registration(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    _register(archive, "west")
    plus_two = timezone(timedelta(hours=2))
    archive.exclude(
        "west", reason="canceled before launch", at=datetime(2026, 1, 9, 17, tzinfo=plus_two)
    )
    _register(archive, "west", setting="west coast", replace=True)
    archive.save()
    excluded = {"at": "2026-01-09T15:00:00Z", "reason": "canceled before launch"}
    expected = _entry_file("west", setting="west coast", excluded=excluded)
    assert json.loads(path.read_text())["experiments"] == {"west": expected}
    written = path.read_bytes()
    ExperimentArchive.open(path).save()
    assert path.read_bytes() == written


@pytest.mark.integration
def test_archive_replication_set_and_records_equal_the_hand_built_ones(saved):
    archive = _with_runs(saved)
    replications = _replication_set(archive)
    assert replications == _roster()
    records = archive.records(saved.store, replications)
    assert records == _expected(saved, _roster())
    assert synthesize(replications, records).mean.point == pytest.approx(0.1, abs=1e-10)


@pytest.mark.integration
def test_pooled_estimate_is_withheld_with_one_market_without_a_run(saved):
    archive = _with_runs(saved, MARKETS[:3])
    replications = _replication_set(archive)
    records = archive.records(saved.store, replications)
    west = Replication.missing(_member("west"), scale="difference", reason="run_not_added")
    assert records == (*_expected(saved, _roster(_roster().members[:3])), west)
    assert synthesize(replications, records).mean.point is None

    three = _replication_set(archive, experiments=MARKETS[:3], inclusion_rule="markets with runs")
    pooled = synthesize(three, archive.records(saved.store, three))
    assert pooled.mean.point == pytest.approx((0.6 - 0.4 + 0.5) / 3, abs=1e-10)


@pytest.mark.integration
def test_removed_run_note_survives_synthesis(saved):
    archive = _with_runs(saved, pinned_at=BASE)
    plus_two = timezone(timedelta(hours=2))
    latest = BASE + 3 * DAY
    archive.remove_run("west", at=BASE + DAY, note="window misconfigured")
    archive.add_run(
        saved.store, saved.runs["west"], paired=saved.paired["west"], pinned_at=BASE + 2 * DAY
    )
    archive.remove_run("west", at=latest.astimezone(plus_two), note="arms were swapped")
    replications = _replication_set(archive)
    records = archive.records(saved.store, replications)

    west = records[-1]
    assert west.model_dump(mode="json")["reason"] == {
        "code": "run_not_added",
        "context": {"removed_at": _utc(latest), "note": "arms were swapped"},
    }
    assert Replication.from_json(west.to_json()) == west
    result = synthesize(replications, records)
    assert SynthesisResult.from_json(result.to_json()) == result


@pytest.mark.integration
def test_set_from_registration_works_after_runs_are_added(saved):
    archive = _archive(saved)
    before = _replication_set(archive)
    for eid in MARKETS:
        archive.add_run(saved.store, saved.runs[eid], paired=saved.paired[eid], pinned_at=BASE)
    assert _replication_set(archive) == before
    assert archive.records(saved.store, before) == _expected(saved, before)
    archive.remove_run("east", at=BASE + DAY, note="window misconfigured")
    assert _replication_set(archive) == before


@pytest.mark.integration
def test_set_survives_adding_a_metric(saved):
    archive = _with_runs(saved)
    before = _replication_set(archive)
    _add_program(archive, metrics={"revenue": REVENUE, "latency": LATENCY}, replace=True)
    assert _replication_set(archive) == before
    assert archive.records(saved.store, before) == _expected(saved, before)

    latency = _replication_set(archive, metric="latency")
    assert latency.members == tuple(
        _member(
            eid,
            metric="latency",
            metric_definition="seven-day mean page latency v1",
            metric_unit="ms",
            finite_variance=None,
            positive_ratio_scale=None,
        )
        for eid in MARKETS
    )


def test_records_refuse_a_set_the_archive_did_not_build(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    _add_program(archive, "checkout-v2")
    for eid in MARKETS:
        _register(archive, eid)
    _register(archive, "central", program="checkout-v2")
    store = ParquetResultsStore(tmp_path / "runs")
    members = _roster().members
    assert archive.records(store, _roster()) == tuple(
        Replication.missing(member, scale="difference", reason="run_not_added")
        for member in members
    )

    refused_sets = (
        (
            _roster((_member("east", setting="east coast"), *members[1:])),
            "replication_set_mismatch",
        ),
        (_roster((_member("central"), *members)), "replication_set_mismatch"),
        (_roster(target_settings="every checkout account"), "replication_set_mismatch"),
        (_roster((_member("nowhere"), *members)), "missing_entry"),
        (
            _roster(tuple(_member(m.experiment_id, metric="latency") for m in members)),
            "missing_entry",
        ),
    )
    for roster, code in refused_sets:
        with pytest.raises(CodedError) as excinfo:
            archive.records(store, roster)
        assert _code(excinfo) == f"portfolio.archive.{code}"

    refused_requests = (
        lambda: archive.replication_set("checkout-v3", metric="revenue", **JUDGMENTS),
        lambda: _replication_set(archive, experiments=("east", "nowhere")),
        lambda: _replication_set(archive, experiments=("east", "central")),
        lambda: _replication_set(archive, metric="latency"),
    )
    for request in refused_requests:
        with pytest.raises(CodedError) as excinfo:
            request()
        assert (_code(excinfo), excinfo.value.context["model"]) == (
            "portfolio.archive.missing_entry",
            "ExperimentArchive.replication_set",
        )


def test_replication_set_passes_setting_effect_judgments_through(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    judgments = {
        "setting_effects": "approximately_normal",
        "setting_effects_rationale": "similar markets with no distinct groups of effects",
        "new_setting_independent_draw": True,
    }
    assert _replication_set(archive, **judgments) == _roster(**judgments)


def test_declared_methods_survive_save_and_reach_members(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive, metrics={"revenue": REVENUE, "orders": ORDERS})
    for eid in MARKETS:
        _register(archive, eid, methods={"revenue": CUPED})
    archive.save()
    reopened = ExperimentArchive.open(path)
    revenue = _replication_set(reopened).members
    orders = _replication_set(reopened, metric="orders").members
    assert [member.method for member in revenue] == [DECLARED_CUPED] * len(MARKETS)
    assert [member.method for member in orders] == [None] * len(MARKETS)


def test_register_refuses_unknown_metric_or_uncombinable_method_without_change(tmp_path):
    archive, path, before = _saved_with_south(tmp_path)
    attempts = (
        ({"unknown": CUPED}, "portfolio.archive.missing_entry"),
        ({"revenue": MULTICOVARIATE}, "synthesis.unsupported_evidence"),
    )
    for methods, code in attempts:
        for eid, correcting in (("east", False), ("south", True)):
            with pytest.raises(CodedError) as excinfo:
                _register(archive, eid, methods=methods, replace=correcting)
            assert _code(excinfo) == code
    archive.save()
    assert path.read_bytes() == before


def test_declared_method_is_fixed_once_a_run_was_seen(tmp_path):
    path = tmp_path / "archive.json"
    data = json.loads(FIXTURE.read_text())
    data["experiments"]["east"]["methods"] = {"revenue": CUPED_FILE}
    path.write_text(_canonical(data))
    archive = ExperimentArchive.open(path)
    # Fixed while the run is recorded, ahead of the refusal to change a registration with a run.
    for changes in ({}, {"setting": "east coast"}):
        with pytest.raises(InvalidRequestError) as excinfo:
            _reregister_fixture_east(archive, methods={}, **changes)
        assert _code(excinfo) == "portfolio.archive.method_fixed"
    archive.remove_run("east", at=BASE, note="rerun with a corrected covariate")
    other_covariate = increment.Method.cuped(covariates="pre_orders")
    with pytest.raises(InvalidRequestError) as excinfo:
        _reregister_fixture_east(archive, methods={"revenue": other_covariate})
    assert _code(excinfo) == "portfolio.archive.method_fixed"

    _reregister_fixture_east(archive, setting="east coast")
    _reregister_fixture_east(
        archive,
        setting="east coast",
        methods={"revenue": increment.Method.cuped(covariates="pre_revenue")},
    )
    archive.save()
    east = json.loads(path.read_text())["experiments"]["east"]
    assert (east["setting"], east["methods"]) == ("east coast", {"revenue": CUPED_FILE})


def test_dropping_a_declared_metric_refuses_until_cleared(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics={"revenue": REVENUE, "orders": ORDERS})
    _register(archive, "east", methods={"revenue": CUPED})
    _register(archive, "north")
    with pytest.raises(InvalidRequestError) as excinfo:
        _add_program(archive, metrics={"orders": ORDERS}, replace=True)
    assert (_code(excinfo), excinfo.value.context["kind"]) == (
        "portfolio.archive.duplicate_entry",
        "program",
    )
    _register(archive, "east", methods={}, replace=True)
    _add_program(archive, metrics={"orders": ORDERS}, replace=True)
    assert _replication_set(archive, metric="orders").members[0].metric_definition == (
        ORDERS.definition
    )


def test_set_built_before_a_method_change_mismatches(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    built = _replication_set(archive)
    _register(archive, "east", methods={"revenue": CUPED}, replace=True)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.records(ParquetResultsStore(tmp_path / "runs"), built)
    assert _code(excinfo) == "portfolio.archive.replication_set_mismatch"


def test_repeated_id_refuses_as_a_repeat_before_its_methods_are_read(tmp_path):
    archive, path, before = _saved_with_south(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "south", methods={"unknown": CUPED})
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    frame = pd.DataFrame([_registry_row("south", methods={"unknown": CUPED})])
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(frame)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    archive.save()
    assert path.read_bytes() == before


def test_moving_to_a_program_without_a_declared_metric_refuses_until_cleared(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics={"revenue": REVENUE, "orders": ORDERS})
    _add_program(archive, "checkout-v2", metrics={"orders": ORDERS})
    _register(archive, "east", methods={"revenue": CUPED})
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "east", program="checkout-v2", replace=True)
    context = excinfo.value.context
    assert (_code(excinfo), context["kind"], context["name"]) == (
        "portfolio.archive.missing_entry",
        "metric",
        "revenue",
    )
    assert set(context) == {"model", "kind", "name", "action"}
    _register(archive, "east", program="checkout-v2", methods={}, replace=True)
    members = archive.replication_set("checkout-v2", metric="orders", **(JUDGMENTS | NOTES)).members
    assert [(member.experiment_id, member.method) for member in members] == [("east", None)]


def test_dropping_a_metric_declared_by_an_experiment_with_a_removed_run_refuses(tmp_path):
    path = tmp_path / "archive.json"
    data = json.loads(FIXTURE.read_text())
    data["experiments"]["east"]["methods"] = {"revenue": CUPED_FILE}
    path.write_text(_canonical(data))
    archive = ExperimentArchive.open(path)
    _add_program(archive, metrics={"revenue": REVENUE, "orders": ORDERS}, replace=True)
    archive.remove_run("east", at=BASE, note="rerun with a corrected covariate")
    with pytest.raises(InvalidRequestError) as excinfo:
        _add_program(archive, metrics={"orders": ORDERS}, replace=True)
    context = excinfo.value.context
    assert (_code(excinfo), context["kind"], context["name"]) == (
        "portfolio.archive.duplicate_entry",
        "program",
        "checkout-v1",
    )
    assert set(context) == {"kind", "name", "action"}
    # Clearing the declaration, the route without a run, is not open to it.
    with pytest.raises(InvalidRequestError) as excinfo:
        _reregister_fixture_east(archive, methods={})
    assert _code(excinfo) == "portfolio.archive.method_fixed"


@pytest.mark.integration
def test_records_refuse_a_run_that_differs_from_the_recorded_manifest(saved):
    archive = _with_runs(saved)
    archive.save()
    path = saved.root / "archive.json"
    data = json.loads(path.read_text())
    data["experiments"]["east"]["run"]["manifest_hash"] = saved.runs["north"].manifest_hash
    path.write_text(_canonical(data))
    rewritten = ExperimentArchive.open(path)
    with pytest.raises(CodedError) as excinfo:
        rewritten.records(saved.store, _replication_set(rewritten))
    assert _code(excinfo) == "portfolio.corpus.run_mismatch"

    shutil.rmtree(saved.root / "runs")
    with pytest.raises(CodedError) as excinfo:
        archive.records(saved.store, _replication_set(archive))
    assert _code(excinfo) == "store.run.not_found"


@pytest.mark.integration
def test_synthesis_needs_no_paired_summaries(saved):
    archive = _with_runs(saved)
    shutil.rmtree(saved.root / "paired")
    replications = _replication_set(archive)
    assert archive.records(saved.store, replications) == _expected(saved, replications)


@pytest.mark.integration
def test_overridden_arms_reach_member_and_registration(saved):
    """West's run is saved without paired evidence, the format released versions write."""
    archive = _with_runs(saved, MARKETS[:3])
    _register(archive, "west", control="legacy", treatment="fast", replace=True)
    archive.add_run(saved.store, saved.runs["west-arms"])
    replications = _replication_set(archive)
    west = _member("west", control="legacy", treatment="fast")
    assert replications.members[-1] == west
    records = archive.records(saved.store, replications)
    assert records[-1] == _captured(west, saved.runs["west-arms"])


COMBINE_NOTES: dict[str, Any] = {
    "experiments": MARKETS[:3],
    "inclusion_rule": "markets with runs",
    "independence_basis": "disjoint assigned accounts and controls",
    "model_rationale": "the size of the checkout effect can vary across markets",
}
SETTING_EFFECTS: dict[str, Any] = {
    "setting_effects": "approximately_normal",
    "setting_effects_rationale": "similar markets with no distinct groups of effects",
    "new_setting_independent_draw": True,
}


@pytest.mark.integration
@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(
            {"model": "exchangeable", **COMBINE_NOTES, **SETTING_EFFECTS}, id="exchangeable"
        ),
        pytest.param({"model": "common", **COMBINE_NOTES}, id="common"),
    ],
)
def test_combine_equals_the_three_call_route(saved, arguments):
    archive = _with_runs(saved)
    judgments = {"scale": "difference", "selection": "outcome_independent"} | arguments
    combined = archive.combine("checkout-v1", store=saved.store, **judgments)
    replications = archive.replication_set("checkout-v1", metric="revenue", **judgments)
    expected = synthesize(replications, archive.records(saved.store, replications))
    assert combined.to_json() == expected.to_json()


@pytest.mark.integration
def test_metric_defaults_to_the_programs_only_metric(saved):
    archive = _with_runs(saved)
    store = saved.store
    by_default = archive.combine("checkout-v1", store=store, **JUDGMENTS)
    named = archive.combine("checkout-v1", store=store, metric="revenue", **JUDGMENTS)
    assert by_default.to_json() == named.to_json()
    assert archive.replication_set("checkout-v1", **JUDGMENTS) == archive.replication_set(
        "checkout-v1", metric="revenue", **JUDGMENTS
    )

    _add_program(archive, metrics={"revenue": REVENUE, "latency": LATENCY}, replace=True)
    requests = (
        ("ExperimentArchive.combine", partial(archive.combine, store=store)),
        ("ExperimentArchive.replication_set", archive.replication_set),
    )
    for method, request in requests:
        with pytest.raises(CodedError) as excinfo:
            request("checkout-v1", **JUDGMENTS)
        assert (_code(excinfo), dict(excinfo.value.context)) == (
            "model.field.missing",
            {"model": method, "field": "metric"},
        )
        with pytest.raises(CodedError) as excinfo:
            request("nope", **JUDGMENTS)
        assert _code(excinfo) == "portfolio.archive.missing_entry"


@pytest.mark.integration
def test_combine_with_a_run_missing_from_the_store_refuses(saved):
    archive = _with_runs(saved)
    shutil.rmtree(saved.root / "runs")
    with pytest.raises(CodedError) as excinfo:
        archive.combine("checkout-v1", store=saved.store, **JUDGMENTS)
    assert _code(excinfo) == "store.run.not_found"


@pytest.mark.integration
def test_combine_refusal_names_combine(saved):
    archive = _archive(saved)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.combine("checkout-v1", store=saved.store, experiments=MARKETS[1:], **JUDGMENTS)
    assert (_code(excinfo), dict(excinfo.value.context)) == (
        "model.field.missing",
        {"model": "ExperimentArchive.combine", "field": "inclusion_rule"},
    )


def _shared_independence_group(saved):
    archive = _archive(saved)
    _register(archive, "north", independence_group="east", replace=True)
    for eid in MARKETS:
        archive.add_run(saved.store, saved.runs[eid], paired=saved.paired[eid])
    return archive


def _program_declares(change):
    def build(saved):
        archive = _with_runs(saved)
        archive.save()
        path = saved.root / "archive.json"
        data = json.loads(path.read_text())
        change(data["programs"]["checkout-v1"])
        path.write_text(_canonical(data))
        return ExperimentArchive.open(path)

    return build


def _excluded_after_its_run_was_removed(saved):
    archive = _with_runs(saved, MARKETS[1:])
    _pin(archive, saved, "east", BASE + DAY)
    archive.remove_run("east", at=BASE + 2 * DAY, note="window misconfigured")
    archive.exclude("east", reason="window misconfigured; not rerun", at=BASE + 3 * DAY)
    return archive


@pytest.mark.integration
@pytest.mark.parametrize(
    ("build", "selection", "code"),
    [
        pytest.param(_with_runs, "outcome_selected", "synthesis.outcome_selected", id="selection"),
        pytest.param(
            _shared_independence_group,
            "outcome_independent",
            "synthesis.dependent",
            id="shared_independence_group",
        ),
        pytest.param(
            _program_declares(lambda program: program.update(independent_units=False)),
            "outcome_independent",
            "synthesis.unsupported_evidence",
            id="dependent_units",
        ),
        pytest.param(
            _program_declares(
                lambda program: program["metrics"]["revenue"].update(untransformed=False)
            ),
            "outcome_independent",
            "synthesis.unsupported_evidence",
            id="transformed_metric",
        ),
        pytest.param(
            _excluded_after_its_run_was_removed,
            "outcome_independent",
            "portfolio.archive.outcome_dependent_exclusion",
            id="seen_exclusion",
        ),
    ],
)
def test_set_hazards_refuse_before_reading_any_run(saved, build, selection, code):
    archive = build(saved)
    shutil.rmtree(saved.root / "runs")
    untyped: Any = selection
    with pytest.raises(CodedError) as excinfo:
        archive.combine(
            "checkout-v1",
            store=saved.store,
            model="exchangeable",
            scale="difference",
            selection=untyped,
        )
    assert _code(excinfo) == code
    if code == "portfolio.archive.outcome_dependent_exclusion":
        assert excinfo.value.context["experiments"] == ("east",)
    if selection == "outcome_independent":
        # A track record takes no selection claim and refuses the same hazards of the set.
        with pytest.raises(CodedError) as excinfo:
            archive.track_record("checkout-v1", store=saved.store)
        assert _code(excinfo) == code


@pytest.mark.integration
def test_combining_a_program_without_experiments_is_too_few(saved):
    archive = _archive(saved)
    _add_program(archive, "empty-v1")
    result = archive.combine(
        "empty-v1",
        store=saved.store,
        model="exchangeable",
        scale="difference",
        selection="outcome_independent",
    )
    assert result.records == ()
    assert result.mean.point is None
    mean_reason, prediction_reason = result.mean.interval_reason, result.prediction.interval_reason
    assert mean_reason is not None and prediction_reason is not None
    assert mean_reason.code == prediction_reason.code == "synthesis.too_few"


def _read(archive, saved, **changes):
    arguments = {"method": "ExperimentArchive.combine", "store": saved.store} | JUDGMENTS
    return archive._read_set("checkout-v1", **(arguments | changes))


@pytest.mark.integration
def test_a_kept_refusal_replaces_only_its_experiments_record(saved):
    with pytest.raises(CodedError) as excinfo:
        _read(_shared_independence_group(saved), saved, keep_refusals=True)
    assert _code(excinfo) == "synthesis.dependent"

    archive = _with_runs(saved)
    archive.save()
    path = saved.root / "archive.json"
    data = json.loads(path.read_text())
    data["experiments"]["east"]["run"]["manifest_hash"] = saved.runs["north"].manifest_hash
    path.write_text(_canonical(data))
    rewritten = ExperimentArchive.open(path)

    read = _read(rewritten, saved, keep_refusals=True)
    east, *others = read.records
    assert isinstance(east, CodedError) and east.code == "portfolio.corpus.run_mismatch"
    assert tuple(others) == _expected(saved, read.roster)[1:]
    assert sorted(read.handles) == ["north", "south", "west"]
    with pytest.raises(CodedError) as excinfo:
        _read(rewritten, saved, keep_refusals=False)
    assert _code(excinfo) == "portfolio.corpus.run_mismatch"


@pytest.mark.integration
def test_a_set_read_at_a_time_ignores_runs_pinned_after_it(saved):
    archive = _with_runs(saved, MARKETS[:3], pinned_at=BASE)
    _pin(archive, saved, "west", BASE + 2 * DAY)
    then = _read(archive, saved, keep_refusals=False, at=BASE + DAY)
    now = _read(archive, saved, keep_refusals=False)
    assert then.roster == now.roster
    assert then.records[:3] == now.records[:3]
    west_then, west_now = then.records[3], now.records[3]
    assert isinstance(west_then, Replication) and isinstance(west_now, Replication)
    assert (west_then.status, west_now.status) == ("missing", "available")
    assert sorted(then.handles) == ["east", "north", "south"]

    with pytest.raises(CodedError) as excinfo:
        _read(archive, saved, keep_refusals=False, at=(BASE + DAY).replace(tzinfo=None))
    assert _code(excinfo) == "portfolio.event.invalid_chronology"


def _trial_registration(eid, manifest, control="current", treatment="new"):
    """The reuse guide's registration, as its hand-written replay builds it."""
    return TrialRegistration(
        experiment_id=eid,
        expected_manifest=manifest,
        definition_version="checkout-v1",
        intervention_class="checkout",
        population="eligible checkout accounts",
        observation_window="first seven days after assignment",
        independence_group=eid,
        control=control,
        treatment=treatment,
    )


def _trial(eid, saved_run, joint=None, **arms):
    registration = _trial_registration(eid, saved_run.manifest_hash, **arms)
    return TrialEvidence.capture(registration, saved_run, joint=joint)


def _unavailable(eid):
    return TrialEvidence(
        registration=_trial_registration(eid, None), unavailable_reason="run_not_added"
    )


def _corpus(archive, store, **changes):
    return archive.corpus(store, "checkout-v1", selection="outcome_independent", **changes)


@pytest.mark.integration
def test_archive_corpus_equals_the_hand_built_corpus(saved):
    corpus = _corpus(_with_runs(saved), saved.store)
    hand_built = EvidenceCorpus(
        trials=tuple(_trial(eid, saved.runs[eid], saved.paired[eid]) for eid in MARKETS),
        selection="outcome_independent",
    )
    assert corpus == hand_built
    relationship = estimate_trial_relationship(corpus, metrics=METRICS)
    assert relationship.experiment_ids == MARKETS
    np.testing.assert_allclose(
        relationship.observed_covariance, np.cov(EFFECTS, rowvar=False), atol=1e-9, rtol=0
    )


@pytest.mark.integration
def test_corpus_marks_an_experiment_without_a_run_unavailable(saved):
    archive = _with_runs(saved, MARKETS[:3])
    three = tuple(_trial(eid, saved.runs[eid], saved.paired[eid]) for eid in MARKETS[:3])
    assert _corpus(archive, saved.store).trials == (*three, _unavailable("west"))


@pytest.mark.integration
def test_exclude_and_add_run_refusals_leave_the_archive_unchanged(saved):
    path = saved.root / "archive.json"
    archive = _archive(saved)
    archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"], pinned_at=BASE)
    archive.exclude("west", reason="canceled before launch", at=BASE)
    archive.save()
    written = path.read_bytes()
    attempts = (
        ("central", BASE, "never registered", "portfolio.archive.missing_entry"),
        ("east", BASE, "its result looked wrong", "portfolio.archive.duplicate_entry"),
        ("west", BASE, "excluded twice", "portfolio.archive.duplicate_entry"),
        ("north", datetime(2026, 2, 1), "naive time", "model.field.type"),
        ("north", BASE, "", "model.field.length"),
        ("north", REGISTERED - DAY, "before registration", "portfolio.event.invalid_chronology"),
    )
    for eid, at, reason, code in attempts:
        with pytest.raises(InvalidRequestError) as excinfo:
            archive.exclude(eid, reason=reason, at=at)
        assert _code(excinfo) == code
    assert excinfo.value.context["event"] == "exclusion"
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.add_run(saved.store, saved.runs["west"], paired=saved.paired["west"])
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    assert not _summary_path(saved, saved.runs["west"]).exists()
    archive.save()
    assert path.read_bytes() == written

    archive.remove_run("east", at=BASE + DAY, note="window misconfigured")
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.exclude("east", reason="not rerun", at=BASE + DAY - SECOND)
    assert (_code(excinfo), excinfo.value.context["event"]) == (
        "portfolio.event.invalid_chronology",
        "exclusion",
    )


@pytest.mark.integration
def test_excluding_a_seen_result_refuses_an_outcome_independent_set_or_corpus(saved):
    archive = _with_runs(saved, pinned_at=BASE)
    before = _replication_set(archive, experiments=MARKETS[1:], inclusion_rule="launched")
    archive.remove_run("east", at=BASE + DAY, note="window misconfigured")
    archive.exclude("east", reason="window misconfigured; not rerun", at=BASE + DAY)
    _add_program(archive, name="checkout-v2")
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "east", program="checkout-v2", replace=True)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    selected = archive.corpus(saved.store, "checkout-v1", selection="outcome_selected")
    assert selected.trials == tuple(
        _trial(eid, saved.runs[eid], saved.paired[eid]) for eid in MARKETS[1:]
    )
    rule = _replication_set(archive, inclusion_rule=None, selection="outcome_selected")
    removed_run = saved.runs["east"].run_id
    assert rule.inclusion_rule is not None
    assert f"after its run {removed_run} was removed" in rule.inclusion_rule

    # The claim refuses before any run is read.
    shutil.rmtree(saved.root / "runs")
    for claim in (
        lambda: _replication_set(archive, inclusion_rule=None),
        lambda: _replication_set(archive, experiments=MARKETS[1:3], inclusion_rule="launched"),
        lambda: _corpus(archive, saved.store),
        lambda: archive.records(saved.store, before),
    ):
        with pytest.raises(InvalidRequestError) as excinfo:
            claim()
        assert (_code(excinfo), excinfo.value.context["experiments"]) == (
            "portfolio.archive.outcome_dependent_exclusion",
            ("east",),
        )


@pytest.mark.integration
def test_excluding_a_never_run_experiment_lets_synthesis_and_relationships_run(saved):
    archive = _with_runs(saved, MARKETS[:3])
    stale = _replication_set(archive)
    with pytest.raises(CodedError) as excinfo:
        estimate_trial_relationship(_corpus(archive, saved.store), metrics=METRICS)
    assert _code(excinfo) == "portfolio.relationship.trial_ineligible"

    archive.exclude("west", reason="canceled before launch", at=BASE)
    replications = _replication_set(archive, inclusion_rule=None)
    records = archive.records(saved.store, replications)
    assert records == _expected(saved, _roster(_roster().members[:3]))
    pooled = synthesize(replications, records)
    assert pooled.mean.point == pytest.approx((0.6 - 0.4 + 0.5) / 3, abs=1e-10)
    corpus = _corpus(archive, saved.store)
    assert corpus.trials == tuple(
        _trial(eid, saved.runs[eid], saved.paired[eid]) for eid in MARKETS[:3]
    )
    assert estimate_trial_relationship(corpus, metrics=METRICS).experiment_ids == MARKETS[:3]
    with pytest.raises(CodedError) as excinfo:
        archive.records(saved.store, stale)
    assert _code(excinfo) == "portfolio.archive.replication_set_mismatch"


@pytest.mark.integration
def test_corpus_refuses_a_missing_unreadable_or_foreign_paired_summary(saved):
    archive = _with_runs(saved)
    summary = _summary_path(saved, saved.runs["east"])
    north = _summary_path(saved, saved.runs["north"])
    damages = (
        (summary.unlink, "portfolio.archive.missing_entry"),
        (lambda: summary.write_text("{not json"), "portfolio.joint.replay_mismatch"),
        (lambda: shutil.copyfile(north, summary), "portfolio.joint.replay_mismatch"),
    )
    for damage, code in damages:
        damage()
        with pytest.raises(CodedError) as excinfo:
            _corpus(archive, saved.store)
        assert _code(excinfo) == code


@pytest.mark.integration
def test_corpus_replays_after_a_run_is_replaced(saved):
    archive = _with_runs(saved, pinned_at=BASE)
    east, rerun = saved.runs["east"], saved.runs["east-paired-rerun"]
    assert rerun.manifest_hash != east.manifest_hash
    archive.remove_run("east", at=BASE + DAY, note="window misconfigured")
    archive.add_run(saved.store, rerun, paired=saved.paired["east-paired-rerun"])
    _summary_path(saved, east).unlink()
    east_trial = _corpus(archive, saved.store).trials[0]
    assert east_trial == _trial("east", rerun, saved.paired["east-paired-rerun"])


@pytest.mark.integration
def test_corpus_succeeds_on_the_archive_left_by_a_refused_save(saved):
    path = saved.root / "archive.json"
    _archive(saved).save()
    first, second = ExperimentArchive.open(path), ExperimentArchive.open(path)
    for archive in (first, second):
        archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"])
    second.add_run(saved.store, saved.runs["north"], paired=saved.paired["north"])
    first.save()
    with pytest.raises(CodedError) as excinfo:
        second.save()
    assert _code(excinfo) == "portfolio.archive.changed_on_disk"

    trials = _corpus(ExperimentArchive.open(path), saved.store).trials
    east = _trial("east", saved.runs["east"], saved.paired["east"])
    assert trials == (east, *(_unavailable(eid) for eid in MARKETS[1:]))


@pytest.mark.integration
def test_corpus_carries_overridden_arms(saved):
    archive = _archive(saved)
    _register(archive, "west", control="legacy", treatment="fast", replace=True)
    archive.add_run(saved.store, saved.runs["west-arms"])
    west = _corpus(archive, saved.store).trials[-1]
    assert west == _trial("west", saved.runs["west-arms"], control="legacy", treatment="fast")


@pytest.mark.integration
def test_corpus_refuses_a_run_that_differs_from_the_recorded_manifest(saved):
    archive = _with_runs(saved)
    archive.save()
    path = saved.root / "archive.json"
    data = json.loads(path.read_text())
    data["experiments"]["east"]["run"]["manifest_hash"] = saved.runs["north"].manifest_hash
    path.write_text(_canonical(data))
    with pytest.raises(CodedError) as excinfo:
        _corpus(ExperimentArchive.open(path), saved.store)
    assert _code(excinfo) == "portfolio.corpus.run_mismatch"

    shutil.rmtree(saved.root / "runs")
    with pytest.raises(CodedError) as excinfo:
        _corpus(archive, saved.store)
    assert _code(excinfo) == "store.run.not_found"


@pytest.mark.integration
def test_program_change_over_a_recorded_run_refuses_before_checking_arms(saved):
    """The recovery order the guide gives: remove the run first, then fix the arms."""
    archive = ExperimentArchive.create(saved.root / "single.json")
    _add_program(archive, treatment="fast")
    _register(archive, "west", control="legacy")
    archive.add_run(saved.store, saved.runs["west-arms"])
    with pytest.raises(InvalidRequestError) as excinfo:
        _add_program(archive, treatment="legacy", replace=True)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"


@pytest.mark.integration
def test_unusable_selection_refuses_before_reading_runs(saved):
    archive = _with_runs(saved)
    shutil.rmtree(saved.root / "runs")
    for experiments, code in (
        ("east", "model.field.type"),
        (["east", "north", "east"], "portfolio.archive.duplicate_entry"),
    ):
        with pytest.raises(CodedError) as excinfo:
            _replication_set(archive, experiments=experiments)
        assert _code(excinfo) == code

    unsupported: Any = "unknown"
    with pytest.raises(CodedError) as excinfo:
        archive.corpus(saved.store, "checkout-v1", selection=unsupported)
    assert _code(excinfo) == "model.field.literal"


@pytest.mark.integration
def test_corpus_reads_a_run_saved_without_paired_evidence(saved):
    """The format released versions write; its experiment has no paired summary to look up."""
    archive = _archive(saved)
    rerun = saved.runs["east-rerun"]
    archive.add_run(saved.store, rerun)
    assert not (saved.root / "paired").exists()
    east = _corpus(archive, saved.store).trials[0]
    assert east == _trial("east", rerun)
    assert east.covariance is None


ENCOURAGEMENT = Encouragement(
    control_group="current",
    uptake=UptakeSpec(fact="clicked"),
    exclusion_restriction=ExclusionRestriction(justification="assignment moves revenue by uptake"),
)


def _built(experiment_id=None, arms=("current", "new"), *, shape="summary", **builder: Any):
    """A dataframe experiment over two arms, declaring both in a Randomized allocation by default."""
    control, treatment = arms
    units = pl.DataFrame(
        {
            "unit": [f"u{i}" for i in range(8)],
            "arm": [control] * 4 + [treatment] * 4,
            "revenue": [10.0, 11.0, 12.0, 13.0, 11.0, 12.0, 13.0, 14.0],
            "clicked": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            "day": ["2026-01-01"] * 8,
        }
    )
    if not builder:
        allocation = {control: 1, treatment: 1}
        builder["design"] = Randomized(control_group=control, allocation=allocation)
    if experiment_id is not None:
        builder["experiment_id"] = experiment_id
    if shape == "panel":
        builder["date"] = "day"
    return from_frame(
        units, shape=shape, unit="unit", group="arm", metrics={"revenue": "mean"}, **builder
    )


def _experiment(experiment_id=None, arms=("current", "new"), **builder):
    experiment, reader = _built(experiment_id, arms, **builder)
    reader.close()
    return experiment


def _moment_rows(directory, experiment_id=None, arms=("current", "new"), **builder):
    experiment, reader = _built(experiment_id, arms, **builder)
    path = directory / f"{experiment.experiment_id}.parquet"
    with reader:
        export_moments(experiment, reader, path)
    return pq.read_table(path).to_pylist()


def _switchback_experiment(experiment_id=None):
    from tests.test_readouts_switchback import _assignment, _frame

    frame = _frame().replace({"group": {"control": "off", "treatment": "on"}})
    named = {} if experiment_id is None else {"experiment_id": experiment_id}
    experiment, reader = from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=Randomized(control_group="off", allocation={"off": 0.5, "on": 0.5}),
        assignment=_assignment(),
        **named,
    )
    reader.close()
    return experiment


@backend_fixture(scope="module")
def published_artifact():
    from tests.test_unit_day_artifact_facade import _published

    con, native, context, store, ref = _published()
    yield store, ref, context
    native[1].close()
    con.disconnect()


def _definitions_experiment(request):
    experiment, reader = from_definitions(
        request.getfixturevalue("example_definitions"),
        request.getfixturevalue("con"),
        experiment_name="new_onboarding_v2",
    )
    reader.close()
    return experiment


def _artifact_experiment(request):
    store, ref, context = request.getfixturevalue("published_artifact")
    experiment, reader = from_unit_day_artifact(store, ref, expected_context=context)
    reader.close()
    return experiment


def _set_members(archive):
    replications = _replication_set(archive, inclusion_rule=None)
    return {member.experiment_id: member for member in replications.members}


def test_register_reads_arms_from_experiments_not_built_by_a_builder(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    built = _experiment("east")
    payload = json.loads(built.to_json())
    payload["experiment_id"] = "saved-earlier"
    payload["design"]["retired_option"] = True  # a field Randomized forbids
    _register_experiment(archive, Experiment.from_json(json.dumps(payload)))
    declared = {
        "hand-built": {"control_group": "current"},
        "encouragement": ENCOURAGEMENT.model_dump(mode="json"),
        "observational": Observational(
            control_group="current", adjustment=AdjustmentSet(covariates=("x",))
        ).model_dump(mode="json"),
        "no-design": {},
    }
    for eid, design in declared.items():
        _register_experiment(archive, replace(built, experiment_id=eid, design=design))
    arms = {
        eid: (member.control, member.treatment) for eid, member in _set_members(archive).items()
    }
    assert arms == dict.fromkeys(("saved-earlier", *declared), ("current", "new"))
    archive.save()
    before = path.read_bytes()

    bandit = replace(
        built, experiment_id="bandit", design={"mechanism": "bandit", "control_group": "current"}
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(archive, bandit)
    assert _code(excinfo) == "design.mechanism_unsupported"
    archive.save()
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "design",
    [
        {"control_group": 7},
        {"control_group": ""},
        {"control_group": "current", "allocation": ["current", "new"]},
        {"control_group": "current", "allocation": {1: 0.5, "new": 0.5}},
        {"kind": "switchback", "identification": "current"},
        ("current", "new"),
        None,
    ],
    ids=[
        "integer-control",
        "empty-control",
        "list-allocation",
        "integer-arm",
        "text-identification",
        "tuple-design",
        "no-design",
    ],
)
def test_register_refuses_an_experiment_whose_arms_are_unreadable(tmp_path, design):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    archive.save()
    before = path.read_bytes()
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(archive, replace(_experiment("east"), design=design))
    context = excinfo.value.context
    assert (_code(excinfo), context["field"], context["value"]) == (
        "model.field.type",
        "experiment",
        "east",
    )
    archive.save()
    assert path.read_bytes() == before


def test_register_checks_the_program_before_reading_arms(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    archive.save()
    before = path.read_bytes()
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(archive, _experiment("east"), program="nope")
    assert _code(excinfo) == "portfolio.archive.missing_entry"
    archive.save()
    assert path.read_bytes() == before


def _member_by_experiment_and_by_id(tmp_path, experiment):
    by_experiment = ExperimentArchive.create(tmp_path / "by-experiment.json")
    by_id = ExperimentArchive.create(tmp_path / "by-id.json")
    for archive in (by_experiment, by_id):
        _add_program(archive)
    _register_experiment(by_experiment, experiment)
    _register(by_id, experiment.experiment_id)
    return _set_members(by_experiment), _set_members(by_id)


def test_two_arm_experiment_gives_the_same_member_as_its_id(tmp_path):
    from_experiment, from_id = _member_by_experiment_and_by_id(tmp_path, _experiment("east"))
    assert from_experiment == from_id


def test_experiment_with_only_a_control_takes_the_program_treatment(tmp_path):
    experiment = _experiment("east", control="current")
    from_experiment, from_id = _member_by_experiment_and_by_id(tmp_path, experiment)
    assert from_experiment == from_id
    assert from_experiment["east"].treatment == "new"


def test_experiment_with_its_own_control_overrides_the_program(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    _register_experiment(archive, _experiment("east", ("legacy", "new")))
    east = _set_members(archive)["east"]
    assert (east.control, east.treatment) == ("legacy", "new")


def test_experiment_arms_survive_a_program_correction(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    _register_experiment(archive, _experiment("east"))
    _register(archive, "west")
    _add_program(archive, control="legacy", replace=True)
    members = _set_members(archive)
    assert (members["east"].control, members["east"].treatment) == ("current", "new")
    assert members["west"].control == "legacy"


def _allocated(*arms):
    return {
        "mechanism": "randomized",
        "control_group": "current",
        "allocation": dict.fromkeys(arms, 1),
    }


@pytest.mark.parametrize(
    ("design", "arguments", "code"),
    [
        pytest.param(
            _allocated("current", "new", "other"), {}, None, id="program-treatment-of-several"
        ),
        pytest.param(
            _allocated("current", "a", "b"), {"treatment": "b"}, None, id="chosen-of-several"
        ),
        pytest.param(
            _allocated("current", "a", "b"), {}, "model.field.missing", id="several-unchosen"
        ),
        pytest.param(
            _allocated("current", "new"),
            {"treatment": "zzz"},
            "synthesis.target_mismatch",
            id="treatment-not-allocated",
        ),
        pytest.param(
            _allocated("current", "new"),
            {"control": "legacy"},
            "synthesis.target_mismatch",
            id="control-contradicts-the-experiment",
        ),
        pytest.param(
            {"control_group": "current", "allocation": {"current": 1.0}},
            {},
            "synthesis.target_mismatch",
            id="no-treatment-arm",
        ),
        pytest.param(
            {"mechanism": "randomized", "control_group": "new"},
            {},
            "synthesis.target_mismatch",
            id="control-is-the-program-treatment",
        ),
    ],
)
def test_register_resolves_or_refuses_the_treatment_arm(tmp_path, design, arguments, code):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    archive.save()
    before = path.read_bytes()
    experiment = replace(_experiment("east"), design=design)
    if code is None:
        _register_experiment(archive, experiment, **arguments)
        assert _set_members(archive)["east"].treatment == arguments.get("treatment", "new")
        return
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(archive, experiment, **arguments)
    assert _code(excinfo) == code
    if code == "model.field.missing":
        assert excinfo.value.context["field"] == "treatment"
    archive.save()
    assert path.read_bytes() == before


@pytest.mark.integration
def test_register_refuses_a_builder_default_id_only_on_an_experiment(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    archive.save()
    before = path.read_bytes()
    store = ParquetResultsStore(tmp_path / "runs")
    frame_experiment, reader = _built()
    with reader:
        saved_run = run(frame_experiment, reader, results_store=store).run
    rows = _moment_rows(tmp_path)
    moments_experiment, moments_reader = from_moments(
        rows, metrics={"revenue": "mean"}, control="current"
    )
    moments_reader.close()
    for experiment, default in ((frame_experiment, "frame"), (moments_experiment, "moments")):
        with pytest.raises(InvalidRequestError) as excinfo:
            _register_experiment(archive, experiment)
        assert (_code(excinfo), excinfo.value.context["experiment_id"]) == (
            "portfolio.archive.placeholder_experiment_id",
            default,
        )
    archive.save()
    assert path.read_bytes() == before

    _register(archive, "frame")
    archive.add_run(store, saved_run)
    archive.save()
    assert json.loads(path.read_text())["experiments"]["frame"]["run"]["run_id"] == saved_run.run_id


def _summary_default(request):
    return _experiment(), None


def _panel_default(request):
    return _experiment(shape="panel"), None


def _switchback_default(request):
    return _switchback_experiment(), None


def _moments_default(request):
    rows = _moment_rows(request.getfixturevalue("tmp_path"))
    experiment, reader = from_moments(rows, metrics={"revenue": "mean"}, control="current")
    reader.close()
    return experiment, None


def _moments_rows_without_an_id(request):
    rows = _moment_rows(
        request.getfixturevalue("tmp_path"), "east", design=ENCOURAGEMENT, uptake="clicked"
    )
    # Without the ID column the rows cannot carry a compliance summary tied to one.
    stripped = [
        {
            key: value
            for key, value in row.items()
            if key not in ("experiment_id", "compliance_summary")
        }
        for row in rows
    ]
    experiment, reader = from_moments(stripped, metrics={"revenue": "mean"}, design=ENCOURAGEMENT)
    reader.close()
    return experiment, None


def _moments_rows_with_an_id(request):
    rows = _moment_rows(
        request.getfixturevalue("tmp_path"), "east", design=ENCOURAGEMENT, uptake="clicked"
    )
    experiment, reader = from_moments(rows, metrics={"revenue": "mean"}, design=ENCOURAGEMENT)
    reader.close()
    return experiment, "east"


def _definitions_default(request):
    return _definitions_experiment(request), "new_onboarding_v2"


def _artifact_default(request):
    return _artifact_experiment(request), "new_onboarding_v2"


DEFAULT_ID_CASES = [
    pytest.param("from_frame", _summary_default, id="frame-summary"),
    pytest.param("from_frame", _panel_default, id="frame-panel"),
    pytest.param("from_switchback_frame", _switchback_default, id="switchback-frame"),
    pytest.param("from_moments", _moments_default, id="moments"),
    pytest.param("from_moments", _moments_rows_without_an_id, id="moments-encouragement-no-id"),
    pytest.param("from_moments", _moments_rows_with_an_id, id="moments-encouragement-rows-id"),
    pytest.param(
        "from_definitions",
        _definitions_default,
        id="definitions",
        marks=pytest.mark.integration,
    ),
    pytest.param(
        "from_unit_day_artifact",
        _artifact_default,
        id="unit-day-artifact",
        marks=pytest.mark.integration,
    ),
]


def test_builder_default_id_cases_cover_every_builder():
    builders = {name for name in increment.__all__ if name.startswith("from_")}
    assert builders == {case.values[0] for case in DEFAULT_ID_CASES}


@pytest.mark.parametrize(("builder", "build"), DEFAULT_ID_CASES)
def test_every_builder_default_id_is_known_to_the_archive(request, builder, build):
    experiment, declared = build(request)
    identifier = experiment.experiment_id
    known = identifier in archive_module._DEFAULT_EXPERIMENT_IDS or identifier == declared
    assert known, (builder, identifier)


def test_switchback_experiment_registers_its_envelope_arms(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    _register_experiment(archive, _switchback_experiment("east"))
    east = _set_members(archive)["east"]
    assert (east.control, east.treatment) == ("off", "on")


def _moments_experiment(request):
    rows = _moment_rows(request.getfixturevalue("tmp_path"), arms=("control", "treatment"))
    experiment, reader = from_moments(
        rows, metrics={"revenue": "mean"}, control="control", experiment_id="east"
    )
    reader.close()
    return experiment


@pytest.mark.integration
@pytest.mark.parametrize(
    "build",
    [_definitions_experiment, _artifact_experiment, _moments_experiment],
    ids=["definitions", "unit-day-artifact", "moments"],
)
def test_register_reads_arms_from_definitions_artifact_and_moments_experiments(
    request, tmp_path, build
):
    experiment = build(request)
    by_experiment = ExperimentArchive.create(tmp_path / "by-experiment.json")
    by_id = ExperimentArchive.create(tmp_path / "by-id.json")
    for archive in (by_experiment, by_id):
        _add_program(archive, control="control", treatment="treatment")
    _register_experiment(by_experiment, experiment)
    eid = experiment.experiment_id
    _register(by_id, eid, control="control", treatment="treatment")
    assert _set_members(by_experiment) == _set_members(by_id)


def test_register_replace_with_an_experiment_rederives_arms(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    _register(archive, "east")
    _register(archive, "frame")
    _register_experiment(archive, _experiment("east", ("legacy", "new")), replace=True)
    assert _set_members(archive)["east"].control == "legacy"
    archive.save()
    before = path.read_bytes()
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(archive, _experiment(arms=("legacy", "new")), replace=True)
    assert _code(excinfo) == "portfolio.archive.placeholder_experiment_id"
    archive.save()
    assert path.read_bytes() == before


REGISTER_FRAME = "ExperimentArchive.register_frame"


def _registry_row(eid, **changes):
    row = {
        "experiment_id": eid,
        "program": "checkout-v1",
        "setting": eid,
        "independence_group": eid,
        "protocol_id": f"registry/{eid}/v1",
        "registered_at": REGISTERED,
    }
    return row | changes


def _register_row(archive, row):
    """Register one table row by hand, a null cell left out as its keyword."""
    fields = {name: value for name, value in row.items() if value is not None}
    archive.register(fields.pop("experiment_id"), **fields)


def _saved_with_south(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive)
    _register(archive, "south")
    archive.save()
    return archive, path, path.read_bytes()


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_register_frame_registers_like_register_per_row(tmp_path, backend):
    filled = {
        "planned_control": 200,
        "planned_treatment": 200,
        "enrollment_start": REGISTERED + DAY,
        "control": "current",
        "treatment": "new",
    }
    rows = [_registry_row("east", **filled), _registry_row("west", **dict.fromkeys(filled))]
    if backend == "pandas":
        frame = pd.DataFrame(rows)
        # Counts with a missing value are floats holding NaN; the missing time is NaT.
        assert frame["planned_control"].dtype == np.float64
        assert frame["enrollment_start"].iloc[1] is pd.NaT
    else:
        frame = pl.DataFrame(rows)
    by_frame = ExperimentArchive.create(tmp_path / "by-frame.json")
    by_hand = ExperimentArchive.create(tmp_path / "by-hand.json")
    for archive in (by_frame, by_hand):
        _add_program(archive)
    by_frame.register_frame(frame)
    for row in rows:
        _register_row(by_hand, row)
    by_frame.save()
    by_hand.save()
    assert (tmp_path / "by-frame.json").read_bytes() == (tmp_path / "by-hand.json").read_bytes()


NORTH = f"{REGISTER_FRAME}[row 2, 'north']"


@pytest.mark.parametrize(
    ("backend", "north", "code", "context"),
    [
        pytest.param(
            pd.DataFrame,
            {"registered_at": datetime(2026, 1, 5)},
            "model.field.type",
            {"model": NORTH, "field": "registered_at"},
            id="time-without-zone",
        ),
        pytest.param(
            pd.DataFrame,
            {"setting": None},
            "model.field.missing",
            {"model": NORTH, "field": "setting"},
            id="blank-required-cell",
        ),
        pytest.param(
            pl.DataFrame,
            {"planned_control": 200.5},
            "model.field.type",
            {"model": NORTH, "field": "planned_control"},
            id="fractional-count",
        ),
        pytest.param(
            pl.DataFrame,
            {"experiment_id": "east"},
            "portfolio.archive.duplicate_entry",
            {"name": "east", "field": "experiment_id"},
            id="repeated-id",
        ),
        pytest.param(
            pl.DataFrame,
            {"control": "new"},
            "synthesis.target_mismatch",
            {"experiment_id": "north", "model": NORTH, "field": "control"},
            id="control-equals-treatment",
        ),
        pytest.param(
            pd.DataFrame,
            {"program": "checkout-v3"},
            "portfolio.archive.missing_entry",
            {"model": NORTH, "field": "program", "kind": "program", "name": "checkout-v3"},
            id="unknown-program",
        ),
        pytest.param(
            pd.DataFrame,
            {"experiment_id": None},
            "model.field.missing",
            {"model": f"{REGISTER_FRAME}[row 2]", "field": "experiment_id"},
            id="blank-experiment-id",
        ),
        pytest.param(
            pd.DataFrame,
            {"experiment_id": 7},
            "model.field.type",
            {"model": f"{REGISTER_FRAME}[row 2]", "field": "experiment_id"},
            id="integer-experiment-id",
        ),
        pytest.param(
            pd.DataFrame,
            {"registered_at": pd.Timestamp("2026-01-05T00:00:00.000000001")},
            "model.field.type",
            {"model": NORTH, "field": "registered_at"},
            id="time-without-zone-and-with-nanoseconds",
        ),
        pytest.param(
            pl.DataFrame,
            {"experiment_id": "south"},
            "portfolio.archive.duplicate_entry",
            {"name": "south", "field": "experiment_id"},
            id="id-already-in-archive",
        ),
    ],
)
def test_register_frame_changes_nothing_when_a_row_refuses(tmp_path, backend, north, code, context):
    archive, path, before = _saved_with_south(tmp_path)
    frame = backend([_registry_row("east"), _registry_row("west"), _registry_row("north", **north)])
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(frame)
    assert _code(excinfo) == code
    assert {key: excinfo.value.context[key] for key in context} == context
    archive.save()
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "backend",
    [
        pd.DataFrame,
        lambda rows: pl.from_pandas(pd.DataFrame(rows)),
        lambda rows: pd.DataFrame(rows).astype({"registered_at": "timestamp[ns, tz=UTC][pyarrow]"}),
        lambda rows: pd.DataFrame(rows).astype({"registered_at": object}),
    ],
    ids=["pandas", "polars", "pyarrow-backed", "object-column"],
)
def test_register_frame_refuses_a_time_finer_than_a_microsecond_on_every_table_library(
    tmp_path, backend
):
    archive, path, before = _saved_with_south(tmp_path)
    fine = pd.Timestamp("2026-01-05T00:00:00.000000001Z")
    frame = backend(
        [_registry_row("east"), _registry_row("west"), _registry_row("north", registered_at=fine)]
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(frame)
    context = excinfo.value.context
    assert (_code(excinfo), context["model"], context["field"]) == (
        "model.field.range",
        NORTH,
        "registered_at",
    )
    archive.save()
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "dtype", ["timestamp[us, tz=UTC][pyarrow]", "timestamp[ns, tz=UTC][pyarrow]"]
)
def test_register_frame_reads_pyarrow_backed_whole_microsecond_times(tmp_path, dtype):
    rows = [_registry_row("east"), _registry_row("west", enrollment_start=REGISTERED + DAY)]
    frame = pd.DataFrame(rows).astype({"registered_at": dtype, "enrollment_start": dtype})
    by_frame = ExperimentArchive.create(tmp_path / "by-frame.json")
    by_hand = ExperimentArchive.create(tmp_path / "by-hand.json")
    for archive in (by_frame, by_hand):
        _add_program(archive)
    by_frame.register_frame(frame)
    for row in rows:
        _register_row(by_hand, row)
    by_frame.save()
    by_hand.save()
    assert (tmp_path / "by-frame.json").read_bytes() == (tmp_path / "by-hand.json").read_bytes()


@pytest.mark.parametrize("repeated", ["east", "south"])
def test_register_frame_duplicate_advice_is_something_register_frame_can_do(tmp_path, repeated):
    archive, _, _ = _saved_with_south(tmp_path)
    frame = pl.DataFrame([_registry_row("east"), _registry_row("west", experiment_id=repeated)])
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(frame)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    # register_frame has no replace argument.
    assert not str(excinfo.value.context["action"]).startswith("pass replace=True")


def test_register_frame_leaves_a_fine_time_in_a_text_column_to_the_type_check(tmp_path):
    archive, _, _ = _saved_with_south(tmp_path)
    fine = pd.Timestamp("2026-01-05T00:00:00.000000001Z")
    frame = pd.DataFrame([_registry_row("east"), _registry_row("west", setting=fine)])
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(frame)
    # setting is not a time, so the cell is the wrong type, not a time to round.
    assert (_code(excinfo), excinfo.value.context["field"]) == ("model.field.type", "setting")


@pytest.mark.parametrize(
    ("rows", "model"),
    [
        pytest.param(
            [
                _registry_row("east"),
                _registry_row("west", setting=None),
                _registry_row("north", program="nope"),
            ],
            f"{REGISTER_FRAME}[row 1, 'west']",
            id="blank-cell-before-unknown-program",
        ),
        pytest.param(
            [
                _registry_row("east", setting=None),
                _registry_row("west"),
                _registry_row(
                    "north", registered_at=pd.Timestamp("2026-01-05T00:00:00.000000001Z")
                ),
            ],
            f"{REGISTER_FRAME}[row 0, 'east']",
            id="blank-cell-before-nanoseconds",
        ),
    ],
)
def test_register_frame_refuses_the_first_failing_row_in_row_order(tmp_path, rows, model):
    archive, _, _ = _saved_with_south(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(pd.DataFrame(rows))
    assert _code(excinfo) == "model.field.missing"
    assert excinfo.value.context["model"] == model


def test_register_frame_lists_every_refusing_row_and_keeps_the_first_rows_refusal(tmp_path):
    archive, path, before = _saved_with_south(tmp_path)
    rows = [
        _registry_row("east"),
        _registry_row("west", registered_at=datetime(2026, 1, 5)),
        _registry_row("north", program="nope"),
        _registry_row("south"),
        # Repeats a row that itself refused, so only the full check can see it.
        _registry_row("west"),
    ]
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(pd.DataFrame(rows))
    error = excinfo.value
    assert _code(excinfo) == "model.field.type"
    assert (error.context["model"], error.context["field"]) == (
        f"{REGISTER_FRAME}[row 1, 'west']",
        "registered_at",
    )
    duplicate = "portfolio.archive.duplicate_entry"
    expected = (
        {
            "position": 1,
            "experiment_id": "west",
            "code": "model.field.type",
            "field": "registered_at",
        },
        {
            "position": 2,
            "experiment_id": "north",
            "code": "portfolio.archive.missing_entry",
            "field": "program",
        },
        {"position": 3, "experiment_id": "south", "code": duplicate, "field": "experiment_id"},
        {"position": 4, "experiment_id": "west", "code": duplicate, "field": "experiment_id"},
    )
    assert error.context["rows"] == expected
    for restored in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert (restored.code, restored.context) == (error.code, error.context)
    archive.save()
    assert path.read_bytes() == before


def _two_rows(**west):
    return pl.DataFrame([_registry_row("east"), _registry_row("west", **west)])


def _ibis_table():
    import ibis

    return ibis.memtable(_two_rows().to_arrow())


@pytest.mark.parametrize(
    ("build", "code", "context"),
    [
        pytest.param(
            lambda: _two_rows().rename({"registered_at": "registerd_at"}),
            "model.field.unknown",
            {"model": REGISTER_FRAME, "field": "registerd_at"},
            id="unknown-column",
        ),
        pytest.param(
            lambda: _two_rows().drop("setting"),
            "model.field.missing",
            {"model": REGISTER_FRAME, "field": "setting"},
            id="missing-column",
        ),
        pytest.param(
            lambda: _two_rows(program="nope"),
            "portfolio.archive.missing_entry",
            {"kind": "program", "name": "nope", "model": f"{REGISTER_FRAME}[row 1, 'west']"},
            id="unknown-program",
        ),
        pytest.param(
            lambda: _two_rows().to_dicts(),
            "source.frame.input_type",
            {"constructor": REGISTER_FRAME},
            id="list",
        ),
        pytest.param(
            lambda: _two_rows().lazy(),
            "source.frame.input_type",
            {"constructor": REGISTER_FRAME},
            id="lazy",
        ),
        pytest.param(
            _ibis_table,
            "source.frame.input_type",
            {"constructor": REGISTER_FRAME, "route": "table.to_pyarrow()"},
            id="ibis-table",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            lambda: _two_rows().with_columns(control=pl.struct(arm=pl.lit("current"))),
            "model.field.type",
            {"model": REGISTER_FRAME, "field": "control"},
            id="nested-column",
        ),
    ],
)
def test_register_frame_refuses_an_unusable_frame_before_any_row(tmp_path, build, code, context):
    archive, path, before = _saved_with_south(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(build())
    assert _code(excinfo) == code
    assert {key: excinfo.value.context[key] for key in context} == context
    archive.save()
    assert path.read_bytes() == before


def test_register_frame_accepts_every_register_keyword(tmp_path):
    values = {
        "program": "checkout-v1",
        "setting": "east",
        "independence_group": "east",
        "protocol_id": "registry/east/v1",
        "registered_at": REGISTERED,
        "planned_control": 200,
        "planned_treatment": 210,
        "enrollment_start": REGISTERED + DAY,
        "control": "legacy",
        "treatment": "fast",
        "registration_available_at": REGISTERED + DAY,
        "rule_id": "checkout-ship",
        "rule_version": "2",
        "rule_available_at": REGISTERED,
        "backfilled": True,
        "methods": {"revenue": CUPED},
    }
    keywords = [
        parameter.name
        for parameter in inspect.signature(ExperimentArchive.register).parameters.values()
        if parameter.kind is parameter.KEYWORD_ONLY and parameter.name != "replace"
    ]
    row = {"experiment_id": "east"} | {name: values[name] for name in keywords}
    by_frame = ExperimentArchive.create(tmp_path / "by-frame.json")
    by_hand = ExperimentArchive.create(tmp_path / "by-hand.json")
    for archive in (by_frame, by_hand):
        _add_program(archive)
    plain = {name: value for name, value in row.items() if name != "methods"}
    # Polars cannot infer a column of mappings holding Method objects.
    methods = pl.Series("methods", [row["methods"]], dtype=pl.Object)
    by_frame.register_frame(pl.DataFrame([plain]).with_columns(methods))
    _register_row(by_hand, row)
    by_frame.save()
    by_hand.save()
    assert (tmp_path / "by-frame.json").read_bytes() == (tmp_path / "by-hand.json").read_bytes()


@pytest.mark.parametrize(
    ("methods", "code", "context", "named_in"),
    [
        pytest.param(
            {"unknown": CUPED},
            "portfolio.archive.missing_entry",
            {"kind": "metric", "name": "unknown"},
            "action",
            id="unknown-metric",
        ),
        pytest.param(
            {"revenue": MULTICOVARIATE},
            "synthesis.unsupported_evidence",
            {"experiment_id": "north", "metric": "revenue"},
            "experiment_id",
            id="uncombinable-method",
        ),
        pytest.param(
            ["revenue"],
            "model.field.type",
            {"field": "methods"},
            "model",
            id="not-a-mapping",
        ),
        pytest.param(
            {1: increment.Method.unadjusted()},
            "model.field.type",
            {"field": "methods"},
            "model",
            id="metric-not-a-string",
        ),
        pytest.param(
            {"revenue": "cuped"},
            "model.field.type",
            {"field": "methods"},
            "model",
            id="value-not-a-method",
        ),
    ],
)
def test_register_frame_methods_refusals_name_the_experiment(
    tmp_path, methods, code, context, named_in
):
    archive, path, before = _saved_with_south(tmp_path)
    rows = [
        _registry_row("east", methods={"revenue": CUPED}),
        _registry_row("west"),
        _registry_row("north", methods=methods),
    ]
    frame = pd.DataFrame(rows)
    assert frame["methods"].dtype == object
    with pytest.raises(CodedError) as excinfo:
        archive.register_frame(frame)
    assert _code(excinfo) == code
    assert {key: excinfo.value.context[key] for key in context} == context
    assert "'north'" in repr(excinfo.value.context[named_in])
    archive.save()
    assert path.read_bytes() == before


def test_register_frame_with_replace_adds_planned_counts_to_registered_experiments(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for eid in ("east", "west"):
        _register(archive, eid, planned_control=None, planned_treatment=None)
    counts = {"planned_control": 900, "planned_treatment": 100}
    archive.register_frame(
        pl.DataFrame([_registry_row(eid, **counts) for eid in ("east", "west")]), replace=True
    )
    roster = _replication_set(archive)
    assert {m.experiment_id: (m.planned_n_control, m.planned_n_treat) for m in roster.members} == {
        "east": (900, 100),
        "west": (900, 100),
    }


@pytest.mark.parametrize(
    ("rows", "code", "refusing"),
    [
        pytest.param(
            [_registry_row("south"), _registry_row("west"), _registry_row("north")],
            "portfolio.archive.missing_entry",
            [(1, "west"), (2, "north")],
            id="not-registered",
        ),
        pytest.param(
            [_registry_row("south"), _registry_row("south", setting="South")],
            "portfolio.archive.duplicate_entry",
            [(1, "south")],
            id="repeated-row",
        ),
    ],
)
def test_register_frame_with_replace_lists_every_refusing_row_and_changes_nothing(
    tmp_path, rows, code, refusing
):
    archive, path, before = _saved_with_south(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.register_frame(pd.DataFrame(rows), replace=True)
    assert _code(excinfo) == code
    assert excinfo.value.context["rows"] == tuple(
        {"position": position, "experiment_id": eid, "code": code, "field": "experiment_id"}
        for position, eid in refusing
    )
    archive.save()
    assert path.read_bytes() == before


@pytest.mark.integration
def test_register_frame_with_replace_refuses_like_register_while_a_run_is_recorded(saved):
    archive = _archive(saved)
    archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"], pinned_at=BASE)
    archive.save()
    path = saved.root / "archive.json"
    before = path.read_bytes()
    with pytest.raises(CodedError) as by_register:
        _register(archive, "east", planned_control=900, replace=True)
    rows = [_registry_row(eid, planned_control=900, planned_treatment=200) for eid in MARKETS]
    with pytest.raises(CodedError) as by_frame:
        archive.register_frame(pl.DataFrame(rows), replace=True)
    assert _code(by_frame) == _code(by_register) == "portfolio.archive.duplicate_entry"
    listed = cast(list[dict[str, object]], by_frame.value.context["rows"])
    assert [(row["position"], row["experiment_id"], row["code"]) for row in listed] == [
        (0, "east", "portfolio.archive.duplicate_entry")
    ]
    archive.save()
    assert path.read_bytes() == before


# Recorded decisions, stops, launches and findings. Expected rows come from the decision
# guide's hand-built roster and the ledger's ordering rules, not from the archive.
DECISION_RULE: dict[str, Any] = {"rule_id": "checkout-decision", "rule_version": "1"}


def _jan(day):
    return datetime(2026, 1, day, tzinfo=UTC)


GUIDE_REGISTRATION: dict[str, Any] = {
    "intervention_class": "checkout",
    "registered_at": _jan(1),
    "registration_available_at": _jan(1),
} | DECISION_RULE
GUIDE_DECIDED: dict[str, Any] = {"occurred_at": _jan(3), "available_at": _jan(3)} | DECISION_RULE
GUIDE_LAUNCH = DeploymentEvent(occurred_at=_jan(4), available_at=_jan(4), launched=True)
GUIDE_STOP = ExperimentStop(occurred_at=_jan(2), available_at=_jan(2), reason="cancelled")
# docs/guides/portfolio-decisions.md, "Build a report".
GUIDE_ROSTER = (
    PortfolioExperiment(
        experiment_id="express-checkout",
        decisions=(TerminalDecision(outcome="win", **GUIDE_DECIDED),),
        **GUIDE_REGISTRATION,
    ),
    PortfolioExperiment(
        experiment_id="payment-copy",
        decisions=(TerminalDecision(outcome="loss", **GUIDE_DECIDED),),
        deployments=(GUIDE_LAUNCH,),
        **GUIDE_REGISTRATION,
    ),
    PortfolioExperiment(
        experiment_id="saved-address",
        decisions=(TerminalDecision(outcome="inconclusive", **GUIDE_DECIDED),),
        **GUIDE_REGISTRATION,
    ),
    PortfolioExperiment(
        experiment_id="delivery-preview", stops=(GUIDE_STOP,), **GUIDE_REGISTRATION
    ),
    PortfolioExperiment(experiment_id="discount-entry", **GUIDE_REGISTRATION),
)
GUIDE_IDS = (
    "express-checkout",
    "payment-copy",
    "saved-address",
    "delivery-preview",
    "discount-entry",
)


def _guide_archive(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, **DECISION_RULE, rule_available_at=_jan(1))
    for eid in GUIDE_IDS:
        _register(archive, eid, registered_at=_jan(1))
    for eid, outcome in (
        ("express-checkout", "win"),
        ("payment-copy", "loss"),
        ("saved-address", "inconclusive"),
    ):
        archive.record(eid, TerminalDecision(outcome=outcome, **GUIDE_DECIDED))
    archive.record("payment-copy", GUIDE_LAUNCH)
    archive.record("delivery-preview", GUIDE_STOP)
    return archive


def _rule_archive(tmp_path, **rule):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, **(rule or RULE))
    for eid in MARKETS:
        _register(archive, eid)
    return archive


def _roster_entry(archive, eid):
    return next(
        entry
        for entry in archive.decision_roster(_no_reads(), "checkout")
        if entry.experiment_id == eid
    )


def _decision_row(archive, eid, as_of):
    rows = summarize_decisions(archive.decision_roster(_no_reads(), "checkout"), as_of=as_of).rows
    return next((row for row in rows if row.experiment_id == eid), None)


def test_decision_roster_reports_the_decision_guide(tmp_path):
    archive = _guide_archive(tmp_path)
    report = summarize_decisions(archive.decision_roster(_no_reads(), "checkout"), as_of=_jan(4))
    assert report == summarize_decisions(GUIDE_ROSTER, as_of=_jan(4))
    assert (report.observed_win_fraction, report.n_launched) == (0.2, 1)
    assert report.completed_win_fraction == pytest.approx(1 / 3)
    assert [row.experiment_id for row in report.rows] == sorted(GUIDE_IDS)


def test_recorded_events_keep_every_field(tmp_path):
    evidence = DecisionEvidence(
        experiment_id="east",
        digest="sha256:" + "c4" * 32,
        family_id="checkout-family",
        run_id="run-2",
        occurred_at=REGISTERED + DAY,
        available_at=REGISTERED + 2 * DAY,
    )
    decision = TerminalDecision(
        outcome="win",
        rule_id="checkout-ship",
        rule_version="1",
        occurred_at=REGISTERED + 3 * DAY,
        available_at=REGISTERED + 4 * DAY,
        evidence=(evidence,),
        reason="revenue improved and every guardrail held",
        validation_link="https://reviews.example.com/checkout/east",
    )
    stop = _stop(REGISTERED + DAY, REGISTERED + 2 * DAY)
    finding = IntegrityFinding(
        occurred_at=REGISTERED + 2 * DAY,
        available_at=REGISTERED + 3 * DAY,
        reason="assignment logs missing for one day",
    )
    launch = DeploymentEvent(
        occurred_at=REGISTERED + 5 * DAY, available_at=REGISTERED + 6 * DAY, launched=True
    )
    for instance in (evidence, decision, stop, finding, launch):
        assert instance.model_fields_set == set(type(instance).model_fields)
    archive = _rule_archive(tmp_path)
    for event in (launch, finding, stop, decision):
        archive.record("east", event)
    archive.save()

    reopened = ExperimentArchive.open(tmp_path / "archive.json")
    east = _roster_entry(reopened, "east")
    assert (east.decisions, east.stops, east.integrity_findings, east.deployments) == (
        (decision,),
        (stop,),
        (finding,),
        (launch,),
    )
    assert reopened.recorded_events("east") == (decision, stop, finding, launch)


def test_decision_before_registration_is_available_refuses_like_the_ledger(tmp_path):
    archive = _rule_archive(tmp_path)
    _register(archive, "east", replace=True, registration_available_at=REGISTERED + 2 * DAY)
    decision = _decision(REGISTERED + DAY)
    with pytest.raises(InvalidRequestError) as recorded:
        archive.record("east", decision)
    by_hand = PortfolioExperiment.model_validate(
        dict(_roster_entry(archive, "east")) | {"decisions": (decision,)}
    )
    with pytest.raises(InvalidRequestError) as summarized:
        summarize_decisions((by_hand,), as_of=REGISTERED + 3 * DAY)
    for excinfo in (recorded, summarized):
        assert _code(excinfo) == "portfolio.event.invalid_chronology"
        assert excinfo.value.context["event"] == "decision"


def test_rule_declared_after_the_decision_refuses(tmp_path):
    archive = _rule_archive(tmp_path, **DECISION_RULE, rule_available_at=REGISTERED)
    decision = TerminalDecision(
        outcome="win",
        occurred_at=REGISTERED + 3 * DAY,
        available_at=REGISTERED + 3 * DAY,
        **DECISION_RULE,
    )

    def redate(at):
        _add_program(archive, replace=True, **DECISION_RULE, rule_available_at=at)

    def visible_at_day_4():
        report = summarize_decisions(
            archive.decision_roster(_no_reads(), "checkout"), as_of=REGISTERED + 4 * DAY
        )
        return {row.experiment_id for row in report.rows}

    redate(REGISTERED + 5 * DAY)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record("east", decision)
    context = excinfo.value.context
    assert (_code(excinfo), context["event"]) == ("portfolio.event.invalid_chronology", "decision")
    assert (REGISTERED + 5 * DAY).isoformat() in str(context["limit"])
    assert REGISTERED.isoformat() not in str(context["limit"])
    assert _roster_entry(archive, "east").registration_available_at == REGISTERED + 5 * DAY
    assert "east" not in visible_at_day_4()

    redate(REGISTERED + 2 * DAY)
    archive.record("east", decision)
    override = {"rule_id": "checkout-ship", "rule_version": "3"}
    _register(archive, "south", replace=True, **override, rule_available_at=REGISTERED)
    archive.record("south", _decision(REGISTERED + 3 * DAY, **override))
    for attempt, blocked_by in (
        (lambda: redate(REGISTERED + DAY), "east"),
        (
            lambda: _register(
                archive, "south", replace=True, **override, rule_available_at=REGISTERED + DAY
            ),
            "south",
        ),
    ):
        with pytest.raises(InvalidRequestError) as excinfo:
            attempt()
        assert (_code(excinfo), excinfo.value.context["name"]) == (
            "portfolio.archive.duplicate_entry",
            blocked_by,
        )
    assert _roster_entry(archive, "east").registration_available_at == REGISTERED + 2 * DAY

    assert "north" in visible_at_day_4()
    _register(
        archive,
        "north",
        replace=True,
        rule_id="checkout-decision",
        rule_version="2",
        rule_available_at=REGISTERED + 6 * DAY,
    )
    assert "north" not in visible_at_day_4()


def test_record_refuses_future_times(tmp_path):
    archive = _rule_archive(tmp_path)
    now = datetime.now(UTC)
    future = now + MINUTE
    for stop, field in (
        (_stop(future), "occurred_at"),
        (_stop(now, future), "available_at"),
    ):
        with pytest.raises(InvalidRequestError) as excinfo:
            archive.record("east", stop)
        context = excinfo.value.context
        assert (_code(excinfo), context["model"], context["field"]) == (
            "model.field.range",
            "ExperimentArchive.record",
            field,
        )
    assert archive.recorded_events("east") == ()


def test_only_decisions_need_a_rule(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    for eid in MARKETS:
        _register(archive, eid)
    stop = _stop(REGISTERED + DAY)
    archive.record("east", stop)
    assert archive.recorded_events("east") == (stop,)
    archive.remove_event("east", stop)
    assert archive.recorded_events("east") == ()
    archive.record("east", stop)

    decision = _decision(REGISTERED + 2 * DAY, **DECISION_RULE)
    without_rule = (
        (lambda: archive.decision_roster(_no_reads(), "checkout"), "decision_roster"),
        (lambda: archive.record("east", decision), "record"),
    )
    for attempt, method in without_rule:
        with pytest.raises(InvalidRequestError) as excinfo:
            attempt()
        assert _code(excinfo) == "portfolio.archive.missing_entry"
        assert excinfo.value.context["model"] == f"ExperimentArchive.{method}"

    _add_program(archive, replace=True, **DECISION_RULE, rule_available_at=REGISTERED)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record("east", decision.model_copy(update={"rule_version": "2"}))
    assert _code(excinfo) == "portfolio.decision.rule_mismatch"
    archive.record("east", decision)
    changed_rule = DECISION_RULE | {"rule_version": "2"}
    for attempt in (
        lambda: _add_program(archive, replace=True, **changed_rule),
        lambda: _register(archive, "east", replace=True, **changed_rule),
    ):
        with pytest.raises(InvalidRequestError) as excinfo:
            attempt()
        assert _code(excinfo) == "portfolio.decision.rule_mismatch"
    for event in (decision.model_copy(update={"outcome": "loss"}), stop):
        with pytest.raises(InvalidRequestError) as excinfo:
            archive.record("east", event)
        assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    for attempt, method in (
        (lambda: archive.decision_roster(_no_reads(), "payments"), "decision_roster"),
        (lambda: archive.recorded_events("nowhere"), "recorded_events"),
    ):
        with pytest.raises(InvalidRequestError) as excinfo:
            attempt()
        assert _code(excinfo) == "portfolio.archive.missing_entry"
        assert excinfo.value.context["model"] == f"ExperimentArchive.{method}"
    assert archive.recorded_events("east") == (decision, stop)
    assert (
        _roster_entry(archive, "east").rule_id,
        _roster_entry(archive, "east").rule_version,
    ) == (
        "checkout-decision",
        "1",
    )


def test_override_rule_applies_to_its_experiment(tmp_path):
    archive = _rule_archive(tmp_path, **DECISION_RULE, rule_available_at=REGISTERED)
    _register(
        archive,
        "east",
        replace=True,
        rule_id="checkout-ship",
        rule_version="3",
        rule_available_at=REGISTERED,
    )
    rules = {
        entry.experiment_id: (entry.rule_id, entry.rule_version)
        for entry in archive.decision_roster(_no_reads(), "checkout")
    }
    assert rules == {"east": ("checkout-ship", "3")} | dict.fromkeys(
        MARKETS[1:], ("checkout-decision", "1")
    )


@pytest.mark.integration
def test_correcting_a_registration_keeps_recorded_facts(saved):
    archive = _archive(saved)
    _add_program(archive, replace=True, **RULE)
    override = {"rule_id": "checkout-ship", "rule_version": "3", "rule_available_at": REGISTERED}
    _register(archive, "east", replace=True, **override)
    _pin(archive, saved, "east", BASE)
    archive.record("east", _decision(BASE + DAY, rule_version="3"))
    archive.record("east", _stop(BASE + 2 * DAY))
    before = _roster_entry(archive, "east")

    _register(archive, "east", replace=True, registration_available_at=REGISTERED + DAY)
    after = _roster_entry(archive, "east")
    assert after.registration_available_at == REGISTERED + DAY
    assert dict(after) | {"registration_available_at": REGISTERED} == dict(before)
    assert (after.rule_id, after.rule_version) == ("checkout-ship", "3")
    archive.save()
    assert _saved_experiments(saved)["east"]["run"]["run_id"] == saved.runs["east"].run_id
    _register(archive, "east", replace=True)
    assert _roster_entry(archive, "east").registration_available_at == REGISTERED + DAY
    with pytest.raises(InvalidRequestError) as excinfo:
        _register(archive, "east", replace=True, control="legacy")
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"

    _register(archive, "west", replace=True, **override)
    _register(archive, "west", replace=True, rule_id="checkout-ship", rule_version="1")
    _add_program(archive, replace=True, **RULE | {"rule_version": "2"})
    west = _roster_entry(archive, "west")
    assert (west.rule_id, west.rule_version) == ("checkout-ship", "2")


def test_open_refuses_facts_recording_would_refuse(tmp_path):
    def stop_before_registration(east):
        east["stops"][0]["occurred_at"] = "2026-01-04T00:00:00Z"

    def removal_before_pin(east):
        east["removed_runs"][0]["removed_at"] = "2026-01-13T00:00:00Z"

    def pin_before_registration(east):
        east["run"]["pinned_at"] = "2026-01-04T00:00:00Z"

    def decision_under_another_rule(east):
        east["decision"]["rule_version"] = "4"

    edits = (
        (stop_before_registration, "portfolio.event.invalid_chronology", "stop"),
        (removal_before_pin, "portfolio.event.invalid_chronology", "run removal"),
        (pin_before_registration, "portfolio.event.invalid_chronology", "archive pin"),
        (decision_under_another_rule, "portfolio.decision.rule_mismatch", None),
    )
    for edit, code, event in edits:
        data = json.loads(FIXTURE_V2.read_text())
        edit(data["experiments"]["east"])
        path = tmp_path / f"{edit.__name__}.json"
        path.write_text(_canonical(data))
        with pytest.raises(InvalidRequestError) as excinfo:
            ExperimentArchive.open(path)
        assert _code(excinfo) == code
        assert excinfo.value.context.get("event") == event


def test_remove_event_then_record_moves_a_stop(tmp_path):
    archive = _rule_archive(tmp_path)
    archive.record("east", _stop(REGISTERED + DAY))
    archive.remove_event("east", _stop((REGISTERED + DAY).astimezone(MINUS_FIVE)))
    moved = _stop(REGISTERED + 2 * DAY)
    archive.record("east", moved)
    assert _roster_entry(archive, "east").stops == (moved,)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.remove_event("east", _stop(REGISTERED + DAY))
    assert _code(excinfo) == "portfolio.archive.missing_entry"


def test_no_launch_confirmed_after_the_first_launch_refuses_like_the_ledger(tmp_path):
    def deployment(day, *, launched):
        at = REGISTERED + day * DAY
        return DeploymentEvent(occurred_at=at, available_at=at, launched=launched)

    archive = _rule_archive(tmp_path)
    accepted = (deployment(1, launched=False), deployment(2, launched=True))
    accepted += (deployment(5, launched=True),)
    for event in accepted:
        archive.record("east", event)
    conflicting = deployment(3, launched=False)
    with pytest.raises(InvalidRequestError) as recorded:
        archive.record("east", conflicting)
    by_hand = PortfolioExperiment(
        experiment_id="east",
        intervention_class="checkout",
        registered_at=REGISTERED,
        registration_available_at=REGISTERED,
        rule_id="checkout-ship",
        rule_version="1",
        deployments=(*accepted, conflicting),
    )
    with pytest.raises(InvalidRequestError) as summarized:
        summarize_decisions((by_hand,), as_of=REGISTERED + 5 * DAY)
    for excinfo in (recorded, summarized):
        assert (_code(excinfo), excinfo.value.context["experiment_id"]) == (
            "portfolio.deployment.conflicting_history",
            "east",
        )
    assert archive.recorded_events("east") == accepted


def test_excluded_experiment_is_stopped_from_its_exclusion(tmp_path):
    reason = "canceled before launch"
    archive = _rule_archive(tmp_path)
    archive.exclude("east", reason=reason, at=BASE + 2 * DAY)

    def status(day):
        row = _decision_row(archive, "east", BASE + day * DAY)
        return row.status, row.reason

    assert status(1) == ("missing", "decision_not_recorded")
    assert status(3) == ("stopped", reason)
    recorded = _stop(BASE + 4 * DAY)
    archive.record("east", recorded)
    assert (status(3), status(5)) == (("stopped", reason), ("stopped", reason))
    assert archive.recorded_events("east") == (recorded,)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.remove_event("east", _stop(BASE + 2 * DAY, reason=reason))
    assert _code(excinfo) == "portfolio.archive.missing_entry"


@pytest.mark.integration
def test_backfilled_experiment_holds_its_catalog_facts(saved):
    archive = _archive(saved)
    for eid in ("east", "west"):
        _register(
            archive, eid, replace=True, registered_at=LATER - DAY, backfilled=eid == "east", **RULE
        )
    _pin(archive, saved, "east", BASE + DAY)
    archive.record("east", _decision(BASE + 2 * DAY))
    with pytest.raises(InvalidRequestError) as excinfo:
        _pin(archive, saved, "west", BASE + DAY)
    assert _code(excinfo) == "portfolio.event.invalid_chronology"
    assert excinfo.value.context["event"] == "archive pin"

    _register(
        archive,
        "north",
        replace=True,
        registered_at=LATER - DAY,
        backfilled=True,
        rule_id="checkout-ship",
        rule_version="3",
        rule_available_at=BASE + 3 * DAY,
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record("north", _decision(BASE + 2 * DAY, rule_version="3"))
    context = excinfo.value.context
    assert (_code(excinfo), context["event"]) == ("portfolio.event.invalid_chronology", "decision")
    assert (BASE + 3 * DAY).isoformat() in str(context["limit"])


RECORD_FRAME = "ExperimentArchive.record_frame"
# The columns record_frame takes, as the spec lists them.
EVENT_COLUMNS = (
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
WEST_ROW_1 = f"{RECORD_FRAME}[row 1, 'west']"
WEST_ROW_2 = f"{RECORD_FRAME}[row 2, 'west']"
# One nanosecond past REGISTERED + DAY, which no datetime can hold.
FINE = pd.Timestamp(REGISTERED + DAY) + pd.Timedelta(nanoseconds=1)
FINE_TEXT = "2026-01-06T00:00:00.000000001+00:00"


def _event_row(eid, event, occurred_at, available_at=None, **cells):
    """One row of an events table; ``available_at`` defaults to ``occurred_at``."""
    available_at = occurred_at if available_at is None else available_at
    return {
        "experiment_id": eid,
        "event": event,
        "occurred_at": occurred_at,
        "available_at": available_at,
    } | cells


def _stop_row(eid, occurred_at, available_at=None, **cells):
    return _event_row(
        eid,
        "stop",
        occurred_at,
        available_at,
        **({"reason": "paused for a pricing incident"} | cells),
    )


def _saved_rule_archive(tmp_path):
    archive = _rule_archive(tmp_path)
    archive.save()
    return archive, (tmp_path / "archive.json").read_bytes()


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_record_frame_records_like_record_per_row(tmp_path, backend):
    decision = TerminalDecision(
        outcome="win",
        rule_id="checkout-ship",
        rule_version="1",
        occurred_at=REGISTERED + 3 * DAY,
        available_at=REGISTERED + 3 * DAY,
        reason="revenue improved and every guardrail held",
    )
    launch = DeploymentEvent(
        occurred_at=REGISTERED + 4 * DAY, available_at=REGISTERED + 4 * DAY, launched=True
    )
    stops = (_stop(REGISTERED + 2 * DAY), _stop(REGISTERED + 3 * DAY))
    finding = IntegrityFinding(
        occurred_at=REGISTERED + DAY,
        available_at=REGISTERED + 2 * DAY,
        reason="assignment logs missing for one day",
    )
    events = (
        ("east", "decision", decision),
        ("east", "deployment", launch),
        ("west", "stop", stops[0]),
        ("west", "stop", stops[1]),
        ("west", "integrity finding", finding),
    )
    rows = [
        dict.fromkeys(EVENT_COLUMNS)
        | {"experiment_id": eid, "event": label}
        | event.model_dump(exclude={"evidence"})
        for eid, label, event in events
    ]
    if backend == "pandas":
        # A missing launch is NaN beside True; a missing text is None.
        frame = pd.DataFrame(
            [row | {"launched": np.nan} if row["launched"] is None else row for row in rows]
        )
        assert frame["launched"].dtype == object
        assert frame["launched"].iloc[0] is not None
        assert frame["validation_link"].iloc[0] is None
    else:
        frame = pl.DataFrame(rows)
    (tmp_path / "frame").mkdir()
    (tmp_path / "hand").mkdir()
    by_frame = _rule_archive(tmp_path / "frame")
    by_hand = _rule_archive(tmp_path / "hand")
    by_frame.record_frame(frame)
    for eid, _, event in events:
        by_hand.record(eid, event)
    assert by_frame.recorded_events("east") == (decision, launch)
    assert by_frame.recorded_events("west") == (*stops, finding)
    by_frame.save()
    by_hand.save()
    saved = [(tmp_path / name / "archive.json").read_bytes() for name in ("frame", "hand")]
    assert saved[0] == saved[1]


@pytest.mark.parametrize(
    ("backend", "last", "code", "context"),
    [
        pytest.param(
            pl.DataFrame,
            _event_row(
                "west",
                "decision",
                REGISTERED + 3 * DAY,
                outcome="win",
                rule_id="checkout-ship",
                rule_version="2",
            ),
            "portfolio.decision.rule_mismatch",
            {"experiment_id": "west"},
            id="decision-under-another-rule",
        ),
        pytest.param(
            pd.DataFrame,
            # A day ahead of collection, so the row is still in the future when the test runs.
            _stop_row("west", datetime.now(UTC) + DAY),
            "model.field.range",
            {"model": WEST_ROW_2, "field": "occurred_at"},
            id="future-time",
        ),
        pytest.param(
            pl.DataFrame,
            _stop_row("west", REGISTERED + 2 * DAY, launched=True),
            "model.field.unknown",
            {"model": WEST_ROW_2, "field": "launched"},
            id="launch-cell-on-a-stop",
        ),
        pytest.param(
            pd.DataFrame,
            _stop_row("nowhere", REGISTERED + 2 * DAY),
            "portfolio.archive.missing_entry",
            {"model": f"{RECORD_FRAME}[row 2, 'nowhere']", "name": "nowhere"},
            id="unregistered-experiment",
        ),
        pytest.param(
            pd.DataFrame,
            _stop_row(None, REGISTERED + 2 * DAY),
            "model.field.missing",
            {"model": f"{RECORD_FRAME}[row 2]", "field": "experiment_id"},
            id="blank-experiment-id",
        ),
    ],
)
def test_record_frame_changes_nothing_when_a_row_refuses(tmp_path, backend, last, code, context):
    archive, before = _saved_rule_archive(tmp_path)
    frame = backend(
        [_stop_row("east", REGISTERED + DAY), _stop_row("west", REGISTERED + DAY), last]
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(frame)
    assert _code(excinfo) == code
    assert {key: excinfo.value.context[key] for key in context} == context
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == before


def test_record_frame_misspelled_outcome_names_the_allowed_outcomes(tmp_path):
    archive, _ = _saved_rule_archive(tmp_path)
    row = _event_row(
        "west",
        "decision",
        REGISTERED + 3 * DAY,
        outcome="won",
        rule_id="checkout-ship",
        rule_version="1",
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(pl.DataFrame([row]))
    assert (_code(excinfo), excinfo.value.context["field"]) == ("model.field.literal", "outcome")
    constraint = excinfo.value.context["constraint"]
    assert isinstance(constraint, str)
    assert all(value in constraint for value in ("'win'", "'loss'", "'inconclusive'"))
    assert "Input should" not in constraint


def test_record_frame_repeated_row_advice_is_not_records(tmp_path):
    archive, before = _saved_rule_archive(tmp_path)
    stop = _stop_row("west", REGISTERED + DAY)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(pl.DataFrame([_stop_row("east", REGISTERED + DAY), stop, stop]))
    assert (_code(excinfo), excinfo.value.context["name"]) == (
        "portfolio.archive.duplicate_entry",
        "west",
    )
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == before
    # The import kept nothing, so record's advice to remove the event first cannot apply.
    archive.record("west", _stop(REGISTERED + DAY))
    with pytest.raises(InvalidRequestError) as repeated:
        archive.record("west", _stop(REGISTERED + DAY))
    frame_action = excinfo.value.context["action"]
    assert isinstance(frame_action, str)
    assert "remove the repeated row" in frame_action
    assert frame_action != repeated.value.context["action"]


@pytest.mark.parametrize(
    ("rows", "code", "model"),
    [
        pytest.param(
            [
                _stop_row("nowhere", REGISTERED + DAY),
                _stop_row("east", REGISTERED + DAY) | {"available_at": None},
            ],
            "portfolio.archive.missing_entry",
            f"{RECORD_FRAME}[row 0, 'nowhere']",
            id="unregistered-before-blank-cell",
        ),
        pytest.param(
            [
                _stop_row("east", REGISTERED + DAY) | {"available_at": None},
                _stop_row("nowhere", REGISTERED + DAY),
            ],
            "model.field.missing",
            f"{RECORD_FRAME}[row 0, 'east']",
            id="blank-cell-before-unregistered",
        ),
        pytest.param(
            [
                _stop_row("east", FINE, REGISTERED + 2 * DAY),
                _stop_row("nowhere", REGISTERED + DAY),
            ],
            "model.field.range",
            f"{RECORD_FRAME}[row 0, 'east']",
            id="nanoseconds-before-unregistered",
        ),
    ],
)
def test_record_frame_refuses_the_first_failing_row_in_row_order(tmp_path, rows, code, model):
    archive = _rule_archive(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(pd.DataFrame(rows))
    assert (_code(excinfo), excinfo.value.context["model"]) == (code, model)


def test_record_frame_lists_every_refusing_row_and_keeps_the_first_rows_refusal(tmp_path):
    archive, before = _saved_rule_archive(tmp_path)
    decision = {"rule_id": "checkout-ship", "rule_version": "1"}
    rows = [
        _stop_row("east", REGISTERED + DAY),
        _event_row("west", "launch", REGISTERED + DAY),
        _event_row("nowhere", "decision", REGISTERED + 3 * DAY, outcome="win", **decision),
        _event_row("west", "decision", REGISTERED + 3 * DAY, outcome="won", **decision),
        _stop_row("east", datetime(2026, 1, 7)),
        # A second decision after one that itself refused, so only the full check sees it.
        _event_row("west", "decision", REGISTERED + 3 * DAY, outcome="win", **decision),
    ]
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(pd.DataFrame(rows))
    error = excinfo.value
    assert _code(excinfo) == "model.field.literal"
    assert (error.context["model"], error.context["field"]) == (WEST_ROW_1, "event")
    expected = (
        {"position": 1, "experiment_id": "west", "code": "model.field.literal", "field": "event"},
        {
            "position": 2,
            "experiment_id": "nowhere",
            "code": "portfolio.archive.missing_entry",
            "field": None,
        },
        {"position": 3, "experiment_id": "west", "code": "model.field.literal", "field": "outcome"},
        {
            "position": 4,
            "experiment_id": "east",
            "code": "model.field.type",
            "field": "occurred_at",
        },
        {
            "position": 5,
            "experiment_id": "west",
            "code": "portfolio.archive.duplicate_entry",
            "field": None,
        },
    )
    assert error.context["rows"] == expected
    for restored in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert (restored.code, restored.context) == (error.code, error.context)
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == before


def _fine_rows(column, cell=FINE):
    """A whole stop for east, then west's stop with ``cell`` in ``column``."""
    west = {"occurred_at": REGISTERED + DAY, "available_at": REGISTERED + 2 * DAY} | {column: cell}
    return [_stop_row("east", REGISTERED + DAY), _stop_row("west", **west)]


_FINE_BACKENDS = {
    "pandas": pd.DataFrame,
    "pandas-object": lambda rows: pd.DataFrame(rows).astype(object),
    "polars-ns": lambda rows: pl.from_pandas(pd.DataFrame(rows)),
    "pyarrow-ns": lambda rows: pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False),
}


def _fine_frame(backend, column):
    return _FINE_BACKENDS[backend](_fine_rows(column))


@pytest.mark.parametrize(
    ("build", "code", "context"),
    [
        *(
            pytest.param(
                partial(_fine_frame, backend, column),
                "model.field.range",
                {"model": WEST_ROW_1, "field": column, "value": FINE_TEXT},
                id=f"{backend}-{column}",
            )
            for backend in _FINE_BACKENDS
            for column in ("occurred_at", "available_at")
        ),
        pytest.param(
            lambda: pd.DataFrame(_fine_rows("occurred_at", FINE.tz_localize(None))),
            "model.field.type",
            {"model": WEST_ROW_1, "field": "occurred_at"},
            id="nanoseconds-without-zone",
        ),
        pytest.param(
            lambda: pl.DataFrame([_stop_row("west", datetime(2026, 1, 2), REGISTERED + 2 * DAY)]),
            "model.field.type",
            {"model": f"{RECORD_FRAME}[row 0, 'west']", "field": "occurred_at"},
            id="whole-microseconds-without-zone",
        ),
        pytest.param(
            lambda: pd.DataFrame(_fine_rows("reason")),
            "model.field.type",
            {"model": WEST_ROW_1, "field": "reason"},
            id="nanoseconds-in-a-text-column",
        ),
    ],
)
def test_record_frame_refuses_a_time_finer_than_a_microsecond(tmp_path, build, code, context):
    archive, before = _saved_rule_archive(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(build())
    assert _code(excinfo) == code
    assert {key: excinfo.value.context[key] for key in context} == context
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == before


def _two_events(**west):
    """A stop for east and one for west, with ``west``'s cells replacing that row's."""
    rows = [_stop_row(eid, REGISTERED + DAY) for eid in ("east", "west")]
    return pl.DataFrame([rows[0], rows[1] | west])


@pytest.mark.parametrize(
    ("build", "code", "context"),
    [
        pytest.param(
            lambda: _two_events(event="launch"),
            "model.field.literal",
            {"model": WEST_ROW_1, "field": "event"},
            id="unknown-event",
        ),
        pytest.param(
            lambda: _two_events().drop("available_at"),
            "model.field.missing",
            {"model": RECORD_FRAME, "field": "available_at"},
            id="missing-column",
        ),
        pytest.param(
            lambda: _two_events(event=None),
            "model.field.missing",
            {"model": WEST_ROW_1, "field": "event"},
            id="missing-event-cell",
        ),
        pytest.param(
            lambda: _two_events().with_columns(evidence=pl.lit("sha256:" + "c4" * 32)),
            "model.field.unknown",
            {"model": RECORD_FRAME, "field": "evidence"},
            id="evidence-column",
        ),
    ],
)
def test_record_frame_refuses_an_unusable_frame_before_any_change(tmp_path, build, code, context):
    archive, before = _saved_rule_archive(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.record_frame(build())
    assert _code(excinfo) == code
    assert {key: excinfo.value.context[key] for key in context} == context
    if code == "model.field.missing":
        # A missing value names only its model and field; a row's refusal adds ``rows``.
        assert excinfo.value.context.keys() - {"rows"} == context.keys()
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == before


LOSS = ("loss", "A primary metric moved in the harmful direction.")
INCONCLUSIVE = (
    "inconclusive",
    "The run's decision plan did not reach a decision: a primary metric showed no clear effect "
    "or a guardrail was not cleared.",
)


@pytest.mark.parametrize(
    ("status", "codes", "outcome"),
    [
        ("block", ("decision.primary.direction_not_established",), "inconclusive"),
        ("block", ("integrity.unknown",), None),
        ("not_evaluated", ("decision.primary.not_evaluated",), None),
        ("not_evaluated", ("decision.guardrail.not_evaluated",), None),
        ("block", ("decision.primary.not_rejected", "decision.future_code"), None),
    ],
)
def test_codes_no_saved_run_gives_today_derive_as_the_spec_table_says(status, codes, outcome):
    # Private on purpose: no public run yields these verdicts, and an unknown future code
    # must never become a decision.
    from increment.decide.evaluator import ProgramVerdict
    from increment.portfolio._archive_history import _derived_outcome

    derived = _derived_outcome(ProgramVerdict(status, codes))
    assert (None if derived is None else derived[0]) == outcome


@pytest.mark.integration
@pytest.mark.parametrize(
    ("run_options", "expected"),
    [
        pytest.param({"effects": {"value": -1.0}}, LOSS, id="adverse-primary"),
        pytest.param(
            {"effects": {"value": -1.0, "second": 0.0}, "primary": ("value", "second")},
            LOSS,
            id="adverse-beside-null-primary",
        ),
        pytest.param({"effects": {"value": 0.0}}, INCONCLUSIVE, id="null-primary"),
        pytest.param({"effects": {"guard": 1.0}}, INCONCLUSIVE, id="guardrail-not-cleared"),
        pytest.param(
            {"effects": {"value": -1.0}, "allocation": {"control": 0.99, "treatment": 0.01}},
            None,
            id="failed-sample-ratio-check",
        ),
        pytest.param({"directions": {"value": None}}, None, id="primary-without-direction"),
    ],
)
def test_decision_roster_derives_the_outcome_the_spec_table_gives(tmp_path, run_options, expected):
    store = ParquetResultsStore(tmp_path / "runs")
    archive, _ = _archive_with_run(tmp_path, store, **run_options)
    entry = next(
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    derived = tuple((decision.outcome, decision.reason) for decision in entry.decisions)
    assert derived == (() if expected is None else (expected,))


class _NoReads:
    def open_run(self, *args, **kwargs):
        raise AssertionError("this roster must not read a run")


def _no_reads() -> ResultsStore:
    return cast(ResultsStore, _NoReads())


def _planned_run(
    store,
    experiment_id="exp",
    *,
    effects=None,
    primary="value",
    directions=None,
    allocation=None,
    third_arm=False,
    run_id=None,
):
    """A saved four-units-per-arm run.

    ``effects`` shifts treatment per metric; ``allocation`` replaces the even split, and
    ``False`` declares none.
    """
    from increment import AnalysisPlan, ExperimentMetric, Randomized

    effects = {"value": 1.0, "guard": 0.0} | (effects or {})
    directions: dict[str, Any] = {"guard": "decrease"} | (directions or {})
    noise = [0.0, 0.01, -0.01, 0.0]
    level = {"guard": 10.0}
    arms = ["control"] * 4 + ["treatment"] * 4
    columns = {
        metric: [level.get(metric, 1.0) + e for e in noise]
        + [level.get(metric, 1.0) + effect + e for e in noise]
        for metric, effect in effects.items()
    }
    even = {"control": 0.5, "treatment": 0.5}
    if third_arm:
        arms += ["other"] * 4
        for metric, values in columns.items():
            values += [level.get(metric, 0.0) + e for e in noise]
        even = {"control": 1 / 3, "treatment": 1 / 3, "other": 1 / 3}
    allocation = even if allocation is None else allocation
    design = (
        Randomized(control_group="control")
        if allocation is False
        else Randomized(
            control_group="control", allocation=allocation, allocation_scheme="independent"
        )
    )
    plan = AnalysisPlan(
        primary=primary, guardrails=[ExperimentMetric(metric="guard", margin_abs=0.5)]
    )

    experiment, reader = from_frame(
        pd.DataFrame(
            {"unit": [f"{experiment_id}-{i}" for i in range(len(arms))], "arm": arms} | columns
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=design,
        metrics=[
            MetricSpec(
                name=metric, type="mean", preferred_direction=directions.get(metric, "increase")
            )
            for metric in effects
        ],
        plan=plan,
        experiment_id=experiment_id,
    )
    with reader:
        saved_run = run(experiment, reader, run_id=run_id).run
    return _save_at(store, saved_run, SAVED_AT)[0].run


def _archive_with_run(tmp_path, store, *, experiment_id="exp", backfilled=False, **run_options):
    archive = _rule_archive(tmp_path)
    _register(
        archive,
        experiment_id,
        control="control",
        treatment="treatment",
        registered_at=LATER - DAY if backfilled else REGISTERED,
        backfilled=backfilled,
    )
    saved_run = _planned_run(store, experiment_id, **run_options)
    archive.add_run(store, saved_run, pinned_at=BASE + 2 * DAY)
    return archive, saved_run


@pytest.mark.integration
def test_decision_roster_does_not_derive_from_a_different_control_cell(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _rule_archive(tmp_path)
    _register(archive, "exp", control="control", treatment="treatment")
    source_run = _planned_run(store, "exp")
    original = next(
        cell
        for cell in source_run.cells
        if cell.identity.key.method_role == "decision"
        and cell.identity.key.metric == "value"
        and cell.identity.key.group_id == "treatment"
    )
    comparison_keys = tuple(
        original.identity.key.model_copy(
            update={
                "kind": "contrast",
                "group_id": None,
                "control_group": control,
                "treatment_group": "treatment",
                "aggregation": "sum",
                "value_scale": "absolute",
            }
        )
        for control in ("control", "other")
    )
    replacement_run_id = source_run.run_id + "-mismatched-control"
    cells = tuple(
        replace(cell, provenance=replace(cell.provenance, run_id=replacement_run_id))
        for cell in source_run.cells
    )
    added_cells = tuple(
        replace(
            original,
            identity=original.identity.model_copy(update={"key": key}),
            provenance=replace(original.provenance, run_id=replacement_run_id),
        )
        for key in comparison_keys
    )
    cells = (*cells, *added_cells)
    metadata = source_run.metadata
    assert metadata is not None
    snapshot_id = original.identity.source_snapshot_id
    assert snapshot_id is not None
    source_scopes = {
        snapshot: source.model_copy(
            update={
                "cells": tuple(sorted((*source.cells, *comparison_keys), key=cell_order)),
                "decision_cells": tuple(
                    sorted((*source.decision_cells, *comparison_keys), key=cell_order)
                ),
            }
        )
        if snapshot == snapshot_id
        else source
        for snapshot, source in metadata.scope.by_source.items()
    }
    scope = metadata.scope.model_copy(
        update={
            "cells": tuple(sorted((*metadata.scope.cells, *comparison_keys), key=cell_order)),
            "decision_cells": tuple(
                sorted((*metadata.scope.decision_cells, *comparison_keys), key=cell_order)
            ),
            "families": tuple(
                family.model_copy(
                    update={
                        "members": tuple(
                            sorted((*family.members, *comparison_keys), key=cell_order)
                        )
                    }
                )
                if family.source_snapshot_id == snapshot_id
                and original.identity.key in family.members
                else family
                for family in metadata.scope.families
            ),
            "by_source": source_scopes,
        }
    )
    source_record = next(
        record
        for record in metadata.cells
        if record.source_snapshot_id == snapshot_id and record.cell == original.identity.key
    )
    metadata = metadata.model_copy(
        update={
            "cells": tuple(
                sorted(
                    (
                        *metadata.cells,
                        *(
                            source_record.model_copy(update={"cell": key})
                            for key in comparison_keys
                        ),
                    ),
                    key=lambda record: (
                        0 if record.cell.analysis_population == "assigned" else 1,
                        record.source_snapshot_id,
                        cell_order(record.cell),
                    ),
                )
            ),
            "scope": scope,
            "run_id": replacement_run_id,
        }
    )
    scope_hashes = dict(source_run.cell_scope_hashes)
    for cell in added_cells:
        scope_hashes[cell.identity.hash()] = scope_hashes[original.identity.hash()]
    changed_run = replace(
        source_run,
        run_id=replacement_run_id,
        cells=cells,
        expected_roster=tuple(cell.identity for cell in cells),
        cell_scope_hashes=tuple(
            (cell.identity.hash(), scope_hashes[cell.identity.hash()]) for cell in cells
        ),
        metadata=metadata,
        _stored_metadata_sha256=None,
        _normalized_metadata_sha256=None,
    )
    store.put(changed_run)
    archive.add_run(store, changed_run, pinned_at=BASE + 2 * DAY)

    (entry,) = (
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    assert entry.decision_derived_from is None
    assert summarize_decisions((entry,), as_of=LATER).rows[0].status == "missing"


@pytest.mark.integration
def test_decision_roster_evaluates_a_contrast_naming_the_registered_control(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _rule_archive(tmp_path)
    _register(archive, "exp", control="control", treatment="treatment")
    source_run = _planned_run(store, "exp")
    run_id = source_run.run_id + "-explicit-control"
    # Every decision cell names the registered control; the source roster names another.
    keys = {
        cell.identity.key: cell.identity.key.model_copy(
            update={
                "kind": "contrast",
                "group_id": None,
                "control_group": "control",
                "treatment_group": "treatment",
                "aggregation": "sum",
                "value_scale": "absolute",
            }
        )
        for cell in source_run.cells
    }
    cells = tuple(
        replace(
            cell,
            identity=cell.identity.model_copy(update={"key": keys[cell.identity.key]}),
            provenance=replace(cell.provenance, run_id=run_id),
        )
        for cell in source_run.cells
    )
    metadata = source_run.metadata
    assert metadata is not None

    def contrasts(members):
        return tuple(sorted((keys[key] for key in members), key=cell_order))

    scope = metadata.scope.model_copy(
        update={
            "cells": contrasts(metadata.scope.cells),
            "decision_cells": contrasts(metadata.scope.decision_cells),
            "families": tuple(
                family.model_copy(update={"members": contrasts(family.members)})
                for family in metadata.scope.families
            ),
            "by_source": {
                snapshot: source.model_copy(
                    update={
                        "cells": contrasts(source.cells),
                        "decision_cells": contrasts(source.decision_cells),
                        "rosters": tuple(
                            roster.model_copy(update={"control_group": "other"})
                            for roster in source.rosters
                        ),
                    }
                )
                for snapshot, source in metadata.scope.by_source.items()
            },
        }
    )
    metadata = metadata.model_copy(
        update={
            "cells": tuple(
                record.model_copy(update={"cell": keys[record.cell]}) for record in metadata.cells
            ),
            "scope": scope,
            "run_id": run_id,
        }
    )
    scope_hashes = dict(source_run.cell_scope_hashes)
    changed_run = replace(
        source_run,
        run_id=run_id,
        cells=cells,
        expected_roster=tuple(cell.identity for cell in cells),
        cell_scope_hashes=tuple(
            (changed.identity.hash(), scope_hashes[cell.identity.hash()])
            for changed, cell in zip(cells, source_run.cells, strict=True)
        ),
        metadata=metadata,
        _stored_metadata_sha256=None,
        _normalized_metadata_sha256=None,
    )
    store.put(changed_run)
    archive.add_run(store, changed_run, pinned_at=BASE + 2 * DAY)

    # The arms match, so the run's decision plan evaluates the contrasts; a mismatch would
    # skip derivation silently. These hand-built contrasts carry no result, which it refuses.
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.decision_roster(store, "checkout")
    assert (_code(excinfo), excinfo.value.context["run_id"]) == (
        "store.decision.reference_invalid",
        run_id,
    )


def test_decision_roster_derives_from_the_run_on_record(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive, saved_run = _archive_with_run(tmp_path, store)

    (entry,) = (
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    (decision,) = entry.decisions
    assert (decision.outcome, decision.reason) == (
        "win",
        "The run's decision plan passed: the primary metrics improved and every guardrail was cleared.",
    )
    assert (decision.rule_id, decision.rule_version) == ("checkout-ship", "1")
    assert decision.occurred_at == decision.available_at == BASE + 2 * DAY
    assert decision.evidence[0].digest == "sha256:" + saved_run.decision_plan.registration_hash
    assert (
        decision.evidence[0].occurred_at
        == decision.evidence[0].available_at
        == saved_run.committed_at
    )
    assert entry.decision_derived_from == saved_run.run_id
    rows = {row.status for row in summarize_decisions((entry,), as_of=BASE + 2 * DAY - SECOND).rows}
    assert rows == {"missing"}
    assert summarize_decisions((entry,), as_of=BASE + 2 * DAY).rows[0].status == "win"


@pytest.mark.integration
def test_recorded_decision_overrides_the_derived_one(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive, _ = _archive_with_run(tmp_path, store)
    recorded = TerminalDecision(
        outcome="loss",
        rule_id="checkout-ship",
        rule_version="1",
        occurred_at=BASE + 3 * DAY,
        available_at=BASE + 3 * DAY,
        reason="declared loss",
    )
    archive.record("exp", recorded)
    entry = next(
        item
        for item in archive.decision_roster(_no_reads(), "checkout")
        if item.experiment_id == "exp"
    )
    assert entry.decisions == (recorded,)
    assert entry.decision_derived_from is None
    archive.remove_event("exp", recorded)
    entry = next(
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    assert entry.decisions[0].outcome == "win"
    assert entry.decision_derived_from is not None


@pytest.mark.integration
@pytest.mark.parametrize(
    "run_options",
    [{"allocation": False}, {"third_arm": True}],
)
def test_no_decision_is_derived_without_valid_allocated_registered_arms(tmp_path, run_options):
    store = ParquetResultsStore(tmp_path / "runs")
    archive, _ = _archive_with_run(tmp_path, store, **run_options)
    entry = next(
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    assert entry.decisions == ()
    assert summarize_decisions((entry,), as_of=LATER).rows[0].status == "missing"


@pytest.mark.integration
@pytest.mark.parametrize("case", ["rule", "registration", "backfilled"])
def test_derived_decision_is_dated_when_the_ledger_admits_it(tmp_path, case):
    store = ParquetResultsStore(tmp_path / "runs")
    archive, _ = _archive_with_run(tmp_path, store, backfilled=case == "backfilled")
    expected = BASE + 2 * DAY
    if case == "rule":
        expected = BASE + 3 * DAY
        _add_program(archive, replace=True, **(RULE | {"rule_available_at": expected}))
    elif case == "registration":
        expected = BASE + 4 * DAY
        _register(
            archive,
            "exp",
            replace=True,
            control="control",
            treatment="treatment",
            registration_available_at=expected,
        )

    entry = next(
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    assert entry.decisions[0].occurred_at == entry.decisions[0].available_at == expected
    assert summarize_decisions((entry,), as_of=LATER).rows[0].status == "win"


@pytest.mark.integration
def test_recorded_stop_and_integrity_finding_suppress_derivation(tmp_path):
    for subdir, event, expected in (
        (
            "stop",
            ExperimentStop(
                reason="cancelled", occurred_at=BASE + 3 * DAY, available_at=BASE + 3 * DAY
            ),
            "stopped",
        ),
        (
            "finding",
            IntegrityFinding(
                reason="invalid assignment", occurred_at=BASE + 3 * DAY, available_at=BASE + 3 * DAY
            ),
            "missing",
        ),
    ):
        case_path = tmp_path / subdir
        case_path.mkdir()
        archive, _ = _archive_with_run(case_path, ParquetResultsStore(case_path / "runs"))
        archive.record("exp", event)
        entry = next(
            item
            for item in archive.decision_roster(_no_reads(), "checkout")
            if item.experiment_id == "exp"
        )
        assert entry.decisions == ()
        assert summarize_decisions((entry,), as_of=LATER).rows[0].status == expected


@pytest.mark.integration
def test_damaged_run_refuses_derivation_until_a_decision_is_recorded(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive, _ = _archive_with_run(tmp_path, store)

    class _DamagedHandle:
        def __init__(self, handle):
            self.run = handle.run
            self.handle = handle

        def envelope(self):
            envelope = self.handle.envelope()
            return replace(envelope, cells=envelope.cells[:-1])

    class _DamagedStore:
        def open_run(self, *args):
            return _DamagedHandle(store.open_run(*args))

    with pytest.raises(InvalidRequestError) as excinfo:
        archive.decision_roster(_DamagedStore(), "checkout")
    assert _code(excinfo) == "store.run.roster_mismatch"

    archive.record(
        "exp",
        TerminalDecision(
            outcome="win",
            rule_id="checkout-ship",
            rule_version="1",
            occurred_at=BASE + 3 * DAY,
            available_at=BASE + 3 * DAY,
        ),
    )
    entry = next(
        item
        for item in archive.decision_roster(_no_reads(), "checkout")
        if item.experiment_id == "exp"
    )
    assert entry.decisions[0].reason is None


@pytest.mark.integration
def test_switchback_run_without_a_decision_plan_stays_missing(tmp_path):
    from tests.test_readouts_switchback import _assignment, _frame

    frame = _frame().replace({"group": {"control": "off", "treatment": "on"}})
    store = ParquetResultsStore(tmp_path / "runs")
    experiment, reader = from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=Randomized(control_group="off", allocation={"off": 0.5, "on": 0.5}),
        assignment=_assignment(),
        experiment_id="exp",
    )
    # A saved switchback run keeps no decision plan; save it once, then again in the past.
    with reader:
        record = run(experiment, reader, results_store=ParquetResultsStore(tmp_path / "now")).run
    saved_run = _save_at(store, record, SAVED_AT)[0].run

    archive = _rule_archive(tmp_path)
    _register(archive, "exp", control="off", treatment="on")
    archive.add_run(store, saved_run, pinned_at=BASE + 2 * DAY)
    entry = next(
        item for item in archive.decision_roster(store, "checkout") if item.experiment_id == "exp"
    )
    assert entry.decisions == ()
    assert summarize_decisions((entry,), as_of=LATER).rows[0].status == "missing"


def _prior_archive(
    saved,
    *,
    training=("east", "north", "south"),
    holdout=("west",),
    arms=None,
    registered=("east", "north", "south", "west", "central"),
):
    archive = ExperimentArchive.create(saved.root / "prior-archive.json")
    _add_program(archive, **RULE)
    for eid in registered:
        enrollment = (
            REGISTERED + DAY
            if eid in training
            else BASE + 11 * DAY
            if eid in holdout
            else BASE + 20 * DAY
        )
        changes = {"enrollment_start": enrollment}
        if arms and eid in arms:
            changes.update(control=arms[eid][0], treatment=arms[eid][1])
        _register(archive, eid, **changes)
    for index, eid in enumerate(training):
        if not (arms and eid in arms):
            _pin(archive, saved, eid, BASE + (index + 1) * DAY)
    return archive


def _history(archive, *, training=("east", "north", "south"), holdout=("west",), cutoff=None):
    cutoff = BASE + 10 * DAY if cutoff is None else cutoff
    common = {
        "metric": "revenue",
        "model": "exchangeable",
        "scale": "difference",
        "selection": "outcome_independent",
        "inclusion_rule": "pre-registered cohort",
    }
    training_roster = archive.replication_set("checkout-v1", experiments=training, **common)
    holdout_roster = archive.replication_set(
        "checkout-v1",
        experiments=holdout,
        new_setting_independent_draw=True,
        **common,
    )
    target = archive.replication_set("checkout-v1", experiments=("central",), **common).members[0]
    return History(
        training=Cohort(training_roster, REGISTERED),
        holdout=Cohort(holdout_roster, REGISTERED),
        target=target,
        cutoff=cutoff,
        frozen_at=cutoff,
    )


def _header(history):
    return PriorHeader(history, Baseline(1.0, "pre-registered", REGISTERED), "increase", 0.0)


@pytest.mark.integration
def test_frozen_prior_ignores_later_archive_changes(saved):
    training = ("east", "north", "west")
    archive = _prior_archive(
        saved,
        training=training,
        holdout=("south",),
        arms={"west": ("legacy", "fast")},
    )
    archive.add_run(saved.store, saved.runs["west-arms"], pinned_at=BASE + 3 * DAY)
    history = _history(archive, training=training, holdout=("south",))
    frozen = archive.fit_prior(saved.store, _header(history))
    archive.remove_run("west", at=BASE + 12 * DAY, note="wrong arms")
    _register(archive, "west", replace=True)
    archive.add_run(
        saved.store,
        saved.runs["west"],
        paired=saved.paired["west"],
        pinned_at=BASE + 13 * DAY,
    )
    archive.remove_run("east", at=BASE + 14 * DAY, note="rerun")
    archive.exclude("east", reason="retired market", at=BASE + 15 * DAY)
    archive.save()
    refit = ExperimentArchive.open(saved.root / "prior-archive.json").fit_prior(
        saved.store, _header(history)
    )
    assert (refit.identity, refit.training_pins) == (frozen.identity, frozen.training_pins)


@pytest.mark.integration
def test_prior_refuses_before_reading(saved):
    archive = _prior_archive(saved)
    history = _history(archive)
    header = _header(history)
    missing = _prior_archive(
        saved, training=("east", "north"), registered=("east", "north", "west", "central")
    )
    with pytest.raises(CodedError) as error:
        missing.fit_prior(_no_reads(), header)
    assert _code(error) == "portfolio.archive.missing_entry"
    assert error.value.context["model"] == "ExperimentArchive.fit_prior"

    east = history.training.roster.members[0]
    changed = east.model_copy(update={"evidence_available_at": BASE + 5 * DAY})
    roster = history.training.roster.model_copy(
        update={"members": (changed, *history.training.roster.members[1:])}
    )
    late_history = replace(history, training=replace(history.training, roster=roster))
    late_header = _header(late_history)
    with pytest.raises(CodedError) as error:
        archive.fit_prior(_no_reads(), late_header)
    assert _code(error) == "portfolio.historical_prior.chronology"
    with pytest.raises(CodedError) as error:
        fit_historical_prior(
            late_header,
            {
                east.experiment_id: PinnedRun(
                    saved.runs[east.experiment_id],
                    saved.runs[east.experiment_id].manifest_hash,
                    BASE + DAY,
                )
            },
        )
    assert _code(error) == "portfolio.historical_prior.chronology"

    frozen = archive.fit_prior(saved.store, header)
    evaluation = archive.evaluate_prior(
        saved.store, frozen, expected_identity=frozen.identity, evaluated_at=BASE + 15 * DAY
    )
    for evaluated_at, expected in (
        (BASE + 15 * DAY, "synthesis.identity_conflict"),
        ((BASE + 15 * DAY).replace(tzinfo=None), "portfolio.historical_prior.chronology"),
        (BASE + 9 * DAY, "portfolio.historical_prior.chronology"),
    ):
        with pytest.raises(CodedError) as error:
            archive.evaluate_prior(
                _no_reads(),
                frozen,
                expected_identity="sha256:" + "0" * 64
                if expected == "synthesis.identity_conflict"
                else frozen.identity,
                evaluated_at=evaluated_at,
            )
        assert _code(error) == expected
    with pytest.raises(CodedError) as error:
        archive.update_prior(
            _no_reads(),
            evaluation,
            expected_identity=evaluation.identity,
            updated_at=BASE + 16 * DAY,
        )
    assert _code(error) == "synthesis.unsupported_evidence"


@pytest.mark.integration
def test_update_prior_reads_the_target_at_the_update_time(saved):
    archive = _prior_archive(saved)
    frozen = archive.fit_prior(saved.store, _header(_history(archive)))
    evaluation = archive.evaluate_prior(
        saved.store, frozen, expected_identity=frozen.identity, evaluated_at=BASE + 15 * DAY
    )
    # Only the evaluation time must precede the target's start; the update time, once
    # the target started, is the deadline for its run.
    qualified = replace(evaluation, failures=())
    update = archive.update_prior(
        _no_reads(), qualified, expected_identity=qualified.identity, updated_at=BASE + 20 * DAY
    )
    assert update.target.reason.code == "synthesis.incomplete_roster"


@pytest.mark.integration
def test_holdout_uses_the_evaluation_time(saved):
    archive = _prior_archive(saved)
    archive.add_run(saved.store, saved.runs["west-late"], pinned_at=BASE + 12 * DAY)
    history = _history(archive)
    frozen = archive.fit_prior(saved.store, _header(history))
    evaluation = archive.evaluate_prior(
        saved.store, frozen, expected_identity=frozen.identity, evaluated_at=BASE + 15 * DAY
    )
    assert evaluation.holdout_pins == (
        ("west", saved.runs["west-late"].manifest_hash, BASE + 12 * DAY),
    )
    early = archive.evaluate_prior(
        saved.store, frozen, expected_identity=frozen.identity, evaluated_at=BASE + 11 * DAY
    )
    assert early.holdout_pins == ()
    assert "holdout_incomplete" in early.failures


def _overlapping_file(saved):
    """A version 1 file whose east run was removed after its rerun was pinned."""
    path = saved.root / "overlap.json"
    data = json.loads(FIXTURE.read_text())
    data["experiments"]["south"] = {
        key: value for key, value in _entry_file("south").items() if key not in ENTRY_V2_DEFAULTS
    }
    east = data["experiments"]["east"]
    east["removed_runs"] = [
        dict(
            _row(saved.runs["east"]),
            pinned_at=_utc(BASE),
            removed_at=_utc(BASE + 5 * DAY),
            note="rerun",
        )
    ]
    east["run"] = dict(_row(saved.runs["east-rerun"]), pinned_at=_utc(BASE + 2 * DAY))
    path.write_text(_canonical(data))
    return path


@pytest.mark.integration
def test_prior_refuses_two_runs_on_record_at_the_deadline(saved):
    archive = ExperimentArchive.open(_overlapping_file(saved))
    history = _history(_prior_archive(saved), cutoff=BASE + 3 * DAY)
    with pytest.raises(CodedError) as error:
        archive.fit_prior(_no_reads(), _header(history))
    assert _code(error) == "portfolio.program.duplicate_archive"
    assert set(error.value.context) == {"experiment_id", "reason"}
    earlier = _history(_prior_archive(saved), cutoff=BASE + DAY)
    frozen = archive.fit_prior(saved.store, _header(earlier))
    assert frozen.training_pins[0] == ("east", saved.runs["east"].manifest_hash, BASE)


# The program report. Expected values follow the report's Building table and the
# hand-built path of the learn-across guide, never the archive's own output.
C = BASE + 5 * DAY
DECIDED = BASE + 3 * DAY
WEST_STOP = "partner withdrew"
NEW_YORK = ZoneInfo("America/New_York")


def _report(archive, store, cutoff=C, **changes):
    arguments = {"metric": "revenue", "cutoff": cutoff, "selection": "outcome_independent"}
    return archive.program_report(store, "checkout", **(arguments | changes))


def _report_archive(saved, *, pinned=MARKETS, program_of=None, **west):
    """The four markets under ``RULE``, each in ``pinned`` pinned at BASE + 1 day."""
    program_of = {} if program_of is None else program_of
    archive = ExperimentArchive.create(saved.root / "archive.json")
    for name in sorted({"checkout-v1", *program_of.values()}):
        _add_program(archive, name, **RULE)
    for eid in MARKETS:
        changes = west if eid == "west" else {}
        _register(archive, eid, program=program_of.get(eid, "checkout-v1"), **changes)
    for eid in pinned:
        _pin(archive, saved, eid, BASE + DAY)
    return archive


def _decided_archive(saved, **changes):
    """East won, north lost, south was inconclusive and west stopped, all at DECIDED."""
    archive = _report_archive(saved, **changes)
    for eid, outcome in zip(MARKETS[:3], ("win", "loss", "inconclusive"), strict=True):
        archive.record(eid, _decision(DECIDED, outcome))
    archive.record("west", _stop(DECIDED, reason=WEST_STOP))
    return archive


def _hand_entry(eid, **facts):
    return PortfolioExperiment(
        experiment_id=eid,
        intervention_class="checkout",
        registered_at=REGISTERED,
        registration_available_at=REGISTERED,
        rule_id="checkout-ship",
        rule_version="1",
        **facts,
    )


HAND_ROSTER = (
    _hand_entry("east", decisions=(_decision(DECIDED, "win"),)),
    _hand_entry("north", decisions=(_decision(DECIDED, "loss"),)),
    _hand_entry("south", decisions=(_decision(DECIDED, "inconclusive"),)),
    _hand_entry("west", stops=(_stop(DECIDED, reason=WEST_STOP),)),
)


def _available(eid, saved_run, pinned_at=BASE + DAY):
    return TrialAvailability(
        experiment_id=eid,
        available_at=pinned_at,
        pinned_at=pinned_at,
        manifest_hash=saved_run.manifest_hash,
        run=saved_run,
    )


def _file_entries(saved):
    """The dated entries the guide builds by hand, read from the saved file's run rows."""
    entries = []
    for eid, entry in sorted(_saved_experiments(saved).items()):
        pinned_at = datetime.fromisoformat(entry["run"]["pinned_at"])
        entries.append(
            TrialAvailability(
                experiment_id=eid,
                available_at=pinned_at,
                pinned_at=pinned_at,
                manifest_hash=entry["run"]["manifest_hash"],
                run=saved.runs[eid],
            )
        )
    return entries


def _rows(report):
    return {row.experiment_id: row for row in report.rows}


def _decision_rows(report):
    return {row.experiment_id: row for row in report.decisions.rows}


class _RefusesRun:
    """A store that fails the test if it opens one run."""

    def __init__(self, store, run_id):
        self._store, self._run_id = store, run_id

    def open_run(self, experiment_id, analysis_spec_hash, run_id=None):
        assert run_id != self._run_id, f"run {run_id} must not be read"
        return self._store.open_run(experiment_id, analysis_spec_hash, run_id)


@pytest.mark.integration
def test_archive_program_report_equals_the_hand_built_report(saved):
    report = _report(_decided_archive(saved), saved.store)
    corpus = EvidenceCorpus(
        trials=tuple(_trial(eid, saved.runs[eid], saved.paired[eid]) for eid in MARKETS),
        selection="outcome_independent",
    )
    expected = summarize_program(
        HAND_ROSTER,
        corpus,
        cutoff=C,
        archives=[_available(eid, saved.runs[eid]) for eid in MARKETS],
        metric="revenue",
    )
    assert report == expected
    assert report.n_observed == 4


@pytest.mark.integration
def test_program_report_passes_replications_through(saved):
    archive = _decided_archive(saved)
    declared = ReplicationComparison(
        original_experiment_id="east",
        original_cell_hash="sha256:not-a-cell",
        replication_experiment_id="north",
        replication_metric="revenue",
        replication_control="control",
        replication_treatment="treatment",
        expected_sign="positive",
        available_at=REGISTERED - DAY,
    )
    corpus = EvidenceCorpus(
        trials=tuple(_trial(eid, saved.runs[eid], saved.paired[eid]) for eid in MARKETS),
        selection="outcome_independent",
    )
    expected = summarize_program(
        HAND_ROSTER,
        corpus,
        cutoff=C,
        archives=[_available(eid, saved.runs[eid]) for eid in MARKETS],
        metric="revenue",
        replications=(declared,),
    )
    report = _report(archive, saved.store, replications=(declared,))
    assert report == expected
    (result,) = report.replications
    assert result.declaration == declared


@pytest.mark.integration
def test_program_report_resolves_runs_like_corpus(saved):
    archive = _decided_archive(saved)
    archive.save()
    entries = _file_entries(saved)
    roster = archive.decision_roster(saved.store, "checkout")
    current = _corpus(archive, saved.store)
    expected = summarize_program(roster, current, cutoff=C, archives=entries, metric="revenue")
    assert _report(archive, saved.store) == expected

    archive.remove_run("east", at=BASE + 6 * DAY, note="rerun")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=BASE + 7 * DAY)
    as_of = _corpus(archive, saved.store, as_of=C)
    expected = summarize_program(roster, as_of, cutoff=C, archives=entries, metric="revenue")
    assert _report(archive, saved.store) == expected


@pytest.mark.integration
def test_program_report_reads_the_archive_as_of_the_cutoff(saved):
    archive = _decided_archive(saved, pinned=("east", "north", "south"))
    _register(archive, "central")
    archive.remove_run("east", at=BASE + 6 * DAY, note="rerun")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=BASE + 7 * DAY)
    archive.remove_run("north", at=BASE + 6 * DAY, note="retired")
    archive.exclude("north", reason="retired market", at=BASE + 7 * DAY)
    archive.remove_run("south", at=BASE + 4 * DAY, note="wrong window")

    rows = _rows(_report(archive, saved.store))
    assert rows["east"].pinned_at == BASE + DAY
    assert rows["east"].captured_at == saved.runs["east"].captured_at
    assert rows["north"].status == "observed"
    assert (rows["south"].reason_code, rows["south"].reason) == (
        "archive_unavailable",
        "wrong window",
    )
    assert rows["west"].reason_code == "archive_not_available"
    assert rows["central"].reason_code == "archive_not_available"
    assert all(row.reason_code != "trial_not_in_corpus" for row in rows.values())

    _register(
        archive,
        "central",
        replace=True,
        rule_id="checkout-ship",
        rule_version="2",
        rule_available_at=BASE + 6 * DAY,
    )
    assert "central" not in _rows(_report(archive, saved.store))


@pytest.mark.integration
def test_boundary_instants_in_both_builders(saved):
    archive = _prior_archive(saved)
    history = _history(archive)
    c = history.cutoff
    archive.remove_run("east", at=BASE + 2 * DAY, note="first")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=c)
    archive.remove_run("north", at=c, note="retired")
    archive.remove_run("south", at=c, note="retired")
    archive.exclude("south", reason="retired market", at=c)

    report = _report(archive, _RefusesRun(saved.store, saved.runs["east-rerun"].run_id), c)
    rows = _rows(report)
    assert (rows["east"].reason_code, rows["east"].reason) == ("archive_unavailable", "first")
    assert rows["north"].status == "observed"
    assert rows["south"].status == "observed"
    south = _decision_rows(report)["south"]
    assert (south.status, south.reason) == ("stopped", "retired market")

    frozen = archive.fit_prior(saved.store, _header(history))
    pins = {eid: (manifest, at) for eid, manifest, at in frozen.training_pins}
    assert pins["east"] == (saved.runs["east-rerun"].manifest_hash, c)
    assert "north" not in pins
    assert "south" not in pins


def _track(archive, saved, **changes):
    return archive.track_record("checkout-v1", store=saved.store, **changes)


def _included(record):
    return {
        line.experiment_id: line.estimate
        for line in record.experiments
        if line.status == "included"
    }


@pytest.mark.integration
def test_a_past_record_does_not_change_when_later_facts_arrive(saved):
    archive = _decided_archive(saved)
    _register(archive, "central", registration_available_at=BASE + 6 * DAY)
    before = _track(archive, saved, as_of=C)
    archive.remove_run("east", at=BASE + 6 * DAY, note="rerun")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=BASE + 7 * DAY)
    archive.record("central", _decision(BASE + 6 * DAY + MINUTE, "loss"))
    launch = BASE + 6 * DAY
    archive.record("north", DeploymentEvent(occurred_at=launch, available_at=launch, launched=True))
    archive.remove_run("south", at=BASE + 6 * DAY, note="wrong window")
    archive.exclude("central", reason="canceled before launch", at=BASE + 7 * DAY)

    assert _track(archive, saved, as_of=C) == before
    now = _track(archive, saved)
    assert now != before
    assert sorted(_included(now)) == ["east", "north", "west"]
    assert (before.decisions.n_launched, now.decisions.n_launched) == (0, 1)
    lines = {line.experiment_id: line for line in now.experiments}
    assert (lines["north"].launch, lines["north"].launch_date) == ("launched", launch)


@pytest.mark.integration
def test_a_past_record_uses_a_backfilled_run_from_its_pinned_date(saved):
    archive = _report_archive(saved, pinned=("east",))
    archive.add_run(saved.store, saved.runs["north"], paired=saved.paired["north"])
    lines = {line.experiment_id: line for line in _track(archive, saved, as_of=C).experiments}
    assert lines["east"].status == "included"
    north = lines["north"]
    assert north.status == "left_out" and north.reason is not None
    assert north.reason.code == "run_not_added"


@pytest.mark.integration
def test_a_past_record_agrees_with_program_report_at_the_same_cutoff(saved):
    archive = _decided_archive(saved)
    archive.remove_run("east", at=BASE + 6 * DAY, note="rerun")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=BASE + 7 * DAY)
    archive.remove_run("south", at=BASE + 4 * DAY, note="wrong window")
    report = _report(archive, saved.store)
    record = _track(archive, saved, as_of=C)
    assert record.decisions == report.decisions
    observed = {row.experiment_id: row.estimate for row in report.rows if row.status == "observed"}
    assert sorted(observed) == ["east", "north", "west"]
    assert _included(record) == pytest.approx(observed, rel=1e-12)


@pytest.mark.integration
def test_program_report_spans_every_program_of_the_class(saved):
    program_of = {"south": "checkout-v2", "west": "checkout-v2"}
    archive = _decided_archive(saved, program_of=program_of)
    corpora = [
        archive.corpus(saved.store, name, selection="outcome_independent")
        for name in ("checkout-v1", "checkout-v2")
    ]
    trials = sorted(
        (trial for corpus in corpora for trial in corpus.trials),
        key=lambda trial: trial.registration.experiment_id,
    )
    expected = summarize_program(
        HAND_ROSTER,
        EvidenceCorpus(trials=tuple(trials), selection="outcome_independent"),
        cutoff=C,
        archives=[_available(eid, saved.runs[eid]) for eid in MARKETS],
        metric="revenue",
    )
    report = _report(archive, saved.store)
    assert report == expected
    assert all(row.reason_code != "trial_not_in_corpus" for row in report.rows)


@pytest.mark.integration
def test_selection_claim_is_checked_at_the_cutoff(saved):
    archive = _report_archive(saved)
    archive.remove_run("east", at=BASE + 2 * DAY, note="window misconfigured")
    archive.exclude("east", reason="retired market", at=BASE + 3 * DAY)
    with pytest.raises(CodedError) as error:
        _report(archive, _no_reads())
    assert _code(error) == "portfolio.archive.outcome_dependent_exclusion"
    assert _rows(_report(archive, saved.store, BASE + 3 * DAY))["east"].reason_code == (
        "archive_unavailable"
    )
    selected = _report(archive, saved.store, selection="outcome_selected")
    assert {row.reason_code for row in selected.rows} == {"outcome_selected"}


@pytest.mark.integration
def test_corrected_arms_refuse_cutoffs_where_the_removed_run_is_on_record(saved):
    archive = _report_archive(
        saved, pinned=("east", "north", "south"), control="legacy", treatment="fast"
    )
    _pin(archive, saved, "west-arms", BASE + DAY)
    archive.remove_run("west", at=BASE + 2 * DAY, note="saved with the old arms")
    _register(archive, "west", replace=True)
    _pin(archive, saved, "west", BASE + 3 * DAY)
    with pytest.raises(CodedError) as error:
        _report(archive, saved.store, BASE + 2 * DAY)
    assert _code(error) == "portfolio.corpus.run_mismatch"
    assert error.value.context["experiment_id"] == "west"
    assert (BASE + 2 * DAY).isoformat() in str(error.value.context["reason"])
    assert _rows(_report(archive, saved.store))["west"].pinned_at == BASE + 3 * DAY


@pytest.mark.integration
def test_program_report_refuses_an_overlap_at_the_cutoff(saved):
    archive = ExperimentArchive.open(_overlapping_file(saved))
    _add_program(archive, replace=True, **RULE)
    for build in (
        lambda: _report(archive, _no_reads(), BASE + 3 * DAY),
        lambda: _corpus(archive, _no_reads(), as_of=BASE + 3 * DAY),
    ):
        with pytest.raises(CodedError) as error:
            build()
        assert _code(error) == "portfolio.program.duplicate_archive"
        assert error.value.context["experiment_id"] == "east"
    report = _report(archive, saved.store, BASE + 6 * DAY)
    assert _rows(report)["east"].pinned_at == BASE + 2 * DAY


@pytest.mark.integration
def test_backfilled_runs_are_on_record_between_their_catalog_dates(saved):
    archive = _prior_archive(saved)
    archive.remove_run("east", at=BASE + 3 * DAY, note="rerun")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=BASE + 3 * DAY)
    for cutoff, pinned_at in (
        (BASE + 2 * DAY, BASE + DAY),
        (BASE + 3 * DAY, BASE + DAY),
        (BASE + 4 * DAY, BASE + 3 * DAY),
    ):
        assert _rows(_report(archive, saved.store, cutoff))["east"].pinned_at == pinned_at
    frozen = archive.fit_prior(saved.store, _header(_history(archive, cutoff=BASE + 3 * DAY)))
    pins = {eid: manifest for eid, manifest, _ in frozen.training_pins}
    assert pins["east"] == saved.runs["east-rerun"].manifest_hash


@pytest.mark.integration
def test_program_report_refuses_before_reading(saved):
    method = "ExperimentArchive.program_report"
    archive = _report_archive(
        saved, pinned=("east", "north", "south"), registration_available_at=BASE + 6 * DAY
    )
    _pin(archive, saved, "west", BASE + DAY)
    archive.remove_run("west", at=BASE + 2 * DAY, note="window misconfigured")
    archive.exclude("west", reason="retired market", at=BASE + 3 * DAY)

    with pytest.raises(CodedError) as error:
        _report(archive, _no_reads(), C.replace(tzinfo=None))
    assert _code(error) == "portfolio.event.invalid_chronology"
    assert error.value.context["event"] == "cutoff"
    with pytest.raises(CodedError) as error:
        archive.program_report(
            _no_reads(), "payments", metric="revenue", cutoff=C, selection="outcome_independent"
        )
    assert _code(error) == "portfolio.archive.missing_entry"
    assert error.value.context["model"] == method
    with pytest.raises(CodedError) as error:
        _report(archive, _no_reads(), metric="latency")
    assert _code(error) == "portfolio.archive.missing_entry"
    assert (error.value.context["model"], error.value.context["name"]) == (method, "latency")
    with pytest.raises(CodedError) as error:
        _report(archive, _no_reads(), BASE + 7 * DAY)
    assert _code(error) == "portfolio.archive.outcome_dependent_exclusion"

    # Neither a program lacking the metric nor an experiment without a rule counts
    # while its registration is not yet available.
    _add_program(archive, "checkout-v3", metrics={"latency": LATENCY})
    _register(archive, "late", program="checkout-v3", registered_at=C + SECOND)
    assert set(_rows(_report(archive, saved.store))) == {"east", "north", "south"}

    _add_program(archive, "checkout-v4")
    _register(archive, "edge", program="checkout-v4", registration_available_at=C)
    with pytest.raises(CodedError) as error:
        _report(archive, _no_reads())
    assert _code(error) == "portfolio.archive.missing_entry"
    assert (error.value.context["model"], error.value.context["name"]) == (method, "edge")


@pytest.mark.integration
def test_local_zone_cutoff_reports_like_utc(saved):
    archive = _report_archive(saved, pinned=("east", "north", "south"))
    local = C.astimezone(NEW_YORK)
    archive.add_run(saved.store, saved.runs["west"], paired=saved.paired["west"], pinned_at=local)
    report = _report(archive, saved.store, local)
    assert report == _report(archive, saved.store)
    assert _rows(report)["west"].reason_code == "archive_not_available"


@pytest.mark.integration
def test_corpus_as_of_reads_the_runs_on_record_then(saved):
    archive = _decided_archive(saved)
    archive.remove_run("east", at=BASE + 6 * DAY, note="rerun")
    archive.add_run(saved.store, saved.runs["east-rerun"], pinned_at=BASE + 7 * DAY)
    _register(archive, "central", registration_available_at=BASE + 6 * DAY)

    then = {
        trial.registration.experiment_id: trial
        for trial in _corpus(archive, saved.store, as_of=C).trials
    }
    assert tuple(then) == MARKETS
    assert then["east"].run_id == saved.runs["east"].run_id
    now = {
        trial.registration.experiment_id: trial for trial in _corpus(archive, saved.store).trials
    }
    assert now["east"].run_id == saved.runs["east-rerun"].run_id
    assert now["central"].unavailable_reason == "run_not_added"

    archive.remove_run("north", at=BASE + 2 * DAY, note="window misconfigured")
    archive.exclude("north", reason="retired market", at=BASE + 3 * DAY)
    with pytest.raises(CodedError) as error:
        _corpus(archive, _no_reads(), as_of=C)
    assert _code(error) == "portfolio.archive.outcome_dependent_exclusion"
    with pytest.raises(CodedError) as error:
        _corpus(archive, _no_reads(), as_of=C.replace(tzinfo=None))
    assert _code(error) == "portfolio.event.invalid_chronology"
    assert error.value.context["event"] == "cutoff"
    earlier = {
        trial.registration.experiment_id: trial
        for trial in _corpus(archive, saved.store, as_of=BASE + 3 * DAY).trials
    }
    assert earlier["north"].unavailable_reason == "run_not_added"


@pytest.mark.integration
def test_backfilled_experiment_is_reported_from_its_import(saved):
    archive = _decided_archive(saved)
    _register(archive, "central", registered_at=BASE + 8 * DAY, backfilled=True)
    experiment, reader = _market("central", EFFECTS[0])
    with reader:
        central = run(experiment, reader).run
    central = _save_at(saved.store, central, SAVED_AT)[0].run
    archive.add_run(saved.store, central, pinned_at=BASE + DAY)
    archive.record("central", _stop(BASE + 2 * DAY))

    before = _report(archive, saved.store)
    assert "central" not in _rows(before)
    assert "central" not in _decision_rows(before)
    after = _report(archive, saved.store, BASE + 9 * DAY)
    assert "central" in _rows(after)
    decision = _decision_rows(after)["central"]
    assert (decision.status, decision.backfilled) == ("stopped", True)


def _pilot_archive(tmp_path, *experiments):
    archive = ExperimentArchive.create(tmp_path / "pilot.json")
    archive.add_program(
        "pilot-v1",
        intervention_class="pilot",
        intervention="new pilot",
        comparator="current pilot",
        population="pilot accounts",
        observation_window="whole pilot",
        randomization_unit="unit",
        control="control",
        treatment="treatment",
        one_fixed_look=True,
        independent_units=True,
        metrics={"value": ArchivedMetric("mean value per unit", "value", untransformed=True)},
        **RULE,
    )
    for eid in experiments:
        archive.register(
            eid, program="pilot-v1", setting=eid, independence_group=eid, registered_at=REGISTERED
        )
    return archive


def _pilot_rows(archive, store, cutoff):
    report = archive.program_report(
        store, "pilot", metric="value", cutoff=cutoff, selection="outcome_independent"
    )
    rows = _decision_rows(report)
    return report, {eid: (row.status, row.decision_derived_from) for eid, row in rows.items()}


def _replaced_after_the_cutoff(tmp_path, store):
    archive = _pilot_archive(tmp_path, "pilot")
    archive.add_run(store, _planned_run(store, "pilot", run_id="pilot-1"), pinned_at=BASE + DAY)
    before, rows = _pilot_rows(archive, store, C)
    assert rows == {"pilot": ("win", "pilot-1")}
    second = _planned_run(store, "pilot", run_id="pilot-2", effects={"value": -1.0})
    handle = store.open_run("pilot", second.analysis_spec_hash, second.run_id)
    verdict = decide(handle, Registration(registration_hash=second.decision_plan.registration_hash))
    assert "decision.primary.adverse" in verdict.program.reason_codes
    archive.remove_run("pilot", at=BASE + 6 * DAY, note="rerun")
    archive.add_run(store, second, pinned_at=BASE + 7 * DAY)
    assert _pilot_rows(archive, store, C)[0] == before
    assert _pilot_rows(archive, store, BASE + 8 * DAY)[1] == {"pilot": ("loss", "pilot-2")}


def _pinned_at_the_cutoff(tmp_path, store):
    archive = _pilot_archive(tmp_path, "pilot")
    archive.add_run(store, _planned_run(store, "pilot", run_id="pilot-1"), pinned_at=C)
    assert _pilot_rows(archive, _no_reads(), C)[1] == {"pilot": ("missing", None)}
    assert _pilot_rows(archive, store, C + SECOND)[1] == {"pilot": ("win", "pilot-1")}


def _sharing_a_run_id(tmp_path, store):
    archive = _pilot_archive(tmp_path, "pilot", "pilot-b")
    archive.add_run(store, _planned_run(store, "pilot", run_id="shared"), pinned_at=BASE + DAY)
    loss = _planned_run(store, "pilot-b", run_id="shared", effects={"value": -1.0})
    archive.add_run(store, loss, pinned_at=BASE + DAY)
    assert _pilot_rows(archive, store, C)[1] == {
        "pilot": ("win", "shared"),
        "pilot-b": ("loss", "shared"),
    }


def _excluded_at_the_cutoff(tmp_path, store):
    archive = _pilot_archive(tmp_path, "pilot")
    archive.add_run(store, _planned_run(store, "pilot", run_id="pilot-1"), pinned_at=BASE + DAY)
    archive.remove_run("pilot", at=C, note="rerun")
    archive.exclude("pilot", reason="retired market", at=C)
    row = _decision_rows(_pilot_rows(archive, store, C)[0])["pilot"]
    assert (row.status, row.reason) == ("stopped", "retired market")


@pytest.mark.integration
@pytest.mark.parametrize(
    "case",
    [_replaced_after_the_cutoff, _pinned_at_the_cutoff, _sharing_a_run_id, _excluded_at_the_cutoff],
)
def test_report_derives_from_the_run_on_record_at_the_cutoff(tmp_path, case):
    case(tmp_path, ParquetResultsStore(tmp_path / "runs"))


def _decision_after():
    return _decision(BASE + 6 * DAY, "loss")


def _stop_after():
    return _stop(BASE + 6 * DAY)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("later", "status_after"),
    [(_decision_after, "loss"), (_stop_after, "stopped")],
    ids=["decision", "stop"],
)
def test_report_at_the_cutoff_ignores_facts_recorded_after_it(tmp_path, later, status_after):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _pilot_archive(tmp_path, "pilot")
    archive.add_run(store, _planned_run(store, "pilot", run_id="pilot-1"), pinned_at=BASE + DAY)
    before, rows = _pilot_rows(archive, store, C)
    assert rows == {"pilot": ("win", "pilot-1")}

    archive.record("pilot", later())
    assert _pilot_rows(archive, store, C) == (before, rows)
    assert _pilot_rows(archive, store, BASE + 7 * DAY)[1] == {"pilot": (status_after, None)}


# The estimate each experiment declares, checked when its run is added. Expected codes and
# reasons come from the replication guide's declaration table, not from the archive.
MISMATCH = "portfolio.archive.run_method_mismatch"
PER_SESSION = ArchivedMetric(
    "seven-day conversions per session v1", "conversions per session", untransformed=True
)
CHECKOUT_METRICS = {"revenue": REVENUE, "orders": ORDERS, "conversion_per_session": PER_SESSION}
CONVERTED = ArchivedMetric(
    "seven-day conversion per assigned account v1", "share", untransformed=True
)
# Each metric that is not a mean, with the columns it reads.
METRIC_OPTIONS: dict[str, dict[str, Any]] = {
    "conversion_per_session": {
        "type": "ratio",
        "numerator": "conversions",
        "denominator": "sessions",
    },
    "converted": {"type": "conversion", "value_column": "conversions"},
}
IMPUTED = increment.Method.cuped(
    covariates=increment.CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
)
# The alias `_scalar_native_case` declares; and a bare decision covariate beside a
# sensitivity method binding its name, which the run reads as the merged binding.
ALIAS = CupedCovariateBinding(
    name="history_a", property="tenure", source="events", kind="continuous", missing="zero"
)
MERGED = CupedCovariateBinding(
    name="tenure", property="tenure", source="events", kind="continuous", missing="zero"
)
BARE_TENURE = increment.Method.cuped(
    covariates=increment.CupedCovariate(name="tenure", kind="continuous", missing="zero")
)
TENURE_COMPANION = increment.Method.cuped(
    name="cuped_bound", covariates=MERGED.model_copy(update={"missing": "refuse"})
)
IMPLICIT = increment.Method.cuped()
PRE_PERIOD_REVENUE = CupedCovariateBinding(
    name="pre_revenue",
    kind="continuous",
    missing="zero",
    measure=Measure(fact="purchase", aggregation="sum"),
)
MEASURED = increment.Method.cuped(covariates=PRE_PERIOD_REVENUE)
# The context keys every declaration refusal carries, whichever path raised it.
DECLARATION_KEYS = ("experiment_id", "reason", "metric", "declared", "covariate", "run_method")


def _checkout_build(
    eid, metrics=tuple(CHECKOUT_METRICS), *, sequential=False, winsorized=False, **methods
):
    """A dataframe experiment; each keyword maps a metric to its decision and sensitivity methods.

    ``sequential`` decides revenue with sequential looks, which reveal units in exposure order;
    ``winsorized`` caps revenue at 15.
    """
    units = pl.DataFrame(
        {
            "unit": [f"{eid}/{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
            "pre_revenue": [float(i % 7) for i in range(400)],
            "pre_orders": [float(i % 5) for i in range(400)],
            "revenue": [10.0 + i % 7 + i % 3 / 2 + (0.5 if i >= 200 else 0) for i in range(400)],
            "orders": [1.0 + i % 5 + i % 2 for i in range(400)],
            "sessions": [2.0 + i % 2 for i in range(400)],
            "conversions": [float(i % 3 == 0) for i in range(400)],
        }
    )
    plan = exposure_date = None
    if sequential:
        units = units.with_columns(exposure=pl.int_range(0, units.height))
        plan = increment.AnalysisPlan(
            primary="revenue", inference=increment.InferenceSpec(kind="asymptotic_mean")
        )
        exposure_date = "exposure"
    specs = []
    for name in metrics:
        decision, *sensitivity = methods.get(name, (None,))
        options: dict[str, Any] = METRIC_OPTIONS.get(name, {})
        if winsorized and name == "revenue":
            options = {"winsorization": increment.Winsorization(upper_value=15.0)}
        specs.append(
            MetricSpec(
                name=name,
                decision_method=decision,
                sensitivity_methods=tuple(sensitivity),
                **options,
            )
        )
    return from_frame(
        units,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=eid,
        metrics=specs,
        design=Randomized(
            control_group="current",
            allocation={"current": 1, "new": 1},
            allocation_scheme="independent",
        ),
        plan=plan,
        exposure_date=exposure_date,
    )


def _checkout_run(store, eid, *, run_options=None, **methods):
    experiment, reader = _checkout_build(eid, **methods)
    with reader:
        if run_options is None:
            return run(experiment, reader, results_store=store).run
        # A saving run refuses call-wide methods, so this run is saved after it ends.
        overridden = run(experiment, reader, **run_options).run
    store.put(overridden)
    return overridden


def _checkout_archive(tmp_path, a_methods=None):
    """Experiment A declares CUPED on revenue unless ``a_methods`` says otherwise; B declares none."""
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics=CHECKOUT_METRICS)
    _register(archive, "A", methods={"revenue": CUPED} if a_methods is None else a_methods)
    _register(archive, "B")
    return archive


def _recorded_run(tmp_path, archive, eid):
    archive.save()
    return json.loads((tmp_path / "archive.json").read_text())["experiments"][eid]["run"]


def _records(archive, store, metric, **changes):
    replications = _replication_set(archive, metric=metric, **changes)
    return {record.member.experiment_id: record for record in archive.records(store, replications)}


def _identity(record):
    assert record.binding is not None
    identity = record.binding.identity
    return identity.estimator_id, identity.key.method_role, identity.method_config_hash


def _mismatches(caught):
    return [
        item.message
        for item in caught
        if isinstance(item.message, IncrementWarning) and item.message.code == MISMATCH
    ]


CUPED_DECISION = (
    "randomized.cuped",
    "decision",
    scalar_cuped_config_hash(increment.CupedCovariate(name="pre_revenue", kind="continuous")),
)


@pytest.mark.integration
def test_add_run_refuses_a_cuped_run_analyzed_another_way(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.add_run(store, _checkout_run(store, "A", revenue=(IMPUTED,)))
    assert (_code(excinfo), excinfo.value.context["reason"]) == (
        "synthesis.target_mismatch",
        "declared_method_not_in_run",
    )
    assert _recorded_run(tmp_path, archive, "A") is None
    # No run was recorded, so the rerun is added without remove_run.
    archive.add_run(store, _checkout_run(store, "A", revenue=(CUPED,)))
    assert _identity(_records(archive, store, "revenue")["A"]) == CUPED_DECISION


@pytest.mark.integration
def test_cuped_declaration_on_a_ratio_metric_is_unsupported(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path, {"conversion_per_session": CUPED})
    analyzed = _checkout_run(store, "A", conversion_per_session=(CUPED,))
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(store, analyzed)
    assert _code(excinfo) == "synthesis.unsupported_evidence"
    archive.save()
    path = tmp_path / "archive.json"
    data = json.loads(path.read_text())
    data["experiments"]["A"]["run"] = _row(analyzed) | {"pinned_at": _utc(BASE)}
    path.write_text(_canonical(data))
    with pytest.raises(CodedError) as excinfo:
        _records(ExperimentArchive.open(path), store, "conversion_per_session")
    assert _code(excinfo) == "synthesis.unsupported_evidence"


@pytest.mark.integration
def test_run_without_the_declared_metric_refuses(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path)
    with pytest.raises(InvalidRequestError) as excinfo:
        archive.add_run(store, _checkout_run(store, "A", metrics=("orders",)))
    context = excinfo.value.context
    assert (_code(excinfo), context["reason"], context["metric"]) == (
        "synthesis.identity_conflict",
        "no_cell_for_member",
        "revenue",
    )
    assert _recorded_run(tmp_path, archive, "A") is None


@pytest.mark.integration
def test_call_wide_cuped_run_records_and_warns_for_unadjusted_metrics(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path)
    analyzed = _checkout_run(store, "A", run_options={"decision_method": CUPED})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        archive.add_run(store, analyzed)
    (warning,) = _mismatches(caught)
    assert (warning.context["metric"], warning.context["code"]) == (
        "orders",
        "synthesis.target_mismatch",
    )
    for copied in (pickle.loads(pickle.dumps(warning)), copy.deepcopy(warning)):
        assert type(copied) is type(warning)
        assert (copied.code, dict(copied.context), str(copied)) == (
            warning.code,
            dict(warning.context),
            str(warning),
        )
    assert _recorded_run(tmp_path, archive, "A") is not None
    with pytest.raises(InvalidRequestError) as excinfo:
        _records(archive, store, "orders")
    assert _code(excinfo) == "synthesis.target_mismatch"
    assert _identity(_records(archive, store, "revenue")["A"]) == CUPED_DECISION


@pytest.mark.integration
def test_undeclared_sibling_records_and_refuses_at_records(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path)
    analyzed = _checkout_run(
        store, "B", revenue=(CUPED,), orders=(MULTICOVARIATE, increment.Method.unadjusted())
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        archive.add_run(store, analyzed)
    assert sorted(warning.context["metric"] for warning in _mismatches(caught)) == [
        "orders",
        "revenue",
    ]
    assert _recorded_run(tmp_path, archive, "B") is not None
    for metric in ("revenue", "orders"):
        with pytest.raises(InvalidRequestError) as excinfo:
            _records(archive, store, metric)
        assert (_code(excinfo), excinfo.value.context["experiment_id"]) == (
            "synthesis.target_mismatch",
            "B",
        )


@pytest.mark.integration
def test_unadjusted_ratio_metric_with_a_cuped_row_records_silently(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path)
    analyzed = _checkout_run(store, "B", conversion_per_session=(CUPED,))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        archive.add_run(store, analyzed)
    assert _mismatches(caught) == []
    assert _recorded_run(tmp_path, archive, "B") is not None


@pytest.mark.integration
def test_experiment_form_leaves_a_ratio_metric_unadjusted(tmp_path):
    metric = "conversion_per_session"
    store = ParquetResultsStore(tmp_path / "runs")
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics=CHECKOUT_METRICS)
    experiment, reader = _checkout_build("R", (metric,), **{metric: (CUPED,)})
    _register_experiment(archive, experiment)
    (member,) = _replication_set(archive, metric=metric).members
    assert member.method is None
    with reader:
        archive.add_run(store, run(experiment, reader, results_store=store).run)
    assert _recorded_run(tmp_path, archive, "R") is not None


@pytest.mark.integration
@pytest.mark.parametrize("option", ["sequential", "winsorized"], ids=["monitored", "capped"])
def test_experiment_form_declares_cuped_on_a_monitored_or_capped_mean(tmp_path, option):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics=CHECKOUT_METRICS)
    experiment, reader = _checkout_build("R", ("revenue",), **{option: True}, revenue=(CUPED,))
    _register_experiment(archive, experiment)
    (member,) = _replication_set(archive, metric="revenue").members
    assert member.method == DECLARED_CUPED
    with reader:
        archive.add_run(store, run(experiment, reader, results_store=store).run)
    assert _recorded_run(tmp_path, archive, "R") is not None


@pytest.mark.integration
def test_add_run_warning_as_error_changes_nothing(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _checkout_archive(tmp_path)
    analyzed = _checkout_run(store, "B", revenue=(CUPED,))
    archive.save()
    before = (tmp_path / "archive.json").read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(IncrementWarning) as excinfo:
            archive.add_run(store, analyzed)
    assert excinfo.value.code == MISMATCH
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == before


@pytest.mark.integration
def test_experiment_methods_are_read_from_the_recorded_plan(tmp_path):
    shorthand = increment.Method.cuped(covariates="pre_revenue")
    finite_sample = increment.Method.unadjusted(conversion_inference="finite_sample")
    table = {
        "unadjusted": ("revenue", increment.Method.unadjusted(), None),
        "cuped": ("revenue", CUPED, DECLARED_CUPED),
        "shorthand": ("revenue", shorthand, DECLARED_CUPED),
        "finite-sample": ("converted", finite_sample, None),
        "multicovariate": ("revenue", MULTICOVARIATE, None),
    }
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    _add_program(archive, metrics=CHECKOUT_METRICS | {"converted": CONVERTED})
    for eid, (metric, method, _) in table.items():
        experiment = _checkout_experiment(eid, ("revenue", "converted"), **{metric: (method,)})
        _register_experiment(archive, experiment)
    declared = {
        eid: next(
            member.method
            for member in _replication_set(archive, metric=metric).members
            if member.experiment_id == eid
        )
        for eid, (metric, _, _) in table.items()
    }
    assert declared == {eid: expected for eid, (_, _, expected) in table.items()}
    # An explicit unadjusted entry confirms an experiment that decides the metric unadjusted.
    confirmed = _checkout_experiment("confirmed", revenue=(increment.Method.unadjusted(),))
    _register_experiment(archive, confirmed, methods={"revenue": increment.Method.unadjusted()})
    archive.save()
    before = path.read_bytes()
    contradicted = _checkout_experiment("contradicted", revenue=(CUPED,))
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(
            archive, contradicted, methods={"revenue": increment.Method.unadjusted()}
        )
    context = excinfo.value.context
    assert (_code(excinfo), context["reason"], context["metric"], context["run_method"]) == (
        "synthesis.target_mismatch",
        "declared_method_not_in_run",
        "revenue",
        "randomized.cuped",
    )
    archive.save()
    assert path.read_bytes() == before


@pytest.mark.integration
@allow_warning_codes("frame.censoring.dropped_units")
def test_a_fixed_run_with_open_windows_combines_the_units_it_measured(tmp_path):
    from tests.test_replication_evidence import (
        _LAST_DAY,
        _WINDOW_DAYS,
        _arm_values,
        _daily_build,
        _exposed_units,
        _welch,
    )

    store = ParquetResultsStore(tmp_path / "runs")
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(
        archive, control="control", treatment="treatment", metrics={"rev": CONVERTED}, **RULE
    )
    units = {eid: _exposed_units() for eid in ("checkout-a", "checkout-b")}
    units["checkout-a"] = units["checkout-a"].with_columns(pl.col("unit") + 1000)
    for eid, frame in units.items():
        experiment, reader = _daily_build(frame, monitored=False, experiment_id=eid)
        _register_experiment(archive, experiment)
        with reader:
            archive.add_run(store, run(experiment, reader, results_store=store).run)
    archive.save()

    reopened = ExperimentArchive.open(tmp_path / "archive.json")
    result = reopened.combine(
        "checkout-v1",
        store=store,
        model="common",
        scale="difference",
        selection="outcome_independent",
    )
    assert result.mean.point is not None
    closed = units["checkout-b"].filter(
        pl.col("exposed_on") <= _LAST_DAY - timedelta(days=_WINDOW_DAYS - 1)
    )
    expected = _welch(*_arm_values(closed, pl.col("converted")))
    for record in result.records:
        assert not record.monitored
        assert (record.y, record.se, record.reference_df) == pytest.approx(expected, rel=1e-9)
    (named,) = [c.context for c in result.cautions if c.code == "synthesis.unfinished_units"]
    unfinished = cast("tuple[dict[str, Any], ...]", named["experiments"])
    assert [entry["experiment_id"] for entry in unfinished] == ["checkout-a", "checkout-b"]
    for entry in unfinished:
        for counts, frame in (
            (entry["assigned"], units["checkout-b"]),
            (entry["analyzed"], closed),
        ):
            assert dict(counts) == {
                arm: frame.filter(pl.col("arm") == arm).height for arm in ("control", "treatment")
            }
    # The program report reads the same runs by the same rule.
    report = reopened.program_report(
        store, "checkout", metric="rev", cutoff=datetime.now(UTC), selection="outcome_independent"
    )
    assert len(report.rows) == 2
    for row in report.rows:
        assert (row.status, row.reason_code) == ("observed", None)
        assert row.estimate == pytest.approx(expected[0], rel=1e-9)


@pytest.mark.integration
@allow_warning_codes("frame.censoring.dropped_units")
@pytest.mark.parametrize(
    ("registered", "ran", "options", "status"),
    [
        ({}, {}, {}, "available"),
        # Skipping a missing value leaves the unit in a sum.
        ({"missing": "skip"}, {"missing": "skip"}, {}, "available"),
        ({}, {"missing": "skip"}, {}, "available"),
        ({"aggregation": "avg_event"}, {"aggregation": "avg_event"}, {}, "unavailable"),
        # The run, not the registration, decides whether only open windows leave a gap.
        ({}, {"aggregation": "avg_event"}, {}, "unavailable"),
        ({}, {"window_days": 4}, {}, "unavailable"),
        # A readout option set at the call leaves the metric as registered.
        ({}, {}, {"metrics": ["purchase_rate", "revenue"]}, "available"),
    ],
)
def test_open_windows_are_admitted_only_when_no_other_gap_is_possible(
    tmp_path, registered, ran, options, status
):
    import yaml

    from increment.semantics.models import AnalysisPlan, Definitions
    from tests.parity_harness import dataset as ds

    rows = ds.event_rows()
    late = datetime(2025, 1, 19, 9)
    for row in rows:
        # A quarter of the units enroll the day before the end, so their window stays open.
        if row["event"] == "exposure" and int(row["user_id"][1:]) % 4 == 0:
            row["event_at"] = late
    con = ds.duckdb_connection(rows)

    def build(name, changes):
        definitions = ds.definitions_dict(
            plan=AnalysisPlan(primary="revenue", secondaries=["purchase_rate"]),
            allocation={"control": 0.5, "treatment": 0.5},
        )
        metric = {"aggregation": "sum", "window_days": 3} | changes
        definitions["fact_sources"][0]["facts"][1]["missing"] = metric.pop("missing", "error")
        revenue, purchase_rate = definitions["metrics"][:2]
        definitions["metrics"] = [revenue | metric, purchase_rate | {"window_days": 3}]
        del definitions["experiments"][0]["n_pre_periods"]
        declared = Definitions.model_validate(definitions)
        path = tmp_path / name / "definitions.yaml"
        path.parent.mkdir()
        path.write_text(yaml.safe_dump(declared.model_dump(mode="json", exclude_unset=True)))
        return from_definitions(path, cast("Any", con), experiment_name="exp")

    store = ParquetResultsStore(tmp_path / "runs")
    archive = _definitions_archive(tmp_path)
    experiment, reader = build("registered", registered)
    reader.close()
    _register_experiment(archive, experiment, planned_control=None, planned_treatment=None)
    experiment, reader = build("ran", ran)
    with reader:
        archive.add_run(store, run(experiment, reader, results_store=store, **options).run)

    (record,) = _records(archive, store, "revenue").values()
    assert record.integrity is not None and record.integrity.observed is not None
    assert record.n_control is not None
    assert record.n_control < record.integrity.observed["control"]
    assert record.status == status
    if status == "unavailable":
        assert record.reason is not None
        assert record.reason.code == "synthesis.incomplete_assigned_outcomes"


def _ratio_registration(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics=CHECKOUT_METRICS)
    metric = "conversion_per_session"
    return archive, _checkout_experiment("R", (metric,), **{metric: (CUPED,)}), metric, None


def _anonymous_registration(tmp_path):
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    bound = build_replication_source(
        "from_moments", "anonymous", shift=1.0, method=CUPED, anonymous_moments=True
    )
    return _definitions_archive(tmp_path), bound[0], "revenue", lambda: _close_parity_binding(bound)


def _unanalyzed_registration(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, metrics=CHECKOUT_METRICS)
    return archive, _checkout_experiment("U", ("revenue",), revenue=(CUPED,)), "orders", None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("registration", "expected"),
    [
        (
            _ratio_registration,
            ("synthesis.unsupported_evidence", "no_supported_comparison", "randomized.cuped"),
        ),
        (
            _anonymous_registration,
            ("synthesis.target_mismatch", "covariate_not_named", "randomized.cuped"),
        ),
        (_unanalyzed_registration, ("synthesis.identity_conflict", "no_cell_for_member", None)),
    ],
    ids=["ratio", "anonymous", "unanalyzed"],
)
def test_explicit_methods_the_experiment_cannot_store_refuse_as_records_would(
    tmp_path, registration, expected
):
    archive, experiment, metric, close = registration(tmp_path)
    try:
        with pytest.raises(CodedError) as excinfo:
            _register_experiment(archive, experiment, methods={metric: CUPED})
    finally:
        if close is not None:
            close()
    context = excinfo.value.context
    code, reason, run_method = expected
    assert (_code(excinfo), {key: context[key] for key in DECLARATION_KEYS}) == (
        code,
        {
            "experiment_id": experiment.experiment_id,
            "reason": reason,
            "metric": metric,
            "declared": "randomized.cuped",
            "covariate": "pre_revenue",
            "run_method": run_method,
        },
    )


@pytest.mark.integration
def test_explicit_unadjusted_method_for_a_metric_the_experiment_does_not_analyze_refuses(
    tmp_path,
):
    archive, experiment, metric, _ = _unanalyzed_registration(tmp_path)
    with pytest.raises(CodedError) as excinfo:
        _register_experiment(archive, experiment, methods={metric: Method.unadjusted()})
    assert (_code(excinfo), excinfo.value.context["reason"], excinfo.value.context["metric"]) == (
        "synthesis.identity_conflict",
        "no_cell_for_member",
        metric,
    )


def _checkout_experiment(eid, metrics=tuple(CHECKOUT_METRICS), **methods):
    experiment, reader = _checkout_build(eid, metrics, **methods)
    reader.close()
    return experiment


def _definitions_archive(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, control="control", treatment="treatment")
    return archive


@pytest.mark.integration
@allow_tenure_imbalance
@pytest.mark.parametrize("merged", [False, True], ids=["alias", "bare-beside-alias"])
def test_definitions_declare_the_binding_their_run_reads(tmp_path, merged):
    from tests.test_cuped_covariate_sources import _scalar_native_case
    from tests.test_public_run import _alias_definitions

    if merged:
        path, con = _alias_definitions(tmp_path / "definitions", BARE_TENURE, (TENURE_COMPANION,))
    else:
        (tmp_path / "definitions").mkdir()
        path, con, *_ = _scalar_native_case(tmp_path / "definitions")
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _definitions_archive(tmp_path)
    experiment, reader = from_definitions(path, con, experiment_name="cov_test")
    try:
        _register_experiment(archive, experiment)
        archive.add_run(store, run(experiment, reader, results_store=store).run)
    finally:
        reader.close()
        con.disconnect()
    (member,) = _set_members(archive).values()
    expected = MERGED if merged else ALIAS
    assert member.method == _declared(increment.Method.cuped(covariates=expected))


@pytest.mark.integration
def test_explicit_methods_agreeing_with_the_experiment_register(tmp_path):
    from tests.test_public_run import _alias_definitions

    # The experiment decides with a bare covariate its run reads through an alias binding.
    path, con = _alias_definitions(tmp_path / "definitions", BARE_TENURE, (TENURE_COMPANION,))
    archive = _definitions_archive(tmp_path)
    experiment, reader = from_definitions(path, con, experiment_name="cov_test")
    reader.close()
    con.disconnect()
    _register_experiment(archive, experiment, methods={"revenue": BARE_TENURE})
    (member,) = _set_members(archive).values()
    assert member.method == _declared(increment.Method.cuped(covariates=MERGED))


@pytest.mark.integration
def test_unnamed_covariates_are_read_as_unadjusted(tmp_path):
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    archive = _definitions_archive(tmp_path)
    experiment, reader, con = _revenue_definitions(tmp_path / "implicit", "implicit", IMPLICIT)
    reader.close()
    con.disconnect()
    _register_experiment(archive, experiment)
    bound = build_replication_source(
        "from_moments", "anonymous", shift=1.0, method=CUPED, anonymous_moments=True
    )
    try:
        _register_experiment(archive, bound[0])
    finally:
        _close_parity_binding(bound)
    assert {eid: member.method for eid, member in _set_members(archive).items()} == {
        "implicit": None,
        "anonymous": None,
    }


def _definitions_build(tmp_path, *, bare=False):
    from tests.test_cuped_covariate_sources import _scalar_native_case

    path, con, *_ = _scalar_native_case(tmp_path, bare=bare)
    experiment, reader = from_definitions(path, con, experiment_name="cov_test")
    return experiment, reader, con


def _hash_frame(tmp_path):
    experiment, reader = _checkout_build("frame-cuped", revenue=(CUPED,))
    return experiment, reader, None


def _hash_definitions_bare(tmp_path):
    return _definitions_build(tmp_path, bare=True)


def _hash_definitions_alias(tmp_path):
    return _definitions_build(tmp_path)


def _hash_definitions_merged(tmp_path):
    from tests.test_public_run import _alias_definitions

    path, con = _alias_definitions(tmp_path / "definitions", BARE_TENURE, (TENURE_COMPANION,))
    experiment, reader = from_definitions(path, con, experiment_name="cov_test")
    return experiment, reader, con


def _hash_artifact_alias(tmp_path):
    from tests.test_artifact_covariates import _publish_and_reopen
    from tests.test_cuped_covariate_sources import _scalar_native_case

    path, con, *_ = _scalar_native_case(tmp_path)
    (experiment, reader), _ = _publish_and_reopen(
        path, con, request_covariate=False, full_catalog=True
    )
    return experiment, reader, con


@pytest.mark.integration
@allow_tenure_imbalance
@pytest.mark.parametrize(
    "build",
    [
        _hash_frame,
        _hash_definitions_bare,
        _hash_definitions_alias,
        _hash_definitions_merged,
        _hash_artifact_alias,
    ],
)
def test_registered_declaration_hashes_as_the_run_does(tmp_path, build):
    experiment, reader, con = build(tmp_path)
    arms = ("current", "new") if con is None else ("control", "treatment")
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive, control=arms[0], treatment=arms[1])
    try:
        _register_experiment(archive, experiment)
        result = run(experiment, reader)
    finally:
        reader.close()
        if con is not None:
            con.disconnect()
    (member,) = _set_members(archive).values()
    assert member.method is not None
    (decision,) = [
        cell.identity
        for cell in result.envelope.cells
        if cell.identity.key.metric == "revenue"
        and cell.identity.key.method_role == "decision"
        and cell.identity.key.group_id == arms[1]
        and cell.identity.scope is not None
        and cell.identity.scope.view == "run"
    ]
    assert decision.method_config_hash == scalar_cuped_config_hash(member.method.covariate)


@pytest.mark.integration
@allow_tenure_imbalance
def test_alias_merge_reads_any_source_ref(tmp_path):
    from tests.test_public_run import _alias_definitions

    path, con = _alias_definitions(tmp_path / "definitions", BARE_TENURE, (TENURE_COMPANION,))
    frame_ref = replace(_experiment("frame-ref").source_refs[0], name="frame")
    store = ParquetResultsStore(tmp_path / "runs")
    archive = _definitions_archive(tmp_path)
    experiment, reader = from_definitions(path, con, experiment_name="cov_test")
    try:
        both = replace(experiment, source_refs=(frame_ref, *experiment.source_refs))
        _register_experiment(archive, both)
        archive.add_run(store, run(experiment, reader, results_store=store).run)
    finally:
        reader.close()
        con.disconnect()
    (member,) = _set_members(archive).values()
    assert member.method == _declared(increment.Method.cuped(covariates=MERGED))


def _revenue_definitions(directory, experiment_id, decision, sensitivity=()):
    """Revenue over the replication harness's events, reading 14 days before exposure."""
    import yaml

    from increment import AnalysisPlan
    from tests.parity_harness import dataset as ds

    rows = ds.event_rows(n_per_arm=200)
    for row in rows:
        if row["event"] == "exposure":
            row["experiment_id"] = experiment_id
    con = ds.duckdb_connection(rows)
    definitions = ds.definitions_dict(
        plan=AnalysisPlan(primary="revenue"), allocation={"control": 0.5, "treatment": 0.5}
    )
    definitions["metrics"] = definitions["metrics"][:1]
    declared = definitions["experiments"][0]
    declared.update(name=experiment_id, allocation_scheme="independent", n_pre_periods=14)
    declared["plan"]["primary"] = {
        "metric": "revenue",
        "decision_method": decision.model_dump(mode="json", exclude_none=True),
        "sensitivity_methods": [
            method.model_dump(mode="json", exclude_none=True) for method in sensitivity
        ],
    }
    directory.mkdir(parents=True)
    path = directory / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions))
    experiment, reader = from_definitions(path, cast(Any, con), experiment_name=experiment_id)
    return experiment, reader, con


def _definitions_run(directory, store, experiment_id, decision, sensitivity=()):
    """The experiment and its run, saved at SAVED_AT."""
    experiment, reader, con = _revenue_definitions(directory, experiment_id, decision, sensitivity)
    try:
        return experiment, _save_at(store, run(experiment, reader).run, SAVED_AT)[0].run
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.integration
def test_implicit_covariate_routes_reach_a_record(tmp_path):
    store = ParquetResultsStore(tmp_path / "runs")
    implicit, implicit_run = _definitions_run(tmp_path / "implicit", store, "E", IMPLICIT)
    measured, measured_run = _definitions_run(tmp_path / "measured", store, "E", MEASURED)
    measured_decision = (
        "randomized.cuped",
        "decision",
        scalar_cuped_config_hash(PRE_PERIOD_REVENUE),
    )

    def started(name, *, with_run=True):
        archive = ExperimentArchive.create(tmp_path / f"{name}.json")
        _add_program(archive, control="control", treatment="treatment")
        _register_experiment(archive, implicit)
        if with_run:
            with pytest.warns(IncrementWarning) as caught:
                archive.add_run(store, implicit_run, pinned_at=BASE)
            assert [warning.context["reason"] for warning in _mismatches(caught)] == [
                "covariate_not_named"
            ]
        return archive

    archive = started("rerun")
    with pytest.raises(InvalidRequestError) as excinfo:
        _records(archive, store, "revenue")
    assert (_code(excinfo), excinfo.value.context["reason"]) == (
        "synthesis.target_mismatch",
        "covariate_not_named",
    )
    with pytest.raises(InvalidRequestError) as excinfo:
        _register_experiment(archive, measured, replace=True)
    assert _code(excinfo) == "portfolio.archive.method_fixed"

    # Route 1: rerun with an unadjusted sensitivity estimate.
    _, rerun = _definitions_run(
        tmp_path / "rerun", store, "E", IMPLICIT, (increment.Method.unadjusted(),)
    )
    archive.remove_run("E", at=BASE + DAY, note="rerun with an unadjusted sensitivity estimate")
    archive.add_run(store, rerun, pinned_at=BASE + 2 * DAY)
    assert _identity(_records(archive, store, "revenue")["E"])[:2] == (
        "randomized.unadjusted",
        "sensitivity",
    )

    # Route 2: the named-covariate rerun under a new ID, the first ID left out of the set.
    archive = started("new-id")
    named, named_run = _definitions_run(tmp_path / "e2", store, "E2", MEASURED)
    _register_experiment(archive, named, setting="E", independence_group="E")
    archive.add_run(store, named_run)
    records = _records(
        archive,
        store,
        "revenue",
        experiments=["E2"],
        inclusion_rule="leaves out E, whose CUPED estimate does not name its covariate",
    )
    assert _identity(records["E2"]) == measured_decision

    # Route 0: before its first run is added, the experiment takes the named covariate.
    archive = started("before-run", with_run=False)
    _register_experiment(archive, measured, replace=True)
    archive.add_run(store, measured_run)
    assert _identity(_records(archive, store, "revenue")["E"]) == measured_decision
