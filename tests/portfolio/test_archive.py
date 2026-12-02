"""The experiment archive file: programs, registrations, runs and saving."""

import copy
import json
import pickle
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from increment import MetricSpec, Randomized, from_frame, run
from increment.errors import CodedError, InvalidRequestError
from increment.portfolio import JointCapture, JointProtocol, capture_joint
from increment.portfolio.archive import ArchivedMetric, ExperimentArchive
from increment.store import ParquetResultsStore, Run

FIXTURE = Path(__file__).parents[1] / "fixtures" / "experiment_archive_v1.json"
MARKETS = ("east", "north", "south", "west")
REGISTERED = datetime(2026, 1, 5, tzinfo=UTC)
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
}


def _canonical(data):
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


REVENUE = ArchivedMetric(
    "seven-day revenue per assigned account v1",
    "USD",
    untransformed=True,
    finite_variance=True,
    positive_ratio_scale=True,
)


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


def _register(archive, eid, **changes):
    fields = {
        "program": "checkout-v1",
        "setting": eid,
        "independence_group": eid,
        "protocol_id": f"registry/{eid}/v1",
        "registered_at": REGISTERED,
        "planned_control": 200,
        "planned_treatment": 200,
    }
    archive.register(eid, **(fields | changes))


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
        "control": None,
        "treatment": None,
        "run": None,
        "removed_runs": [],
    }
    return entry | changes


def _code(excinfo):
    return excinfo.value.code


def test_saved_archive_reopens_equal_from_another_directory(tmp_path, monkeypatch):
    path = tmp_path / "repo" / "archive.json"
    path.parent.mkdir()
    paired = tmp_path / "secure" / "paired"
    archive = ExperimentArchive.create(path, paired_dir=paired)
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
    archive.save()

    west = _entry_file(
        "west",
        registered_at="2026-01-04T23:00:00Z",
        enrollment_start="2026-01-05T22:00:00Z",
        control="legacy",
        treatment="fast",
    )
    expected = {
        "schema_version": 1,
        "programs": {"checkout-v1": PROGRAM_FILE},
        "experiments": {eid: _entry_file(eid) for eid in MARKETS[:3]} | {"west": west},
    }
    saved = path.read_bytes()
    assert saved.decode() == _canonical(expected)
    assert str(tmp_path) not in saved.decode()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    reopened = ExperimentArchive.open(path, paired_dir=paired)
    reopened.save()
    assert path.read_bytes() == saved


def test_create_refuses_existing_path(tmp_path):
    path = tmp_path / "archive.json"
    path.write_text("{}\n")
    with pytest.raises(CodedError) as excinfo:
        ExperimentArchive.create(path)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"
    assert path.read_text() == "{}\n"


def test_register_refuses_unknown_program_and_duplicate_id(tmp_path):
    path = tmp_path / "archive.json"
    archive = ExperimentArchive.create(path)
    with pytest.raises(CodedError) as excinfo:
        _register(archive, "east")
    assert _code(excinfo) == "portfolio.archive.missing_entry"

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


def test_registration_time_must_be_aware(tmp_path):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    _add_program(archive)
    with pytest.raises(InvalidRequestError):
        _register(archive, "east", registered_at=datetime(2026, 1, 5))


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
    assert (_code(excinfo), excinfo.value.context["model"]) == (code, "ExperimentArchive.register")

    archive.save()
    assert path.read_text() == _canonical(
        {
            "schema_version": 1,
            "programs": {"checkout-v1": PROGRAM_FILE},
            "experiments": {"east": _entry_file("east")},
        }
    )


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


@pytest.mark.parametrize(
    "change",
    [
        _with_version(0),
        _with_version(True),
        _with_version(2),
        _extra_key,
        _short_manifest,
        _duplicate_id,
        _duplicate_removal,
        _unknown_program,
    ],
    ids=[
        "version-0",
        "version-true",
        "version-2",
        "extra-key",
        "short-manifest",
        "duplicate-id",
        "duplicate-removal",
        "unknown-program",
    ],
)
def test_unreadable_versions_fields_and_hashes_refuse(tmp_path, change):
    path = tmp_path / "archive.json"
    path.write_text(change(json.loads(FIXTURE.read_text())))
    with pytest.raises(CodedError) as excinfo:
        ExperimentArchive.open(path)
    assert _code(excinfo) == "portfolio.archive.unsupported_schema"


def test_version_one_fixture_opens(tmp_path):
    path = tmp_path / "archive.json"
    shutil.copyfile(FIXTURE, path)
    ExperimentArchive.open(path).save()
    assert path.read_bytes() == FIXTURE.read_bytes()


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
    path_bad.write_text('{"schema_version": 2, "programs": {}, "experiments": {}}')
    attempts = (
        lambda: ExperimentArchive.create(path),
        lambda: _register(archive, "east"),
        lambda: ExperimentArchive.open(path_bad),
        stale.save,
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
    }


def _reordered(value):
    if isinstance(value, dict):
        return {key: _reordered(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reordered(item) for item in reversed(value)]
    return value


def test_hand_merged_file_opens_in_any_order(tmp_path):
    data = json.loads(FIXTURE.read_text())
    first = data["experiments"]["east"]["removed_runs"][0]
    later = "2026-01-22T08:00:00Z"
    data["experiments"]["east"]["removed_runs"] = [
        first,
        dict(first, run_id="run-0", removed_at=later, note="merged from a branch"),
        dict(first, run_id="run-3", removed_at=later, note="merged from main"),
    ]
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


def _market(eid, effect):
    revenue, latency, sessions = effect
    units = pl.DataFrame(
        {
            "unit": [f"{eid}/{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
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
            control_group="current",
            allocation={"current": 1, "new": 1},
            allocation_scheme="independent",
        ),
    )


def _key(saved_run):
    return [saved_run.experiment_id, saved_run.analysis_spec_hash, saved_run.run_id]


@pytest.fixture(scope="module")
def market_template(tmp_path_factory):
    """Four markets saved with paired summaries, plus an unpaired re-run of east; never written."""
    root = tmp_path_factory.mktemp("markets")
    store = ParquetResultsStore(root / "runs")
    keys = {}
    for eid, effect in zip(MARKETS, EFFECTS, strict=True):
        experiment, reader = _market(eid, effect)
        with reader:
            paired = capture_joint(experiment, reader, protocol=JointProtocol(metrics=METRICS))
        keys[eid] = _key(paired.save(store).run)
        (root / f"{eid}.json").write_text(json.dumps(paired.to_payload()))
    experiment, reader = _market("east", EFFECTS[0])
    with reader:
        keys["east-rerun"] = _key(run(experiment, reader, results_store=store).run)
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
        eid: JointCapture.replay(json.loads((root / f"{eid}.json").read_text()), run=handles[eid])
        for eid in MARKETS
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
    assert pinned_at.tzinfo is not None and before <= pinned_at <= after

    payload = json.loads(_summary_path(saved, east).read_text())
    assert payload == paired.to_payload()
    JointCapture.replay(payload, run=saved.store.open_run(*_key(east)))

    path = saved.root / "archive.json"
    written = path.read_bytes()
    ExperimentArchive.open(path).save()
    assert path.read_bytes() == written


@pytest.mark.integration
def test_add_run_refuses_a_run_with_other_arms(saved):
    archive = _archive(saved)
    _register(archive, "east", treatment="other", replace=True)
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(saved.store, saved.runs["east"], paired=saved.paired["east"])
    assert _code(excinfo) == "portfolio.corpus.run_mismatch"
    assert not (saved.root / "paired").exists()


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
    archive.add_run(saved.store, east, paired=saved.paired["east"])
    with pytest.raises(CodedError) as excinfo:
        archive.add_run(saved.store, rerun)
    assert _code(excinfo) == "portfolio.archive.duplicate_entry"

    first, mistake, again = (datetime(2026, 2, day, tzinfo=UTC) for day in (1, 2, 3))
    archive.remove_run("east", at=first, note="window was misconfigured")
    archive.add_run(saved.store, rerun)
    archive.remove_run("east", at=mistake, note="removed by mistake")
    archive.add_run(saved.store, rerun)
    archive.remove_run("east", at=again, note="superseded")
    archive.add_run(saved.store, rerun)
    archive.save()

    entry = _saved_experiments(saved)["east"]
    assert entry["run"]["run_id"] == rerun.run_id
    removed = entry["removed_runs"]
    assert [(row["removed_at"], row["note"]) for row in removed] == [
        ("2026-02-01T00:00:00Z", "window was misconfigured"),
        ("2026-02-02T00:00:00Z", "removed by mistake"),
        ("2026-02-03T00:00:00Z", "superseded"),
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


@pytest.mark.integration
def test_replace_refuses_while_a_run_is_recorded(saved):
    archive = _archive(saved)
    east = saved.runs["east"]
    archive.add_run(saved.store, east, paired=saved.paired["east"])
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

    archive.remove_run("east", at=datetime(2026, 2, 1, tzinfo=UTC), note="wrong setting")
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
        archive.add_run(saved.store, saved.runs[eid], paired=saved.paired[eid])
    archive.remove_run("east", at=datetime(2026, 2, 1, tzinfo=UTC), note="window was misconfigured")
    archive.add_run(saved.store, saved.runs["east-rerun"])
    archive.save()
    recorded = _saved_experiments(saved)

    latency = ArchivedMetric("seven-day mean page latency v1", "ms", untransformed=True)
    _add_program(archive, metrics={"revenue": REVENUE, "latency": latency}, replace=True)
    archive.save()
    saved_file = json.loads((saved.root / "archive.json").read_text())
    assert "latency" in saved_file["programs"]["checkout-v1"]["metrics"]
    assert saved_file["experiments"] == recorded
