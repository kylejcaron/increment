"""The experiment archive file: programs, registrations and saving."""

import copy
import json
import pickle
import shutil
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from increment.errors import CodedError, InvalidRequestError
from increment.portfolio.archive import ArchivedMetric, ExperimentArchive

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


def _add_program(archive, name="checkout-v1"):
    archive.add_program(
        name,
        intervention_class="checkout",
        intervention="new checkout",
        comparator="current checkout",
        population="eligible checkout accounts",
        observation_window="first seven days after assignment",
        randomization_unit="account",
        control="current",
        treatment="new",
        one_fixed_look=True,
        independent_units=True,
        metrics={
            "revenue": ArchivedMetric(
                "seven-day revenue per assigned account v1",
                "USD",
                untransformed=True,
                finite_variance=True,
                positive_ratio_scale=True,
            )
        },
    )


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
