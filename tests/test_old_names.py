"""Code and files of 0.1: what they are told, as the package has kept its name and not its calls."""

import re
from importlib import import_module
from operator import attrgetter
from pathlib import Path

import pytest

import increment as incr

STAY = 'pip install "increment<0.2"'
LINES = {  # what people wrote -> the call they are told
    "increment.from_frame(df)": "incr.analyze(",
    "increment.run": "incr.analyze(",
    "increment.power.required_sample_size(baseline=None, relative_mde=0.1)": "incr.sample_size",
    "from increment import from_frame, run, MetricSpec": "incr.analyze(",
    "from increment import MetricSpec": "incr.mean(",
    "from increment import estimators": "incr.Baseline",
    "from increment.power import required_sample_size": "incr.sample_size",
    "from increment.estimators import Baseline": "incr.Baseline",
    "import increment.workflows": "incr.health.check",
    "import increment.tables; increment.tables.readout_table": "print(result)",
    "from increment.store import ParquetResultsStore": "incr.Store(",
    "from increment.errors import InvalidRequestError": "incr.InvalidArgument",
    "from increment.assignment import compile_allocation": "incr.assignment.compile(",
    "from increment.dashboard import dashboard_html": "incr.dashboard.html(",
    "from increment.frame import from_unit_panel": "incr.analyze(",
    "import increment.semantics.models": "incr.warehouse.load(",
    "from increment.estimation.encouragement import wald": "incr.analyze",
}


@pytest.mark.parametrize("line", LINES)
def test_a_line_of_0_1_is_told_the_new_call(line):
    with pytest.raises((ImportError, AttributeError)) as told:
        exec(f"import increment\n{line}", {})
    assert LINES[line] in str(told.value) and STAY in str(told.value)


KEPT = {  # a class that kept its name, with keywords of 0.1 -> what it is told, and what works
    "Randomized": (
        {"control_group": "c", "allocation": {"c": 1, "t": 1}, "allocation_scheme": "blocked"},
        "incr.analyze(",
        {"allocation": {"c": 1, "t": 1}, "scheme": "blocked"},
    ),
    "Encouragement": (
        {"control_group": "c", "uptake": "took", "exclusion_restriction": "it is only seen there"},
        "exclusion=",
        {"uptake": "took", "exclusion": "it is only seen there"},
    ),
    "Observational": (
        {"control_group": "c", "adjustment": ["age"], "gate": None},
        "adjust=",
        {"adjust": ["age"]},
    ),
    "Metric": ({"name": "spend", "type": "mean", "fact": "spend"}, "incr.mean(", None),
}


@pytest.mark.parametrize("name", KEPT)
def test_a_keyword_of_0_1_is_told_what_took_its_place(name):
    old, said, new = KEPT[name]
    with pytest.raises(incr.InvalidArgument) as told:
        getattr(incr, name)(**old)
    assert (told.value.code, told.value.value) == ("invalid_option", old[told.value.field])
    assert said in str(told.value) and STAY in str(told.value) and "moving.md" in str(told.value)
    assert new is None or getattr(incr, name)(**new)
    with pytest.raises(TypeError, match="colour"):  # nobody ever had it: an ordinary mistake
        getattr(incr, name)(colour=1)


KEPT_FILES = "assignment dashboard errors logged_policy overlap plan store switchback tables"


@pytest.mark.parametrize("module", KEPT_FILES.split())
def test_a_name_that_is_not_listed_leads_to_the_page_of_old_names(module):
    """0.1 had hundreds, such as `overlap.OverlapPlan`; a mistake of today is told the same."""
    page = rf"increment\.{module}.*0\.1: https://\S+/docs/moving\.md"
    with pytest.raises(ImportError, match=page):
        exec(f"from increment.{module} import OverlapPlan", {})
    found = import_module(f"increment.{module}")
    assert not hasattr(found, "OverlapPlan") and getattr(found, "OverlapPlan", None) is None


def test_a_name_nobody_ever_had_is_an_ordinary_mistake():
    for name in ("from_frme", "power_curve"):
        with pytest.raises(AttributeError) as told:
            getattr(incr, name)
        assert STAY not in str(told.value)
    with pytest.raises(ModuleNotFoundError):
        import_module("increment.estimator")


def test_asking_whether_a_name_is_there_gets_an_answer():
    assert callable(incr.power) and not hasattr(incr, "from_frame")
    assert "power" in dir(incr) and "from_frame" not in dir(incr)


def test_every_call_that_is_named_exists():
    from increment import _moved

    named = {
        call for text in _moved.NOW.values() for call in re.findall(r"\bincr\.([\w.]+\w)", text)
    }
    assert named and all(attrgetter(call)(incr) for call in named)
    assert (Path(__file__).parents[1] / "docs" / "moving.md").exists()


def listed():
    """Each module of 0.1 in a first column of `moving.md`, alone and with each name beside it."""
    page = Path(__file__).parents[1] / "docs" / "moving.md"
    modules, found = [], set()
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith(("**", "| `")):  # a row without a module goes on with the one above
            cell = line.split("|")[1] if line.startswith("|") else line
            modules = re.findall(r"`(increment\.[\w.]+)`", cell) or modules
            names = re.findall(r"`(?!increment\.)([A-Za-z]\w*)", cell) if line[0] == "|" else []
            found |= {(module, name) for module in modules for name in ["", *names]}
    return sorted(found)


def answered(module, name):
    """Whether a name is told what took its place, or is public under the same name today."""
    try:
        found = import_module(module)
        return not name or bool(getattr(found, name)) and name in getattr(found, "__all__", ())
    except (ImportError, AttributeError) as told:
        return STAY in str(told)


def test_every_name_of_a_module_on_the_page_is_answered():
    names = listed()
    assert {("increment.workflows", "materialize"), ("increment.store", "Run")} <= set(names)
    assert [".".join(filter(None, one)) for one in names if not answered(*one)] == []


@pytest.mark.parametrize(
    "written",
    [
        b"PAR1 increment.run_manifest.v2 \xff PAR1",
        b"PAR1 increment.moments_format \xff PAR1",
        b'{"kind":"increment.readout","schema_version":2}',
        b'{"version":2,"registration_id":"a","parent_id":null,"prefix_id":"b"}',
        b'{"schema_version":1,"experiment_id":"a","source_refs":[]}',
    ],
    ids=["run", "totals", "rows", "look", "experiment"],
)
def test_a_file_of_0_1_is_told_from_any_other(written, tmp_path):
    path = tmp_path / "saved"
    path.write_bytes(written)
    with pytest.raises(incr.StaleArtifact) as told:
        incr.load(path)
    assert STAY in str(told.value)


def test_a_folder_of_runs_of_0_1_is_not_an_empty_store(tmp_path):
    (tmp_path / "notes.parquet").touch()
    assert incr.Store(tmp_path).runs().shape[0] == 0
    (tmp_path / f"{'7de9fbc8' * 8}.parquet").touch()
    with pytest.raises(incr.StaleArtifact) as told:
        incr.Store(tmp_path)
    assert told.value.field == "place" and STAY in str(told.value)
