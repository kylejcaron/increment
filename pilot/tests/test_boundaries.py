"""Import boundaries of the rebuilt package, read from the source without importing it.

Nothing under ``incr/`` imports today's package. A unit is a folder of ``incr/`` or a file that
``_units.py`` names; every other file is the core. A unit imports, of ``incr``, only the core and
itself; the core imports no unit but through the tables of ``_units.py``, which are loaded here. The
package loads its own public names when they are first used.
"""

import ast
import collections
import inspect
import json
import os
import shutil
import subprocess
import sys
from functools import cache
from importlib import import_module
from pathlib import Path

import pytest
from incr import _units

INCR = Path(__file__).parents[1] / "incr"
HEAVY = ("increment", "pydantic", "numpy", "scipy", "narwhals")
UNITS = {path.name for path in INCR.iterdir() if path.is_dir() and path.name != "__pycache__"}
UNITS |= {name.split(".")[1] for name in (_units.UNITS | _units.NAMESPACES | _units.NAMES).values()}


@cache
def parsed(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def imported(path: Path) -> set[str]:
    """Every dotted path a file imports: ``from a import b`` is ``a`` and ``a.b``; dots resolved."""
    package = path.relative_to(INCR.parent).parts[:-1]
    found = set()
    for node in ast.walk(parsed(path)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            anchor = package[: len(package) - node.level + 1] if node.level else ()
            base = ".".join([*anchor, *filter(None, [node.module])])
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    return found


@cache
def imports() -> list[tuple[str, str, list[str]]]:
    """Every import under ``incr/``: the file, the unit or core module it is in, and the path."""
    return [
        (str(path.relative_to(INCR)), path.relative_to(INCR).parts[0].removesuffix(".py"), parts)
        for path in sorted(INCR.rglob("*.py"))
        for parts in (name.split(".") for name in sorted(imported(path)))
    ]


def test_nothing_imports_todays_package():
    assert not [(file, path) for file, _, path in imports() if path[0] == "increment"]


def test_no_file_imports_a_unit_but_the_units_own():
    found = [
        (file, path)
        for file, home, path in imports()
        if file != "__init__.py"  # it names them for type checkers, which a test below checks
        if path[0] == "incr" and path[1:] and path[1] in UNITS - {home}
    ]
    # The package shows a type checker the public classes that live in a unit.
    named = {home.split(".")[1] for home in _units.NAMES.values()}
    found = [(file, path) for file, path in found if file != "__init__.py" or path[1] not in named]
    assert not found, found


def test_a_class_name_means_one_thing():
    homes = collections.defaultdict(list)
    for path in sorted(INCR.rglob("*.py")):
        for node in parsed(path).body:
            if isinstance(node, ast.ClassDef):
                homes[node.name.lstrip("_")].append(str(path.relative_to(INCR)))
    twice = {name: files for name, files in homes.items() if len(files) > 1}
    # Words of the API page, under `incr` and under `incr.switchback`.
    assert twice.keys() == {"Baseline"}, twice


def test_only_the_two_tables_import_by_name():
    found = {
        file
        for file, _, path in imports()
        if path in (["importlib"], ["importlib", "import_module"])
    }
    calls = {
        str(path.relative_to(INCR))
        for path in INCR.rglob("*.py")
        if "__import__" in path.read_text()
    }
    assert found | calls <= {"_units.py", "__init__.py"}


@pytest.mark.parametrize("word", _units.UNITS)
def test_a_unit_loads_and_takes_what_the_core_passes(word):
    unit = import_module(_units.UNITS[word])
    for name, parameters in _units.FUNCTIONS.items():
        function = getattr(unit, name, None)
        if function is not None:
            assert tuple(inspect.signature(function).parameters) == parameters, name


@pytest.mark.parametrize("name", _units.NAMESPACES)
def test_a_namespace_is_reached_from_the_package(name):
    assert getattr(import_module("incr"), name) is import_module(_units.NAMESPACES[name])


@pytest.mark.integration
def test_importing_the_package_is_light_and_loads_no_unit_and_nothing_of_today():
    code = "import sys, incr; print(*sys.modules)"
    ran = subprocess.run(
        [sys.executable, "-c", code], cwd=INCR.parent, capture_output=True, text=True, check=True
    )
    loaded = ran.stdout.split()
    units = tuple(f"incr.{unit}" for unit in UNITS)
    unwanted = [m for m in loaded if m.split(".")[0] in HEAVY or m in units]
    assert "incr" in loaded and not unwanted, unwanted


def _package(root: Path) -> Path:
    """As much of the package as `import incr` loads, in a folder of its own."""
    (root / "incr").mkdir(parents=True)
    for name in ("__init__.py", "_units.py", "errors.py"):
        shutil.copy(INCR / name, root / "incr")
    return root


def _installed(site: Path, origin: dict | None = None) -> Path:
    """What an installer writes of version 1.2.3 beside the packages, and where it had it from."""
    held = site / "increment-1.2.3.dist-info"
    held.mkdir(parents=True)
    (held / "METADATA").write_text("Metadata-Version: 2.1\nName: increment\nVersion: 1.2.3\n")
    packages = ["incr/__init__.py,sha256=0,1"] if (site / "incr").exists() else []
    (held / "RECORD").write_text("\n".join(packages))
    if origin is not None:
        (held / "direct_url.json").write_text(json.dumps(origin))
    return site


def _editable(root: Path, *, editable: bool = True) -> dict:
    return {"url": root.as_uri(), "dir_info": {"editable": True} if editable else {}}


INSTALLS = {  # the folders on the path, in order, and what a package there says it is
    "a wheel": (lambda at: [_installed(_package(at / "site"))], "1.2.3"),
    "a checkout before a wheel": (
        lambda at: [_package(at / "mine"), _installed(_package(at / "site"))],
        "unreleased",
    ),
    "a checkout beside a release without it": (
        lambda at: [_package(at / "mine"), _installed(at / "site")],
        "unreleased",
    ),
    "a checkout alone": (lambda at: [_package(at / "mine")], "unreleased"),
    "an editable install": (
        lambda at: [
            _installed(at / "site", _editable(at / "my (own) copy")),
            _package(at / "my (own) copy"),
        ],
        "1.2.3",
    ),
    "an editable install of another checkout": (
        lambda at: [
            _package(at / "mine"),
            _installed(at / "site", _editable(_package(at / "other"))),
        ],
        "unreleased",
    ),
    "the checkout a wheel was built from": (
        lambda at: [
            _package(at / "mine"),
            _installed(_package(at / "site"), _editable(at / "mine", editable=False)),
        ],
        "unreleased",
    ),
    "a wheel behind the leavings of another": (
        lambda at: [_installed(at / "old"), _installed(_package(at / "site"))],
        "1.2.3",
    ),
}


@pytest.mark.parametrize("lost", ["METADATA", "direct_url.json"])
def test_a_damaged_install_still_loads(lost, tmp_path):
    site = _installed(_package(tmp_path))
    (site / "increment-1.2.3.dist-info" / lost).write_text("{")
    ran = [sys.executable, "-S", "-c", "import incr; print(incr.__version__)"]
    given = {"env": {"PYTHONPATH": str(site)}, "capture_output": True, "text": True}
    said = subprocess.run(ran, **given, check=True, cwd=tmp_path).stdout.strip()
    assert said == "unreleased"


@pytest.mark.parametrize("install", INSTALLS)
def test_the_version_is_that_of_the_install_the_running_file_lies_in(install, tmp_path):
    lay_out, said = INSTALLS[install]
    path = os.pathsep.join(map(str, lay_out(tmp_path)))
    # Without the environment's own packages, among which another build may be.
    ran = [sys.executable, "-S", "-c", "import incr; print(incr.__version__)"]
    given = {"env": {"PYTHONPATH": path}, "cwd": tmp_path, "capture_output": True, "text": True}
    assert subprocess.run(ran, **given, check=True).stdout.strip() == said


def test_a_type_checker_sees_the_names_a_user_gets():
    """The imports under TYPE_CHECKING name what is loaded at first use, from the same place."""
    package = import_module("incr")
    shown = {
        (alias.asname, node.module)
        for block in parsed(INCR / "__init__.py").body
        if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
        for node in block.body
        for alias in node.names
    }
    names = {*package.__all__, *_units.NAMESPACES}
    assert {name for name, _ in shown} == names <= set(dir(package))
    for name, home in shown:
        assert getattr(package, name) is getattr(import_module(home), name)


def test_no_public_name_is_also_a_module():
    """Loading a module puts it on the package under its own name, in place of a function."""
    assert not set(import_module("incr").__all__) & {path.stem for path in INCR.iterdir()}


@pytest.mark.integration
@pytest.mark.parametrize("used", ["warehouse.load", "Exposures", "measure"])
def test_without_the_warehouse_extra_it_says_what_to_install(used):
    asks = f"import sys; sys.modules['ibis'] = None; import incr; incr.{used}"
    given = {"cwd": INCR.parent, "capture_output": True, "text": True}
    said = subprocess.run([sys.executable, "-c", asks], **given).stderr
    assert 'pip install "increment[warehouse]"' in said.splitlines()[-1]
