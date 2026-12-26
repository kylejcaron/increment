"""Import boundaries of the rebuilt package, read from the source without importing it.

Nothing under ``incr/`` imports today's package. A unit (a package ``incr/<unit>/``) imports, of
``incr``, only the core (the modules directly under ``incr/``) and itself; the core imports no unit
but through the table of ``_units.py``, whose entries are loaded here. The package loads its own
public names when they are first used.
"""

import ast
import inspect
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest
from incr import _units

INCR = Path(__file__).parents[1] / "incr"
HEAVY = ("increment", "pydantic", "numpy", "scipy", "narwhals")
UNITS = {path.name for path in INCR.iterdir() if path.is_dir() and path.name != "__pycache__"}


def imported(path: Path) -> set[str]:
    """Every dotted path a file imports: ``from a import b`` is ``a`` and ``a.b``; dots resolved."""
    package = path.relative_to(INCR.parent).parts[:-1]
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            anchor = package[: len(package) - node.level + 1] if node.level else ()
            base = ".".join([*anchor, *filter(None, [node.module])])
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    return found


def crossings(folder: Path, top: str, second: set[str] | None = None) -> list[str]:
    """Imports below ``folder`` of ``top``, or of ``top.<one of second>``, as ``file: path``."""
    return sorted(
        f"{path.relative_to(INCR)}: {name}"
        for path in folder.rglob("*.py")
        for name in imported(path)
        for parts in [name.split(".")]
        if parts[0] == top and (second is None or parts[1:2] and parts[1] in second)
    )


def test_nothing_imports_todays_package():
    assert not crossings(INCR, "increment")


def test_a_unit_imports_only_the_core_and_itself():
    found = [
        line for unit in sorted(UNITS) for line in crossings(INCR / unit, "incr", UNITS - {unit})
    ]
    assert not found, found


def test_the_core_imports_no_unit():
    found = [
        f"{path.name}: {name}"
        for path in INCR.glob("*.py")
        for name in imported(path)
        if name.startswith("incr.") and name.split(".")[1] in UNITS
    ]
    assert not found, found


def test_only_the_two_tables_import_by_name():
    found = {
        str(path.relative_to(INCR))
        for path in INCR.rglob("*.py")
        for name in imported(path)
        if name in ("importlib", "importlib.import_module")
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
        if function is not None and parameters is not None:
            assert tuple(inspect.signature(function).parameters) == parameters, name


@pytest.mark.parametrize("name", _units.NAMESPACES)
def test_a_namespace_is_reached_from_the_package(name):
    assert getattr(import_module("incr"), name) is import_module(_units.NAMESPACES[name])


def test_importing_the_package_is_light_and_loads_no_unit_and_nothing_of_today():
    code = "import sys, incr; print(*sys.modules)"
    ran = subprocess.run(
        [sys.executable, "-c", code], cwd=INCR.parent, capture_output=True, text=True, check=True
    )
    loaded = ran.stdout.split()
    units = tuple(f"incr.{unit}" for unit in UNITS)
    unwanted = [m for m in loaded if m.split(".")[0] in HEAVY or m in units]
    assert "incr" in loaded and not unwanted, unwanted


def test_a_type_checker_sees_the_names_a_user_gets():
    """The imports under TYPE_CHECKING name what is loaded at first use, from the same place."""
    package = import_module("incr")
    shown = {
        (alias.asname, node.module)
        for block in ast.parse((INCR / "__init__.py").read_text()).body
        if isinstance(block, ast.If)
        for node in block.body
        for alias in node.names
    }
    assert {name for name, _ in shown} == set(package.__all__) <= set(dir(package))
    for name, home in shown:
        assert getattr(package, name) is getattr(import_module(home), name)


def test_no_public_name_is_also_a_module():
    """Loading a module puts it on the package under its own name, in place of a function."""
    assert not set(import_module("incr").__all__) & {path.stem for path in INCR.iterdir()}
