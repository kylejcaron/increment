"""Import boundaries of the rebuilt package, read from the source without importing it.

Nothing under ``incr/`` imports today's package, and a unit (a package ``incr/<unit>/``)
imports, of ``incr``, only the core (the modules directly under ``incr/``) and itself.
"""

import ast
from pathlib import Path

INCR = Path(__file__).parents[1] / "incr"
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
