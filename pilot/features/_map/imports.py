"""Record which files under increment/ import which.

usage: imports.py OUT.json

Each edge is importer -> imported with a kind:
  top   module-level import, runs when the importer is imported
  lazy  import inside a function body, or named in a lazy-export table
  type  under `if TYPE_CHECKING:`, never runs
`from pkg import name` resolves to pkg/name.py when that is a module,
otherwise to pkg/__init__.py (or pkg.py).
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RANK = {"top": 0, "lazy": 1, "type": 2}


def module_name(path: str) -> str:
    parts = path[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class Visitor(ast.NodeVisitor):
    """Collect the package files one file imports, with the kind of each import."""

    def __init__(self, path: str, modules: dict[str, str]) -> None:
        self.path = path
        self.modules = modules
        name = module_name(path)
        self.package = name if path.endswith("__init__.py") else name.rpartition(".")[0]
        self.depth = 0
        self.type_checking = 0
        self.edges: set[tuple[str, str]] = set()

    def _add(self, name: str) -> None:
        while name and name not in self.modules:
            name = name.rpartition(".")[0]
        if not name or self.modules[name] == self.path:
            return
        kind = "type" if self.type_checking else ("lazy" if self.depth else "top")
        self.edges.add((self.modules[name], kind))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == "increment":
                self._add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            base = self.package.split(".")
            base = base[: len(base) - (node.level - 1)]
            module = ".".join(base + ([node.module] if node.module else []))
        else:
            module = node.module or ""
        if module.split(".")[0] != "increment":
            return
        for alias in node.names:
            full = f"{module}.{alias.name}"
            self._add(full if full in self.modules else module)

    def visit_If(self, node: ast.If) -> None:
        if ast.unparse(node.test) not in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
            self.generic_visit(node)
            return
        self.type_checking += 1
        for child in node.body:
            self.visit(child)
        self.type_checking -= 1
        for child in node.orelse:
            self.visit(child)

    def _function(self, node: ast.AST) -> None:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function
    visit_Lambda = _function

    def visit_Call(self, node: ast.Call) -> None:
        if (
            ast.unparse(node.func) in {"importlib.import_module", "import_module"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith("increment")
        ):
            self.depth += 1
            self._add(node.args[0].value)
            self.depth -= 1
        self.generic_visit(node)


def graph() -> dict[str, dict[str, str]]:
    """For each file, the files it imports and the strongest kind of each import."""
    files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "increment").rglob("*.py"))
    modules = {module_name(f): f for f in files}
    out: dict[str, dict[str, str]] = {}
    for f in files:
        tree = ast.parse((ROOT / f).read_text())
        visitor = Visitor(f, modules)
        visitor.visit(tree)
        best: dict[str, str] = {}
        for target, kind in visitor.edges:
            if target not in best or RANK[kind] < RANK[best[target]]:
                best[target] = kind
        # module names held as strings: the tables behind the lazy public exports
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            target = modules.get(node.value) if node.value.startswith("increment.") else None
            if target and target != f and best.get(target, "type") == "type":
                best[target] = "lazy"
        out[f] = dict(sorted(best.items()))
    return out


def main(out: Path) -> None:
    edges = graph()
    out.write_text(json.dumps(edges, indent=1, sort_keys=True))
    kinds = {k: sum(1 for e in edges.values() for kind in e.values() if kind == k) for k in RANK}
    print(f"files {len(edges)} edges {kinds}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
