"""Load a catalog and locate invalid declarations in the input file."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from ._document import CatalogError, Document, read_document
from ._ossie_import import Declarations, imported_file, resolve_import
from .models import Catalog

__all__ = ["CatalogError", "imported_files", "load"]


def imported_files(path: str | Path) -> tuple[Path, ...]:
    """Return the resolved paths that a metrics file imports, without reading them."""
    document = read_document(Path(path))
    data = document.data
    if not isinstance(data, dict) or "import" not in data:
        return ()
    return (imported_file(data.get("import"), document).resolve(),)


def _merge(document: Document, native: dict[str, object], imported: Declarations) -> None:
    """Add the imported declarations to the native ones, refusing a name present in both."""
    formula_names = imported.measures.keys() | imported.metrics.keys()
    for section in ("sources", "measures", "metrics"):
        native.setdefault(section, {})
    for section, declarations in imported._asdict().items():
        own = native.get(section, {})
        if not isinstance(own, dict):
            continue
        taken = formula_names if section in ("measures", "metrics") else declarations
        for name in map(str, own):
            if name in taken:
                route = "" if taken is declarations else ", or rename the metric with a map in use"
                raise document.error(
                    (section, name),
                    "ossie_name_conflict",
                    f"{name!r} is also an imported name. Rename this declaration{route}.",
                )
        if declarations:
            native[section] = declarations | own


def load(path: str | Path) -> Catalog:
    """Read and validate a versioned YAML catalog from disk, including what it imports."""
    document = read_document(Path(path))
    data = document.data
    unimported: dict[str, str] = {}
    if isinstance(data, dict) and "import" in data:
        data = dict(data)
        imported, unimported = resolve_import(data.pop("import"), document)
        _merge(document, data, imported)
    try:
        return Catalog.model_validate(data)
    except ValidationError as exc:
        error = exc.errors(include_url=False)[0]
        code = str(error["type"])
        if code not in (
            "invalid_formula",
            "unknown_reference",
            "formula_cycle",
            "invalid_population",
            "wrong_filter_source",
            "invalid_filter_value",
            "invalid_filter_operator",
            "invalid_reference_name",
            "duplicate_name",
            "invalid_conversion",
            "wrong_population_entity",
        ):
            code = "invalid_definition"
        detail = error["msg"]
        if code == "unknown_reference" and error["loc"][-1] == "source":
            detail = unimported.get(error["input"], detail)
        raise document.error(error["loc"], code, detail) from exc
