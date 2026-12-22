"""Read YAML documents and locate their values."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml
from yaml.composer import ComposerError
from yaml.error import Mark
from yaml.events import AliasEvent, CollectionStartEvent, ScalarEvent
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from yaml.reader import ReaderError

from .models import Location


class CatalogError(ValueError):
    """Invalid catalog content, with a code and one-based file location."""

    def __init__(self, code: str, path: Path, line: int, column: int, detail: str) -> None:
        self.code = code
        self.path = path
        self.line = line
        self.column = column
        self.detail = detail
        super().__init__(f"{path}:{line}:{column}: {detail}")


_STR_TAG = "tag:yaml.org,2002:str"
_BOOL_TAG = "tag:yaml.org,2002:bool"


class _Loader(yaml.SafeLoader):
    # Values such as "on" and ISO dates are strings unless their declaration says otherwise.
    yaml_implicit_resolvers = {
        char: [
            (tag, pattern)
            for tag, pattern in resolvers
            if tag not in (_BOOL_TAG, "tag:yaml.org,2002:timestamp")
        ]
        for char, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }

    def __init__(self, text: str, *, aliases: bool) -> None:
        super().__init__(text)
        self._aliases = aliases
        self._open: list[str] = []

    def compose_node(self, parent: Node | None, index: int | Node | None) -> Node | None:
        event = self.peek_event()
        if isinstance(event, AliasEvent):
            if not self._aliases:
                raise ComposerError(None, None, "YAML aliases are not supported.", event.start_mark)
            if event.anchor in self._open:
                raise ComposerError(
                    None, None, "A YAML alias cannot contain itself.", event.start_mark
                )
        if isinstance(event, (ScalarEvent, CollectionStartEvent)) and event.tag is not None:
            raise ComposerError(
                None, None, "Explicit YAML tags are not supported.", event.start_mark
            )
        anchor = event.anchor if isinstance(event, CollectionStartEvent) else None
        if anchor is not None:
            self._open.append(anchor)
        node = super().compose_node(parent, cast(int, index))  # PyYAML's stub narrows index.
        if anchor is not None:
            self._open.pop()
        return node


_Loader.add_implicit_resolver(_BOOL_TAG, re.compile(r"^(?:true|false)$"), list("tf"))


def _at(path: Path, mark: Mark | None, code: str, detail: str) -> CatalogError:
    return CatalogError(
        code, path, mark.line + 1 if mark else 1, mark.column + 1 if mark else 1, detail
    )


def _index(node: Node, path: Path) -> dict[Location, Mark]:
    marks: dict[Location, Mark] = {}
    entered: set[int] = set()  # Nested aliases reach one node by exponentially many paths.
    pending: list[tuple[Node, Location]] = [(node, ())]
    while pending:
        child, location = pending.pop()
        marks[location] = child.start_mark
        if id(child) in entered:
            continue
        entered.add(id(child))
        if isinstance(child, MappingNode):
            names: set[str] = set()
            for key, item in child.value:
                if not isinstance(key, ScalarNode) or key.tag != _STR_TAG:
                    raise _at(
                        path, key.start_mark, "invalid_key", "Use a string as the mapping key."
                    )
                if key.value in names:
                    raise _at(
                        path, key.start_mark, "duplicate_key", f"Duplicate key {key.value!r}."
                    )
                names.add(key.value)
                pending.append((item, (*location, key.value)))
        elif isinstance(child, SequenceNode):
            pending.extend((item, (*location, i)) for i, item in enumerate(child.value))
    return marks


@dataclass(frozen=True, slots=True)
class Document:
    """Parsed YAML with the position of its values.

    The contents of a value that aliases repeat have positions under only one of its uses.
    """

    path: Path
    data: object
    marks: Mapping[Location, Mark]

    def error(self, location: Location, code: str, detail: str) -> CatalogError:
        """Report `detail` at `location`, or at its nearest enclosing value.

        Skips parts without a position, such as the union tags that Pydantic inserts.
        """
        found: Location = ()
        for part in location:
            if (*found, part) in self.marks:
                found = (*found, part)
        return _at(self.path, self.marks[found], code, detail)


def read_document(path: Path, *, aliases: bool = False) -> Document:
    """Read one YAML document; `aliases` permits anchors and their references."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeError as exc:
        raise _at(path, None, "invalid_yaml", str(exc)) from exc
    try:
        loader = _Loader(text, aliases=aliases)
    except ReaderError as exc:
        line = text.count("\n", 0, exc.position) + 1
        column = exc.position - text.rfind("\n", 0, exc.position)
        raise CatalogError("invalid_yaml", path, line, column, str(exc)) from exc
    try:
        node = loader.get_single_node()
        if node is None:
            raise _at(path, None, "invalid_definition", "Supply a versioned mapping.")
        marks = _index(node, path)
        data = loader.construct_document(node)
    except yaml.MarkedYAMLError as exc:
        raise _at(path, exc.problem_mark, "invalid_yaml", exc.problem or str(exc)) from exc
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        if isinstance(exc, CatalogError):
            raise
        raise _at(path, None, "invalid_yaml", str(exc)) from exc
    finally:
        loader.dispose()
    return Document(path, data, marks)
