"""Ossie rules: the format version, names and value types."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

from .models import ValueType

VERSION = "0.3.0.dev0"

# Ossie's Time and Opaque have no catalog type.
CATALOG_TYPES: Mapping[str, ValueType] = MappingProxyType(
    {
        "String": "string",
        "Integer": "integer",
        "Decimal": "number",
        "Float": "number",
        "Boolean": "boolean",
        "Date": "date",
        "DateTime": "timestamp",
        "DateTimeTz": "timestamp",
    }
)

_PART = r'"(?:[^"]|"")+"|[^\s".()]+'
_DOTTED = re.compile(rf"(?:{_PART})(?:\.(?:{_PART}))*")


def name_key(name: str, *, quoted: bool = False) -> str:
    """Return the text by which Ossie compares names: upper case unless quoted."""
    return name if quoted else name.upper()


def split_name(text: str) -> tuple[str, ...]:
    """Split a dotted name into parts as written, or return nothing for other text."""
    return tuple(re.findall(_PART, text)) if _DOTTED.fullmatch(text) else ()


def unquote(part: str) -> tuple[str, bool]:
    """Return the spelling of one written name, and whether it was quoted."""
    if len(part) > 2 and part[0] == part[-1] == '"':
        return part[1:-1].replace('""', '"'), True
    return part, False


def as_written(name: str, *, quoted: bool) -> str:
    """Return a name as it appears in Ossie SQL, the inverse of `unquote`."""
    return '"' + name.replace('"', '""') + '"' if quoted else name


def written_key(part: str) -> str:
    """Return the comparison text of one name as written, with any quotes."""
    name, quoted = unquote(part)
    return name_key(name, quoted=quoted)
