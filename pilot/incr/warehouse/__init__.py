"""`incr.warehouse`: definitions kept in files, and the SQL an analysis sends."""

from incr.analysis import needs_of
from incr.spec import Spec
from incr.warehouse.api import statement
from incr.warehouse.definitions import Definitions, load

__all__ = ["Definitions", "load", "sql"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


def sql(data: object, spec: Spec) -> str:
    """The one statement that `incr.analyze(data, spec)` sends to the warehouse; nothing runs."""
    return statement(data, spec, needs_of(data, spec))
