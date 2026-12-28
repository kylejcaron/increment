"""`incr.warehouse`: definitions kept in files, and the SQL an analysis sends."""

from increment import _units
from increment.analysis import needs_of
from increment.spec import Spec

try:
    from increment.warehouse.api import statement
    from increment.warehouse.definitions import Definitions, load
except ModuleNotFoundError as absent:
    if absent.name not in ("ibis", "pyarrow", "yaml"):
        raise
    route = 'pip install "increment[warehouse]" and Ibis for your warehouse, as "ibis-framework[snowflake]"'
    message = f"incr.warehouse needs {absent.name!r}, which is not installed: {route}"
    raise ModuleNotFoundError(message, name=absent.name) from None

__all__ = ["Definitions", "load", "sql"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


def sql(data: object, spec: Spec) -> str:
    """The one statement that `incr.analyze(data, spec)` sends to the warehouse; nothing runs. The
    log of a switchback's schedule, where it is a table too, is read by itself before.
    """
    if own := _units.find(spec.design.kind, "sql"):
        return own(data, spec)
    return statement(data, spec, needs_of(data, spec))
