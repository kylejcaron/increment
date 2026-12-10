"""Private SQL projection of assignment identity rows, limited to proved mappings.

The projection renders the five published wire fields for the proved DuckDB domain only:
string, integral or boolean unit identities; string or integral periods, rendered in base 10
by the SQL string cast; signed integral versions within the int64 range; string arms; and
string experiment identifiers.

Dtypes outside that domain are named by uncovered_reasons. The classifier checks dtypes
only. It does not check refusal parity or nullability: null identities, null or empty arms,
null versions, and repeated (unit, version, period) keys are accepted here and must be refused
by the caller, as the native collector refuses them. Strings containing U+0000 are not proved,
because a NUL byte cannot appear in the SQL text the projection generates. Dates, unsigned
versions, clustered publication (key="cluster"), and warehouses other than DuckDB are not
covered by the local proof. The Postgres, BigQuery and Snowflake conformance wrappers run the
same probe when credentials are present; they are not executed in the local suite.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import ibis

from increment.errors import CapabilityError, raiser, refusals

_REFUSALS = refusals(
    CapabilityError,
    {
        "query.assignment_identity.dtype_uncovered": (
            "assignment identity columns outside the supported types: {reasons}; "
            "cast them to string or integer columns"
        ),
    },
)
_raise = raiser(_REFUSALS)

_CONTROL_ESCAPES = {"\x08": "\\b", "\t": "\\t", "\n": "\\n", "\x0c": "\\f", "\r": "\\r"}


def _json_string(text: Any) -> Any:
    """JSON-quote a string expression with the escapes json.dumps emits for U+0001 to U+001F."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    for code in range(1, 32):
        char = chr(code)
        escaped = escaped.replace(char, _CONTROL_ESCAPES.get(char, f"\\u{code:04x}"))
    return ibis.literal('"', type="string") + escaped + ibis.literal('"', type="string")


def _identity(column: Any) -> Any:
    dtype = column.type()
    if dtype.is_string():
        return column
    if dtype.is_integer():
        return column.cast("string")
    return column.isnull().ifelse(
        ibis.null("string"),
        column.ifelse(ibis.literal("True", type="string"), ibis.literal("False", type="string")),
    )


def _period(column: Any) -> Any:
    text = column if column.type().is_string() else column.cast("string")
    return column.isnull().ifelse(ibis.literal("null", type="string"), _json_string(text))


def uncovered_reasons(schema: Mapping[str, Any], roles: Mapping[str, str]) -> tuple[str, ...]:
    """Name every column whose dtype the projection does not prove, so callers can report it."""
    reasons: list[str] = []
    experiment = schema[roles["experiment"]]
    if not experiment.is_string():
        reasons.append(f"experiment dtype {experiment} is not proved")
    identity = roles.get("unit")
    if identity is None:
        reasons.append("unit role is absent; the projection requires one")
    elif not (
        schema[identity].is_string()
        or schema[identity].is_integer()
        or schema[identity].is_boolean()
    ):
        reasons.append(f"unit identity dtype {schema[identity]} is not proved")
    period = roles.get("period")
    if period is None:
        reasons.append("period role is absent; the projection requires one")
    elif not (schema[period].is_string() or schema[period].is_integer()):
        reasons.append(f"period dtype {schema[period]} is not proved")
    if not schema[roles["version"]].is_signed_integer():
        reasons.append(f"version dtype {schema[roles['version']]} is not proved")
    if not schema[roles["arm"]].is_string():
        reasons.append(f"arm dtype {schema[roles['arm']]} is not proved")
    return tuple(reasons)


def project_assignment_identity(relation: Any, *, experiment: str, roles: Mapping[str, str]) -> Any:
    """Project one experiment's rows to the published wire columns.

    Raises CapabilityError ``query.assignment_identity.dtype_uncovered`` with the uncovered_reasons when the relation falls outside the proved domain.
    """
    reasons = uncovered_reasons(relation.schema(), roles)
    if reasons:
        _raise("query.assignment_identity.dtype_uncovered", reasons="; ".join(reasons))
    scoped = relation.filter(relation[roles["experiment"]] == experiment)
    return scoped.select(
        experiment_id=ibis.literal(experiment, type="string"),
        unit_id=_identity(scoped[roles["unit"]]),
        version=scoped[roles["version"]].cast("int64"),
        period=_period(scoped[roles["period"]]),
        arm=scoped[roles["arm"]],
    )
