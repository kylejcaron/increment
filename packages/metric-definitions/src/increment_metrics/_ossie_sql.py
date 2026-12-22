"""Read Ossie SQL expressions into a small typed form.

Only this module uses sqlglot, and only inside functions, because it is an optional dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ._ossie_spec import as_written, split_name, unquote, written_key
from .formula import Operator
from .models import FilterValue

if TYPE_CHECKING:
    from sqlglot import exp


@dataclass(frozen=True, slots=True)
class FieldRef:
    """A field, or a column of the dataset's table when `physical`."""

    dataset: str | None  # As written, with any quotes.
    name: str
    quoted: bool
    physical: bool  # Written as source.column.


@dataclass(frozen=True, slots=True)
class Condition:
    field: FieldRef
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "in"]
    value: FilterValue
    literal: Literal["boolean", "string", "number", "date"]


@dataclass(frozen=True, slots=True)
class Aggregate:
    kind: Literal["sum", "count_field", "count_rows"]
    field: FieldRef | None
    conditions: tuple[Condition, ...] = ()
    names_table: bool = True  # False when only a FILTER mentions a dataset.


@dataclass(frozen=True, slots=True)
class MetricRef:
    dataset: str
    name: str


@dataclass(frozen=True, slots=True)
class Number:
    value: int | float


@dataclass(frozen=True, slots=True)
class Negation:
    operand: Expression


@dataclass(frozen=True, slots=True)
class Binary:
    operator: Operator
    left: Expression
    right: Expression


type Expression = Aggregate | MetricRef | Number | Negation | Binary


class UnsupportedExpression(ValueError):
    """SQL that has no equivalent in the catalog; the message says what is unsupported."""


def parser_installed() -> bool:
    try:
        import sqlglot  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def parse_metric(sql: str) -> Expression:
    """Read a metric expression."""
    from sqlglot import exp

    node = _parse(sql)
    if isinstance(node, exp.Coalesce) and len(node.expressions) == 1:
        total = _argument(node)
        if isinstance(total, exp.Sum) and _is_number(node.expressions[0], "0"):
            node = total
    if isinstance(node, exp.Sum):
        return _sum(_argument(node))
    if isinstance(node, exp.Count) and not node.expressions:
        return _count(_argument(node))
    raise UnsupportedExpression(f"{sql!r} is not one SUM or COUNT")


def parse_field(sql: str) -> str | None:
    """Return the column that a field expression names, or None when it is computed."""
    try:
        ref = _field(_parse(sql))
    except UnsupportedExpression:
        return None
    return ref.name if ref is not None and ref.dataset is None else None


def parse_table(sql: str) -> str | None:
    """Return a dotted table name without quotes, or None for a query."""
    names = [unquote(part)[0] for part in split_name(sql)]
    if any("." in name for name in names):
        raise UnsupportedExpression(f"{sql!r} has a dot inside a quoted name")
    return ".".join(names) or None


def _parse(sql: str) -> exp.Expr:
    import sqlglot
    from sqlglot.errors import SqlglotError

    try:
        statements = sqlglot.parse(sql)
    except (SqlglotError, RecursionError) as exc:
        raise UnsupportedExpression(f"{sql!r} is not valid SQL") from exc
    if len(statements) != 1 or statements[0] is None:
        raise UnsupportedExpression(f"{sql!r} is not one SQL expression")
    return statements[0].unnest()


def _argument(call: exp.Expr) -> exp.Expr:
    argument = call.args.get("this")
    if argument is None:
        raise UnsupportedExpression(f"{call.sql()} has no argument")
    return argument.unnest()


def _sum(argument: exp.Expr) -> Aggregate:
    from sqlglot import exp

    if (field := _field(argument)) is not None:
        return Aggregate("sum", field)
    if _is_number(argument, "1"):
        return Aggregate("count_rows", None)
    if isinstance(argument, exp.Case):
        return Aggregate("count_field", _present_field(argument))
    raise UnsupportedExpression(f"SUM({argument.sql()}) does not add up one field")


def _count(argument: exp.Expr) -> Aggregate:
    from sqlglot import exp

    if isinstance(argument, exp.Star) and not any(argument.args.values()):
        return Aggregate("count_rows", None)
    counted = argument
    if isinstance(argument, exp.Distinct) and len(argument.expressions) == 1:
        counted = argument.expressions[0].unnest()
    if (field := _field(counted)) is not None:
        return Aggregate("count_field", field)
    raise UnsupportedExpression(f"COUNT({argument.sql()}) does not count one field")


def _present_field(case: exp.Case) -> FieldRef:
    """Return the field of CASE WHEN field IS NOT NULL THEN 1 ELSE 0 END."""
    from sqlglot import exp

    default = case.args.get("default")
    branches = case.args["ifs"]
    if case.this is None and len(branches) == 1 and (default is None or _is_number(default, "0")):
        test = branches[0].this.unnest()
        if isinstance(test, exp.Not) and _is_number(branches[0].args["true"], "1"):
            null_test = test.this
            if isinstance(null_test, exp.Is) and isinstance(null_test.expression, exp.Null):
                field = _field(null_test.this)
                if field is not None:
                    return field
    raise UnsupportedExpression("a condition inside SUM is not supported")


def _field(node: exp.Expr) -> FieldRef | None:
    from sqlglot import exp

    if not isinstance(node, exp.Column) or node.args.get("join_mark"):
        return None
    *qualifiers, name = node.parts
    if len(qualifiers) > 1 or not isinstance(name, exp.Identifier):
        return None
    dataset = as_written(qualifiers[0].name, quoted=_quoted(qualifiers[0])) if qualifiers else None
    physical = dataset is not None and written_key(dataset) == "SOURCE"
    return FieldRef(dataset, name.name, _quoted(name), physical)


def _quoted(identifier: exp.Expr) -> bool:
    return bool(identifier.args.get("quoted"))


def _is_number(node: exp.Expr, text: str) -> bool:
    from sqlglot import exp

    return isinstance(node, exp.Literal) and not node.is_string and node.this == text
