"""Read Ossie SQL expressions into a small typed form.

Only this module uses sqlglot, and only inside functions, because it is an optional dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Literal

from ._ossie_spec import (
    RESERVED,
    VALUE_FUNCTIONS,
    as_written,
    name_key,
    split_name,
    unquote,
    written_key,
)
from .formula import Operator
from .models import FilterValue

if TYPE_CHECKING:
    from sqlglot import exp

type _Comparison = Literal["eq", "ne", "lt", "le", "gt", "ge"]
type _LiteralKind = Literal["boolean", "string", "number", "date"]

# Each comparison by its sqlglot key, and the same comparison with its sides exchanged.
_COMPARISONS: dict[str, tuple[_Comparison, _Comparison]] = {
    "eq": ("eq", "eq"),
    "neq": ("ne", "ne"),
    "lt": ("lt", "gt"),
    "lte": ("le", "ge"),
    "gt": ("gt", "lt"),
    "gte": ("ge", "le"),
}
_ARITHMETIC: dict[str, Operator] = {"add": "+", "sub": "-", "mul": "*", "div": "/"}

_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

# Formula text gives each operation its own parentheses, and Python reads at most 200 levels.
# A reference to a dataset metric puts one expression inside another.
_MAX_DEPTH = 90


@dataclass(frozen=True, slots=True)
class FieldRef:
    """A field, or a column of the dataset's table when `physical`."""

    dataset: str | None  # As written, with any quotes.
    name: str
    quoted: bool
    physical: bool  # Written as source.column.

    @property
    def may_be_function(self) -> bool:
        """Whether SQL also reads the name as a function that is called without parentheses."""
        return self.dataset is None and not self.quoted and name_key(self.name) in VALUE_FUNCTIONS


@dataclass(frozen=True, slots=True)
class Condition:
    field: FieldRef
    op: _Comparison | Literal["in"]
    value: FilterValue
    literal: _LiteralKind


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
class Negation[Leaf]:
    operand: Tree[Leaf]


@dataclass(frozen=True, slots=True)
class Binary[Leaf]:
    operator: Operator
    left: Tree[Leaf]
    right: Tree[Leaf]


type Tree[Leaf] = Leaf | Number | Negation[Leaf] | Binary[Leaf]
type Expression = Tree[Aggregate | MetricRef]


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
    try:
        return _expression(_parse(sql), 0)
    except RecursionError as exc:
        raise UnsupportedExpression("the expression is nested too deeply") from exc


def parse_field(sql: str) -> str | None:
    """Return the column that a field expression names, or None when it is computed."""
    name = sql.strip()
    if _PLAIN_NAME.fullmatch(name) and name_key(name) not in RESERVED | VALUE_FUNCTIONS:
        return name  # sqlglot reads some of these, such as comment, as the start of a statement.
    try:
        ref = _field(_parse(sql))
    except UnsupportedExpression:
        return None
    if ref is None or ref.dataset is not None or ref.may_be_function:
        return None
    return ref.name


def parse_table(sql: str) -> str | None:
    """Return a dotted table name without quotes, or None for a query."""
    names = [unquote(part)[0] for part in split_name(sql)]
    if any("." in name for name in names):
        raise UnsupportedExpression(f"{sql!r} has a dot inside a quoted name")
    return ".".join(names) or None


def is_date(text: str) -> bool:
    """Say whether text is a calendar date written as YYYY-MM-DD."""
    try:
        return date.fromisoformat(text).isoformat() == text
    except ValueError:
        return False


def _check_tokens(sql: str) -> None:
    """Refuse malformed SQL that sqlglot repairs instead of reporting."""
    import sqlglot
    from sqlglot.tokens import TokenType

    tokens = sqlglot.tokenize(sql)
    kinds = [token.token_type for token in tokens]
    if kinds.count(TokenType.WHEN) != kinds.count(TokenType.THEN):
        raise UnsupportedExpression("each WHEN needs a THEN")
    ends = (None, TokenType.R_PAREN, TokenType.COMMA, TokenType.SEMICOLON)
    padded = [None, *kinds, None, None]
    for i in range(len(kinds)):
        before, kind, after, second = padded[i : i + 4]
        if kind == TokenType.COMMA:
            if before in (None, TokenType.L_PAREN) or after in ends:
                raise UnsupportedExpression("a comma has no value on one side")
        elif kind == TokenType.DOT:
            if after == TokenType.NUMBER and tokens[i].end + 1 != tokens[i + 1].start:
                raise UnsupportedExpression("a decimal point is apart from its digits")
        elif kind == TokenType.FILTER:
            if after == TokenType.L_PAREN and second != TokenType.WHERE:
                raise UnsupportedExpression("a FILTER needs the form FILTER (WHERE condition)")
        elif kind == TokenType.NOT:
            if after == TokenType.NULL and before != TokenType.IS:
                raise UnsupportedExpression("NOT NULL needs the form IS NOT NULL")
        elif kind == TokenType.ALIAS and after in ends:
            raise UnsupportedExpression("AS has no name after it")
        elif kind == TokenType.PLUS and after in ends:
            raise UnsupportedExpression("a plus sign has no value after it")


def _parse(sql: str) -> exp.Expr:
    import sqlglot
    from sqlglot.errors import SqlglotError

    try:
        _check_tokens(sql)
        statements = sqlglot.parse(sql)
    except UnsupportedExpression:
        raise
    except (SqlglotError, RecursionError, ValueError) as exc:  # sqlglot raises both kinds.
        raise UnsupportedExpression(f"{sql!r} is not valid SQL") from exc
    if len(statements) != 1 or statements[0] is None:
        raise UnsupportedExpression(f"{sql!r} is not one SQL expression")
    return statements[0].unnest()


def _expression(node: exp.Expr, depth: int) -> Expression:
    from sqlglot import exp

    if depth > _MAX_DEPTH:
        raise UnsupportedExpression(f"the expression nests more than {_MAX_DEPTH} operations")
    node = node.unnest()
    if (aggregate := _aggregate(node)) is not None:
        return aggregate
    if isinstance(node, exp.Literal) and not node.is_string:
        return Number(_number(node.this))
    if isinstance(node, exp.Neg):
        return Negation(_expression(node.this, depth + 1))
    if (operator := _ARITHMETIC.get(node.key)) is not None:
        right = node.expression.unnest()
        # A formula is already undefined where it divides by zero.
        if operator == "/" and isinstance(right, exp.Nullif) and _is_number(right.expression, "0"):
            right = right.this
        return Binary(operator, _expression(node.this, depth + 1), _expression(right, depth + 1))
    if (
        isinstance(node, exp.Anonymous)
        and isinstance(node.this, str)
        and node.this.upper() == "AGG"
    ):
        ref = _field(node.expressions[0]) if len(node.expressions) == 1 else None
        if ref is not None and ref.dataset is not None:
            return MetricRef(ref.dataset, as_written(ref.name, quoted=ref.quoted))
        raise UnsupportedExpression("AGG takes one name, written as dataset.metric")
    raise UnsupportedExpression(
        f"{node.sql()!r} is not a SUM or COUNT, or arithmetic on them. NULLIF(x, 0) may only be a"
        " divisor"
    )


def _aggregate(node: exp.Expr) -> Aggregate | None:
    """Read a SUM or COUNT with its FILTER, or return None for another expression."""
    from sqlglot import exp

    if isinstance(node, exp.Coalesce) and len(node.expressions) == 1:
        total = _argument(node)
        summed = total.this if isinstance(total, exp.Filter) else total
        if not isinstance(summed, exp.Sum) or not _is_number(node.expressions[0], "0"):
            return None
        node = total
    conditions: tuple[Condition, ...] = ()
    if isinstance(node, exp.Filter):
        conditions = _conditions(node.expression.this)
        node = node.this
    if isinstance(node, exp.Sum):
        aggregate = _sum(_argument(node))
    elif isinstance(node, exp.Count) and not node.expressions:
        aggregate = _count(_argument(node))
    else:
        return None
    return replace(aggregate, conditions=aggregate.conditions + conditions)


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
        return Aggregate("count_rows", None, names_table=False)
    if isinstance(argument, exp.Case):
        test, value = _branch(argument, zero_otherwise=True)
        if _is_number(value, "1") and (field := _present_field(test)) is not None:
            return Aggregate("count_field", field)
        aggregate = _sum(value)
        return replace(
            aggregate, conditions=_conditions(test) + aggregate.conditions, names_table=True
        )
    raise UnsupportedExpression(f"SUM({argument.sql()}) does not add up one field")


def _count(argument: exp.Expr) -> Aggregate:
    from sqlglot import exp

    if isinstance(argument, exp.Star) and not any(argument.args.values()):
        return Aggregate("count_rows", None, names_table=False)
    if isinstance(argument, exp.Case):
        test, value = _branch(argument, zero_otherwise=False)
        if _is_number(value, "1"):
            return Aggregate("count_rows", None, _conditions(test))
    counted = argument
    if isinstance(argument, exp.Distinct) and len(argument.expressions) == 1:
        counted = argument.expressions[0].unnest()
    if (field := _field(counted)) is not None:
        return Aggregate("count_field", field)
    raise UnsupportedExpression(f"COUNT({argument.sql()}) does not count one field")


def _branch(case: exp.Case, *, zero_otherwise: bool) -> tuple[exp.Expr, exp.Expr]:
    """Return the test and value of CASE WHEN test THEN value END."""
    from sqlglot import exp

    branches = case.args["ifs"]
    if case.args.get("this") is not None or len(branches) != 1:
        raise UnsupportedExpression("a CASE must have the form CASE WHEN condition THEN value END")
    default = case.args.get("default")
    if (
        default is not None
        and not isinstance(default, exp.Null)
        and not (zero_otherwise and _is_number(default, "0"))
    ):
        allowed = (
            "Only ELSE 0 or NULL is allowed in a SUM" if zero_otherwise else "COUNT also counts it"
        )
        raise UnsupportedExpression(f"a CASE has ELSE {default.sql()}. {allowed}")
    return branches[0].this.unnest(), branches[0].args["true"].unnest()


def _present_field(test: exp.Expr) -> FieldRef | None:
    """Return the field of a test written as field IS NOT NULL."""
    from sqlglot import exp

    if isinstance(test, exp.Not) and isinstance(test.this, exp.Is):
        null_test = test.this
        if isinstance(null_test.expression, exp.Null):
            return _field(null_test.this)
    return None


def _conditions(test: exp.Expr) -> tuple[Condition, ...]:
    """Read comparisons joined by AND, in written order."""
    from sqlglot import exp

    found: list[Condition] = []
    pending = [test]
    while pending:
        node = pending.pop().unnest()
        if isinstance(node, exp.And):
            pending += (node.expression, node.this)
        else:
            found.append(_condition(node))
    return tuple(found)


def _condition(node: exp.Expr) -> Condition:
    from sqlglot import exp

    if (field := _field(node)) is not None:
        return Condition(field, "eq", True, "boolean")
    if isinstance(node, exp.In):
        field = _field(node.this.unnest())
        literals = [_literal(item.unnest()) for item in node.expressions]
        values = tuple(literal[0] for literal in literals if literal is not None)
        kinds = {literal[1] for literal in literals if literal is not None}
        if field is not None and len(kinds) == 1 and len(values) == len(literals):
            return Condition(field, "in", values, kinds.pop())
    elif (operators := _COMPARISONS.get(node.key)) is not None:
        left, right = node.this.unnest(), node.expression.unnest()
        op, exchanged = operators
        if (field := _field(left)) is None:
            field, right, op = _field(right), left, exchanged
        literal = _literal(right)
        if field is not None and literal is not None:
            value, kind = literal
            if kind != "boolean" or op in ("eq", "ne"):
                return Condition(field, op, value, kind)
    raise UnsupportedExpression(
        f"the condition {node.sql()!r} is not supported. Use true/false fields, comparisons of a"
        " field with a value, and IN lists, joined by AND"
    )


def _literal(node: exp.Expr) -> tuple[str | bool | int | float, _LiteralKind] | None:
    """Return the value and kind of a literal, or None for another expression."""
    from sqlglot import exp

    if isinstance(node, exp.Boolean):
        return bool(node.this), "boolean"
    if isinstance(node, exp.Literal):
        return (node.this, "string") if node.is_string else (_number(node.this), "number")
    if isinstance(node, exp.Neg):
        operand = node.this.unnest()
        if isinstance(operand, exp.Literal) and not operand.is_string:
            return -_number(operand.this), "number"
    # DATE 'x' is also read as a cast. TRY_CAST is a subclass.
    if type(node) is exp.Cast and node.is_type("date"):
        text = node.this
        if isinstance(text, exp.Literal) and text.is_string:
            if is_date(text.this):
                return text.this, "date"
            raise UnsupportedExpression(f"{text.this!r} is not a date written as YYYY-MM-DD")
    return None


def _number(text: str) -> int | float:
    """Return the exact value of a numeric literal."""
    try:
        value = int(text) if text.isdigit() else float(text)
        if Decimal(text) == Decimal(repr(value)):
            return value
    except (ValueError, InvalidOperation):  # Python limits integer digits and exponents.
        pass
    raise UnsupportedExpression(f"the number {text} cannot be kept exactly")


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
