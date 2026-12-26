"""What an analysis gives back: its rows, the frames made of them, the printed table and the file."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date as Date
from html import escape
from importlib.util import find_spec
from os import PathLike
from types import UnionType
from typing import NoReturn, get_args, get_origin

import narwhals as nw

from incr.cells import Effect, Note, Row
from incr.design import label
from incr.errors import check_choice, refuse
from incr.plan import Decision
from incr.reading import BACKENDS
from incr.sample_ratio import SampleRatio
from incr.segments import SHOWN
from incr.spec import Spec, read_file, write_file

KEYS = ("metric", "segment", "date", "estimand", "arm")
KINDS = {str: nw.String, float: nw.Float64, int: nw.Int64, bool: nw.Boolean, Date: nw.Date}


@dataclass(frozen=True, slots=True, kw_only=True)
class ResultRow:
    """One row: every column of full detail as an attribute, None where there is no value."""

    metric: str | None
    segment: str | None = None
    date: Date | None = None
    estimand: str | None = None
    arm: str | None
    control: float | None = None  # the arms' plain averages, ratios or rates
    treatment: float | None = None
    effect: float | None = None  # of the trio below that `scale` names
    effect_lower: float | None = None
    effect_upper: float | None = None
    scale: str | None = None
    confidence: float | None = None
    p_value: float | None = None
    finding: str | None = None
    reason: str | None = None  # why a value is missing
    control_arm: str | None = None
    n_control: int | None = None
    n_treatment: int | None = None
    lift: float | None = None
    lift_lower: float | None = None
    lift_upper: float | None = None
    diff: float | None = None
    diff_lower: float | None = None
    diff_upper: float | None = None
    se: float | None = None  # of the effect; a lift's is on the log scale, as its interval is
    df: float | None = None
    role: str | None = None
    alternative: str | None = None
    method: str | None = None
    selected: bool | None = None  # None: not selected together with others
    clusters_control: int | None = None
    clusters_treatment: int | None = None
    successes_control: int | None = None
    successes_treatment: int | None = None
    extra: Mapping[str, object] = field(default_factory=dict)  # what one feature or test adds

    def __getattr__(self, name: str) -> object:
        """A column a feature added."""
        if name != "extra" and name in self.extra:
            return self.extra[name]
        raise AttributeError(f"a result's row has no column {name!r}")


# The columns after the keys, the default frame's first.
COLUMNS = tuple(one.name for one in fields(ResultRow) if one.name not in (*KEYS, "extra"))
DEFAULT = COLUMNS[: COLUMNS.index("reason") + 1]
MOVED = ("treatment", "p_value")  # to full detail, one for each further key: twelve is the limit
TYPES = {one.name: get_args(one.type)[0] for one in fields(ResultRow) if one.name != "extra"}


def result_row(row: Row, control: str) -> ResultRow:
    """A finished row with its effects spread out over columns."""
    lift, diff = row.lift or Effect(), row.diff or Effect()
    shown = {"lift": lift, "diff": diff, "own": row.own or Effect()}[row.scale]
    clusters, successes = row.clusters or (None, None), row.successes or (None, None)
    return ResultRow(
        **row.key._asdict(),
        control=row.control,
        treatment=row.treatment,
        effect=shown.point,
        effect_lower=shown.lower,
        effect_upper=shown.upper,
        scale=row.scale,
        confidence=shown.confidence,
        p_value=row.p_value,
        finding=row.finding,
        reason=row.reason,
        control_arm=control,
        n_control=row.n_control,
        n_treatment=row.n_treatment,
        lift=lift.point,
        lift_lower=lift.lower,
        lift_upper=lift.upper,
        diff=diff.point,
        diff_lower=diff.lower,
        diff_upper=diff.upper,
        se=shown.se,
        df=shown.df,
        role=row.role,
        alternative=row.alternative,
        method=row.method,
        selected=row.selected,
        clusters_control=clusters[0],
        clusters_treatment=clusters[1],
        successes_control=successes[0],
        successes_treatment=successes[1],
        extra=dict(row.extra),
    )


@dataclass(frozen=True, slots=True, repr=False)
class Result:
    """The answer of one analysis: a row per metric and treatment arm, and the decision."""

    rows: tuple[ResultRow, ...]
    spec: Spec  # the analysis as declared
    decision: Decision
    sample_ratio: SampleRatio
    notes: tuple[Note, ...] = ()  # cautions: none changes a number
    provenance: Mapping[str, str | None] = field(default_factory=dict, compare=False)
    # the release that made it, when, and the data's snapshot identifier if it has one
    backend: str | None = None  # the library the data came in

    def to_frame(self, detail: str = "default", backend: str | None = None) -> object:
        """The rows as a dataframe, in the data's own library unless `backend` names another.

        The default has at most twelve columns; `detail="full"` has every one.
        """
        backend = backend or self.backend or next(filter(find_spec, BACKENDS))
        check_choice("backend", backend, BACKENDS)
        names = self._names(detail)
        columns = {name: [getattr(row, name, None) for row in self.rows] for name in names}
        # pandas holds a null in a column of whole numbers or booleans only untyped: left as built.
        typed = [
            nw.col(name).cast(KINDS[kind])
            for name, kind in ((name, _type(name, held)) for name, held in columns.items())
            if backend != "pandas" or kind not in (int, bool) or None not in columns[name]
        ]
        return nw.from_dict(columns, backend=backend).with_columns(typed).to_native()

    def row(
        self,
        *,
        metric: str | None = None,
        arm: object = None,
        segment: object = None,
        date: Date | str | None = None,
        estimand: str | None = None,
    ) -> ResultRow:
        """The one row with these keys; a key may be left out when every row it leaves shares it."""
        given = {"metric": metric, "arm": arm, "segment": segment, "date": date}
        given |= {"estimand": estimand}
        given = {name: value for name, value in given.items() if value is not None}
        found = self.rows
        for name, value in given.items():
            have = _labels(found, name)
            allowed = have if len(have) <= SHOWN else None
            found = [row for row in found if label(getattr(row, name)) == label(value)]
            if not found:
                code = "unknown_metric" if name == "metric" else "invalid_option"
                refuse(code, field=name, value=value, allowed=allowed, route=_one_of(name, have))
        for name in KEYS:
            have = _labels(found, name)
            if len(have) > 1:
                reason = f"{len(found)} rows have the keys given"
                route = _one_of(name, have)
                refuse("missing_option", field=name, value=None, route=route, reason=reason)
        return found[0]

    def save(self, path: str | PathLike) -> None:
        """Write the result, with its spec, to a file that `incr.load` reads."""
        write_file(path, "result", _plain(self))

    def _names(self, detail: str = "default") -> list[str]:
        """The columns of a frame, in order; a key that no row has is left out."""
        check_choice("detail", detail, ("default", "full"))
        further = [
            name for name in KEYS[1:-1] if any(getattr(row, name) is not None for row in self.rows)
        ]
        moved = MOVED[: len(further)]
        names = ["metric", *further, "arm", *(name for name in DEFAULT if name not in moved)]
        if detail == "full":
            added = dict.fromkeys(name for row in self.rows for name in row.extra)
            names += [*moved, *COLUMNS[len(DEFAULT) :], *added]
        return names

    def _cells(self) -> list[list[str]]:
        """The default columns as text, their names first."""
        names = self._names()
        return [names, *([_text(name, getattr(row, name)) for name in names] for row in self.rows)]

    def _remarks(self) -> list[str]:
        """What a reader of the table must know beside it."""
        found = []
        if any(row.role for row in self.rows):
            reasons = f" ({', '.join(self.decision.reasons)})" if self.decision.reasons else ""
            found.append(f"decision: {self.decision.verdict}{reasons}")
        if self.sample_ratio.finding != "unavailable":
            found.append(f"arm sizes: {self.sample_ratio.finding}")
        for note in self.notes:
            about = " ".join(filter(None, (note.metric, note.segment, note.arm)))
            found.append(f"note: {f'{about}: ' if about else ''}{note.message}")
        return found

    def __repr__(self) -> str:
        """The default frame as a table, then the decision, the arm sizes and the notes."""
        cells = self._cells()
        widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
        lines = ["  ".join(map(str.ljust, line, widths)).rstrip() for line in cells]
        return "\n".join([*lines, *self._remarks()])

    def _repr_html_(self) -> str:
        """The same for a notebook."""
        head, *body = (
            "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in line)
            for tag, line in zip(["th"] + ["td"] * len(self.rows), self._cells(), strict=True)
        )
        rows = "".join(f"<tr>{line}</tr>" for line in body)
        remarks = "".join(f"<p>{escape(line)}</p>" for line in self._remarks())
        table = f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
        return table + remarks


def _labels(rows: Iterable[ResultRow], name: str) -> tuple[str | None, ...]:
    return tuple(dict.fromkeys(label(getattr(row, name)) for row in rows))


def _one_of(name: str, values: Sequence[str | None]) -> str:
    listed = ", ".join(map(repr, values)) if len(values) <= SHOWN else f"{len(values)} labels"
    return f"result.row(..., {name}=<one of {listed}>)"


def _type(name: str, values: Iterable[object]) -> type:
    """What a column holds; a feature's own column holds what its values are, else numbers."""
    if name in TYPES:
        return TYPES[name]
    held = {type(value) for value in values if value is not None}
    return held.pop() if len(held) == 1 else float


def _text(name: str, value: object) -> str:
    """A cell for people: four decimals, or three digits where those would hide the value."""
    if value is None:
        return "null"
    if not isinstance(value, float):
        return str(value)
    if name == "confidence":
        return f"{value:.4g}"
    small = name == "p_value" or 0 < abs(value) < 0.0005 or abs(value) >= 1e9
    return f"{value:.3g}" if small else f"{value:.4f}"


# Files


def load(path: str | PathLike) -> Spec | Result:
    """The spec or the result saved at a path."""
    holds, body = read_file(path)
    if holds == "spec":
        return Spec.from_dict(body)
    if holds != "result":
        _unreadable(path, f"it holds a {holds}, and only a spec or a result can be loaded")
    try:
        result = _made(body, Result, "the result")
        _check_whole(result)
    except ValueError as broken:
        _unreadable(path, str(broken))
    return result


def _plain(value: object) -> object:
    """A result, or a part of one, as plain data."""
    if isinstance(value, Spec):
        return value.to_dict()
    if is_dataclass(value):
        return {one.name: _plain(getattr(value, one.name)) for one in fields(value)}
    if isinstance(value, Mapping):
        return {name: _plain(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return list(map(_plain, value))
    return value.isoformat() if isinstance(value, Date) else value


def _made(saved: object, kind: type, name: str) -> object:
    """What `_plain` described, as the type its field declares; ValueError when it is not that."""
    parts = get_args(kind)
    if isinstance(kind, UnionType):
        return None if saved is None else _made(saved, parts[0], name)
    kind = get_origin(kind) or kind
    if kind is Spec:
        return Spec.from_dict(saved)
    if is_dataclass(kind) and isinstance(saved, dict):
        types = {one.name: one.type for one in fields(kind)}
        if wrong := sorted(types.keys() ^ saved.keys()):
            raise ValueError(f"{name} lacks a field, or has one too many: {', '.join(wrong)}")
        return kind(**{field: _made(saved[field], types[field], field) for field in types})
    if kind is tuple and isinstance(saved, list):
        return tuple(_made(item, parts[0], name) for item in saved)
    if kind is Mapping and isinstance(saved, dict):
        return {key: _made(item, parts[1], name) for key, item in saved.items()}
    if kind is Date and isinstance(saved, str):
        return Date.fromisoformat(saved)
    held = int | float if kind is float else kind
    if not isinstance(saved, held) or (isinstance(saved, bool) and kind not in (bool, object)):
        raise ValueError(f"{name} holds something of another type")
    return saved


def _check_whole(result: Result) -> None:
    """ValueError for a row that the spec beside it could not have given."""
    metrics = {None, *(metric.name for metric in result.spec.metrics or ())}
    sizes, shares = result.sample_ratio, getattr(result.spec.design, "allocation", None)
    arms = {*sizes.counts, *(sizes.expected or shares or ())}
    for row in result.rows:
        if row.metric not in metrics:
            raise ValueError(f"the spec has no metric {row.metric!r}")
        if arms and not {row.arm, row.control_arm} <= arms:
            raise ValueError(f"a row compares {row.arm!r} with {row.control_arm!r}: unknown arms")
        for name in ("effect", "lift", "diff"):
            lower, upper = getattr(row, f"{name}_lower"), getattr(row, f"{name}_upper")
            if None not in (lower, upper) and lower > upper:
                raise ValueError(f"the interval of a row's {name} ends before it begins")


def _unreadable(path: str | PathLike, reason: str) -> NoReturn:
    route = "a file that incr saved, or the same call again and .save(path)"
    refuse("unreadable", field="path", value=str(path), route=route, reason=reason)
