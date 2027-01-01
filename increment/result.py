"""What an analysis gives back: its rows, the frames made of them, the printed table and the file."""

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import UTC, datetime
from datetime import date as Date
from functools import partial
from os import PathLike
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin

from increment import _units, cells, sample_ratio, words
from increment.cells import NUMBERED, Day, Decision, Effect, Note, Row
from increment.design import label
from increment.errors import ALTERNATIVES, SHOWN, check_choice, keep, one_of, refuse
from increment.metrics import Metric
from increment.sample_ratio import SampleRatio
from increment.spec import (
    Spec,
    check_moment,
    file_text,
    parse_file,
    spec_in,
    unreadable,
    write_file,
)
from increment.tables import Piece, Printed, as_frame, as_told

KEYS = ("metric", "segment", "date", "estimand", "arm")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResultRow:
    """One row: every column of full detail as an attribute, None where there is no value."""

    metric: str | None
    segment: str | None = None
    date: Day | None = None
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
    log_lift_se: float | None = None  # of log(1 + lift); None: its test has no error
    diff: float | None = None
    diff_lower: float | None = None
    diff_upper: float | None = None
    diff_se: float | None = None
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
    extra: Mapping[str, object] = field(default_factory=dict)
    # what one feature or test adds; a name that starts with "_" is saved and never shown.
    # A segment's row holds log_lift_df and diff_df.

    def __getattr__(self, name: str) -> object:
        """A column a feature added."""
        if name != "extra" and name in self.extra:
            return self.extra[name]
        raise AttributeError(f"a result's row has no column {name!r}")

    def __repr__(self) -> str:
        """Every column by its name, the added ones last."""
        held = {name: getattr(self, name) for name in (*KEYS, *COLUMNS)} | _shown(self.extra)
        return f"ResultRow({', '.join(f'{name}={value!r}' for name, value in held.items())})"


def _shown(extra: Mapping[str, object]) -> dict[str, object]:
    """The added columns that a reader sees, in a frame or in print."""
    return {name: value for name, value in extra.items() if not name.startswith("_")}


# The columns of a segment's row that hold the degrees of freedom of its errors, by scale.
DEGREES = {"lift": "log_lift_df", "diff": "diff_df"}

# The columns after the keys, the default frame's first.
COLUMNS = tuple(one.name for one in fields(ResultRow) if one.name not in (*KEYS, "extra"))
DEFAULT = COLUMNS[: COLUMNS.index("reason") + 1]
MOVED = ("treatment", "p_value")  # to full detail, one for each further key: twelve is the limit
# The same by day, where both averages are drawn as lines and no row concludes anything.
MOVED_BY_DAY = ("p_value", "confidence", "treatment")
# Reasons that leave no verdict for a role, so the note that a role gives none is not said.
_NO_VERDICT = {"incomplete_scope", "split_scope", "allocation_not_checked"}


def result_row(row: Row, control: str) -> ResultRow:
    """A finished row with its effects spread out over columns."""
    lift, diff = row.lift or Effect(), row.diff or Effect()
    shown = {"lift": lift, "diff": diff, "own": row.own or Effect()}[row.scale]
    clusters, successes = row.clusters or (None, None), row.successes or (None, None)
    extra = dict(row.extra)
    if row.key.segment is not None:
        extra |= {DEGREES["lift"]: lift.df, DEGREES["diff"]: diff.df}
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
        log_lift_se=lift.se,
        diff=diff.point,
        diff_lower=diff.lower,
        diff_upper=diff.upper,
        diff_se=diff.se,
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
        extra=extra,
    )


@dataclass(frozen=True, slots=True, repr=False)
class Result(Printed):
    """The answer of one analysis: a row per metric and treatment arm, and the decision."""

    rows: tuple[ResultRow, ...]
    spec: Spec  # the analysis as declared
    decision: Decision
    sample_ratio: SampleRatio
    notes: tuple[Note, ...] = ()  # cautions: none changes a number
    provenance: Mapping[str, str | None] = field(default_factory=dict, compare=False)
    # the release that made it, when, from what data, and when its plan was saved, if in a file
    backend: str | None = None  # the library the data came in
    unfilled: tuple[str, ...] = ()  # default columns the design never fills: left out of the frame
    look: Mapping[str, object] | None = None  # what the next look needs of this one; None: no look
    loaded: bool = field(default=False, init=False, compare=False)  # it was read from a file

    def to_frame(self, detail: str = "default", backend: str | None = None) -> Any:
        """The rows as a dataframe, in the data's own library unless `backend` names another.

        The default has at most twelve columns; `detail="full"` has every one.
        """
        return as_frame(self.rows, self.columns(detail), backend or self.backend)

    def row(
        self,
        *,
        metric: str | None = None,
        arm: object = None,
        segment: object = None,
        date: Day | None = None,
        estimand: str | None = None,
    ) -> ResultRow:
        """The one row with these keys; a key may be left out when every row it leaves shares it."""
        given = {"metric": metric, "arm": arm, "segment": segment, "date": date}
        found = rows_with(self.rows, "result.row", **given, estimand=estimand)
        for name in KEYS:
            have = _labels(found, name)
            if len(have) > 1:
                reason = f"{len(found)} rows have the keys given"
                route = f"result.row(..., {one_of(name, have)})"
                refuse("missing_option", field=name, value=None, route=route, reason=reason)
        return found[0]

    def save(self, path: str | PathLike) -> None:
        """Write the result, with its spec, to a file that `incr.load` reads."""
        write_file(path, "result", as_plain(self))

    def columns(self, detail: str = "default") -> list[str]:
        """The columns of a frame, in order; a key that no row has is left out."""
        check_choice("detail", detail, ("default", "full"))
        further = [
            name for name in KEYS[1:-1] if any(getattr(row, name) is not None for row in self.rows)
        ]
        moved = (MOVED_BY_DAY if "date" in further else MOVED)[: len(further)]
        left_out = (*moved, *self.unfilled)
        names = ["metric", *further, "arm", *(name for name in DEFAULT if name not in left_out)]
        if detail == "full":
            added = dict.fromkeys(name for row in self.rows for name in _shown(row.extra))
            names += [*dict.fromkeys(left_out), *COLUMNS[len(DEFAULT) :], *added]
        return names

    def _remarks(self) -> list[str]:
        """What a reader of the table must know beside it."""
        found, said = [], [row.reason for row in self.rows]
        if any(row.role for row in self.rows):
            arms = self.decision.arms if len(self.decision.arms) > 1 else {}
            each = {"decision": self.decision}
            each |= {f"decision for {arm}": one for arm, one in arms.items()}
            said = [*(code for one in each.values() for code in one.reasons), *said]
            found += [f"{name}: {self._said(one)}" for name, one in each.items()]
            found += self._on_prediction()
        elif not _NO_VERDICT & {*self.decision.reasons} and any(
            metric.kind != "custom" for metric in self.spec.metrics
        ):  # not where a role gives no verdict: by=, trend=, arm sizes no test can check, custom
            found.append(f"decision: {cells.NO_ROLE}")
        if self.sample_ratio.finding != "unavailable":
            found.append(f"arm sizes: {self.sample_ratio.said}")
        if self.loaded:
            found.append(f"plan: {self._planned()}")
        if any(row.method == "exact" and _at_floor(row.p_value) for row in self.rows):
            floor = f"{2 * cells.EXACT_FLOOR:.0e}"
            found.append(
                f"p_value: one of {floor} or less, of a conversion tested exactly, says at most that"
            )
        means = cells.DECISION_REASONS | cells.REASONS  # a statistic of your own has its own words
        found += [f"{code}: {means[code]}" for code in dict.fromkeys(said) if code in means]
        return [*found, *_noted(self.notes)]

    def _on_prediction(self) -> list[str]:
        """That a verdict rests on a long-term metric, where one was reached and does."""
        roles = ("primary", "guardrail")
        predicted = [one.name for one in self.spec.metrics if one.index and one.role in roles]
        verdicts = {one.verdict for one in (self.decision, *self.decision.arms.values())}
        if not predicted or verdicts == {"not_evaluated"}:
            return []
        return [f"{words.explain('verdict_on_prediction')} Predicted: {', '.join(predicted)}."]

    def _planned(self) -> str:
        """When the plan was made, as far as a file can tell someone who was not there."""
        planned, made = self.provenance.get("plan_saved"), self.provenance.get("created")
        if planned is None:
            return "the file does not show when it was made"
        used = f" and this result made on {_minute(made)}" if made else ""
        return f"saved on {_minute(planned)}{used}; the file says so, which is no proof"

    def _said(self, decided: cells.Verdict) -> str:
        """A verdict with its reasons, their metrics and the margins of these."""
        margins = {
            metric.name: f"{metric.name} with {name}={margin!r}"
            for metric in self.spec.metrics
            for name in ("margin_lift", "margin_diff")
            if (margin := getattr(metric, name)) is not None
        }
        return decided._line(margins)

    def _parts(self) -> list[Piece]:
        """The default frame as a table, then the decision, the arm sizes, what each reason means and
        the notes.
        """
        return [*as_told(self.rows, self.columns()), *self._remarks()]


def _noted(notes: Iterable[cells.Note]) -> list[str]:
    """Each note's line; one that several metrics share is printed once, with all their names."""
    shared: dict[tuple, list[cells.Note]] = {}
    for note in notes:
        about = note.metric is None, note.arm, note.segment, note.date
        shared.setdefault((note.code, note.message, *about), []).append(note)
    lines = []
    for same in shared.values():
        names = ", ".join(dict.fromkeys(one.metric for one in same if one.metric is not None))
        lines.append(str(replace(same[0], metric=names or None)))
    return lines


def _at_floor(p_value: float | None) -> bool:
    return p_value is not None and p_value < 2.01 * cells.EXACT_FLOOR


def _minute(moment: str) -> str:
    return f"{datetime.fromisoformat(moment).astimezone(UTC):%Y-%m-%d %H:%M} UTC"


def _labels(rows: Iterable[ResultRow], name: str) -> tuple[str | None, ...]:
    return tuple(dict.fromkeys(label(getattr(row, name)) for row in rows))


def rows_with(rows: Sequence[ResultRow], call: str, **keys: object) -> Sequence[ResultRow]:
    """The rows with the keys that are not None; a key that none of them has is refused."""
    for name, value in keys.items():
        if value is None:
            continue
        have = _labels(rows, name)
        allowed = have if len(have) <= SHOWN else None
        rows = [row for row in rows if label(getattr(row, name)) == label(value)]
        if not rows:
            code = "unknown_metric" if name == "metric" else "invalid_option"
            route = f"{call}(..., {one_of(name, have)})"
            refuse(code, field=name, value=value, allowed=allowed, route=route)
    return rows


# Files


def load(path: str | PathLike) -> Any:
    """The spec, result, summary, targeting rule or surrogate index saved at a path."""
    if Path(path).is_dir():
        route = f"incr.Store({str(path)!r}).load('<experiment>') for a result a store keeps there, "
        route += "or incr.load('<one file>')"
        reason = "it is a folder, and one file is loaded"
        refuse("unreadable", field="path", value=str(path), route=route, reason=reason)
    saved = parse_file(Path(path).read_bytes(), str(path))
    if saved["holds"] == "summary":
        from increment.summary import summary_in  # here, so that a result opens without NumPy

        return summary_in(saved["body"], str(path))
    if own := _units.find(saved["holds"], "load"):
        try:
            return own(saved["body"])
        except ValueError as broken:
            unreadable(str(path), str(broken))
        except (TypeError, KeyError, AttributeError):  # a value of a spec, which is no file
            unreadable(str(path), f"it holds a {saved['holds']}, and no such file is saved")
    return (spec_in if saved["holds"] == "spec" else made_of)(saved, str(path))


def made_of(saved: Mapping[str, object], source: str) -> Result:
    """The result in the keys of a saved file, checked; `source` is where the file was."""
    if saved["holds"] != "result":
        known = "a spec, a result, a summary, a targeting rule or a surrogate index"
        reason = f"it holds a {saved['holds']}, and only {known} can be loaded"
        unreadable(source, reason)
    try:
        result = from_plain(saved["body"], Result, "the result")
        _check_whole(result)
    except ValueError as broken:
        unreadable(source, str(broken))
    keep(result, loaded=True)
    keep(result.spec, saved=result.provenance.get("plan_saved"))  # a next look goes on with it
    return result


def text_of(result: Result, **beside: object) -> str:
    """The file `Result.save` writes, as text, with further keys beside the result."""
    return file_text("result", as_plain(result), **beside)


def as_plain(value: object) -> object:
    """A result, a summary or a part of one as plain data."""
    if isinstance(value, Spec):
        return value.to_dict()
    if isinstance(value, Metric):
        return Spec(metrics=[value]).to_dict()["metrics"][0]
    if is_dataclass(value):
        return {
            one.name: as_plain(getattr(value, one.name))
            for one in fields(value)
            if one.init and not (one.name == "by_cluster" and getattr(value, one.name) is None)
        }
    if isinstance(value, Mapping) and any(isinstance(name, tuple) for name in value):
        return [[as_plain(name), as_plain(item)] for name, item in value.items()]
    if isinstance(value, Mapping):
        return {name: as_plain(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return list(map(as_plain, value))
    if type(value).__name__ == "ndarray":  # by name: a saved result opens without NumPy
        return value.tolist()
    return value.isoformat() if isinstance(value, Date) else value


def from_plain(saved: object, kind: type, name: str, *, gaps: bool = False) -> object:
    """What `as_plain` described, as the type its field declares; ValueError when it is not that.

    With `gaps`, null where a number has to be is NaN, which a file cannot hold.
    """
    parts, made = get_args(kind), partial(from_plain, gaps=gaps)
    if isinstance(kind, UnionType):
        if Date in parts and (not isinstance(saved, str) or NUMBERED.fullmatch(saved)):
            parts = [part for part in parts if isinstance(saved, part)] or parts  # a day such as d9
        return None if saved is None else made(saved, parts[0], name)
    kind = get_origin(kind) or kind
    if kind is Spec:
        return Spec.from_dict(saved)
    if kind is Metric:
        return Spec.from_dict({"metrics": [saved]}).metrics[0]
    if is_dataclass(kind) and isinstance(saved, dict):
        types = {one.name: one.type for one in fields(kind) if one.init}
        # Moments saved before clusters kept their rows lack them, and have none.
        if wrong := sorted((types.keys() ^ saved.keys()) - ({"by_cluster"} - saved.keys())):
            raise ValueError(f"{name} lacks a field, or has one too many: {', '.join(wrong)}")
        return kind(**{one: made(saved[one], types[one], one) for one in types if one in saved})
    if isinstance(saved, list) and kind.__name__ == "ndarray":
        return saved
    if isinstance(saved, list) and issubclass(kind, tuple):
        named = getattr(kind, "_fields", ())  # those of a NamedTuple
        parts = tuple(kind.__annotations__[one] for one in named) or parts
        parts = parts[:1] * len(saved) if parts[-1] is ... else parts
        if len(saved) != len(parts):
            raise ValueError(f"{name} holds {len(saved)} values, not {len(parts)}")
        found = [made(item, part, name) for item, part in zip(saved, parts, strict=True)]
        return kind(*found) if named else tuple(found)
    if kind is Mapping and isinstance(saved, list) and parts[0] is not str:
        pairs = made(saved, tuple[tuple[parts], ...], name)
        if len(dict(pairs)) < len(pairs):
            raise ValueError(f"{name} holds the same key twice")
        return dict(pairs)
    if kind is Mapping and isinstance(saved, dict):
        return {key: made(item, parts[1], f"{name}.{key}") for key, item in saved.items()}
    if kind in (Date, datetime) and isinstance(saved, str):
        return kind.fromisoformat(saved)
    if gaps and kind is float and saved is None:
        return math.nan
    held = int | float if kind is float else kind
    if not isinstance(saved, held) or (isinstance(saved, bool) and kind not in (bool, object)):
        raise ValueError(f"{name} holds something of another type")
    if isinstance(saved, float) and not math.isfinite(saved):
        raise ValueError(f"{name} holds a number that is not finite")
    return saved


def _check_whole(result: Result) -> None:
    """ValueError for a word that no result has, or a row the spec beside it could not have given."""
    for name in ("created", "plan_saved"):
        check_moment(result.provenance.get(name))
    metrics = {metric.name: metric for metric in result.spec.metrics or ()}
    sizes, shares = result.sample_ratio, getattr(result.spec.design, "allocation", None)
    arms = {*sizes.counts, *(sizes.expected or shares or ())}
    _known("finding of the arm sizes", sizes.finding, sample_ratio.FINDINGS)
    _known("reason", sizes.reason, {None, *sample_ratio.REASONS})
    for one in (result.decision, *result.decision.arms.values()):
        _known("verdict", one.verdict, cells.VERDICTS)
        for reason in one.reasons:
            _known("reason", reason, cells.DECISION_REASONS)
        if (one.verdict == "pass") == bool(one.reasons):
            raise ValueError(f"no verdict {one.verdict!r} has these reasons")
        for reason, names in one.metrics.items():
            _known("reason", reason, one.reasons)
            for name in names:
                _known("metric", name, metrics)
    for arm in result.decision.arms if arms else ():
        _known("arm", arm, arms)
    for note in result.notes:
        _known("note", note.code, cells.NOTES.keys() | cells.REASONS)
        _known("metric", note.metric, {None, *metrics})
    for row in result.rows:
        _known("metric", row.metric, {None, *metrics})
        if arms and not {row.arm, row.control_arm} <= arms:
            raise ValueError(f"a row compares {row.arm!r} with {row.control_arm!r}: unknown arms")
        _known("role", row.role, {None, row.metric and metrics[row.metric].role})
        _known("finding", row.finding, cells.FINDINGS)
        _known("scale", row.scale, cells.SCALES)
        _known("method", row.method, cells.METHODS)
        _known("reason", row.reason, {None, *cells.REASONS})
        _known("alternative", row.alternative, {None, *ALTERNATIVES})
        for name in ("p_value", "confidence"):
            if not 0.0 <= (getattr(row, name) or 0.0) <= 1.0:
                raise ValueError(f"the {name} of a row lies outside 0 to 1")
        for name in ("effect", "lift", "diff"):
            lower, upper = getattr(row, f"{name}_lower"), getattr(row, f"{name}_upper")
            if None not in (lower, upper) and lower > upper:
                raise ValueError(f"the interval of a row's {name} ends before it begins")


def _known(what: str, word: str | None, words: Collection[str | None]) -> None:
    if word not in words:
        raise ValueError(f"no {what} of this result can be {word!r}")
