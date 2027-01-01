"""What a result by segment says about its segments: do they differ, which two, which to pick.

Section numbers are those of docs/development/methods/heterogeneity.md.
"""

import math
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import Any, ClassVar, NamedTuple

import narwhals as nw
import numpy as np

from increment.cells import (
    NEVER_MEMBER,
    NOTES,
    USERS_DIFF_DF,
    USERS_DIFF_SE,
    USERS_LOG_LIFT_DF,
    USERS_LOG_LIFT_SE,
    WEIGHTS_DF,
    Note,
)
from increment.cells import REASONS as ROW_REASONS
from increment.columns import missing, open_table
from increment.compare import UNRELIABLE
from increment.design import label
from increment.errors import SHOWN, check_alpha, check_choice, check_number, listed, one_of, refuse
from increment.numerics import critical, welch_df
from increment.pool import FEWEST, pooled_mean, shrink, spread_of
from increment.result import DEGREES, Result, ResultRow
from increment.segments import FEW, FEW_CLUSTERS
from increment.spec import DEFAULTS
from increment.tables import Piece, Printed, as_frame, as_text
from increment.words import FEW_MEASURED

SCALES = ("lift", "diff")
PRIOR = 0.30  # typical spread between segments, as a share of control's mean, before looking (§4)
SURE = 0.95  # chance of a gain from which a segment is said to gain (§6)
NOISE = 2.0  # typical errors between the mean effect and the cost past which nothing is priced (§6)

# Why a number is missing here, beside the reasons of an ordinary row.
REASONS = {
    "too_few_segments": "fewer than two segments have an estimate with an error on this scale; over "
    "whole clusters only differences have one",
    "lost_to_outcomes": "a segment is left out for what was measured in it, so the spread over all "
    "segments is not known",
    "interval_needs_three_segments": "with two segments the pooled interval is too wide to say anything",
    "no_error": "the segment's estimate has no error on this scale, as when an arm never converts, or "
    "for a lift over whole clusters",
    "not_integrated": "the segments lie too many errors apart to average over their spread",
    "no_scale": "control's mean is unknown, or at or near zero, so there is no typical size of a "
    "difference to draw the segments together by",
    "noise_dominated": "the cost lies so far above a typical segment that only noise exceeds it",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Difference:
    """Whether a metric's effect differs between segments, on one scale."""

    metric: str | None
    estimand: str | None
    arm: str
    scale: str  # "lift", compared as logarithms of ratios, or "diff"
    segments: int  # that took part
    finding: str = "unavailable"  # "differs", or "inconclusive": no sign of it
    p_value: float | None = None  # were all effects equal
    spread: float | None = None  # standard deviation of the true effects; of their logs for a lift
    pooled: float | None = None  # the mean effect of a segment, however many units it has
    pooled_lower: float | None = None
    pooled_upper: float | None = None
    reason: str | None = None  # why a number is missing, a word of REASONS
    confidence: float | None = None
    q: float | None = None  # Cochran's statistic
    i2: float | None = None  # the share of `q` that chance does not explain; None below 5 segments
    i2_lower: float | None = None
    i2_upper: float | None = None
    lost_to_counts: int = 0  # segments without enough units, which says nothing about the effect
    lost_to_outcomes: int = 0  # segments left out for what was measured in them

    LAST: ClassVar = "reason"  # of the default frame's columns


@dataclass(frozen=True, slots=True, kw_only=True)
class SegmentEffect:
    """One segment's effect by itself, as the result has it, and after learning from the others."""

    metric: str | None
    estimand: str | None
    arm: str
    segment: str
    scale: str
    effect: float | None = None
    effect_lower: float | None = None
    effect_upper: float | None = None
    confidence: float | None = None
    # of the interval above, as analysed; the shrunk one's is 1 - alpha
    shrunk: float | None = None
    shrunk_lower: float | None = None
    shrunk_upper: float | None = None
    reason: str | None = None  # a word of REASONS or of an ordinary row's
    weight: float | None = None  # how much of its own estimate the segment keeps, from 0 to 1

    LAST: ClassVar = "reason"


@dataclass(frozen=True, slots=True, kw_only=True)
class Rollout:
    """Which segments clear a cost, and what that is worth once luck is taken out.

    The values are sums over the segments whose estimate is above the cost, `chosen` or not, each
    counted once, however many units it has. What is summed is the difference beyond the cost, or on
    the scale "lift" the log ratio beyond the log cost.
    """

    metric: str | None
    estimand: str | None
    arm: str
    scale: str  # of the cost, the effects and the values
    verdict: str = "not_evaluated"
    # "gains": worth more than the cost, and a chosen segment gains with a chance of 95% or more;
    # "expected_gain": worth more on average, with no segment that sure; "no_gain": not worth more
    cost: float
    segments: int  # that took part
    chosen: int | None = None  # that gain with a chance of 95% or more
    value: float | None = None
    value_uncorrected: float | None = None
    selection_bias: float | None = None  # what choosing the largest estimates adds by luck
    reason: str | None = None  # a word of REASONS
    bias_share: float | None = None  # of the uncorrected value
    above_cost: int  # segments whose estimate is
    offset: float | None = None  # typical errors by which the cost exceeds the mean effect
    lost_to_counts: int = 0
    lost_to_outcomes: int = 0

    LAST: ClassVar = "reason"


@dataclass(frozen=True, slots=True, kw_only=True)
class RolloutSegment:
    """Whether a segment gains more than the cost: `chosen` from a chance of 95%, where the verdict
    is "gains"; None without a verdict or an estimate.
    """

    metric: str | None
    estimand: str | None
    arm: str
    segment: str
    scale: str
    effect: float | None = None
    chosen: bool | None = None
    chance: float | None = None  # that the segment gains more than it costs
    reason: str | None = None

    LAST: ClassVar = "reason"


@dataclass(frozen=True, slots=True, repr=False)
class Answer(Printed):
    """What `test` or `rollout` found, for every metric and treatment arm, and by segment."""

    rows: tuple[Difference, ...] | tuple[Rollout, ...]
    segments: tuple[SegmentEffect, ...] | tuple[RolloutSegment, ...]
    summary: tuple[str, ...]  # the answer in words
    notes: tuple[Note, ...] = ()
    backend: str | None = None  # the library the data came in

    def to_frame(
        self, of: str = "rows", detail: str = "default", backend: str | None = None
    ) -> Any:
        """The `rows` or the `segments` as a dataframe, in the data's own library by default.

        `detail="full"` has every column.
        """
        check_choice("of", of, ("rows", "segments"))
        check_choice("detail", detail, ("default", "full"))
        rows = getattr(self, of)
        return as_frame(rows, _columns(rows, detail), backend or self.backend)

    def _parts(self) -> list[Piece]:
        """The answer in words, then both tables."""
        parts: list[Piece] = [*self.summary]
        for rows in (self.rows, self.segments):
            cells = as_text(rows, _columns(rows))
            parts += ["", [[_plain(one) for one in line] for line in cells]]
        return [*parts, *([""] if self.notes else []), *map(str, self.notes)]


def _columns(rows: Sequence[object], detail: str = "default") -> list[str]:
    names = [one.name for one in fields(rows[0])]
    if detail == "default":
        names = names[: names.index(rows[0].LAST) + 1]
    # A default frame has at most twelve columns: an estimand takes the place of the confidence.
    split = any(row.estimand is not None for row in rows)
    unused = {"confidence"} if split and detail == "default" else set() if split else {"estimand"}
    return [name for name in names if name not in unused]


# Reading the result (§1)


KEYS = ("metric", "estimand", "arm")  # of a group of segments
WORDS = (*KEYS, "segment", "method", "reason")
# The notes of a result that say that a metric left units out.
LEFT_OUT = ("values_skipped", "missing_differs_by_arm", "window_not_over")
ERRORS = {"lift": "log_lift_se", "diff": "diff_se"}
# Where a row keeps the error of its own users, apart from one that all its metric's rows share.
ALONE = {"lift": USERS_LOG_LIFT_SE, "diff": USERS_DIFF_SE}
ALONE_DEGREES = {"lift": USERS_LOG_LIFT_DF, "diff": USERS_DIFF_DF}
ENDS = tuple(f"{scale}{end}" for scale in SCALES for end in ("", "_lower", "_upper"))
LEVELS = ("control", "confidence")
COUNTS = ("successes_control", "n_control", "successes_treatment", "n_treatment")


class _Declared(NamedTuple):
    """Segments' rows and what is declared about them, from a result or a table of estimates."""

    rows: Sequence[ResultRow]
    better: Mapping[str | None, str | None]  # by metric
    declare: Mapping[str | None, str]  # by metric: how to say which way is better
    alpha: float
    backend: str | None
    word: str = "segments"  # what the answer in words calls them


def _opened(result: object) -> _Declared:
    if not isinstance(result, Result):
        return _from_table(open_table(result, "result"))
    spec, route = result.spec, "incr.analyze(..., by='<column>')"
    if spec.by is None:
        reason = "the result has no segments to compare"
        refuse("missing_option", field="by", value=None, route=route, reason=reason)
    for name in ("sequential", "trend"):
        if (value := getattr(spec, name)) is not None:
            reason = "it compares segments once, when all data are in"
            shown, route = getattr(value, "kind", value), f"{route} without {name}="
            refuse("unsupported", field=name, value=shown, route=route, reason=reason)
    if getattr(spec.design, "cluster", None) is not None and not _apart(result):
        reason = (
            "the segments must share no cluster for their errors to be independent, and the counts "
            "of clusters do not show that"
        )
        route = (
            "by=<a column with one value for each cluster>, two clusters of each arm or more in "
        )
        route += "every segment, and a metric that leaves no unit out"
        refuse("unsupported", field="by", value=spec.by, route=route, reason=reason)
    better = {metric.name: metric.better for metric in spec.metrics}
    declare = dict.fromkeys(better, "better='higher' on the metric in incr.analyze(...)")
    return _Declared(result.rows, better, declare, spec.alpha, result.backend)


def _apart(result: Result) -> bool:
    """Whether every cluster lies in one segment: then those of the segments add up to all there are,
    or to all a trigger picked.

    One metric that leaves no unit out shows it for all. A segment without an estimate has no count.
    """
    # Rows are of the units a trigger picked, so their clusters are held against those.
    sizes = result.sample_ratio
    held_in_all = sizes.counts if sizes.picked is None else sizes.picked
    whole = held_in_all if sizes.clusters else {}
    short = {note.metric for note in result.notes if note.code in LEFT_OUT}
    held: dict[tuple, list[ResultRow]] = {}
    for row in result.rows:
        if row.metric is not None and row.metric not in short:
            held.setdefault((row.metric, row.estimand), []).append(row)
    for rows in held.values():
        counts = [(row.arm, row.clusters_treatment) for row in rows]
        counts += [((row.arm, row.control_arm), row.clusters_control) for row in rows]
        if any(count is None for _, count in counts):
            continue
        sums = dict.fromkeys((who for who, _ in counts), 0)
        for who, count in counts:
            sums[who] += count
        if all(sums[who] == whole.get(who[-1] if isinstance(who, tuple) else who) for who in sums):
            return True
    return False


def _from_table(frame: nw.DataFrame) -> _Declared:
    """Estimates made elsewhere, under the names of a result's full detail.

    Without a column `segment`, a column `experiment` names the rows, and they are experiments.
    """
    given = frame.columns
    column = "experiment" if "experiment" in given and "segment" not in given else "segment"
    if column in given:
        frame = frame.rename({column: "segment"})
    # Experiments may come from separate indexes, so their errors are compared whole.
    alone = (*ALONE.values(), WEIGHTS_DF) if column == "segment" else ()
    degrees = {
        name: f"{name}=<degrees of freedom of at least 1, or empty where the error is known>"
        for name in (*DEGREES.values(), *(ALONE_DEGREES.values() if alone else ()))
    }
    wanted = (*WORDS, *ENDS, *ERRORS.values(), *degrees, *alone, *LEVELS, *COUNTS)
    held = [name for name in wanted if name in frame.columns]
    if "lift_se" in frame.columns and "log_lift_se" not in held:
        reason = "the error of log(1 + lift) is needed, and lift_se may be that of the lift itself"
        route = "a column log_lift_se: the error of the lift divided by 1 + lift"
        refuse("unknown_column", field="result", value="lift_se", route=route, reason=reason)
    if "segment" not in held or not any({*pair} <= {*held} for pair in ERRORS.items()):
        named = column if column in given else "segment or experiment"
        route = f"result=<a table with the columns {named}, and lift and log_lift_se or diff and diff_se>"
        refuse("unknown_column", field="result", value=None, allowed=given, route=route)
    if "clusters_control" in frame.columns and not all(missing(frame["clusters_control"])):
        reason = f"only the result itself shows whether its {column}s share clusters"
        route = "result=<what incr.analyze returned>"
        refuse("unsupported", field="result", value=None, route=route, reason=reason)
    columns = {}
    for name in held:
        cells = zip(frame[name].to_list(), missing(frame[name]), strict=True)
        floor = 0.0 if name == WEIGHTS_DF else -math.inf
        number = partial(check_number, name, above=floor, route=degrees.get(name))
        read = label if name in WORDS else number
        columns[name] = [None if gone else read(value) for value, gone in cells]
    for name, route in degrees.items():
        cells = (one for one in columns.get(name, ()) if one is not None)
        if (least := min(cells, default=1.0)) < 1.0:
            refuse("out_of_range", field=name, value=least, route=route)
    for name in (*ERRORS.values(), *ALONE.values()):
        if (least := min((one or 0.0 for one in columns.get(name, ())), default=0.0)) < 0.0:
            refuse("out_of_range", field=name, value=least, route=f"{name}=<errors of at least 0>")
    blank = {"metric": None, "arm": None}
    rows = []
    for line in zip(*columns.values(), strict=True):
        named = dict(zip(columns, line, strict=True))
        # Blank degrees of freedom stay: the error is known by intent, unlike without the column.
        extra = {name: named.pop(name) for name in degrees if name in named}
        extra |= {n: v for n in alone if (v := named.pop(n, None)) is not None}
        rows.append(ResultRow(**blank | named, extra=extra))
    keys = {(row.metric, row.estimand, row.arm, row.segment) for row in rows}
    if not rows or len(keys) < len(rows) or None in columns["segment"]:
        reason = f"each {column} has one row, with its name, for each metric, estimand and arm"
        route = f"result=<the table with one row for each {column}>"
        refuse("ambiguous_labels", field=column, value=None, route=route, reason=reason)
    better = dict.fromkeys(row.metric for row in rows)
    if "better" in frame.columns:
        for row, way in zip(rows, frame["better"].to_list(), strict=True):
            check_choice("better", way, ("higher", "lower"))
            if better[row.metric] not in (None, way):
                route, reason = "one word of better for each metric", "a metric has both"
                refuse("conflicting_option", field="better", value=way, route=route, reason=reason)
            better[row.metric] = way
    route = "a column better in the table, with 'higher' for a metric that should rise"
    declare, backend = dict.fromkeys(better, route), str(frame.implementation)
    return _Declared(rows, better, declare, DEFAULTS["alpha"], backend, f"{column}s")


def _groups(source: _Declared, metric: str | None) -> dict[tuple, list[ResultRow]]:
    """The segments' rows of each metric, estimand and treatment arm."""
    if metric is not None and metric not in source.better:
        names = tuple(source.better)
        refuse(
            "unknown_metric",
            field="metric",
            value=metric,
            allowed=names,
            route=one_of("metric", names),
        )
    found: dict[tuple, list[ResultRow]] = {}
    for row in source.rows:
        if metric in (None, row.metric):
            found.setdefault((row.metric, row.estimand, row.arm), []).append(row)
    return found


def _estimate(row: ResultRow, scale: str) -> tuple[float, float] | None:
    """A segment's estimate and its variance; a lift's are those of the log ratio.

    A row that keeps the error of its own users is compared by it: what the segments share cancels
    in their differences where they move the same inputs.
    """
    if scale == "diff":
        point = row.diff
    elif _by_counts(row):
        return _from_counts(row)
    else:
        point = None if row.lift is None or row.lift <= -1.0 else math.log1p(row.lift)
    se = _error(row, scale)
    if point is None or se is None or not sys.float_info.min <= se * se < math.inf:
        return None
    return point, se * se


def _error(row: ResultRow, scale: str) -> float | None:
    """The error a segment is compared by: that of its own users, where the row keeps it."""
    alone = row.extra.get(ALONE[scale])
    return getattr(row, ERRORS[scale]) if alone is None else alone


def _df_name(row: ResultRow, scale: str) -> str:
    """The column of `extra` for the degrees of freedom of the error `_error` reads."""
    return (DEGREES if row.extra.get(ALONE[scale]) is None else ALONE_DEGREES)[scale]


def _df(row: ResultRow, scale: str) -> float:
    """The degrees of freedom of the error a segment is compared by; inf where it is known."""
    df = row.extra.get(_df_name(row, scale))
    return math.inf if df is None else df


def _shared(row: ResultRow, scale: str) -> float:
    """The error a long-term row shares with its segments: its own, beyond its users' part."""
    own, alone = getattr(row, ERRORS[scale]), row.extra.get(ALONE[scale])
    if own is None or alone is None:
        return 0.0
    return math.sqrt(max(own - alone, 0.0)) * math.sqrt(own + alone)


def _by_counts(row: ResultRow) -> bool:
    """Whether the exact test gave the row, so that its lift has no error."""
    return row.log_lift_se is None and row.method == "exact"


def _from_counts(row: ResultRow) -> tuple[float, float] | None:
    """The exact test gives no error, so that of large counts stands in for it here."""
    x_c, n_c, x_t, n_t = (
        *(row.successes_control, row.n_control),
        *(row.successes_treatment, row.n_treatment),
    )
    if not (x_c and n_c and x_t and n_t):
        return None
    log = math.fsum((math.log(x_t), -math.log(n_t), -math.log(x_c), math.log(n_c)))
    variance = math.fsum((1.0 / x_t, -1.0 / n_t, 1.0 / x_c, -1.0 / n_c))
    return (log, variance) if variance > 0.0 else None


@dataclass(frozen=True, slots=True)
class _Siblings:
    """The segments of one metric, estimand and arm on one scale."""

    key: dict[str, str | None]
    rows: list[ResultRow]
    used: list[ResultRow]
    y: np.ndarray
    v: np.ndarray
    df: np.ndarray
    shared: np.ndarray
    lost: dict[str, int]

    @classmethod
    def of(cls, key: tuple, rows: list[ResultRow], scale: str) -> "_Siblings":
        found = [(row, _estimate(row, scale)) for row in rows]
        used = [(row, one) for row, one in found if one is not None]
        y, v = np.array([one for _, one in used]).reshape(-1, 2).T
        shared = np.array([_shared(row, scale) for row, _ in used])
        df = np.array([_df(row, scale) for row, _ in used])
        few = sum(one is None and row.reason in NEVER_MEMBER for row, one in found)
        lost = {"lost_to_counts": few, "lost_to_outcomes": len(rows) - len(used) - few}
        return cls(
            dict(zip(KEYS, key, strict=True)), rows, [r for r, _ in used], y, v, df, shared, lost
        )

    @property
    def name(self) -> str:
        return _about(self.key.values())


def _plain(label: str) -> str:
    """A label as people read it, in quotes where it would be invisible or break the line."""
    return label if label.isprintable() and label.strip() else repr(label)


def _about(key: Iterable[str | None]) -> str:
    return ", ".join(_plain(one) for one in key if one is not None) or "all"


def _withheld(row: ResultRow) -> str | None:
    """The reason a segment's own interval is not shown, though it still takes part."""
    return "weak_denominator" if row.reason == "weak_denominator" else None


def _why_lost(row: ResultRow, scale: str) -> str:
    """Why a segment does not take part."""
    if getattr(row, scale) is not None and _error(row, scale):
        return "not_representable"  # it has an error, whose square no float holds
    if row.reason == "weak_denominator":  # its error is withheld, not missing
        return row.reason
    return (row.reason if getattr(row, scale) is None else None) or "no_error"


def _with_an_error(row: ResultRow, scales: Iterable[str]) -> list[str]:
    """The scales on which the row has an error."""
    return [scale for scale in scales if getattr(row, ERRORS[scale]) is not None]


def _taken_as_known(row: ResultRow, scales: Iterable[str]) -> bool:
    """Whether an error of the row lacks the degrees of freedom it should have."""
    return row.method != "exact" and any(
        math.isinf(_df(row, scale)) for scale in _with_an_error(row, scales)
    )


def _can_be_given(row: ResultRow, scales: Iterable[str]) -> bool:
    """Whether the key is absent; None means that the error is known by intent.

    A Wald row, an effect on takers or uptake, is Normal over single units however old it is.
    """
    return row.method not in ("exact", "wald") and any(
        _df_name(row, scale) not in row.extra for scale in _with_an_error(row, scales)
    )


def _of_errors(rows: Sequence[ResultRow], scales: Sequence[str]) -> str:
    """What a note says of the errors of these rows, compared on `scales`."""
    if all(row.method == "exact" for row in rows):
        return FEW_MEASURED["counted"]
    if not any(_taken_as_known(row, scales) for row in rows):
        return FEW_MEASURED["allowed"]
    said = FEW_MEASURED["known"]
    if any(_can_be_given(row, scales) for row in rows):
        said = f"{said}: {FEW_MEASURED['mend']}"
    return said


def _unread(row: ResultRow) -> bool:
    """Whether a long-term row does not say which part of its error its users make."""
    return row.method == "index" and any(
        getattr(row, ERRORS[scale]) is not None and row.extra.get(ALONE[scale]) is None
        for scale in ALONE
    )


def _small(
    key: tuple,
    members: Collection[ResultRow],
    word: str = "segments",
    omit: str | None = None,
    scales: Sequence[str] = SCALES,
    fixed: str | None = None,
) -> list[Note]:
    """The cautions about a group: small segments, and an error its rows share; not that of `omit`.

    Whether errors were taken as known is judged on `scales`, those compared; `fixed` names a
    sentence that holds whatever the rows hold.
    """
    units, clusters = {}, {}
    for row in members:
        n = [row.n_control, row.n_treatment]
        held = [row.clusters_control, row.clusters_treatment]
        if None in n or (row.lift is None and row.diff is None):
            continue
        if None not in held and sum(held) < FEW_CLUSTERS:
            clusters[row.segment] = {row.arm: held}
        elif None in held and min(n) < FEW:
            units[row.segment] = {row.arm: n}
    said = {
        "small_segments": (units, "units", f"an arm has fewer than {FEW} units"),
        "few_clusters": (
            clusters,
            "clusters",
            f"both arms hold fewer than {FEW_CLUSTERS} clusters",
        ),
    }
    notes = []
    for code, (found, what, words) in said.items():
        if found:
            shown = [row for row in members if row.segment in found]
            said = FEW_MEASURED[fixed] if fixed else _of_errors(shown, scales)
            said = said.format(what=what, word=word)
            message = f"{words} in {listed(map(_plain, found), word)}: {said}"
            notes.append(Note(code, message, key[0], key[2], details={what: found}))
    left_out = any(_shared(row, scale) for row in members for scale in ALONE)
    if left_out:
        notes.append(Note("weights_error_left_out", NOTES["weights_error_left_out"], key[0]))
    no_df = left_out and not any(WEIGHTS_DF in row.extra for row in members)
    if no_df or any(map(_unread, members)):
        notes.append(Note("shared_error_unknown", NOTES["shared_error_unknown"], key[0], key[2]))
    return [note for note in notes if note.code != omit]


# Do the segments differ (§2 to §4)


def test(
    result: object,
    metric: str | None = None,
    *,
    alpha: float | None = None,
    prior_spread: float | Mapping[str, float] = PRIOR,
) -> Answer:
    """Whether effects differ between the segments of a result, by Welch's test on Cochran's Q.

    Each metric is tested on its lift and on its difference, because equal lifts are not equal
    differences where segments have different averages. A noisy segment's effect is also drawn
    toward the others. `prior_spread` is how much effects typically vary between segments, as a
    standard deviation and a share of control's mean: 0.3 is 30%, on both scales. Where that mean
    is at or near zero, give it in the metric's units: `prior_spread={"diff": 5.0}`. `alpha` is
    the result's own when left out.

    `result` may also be a table of estimates made elsewhere, a row for each segment, with columns
    named as in a result's full detail: `segment`, and `lift` with `log_lift_se`, or `diff` with
    `diff_se`. `log_lift_se` is the error of log(1 + lift): if your tool gives the error of the lift
    itself, divide it by 1 + lift. The table may hold `diff_df` and `log_lift_df`, the degrees of
    freedom of its errors; an error without them is taken as known. `metric` and `arm` tell several apart;
    `alpha` is then 0.05, and shrunk differences need `control`, each segment's mean there.
    Rows named by `experiment` instead of `segment` are experiments, and the answer says so.
    """
    source = _opened(result)
    groups = _groups(source, metric)
    alpha = check_alpha(source.alpha if alpha is None else alpha)
    priors = _checked_priors(prior_spread)
    rows, segments, notes, summary = [], [], [], []
    for key, members in groups.items():
        notes += [note for note in _small(key, members, source.word) if note not in notes]
        for scale in SCALES:
            group = _Siblings.of(key, members, scale)
            row, equal = _difference(group, scale, alpha)
            rows.append(row)
            prior = _prior(group, scale, priors)
            segments += _effects(group, scale, alpha, prior)
            if prior is None and row.q is not None:
                notes.append(_no_scale(key))
            if equal:
                message = f"on {scale}, the {source.word}' estimates are equal to rounding"
                details = {"scale": scale}
                notes.append(Note("equal_segments", message, key[0], key[2], details=details))
        summary.append(f"{group.name}: {_in_words(rows[-2:], source.word)}")
    if any(one.confidence not in (None, 1.0 - alpha) for one in segments):
        message = (
            "the intervals of effect hold at `confidence`, as analysed, and those of shrunk at "
            f"{1.0 - alpha:.4g}: do not compare their widths"
        )
        notes.append(Note("two_levels", message, details={"shrunk": 1.0 - alpha}))
    # `test_power` plans segments of one experiment, not experiments.
    if source.word == "segments" and any(row.finding == "inconclusive" for row in rows):
        summary.append(
            "Few or noisy segments can hide a difference: incr.heterogeneity.test_power says how "
            "often one would be found."
        )
    return Answer(tuple(rows), tuple(segments), tuple(summary), tuple(notes), source.backend)


def _checked_priors(given: object) -> dict[str, float]:
    """The prior spread by scale: a lift's own is a share already, any other needs control's mean."""
    by_scale = given if isinstance(given, Mapping) else {}
    for scale in by_scale:
        check_choice("prior_spread", scale, SCALES)
    found = {scale: check_number("prior_spread", one, above=0.0) for scale, one in by_scale.items()}
    share = PRIOR if by_scale else check_number("prior_spread", given, above=0.0)
    return {"lift": share, "share": share} | found


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _control_size(group: _Siblings) -> float | None:
    """The size of control's mean over the segments, from differences; None at or near zero (§4)."""
    if not len(group.y) or any(row.control is None for row in group.used):
        return None
    control = np.array([row.control for row in group.used])
    units = [row.n_control for row in group.used]
    w = np.ones(len(control)) if None in units else np.array(units, dtype=float)
    size = abs(float((w * control).sum() / w.sum()))
    # Near zero: beside its error, or because segments above and below zero cancel.
    error = math.sqrt(float((w * w * group.v).sum())) / w.sum()
    cancelled = size < 0.5 * float((w * np.abs(control)).sum() / w.sum())
    return None if cancelled or error >= UNRELIABLE * size else size


def _prior(group: _Siblings, scale: str, priors: Mapping[str, float]) -> float | None:
    """How much effects vary on this scale before any is seen; None if control's mean must say."""
    if scale in priors:
        return priors[scale]
    size = _control_size(group)
    return None if size is None else priors["share"] * size


def _no_scale(key: tuple) -> Note:
    message = (
        "the typical size of a difference is not known, as control's mean is unknown or near zero: "
        "give prior_spread={'diff': <a typical spread in the metric's units>}"
    )
    return Note("no_scale", message, key[0], key[2])


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _difference(group: _Siblings, scale: str, alpha: float) -> tuple[Difference, bool]:
    """The test on one scale, and whether the estimates are all equal."""
    known = {**group.key, "scale": scale, "segments": len(group.y), **group.lost}
    if len(group.y) < 2:
        return Difference(**known, reason="too_few_segments"), False
    found = spread_of(group.y, group.v, alpha, group.df)
    # One index serves all rows of a metric; a row that its weights add nothing to holds no df.
    df = next((row.extra[WEIGHTS_DF] for row in group.used if WEIGHTS_DF in row.extra), None)
    *pooled, varies = pooled_mean(group.y, group.v, found.tau2, alpha, group.shared, df)
    if not math.isfinite(pooled[0]):  # nor is it where Q or the spread is not
        return Difference(**known, reason="not_representable"), False
    (pooled, *ends), reason = _shown(pooled, scale)
    if len(group.y) < FEWEST:
        ends, reason = (None, None), "interval_needs_three_segments"
    known |= {"spread": math.sqrt(found.tau2), "i2": found.i2}
    known |= {"i2_lower": found.i2_lower, "i2_upper": found.i2_upper}
    if group.lost["lost_to_outcomes"]:
        reason = "lost_to_outcomes"
        known |= dict.fromkeys(("spread", "i2", "i2_lower", "i2_upper"))
    row = Difference(
        **known,
        finding="differs" if found.p_value < alpha else "inconclusive",
        p_value=found.p_value,
        q=found.q,
        pooled=pooled,
        pooled_lower=ends[0],
        pooled_upper=ends[1],
        confidence=1.0 - alpha,
        reason=reason,
    )
    return row, not varies


def _shown(values: Iterable[float], scale: str) -> tuple[list[float | None], str | None]:
    """An estimate and its ends, a lift's back from logarithms; no ends where no float holds one."""
    with np.errstate(over="ignore"):
        point, *ends = (np.expm1(values) if scale == "lift" else np.array(values)).tolist()
    if all(map(math.isfinite, ends)):
        return [point, *ends], None
    return [point, None, None], "not_representable"


def _effects(
    group: _Siblings, scale: str, alpha: float, prior: float | None
) -> list[SegmentEffect]:
    """Every segment by itself and drawn toward the others."""
    drawn, reason, z = {}, "too_few_segments", critical(alpha / 2.0, None)
    if len(group.y) > 1:
        reason = "no_scale" if prior is None else "not_integrated"
        if prior is not None and (found := shrink(group.y, group.v, group.shared, prior)):
            for row, mean, variance, weight in zip(group.used, *found[:3], strict=True):
                half = z * math.sqrt(variance)
                ends, lost = _shown((mean, mean - half, mean + half), scale)
                drawn[row.segment] = [*ends, float(weight), lost or _withheld(row)]
    used = {row.segment for row in group.used}

    def without(row: ResultRow) -> list[object]:
        if row.segment in used:
            return [*[None] * 4, reason]
        return [*[None] * 4, _why_lost(row, scale)]

    names = ("shrunk", "shrunk_lower", "shrunk_upper", "weight", "reason")
    return [
        SegmentEffect(
            **group.key,
            segment=row.segment,
            scale=scale,
            effect=getattr(row, scale),
            effect_lower=getattr(row, f"{scale}_lower"),
            effect_upper=getattr(row, f"{scale}_upper"),
            confidence=row.confidence,
            **dict(zip(names, drawn.get(row.segment) or without(row), strict=True)),
        )
        for row in group.rows
    ]


def _in_words(rows: Sequence[Difference], word: str) -> str:
    """What the tests of a metric say, on both scales at once where they agree."""
    said = {
        "differs": f"the effect differs between {word}",
        "inconclusive": f"no sign that the effect differs between {word}",
        "unavailable": f"too few {word} have an estimate to compare",
    }
    parts = []
    for finding, words in said.items():
        same = [row for row in rows if row.finding == finding]
        if same:
            if same[0].reason == "not_representable" and finding == "unavailable":
                words = "the estimates are too large, too small or too far apart to compare"
            on = "" if len(same) == len(rows) else f" on {same[0].scale}"
            p = " and ".join(
                f"{row.p_value:.3g} on {row.scale}" for row in same if row.q is not None
            )
            parts.append(f"{words}{on}" + (f" (p = {p})" if p else ""))
    return "; ".join(parts)


# Two segments (§5)


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Contrast(Printed):
    """The effect in one segment against the effect in another.

    On the scale "lift", `effect` is the ratio of the two changes less one: +10% in one and 0% in
    the other is 0.10. On "diff" it is one difference less the other.
    """

    metric: str | None
    estimand: str | None
    arm: str
    segment: str
    against: str
    scale: str
    effect: float
    effect_lower: float
    effect_upper: float
    confidence: float
    notes: tuple[Note, ...] = ()

    def _parts(self) -> list[Piece]:
        """What the comparison says and its numbers on one line, then the notes."""
        about = _about((self.metric, self.estimand, self.arm))
        one, other = _plain(self.segment), _plain(self.against)
        if self.effect_lower > 0.0:
            said = f"the effect is higher in {one} than in {other}"
        elif self.effect_upper < 0.0:
            said = f"the effect is lower in {one} than in {other}"
        else:
            said = f"the effect in {one} is not shown to differ from that in {other}"
        ends = f"{self.effect_lower:.3g} to {self.effect_upper:.3g}"
        numbers = f"{self.scale} {self.effect:.3g} ({ends}, confidence {self.confidence:.4g})"
        return [f"{about}: {said}, {numbers}", *map(str, self.notes)]


def contrast(
    result: object,
    segment: object,
    against: object,
    *,
    metric: str | None = None,
    arm: object = None,
    estimand: str | None = None,
    scale: str = "lift",
    alpha: float | None = None,
) -> Contrast:
    """The effect in one segment against that in another, for a pair chosen beforehand.

    To look at every pair, use `test`: some pair of many is always far apart. `metric`, `arm` and
    `estimand` are needed where the result has more than one. `result` and `alpha` are as in
    `test`, and so is the error of a conversion's lift: that of its counts. The interval is
    Student's t at the two segments' degrees of freedom, so that it agrees with `test` on two
    segments.
    """
    _not_arms(result, label(segment), label(against))
    source = _opened(result)
    groups = _groups(source, metric)
    check_choice("scale", scale, SCALES)
    alpha = check_alpha(source.alpha if alpha is None else alpha)
    given = {"metric": metric, "estimand": estimand, "arm": None if arm is None else label(arm)}
    # Those given first: uptake belongs to no metric, so naming it leaves no metric to choose.
    for name, value in sorted(given.items(), key=lambda one: one[1] is None):
        place = KEYS.index(name)
        have = list(dict.fromkeys(key[place] for key in groups))
        if (value is None and len(have) > 1) or (value is not None and value not in have):
            code = "missing_option" if value is None else "invalid_option"
            refuse(code, field=name, value=value, allowed=have, route=one_of(name, have))
        groups = {key: rows for key, rows in groups.items() if value in (None, key[place])}
    (key, members), *_ = groups.items()
    rows = {row.segment: row for row in members}
    pair = []
    for name, value in (("segment", segment), ("against", against)):
        found = rows.get(label(value))
        if found is None:
            allowed = list(rows) if len(rows) <= SHOWN else None
            route = one_of(name, list(rows))
            refuse("invalid_option", field=name, value=value, allowed=allowed, route=route)
        one = _estimate(found, scale)
        if one is None:
            why = _why_lost(found, scale)
            reason = {**ROW_REASONS, **REASONS}.get(why)
            route = f"{name}=<a segment with an estimate>"
            if scale == "lift" and _estimate(found, "diff"):
                route = "scale='diff'"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
        pair.append(one)
    if label(segment) == label(against):
        route = one_of("against", [name for name in rows if name != label(segment)])
        reason = "a segment does not differ from itself"
        refuse("conflicting_option", field="against", value=against, route=route, reason=reason)
    (one, var_one), (other, var_other) = pair
    apart, se = one - other, math.sqrt(var_one + var_other)
    one_df, other_df = (_df(rows[label(name)], scale) for name in (segment, against))
    df = None  # Normal where both errors are known
    if min(one_df, other_df) < math.inf:
        with suppress(ZeroDivisionError):  # a term too small for a float adds nothing: Normal
            df = welch_df(math.sqrt(var_one), one_df, math.sqrt(var_other), other_df)
    half = critical(alpha / 2.0, df) * se
    (effect, lower, upper), lost = _shown((apart, apart - half, apart + half), scale)
    if lost:
        route = "alpha=<a larger level>, or the metric in larger units"
        refuse(lost, field="alpha", value=alpha, route=route, reason=ROW_REASONS[lost])
    return Contrast(
        **dict(zip(KEYS, key, strict=True)),
        segment=label(segment),
        against=label(against),
        scale=scale,
        effect=effect,
        effect_lower=lower,
        effect_upper=upper,
        confidence=1.0 - alpha,
        notes=tuple(
            _small(
                key,
                (rows[label(segment)], rows[label(against)]),
                source.word,
                omit="shared_error_unknown",
                scales=(scale,),
            )
        ),
    )


def _not_arms(result: object, one: str, other: str) -> None:
    """Refuse two arms given as segments, and say how arms are compared."""
    rows = result.rows if isinstance(result, Result) else ()
    if {one, other} <= {row.segment for row in rows}:
        return
    if {one, other} <= {arm for row in rows for arm in (row.arm, row.control_arm)}:
        reason = "these are two arms, and contrast compares segments"
        route = f"incr.analyze(..., control={other!r}): its rows compare each arm with that one"
        refuse("unsupported", field="against", value=other, route=route, reason=reason)


# Which segments to pick (§6)


def rollout(
    result: object,
    metric: str | None = None,
    *,
    cost_lift: float | Mapping[str, float] | None = None,
    cost_diff: float | Mapping[str, float] | None = None,
    prior_spread: float | Mapping[str, float] = PRIOR,
) -> Answer:
    """The segments that gain more than a rollout costs, and what rolling out to them is worth.

    The cost is what one unit must gain for a rollout to pay: `cost_diff` in the metric's units, so
    0.30 is 30 cents of a metric in dollars, or `cost_lift` as a share of control's mean, so 0.30 is
    30%. Either is one number, or one for each metric by name; without them a rollout is free.
    Effects are weighed on the scale of their cost; free ones as lifts, or over whole clusters,
    where a lift has no error, as differences.

    The segments with the largest estimates were partly lucky; the value has that taken out. Each
    segment has the `chance` that it gains more than it costs, given all segments, and is `chosen`
    from a chance of 95%. The verdict is "gains" when the value is above zero and a segment is
    chosen, and "expected_gain" when none is: no evidence, as with no effect anywhere the value is
    above zero about half of the time. Else it is "no_gain", and nothing is chosen.

    The metric must have `better="higher"`; a table of estimates says so in a column `better`.
    `result` and `prior_spread` are as in `test`.
    """
    source = _opened(result)
    groups = _groups(source, metric)
    # Uptake has no good side of its own.
    groups = {key: rows for key, rows in groups.items() if key[1] != "uptake"} or groups
    names = {key[0] for key in groups}
    _check_direction(names, source)
    costs = _costs({"lift": cost_lift, "diff": cost_diff}, names)
    priors = _checked_priors(prior_spread)
    rows, segments, notes, summary = [], [], [], []
    for key, members in groups.items():
        scale, cost = costs.get(key[0]) or (_scale(members), 0.0)
        said = _small(key, members, source.word, "weights_error_left_out", fixed="rollout")
        notes += [note for note in said if note not in notes]
        group = _Siblings.of(key, members, scale)
        prior = _prior(group, scale, priors)
        row, ones, chances = _rollout(group, scale, cost, prior)
        if row.reason == "no_scale":
            notes.append(_no_scale(key))
        rows.append(row)
        segments += ones
        size = _control_size(_Siblings.of(key, members, "diff"))
        summary.append(f"{group.name}{_at_cost(scale, cost, size)}: {_advice(row, chances)}")
    return Answer(tuple(rows), tuple(segments), tuple(summary), tuple(notes), source.backend)


def _scale(members: Iterable[ResultRow]) -> str:
    """The scale to weigh effects on that cost nothing."""
    return "lift" if any(_estimate(row, "lift") for row in members) else "diff"


def _costs(given: Mapping[str, object], names: set[str | None]) -> dict[str | None, tuple]:
    """For each metric that has a cost, its scale and the cost."""
    costs = {}
    for scale, cost in given.items():
        field = f"cost_{scale}"
        if cost is None:
            continue
        for name, one in (
            cost if isinstance(cost, Mapping) else dict.fromkeys(names, cost)
        ).items():
            if name not in names:
                route = f"{field}={{'<a metric of the result>': 0.02}}"
                allowed = sorted(filter(None, names))
                refuse("unknown_metric", field=field, value=name, allowed=allowed, route=route)
            if name in costs:
                route = (
                    "cost_lift=<a share of control's mean>, or cost_diff=<in the metric's units>"
                )
                refuse("conflicting_option", field=field, value=one, route=route)
            costs[name] = (
                scale,
                check_number(field, one, above=-1.0 if scale == "lift" else -math.inf),
            )
    return costs


def _at_cost(scale: str, cost: float, size: float | None) -> str:
    """The cost in words on both scales, where control's mean has a size."""
    if not cost:
        return ""
    share = cost if scale == "lift" else cost / size if size else None
    amount = cost if scale == "diff" else cost * size if size else None
    said = [f"{amount:.4g} per unit"] if amount is not None else []
    said += [f"{100.0 * share:.3g}% of control"] if share is not None else []
    first, *other = said if scale == "diff" else said[::-1]
    return f", cost {first}" + "".join(f" ({one})" for one in other)


def _check_direction(names: Iterable[str | None], source: _Declared) -> None:
    """Refuse a metric that should fall, or that does not say."""
    for name in names:
        way = source.better.get(name)
        about = "the metric" if name is None else repr(name)
        if way is None:
            reason = f"nothing says whether a higher {about} is good"
            route = source.declare[name]
            refuse("missing_option", field="better", value=None, route=route, reason=reason)
        if way == "lower":
            reason = f"{about} should fall, and a rollout is priced by how much it adds"
            route = "metric='<one that should rise>'"
            refuse("unsupported", field="better", value=way, route=route, reason=reason)


def _rollout(
    group: _Siblings, scale: str, cost: float, prior: float | None
) -> tuple[Rollout, list[RolloutSegment], dict[str, float]]:
    """The price of the segments beyond the cost; every segment; and the chances of those beyond."""
    least = math.log1p(cost) if scale == "lift" else cost
    own = group.v + group.shared * group.shared
    clears = group.y > least
    row = Rollout(
        **group.key,
        scale=scale,
        cost=cost,
        segments=len(group.y),
        above_cost=int(clears.sum()),
        **group.lost,
    )
    chances, found = {}, None
    if len(group.y) < 2:
        row = replace(row, reason="too_few_segments")
    elif prior is None:
        row = replace(row, reason="no_scale")
    elif not (found := shrink(group.y, group.v, group.shared, prior, at=least)):
        row = replace(row, reason="not_integrated")
    if found:
        names = [one.segment for one in group.used]
        chances = dict(zip(names, map(float, found.chance), strict=True))
        offset = (least - found.centre) / math.sqrt(own.mean())
        row = replace(row, offset=offset, reason="noise_dominated" if offset >= NOISE else None)
    beyond = {
        one.segment: chances[one.segment]
        for one, over in zip(group.used, clears, strict=True)
        if over and chances
    }
    chosen = set()
    if found and row.reason is None:
        uncorrected = float((group.y - least)[clears].sum())
        bias = float(own @ found.density)
        value = uncorrected - bias
        if value > 0.0:
            chosen = {name for name, p in beyond.items() if p >= SURE}
        row = replace(
            row,
            verdict="no_gain" if value <= 0.0 else "gains" if chosen else "expected_gain",
            chosen=len(chosen),
            value=value,
            value_uncorrected=uncorrected,
            selection_bias=bias,
            bias_share=bias / uncorrected if uncorrected else None,
        )
    used = {one.segment for one in group.used}
    segments = [
        RolloutSegment(
            **group.key,
            segment=one.segment,
            scale=scale,
            effect=getattr(one, scale),
            chosen=one.segment in chosen if one.segment in used and row.reason is None else None,
            chance=chances.get(one.segment),
            reason=row.reason if one.segment in used else _why_lost(one, scale),
        )
        for one in group.rows
    ]
    return row, segments, beyond


def _advice(row: Rollout, chances: Mapping[str, float]) -> str:
    """The verdict in words, with the chance of each segment beyond the cost."""
    if row.verdict == "not_evaluated":
        return f"not evaluated: {REASONS[row.reason]}"
    if row.verdict == "no_gain":
        return "no gain over the cost is expected, once the luck of choosing is taken out"

    def named(low: float, high: float) -> str:
        """The segments with a chance in this range; rounded down, and never to certainty."""
        found = [
            f"{_plain(name)} (chance {min(99, math.floor(100 * p))}%)"
            for name, p in chances.items()
            if low <= p < high
        ]
        return ", ".join(found)

    sure, likely = named(SURE, math.inf), named(0.5, SURE)
    if row.verdict == "expected_gain":
        expected = f"expected to gain in {likely}: " if likely else ""
        return f"{expected}nothing here is certain enough to act on"
    also = f"; expected to gain in {likely}, not certain enough to act on" if likely else ""
    return f"gains in {sure}{also}"
