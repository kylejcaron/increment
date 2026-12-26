"""What a result by segment says about its segments: do they differ, which two, which to pick.

Section numbers are those of pilot/features/heterogeneity/method.md.
"""

import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import partial
from typing import ClassVar, NamedTuple

import narwhals as nw
import numpy as np

from incr.cells import NEVER_MEMBER, Note
from incr.cells import REASONS as ROW_REASONS
from incr.columns import missing, open_table
from incr.compare import UNRELIABLE
from incr.design import label
from incr.errors import SHOWN, check_alpha, check_choice, check_number, refuse
from incr.heterogeneity.pool import pooled_mean, shrink, spread_of
from incr.numerics import critical
from incr.plan import EXACT
from incr.result import Result, ResultRow
from incr.segments import FEW
from incr.spec import DEFAULTS
from incr.tables import aligned, as_frame, as_text

SCALES = ("lift", "diff")
PRIOR = 0.30  # typical spread between segments, as a share of control's mean, before looking (§4)
FEWEST = 3  # segments from which the pooled effect has an interval worth showing (§3)
SURE = 0.95  # chance of a gain from which a segment is said to gain (§6)
NOISE = 2.0  # typical errors between the mean effect and the cost past which nothing is priced (§6)

# Why a number is missing here, beside the reasons of an ordinary row.
REASONS = {
    "too_few_segments": "fewer than two segments have an estimate with an error on this scale",
    "lost_to_outcomes": "a segment is left out for what was measured in it, so the spread over all "
    "segments is not known",
    "interval_needs_three_segments": "with two segments the pooled interval is too wide to say anything",
    "no_error": "the segment's estimate has no error on this scale, as when an arm never converts",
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
    confidence: float | None = (
        None  # of the interval above, as analysed; the shrunk one's is 1 - alpha
    )
    shrunk: float | None = None
    shrunk_lower: float | None = None
    shrunk_upper: float | None = None
    reason: str | None = None  # a word of REASONS or of an ordinary row's
    weight: float | None = None  # how much of its own estimate the segment keeps, from 0 to 1

    LAST: ClassVar = "reason"


@dataclass(frozen=True, slots=True, kw_only=True)
class Rollout:
    """Which segments clear a cost, and what that is worth once luck is taken out.

    The values are sums over the chosen segments of the log ratio beyond the log cost, each
    segment counted once, however many units it has.
    """

    metric: str | None
    estimand: str | None
    arm: str
    verdict: str = "not_evaluated"
    # "gains": worth more than the cost, and a chosen segment gains with a chance of 95% or more;
    # "expected_gain": worth more on average, with no segment that sure; "no_gain": not worth more
    cost: float
    segments: int  # that took part
    chosen: int | None = None
    value: float | None = None
    value_uncorrected: float | None = None
    selection_bias: float | None = None  # what choosing the largest estimates adds by luck
    reason: str | None = None  # a word of REASONS
    bias_share: float | None = None  # of the uncorrected value
    offset: float | None = None  # typical errors by which the cost exceeds the mean effect
    lost_to_counts: int = 0
    lost_to_outcomes: int = 0

    LAST: ClassVar = "reason"


@dataclass(frozen=True, slots=True, kw_only=True)
class RolloutSegment:
    """Whether a segment clears the cost; None when it has no estimate to say so."""

    metric: str | None
    estimand: str | None
    arm: str
    segment: str
    effect: float | None = None
    chosen: bool | None = None
    chance: float | None = None  # that the segment gains more than it costs
    reason: str | None = None

    LAST: ClassVar = "reason"


@dataclass(frozen=True, slots=True, repr=False)
class Answer:
    """What `test` or `rollout` found, for every metric and treatment arm, and by segment."""

    rows: tuple[Difference, ...] | tuple[Rollout, ...]
    segments: tuple[SegmentEffect, ...] | tuple[RolloutSegment, ...]
    summary: tuple[str, ...]  # the answer in words
    notes: tuple[Note, ...] = ()
    backend: str | None = None  # the library the data came in

    def to_frame(
        self, of: str = "rows", detail: str = "default", backend: str | None = None
    ) -> object:
        """The `rows` or the `segments` as a dataframe, in the data's own library by default.

        `detail="full"` has every column.
        """
        check_choice("of", of, ("rows", "segments"))
        check_choice("detail", detail, ("default", "full"))
        rows = getattr(self, of)
        return as_frame(rows, _columns(rows, detail), backend or self.backend)

    def __repr__(self) -> str:
        """The answer in words, then both tables."""
        parts = [list(self.summary)]
        for rows in (self.rows, self.segments):
            cells = as_text(rows, _columns(rows))
            parts.append(aligned([[_plain(one) for one in line] for line in cells]))
        parts.append(_noted(self.notes))
        return "\n\n".join("\n".join(lines) for lines in parts if lines)


def _columns(rows: Sequence[object], detail: str = "default") -> list[str]:
    names = [one.name for one in fields(rows[0])]
    if detail == "default":
        names = names[: names.index(rows[0].LAST) + 1]
    # A default frame has at most twelve columns: an estimand takes the place of the confidence.
    split = any(row.estimand is not None for row in rows)
    unused = {"confidence"} if split and detail == "default" else set() if split else {"estimand"}
    return [name for name in names if name not in unused]


def _noted(notes: Iterable[Note]) -> list[str]:
    about = (", ".join(filter(None, (note.metric, note.arm))) for note in notes)
    return [
        f"note: {one}: {note.message}" if one else f"note: {note.message}"
        for one, note in zip(about, notes, strict=True)
    ]


# Reading the result (§1)


KEYS = ("metric", "estimand", "arm")  # of a group of segments
WORDS = (*KEYS, "segment", "method", "reason")
ERRORS = {"lift": "log_lift_se", "diff": "diff_se"}
ENDS = tuple(f"{scale}{end}" for scale in SCALES for end in ("", "_lower", "_upper"))
LEVELS = ("control", "confidence")
COUNTS = ("successes_control", "n_control", "successes_treatment", "n_treatment")


class _Source(NamedTuple):
    """Segments' rows and what is declared about them, from a result or a table of estimates."""

    rows: Sequence[ResultRow]
    better: Mapping[str | None, str | None]  # by metric
    declare: str  # how to say which way is better
    alpha: float
    backend: str | None


def _opened(result: object) -> _Source:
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
    better = {metric.name: metric.better for metric in spec.metrics}
    declare = "better='higher' on the metric in incr.analyze(...)"
    return _Source(result.rows, better, declare, spec.alpha, result.backend)


def _from_table(frame: nw.DataFrame) -> _Source:
    """Estimates made elsewhere, under the names of a result's full detail."""
    held = [
        name
        for name in (*WORDS, *ENDS, *ERRORS.values(), *LEVELS, *COUNTS)
        if name in frame.columns
    ]
    if "lift_se" in frame.columns and "log_lift_se" not in held:
        reason = "the error of log(1 + lift) is needed, and lift_se may be that of the lift itself"
        route = "a column log_lift_se: the error of the lift divided by 1 + lift"
        refuse("unknown_column", field="result", value="lift_se", route=route, reason=reason)
    if "segment" not in held or not any({*pair} <= {*held} for pair in ERRORS.items()):
        route = "result=<a table with the columns segment, and lift and log_lift_se or diff and diff_se>"
        refuse("unknown_column", field="result", value=None, allowed=frame.columns, route=route)
    columns = {}
    for name in held:
        cells = zip(frame[name].to_list(), missing(frame[name]), strict=True)
        read = label if name in WORDS else partial(check_number, name)
        columns[name] = [None if gone else read(value) for value, gone in cells]
    for name in ERRORS.values():
        if (least := min((one or 0.0 for one in columns.get(name, ())), default=0.0)) < 0.0:
            refuse("out_of_range", field=name, value=least, route=f"{name}=<errors of at least 0>")
    cells = zip(*columns.values(), strict=True)
    blank = {"metric": None, "arm": None}
    rows = [ResultRow(**blank | dict(zip(held, line, strict=True))) for line in cells]
    keys = {(row.metric, row.estimand, row.arm, row.segment) for row in rows}
    if not rows or len(keys) < len(rows) or None in columns["segment"]:
        reason = "each segment has one row, with its name, for each metric, estimand and arm"
        route = "result=<the table with one row for each segment>"
        refuse("ambiguous_labels", field="segment", value=None, route=route, reason=reason)
    better = dict.fromkeys(row.metric for row in rows)
    if "better" in frame.columns:
        for row, way in zip(rows, frame["better"].to_list(), strict=True):
            check_choice("better", way, ("higher", "lower"))
            if better[row.metric] not in (None, way):
                route, reason = "one word of better for each metric", "a metric has both"
                refuse("conflicting_option", field="better", value=way, route=route, reason=reason)
            better[row.metric] = way
    declare = "a column better in the table, with 'higher' for a metric that should rise"
    return _Source(rows, better, declare, DEFAULTS["alpha"], str(frame.implementation))


def _groups(source: _Source, metric: str | None) -> dict[tuple, list[ResultRow]]:
    """The segments' rows of each metric, estimand and treatment arm."""
    if metric is not None and metric not in source.better:
        names = tuple(source.better)
        refuse(
            "unknown_metric",
            field="metric",
            value=metric,
            allowed=names,
            route=_one_of("metric", names),
        )
    found: dict[tuple, list[ResultRow]] = {}
    for row in source.rows:
        if metric in (None, row.metric):
            found.setdefault((row.metric, row.estimand, row.arm), []).append(row)
    return found


def _estimate(row: ResultRow, scale: str) -> tuple[float, float] | None:
    """A segment's estimate and its variance; a lift's are those of the log ratio."""
    if scale == "diff":
        point, se = row.diff, row.diff_se
    elif _by_counts(row):
        return _from_counts(row)
    else:
        point = None if row.lift is None or row.lift <= -1.0 else math.log1p(row.lift)
        se = row.log_lift_se
    if point is None or se is None or not sys.float_info.min <= se * se < math.inf:
        return None
    return point, se * se


def _by_counts(row: ResultRow) -> bool:
    """Whether the exact test gave the row, so that its lift has no error."""
    return row.log_lift_se is None and row.method in EXACT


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
class _Group:
    """The segments of one metric, estimand and arm on one scale."""

    key: dict[str, str | None]
    rows: list[ResultRow]
    used: list[ResultRow]
    y: np.ndarray
    v: np.ndarray
    lost: dict[str, int]

    @classmethod
    def of(cls, key: tuple, rows: list[ResultRow], scale: str) -> "_Group":
        found = [(row, _estimate(row, scale)) for row in rows]
        used = [(row, one) for row, one in found if one is not None]
        y, v = np.array([one for _, one in used]).reshape(-1, 2).T
        few = sum(one is None and row.reason in NEVER_MEMBER for row, one in found)
        lost = {"lost_to_counts": few, "lost_to_outcomes": len(rows) - len(used) - few}
        return cls(dict(zip(KEYS, key, strict=True)), rows, [r for r, _ in used], y, v, lost)

    @property
    def name(self) -> str:
        return _about(self.key.values())


def _plain(label: str) -> str:
    """A label as people read it, in quotes where it would be invisible or break the line."""
    return label if label.isprintable() and label.strip() else repr(label)


def _about(key: Iterable[str | None]) -> str:
    return ", ".join(_plain(one) for one in key if one is not None) or "all"


def _why_lost(row: ResultRow, scale: str) -> str:
    """Why a segment does not take part."""
    if getattr(row, scale) is not None and getattr(row, ERRORS[scale]):
        return "not_representable"  # it has an error, whose square no float holds
    return (row.reason if getattr(row, scale) is None else None) or "no_error"


def _small(key: tuple, members: Iterable[ResultRow]) -> list[Note]:
    """The result's caution about small segments, and what it means here."""
    units = {
        row.segment: {row.arm: [row.n_control, row.n_treatment]}
        for row in members
        if None not in (row.n_control, row.n_treatment)
        and min(row.n_control, row.n_treatment) < FEW
        and not (row.lift is None and row.diff is None)
    }
    if not units:
        return []
    listed = ", ".join(map(_plain, units)) if len(units) <= SHOWN else f"{len(units)} segments"
    message = (
        f"an arm has fewer than {FEW} units in {listed}: errors measured on so few units are "
        "themselves uncertain, so differences are found too often"
    )
    return [Note("small_segments", message, key[0], key[2], details={"units": units})]


# Do the segments differ (§2 to §4)


def test(
    result: object,
    metric: str | None = None,
    *,
    alpha: float | None = None,
    prior_spread: float | Mapping[str, float] = PRIOR,
) -> Answer:
    """Whether effects differ between the segments of a result, by Cochran's test.

    Each metric is tested on its lift and on its difference, because equal lifts are not equal
    differences where segments have different averages. A noisy segment's effect is also drawn
    toward the others. `prior_spread` is how much effects typically vary between segments, as a
    standard deviation and a share of control's mean: 0.3 is 30%, on both scales. Where that mean
    is at or near zero, give it in the metric's units: `prior_spread={"diff": 5.0}`. `alpha` is
    the result's own when left out.

    `result` may also be a table of estimates made elsewhere, a row for each segment, with columns
    named as in a result's full detail: `segment`, and `lift` with `log_lift_se`, or `diff` with
    `diff_se`. `log_lift_se` is the error of log(1 + lift): if your tool gives the error of the lift
    itself, divide it by 1 + lift. `metric` and `arm` tell several apart;
    `alpha` is then 0.05, and shrunk differences need `control`, each segment's mean there.
    """
    source = _opened(result)
    groups = _groups(source, metric)
    alpha = check_alpha(source.alpha if alpha is None else alpha)
    priors = _checked_priors(prior_spread)
    rows, segments, notes, summary = [], [], [], []
    for key, members in groups.items():
        notes += _small(key, members)
        for scale in SCALES:
            group = _Group.of(key, members, scale)
            row, equal = _difference(group, scale, alpha)
            rows.append(row)
            prior = priors[scale] if scale in priors else _share(group, priors["share"])
            segments += _effects(group, scale, alpha, prior)
            if prior is None and row.q is not None:
                message = (
                    "no shrunk differences, as control's mean is unknown or at or near zero: give "
                    "prior_spread={'diff': <a typical spread in the metric's units>}"
                )
                notes.append(Note("no_scale", message, key[0], key[2]))
            if equal:
                message = f"on {scale}, the segments' estimates are equal to rounding"
                details = {"scale": scale}
                notes.append(Note("equal_segments", message, key[0], key[2], details=details))
        summary.append(f"{group.name}: {_in_words(rows[-2:])}")
    if any(one.confidence not in (None, 1.0 - alpha) for one in segments):
        message = (
            "the intervals of effect hold at `confidence`, as analysed, and those of shrunk at "
            f"{1.0 - alpha:.4g}: do not compare their widths"
        )
        notes.append(Note("two_levels", message, details={"shrunk": 1.0 - alpha}))
    if any(row.finding == "inconclusive" for row in rows):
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
def _share(group: _Group, share: float) -> float | None:
    """This share of control's mean over the segments, in the metric's units; None without one (§4)."""
    if not len(group.y) or any(row.control is None for row in group.used):
        return None
    control = np.array([row.control for row in group.used])
    units = [row.n_control for row in group.used]
    w = np.ones(len(control)) if None in units else np.array(units, dtype=float)
    size = abs(float((w * control).sum() / w.sum()))
    # Near zero: beside its error, or because segments above and below zero cancel.
    error = math.sqrt(float((w * w * group.v).sum())) / w.sum()
    cancelled = size < 0.5 * float((w * np.abs(control)).sum() / w.sum())
    return None if cancelled or error >= UNRELIABLE * size else share * size


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _difference(group: _Group, scale: str, alpha: float) -> tuple[Difference, bool]:
    """The test on one scale, and whether the estimates are all equal."""
    known = {**group.key, "scale": scale, "segments": len(group.y), **group.lost}
    if len(group.y) < 2:
        return Difference(**known, reason="too_few_segments"), False
    found = spread_of(group.y, group.v, alpha)
    *pooled, varies = pooled_mean(group.y, group.v, found.tau2, alpha)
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


def _effects(group: _Group, scale: str, alpha: float, prior: float | None) -> list[SegmentEffect]:
    """Every segment by itself and drawn toward the others."""
    drawn, reason, z = {}, "too_few_segments", critical(alpha / 2.0, None)
    if len(group.y) > 1:
        reason = "no_scale" if prior is None else "not_integrated"
        if prior is not None and (found := shrink(group.y, group.v, prior)):
            for row, mean, variance, weight in zip(group.used, *found[:3], strict=True):
                half = z * math.sqrt(variance)
                ends, lost = _shown((mean, mean - half, mean + half), scale)
                drawn[row.segment] = [*ends, float(weight), lost]
    used = {row.segment for row in group.used}

    def without(row: ResultRow) -> list[object]:
        return [*[None] * 4, reason if row.segment in used else _why_lost(row, scale)]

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


def _in_words(rows: Sequence[Difference]) -> str:
    """What the tests of a metric say, on both scales at once where they agree."""
    said = {
        "differs": "the effect differs between segments",
        "inconclusive": "no sign that the effect differs between segments",
        "unavailable": "too few segments have an estimate to compare",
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
class Contrast:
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

    def __repr__(self) -> str:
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
        return "\n".join([f"{about}: {said}, {numbers}", *_noted(self.notes)])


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
    `test`.
    """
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
            refuse(code, field=name, value=value, allowed=have, route=_one_of(name, have))
        groups = {key: rows for key, rows in groups.items() if value in (None, key[place])}
    (key, members), *_ = groups.items()
    rows = {row.segment: row for row in members}
    pair = []
    for name, value in (("segment", segment), ("against", against)):
        found = rows.get(label(value))
        if found is None:
            allowed = list(rows) if len(rows) <= SHOWN else None
            route = _one_of(name, list(rows))
            refuse("invalid_option", field=name, value=value, allowed=allowed, route=route)
        if _by_counts(found):
            reason = "its counts are small, and the exact test gives no error to compare with"
            route = "metrics=[incr.mean('<the same column>'), ...], the rate as a mean"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
        one = _estimate(found, scale)
        if one is None:
            why = _why_lost(found, scale)
            reason = {**ROW_REASONS, **REASONS}.get(why)
            route = f"{name}=<a segment with an estimate>"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
        pair.append(one)
    if label(segment) == label(against):
        route = _one_of("against", [name for name in rows if name != label(segment)])
        reason = "a segment does not differ from itself"
        refuse("conflicting_option", field="against", value=against, route=route, reason=reason)
    (one, var_one), (other, var_other) = pair
    apart, se = one - other, math.sqrt(var_one + var_other)
    half = critical(alpha / 2.0, None) * se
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
        notes=tuple(_small(key, (rows[label(segment)], rows[label(against)]))),
    )


def _one_of(name: str, values: Sequence[str | None]) -> str:
    listed = ", ".join(map(repr, values)) if len(values) <= SHOWN else f"{len(values)} labels"
    return f"{name}=<one of {listed}>"


# Which segments to pick (§6)


def rollout(
    result: object,
    metric: str | None = None,
    *,
    cost: float | Mapping[str, float] = 0.0,
    prior_spread: float = PRIOR,
) -> Answer:
    """The segments whose lift exceeds a cost, and what rolling out to them is worth.

    `cost` is the lift that just pays for a rollout, one for all metrics or by metric's name. The
    segments with the largest estimates were partly lucky; the value has that taken out. Each
    segment has the `chance` that it gains more than it costs, given all segments. The verdict is
    "gains" when the value is above zero and a chosen segment has a chance of at least 95%, and
    "expected_gain" when none has: no evidence, as with no effect anywhere the value is above zero
    about half of the time. Else it is "no_gain". The metric must have `better="higher"`; a table of estimates says so in
    a column `better`. `result` is as in `test`, and `prior_spread` a share of control's mean.
    """
    source = _opened(result)
    groups = _groups(source, metric)
    # Uptake has no good side of its own.
    groups = {key: rows for key, rows in groups.items() if key[1] != "uptake"} or groups
    costs = _costs(cost, {key[0] for key in groups}, source)
    prior = check_number("prior_spread", prior_spread, above=0.0)
    rows, segments, notes, summary = [], [], [], []
    for key, members in groups.items():
        notes += _small(key, members)
        group = _Group.of(key, members, "lift")
        row, chosen, chances = _rollout(group, costs.get(key[0], 0.0), prior)
        rows.append(row)
        used = {one.segment for one in group.used}
        for one in members:
            clears = chosen.get(one.segment)
            reason = "too_few_segments" if clears is None else None
            if one.segment not in used:
                reason = _why_lost(one, "lift")
            parts = {"segment": one.segment, "effect": one.lift, "chosen": clears}
            parts["chance"] = chances.get(one.segment)
            segments.append(RolloutSegment(**group.key, **parts, reason=reason))
        advice = _advice(row, {name: chances[name] for name in chances if chosen[name]})
        summary.append(f"{group.name}: {advice}")
    return Answer(tuple(rows), tuple(segments), tuple(summary), tuple(notes), source.backend)


def _costs(cost: object, names: set[str | None], source: _Source) -> dict[str | None, float]:
    """The cost of each metric that has one, and a refusal of metrics that should fall."""
    given = cost if isinstance(cost, Mapping) else dict.fromkeys(names, cost)
    for name in given:
        if name not in names:
            route = "cost={'<a metric of the result>': 0.02}"
            refuse(
                "unknown_metric",
                field="cost",
                value=name,
                allowed=sorted(filter(None, names)),
                route=route,
            )
    route = "cost=<a lift, such as 0.02>"
    costs = {
        name: check_number("cost", one, above=-1.0, route=route) for name, one in given.items()
    }
    for name in names:
        way = source.better.get(name)
        about = "the metric" if name is None else repr(name)
        if way is None:
            reason = f"nothing says whether a higher {about} is good"
            refuse(
                "missing_option", field="better", value=None, route=source.declare, reason=reason
            )
        if way == "lower":
            reason = f"{about} should fall, and a rollout is priced by how much lift it adds"
            route = "metric='<one that should rise>'"
            refuse("unsupported", field="better", value=way, route=route, reason=reason)
    return costs


def _rollout(
    group: _Group, cost: float, prior: float
) -> tuple[Rollout, dict[str, bool], dict[str, float]]:
    """The price of the segments beyond the cost, which they are, and each one's chance to gain."""
    known = {**group.key, "cost": cost, "segments": len(group.y), **group.lost}
    if len(group.y) < 2:
        return Rollout(**known, reason="too_few_segments"), {}, {}
    least = math.log1p(cost)
    clears = group.y > least
    chosen = {row.segment: bool(one) for row, one in zip(group.used, clears, strict=True)}
    known["chosen"] = int(clears.sum())
    found = shrink(group.y, group.v, prior, at=least)
    if found is None:
        return Rollout(**known, reason="not_integrated"), chosen, {}
    chances = {row.segment: float(p) for row, p in zip(group.used, found.chance, strict=True)}
    known["offset"] = (least - found.centre) / math.sqrt(group.v.mean())
    if known["offset"] >= NOISE:
        return Rollout(**known, reason="noise_dominated"), chosen, chances
    uncorrected = float((group.y - least)[clears].sum())
    bias = float(group.v @ found.density)
    value = uncorrected - bias
    sure = any(chosen[name] and p >= SURE for name, p in chances.items())
    row = Rollout(
        **known,
        verdict="no_gain" if value <= 0.0 else "gains" if sure else "expected_gain",
        value=value,
        value_uncorrected=uncorrected,
        selection_bias=bias,
        bias_share=bias / uncorrected if uncorrected else None,
    )
    return row, chosen, chances


def _advice(row: Rollout, chances: Mapping[str, float]) -> str:
    """The verdict in words, with the chance that each chosen segment gains."""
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
