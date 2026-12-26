"""What a result by segment says about its segments: do they differ, which two, which to pick.

Section numbers are those of pilot/features/heterogeneity/method.md.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import partial
from typing import ClassVar, NamedTuple

import narwhals as nw
import numpy as np

from incr.cells import NEVER_MEMBER, Note
from incr.cells import REASONS as ROW_REASONS
from incr.columns import missing, open_table
from incr.design import label
from incr.errors import SHOWN, check_alpha, check_choice, check_number, refuse
from incr.heterogeneity.pool import ENOUGH, pooled_mean, shrink, spread_of
from incr.numerics import interval
from incr.plan import EXACT
from incr.result import Result, ResultRow
from incr.spec import DEFAULTS
from incr.tables import aligned, as_frame, as_text

SCALES = ("lift", "diff")
PRIOR = 0.30  # typical spread of log ratios between segments, before looking (§4)
NOISE = 2.0  # typical errors between the mean effect and the cost past which nothing is priced (§6)

# Why a number is missing here, beside the reasons of an ordinary row.
REASONS = {
    "too_few_segments": "fewer than two segments have an estimate with an error on this scale",
    "lost_to_outcomes": "a segment is left out for what was measured in it, so the spread over all "
    "segments is not known",
    "i2_needs_five_segments": f"with fewer than {ENOUGH} segments I2 is mostly noise; its interval stands",
    "no_error": "the segment's estimate has no error on this scale, as when an arm never converts",
    "not_integrated": "the segments lie too many errors apart to average over their spread",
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
    i2: float | None = None  # the share of `q` that chance does not explain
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
    # "rollout": worth more than the cost; "no_net_benefit": not shown to be, which is no forecast
    # of a loss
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
        parts += [aligned(as_text(rows, _columns(rows))) for rows in (self.rows, self.segments)]
        parts.append([f"note: {note.metric}: {note.message}" for note in self.notes])
        return "\n\n".join("\n".join(lines) for lines in parts if lines)


def _columns(rows: Sequence[object], detail: str = "default") -> list[str]:
    names = [one.name for one in fields(rows[0])]
    if detail == "default":
        names = names[: names.index(rows[0].LAST) + 1]
    split = any(row.estimand is not None for row in rows)
    return [name for name in names if split or name != "estimand"]


# Reading the result (§1)


KEYS = ("metric", "estimand", "arm")  # of a group of segments
WORDS = (*KEYS, "segment", "method", "reason")
ENDS = tuple(f"{scale}{end}" for scale in SCALES for end in ("", "_lower", "_upper", "_se"))
COUNTS = ("successes_control", "n_control", "successes_treatment", "n_treatment")


class _Source(NamedTuple):
    """Segments' rows and what is declared about them, from a result or a table of estimates."""

    rows: Sequence[ResultRow]
    better: Mapping[str | None, str | None]  # by metric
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
    return _Source(result.rows, better, spec.alpha, result.backend)


def _from_table(frame: nw.DataFrame) -> _Source:
    """Estimates made elsewhere, under the names of a result's full detail."""
    held = [name for name in (*WORDS, *ENDS, *COUNTS) if name in frame.columns]
    if "segment" not in held or not any({one, f"{one}_se"} <= {*held} for one in SCALES):
        route = (
            "result=<a table with the columns segment, and lift and lift_se or diff and diff_se>"
        )
        refuse("unknown_column", field="result", value=None, allowed=frame.columns, route=route)
    columns = {}
    for name in held:
        cells = zip(frame[name].to_list(), missing(frame[name]), strict=True)
        read = label if name in WORDS else partial(check_number, name)
        columns[name] = [None if gone else read(value) for value, gone in cells]
    for name in ("lift_se", "diff_se"):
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
    return _Source(rows, better, DEFAULTS["alpha"], str(frame.implementation))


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
        se = row.lift_se
    if point is None or se is None or not 0.0 < se * se < math.inf:
        return None
    return point, se * se


def _by_counts(row: ResultRow) -> bool:
    """Whether the exact test gave the row, so that its lift has no error."""
    return row.lift_se is None and row.method in EXACT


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
        return ", ".join(filter(None, self.key.values())) or "all"


def _why_lost(row: ResultRow, scale: str) -> str:
    """Why a segment does not take part."""
    return (row.reason if getattr(row, scale) is None else None) or "no_error"


# Do the segments differ (§2 to §4)


def test(
    result: object,
    metric: str | None = None,
    *,
    alpha: float | None = None,
    prior_spread: float = PRIOR,
) -> Answer:
    """Whether effects differ between the segments of a result, by Cochran's test.

    Each metric is tested on its lift and on its difference, because equal lifts are not equal
    differences where segments have different averages. A noisy segment's effect is also drawn
    toward the others. `prior_spread` is how much effects typically vary between segments, as a
    standard deviation: of log ratios by default, so choose it in the metric's own units before
    you use the shrunk differences. `alpha` is the result's own when left out.

    `result` may also be a table of estimates made elsewhere, a row for each segment, with columns
    named as in a result's full detail: `segment`, and `lift` with `lift_se`, the error of the log
    ratio, or `diff` with `diff_se`. `metric` and `arm` tell several apart; `alpha` is then 0.05.
    """
    source = _opened(result)
    groups = _groups(source, metric)
    alpha = check_alpha(source.alpha if alpha is None else alpha)
    prior = check_number("prior_spread", prior_spread, above=0.0)
    rows, segments, notes, summary = [], [], [], []
    for key, members in groups.items():
        for scale in SCALES:
            group = _Group.of(key, members, scale)
            row, equal = _difference(group, scale, alpha)
            rows.append(row)
            segments += _effects(group, scale, alpha, prior)
            if equal:
                message = f"on {scale}, the segments' estimates are equal to rounding"
                details = {"scale": scale}
                notes.append(
                    Note("equal_segments", message, key[0], arm=members[0].arm, details=details)
                )
        summary.append(f"{group.name}: {_in_words(rows[-2:])}")
    if any(row.finding == "inconclusive" for row in rows):
        summary.append(
            "Few or noisy segments can hide a difference: incr.heterogeneity.test_power says how "
            "often one would be found."
        )
    return Answer(tuple(rows), tuple(segments), tuple(summary), tuple(notes), source.backend)


def _difference(group: _Group, scale: str, alpha: float) -> tuple[Difference, bool]:
    """The test on one scale, and whether the estimates are all equal."""
    known = {**group.key, "scale": scale, "segments": len(group.y), **group.lost}
    if len(group.y) < 2:
        return Difference(**known, reason="too_few_segments"), False
    found = spread_of(group.y, group.v, alpha)
    *pooled, varies = pooled_mean(group.y, group.v, found.tau2, alpha)
    pooled, pooled_lower, pooled_upper = _shown(pooled, scale, alpha)
    reason = None if found.i2 is not None else "i2_needs_five_segments"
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
        pooled_lower=pooled_lower,
        pooled_upper=pooled_upper,
        confidence=1.0 - alpha,
        reason=reason,
    )
    return row, not varies


def _shown(values: Iterable[float], scale: str, alpha: float) -> list[float]:
    """An estimate and its ends, a lift's back from logarithms."""
    try:
        return [math.expm1(value) for value in values] if scale == "lift" else list(values)
    except OverflowError:
        reason = "with so few segments an interval this wide has no end that a number can hold"
        route = "alpha=<a larger level>"
        refuse("not_representable", field="alpha", value=alpha, route=route, reason=reason)


def _effects(group: _Group, scale: str, alpha: float, prior: float) -> list[SegmentEffect]:
    """Every segment by itself and drawn toward the others."""
    drawn, reason = {}, "too_few_segments"
    if len(group.y) > 1:
        reason = "not_integrated"
        if found := shrink(group.y, group.v, prior):
            for row, mean, variance, weight in zip(group.used, *found[:3], strict=True):
                ends = interval(float(mean), math.sqrt(variance), None, alpha / 2.0)
                drawn[row.segment] = [*_shown((float(mean), *ends), scale, alpha), float(weight)]
    used = {row.segment for row in group.used}
    names = ("shrunk", "shrunk_lower", "shrunk_upper", "weight")
    return [
        SegmentEffect(
            **group.key,
            segment=row.segment,
            scale=scale,
            effect=getattr(row, scale),
            effect_lower=getattr(row, f"{scale}_lower"),
            effect_upper=getattr(row, f"{scale}_upper"),
            **dict(zip(names, drawn.get(row.segment, (None,) * 4), strict=True)),
            reason=None
            if row.segment in drawn
            else reason
            if row.segment in used
            else _why_lost(row, scale),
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

    def __repr__(self) -> str:
        """The comparison on one line."""
        about = ", ".join(filter(None, (self.metric, self.estimand, self.arm))) or "all"
        numbers = [f"{one:.4g}" for one in (self.effect, self.effect_lower, self.effect_upper)]
        ends = f"{numbers[1]} to {numbers[2]} at confidence {self.confidence:.4g}"
        return f"{about}: {self.segment} against {self.against}, {self.scale} {numbers[0]} ({ends})"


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
    (one, var_one), (other, var_other) = pair
    apart, se = one - other, math.sqrt(var_one + var_other)
    ends = interval(apart, se, None, alpha / 2.0)
    effect, lower, upper = _shown((apart, *ends), scale, alpha)
    return Contrast(
        **dict(zip(KEYS, key, strict=True)),
        segment=label(segment),
        against=label(against),
        scale=scale,
        effect=effect,
        effect_lower=lower,
        effect_upper=upper,
        confidence=1.0 - alpha,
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
    segments with the largest estimates were partly lucky; the value has that taken out. A higher
    metric must be better. `result` and `prior_spread` are as in `test`.
    """
    source = _opened(result)
    groups = _groups(source, metric)
    costs = _costs(cost, {key[0] for key in groups}, source)
    prior = check_number("prior_spread", prior_spread, above=0.0)
    rows, segments, summary = [], [], []
    for key, members in groups.items():
        group = _Group.of(key, members, "lift")
        row, chosen = _rollout(group, costs.get(key[0], 0.0), prior)
        rows.append(row)
        used = {one.segment for one in group.used}
        for one in members:
            clears = chosen.get(one.segment)
            reason = "too_few_segments" if clears is None else None
            if one.segment not in used:
                reason = _why_lost(one, "lift")
            parts = {"segment": one.segment, "effect": one.lift, "chosen": clears}
            segments.append(RolloutSegment(**group.key, **parts, reason=reason))
        summary.append(
            f"{group.name}: {_advice(row, [name for name, yes in chosen.items() if yes])}"
        )
    return Answer(tuple(rows), tuple(segments), tuple(summary), backend=source.backend)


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
        if source.better.get(name) == "lower":
            reason = f"{name!r} should fall, and a rollout is priced by how much lift it adds"
            route = "metric='<one that should rise>'"
            refuse("unsupported", field="better", value="lower", route=route, reason=reason)
    return costs


def _rollout(group: _Group, cost: float, prior: float) -> tuple[Rollout, dict[str, bool]]:
    """The price of the segments beyond the cost, and which they are."""
    known = {**group.key, "cost": cost, "segments": len(group.y), **group.lost}
    if len(group.y) < 2:
        return Rollout(**known, reason="too_few_segments"), {}
    least = math.log1p(cost)
    clears = group.y > least
    chosen = {row.segment: bool(one) for row, one in zip(group.used, clears, strict=True)}
    known["chosen"] = int(clears.sum())
    found = shrink(group.y, group.v, prior, at=least)
    if found is None:
        return Rollout(**known, reason="not_integrated"), chosen
    known["offset"] = (least - found.centre) / math.sqrt(group.v.mean())
    if known["offset"] >= NOISE:
        return Rollout(**known, reason="noise_dominated"), chosen
    uncorrected = float((group.y - least)[clears].sum())
    bias = float(group.v @ found.density)
    value = uncorrected - bias
    row = Rollout(
        **known,
        verdict="rollout" if value > 0.0 else "no_net_benefit",
        value=value,
        value_uncorrected=uncorrected,
        selection_bias=bias,
        bias_share=bias / uncorrected if uncorrected else None,
    )
    return row, chosen


def _advice(row: Rollout, chosen: Sequence[str]) -> str:
    """The verdict in words."""
    if row.verdict == "rollout":
        return f"roll out to {', '.join(chosen)}"
    if row.verdict == "no_net_benefit":
        return "no segments are shown to be worth more than the cost"
    return f"not evaluated: {REASONS[row.reason]}"
