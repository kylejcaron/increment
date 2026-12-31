"""Effects beside each other: a table with each interval drawn, and every number behind a row."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

import increment as incr
from increment.cells import USERS_DIFF_SE, USERS_LOG_LIFT_SE, WEIGHTS_DF
from increment.dashboard.charts import BAR, Frame, around, bar
from increment.dashboard.layout import Page, segment_name
from increment.dashboard.markup import Html, breakable, facts, h, heading, joined, table
from increment.dashboard.text import (
    LABELS,
    PERCENT,
    Words,
    confidence,
    count,
    listing,
    off_scale,
    p_text,
)

if TYPE_CHECKING:
    from increment.result import ResultRow


def by_metric(page: Page, row: "ResultRow") -> Html:
    arm = [f"{row.arm} against {row.control_arm}"] if page.several_arms else []
    notes = [*arm, *page.words.about(row)]
    small = h("small", "; ".join(notes)) if notes else None
    return joined([breakable(row.metric or "Uptake"), small])


def by_segment(page: Page, row: "ResultRow") -> Html:
    arm = h("small", row.arm) if page.several_arms else None
    return joined([breakable(segment_name(row.segment)), arm])


def effects(page: Page, groups: Mapping[str | None, Sequence["ResultRow"]], name: Callable) -> Html:
    """A table of effects, each drawn against no change; a column nobody fills is left out.

    The rows come under the names of their groups; a group named None has no heading.
    """
    words = page.words
    rows = [row for held in groups.values() for row in held]
    arms = any(row.control is not None for row in rows)
    treated = any(row.treatment is not None for row in rows)
    levels = {row.confidence for row in rows if row.confidence}
    head = [
        "",
        *(["Control"] if arms else []),
        *(["Treatment"] if treated else []),
        "Effect",
        h("span", "Drawing", class_="unseen"),
        f"{confidence(*levels)} interval" if len(levels) == 1 else "Interval",
        "Result",
    ]
    frames, lines = _frames(words, rows), []
    for title, held in groups.items():
        lines += [heading(title, len(head))] if title and held else []
        for row in held:
            form = words.value_format(row.metric)
            level = f"at {confidence(row.confidence)}" if len(levels) > 1 and row.confidence else ""
            ends = (row.effect_lower, row.effect_upper)
            drawn = bar(
                frames[_axis(row)], ends, row.effect, null=words.null(row), tone=words.tone(row)
            )
            values = [form.text(row.control)] if arms else []
            values += [form.text(row.treatment)] if treated else []
            other = off_scale(row, rows)
            effect = joined([h("strong", words.effect(row)), h("small", other) if other else None])
            interval = joined([words.interval(row), h("small", level) if level else None])
            lines.append([name(page, row), *values, effect, drawn, interval, _concluded(page, row)])
    return table(head, lines, class_="effects")


def _axis(row: "ResultRow") -> object:
    """Lifts share an axis; a difference has its metric's own."""
    return "lift" if row.scale == "lift" else row.metric


def _frames(words: Words, rows: Iterable["ResultRow"]) -> dict[object, Frame]:
    held: dict[object, list] = {}
    nulls: dict[object, list] = {}
    for row in rows:
        ends = (row.effect_lower, row.effect, row.effect_upper)
        held.setdefault(_axis(row), []).extend(ends)
        nulls.setdefault(_axis(row), [0.0]).append(words.null(row))
    return {axis: around(values, BAR, keep=nulls[axis]) for axis, values in held.items()}


def label(page: Page, row: "ResultRow") -> Html:
    return h("span", LABELS[row.finding], class_=f"label {page.words.tone(row)}")


def _concluded(page: Page, row: "ResultRow") -> Html:
    words = page.words
    said = [words.meaning(row), words.reason(row), _chance(row)]
    return joined([label(page, row), *(h("small", one) for one in said if one)])


def _chance(row: "ResultRow") -> str | None:
    """What a prior makes of the effect: a chance, which no test gives."""
    for name in ("better", "higher"):
        chance = row.extra.get(f"chance_{name}")
        if chance is not None:
            return f"{PERCENT.text(chance)} chance that it is {name}."
    return None


def exact(page: Page, row: "ResultRow") -> Html:
    """Everything a row holds, in words, unrounded."""
    words, metric = page.words, page.words.metrics.get(row.metric)
    named = [words.name(row), row.segment, row.date, row.arm]
    names = [str(one) for one in named if one is not None]
    sides = {"greater": "above", "less": "below", "two-sided": "either side of"}
    side = sides.get(row.alternative)  # a statistic of your own may not say
    margin = words.margin(row)
    judged = {None: None, True: "yes", False: "no"}[row.selected]
    size = row.extra.get("family_size")
    held = [
        ("Measures", None if metric is None else definition(metric)),
        ("Control", _arm(row.control, row.n_control, row.clusters_control, row.successes_control)),
        (
            "Treatment",
            _arm(row.treatment, row.n_treatment, row.clusters_treatment, row.successes_treatment),
        ),
        ("Lift", _both(row.lift, row.lift_lower, row.lift_upper)),
        ("Difference", _both(row.diff, row.diff_lower, row.diff_upper)),
        (
            "Own scale",
            _both(row.effect, row.effect_lower, row.effect_upper) if row.scale == "own" else None,
        ),
        ("Shown on", {"lift": "lift", "diff": "difference", "own": "its own scale"}[row.scale]),
        ("Confidence", row.confidence and confidence(row.confidence)),
        ("Tested", side and f"{side} {'its margin' if margin else 'no change'}"),
        ("Margin", margin),
        ("Test", row.method and incr.explain(row.method)),
        ("p-value", p_text(row.p_value)),
        ("Standard error", _raw(row.se)),
        ("Degrees of freedom", _raw(row.df)),
        ("Selected", judged and (f"{judged}, among {size} judged together" if size else judged)),
        *(
            (name.replace("_", " "), _raw(value))
            for name, value in row.extra.items()
            if not name.startswith("_") and name not in HIDDEN
        ),
    ]
    return h("section", h("h4", ", ".join(names)), facts(held), class_="exact")


# Facts the section does not list: the family size is shown beside the test, and the errors of a
# long-term row's users and weights are the detail that the full frame keeps.
HIDDEN = {"family_size", USERS_DIFF_SE, USERS_LOG_LIFT_SE, WEIGHTS_DF}


def _raw(value: object) -> str | None:
    if isinstance(value, float):
        return f"{value:.6g}"
    return None if value is None else str(value)


def _both(point: float | None, lower: float | None, upper: float | None) -> str | None:
    if (point, lower, upper) == (None, None, None):
        return None
    ends = [_raw(end) or "open" for end in (lower, upper)]
    held = "no interval" if (lower, upper) == (None, None) else f"{ends[0]} to {ends[1]}"
    return f"{_raw(point) or 'no value'} ({held})"


def _arm(
    value: float | None, units: int | None, clusters: int | None, met: int | None
) -> str | None:
    parts = [
        _raw(value),
        None if units is None else f"{count(units)} units",
        None if clusters is None else f"{count(clusters)} clusters",
        None if met is None else f"{count(met)} of them yes",
    ]
    return ", ".join(filter(None, parts)) or None


def definition(metric: incr.Metric) -> str:
    """What a metric is, from the options it was declared with."""
    column, below = metric.outcome, metric.denominator
    base = {
        "mean": f"average of {column} per unit",
        "ratio": f"total of {column} over total of {below}",
        "conversion": f"share of units with {column}",
        "quantile": f"the {metric.q} quantile of {column} over units",
        "custom": f"your own statistic of {column}",
        "long_term": metric.index
        and f"what {metric.index.outcome} is expected to be in the long term, by an index of "
        f"{listing(metric.measured)}",
    }[metric.kind]
    first, after = metric.band or (None, None)
    until = "or later" if after is None else f"to {after - 1}"
    parts = [
        base,
        metric.band and f"on day {first} {until}, counted from entering as day 0",
        metric.days and f"over the first {metric.days} days of each unit",
        None if metric.floor is None else f"values below {metric.floor:g} raised to it",
        None if metric.cap is None else f"values above {metric.cap:g} cut to it",
        {"zero": "a missing value counts as 0", "skip": "a unit without a value is left out"}.get(
            metric.missing
        ),
        metric.covariates and f"adjusted for {listing(metric.covariates)}",
    ]
    return "; ".join(filter(None, parts))
