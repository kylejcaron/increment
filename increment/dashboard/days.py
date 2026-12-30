"""Effects by day: a drawing for each metric, with the arms' values and the numbers behind it."""

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import increment as incr
from increment.dashboard.charts import Line, over_days
from increment.dashboard.layout import Page, Section, download, legend, note, segment_name
from increment.dashboard.markup import Html, folded, h, joined, listed, table
from increment.dashboard.text import confidence, count, explained, off_scale

if TYPE_CHECKING:
    from increment.result import ResultRow


TRENDS = {
    "cumulative": "Everything up to each day",
    "completed": "Everything up to each day, from units whose window is over",
    "daily": "Each day by itself",
}


def days(page: Page) -> Section | None:
    """The effects by day as lines, with the arms' values and a table behind each drawing."""
    if not page.views.days:
        return None
    text = "For watching: nothing is concluded from a day, and the decision does not use them."
    parts = [h("p", text)]
    for result in page.views.days:
        series: dict[tuple, list] = {}
        for row in result.rows:
            series.setdefault((row.metric, row.estimand, row.segment), []).append(row)
        figures = [_figure(page, result, key, rows) for key, rows in series.items()]
        by = f", by {result.spec.by}" if result.spec.by else ""
        parts += [
            h("h3", TRENDS[result.spec.trend] + by),
            h("div", *figures, class_="figures"),
            listed(map(note, result.notes)),
            download(result, f"by day, {result.spec.trend}{by}"),
        ]
    return Section("Over time", joined(parts))


def _figure(page: Page, result: incr.Result, key: tuple, rows: Sequence["ResultRow"]) -> Html:
    """One metric's effect over days, one line for each arm."""
    words = page.words
    metric, _, segment = key
    dates = list(dict.fromkeys(row.date for row in rows))
    arms = list(dict.fromkeys(row.arm for row in rows))
    # A day without a lift may still show a difference; the drawing keeps to one scale.
    scale = Counter(row.scale for row in rows if row.effect is not None).most_common(1)
    scale = scale[0][0] if scale else "lift"
    drawn = [row for row in rows if row.scale == scale]
    at = {
        (row.arm, row.date): (row.effect, row.effect_lower, row.effect_upper)
        for row in drawn
        if row.effect is not None
    }
    nothing = (None, None, None)
    lines = [
        Line(arm, page.arms.get(arm, "arm1"), [at.get((arm, day), nothing) for day in dates])
        for arm in arms
    ]
    form = words.effect_format(metric, scale)
    names = [words.name(rows[0]), segment and f"{result.spec.by} {segment_name(segment)}"]
    title = ", ".join(filter(None, names))
    last = next((row for row in reversed(drawn) if row.effect is not None), None)
    if last is None:
        return h(
            "figure",
            h("figcaption", h("strong", title), " no day has an estimate."),
            *[h("small", text) for text in _gaps(rows, scale)],
            _arm_values(page, result.spec, dates, rows),
            folded("The numbers", _day_table(page, rows)),
        )
    across = [(0.0, "zero")]
    if words.null(last):
        across.append((words.null(last), "margin"))
    drawing, cut = over_days(dates, lines, form.tick, across=across)
    level = f", {confidence(last.confidence)} interval" if last.confidence else ""
    arm = f" {last.arm}" if len(lines) > 1 else ""
    latest = f"{arm} {last.date}: {words.effect(last)} ({words.interval(last)}{level})"
    beyond = f"Numbers beyond the edge of the drawing: {cut}. The table has them." if cut else None
    remarks = [h("small", text) for text in (beyond, *_gaps(rows, scale)) if text]
    return h(
        "figure",
        h("figcaption", h("strong", title), latest),
        legend(lines) if len(lines) > 1 else None,
        drawing,
        *remarks,
        _arm_values(page, result.spec, dates, rows),
        folded("The numbers", _day_table(page, rows)),
    )


def _gaps(rows: Sequence["ResultRow"], scale: str) -> list[str]:
    """How many days of each arm are not in the drawing, and why; they are gaps, not zeros."""
    days = Counter(row.arm for row in rows)
    lost = Counter((row.arm, row.reason) for row in rows if row.effect is None and row.reason)
    other = Counter(row.arm for row in rows if row.effect is not None and row.scale != scale)
    of = {arm: f"{arm}: " if len(days) > 1 else "" for arm in days}
    said = [
        f"{of[arm]}{count(n)} of {days[arm]}. {explained(code)}" for (arm, code), n in lost.items()
    ]
    gone = [f"{of[arm]}{count(n)} of {days[arm]}." for arm, n in other.items()]
    what = {"lift": "a lift", "diff": "a difference"}.get(scale, "the drawing")
    return [
        *([f"Days without an effect: {' '.join(said)}"] if said else []),
        *(
            [f"Days without {what}, whose effect only the table has: {' '.join(gone)}"]
            if gone
            else []
        ),
    ]


def _arm_values(
    page: Page, spec: incr.Spec, dates: list, rows: Sequence["ResultRow"]
) -> Html | None:
    """Each arm's own value over days."""
    held: dict[str, dict] = {}
    for row in rows:
        for arm, side in ((row.control_arm, "control"), (row.arm, "treatment")):
            ends = (row.extra.get(f"{side}_{end}") for end in ("lower", "upper"))
            held.setdefault(arm, {})[row.date] = (getattr(row, side), *ends)
    nothing = (None, None, None)
    lines = [
        Line(arm, page.arms.get(arm, "arm1"), [points.get(day, nothing) for day in dates])
        for arm, points in held.items()
    ]
    if not any(point[0] is not None for line in lines for point in line.points):
        return None
    form = page.words.value_format(rows[0].metric)
    drawing, _ = over_days(dates, lines, form.tick)
    title = h("summary", "Each arm's value")
    level = confidence(1.0 - spec.alpha)
    text = h("small", f"The bands are {level} intervals of each arm alone, not of the effect.")
    return h("details", title, legend(lines), drawing, text, open=spec.trend == "daily")


def _day_table(page: Page, rows: Sequence["ResultRow"]) -> Html:
    words, form = page.words, page.words.value_format(rows[0].metric)
    several = page.several_arms
    head = ["Day", *(["Arm"] if several else []), "Control", "Treatment", "Effect", "Interval"]
    lines = []
    for row in rows:
        other = off_scale(row, rows)
        effect = f"{words.effect(row)} ({other})" if other else words.effect(row)
        values = [form.text(row.control), form.text(row.treatment)]
        lines.append(
            [row.date, *([row.arm] if several else []), *values, effect, words.interval(row)]
        )
    return table(head, lines)
