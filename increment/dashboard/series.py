"""One metric over days: a trajectory for each segment and arm, with its interval."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd
from coeftable import DateAxis, Rule, Sparkline
from coeftable.spec import Cell

from increment.dashboard.layout import segment_name
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.tables import LIGHT, ROLE, KeyedTable, fragment, grid, title
from increment.dashboard.text import ESTIMANDS, Format, Words
from increment.result import ResultRow

type Records = list[dict[str, Any]]


@dataclass(frozen=True)
class _Trend(Sparkline):
    """A trajectory in the colour of its row's last estimate, with an axis in its metric's units."""

    rows: Sequence[Mapping[str, Any]] = ()

    def cell(self, ctx: Cell) -> str:
        row = self.rows[ctx.index]
        drawn = replace(self, y_axis_fmt=lambda v: row["form"].text(v, signed=True))
        return Sparkline.cell(drawn, replace(ctx, color_rule=lambda *_: row["tone"]))


def draw(
    words: Words, rows: Sequence[ResultRow], *, absolute: bool, colours: Mapping[str, str]
) -> Html | None:
    """Each arm's effect over days, or with `absolute` each arm's own value beside control."""
    built = _values(words, rows, colours) if absolute else _effects(words, rows)
    if built is None:
        return None
    table, trend = built
    empty = len({point["date"] for point in trend if point["y"] is None})
    said = f"{empty} of {len({point['date'] for point in trend})} days have no value."
    note = h("p", said, class_="series-note") if empty else None
    return h("div", fragment(table), note, class_="series")


def table(words: Words, rows: Sequence[ResultRow]) -> KeyedTable | None:
    """The effects as a table for a notebook: the page's figure without its note on missing days."""
    built = _effects(words, rows)
    return None if built is None else built[0]


def _effects(words: Words, rows: Sequence[ResultRow]) -> tuple[KeyedTable, Records] | None:
    # A day may have its effect on another scale than the others; a line keeps to the usual one.
    scales: dict[tuple, Counter] = {}
    for row in rows:
        if row.effect is not None:
            scales.setdefault((row.metric, row.estimand), Counter())[row.scale] += 1
    usual = {key: found.most_common(1)[0][0] for key, found in scales.items()}
    drawn = [row for row in rows if row.scale == usual.get((row.metric, row.estimand), "")]
    if not drawn:
        return None
    several = len({metric for metric, _ in usual}) > 1
    dates = dict.fromkeys(row.date for row in drawn)
    main: Records = []
    trend: Records = []
    grouped = by(drawn, "metric", "segment", "arm", "estimand")
    for n, ((metric, segment, arm, estimand), group) in enumerate(grouped.items()):
        last = next((row for row in reversed(group) if row.effect is not None), None)
        named = {"Metric": joined([title(metric or "uptake")])} if several else {}
        main.append(
            named
            | {
                "row": str(n),
                "Series": _label(segment, estimand),
                "Arm": joined([arm]),
                "null": words.null(last) if last and last.role == "guardrail" else None,
                "tone": ROLE[_tone(words, last)] if last else "neutral",
                "form": words.effect_format(metric, usual[metric, estimand]),
            }
        )
        trend += points(n, None, "effect", dates, group)
    guardrail = Rule(at="null", axis="y", color=LIGHT["guardrail"], width=1.5, dash="dashed")
    column = _Trend(
        "Trajectory", data=pd.DataFrame(trend), rows=main, annotations=(guardrail,), height=156,
        scale="row" if len(usual) > 1 else "table",
        # Room for the longest label of any row, and a letter to spare: some are wider than others.
        y_axis_fmt=lambda v: max((row["form"].text(v, signed=True) for row in main), key=len) + "0",
        **DAYS,
    )  # fmt: skip
    return grid(main, [*(["Metric"] if several else []), "Series", "Arm"], column), trend


def _values(
    words: Words, rows: Sequence[ResultRow], colours: Mapping[str, str]
) -> tuple[KeyedTable, Records] | None:
    if not any(row.control is not None or row.treatment is not None for row in rows):
        return None
    dates = dict.fromkeys(row.date for row in rows)
    main: Records = []
    trend: Records = []
    for n, ((segment, estimand), group) in enumerate(by(rows, "segment", "estimand").items()):
        main.append({"row": str(n), "Series": _label(segment, estimand)})
        trend += points(n, rows[0].control_arm, "control", dates, group)
        for (arm,), held in by(group, "arm").items():
            trend += points(n, arm, "treatment", dates, held)
    column = lines("Trajectory", trend, colours, words.value_format(rows[0].metric))
    return grid(main, ["Series"], column), trend


# What every drawing of days has in common.
DAYS: dict[str, Any] = {
    "value": "y", "ci": ("lo", "hi"), "x": "date", "width": 560, "show_y_axis": True,
    "autoscale": "robust", "axis_fmt": DateAxis(),
}  # fmt: skip


def lines(
    label: str, trend: Records, colours: Mapping[str, str], form: Format, **options: Any
) -> Sparkline:
    """A row's sides over days, each a line in its colour with its interval."""
    options = {"height": 156} | DAYS | options
    return Sparkline(
        label, data=pd.DataFrame(trend), series="side", series_colors=colours, ref=None,
        show_ribbon=True, scale="table", y_axis_fmt=form.text, **options,
    )  # fmt: skip


def points(
    row: int, side: str | None, field: str, dates: Iterable[Any], held: Sequence[Any]
) -> Records:
    """A side's value and interval on each day. A day without one is None, which leaves a gap."""

    def read(one: Any, name: str) -> object:  # an arm's own interval is among the extra numbers
        return getattr(one, name) if hasattr(one, name) else one.extra.get(name)

    at = {one.date: one for one in held}
    named = {"y": field, "lo": f"{field}_lower", "hi": f"{field}_upper"}
    return [
        {"row": str(row), "side": side, "date": pd.Timestamp(day)}
        | {key: read(at[day], name) if day in at else None for key, name in named.items()}
        for day in dates
    ]


def by(rows: Iterable[Any], *keys: str) -> dict[tuple, list[Any]]:
    """Rows grouped by their attributes, in the order they first appear."""
    groups: dict[tuple, list] = {}
    for row in rows:
        groups.setdefault(tuple(getattr(row, key) for key in keys), []).append(row)
    return groups


def _label(segment: str | None, estimand: str | None) -> Html:
    """A series' name: its segment, and its estimand, which keeps each series to one."""
    effect = None if estimand in (None, "uptake") else f", {ESTIMANDS[estimand]}"
    return joined([segment_name(segment), effect])


def _tone(words: Words, row: ResultRow) -> str:
    """Where the interval lies: a day's row is for watching, so no test says it."""
    metric, null = words.metrics.get(row.metric), words.null(row)
    above = row.effect_lower is not None and row.effect_lower > null
    below = row.effect_upper is not None and row.effect_upper < null
    if metric is None or metric.better is None or not (above or below):
        return "found" if above or below else "open"
    return "good" if above == (metric.better == "higher") else "bad"
