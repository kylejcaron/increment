"""One metric over days: a trajectory for each segment and arm, with its interval."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import pandas as pd
from coeftable import DateAxis, Passthrough, Rule, Sparkline
from coeftable.spec import Cell

from increment.dashboard.layout import segment_name
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.tables import LIGHT, ROLE, _KeyedTable, _theme, fragment, title
from increment.dashboard.text import ESTIMANDS, Format, Words

if TYPE_CHECKING:
    from increment.result import ResultRow

Pick = Callable[["ResultRow"], tuple[object, object, object]]


@dataclass(frozen=True)
class _Trend(Sparkline):
    """A trajectory in the colour of its row's last estimate, with an axis in its metric's units."""

    tones: tuple[str, ...] = ()
    forms: tuple[Format, ...] = ()

    def cell(self, ctx: Cell) -> str:
        form = self.forms[ctx.index]
        drawn = replace(self, y_axis_fmt=lambda v: form.text(v, signed=True))
        colour = replace(ctx, color_rule=lambda *_: self.tones[ctx.index])
        return Sparkline.cell(drawn, colour)


def draw(
    words: Words, rows: Sequence["ResultRow"], *, absolute: bool, colours: Mapping[str, str]
) -> Html | None:
    """Each arm's effect over days, or with `absolute` each arm's own value beside control."""
    if absolute:
        return _values(words, rows, colours)
    built = _effects(words, rows)
    return None if built is None else _figure(*built)


def table(words: Words, rows: Sequence["ResultRow"]) -> _KeyedTable | None:
    """The effects as a table for a notebook: the page's figure without its note on missing days."""
    built = _effects(words, rows)
    return None if built is None else built[0]


def _effects(words: Words, rows: Sequence["ResultRow"]) -> tuple[_KeyedTable, list, int] | None:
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
    dates = list(dict.fromkeys(row.date for row in drawn))
    main: list[dict[str, object]] = []
    tones: list[str] = []
    forms: list[Format] = []
    trend: list[dict[str, object]] = []
    grouped = _by(drawn, "metric", "segment", "arm", "estimand")
    for n, ((metric, segment, arm, estimand), group) in enumerate(grouped.items()):
        key = str(n)
        last = next((row for row in reversed(group) if row.effect is not None), None)
        tones.append(ROLE.get(_tone(words, last), "neutral") if last is not None else "neutral")
        forms.append(words.effect_format(metric, usual[metric, estimand]))
        guard = last is not None and last.role == "guardrail"
        cells = _cells(key, _label(segment, estimand), arm, words.null(last) if guard else None)
        main.append(cells | ({"metric": joined([title(metric or "uptake")])} if several else {}))
        trend += _points(key, "effect", dates, {row.date: row for row in group}, _effect)
    guardrail = Rule(at="null", axis="y", color=LIGHT["guardrail"], width=1.5, dash="dashed")
    column = _Trend(
        label="Trajectory", value="y", ci=("lo", "hi"), x="date", data=pd.DataFrame(trend),
        tones=tuple(tones), forms=tuple(forms), annotations=(guardrail,), width=560, height=156,
        show_y_axis=True, autoscale="robust", scale="row" if len(usual) > 1 else "table",
        axis_fmt=DateAxis(),
        # Room for the longest label of any row, and a letter to spare: some are wider than others.
        y_axis_fmt=lambda v: max((form.text(v, signed=True) for form in forms), key=len) + "0",
    )  # fmt: skip
    return _table(main, column), trend, len(dates)


def _values(words: Words, rows: Sequence["ResultRow"], colours: Mapping[str, str]) -> Html | None:
    if not any(row.control is not None or row.treatment is not None for row in rows):
        return None
    dates = list(dict.fromkeys(row.date for row in rows))
    form = words.value_format(rows[0].metric)
    control = rows[0].control_arm
    arms = list(dict.fromkeys(row.arm for row in rows))
    main: list[dict[str, object]] = []
    trend: list[dict[str, object]] = []
    for n, ((segment, estimand), group) in enumerate(_by(rows, "segment", "estimand").items()):
        key = str(n)
        main.append(_cells(key, _label(segment, estimand), None, None))
        lines = [(control, "control", group)]
        lines += [(arm, "treatment", [row for row in group if row.arm == arm]) for arm in arms]
        for side, field, held in lines:
            at = {row.date: row for row in held}
            trend += _points(key, side, dates, at, _value(field))
    column = Sparkline(
        label="Trajectory", value="y", ci=("lo", "hi"), x="date", data=pd.DataFrame(trend),
        series="side", series_colors=colours, ref=None, show_ribbon=True, width=560, height=156,
        show_y_axis=True, autoscale="robust", scale="table", axis_fmt=DateAxis(),
        y_axis_fmt=lambda v: form.text(v),
    )  # fmt: skip
    return _figure(_table(main, column), trend, len(dates))


def _label(segment: str | None, estimand: str | None) -> str:
    """A series' name: its segment, and its estimand, which keeps each series to one."""
    name = segment_name(segment)
    return name if estimand in (None, "uptake") else f"{name}, {ESTIMANDS[estimand]}"


def _cells(key: str, label: str, arm: str | None, null: object) -> dict[str, object]:
    """One row's cells. Names are escaped here, since a table cell shows its text verbatim."""
    cells = {"row": key, "series": joined([label])}
    if arm is not None:
        cells["arm"] = joined([arm])
    return {**cells, "null": null}


def _table(main: list[dict[str, object]], column: Sparkline) -> _KeyedTable:
    columns = [Passthrough("Metric", "metric")] if "metric" in main[0] else []
    columns.append(Passthrough("Series", "series"))
    if any("arm" in cells for cells in main):
        columns.append(Passthrough("Arm", "arm"))
    return _KeyedTable(pd.DataFrame(main), rows="row", columns=[*columns, column], theme=_theme())


def _effect(row: "ResultRow") -> tuple[object, object, object]:
    return row.effect, row.effect_lower, row.effect_upper


def _value(field: str) -> Pick:
    """An arm's own value and its interval, as the result carries them."""

    def pick(row: "ResultRow") -> tuple[object, object, object]:
        return getattr(row, field), row.extra.get(f"{field}_lower"), row.extra.get(f"{field}_upper")

    return pick


def _points(
    key: str, side: str | None, dates: list[Any], at: Mapping[Any, "ResultRow"], pick: Pick
) -> list[dict[str, object]]:
    """One record a day. A day without a value is None, which the line leaves as a gap."""
    records: list[dict[str, object]] = []
    for day in dates:
        y, lo, hi = pick(at[day]) if day in at else (None, None, None)
        records.append(
            {"row": key, "side": side, "date": pd.Timestamp(day), "y": y, "lo": lo, "hi": hi}
        )
    return records


def _figure(table: _KeyedTable, trend: list[dict[str, object]], total: int) -> Html:
    """The table, and how many days have no value under it."""
    days = {record["date"] for record in trend if record["y"] is None}
    parts = [fragment(table)]
    if days:
        parts.append(h("p", f"{len(days)} of {total} days have no value.", class_="series-note"))
    return h("div", *parts, class_="series")


def _by(rows: Sequence["ResultRow"], *keys: str) -> dict[tuple, list["ResultRow"]]:
    """Rows grouped by their attributes, in the order they first appear."""
    groups: dict[tuple, list] = {}
    for row in rows:
        groups.setdefault(tuple(getattr(row, key) for key in keys), []).append(row)
    return groups


def _tone(words: Words, row: "ResultRow") -> str:
    """Where the interval lies: a day's row is for watching, so no test says it."""
    metric, null = words.metrics.get(row.metric), words.null(row)
    above = row.effect_lower is not None and row.effect_lower > null
    below = row.effect_upper is not None and row.effect_upper < null
    if metric is None or metric.better is None or not (above or below):
        return "found" if above or below else "open"
    return "good" if above == (metric.better == "higher") else "bad"
