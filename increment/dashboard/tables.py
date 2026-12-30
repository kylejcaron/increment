"""The page's tables and styles: the results table, and what the tabs share."""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import increment as incr
from increment.dashboard.layout import segment_name
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.text import (
    ESTIMANDS,
    NO_MARGIN,
    PERCENT,
    PLAIN,
    Format,
    Words,
    p_text,
    sentence,
)
from increment.dashboard.views import SegmentEffects, Views, check_symbols
from increment.result import ResultRow

try:
    import pandas as pd
    from coeftable import CoefTable, Estimate, Forest, Passthrough, Rule, Theme
    from coeftable.spec import Cell
    from great_tables import GT, loc
    from great_tables import style as gt_style
except ModuleNotFoundError as absent:
    if absent.name not in ("coeftable", "pandas"):
        raise
    route = 'pip install "increment[dashboard]"'
    message = f"incr.dashboard needs {absent.name!r}, which is not installed: {route}"
    raise ModuleNotFoundError(message, name=absent.name) from None

__all__ = ["brackets", "outcome", "overview", "results", "table", "title"]

ORDER = ("primary", "secondary", "guardrail", None)
GROUP = {"primary": "PRIMARY", "secondary": "SECONDARIES", "guardrail": "GUARDRAILS", None: "OTHER"}
ROLE = {"good": "favorable", "bad": "unfavorable", "found": "neutral", "open": "inconclusive"}
UNTESTED = {"unavailable": "Unavailable", "monitoring": "For watching", "reported": "Reported"}
FOUND = {
    "better": "Improvement detected", "worse": "Decline detected", "no_worse": "Within margin",
    "higher": "Difference detected", "lower": "Difference detected",
}  # fmt: skip
# Light colours: literal in a notebook; the page swaps each for its CSS variable.
LIGHT = {
    "text": "#1b2a43", "muted": "#586b84", "panel": "#ffffff",
    "rule": "#dbe3ef", "column": "#e7edf7", "band": "#f8fafe", "header": "#dbe5f3",
    "header-text": "#244060", "favorable": "#087f52", "unfavorable": "#be3547",
    "guardrail": "#E17C05", "control": "#8170b1", "treatment": "#3776b9", "accent": "#386ba8",
}  # fmt: skip
MUTED = f"color:{LIGHT['muted']}"

type Lead = dict[str, Callable[[ResultRow], object]]  # a heading, and what a row says under it


def title(name: str) -> str:
    """A metric's name for a reader: d7_retention is "D7 retention"."""
    return sentence(name.replace("_", " "))


def outcome(words: Words, row: ResultRow) -> str:
    """What the test found of a row, in a few words."""
    if row.finding in UNTESTED:
        return UNTESTED[row.finding]
    if words.adverse(row):
        return "Unfavorable"
    if row.finding == "no_worse" and row.role == "guardrail":
        return "Guardrail passed"
    return FOUND.get(row.finding, "Inconclusive")


def table(result: incr.Result, *, symbols: Mapping[str, str] | None = None) -> CoefTable:
    """The Readout's table, light and literal, for a notebook; a trend's table is its trajectories."""
    found = Views(whole=result)
    words = Words(found.metrics, check_symbols(symbols, found))
    drawn = None
    if result.spec.trend:
        from increment.dashboard import series  # series imports this module, so not at the top

        drawn = series.table(words, result.rows)
    drawn = drawn or _table(words, result, page=False)
    if many := len(result.notes):
        drawn.foot = f"{many} caution{'s' * (many > 1)}: see result.notes"
    return drawn


def results(words: Words, result: incr.Result, *, width: int = 420) -> Html:
    """The same table as an HTML fragment for the page, its groups folding."""
    return fragment(_table(words, result, page=True, width=width))


def overview(words: Words, whole: incr.Result | None, split: SegmentEffects) -> Html:
    """Each metric's effect in the whole experiment, then in each segment of one column.

    A metric's name is on its first row only, and a difference between its segments is said under it.
    """
    rows = [
        row
        for row in (*(whole.rows if whole is not None else ()), *split.result.rows)
        if row.role in ORDER
    ]
    keys = dict.fromkeys((row.metric, row.estimand) for row in rows)
    first = {key: index for index, key in enumerate(keys)}
    rows.sort(key=lambda row: (ORDER.index(row.role), first[row.metric, row.estimand]))
    shown = {(row.metric, row.estimand): row.scale for row in rows}
    several = len({row.arm for row in rows}) > 1
    # What incr.heterogeneity.test says of the segments; None where it refused.
    answer: Any = split.differences
    notes: dict[tuple[str | None, str | None], list[Html]] = {}
    for one in answer.rows if answer is not None else ():
        if one.finding == "differs" and one.scale == shown.get((one.metric, one.estimand)):
            p = f" (p = {p_text(one.p_value)})" if one.p_value is not None else ""
            arm = h("strong", f"{one.arm}: ") if several else None
            text = h(
                "small",
                joined([arm, f"Differs by {split.column}{p}."]),
                style=MUTED,
            )
            notes.setdefault((one.metric, one.estimand), []).append(text)
    lead: Lead = {
        "Segment": lambda row: (
            "Whole experiment" if row.segment is None else segment_name(row.segment)
        )
    }
    if several:
        lead["Arm"] = lambda row: row.arm
    return fragment(_rows(words, rows, lead, notes=notes))


def fragment(table: CoefTable) -> Html:
    """The table as an HTML fragment for the page, without its own style; `style()` holds that."""
    html = _WRAPPER.sub(r'<div class="gt" id="\1"', _GT_STYLE.sub("", table.as_raw_html()), count=1)
    return Html(_swap(html))


def style() -> str:
    """The stylesheet every fragment's table shares, scoped to the `gt` class; the page holds it once.

    The class is doubled: the per-table id this replaces won over the page's `.card` overrides, and one class would tie with them.
    """
    rows = [{"row": "0", "group": "a", "Name": "x"}, {"row": "1", "group": "b", "Name": "y"}]
    shape = grid(rows, ["Name"], groups="group", collapsible_groups=True)
    (block,) = _GT_STYLE.findall(shape.as_raw_html())
    return _swap(re.sub(r"#[a-z0-9]{10}\b", ".gt.gt", block))[len("<style>") : -len("</style>")]


def _swap(text: str) -> str:
    """Each colour as the page's variable for it, with the colour as the fallback."""
    return _HEX.sub(lambda m: f"var(--{_VARIABLE[m.group(0).lower()]}, {m.group(0)})", text)


# great_tables rejects var() as a colour, so the page's variables go in after it renders.
_VARIABLE = {value.lower(): name for name, value in LIGHT.items()}
_HEX = re.compile("|".join(map(re.escape, _VARIABLE)), re.IGNORECASE)
# The great_tables block is the same in every table, so the page holds it once; the wrapper id is kept for folding.
_GT_STYLE = re.compile(r"<style>\n#[a-z0-9]+ table \{.*?</style>", re.S)
_WRAPPER = re.compile(r'<div id="([a-z0-9]+)"')


def _theme() -> Theme:
    return Theme(
        favorable=LIGHT["favorable"], unfavorable=LIGHT["unfavorable"], neutral=LIGHT["accent"], inconclusive=LIGHT["muted"],
        header_bg=LIGHT["header"], header_fg=LIGHT["header-text"], column_label_bg=LIGHT["column"],
        band=LIGHT["band"], surface=LIGHT["panel"], rule=LIGHT["rule"],
        axis=LIGHT["muted"], muted=LIGHT["muted"], text=LIGHT["text"],
        border_style="minimal", table_font_size="14px",
    )  # fmt: skip


@dataclass(frozen=True)
class _EffectText(Estimate):
    """The effect column: each row's words, which the forest's bars are drawn from."""

    rows: Sequence[Mapping[str, Any]] = ()

    def cell(self, ctx: Cell) -> str:
        return self.rows[ctx.index]["text"]


@dataclass(frozen=True)
class _Plot(Forest):
    """The forest: a bar's colour says what its row found, and so does its label for a pointer or
    a screen reader. A row without a bar says it in words.
    """

    rows: Sequence[Mapping[str, Any]] = ()

    def cell(self, ctx: Cell) -> str:
        row = self.rows[ctx.index]
        if row["bar"] is None:
            return h("span", row["found"], style=f"color:{getattr(ctx.theme, row['tone'])}")
        bar = Html(super().cell(replace(ctx, color_rule=lambda *_: row["tone"])))
        return h("div", bar, role="img", aria_label=row["found"], title=row["found"])


class KeyedTable(CoefTable):
    """The table without its row key, which only keeps each row apart."""

    foot = ""  # a line under the table

    def gt(self) -> GT:
        table = super().gt().cols_hide(columns="row")
        table = table.tab_source_note(self.foot) if self.foot else table
        return table.tab_style(
            style=gt_style.text(align="left"), locations=loc.body(columns=self.columns[0].label)
        )


def grid(
    rows: Sequence[Mapping[str, Any]], lead: Iterable[str], *columns: Any, **options: Any
) -> KeyedTable:
    """The rows as a table: each `lead` heading over the markup a row holds by that name, then the columns."""
    named = [Passthrough(name, name) for name in lead]
    frame = pd.DataFrame(rows)
    return KeyedTable(frame, rows="row", columns=[*named, *columns], theme=_theme(), **options)


def estimates(
    rows: Sequence[Mapping[str, Any]], lead: Iterable[str], label: str, axis: Format | None,
    *, width: int = 420, autoscale: Any = "tight", **options: Any,
) -> KeyedTable:  # fmt: skip
    """A table of effects: a row's "text", then a bar from "low" to "high" with its point at "bar".

    A bar's colour is its row's "tone", "found" says it in words, and "null" is a guardrail's margin.
    The rows share an axis whose numbers `axis` writes; without it each has one of its own.
    """
    form = axis or PLAIN
    guard = Rule(at="null", axis="x", color=LIGHT["guardrail"], width=1.5, dash="dashed")
    text = _EffectText(label, "bar", ("low", "high"), rows=rows)
    plot = _Plot(
        label="Effect interval", of=label, ref=0.0, scale="table" if axis else "row",
        symmetric=True, width=width, height=42, autoscale=autoscale, show_axis=axis is not None,
        axis_fmt=lambda value: form.text(value, signed=True), annotations=(guard,), rows=rows,
    )  # fmt: skip
    return grid(rows, lead, text, plot, **options)


def _table(words: Words, result: incr.Result, *, page: bool, width: int = 420) -> KeyedTable:
    rows = [row for role in ORDER for row in result.rows if row.role == role]
    lead: Lead = {"Arm": lambda row: row.arm}
    if result.spec.by:
        lead["Segment"] = lambda row: segment_name(row.segment)
    if result.spec.trend:
        lead["Date"] = lambda row: row.date
    return _rows(words, rows, lead, page=page, width=width)


def _rows(
    words: Words,
    rows: Sequence[ResultRow],
    lead: Lead,
    *,
    page: bool = True,
    width: int = 420,
    notes: Mapping[tuple[str | None, str | None], list[Html]] | None = None,
) -> KeyedTable:
    """The metric, then the `lead` columns, then the effect and its interval.

    With `notes`, a metric's name and its notes are on its first row only.
    """
    scales = {row.scale for row in rows if row.scale}
    # Lifts share one axis. Without any, each row has an axis of its own, in its metric's units.
    own = "lift" not in scales
    named: set[tuple[str | None, str | None]] = set()
    cells: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        fits = own or row.scale == "lift"
        key = (row.metric, row.estimand)
        again = notes is not None and key in named
        named.add(key)
        about = [] if again else [_metric(words, row, page=page), *(notes or {}).get(key, ())]
        cells.append(
            {
                "row": str(index),
                "group": GROUP[row.role],
                "Metric": joined(about),
                **{name: h("span", value(row)) for name, value in lead.items()},
                "text": _effect(words, row),
                "bar": row.effect if fits else None,
                "low": row.effect_lower if fits else None,
                "high": row.effect_upper if fits else None,
                "null": words.null(row) if row.role == "guardrail" else None,
                "found": outcome(words, row),
                "tone": ROLE[words.tone(row)],
            }
        )
    return estimates(
        cells,
        ["Metric", *lead],
        "Relative lift" if scales == {"lift"} else "Effect",
        None if own else PERCENT,
        width=width,
        autoscale="tight" if notes is None else "robust",
        groups="group" if any(row.role for row in rows) else None,
        collapsible_groups=page,
    )


def _metric(words: Words, row: ResultRow, *, page: bool) -> Html:
    if row.metric is None:  # how many took it up, which is of no metric
        return h("span", "Uptake")
    name = row.metric
    if page:
        button = h("button", title(name), type="button", class_="metric", data_metric=name)
    else:
        button = h("span", title(name))
    # In a notebook the name as written is of use only where the title does not show it.
    code = h("small", name, class_="code", style=f"{MUTED};display:block")
    code = code if page or "_" in name else None
    # Two estimands of one metric are told apart by the line under its name.
    line = f"{MUTED};display:block"
    estimand = h("small", ESTIMANDS[row.estimand], style=line) if row.estimand else None
    # A margin is about the effect of assignment; uptake and late have none to state.
    if row.role != "guardrail" or row.estimand in NO_MARGIN:
        return joined([button, code, estimand])
    label = h("b", "Guardrail", style=f"color:{LIGHT['guardrail']}")
    guard = h("small", label, f": {words.margin(row)}", class_="guardrail")
    return joined([button, code, estimand, h("div", guard, style=MUTED)])


def brackets(words: Words, row: ResultRow) -> str:
    """The interval in brackets, open where it has no end: [+0.8%, +33.6%]."""
    if row.effect_lower is None and row.effect_upper is None:
        return "–"
    form = words.effect_format(row.metric, row.scale or "")
    low = "(−∞" if row.effect_lower is None else "[" + form.text(row.effect_lower, signed=True)
    high = "∞)" if row.effect_upper is None else form.text(row.effect_upper, signed=True) + "]"
    return f"{low}, {high}"


def _effect(words: Words, row: ResultRow) -> Html:
    """The effect over its interval, or why there is none."""
    head = h("strong", words.effect(row), style="font-size:14px;font-weight:600")
    if row.effect is None and row.reason:
        beneath = h("div", words.reason(row), style=f"{MUTED};font-size:0.85em")
    else:
        beneath = h("div", brackets(words, row), class_="interval")
    return joined([h("div", head), beneath])
