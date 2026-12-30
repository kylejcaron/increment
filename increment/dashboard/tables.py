"""The page's tables and styles: the results table, and what the tabs share."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import increment as incr
from increment.dashboard.layout import segment_name
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.text import ESTIMANDS, NO_MARGIN, Words, p_text
from increment.dashboard.views import Views, check_symbols

if TYPE_CHECKING:
    from increment.dashboard.views import SegmentEffects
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
# Light colours: literal in a notebook; the page swaps each for its CSS variable.
LIGHT = {
    "text": "#1b2a43", "muted": "#586b84", "panel": "#ffffff",
    "rule": "#dbe3ef", "column": "#e7edf7", "band": "#f8fafe", "header": "#dbe5f3",
    "header-text": "#244060", "favorable": "#087f52", "unfavorable": "#be3547",
    "guardrail": "#E17C05", "control": "#8170b1", "treatment": "#3776b9", "accent": "#386ba8",
}  # fmt: skip


def title(name: str) -> str:
    """A metric's name for a reader: d7_retention is "D7 retention"."""
    plain = name.replace("_", " ")
    return plain[:1].upper() + plain[1:]


def outcome(words: Words, row: "ResultRow") -> str:
    """What the test found of a row, in a few words."""
    if row.finding == "unavailable":
        return "Unavailable"
    if row.finding == "monitoring":
        return "For watching"
    if row.finding == "reported":
        return "Reported"
    if words.adverse(row):
        return "Unfavorable"
    if row.finding == "no_worse":
        return "Guardrail passed" if row.role == "guardrail" else "Within margin"
    if row.finding == "better":
        return "Improvement detected"
    if row.finding == "worse":
        return "Decline detected"
    if row.finding in ("higher", "lower"):
        return "Difference detected"
    return "Inconclusive"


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


def overview(words: Words, whole: incr.Result | None, split: "SegmentEffects") -> Html:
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
                style=f"color:{LIGHT['muted']}",
            )
            notes.setdefault((one.metric, one.estimand), []).append(text)
    lead: list[tuple[str, Callable[[ResultRow], object]]] = [
        (
            "Segment",
            lambda row: "Whole experiment" if row.segment is None else segment_name(row.segment),
        ),
    ]
    if several:
        lead.append(("Arm", lambda row: row.arm))
    frame = _frame(
        words, rows, page=True, width=420, autoscale="robust", grouped=any(row.role for row in rows),
        lead=lead, notes=notes,
    )  # fmt: skip
    return fragment(frame)


def fragment(table: CoefTable) -> Html:
    """The table as an HTML fragment for the page, without its own style; `style()` holds that."""
    html = _WRAPPER.sub(r'<div class="gt" id="\1"', _GT_STYLE.sub("", table.as_raw_html()), count=1)
    return Html(_swap(html))


def style() -> str:
    """The stylesheet every fragment's table shares, scoped to the `gt` class; the page holds it once.

    The class is doubled: the per-table id this replaces won over the page's `.card` overrides, and one class would tie with them.
    """
    frame = pd.DataFrame({"row": ["0", "1"], "group": ["a", "b"], "name": ["x", "y"]})
    shape = _KeyedTable(
        frame, rows="row", groups="group", columns=[Passthrough("Name", "name")],
        theme=_theme(), collapsible_groups=True,
    )  # fmt: skip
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

    texts: tuple[str, ...] = ()

    def cell(self, ctx: Cell) -> str:
        return self.texts[ctx.index]


@dataclass(frozen=True)
class _Plot(Forest):
    """The forest: a bar's colour says what its row found, and so does its label for a pointer or
    a screen reader. A row without a bar says it in words.
    """

    tones: tuple[str, ...] = ()
    found: tuple[str, ...] = ()
    drawn: tuple[bool, ...] = ()

    def cell(self, ctx: Cell) -> str:
        role, found = self.tones[ctx.index], self.found[ctx.index]
        if not self.drawn[ctx.index]:
            return h("span", found, style=f"color:{getattr(ctx.theme, role)}")
        bar = Html(super().cell(replace(ctx, color_rule=lambda *_: role)))
        return h("div", bar, role="img", aria_label=found, title=found)


class _KeyedTable(CoefTable):
    """The table without its row key, which only keeps each row apart."""

    foot = ""  # a line under the table

    def gt(self) -> GT:
        table = super().gt().cols_hide(columns="row")
        table = table.tab_source_note(self.foot) if self.foot else table
        return table.tab_style(
            style=gt_style.text(align="left"), locations=loc.body(columns=self.columns[0].label)
        )


def _table(words: Words, result: incr.Result, *, page: bool, width: int = 420) -> _KeyedTable:
    grouped = any(metric.role for metric in result.spec.metrics or ())
    rows = [row for role in ORDER for row in result.rows if row.role == role]
    lead: list[tuple[str, Callable[[ResultRow], object]]] = [("Arm", lambda row: row.arm)]
    if result.spec.by:  # a column of segments even when the data has only one
        lead.append(("Segment", lambda row: segment_name(row.segment)))
    elif split := _split(rows):
        lead.append(split)
    return _frame(
        words, rows, page=page, width=width, autoscale="tight", grouped=grouped, lead=lead
    )


def _frame(
    words: Words,
    rows: list["ResultRow"],
    *,
    page: bool,
    width: int,
    autoscale: Literal["tight", "robust"],
    grouped: bool,
    lead: Sequence[tuple[str, Callable[["ResultRow"], object]]],
    notes: Mapping[tuple[str | None, str | None], list[Html]] | None = None,
) -> _KeyedTable:
    """The metric, then the `lead` columns, then the effect and its interval.

    With `notes`, a metric's name and its notes are on its first row only.
    """
    muted = LIGHT["muted"]
    scales = {row.scale for row in rows if row.scale}
    label = "Relative lift" if scales == {"lift"} else "Effect"
    # Lifts share one axis. Without any, each row has an axis of its own, in its metric's units.
    own = "lift" not in scales
    named: set[tuple[str | None, str | None]] = set()
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        fits = own or row.scale == "lift"
        key = (row.metric, row.estimand)
        hides = notes is not None and key in named
        named.add(key)
        metric = (
            ""
            if hides
            else joined([_metric(words, row, muted, page=page), *(notes or {}).get(key, ())])
        )
        record: dict[str, Any] = {
            "row": str(index),
            "group": GROUP[row.role] if grouped else None,
            "metric": metric,
            "bar": row.effect if fits else None,
            "low": row.effect_lower if fits else None,
            "high": row.effect_upper if fits else None,
            "null": words.null(row) if row.role == "guardrail" else None,
            "found": outcome(words, row),
            "text": _effect(words, row, muted),
            "tone": ROLE.get(words.tone(row), "neutral"),
        }
        for number, (_, value) in enumerate(lead):
            record[f"lead{number}"] = h("span", value(row))
        records.append(record)
    frame = pd.DataFrame(records)
    columns: list[Any] = [Passthrough("Metric", "metric")]
    columns += [Passthrough(name, f"lead{number}") for number, (name, _) in enumerate(lead)]
    texts = tuple(str(text) for text in frame["text"])
    columns.append(_EffectText(label, "bar", ("low", "high"), texts=texts))
    columns.append(_forest(label, frame, words, own=own, width=width, autoscale=autoscale))
    return _KeyedTable(
        frame,
        rows="row",
        groups="group" if grouped else None,
        columns=columns,
        theme=_theme(),
        collapsible_groups=page,
    )


def _split(rows: list["ResultRow"]) -> tuple[str, Any] | None:
    """The column that tells apart several segments, or several days, if there are any."""
    if len({row.segment for row in rows}) > 1:
        return "Segment", lambda row: row.segment
    if len({row.date for row in rows}) > 1:
        return "Date", lambda row: row.date
    return None


def _forest(
    label: str,
    frame: Any,
    words: Words,
    *,
    own: bool,
    width: int,
    autoscale: Literal["tight", "robust"],
) -> _Plot:
    guard = Rule(at="null", axis="x", color=LIGHT["guardrail"], width=1.5, dash="dashed")
    return _Plot(
        label="Effect interval",
        of=label,
        ref=0.0,
        scale="row" if own else "table",
        symmetric=True,
        width=width,
        height=42,
        autoscale=autoscale,
        show_axis=not own,
        axis_fmt=lambda value: words.effect_format(None, "lift").text(value, signed=True),
        annotations=(guard,),
        tones=tuple(frame["tone"]),
        found=tuple(frame["found"]),
        drawn=tuple(frame["bar"].notna()),
    )


def _metric(words: Words, row: "ResultRow", muted: str, *, page: bool) -> Html:
    if row.metric is None:  # how many took it up, which is of no metric
        return h("span", "Uptake")
    name = row.metric
    if page:
        button = h("button", title(name), type="button", class_="metric", data_metric=name)
    else:
        button = h("span", title(name))
    # In a notebook the name as written is of use only where the title does not show it.
    code = h("small", name, class_="code", style=f"color:{muted};display:block")
    code = code if page or "_" in name else None
    # Two estimands of one metric are told apart by the line under its name.
    line = f"color:{muted};display:block"
    estimand = h("small", ESTIMANDS[row.estimand], style=line) if row.estimand else None
    # A margin is about the effect of assignment; uptake and late have none to state.
    if row.role != "guardrail" or row.estimand in NO_MARGIN:
        return joined([button, code, estimand])
    label = h("b", "Guardrail", style=f"color:{LIGHT['guardrail']}")
    guard = h("small", label, f": {_guard(words, name)}", class_="guardrail")
    return joined([button, code, estimand, h("div", guard, style=f"color:{muted}")])


def _guard(words: Words, name: str) -> str:
    """The most a guardrail may lose, in words."""
    metric = words.metrics[name]
    lift = metric.margin_lift is not None
    size = metric.margin_lift if lift else metric.margin_diff
    scale = "lift" if lift else "diff"
    way = "decrease" if metric.better == "higher" else "increase"
    relative = " relative" if lift else ""
    margin = re.sub(r"\.0+(?=\D|$)", "", words.effect_format(name, scale).text(size))
    article = "an" if re.match(r"8|1[18](\D|$)", margin) else "a"
    return f"no more than {article} {margin}{relative} {way}"


def brackets(words: Words, row: "ResultRow") -> str:
    """The interval in brackets, open where it has no end: [+0.8%, +33.6%]."""
    if row.effect_lower is None and row.effect_upper is None:
        return "–"
    form = words.effect_format(row.metric, row.scale or "")
    low = "(−∞" if row.effect_lower is None else "[" + form.text(row.effect_lower, signed=True)
    high = "∞)" if row.effect_upper is None else form.text(row.effect_upper, signed=True) + "]"
    return f"{low}, {high}"


def _effect(words: Words, row: "ResultRow", muted: str) -> Html:
    """The effect over its interval, or why there is none."""
    head = h("strong", words.effect(row), style="font-size:14px;font-weight:600")
    if row.effect is None and row.reason:
        beneath = h("div", words.reason(row), style=f"color:{muted};font-size:0.85em")
    else:
        beneath = h("div", brackets(words, row), class_="interval")
    return joined([h("div", head), beneath])
