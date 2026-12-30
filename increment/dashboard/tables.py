"""The Readout's table: each metric's effect, its interval, and what the test found."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import increment as incr
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.text import Words

if TYPE_CHECKING:
    from increment.result import ResultRow

try:
    import pandas as pd
    from coeftable import CoefTable, Estimate, Forest, Passthrough, Rule, Theme
    from coeftable.spec import Cell
    from great_tables import GT, loc, style
except ModuleNotFoundError as absent:
    if absent.name not in ("coeftable", "pandas"):
        raise
    route = 'pip install "increment[dashboard]"'
    message = f"incr.dashboard needs {absent.name!r}, which is not installed: {route}"
    raise ModuleNotFoundError(message, name=absent.name) from None

__all__ = ["brackets", "outcome", "results", "table", "title"]

ORDER = ("primary", "secondary", "guardrail", None)
GROUP = {"primary": "PRIMARY", "secondary": "SECONDARIES", "guardrail": "GUARDRAILS", None: "OTHER"}
ROLE = {"good": "favorable", "bad": "unfavorable", "found": "neutral", "open": "inconclusive"}
# Light colours: literal in a notebook; the page swaps each for its CSS variable.
LIGHT = {
    "text": "#1b2a43", "muted": "#586b84", "panel": "#ffffff",
    "rule": "#dbe3ef", "column": "#e7edf7", "band": "#f8fafe", "header": "#dbe5f3",
    "header-text": "#244060", "favorable": "#087f52", "unfavorable": "#be3547",
    "guardrail": "#E17C05", "accent": "#386ba8",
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
    """The Readout's table, light and literal, for a notebook."""
    words = Words({m.name: m for m in result.spec.metrics or ()}, dict(symbols or {}))
    return _table(words, result, page=False)


def results(words: Words, result: incr.Result) -> Html:
    """The same table as an HTML fragment for the page, its groups folding."""
    html = _table(words, result, page=True).as_raw_html()
    return Html(_HEX.sub(lambda m: f"var(--{_VARIABLE[m.group(0).lower()]}, {m.group(0)})", html))


# great_tables rejects var() as a colour, so the page's variables go in after it renders.
_VARIABLE = {value.lower(): name for name, value in LIGHT.items()}
_HEX = re.compile("|".join(map(re.escape, _VARIABLE)), re.IGNORECASE)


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
    """The forest, each bar coloured by what its row found rather than by its position."""

    tones: tuple[str, ...] = ()

    def cell(self, ctx: Cell) -> str:
        role = self.tones[ctx.index]
        return super().cell(replace(ctx, color_rule=lambda *_: role))


class _KeyedTable(CoefTable):
    """The table without its row key, which only keeps each row apart."""

    def gt(self) -> GT:
        table = super().gt().cols_hide(columns="row")
        return table.tab_style(style=style.text(align="left"), locations=loc.body(columns="Metric"))


def _table(words: Words, result: incr.Result, *, page: bool) -> CoefTable:
    muted = LIGHT["muted"]
    grouped = any(metric.role for metric in result.spec.metrics or ())
    rows = [row for role in ORDER for row in result.rows if row.role == role]
    scales = {row.scale for row in rows if row.scale}
    label = "Relative lift" if scales == {"lift"} else "Effect"
    split = _split(rows)
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        lift = row.scale == "lift"
        records.append(
            {
                "row": str(index),
                "group": GROUP[row.role] if grouped else None,
                "metric": _metric(words, row, muted, page=page),
                "arm": h("span", row.arm),
                "split": h("span", split[1](row)) if split else None,
                "bar": row.effect if lift else None,
                "low": row.effect_lower if lift else None,
                "high": row.effect_upper if lift else None,
                "null": words.null(row) if row.role == "guardrail" else None,
                "result": _result(words, row, muted),
                "text": _effect(words, row),
                "tone": ROLE.get(words.tone(row), "neutral"),
            }
        )
    frame = pd.DataFrame(records)
    columns: list[Any] = [Passthrough("Metric", "metric"), Passthrough("Arm", "arm")]
    if split:
        columns.append(Passthrough(split[0], "split"))
    texts = tuple(str(text) for text in frame["text"])
    columns.append(_EffectText(label, "bar", ("low", "high"), texts=texts))
    if frame["bar"].notna().any():
        columns.append(_forest(label, frame, words))
    columns.append(Passthrough("Result", "result"))
    groups = "group" if grouped else None
    return _KeyedTable(
        frame,
        rows="row",
        groups=groups,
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


def _forest(label: str, frame: Any, words: Words) -> _Plot:
    guard = Rule(at="null", axis="x", color=LIGHT["guardrail"], width=1.5, dash="dashed")
    return _Plot(
        label="Effect interval",
        of=label,
        ref=0.0,
        scale="table",
        symmetric=True,
        width=300,
        height=42,
        axis_fmt=lambda value: words.effect_format(None, "lift").text(value, signed=True),
        annotations=(guard,),
        tones=tuple(frame["tone"]),
    )


def _metric(words: Words, row: "ResultRow", muted: str, *, page: bool) -> Html:
    name = row.metric or "uptake"
    if page:
        button = h("button", title(name), type="button", class_="metric", data_metric=row.metric)
    else:
        button = h("span", title(name))
    code = h("small", name, class_="code", style=f"color:{muted}")
    if row.role != "guardrail":
        return joined([button, code])
    label = h("b", "Guardrail", style=f"color:{LIGHT['guardrail']}")
    guard = h("small", label, f": {_guard(words, name)}", class_="guardrail")
    return joined([button, code, h("div", guard, style=f"color:{muted}")])


def _guard(words: Words, name: str) -> str:
    """The most a guardrail may lose, in words."""
    metric = words.metrics[name]
    lift = metric.margin_lift is not None
    size = metric.margin_lift if lift else metric.margin_diff
    scale = "lift" if lift else "diff"
    way = "decrease" if metric.better == "higher" else "increase"
    relative = " relative" if lift else ""
    margin = re.sub(r"\.0+(?=\D|$)", "", words.effect_format(name, scale).text(size))
    return f"no more than a {margin}{relative} {way}"


def brackets(words: Words, row: "ResultRow") -> str:
    """The interval in brackets, open where it has no end: [+0.8%, +33.6%]."""
    if row.effect_lower is None and row.effect_upper is None:
        return "–"
    form = words.effect_format(row.metric, row.scale or "")
    low = "(−∞" if row.effect_lower is None else "[" + form.text(row.effect_lower, signed=True)
    high = "∞)" if row.effect_upper is None else form.text(row.effect_upper, signed=True) + "]"
    return f"{low}, {high}"


def _effect(words: Words, row: "ResultRow") -> Html:
    head = h("strong", words.effect(row), style="font-size:14px;font-weight:600")
    return joined([h("div", head), h("div", brackets(words, row), class_="interval")])


def _result(words: Words, row: "ResultRow", muted: str) -> Html:
    reason = words.reason(row) if row.effect is None else None
    line = h("div", reason, style=f"color:{muted};font-size:0.85em") if reason else None
    return joined([h("span", outcome(words, row)), line])
