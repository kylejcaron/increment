"""One pair of experiments in the Interactions view: its table, its groups and their plot."""

from typing import Any

import pandas as pd
from coeftable import Passthrough

from increment.dashboard.markup import Html, h, joined, table
from increment.dashboard.tables import _EffectText, _html, _KeyedTable, _Plot, _theme
from increment.dashboard.text import PERCENT, PLAIN, Format, count

PP = Format(100.0, decimals=1)  # percentage points, the unit in the heading
PP_WORDS = Format(100.0, after="\u00a0pp", decimals=1)
SIDES = ("higher", "lower")  # an interaction has a side, never a good or bad one
TONES = {"better": "favorable", "no_worse": "favorable", "worse": "unfavorable"}


def grid(frame: pd.DataFrame, first: Passthrough, head: str, form: Format) -> Html:
    columns = [first, *_estimate(frame, head, form)]
    return _html(_KeyedTable(frame, rows="row", columns=columns, theme=_theme()))


def record(key, name, data, form, tone, said, *, lift: bool) -> dict:
    est, low, high = (
        (data.lift, data.lift_lower, data.lift_upper)
        if lift
        else (data.effect, data.effect_lower, data.effect_upper)
    )
    span = (
        "–"
        if low is None and high is None
        else f"[{form.text(low, signed=True)}, {form.text(high, signed=True)}]"
    )
    text = joined(
        [h("div", h("strong", form.text(est, signed=True))), h("div", span, class_="interval")]
    )
    return {
        "row": key,
        "Metric": name,
        "bar": est,
        "low": low,
        "high": high,
        "text": text,
        "tone": tone,
        "found": "Unavailable" if est is None else said(data),
        "drawn": est is not None,
    }


def detail(overlap: Any, by_key: dict, row: Any, pair: str, *, conversion: bool) -> Html:
    off = by_key[(row.metric, row.experiment, row.other, "other off")]
    on = by_key[(row.metric, row.experiment, row.other, "other on")]
    lift = all(one.lift is not None for one in (off, on, row))
    effect = PERCENT if lift else PP_WORDS if conversion else PLAIN
    change = PP_WORDS if lift or conversion else PLAIN
    e, o = row.experiment, row.other
    spots = [
        (joined([e, " with ", o, " off"]), off, effect, _tone(off)),
        (joined([e, " with ", o, " on"]), on, effect, _tone(on)),
        ("Change", row, change, "neutral"),
    ]
    records = [
        record(str(n), name, data, fmt, tone, _finding, lift=lift)
        for n, (name, data, fmt, tone) in enumerate(spots)
    ]
    form = PP if lift or conversion else PLAIN
    table_html = grid(pd.DataFrame(records), Passthrough("Comparison", "Metric"), "Effect", form)
    return h(
        "div",
        h("h3", o),
        table_html,
        groups(overlap, row, conversion=conversion),
        class_="ix-detail",
        data_when=f"pair:{pair}",
    )


def groups(overlap: Any, row: Any, *, conversion: bool) -> Html | None:
    e, o = row.experiment, row.other
    labels = {
        f"{e} off, {o} off": "both off",
        f"{e} on, {o} off": f"{e} on",
        f"{e} off, {o} on": f"{o} on",
        f"{e} on, {o} on": "both on",
    }
    found = sorted(
        (g for g in overlap.groups if g.metric == row.metric and g.group in labels),
        key=lambda g: list(labels).index(g.group),
    )
    if not found:
        return None
    rate = PERCENT if conversion else PLAIN
    heads = ["Group", "Units", "With a value", "Rate" if conversion else "Average"]
    heads += ["Successes"] if conversion else []
    body = [
        [labels[g.group], count(g.units), count(g.n), rate.text(g.mean)]
        + ([count(g.successes)] if conversion else [])
        for g in found
    ]
    return h(
        "div",
        h("p", "Outcomes by group", class_="ix-label"),
        table(heads, body, class_="ix-groups"),
    )


def card_said(row: Any) -> str:
    if row.finding in SIDES:
        return f"{row.finding.capitalize()} with {row.other} on"
    return "None detected"


def _estimate(frame: pd.DataFrame, head: str, form: Format) -> tuple[_EffectText, _Plot]:
    plot = _Plot(
        label="Interval plot",
        of=head,
        ref=0.0,
        scale="table",
        symmetric=True,
        width=420,
        height=42,
        autoscale="tight",
        show_axis=True,
        axis_fmt=lambda value: form.text(value, signed=True),
        tones=tuple(frame["tone"]),
        found=tuple(frame["found"]),
        drawn=tuple(frame["drawn"]),
    )
    texts = tuple(str(text) for text in frame["text"])
    return _EffectText(head, "bar", ("low", "high"), texts=texts), plot


def _finding(row: Any) -> str:
    return row.finding.replace("_", " ").capitalize()


def _tone(row: Any) -> str:
    return TONES.get(row.finding, "neutral" if row.finding in SIDES else "inconclusive")
