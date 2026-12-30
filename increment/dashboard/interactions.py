"""The Interactions view: whether another experiment changes an experiment's effect."""

from typing import Any

import pandas as pd
from coeftable import Passthrough

from increment.dashboard.layout import note, pick
from increment.dashboard.markup import Html, folded, h, joined, table
from increment.dashboard.tables import _EffectText, _KeyedTable, _Plot, _theme, fragment, title
from increment.dashboard.text import PERCENT, PLAIN, Format, confidence, count

INTERACTION = "interaction"  # the comparison of an experiment with another one's arms
PP = Format(100.0, decimals=1)  # percentage points, the unit in the heading
PP_WORDS = Format(100.0, after="\u00a0pp", decimals=1)
SIDES = ("higher", "lower")  # an interaction has a side, never a good or bad one
TONES = {"better": "favorable", "no_worse": "favorable", "worse": "unfavorable"}


def detected(overlap: Any) -> bool:
    """Whether any pair of experiments has an interaction with a side."""
    return any(r.comparison == INTERACTION and r.finding in SIDES for r in overlap.rows)


def opening(overlap: Any) -> dict[str, str]:
    """The state the view opens in: its first metric, and its first detected pair."""
    opened = _first_detected(overlap, _metrics(overlap))
    return {"ixmetric": "0"} | ({"pair": opened} if opened else {})


def tab(overlap: Any) -> Html:
    """Each metric's pairs with the change in its effect; one pair open beneath its table."""
    metrics = _metrics(overlap)
    names = {n for r in overlap.rows for n in (r.experiment, r.other)}
    focal = len({r.experiment for r in overlap.rows}) == 1
    conversions = {g.metric for g in overlap.groups if g.successes is not None}
    by_key = {(r.metric, r.experiment, r.other, r.comparison): r for r in overlap.rows}
    opened = _first_detected(overlap, metrics)
    several = len(metrics) > 1
    cards = [
        _metric(overlap, by_key, i, m, focal, opened, several, m in conversions)
        for i, m in enumerate(metrics)
    ]
    cards = cards or [h("p", "No other experiment was compared.", class_="ix-muted")]
    others = max(len(names) - 1, 0)
    head = h(
        "div",
        h("h3", "Did another experiment change this effect?"),
        h("span", f"{others} other experiment{'s' * (others != 1)}", class_="ix-muted"),
        class_="ix-head",
    )
    buttons = [pick(title(m), "ixmetric", i, on=i == 0) for i, m in enumerate(metrics)]
    control = h("div", *buttons, class_="segmented") if several else None
    return h("section", head, control, *cards, _method(overlap), class_="ix")


def _metrics(overlap: Any) -> list[str]:
    return list(dict.fromkeys(r.metric for r in overlap.rows if r.comparison == INTERACTION))


def _rows(overlap: Any, metric: str) -> list[Any]:
    return [r for r in overlap.rows if r.metric == metric and r.comparison == INTERACTION]


def _first_detected(overlap: Any, metrics: list[str]) -> str | None:
    for i, m in enumerate(metrics):
        for given, row in enumerate(_rows(overlap, m)):
            if row.finding in SIDES:
                return f"{i}-{given}"
    return None


def _metric(overlap, by_key, index, metric, focal, opened, several, conversion) -> Html:
    rows = _rows(overlap, metric)
    lift = all(row.lift is not None for row in rows)
    form = PP if lift or conversion else PLAIN
    head = (
        "Change in lift (pp)"
        if lift
        else "Change in effect (pp)"
        if conversion
        else "Change in effect"
    )
    records = []
    for given, row in sorted(enumerate(rows), key=lambda item: item[1].finding not in SIDES):
        pair = f"{index}-{given}"
        name = row.other if focal else f"{row.experiment} × {row.other}"
        tone = "neutral" if row.finding in SIDES else "inconclusive"
        cell = pick(name, "pair", pair, on=pair == opened)
        records.append(_record(pair, cell, row, form, tone, _card_said, lift=lift))
    first = "Other experiment" if focal else "Experiments"
    body = _grid(pd.DataFrame(records), Passthrough(first, "Metric"), head, form)
    details = [
        _detail(overlap, by_key, row, f"{index}-{given}", conversion=conversion)
        for given, row in enumerate(rows)
    ]
    card = h("div", body, class_="card")
    return h("div", card, *details, data_when=f"ixmetric:{index}" if several else None)


def _grid(frame: pd.DataFrame, first: Passthrough, head: str, form: Format) -> Html:
    columns = [first, *_estimate(frame, head, form)]
    return fragment(_KeyedTable(frame, rows="row", columns=columns, theme=_theme()))


def _record(key, name, data, form, tone, said, *, lift: bool) -> dict:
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


def _detail(overlap: Any, by_key: dict, row: Any, pair: str, *, conversion: bool) -> Html:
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
        _record(str(n), name, data, fmt, tone, _finding, lift=lift)
        for n, (name, data, fmt, tone) in enumerate(spots)
    ]
    form = PP if lift or conversion else PLAIN
    table_html = _grid(pd.DataFrame(records), Passthrough("Comparison", "Metric"), "Effect", form)
    return h(
        "div",
        h("h3", o),
        table_html,
        _groups(overlap, row, conversion=conversion),
        class_="ix-detail",
        data_when=f"pair:{pair}",
    )


def _groups(overlap: Any, row: Any, *, conversion: bool) -> Html | None:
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


def _card_said(row: Any) -> str:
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


def _method(overlap: Any) -> Html:
    levels = [r.confidence for r in overlap.rows if r.confidence is not None]
    tests = sum(r.p_adjusted is not None for r in overlap.rows)
    lines = []
    if levels:
        lines.append(
            h(
                "p",
                f"Intervals at {confidence(max(levels))} confidence; {tests} tests share the error rate.",
            )
        )
    left = (
        f"{count(overlap.left_out)} units are in too few of the experiments and are left out."
        if overlap.left_out
        else "No unit is left out."
    )
    return folded("Method", *lines, h("p", left), *(h("p", note(n)) for n in overlap.notes))
