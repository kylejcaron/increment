"""The Interactions view: whether another experiment changes an experiment's effect."""

from typing import Any

import pandas as pd
from coeftable import Passthrough

from increment.dashboard import interaction_pairs as pairs
from increment.dashboard.layout import note, pick
from increment.dashboard.markup import Html, folded, h
from increment.dashboard.tables import title
from increment.dashboard.text import PLAIN, confidence, count

INTERACTION = "interaction"  # the comparison of an experiment with another one's arms


def detected(overlap: Any) -> bool:
    """Whether any pair of experiments has an interaction with a side."""
    return any(r.comparison == INTERACTION and r.finding in pairs.SIDES for r in overlap.rows)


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
            if row.finding in pairs.SIDES:
                return f"{i}-{given}"
    return None


def _metric(overlap, by_key, index, metric, focal, opened, several, conversion) -> Html:
    rows = _rows(overlap, metric)
    lift = all(row.lift is not None for row in rows)
    form = pairs.PP if lift or conversion else PLAIN
    head = (
        "Change in lift (pp)"
        if lift
        else "Change in effect (pp)"
        if conversion
        else "Change in effect"
    )
    records = []
    for given, row in sorted(enumerate(rows), key=lambda item: item[1].finding not in pairs.SIDES):
        pair = f"{index}-{given}"
        name = row.other if focal else f"{row.experiment} × {row.other}"
        tone = "neutral" if row.finding in pairs.SIDES else "inconclusive"
        cell = pick(name, "pair", pair, on=pair == opened)
        records.append(pairs.record(pair, cell, row, form, tone, pairs.card_said, lift=lift))
    first = "Other experiment" if focal else "Experiments"
    grid = pairs.grid(pd.DataFrame(records), Passthrough(first, "Metric"), head, form)
    details = [
        pairs.detail(overlap, by_key, row, f"{index}-{given}", conversion=conversion)
        for given, row in enumerate(rows)
    ]
    card = h("div", grid, class_="card")
    return h("div", card, *details, data_when=f"ixmetric:{index}" if several else None)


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
