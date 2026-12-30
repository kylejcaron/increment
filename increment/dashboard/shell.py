"""The page: its header, its tabs and the document that holds them."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import increment as incr
from increment.dashboard import explore, health, hero, panel, readout, report, tables, views
from increment.dashboard.layout import Page
from increment.dashboard.markup import Html, h
from increment.dashboard.text import Words

STYLE = Path(__file__).with_name("page.css")
SCRIPT = Path(__file__).with_name("page.js")
TABS = {"readout": "Readout", "explore": "Explore", "health": "Health", "report": "Report"}
TREND = ("cumulative", "daily", "completed")
WHEN = re.compile(r'<(\w+)([^>]*\sdata-when="([^"]*)"[^>]*)>')


def draw(
    data: object,
    spec: incr.Spec | None = None,
    *,
    by: str | Sequence[str] = (),
    title: str = "Experiment",
    description: str = "",
    symbols: Mapping[str, str] | None = None,
    about: Mapping[str, str] | None = None,
    css: str = "",
    trend: Sequence[str] = TREND,
    parts: str | Sequence[str] | None = None,
    interactions: object = None,
) -> str:
    """The page of an experiment as one HTML document, from data to analyse or from results."""
    trend = (trend,) if isinstance(trend, str) else trend
    named = _parts(parts, by, trend)
    if interactions is not None and not isinstance(interactions, incr.overlap.Overlap):
        raise incr.InvalidArgument(
            "invalid_option",
            field="interactions",
            value=type(interactions).__name__,
            allowed="incr.overlap.scan",
            route="interactions=incr.overlap.scan(...)",
        )
    found = _views(data, spec, by, trend if "explore" in named else ())
    words = Words(found.metrics, views.check_symbols(symbols, found))
    head = [
        h("meta", charset="utf-8"),
        h("meta", name="viewport", content="width=device-width, initial-scale=1"),
        h("title", title),
        h("style", Html(tables.style())),
        h("style", Html(STYLE.read_text(encoding="utf-8") + css.replace("</", "<\\/"))),
    ]
    about = about or {}
    page = Page(found, words, about, named)
    draws = {
        "readout": lambda: readout.tab(page),
        "explore": lambda: explore.tab(page, interactions),
        "health": lambda: health.tab(page),
        "report": lambda: report.tab(page, title),
    }
    panes = {name: inside for name in named if (inside := draws[name]()) is not None}
    if not panes:
        views.refuse_empty(found)
    chosen = {"tab": next(iter(panes))} | explore.opening(page, interactions)
    shell = h(
        "div",
        _masthead(),
        hero.hero(page, title, description, interactions),
        _tabs(panes) if len(panes) > 1 else None,
        h("main", *(_view(*pane) for pane in panes.items()), data_state=_state(chosen)),
        class_="shell",
    )
    body = [
        Html(_settled(shell, chosen)),
        panel.drawer(page.first, found.metrics, words),
        h("script", Html(SCRIPT.read_text(encoding="utf-8"))),
    ]
    return "<!doctype html>\n" + h("html", h("head", *head), h("body", *body), lang="en") + "\n"


def _views(
    data: object, spec: incr.Spec | None, by: str | Sequence[str], trend: Sequence[str]
) -> views.Views:
    if isinstance(data, incr.Result):
        data = [data]
    if (
        isinstance(data, (list, tuple))
        and data
        and all(isinstance(one, incr.Result) for one in data)
    ):
        asked = {"spec": spec and "<Spec>", "by": by, "trend": trend if trend != TREND else None}
        for name, value in asked.items():
            if value:
                about = {
                    "value": str(value),
                    "route": f"without {name}=",
                    "reason": "a result carries its own spec",
                }
                raise incr.InvalidArgument("conflicting_option", field=name, **about)
        return views.of_results(data)
    return views.of_data(data, spec, (by,) if isinstance(by, str) else by, trend)


def _parts(
    parts: str | Sequence[str] | None, by: str | Sequence[str], trend: Sequence[str]
) -> list[str]:
    """The tabs to show, in reading order."""
    if parts is None:
        return list(TABS)
    named = [parts] if isinstance(parts, str) else list(parts)
    for one in named or [None]:
        if one not in TABS:
            raise incr.InvalidArgument(
                "invalid_option",
                field="parts",
                value=str(one),
                allowed=tuple(TABS),
                route="parts=['readout']",
            )
    for field, asked in (("by", by), ("trend", trend != TREND)):
        if asked and "explore" not in named:
            route, reason = f"'explore' in parts=, or without {field}=", "parts= leaves out explore"
            raise incr.InvalidArgument(
                "conflicting_option",
                field="parts",
                value=str(named),
                route=route,
                reason=reason,
            )
    return [name for name in TABS if name in named]


def _view(key: str, inside: Html) -> Html:
    return h(
        "div",
        inside,
        role="tabpanel",
        id=f"view-{key}",
        aria_labelledby=f"tab-{key}",
        data_when=f"tab:{key}",
    )


def _state(chosen: Mapping[str, str]) -> str:
    return " ".join(f"{key}:{value}" for key, value in chosen.items())


def _settled(markup: str, state: Mapping[str, str]) -> str:
    """Hides the blocks that the state does not show, so that the page reads without the script."""

    def shut(tag: re.Match[str]) -> str:
        pairs = (pair.split(":", 1) for pair in tag.group(3).split())
        shown = all(state.get(key) == value for key, value in pairs)
        return tag.group(0) if shown else f"<{tag.group(1)}{tag.group(2)} hidden>"

    return WHEN.sub(shut, markup)


def _masthead() -> Html:
    return h(
        "header",
        h("span", "increment", class_="brand"),
        h(
            "button",
            h("span", "☾", class_="theme-toggle-mark", aria_hidden="true"),
            h("span", "Dark mode", class_="theme-toggle-label"),
            type="button",
            id="theme",
        ),
        class_="masthead",
    )


def _tabs(panes: Mapping[str, Html]) -> Html:
    first = next(iter(panes))
    named = (
        h(
            "button",
            TABS[key],
            type="button",
            role="tab",
            id=f"tab-{key}",
            aria_controls=f"view-{key}",
            aria_selected=str(key == first).lower(),
            data_set=f"tab:{key}",
        )
        for key in panes
    )
    tabs = h("div", *named, role="tablist", class_="tabs")
    return h("nav", tabs, class_="navigation", aria_label="Views")
