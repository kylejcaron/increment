"""The page: its header, its tabs and the document that holds them."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from os import PathLike
from pathlib import Path

import increment as incr
from increment.dashboard import explore, health, hero, panel, readout, report, tables, views
from increment.dashboard import interactions as interaction_view
from increment.dashboard.layout import Page, lacking
from increment.dashboard.markup import Html, folded, h, joined
from increment.dashboard.text import Words
from increment.errors import check_choice, refuse

STYLE = Path(__file__).with_name("page.css")
SCRIPT = Path(__file__).with_name("page.js")
TABS = {"readout": "Readout", "explore": "Explore", "health": "Health", "report": "Report"}
TREND = ("cumulative", "daily", "completed")
WHEN = re.compile(r'<(\w+)([^>]*\sdata-when="([^"]*)"[^>]*)>')


FRAME = "allow-downloads allow-modals allow-scripts"  # what the page may do in a notebook


@dataclass(frozen=True, slots=True, repr=False)
class Shown:
    """The page, which a notebook draws."""

    html: str

    def __repr__(self) -> str:
        return "a page for a notebook; incr.dashboard.html(..., path=) makes a file"

    def _repr_html_(self) -> str:
        """In a frame of its own, so that the notebook's style and the page's do not mix."""
        # In a frame without an address, a link inside the page needs this to stay inside it.
        page = self.html.replace("<head>", '<head><base href="about:srcdoc">', 1)
        style = "width:100%;height:85vh;border:0;resize:vertical"
        return f'<iframe srcdoc="{escape(page)}" sandbox="{FRAME}" style="{style}"></iframe>'


def show(
    data: object,
    spec: incr.Spec | None = None,
    *,
    by: str | Sequence[str] = (),
    trend: str | Sequence[str] = TREND,
    parts: str | Sequence[str] | None = None,
    title: str = "Experiment",
    description: str = "",
    symbols: Mapping[str, str] | None = None,
    about: Mapping[str, str] | None = None,
    css: str = "",
    interactions: object = None,
) -> Shown:
    """The page of one experiment, for a notebook.

    `data` and `spec` are those of `incr.analyze`; the page then also has the effects by each column
    in `by`, those by day for each `trend` when the data has days ("completed" counts a unit once its
    metric's window is over), and the checks of the data. A `by` in the spec is shown too; a `trend`
    in it is the only one shown.
    In place of data it takes a result or a list of them, such as a look or one loaded from a file,
    and shows what they hold.

    `parts` names the tabs to show, all of them if left out: "readout", "explore" (by segment, over
    time and interactions), "health" (of the data) and "report" (to send or print). They keep that
    order; arm sizes that do not fit and checks to look into are named on top whichever you choose.
    `interactions` is `incr.overlap.scan(..., experiment=<this one>)`: which others change its
    effect.

    `symbols` says what a metric's numbers are in: `{"revenue": "$", "latency": "ms", "share": "%"}`.
    `about` is what a reader should know of the experiment, by name. `css` is added after the page's
    own style, whose colours are the variables at its top.
    """
    trend = (trend,) if isinstance(trend, str) else trend
    shown = interactions is not None
    named = _parts(parts, by=by, trend=trend != TREND, interactions=shown)
    if shown:
        first = data[0] if isinstance(data, (list, tuple)) and data else data
        interaction_view.check(interactions, spec or getattr(first, "spec", None))
    found = _views(data, spec, by, trend, explore="explore" in named)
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
    if "readout" not in panes and (lacks := lacking(page)):  # which the Readout says itself
        for name in {"explore", "health"} & panes.keys():
            panes[name] = joined([panes[name], folded("Not on this page", lacks)])
    state = f"tab:{next(iter(panes))} {explore.opening(page, interactions)}"
    shell = h(
        "div",
        _masthead(),
        hero.hero(page, title, description, interactions),
        _tabs(panes) if len(panes) > 1 else None,
        h("main", *(_view(*pane) for pane in panes.items()), data_state=state),
        class_="shell",
    )
    body = [
        Html(_settled(shell, state)),
        panel.drawer(page.first, words),
        h("script", Html(SCRIPT.read_text(encoding="utf-8"))),
    ]
    made = h("html", h("head", *head), h("body", *body), lang="en")
    return Shown(f"<!doctype html>\n{made}\n")


def html(
    data: object,
    spec: incr.Spec | None = None,
    path: str | PathLike | None = None,
    **options: object,
) -> str | None:
    """The page as one HTML file at `path`, or as text without one.

    The options are those of `show`.
    """
    made = show(data, spec, **options).html
    if path is None:
        return made
    Path(path).write_text(made, encoding="utf-8")
    return None


def _views(
    data: object,
    spec: incr.Spec | None,
    by: str | Sequence[str],
    trend: Sequence[str],
    *,
    explore: bool,
) -> views.Views:
    if isinstance(data, incr.Result):
        data = [data]
    held = data if isinstance(data, (list, tuple)) else ()
    if held and all(isinstance(one, incr.Result) for one in held):
        asked = {"spec": spec and "<Spec>", "by": by, "trend": trend if trend != TREND else None}
        for name, value in asked.items():
            if value:
                route, reason = f"without {name}=", "a result carries its own spec"
                refuse(
                    "conflicting_option", field=name, value=str(value), route=route, reason=reason
                )
        return views.of_results(held)
    columns = (by,) if isinstance(by, str) else by
    if trend == TREND and not views.windowed(data, spec):
        trend = TREND[:2]  # without a window every unit is complete, and the days are the same
    return views.of_data(data, spec, columns, trend, explore=explore)


def _parts(parts: str | Sequence[str] | None, **asked: object) -> list[str]:
    """The tabs to show, in reading order. What was `asked` for needs the tab Explore."""
    if parts is None:
        return list(TABS)
    named = [parts] if isinstance(parts, str) else list(parts)
    for one in named or [""]:
        check_choice("parts", one, tuple(TABS))
    for field, given in asked.items():
        if given and "explore" not in named:
            route, reason = f"'explore' in parts=, or without {field}=", "parts= leaves out explore"
            refuse(
                "conflicting_option", field="parts", value=str(named), route=route, reason=reason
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


def _settled(markup: str, state: str) -> str:
    """Hides the blocks that the state does not show, so that the page reads without the script."""
    held = set(state.split())

    def shut(tag: re.Match[str]) -> str:
        shown = held.issuperset(tag[3].split())
        return tag[0] if shown else f"<{tag[1]}{tag[2]} hidden>"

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
