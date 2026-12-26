"""One experiment on one page: the answer first, then what it rests on.

`show` puts it in a notebook and `html` into one file that opens anywhere: nothing is fetched and
nothing runs, so it can be mailed. It computes nothing: every number is one that `incr.analyze`,
`incr.health` or `incr.heterogeneity` gives.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from os import PathLike
from pathlib import Path

import incr
from incr.dashboard import views
from incr.dashboard.layout import Page
from incr.dashboard.markup import Html, h
from incr.dashboard.sections import SECTIONS
from incr.dashboard.text import Words

__all__ = ["Shown", "html", "show"]

STYLE = Path(__file__).with_name("page.css")
# Paper has no folds to open.
PRINTED = (
    "addEventListener('beforeprint',()=>document.querySelectorAll('details')"
    ".forEach(one=>one.open=true))"
)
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
    title: str = "Experiment",
    symbols: Mapping[str, str] | None = None,
    about: Mapping[str, str] | None = None,
    css: str = "",
) -> Shown:
    """The page of one experiment, for a notebook.

    `data` and `spec` are those of `incr.analyze`; the page then also has the effects by each column
    in `by`, the effects by day when the data has days, and the checks of the data. In place of data
    it takes a result or a list of them, such as a look or one loaded from a file, and shows what
    they hold.

    `symbols` says what a metric's numbers are in: `{"revenue": "$", "latency": "ms", "share": "%"}`.
    `about` is what a reader should know of the experiment, by name. `css` is added after the page's
    own style, whose colours are the variables at its top.
    """
    given = [data] if isinstance(data, incr.Result) else data
    if isinstance(given, list | tuple) and given and all(isinstance(r, incr.Result) for r in given):
        if spec is not None or by:
            route, reason = "without spec= and by=", "a result carries its own spec"
            code, value = "conflicting_option", "<Spec>" if spec is not None else str(by)
            name = "spec" if spec is not None else "by"
            raise incr.InvalidArgument(code, field=name, value=value, route=route, reason=reason)
        found = views.of_results(given)
    else:
        found = views.of_data(data, spec, (by,) if isinstance(by, str) else by)
    symbols = views.check_symbols(symbols, found)
    page = Page(found, Words(found.metrics, symbols), dict(about or {}))
    return Shown(_document(title, page, css))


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


def _document(title: str, page: Page, css: str) -> str:
    made = [section for section in (one(page) for one in SECTIONS) if section is not None]
    links = [h("a", one.title, href=f"#{one.name}") for one in made]
    light = h("label", h("input", type="checkbox", id="other-light"), " Switch light and dark")
    head = [
        h("meta", charset="utf-8"),
        h("meta", name="viewport", content="width=device-width, initial-scale=1"),
        h("title", title),
        h("style", Html(STYLE.read_text(encoding="utf-8") + css.replace("</", "<\\/"))),
    ]
    body = [
        h("header", h("h1", title), h("p", _subtitle(page)), h("nav", *links, light)),
        h("main", *(h("section", h("h2", s.title), s.inside, id=s.name) for s in made)),
        h("script", Html(PRINTED)),
    ]
    return f"<!doctype html>\n{h('html', h('head', *head), h('body', *body), lang='en')}\n"


def _subtitle(page: Page) -> str:
    """Who was compared, how many, and when they entered."""
    result = page.first
    arms = list(dict.fromkeys(row.arm for row in result.rows))
    held = [f"{', '.join(arms)} against {result.rows[0].control_arm}"] if arms else []
    sizes, shares = result.sample_ratio, page.views.shares
    if sizes.counts:
        held.append(f"{sum(sizes.counts.values()):,} {'clusters' if sizes.clusters else 'units'}")
    if shares is not None and shares.rows:
        held.append(f"entered {shares.rows[0].date} to {shares.rows[-1].date}")
    return " · ".join(held)
