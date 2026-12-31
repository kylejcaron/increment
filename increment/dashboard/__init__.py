"""One experiment on one page: the answer first, then what it rests on.

`show` puts it in a notebook and `html` into one file that opens anywhere and fetches nothing. It
computes nothing either: every number is one that `incr.analyze`, `incr.health` or
`incr.heterogeneity` gives.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import increment as incr
from increment.dashboard import views
from increment.dashboard.layout import Page, straddled
from increment.dashboard.markup import Html, h
from increment.dashboard.sections import SECTIONS, alarms
from increment.dashboard.text import Words
from increment.errors import removed

__all__ = ["Shown", "html", "show"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


STYLE = Path(__file__).with_name("page.css")
# Paper has no folds to open.
PRINTED = (
    "addEventListener('beforeprint',()=>document.querySelectorAll('details')"
    ".forEach(one=>one.open=true))"
)
TREND = ("cumulative", "daily")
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
    symbols: Mapping[str, str] | None = None,
    about: Mapping[str, str] | None = None,
    css: str = "",
) -> Shown:
    """The page of one experiment, for a notebook.

    `data` and `spec` are those of `incr.analyze`; the page then also has the effects by each column
    in `by`, those by day for each `trend` when the data has days ("completed" counts a unit once its
    metric's window is over), and the checks of the data. A `by` in the spec is shown too; a `trend`
    in it is the only one shown.
    In place of data it takes a result or a list of them, such as a look or one loaded from a file,
    and shows what they hold.

    `parts` names the sections to show, all of them if left out: "answer", "results", "segments",
    "days" (over time), "checks" (of the data) and "about", which also says what the page lacks. They
    keep that order, and what makes the results doubtful is said whichever you name.

    `symbols` says what a metric's numbers are in: `{"revenue": "$", "latency": "ms", "share": "%"}`.
    `about` is what a reader should know of the experiment, by name. `css` is added after the page's
    own style, whose colours are the variables at its top.
    """
    names = _chosen(parts, by, trend)
    if "days" not in names:
        trend = ()
    given = [data] if isinstance(data, incr.Result) else data
    if isinstance(given, list | tuple) and given and all(isinstance(r, incr.Result) for r in given):
        asked = {"spec": spec and "<Spec>", "by": by, "trend": trend if trend != TREND else None}
        for name, value in asked.items():
            if value:
                route, reason = f"without {name}=", "a result carries its own spec"
                about = {"value": str(value), "route": route, "reason": reason}
                raise incr.InvalidArgument("conflicting_option", field=name, **about)
        found = views.of_results(given)
    else:
        listed = ((one,) if isinstance(one, str) else one for one in (by, trend))
        found = views.of_data(data, spec, *listed)
    if parts is not None:
        views.check_parts(names, found)
    symbols = views.check_symbols(symbols, found)
    page = Page(found, Words(found.metrics, symbols), dict(about or {}), names)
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


def _chosen(
    parts: str | Sequence[str] | None, by: str | Sequence[str], trend: str | Sequence[str]
) -> list[str]:
    """The names of the sections to show, in reading order."""
    if parts is None:
        return list(SECTIONS)
    named = [parts] if isinstance(parts, str) else list(parts)
    for one in named or [None]:
        if one not in SECTIONS:
            about = {"value": str(one), "allowed": tuple(SECTIONS), "route": "parts=['answer']"}
            raise incr.InvalidArgument("invalid_option", field="parts", **about)
    for field, asked, part in (("by", by, "segments"), ("trend", trend != TREND, "days")):
        if asked and part not in named:
            route, reason = f"{part!r} in parts=, or without {field}=", f"parts= leaves out {part}"
            about = {"value": str(named), "route": route, "reason": reason}
            raise incr.InvalidArgument("conflicting_option", field="parts", **about)
    return [name for name in SECTIONS if name in named]


def _document(title: str, page: Page, css: str) -> str:
    drawn = {name: SECTIONS[name](page) for name in page.parts}
    made = {name: section for name, section in drawn.items() if section is not None}
    links = [h("a", one.title, href=f"#{name}") for name, one in made.items()]
    light = h("label", h("input", type="checkbox", id="other-light"), " Switch light and dark")
    head = [
        h("meta", charset="utf-8"),
        h("meta", name="viewport", content="width=device-width, initial-scale=1"),
        h("title", title),
        h("style", Html(STYLE.read_text(encoding="utf-8") + css.replace("</", "<\\/"))),
    ]
    body = [
        h("header", h("h1", title), h("p", _subtitle(page)), h("nav", *links, light)),
        h(
            "main",
            *(alarms(page) if page.views.whole and "answer" not in page.parts else ()),
            *(h("section", h("h2", s.title), s.inside, id=name) for name, s in made.items()),
        ),
        h("script", Html(PRINTED)),
    ]
    return f"<!doctype html>\n{h('html', h('head', *head), h('body', *body), lang='en')}\n"


def _subtitle(page: Page) -> str:
    """Who was compared, how many, and when they entered."""
    result = page.first
    arms = list(dict.fromkeys(row.arm for row in result.rows))
    held = [f"{', '.join(arms)} against {result.rows[0].control_arm}"] if arms else []
    sizes, shares = result.sample_ratio, page.views.shares
    if result.spec.design.kind == "interleaved":  # its arm sizes are pairs, not users
        users = next((row.n_control for row in result.rows if row.n_control is not None), None)
        held += [] if users is None else [f"{users:,} users"]
    elif straddled(sizes):
        held.append(", ".join(f"{n:,} clusters in {arm}" for arm, n in sizes.counts.items()))
    elif sizes.counts:
        held.append(f"{sum(sizes.counts.values()):,} {'clusters' if sizes.clusters else 'units'}")
    if shares is not None and shares.rows:
        held.append(f"entered {shares.rows[0].date} to {shares.rows[-1].date}")
    return " · ".join(held)


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
