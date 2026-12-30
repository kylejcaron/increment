"""One experiment on one page: the readout first, then the tabs that rest on it.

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

# First: it names a missing extra before any other module needs it.
from increment.dashboard import tables
from increment.dashboard.shell import TREND, draw
from increment.errors import removed

table = tables.table
__all__ = ["Shown", "html", "show", "table"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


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
    order, and what makes the results doubtful is said whichever you name.
    `interactions` is the scan of `incr.overlap`, which the explore tab then shows.

    `symbols` says what a metric's numbers are in: `{"revenue": "$", "latency": "ms", "share": "%"}`.
    `about` is what a reader should know of the experiment, by name. `css` is added after the page's
    own style, whose colours are the variables at its top.
    """
    return Shown(
        draw(
            data,
            spec,
            by=by,
            trend=trend,
            parts=parts,
            title=title,
            description=description,
            symbols=symbols,
            about=about,
            css=css,
            interactions=interactions,
        )
    )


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


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
