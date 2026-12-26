"""HTML made of calls, in which every text is escaped unless a call made it."""

from collections.abc import Iterable
from html import escape

# Tags with nothing inside, and how each ends.
EMPTY = {"circle": "/>", "input": ">", "line": "/>", "meta": ">", "path": "/>", "wbr": ">"}


class Html(str):
    """Markup already: a tag made by `h`, or several joined."""

    __slots__ = ()


def h(tag: str, /, *inside: object, **attributes: object) -> Html:
    """A tag. What is None inside it, or None or False as an attribute, is left out.

    `class_` and `aria_label` are written `class` and `aria-label`.
    """
    named = ((key.rstrip("_").replace("_", "-"), value) for key, value in attributes.items())
    written = "".join(
        f" {key}" if value is True else f' {key}="{escape(str(value))}"'
        for key, value in named
        if value is not None and value is not False
    )
    if tag in EMPTY:
        return Html(f"<{tag}{written}{EMPTY[tag]}")
    return Html(f"<{tag}{written}>{joined(inside)}</{tag}>")


def joined(parts: Iterable[object]) -> Html:
    """Parts one after the other, each text escaped."""
    shown = (part for part in parts if part is not None)
    return Html("".join(part if isinstance(part, Html) else escape(str(part)) for part in shown))


def breakable(name: str) -> Html:
    """A name that a narrow place breaks after an underscore, before it breaks a word."""
    first, *others = name.split("_")
    return joined([first, *(part for one in others for part in ("_", h("wbr"), one))])


def table(head: Iterable[object], rows: Iterable[Iterable[object]], **attributes: object) -> Html:
    """A table whose first column names its rows; a narrow screen scrolls it sideways.

    A row that is markup stands as it is, such as one of `heading`.
    """
    head = list(head)
    top = h("tr", *(h("th", one, scope="col") for one in head))
    body = (row if isinstance(row, Html) else _line(head, row) for row in rows)
    made = h("table", h("thead", top), h("tbody", *body), **attributes)
    return h("div", made, class_="scroll", tabindex="0", role="group", aria_label="Table")


def _line(head: list[object], row: Iterable[object]) -> Html:
    """A row; its cells carry their heading, which a narrow screen shows beside them."""
    first, *others = row
    named = (None if isinstance(name, Html) else name for name in head[1:])
    cells = (h("td", one, data_name=name) for name, one in zip(named, others, strict=True))
    return h("tr", h("th", first, scope="row"), *cells)


def heading(text: str, columns: int) -> Html:
    """A row of a table that names the rows under it."""
    return h("tr", h("th", text, colspan=columns, scope="rowgroup"), class_="group")


def folded(title: object, *inside: object) -> Html:
    """What a reader opens when it is wanted."""
    return h("details", h("summary", title), *inside)


def facts(named: Iterable[tuple[object, object]]) -> Html:
    """Names with their values; one without a value is left out."""
    held = ((name, value) for name, value in named if value is not None and value != "")
    return h(
        "dl", *(h("div", h("dt", breakable(str(name))), h("dd", value)) for name, value in held)
    )


def listed(items: Iterable[object], **attributes: object) -> Html | None:
    """A list, or nothing when there is nothing to list."""
    made = [h("li", item) for item in items]
    return h("ul", *made, **attributes) if made else None
