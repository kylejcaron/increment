"""The Explore tab: the effects by segment and by day, and the interactions, one view at a time."""

from collections.abc import Iterator, Sequence
from typing import Any

import increment as incr
from increment.dashboard import interactions as interaction_view
from increment.dashboard import series, tables
from increment.dashboard.layout import Page, csv_link, pick
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.text import confidence

# Each trend of the days, with the state that chooses it.
VIEWS = {"overview": "Overview", "series": "Time series", "interactions": "Interactions"}
VARIANTS = (
    ("cumulative", "cadence:cumulative days:all"),
    ("completed", "cadence:cumulative days:completed"),
    ("daily", "cadence:daily"),
)
Slices = Sequence[tuple[str, Sequence[incr.Result]]]


def tab(page: Page, interactions: object | None) -> Html | None:
    """The Explore tab's inside: its views, and a control that chooses one if there are several."""
    held = _held(page, interactions)
    if not held:
        return None
    draw = {
        "overview": lambda: _overview(page),
        "series": lambda: _series(page),
        "interactions": lambda: interaction_view.tab(interactions),
    }
    picks = [pick(VIEWS[key], "view", key, on=key == held[0]) for key in held]
    return h(
        "section",
        h("h2", "Explore results", class_="explore-title"),
        h("div", *picks, class_="segmented") if len(held) > 1 else None,
        *(_block(f"view:{key}", draw[key]()) for key in held),
        class_="explore",
    )


def opening(page: Page, interactions: object | None) -> dict[str, str]:
    """What the tab shows first: the first trend the experiment has, over its first segment."""
    found = page.views
    first = {"by": "0", "slice": "all" if found.days else "0", "metric": "0", "mode": "relative"}
    first["view"] = next(iter(_held(page, interactions)), "")
    trends = _trends(page)
    variant = next((when for trend, when in VARIANTS if trend in trends), None)
    if variant is not None:
        first |= dict(pair.split(":") for pair in variant.split())
    more = interaction_view.opening(interactions) if interactions is not None else {}
    return first | more


def _trends(page: Page) -> set[str | None]:
    """The trends of the experiment's days, whole and by segment."""
    return {one.spec.trend for one in (*page.views.days, *page.views.split_days)}


def _held(page: Page, interactions: object | None) -> list[str]:
    """The views that have something to show."""
    found = page.views
    held = {
        "overview": found.splits,
        "series": found.days or found.split_days,
        "interactions": interactions is not None,
    }
    return [key for key, shown in held.items() if shown]


def _overview(page: Page) -> Html:
    cards = [
        _block(
            f"by:{at}",
            h("p", _head(split.result.rows), class_="card-head"),
            tables.overview(page.words, page.views.whole, split),
            class_="card",
        )
        for at, split in enumerate(page.views.splits)
    ]
    return joined([_compare(page, "by"), *cards])


def _series(page: Page) -> Html:
    found = page.views
    metrics = _metrics(found.results)
    slices: Slices = [("all", found.days)] if found.days else []
    slices += [
        (str(at), [one for one in found.split_days if one.spec.by == split.column])
        for at, split in enumerate(found.splits)
    ]
    kinds = _trends(page)
    cards = [_metric_card(page, at, name, slices, kinds) for at, (name, _) in enumerate(metrics)]
    layout = h("div", _metric_list(metrics), h("div", *cards), class_="explore-layout")
    return joined([_compare(page, "slice", whole=bool(found.days)), layout])


def _metric_card(page: Page, index: int, name: str, slices: Slices, kinds: set[str | None]) -> Html:
    controls = [
        h(
            "div",
            pick("Relative lift", "mode", "relative", on=True),
            pick("Absolute values", "mode", "absolute"),
            class_="segmented",
        )
    ]
    if "daily" in kinds and not kinds.isdisjoint({"cumulative", "completed"}):
        daily = pick("Daily", "cadence", "daily")
        cumulative = pick("Cumulative", "cadence", "cumulative", on=True)
        controls.append(h("div", cumulative, daily, class_="segmented"))
    if {"cumulative", "completed"} <= kinds:
        box = h("input", type="checkbox", data_set="days:completed", data_else="days:all")
        label = h("label", box, "Completed windows only", class_="complete-toggle")
        controls.append(_block("cadence:cumulative", label))
    return _block(
        f"metric:{index}",
        h("h3", tables.title(name), class_="metric-name"),
        h("div", *controls, class_="series-controls"),
        *_charts(page, name, slices),
        class_="card",
    )


def _charts(page: Page, name: str, slices: Slices) -> Iterator[Html]:
    """The charts a slice has, each in both modes with its download; a slice without one says so."""
    colours = page.arms
    for key, group in slices:
        shown = False
        for trend, when in VARIANTS:
            rows = [r for x in group if x.spec.trend == trend for r in x.rows if r.metric == name]
            if not rows:
                continue
            shown = True
            for mode in ("relative", "absolute"):
                drawn = series.draw(page.words, rows, absolute=mode == "absolute", colours=colours)
                yield _block(f"slice:{key} mode:{mode} {when}", drawn or _unavailable())
            by = f" by {group[0].spec.by}" if group[0].spec.by else ""
            yield _block(f"slice:{key} {when}", csv_link(rows, f"{name}{by}, {trend}"))
        if not shown:
            yield _block(f"slice:{key}", _unavailable())


def _metrics(results: Sequence[incr.Result]) -> list[tuple[str, str | None]]:
    """Each metric once, grouped by role in the order the tables use."""
    roles: dict[str, str | None] = {}
    for row in (row for one in results for row in one.rows):
        if row.metric is not None:
            roles.setdefault(row.metric, row.role)
    return [(name, role) for role in tables.ORDER for name, found in roles.items() if found == role]


def _metric_list(metrics: Sequence[tuple[str, str | None]]) -> Html:
    items: list[Html] = []
    for index, (name, role) in enumerate(metrics):
        if index == 0 or metrics[index - 1][1] != role:
            items.append(h("p", tables.GROUP[role], class_="metric-group"))
        items.append(pick(tables.title(name), "metric", index, on=index == 0))
    return h("nav", *items, class_="metric-list", aria_label="Metrics")


def _compare(page: Page, key: str, *, whole: bool = False) -> Html | None:
    """The bar that chooses the segments' column in the state `key`; `whole` adds the whole experiment."""
    splits = page.views.splits
    if not splits:
        return None
    options = [("all", "Whole experiment")] if whole else []
    options += [(str(at), tables.title(split.column)) for at, split in enumerate(splits)]
    start = "all" if whole else "0"
    buttons = [pick(label, key, value, on=value == start) for value, label in options]
    return h("div", h("span", "Compare by", class_="compare-label"), *buttons, class_="compare")


def _head(rows: Sequence[Any]) -> str:
    """That the segments decide nothing, and how sure their intervals are when they agree on it."""
    levels = {row.confidence for row in rows if row.confidence is not None}
    return f"Exploratory · {confidence(*levels)} intervals" if len(levels) == 1 else "Exploratory"


def _block(when: str, *inside: object, class_: str | None = None) -> Html:
    """A block the script shows while every pair of `when` matches the state."""
    return h("div", *inside, data_when=when, class_=class_)


def _unavailable() -> Html:
    return h("p", "Not available", class_="muted")
