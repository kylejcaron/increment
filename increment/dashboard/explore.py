"""The Explore tab: the effects by segment and by day, and the interactions, one view at a time."""

from collections.abc import Iterator, Sequence

import increment as incr
from increment.dashboard import interactions as interaction_view
from increment.dashboard import series, tables
from increment.dashboard.layout import Page, choice, csv_link, pick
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
    return h(
        "section",
        choice("view", {key: VIEWS[key] for key in held}, held[0]) if len(held) > 1 else None,
        *(_block(f"view:{key}", draw[key]()) for key in held),
        class_="explore",
    )


def opening(page: Page, interactions: object | None) -> str:
    """What the tab shows first: the first trend the experiment has, over its first segment."""
    trends = _trends(page)
    variant = next((when for trend, when in VARIANTS if trend in trends), "")
    view = next(iter(_held(page, interactions)), "")
    whole = "all" if page.views.days else "0"
    more = interaction_view.opening(interactions) if interactions is not None else ""
    held = (f"view:{view} by:0 slice:{whole} metric:0 mode:relative", variant, more)
    return " ".join(filter(None, held))


def _trends(page: Page) -> set[str | None]:
    """The trends of the experiment's days, whole and by segment."""
    return {one.spec.trend for one in (*page.views.days, *page.views.split_days)}


def _held(page: Page, interactions: object | None) -> list[str]:
    """The views that have something to show."""
    found = page.views
    held = (found.splits, found.days or found.split_days, interactions is not None)
    return [view for view, shown in zip(VIEWS, held, strict=True) if shown]


def _overview(page: Page) -> Html:
    cards = [
        _block(
            f"by:{at}",
            h("p", _head(split.result), class_="card-head"),
            tables.overview(page.words, page.views.whole, split),
            csv_link(split.result.rows, f"by {split.column}", split.result.columns("full")),
            class_="card",
        )
        for at, split in enumerate(page.views.splits)
    ]
    return joined([_compare([split.column for split in page.views.splits], "by"), *cards])


def _series(page: Page) -> Html:
    found = page.views
    metrics = sorted(found.metrics.values(), key=lambda metric: tables.ORDER.index(metric.role))
    # A saved result by segment and day may come without the one by segment.
    split = [*(one.column for one in found.splits), *(one.spec.by for one in found.split_days)]
    columns = list(dict.fromkeys(split))
    slices: Slices = [("all", found.days)] if found.days else []
    slices += [
        (str(at), [one for one in found.split_days if one.spec.by == column])
        for at, column in enumerate(columns)
    ]
    cards = (_metric_card(page, at, metric.name, slices) for at, metric in enumerate(metrics))
    layout = h("div", _metric_list(metrics), h("div", *cards), class_="explore-layout")
    watched = h("p", "For watching only", class_="card-head")  # no single day decides
    return joined([_compare(columns, "slice", whole=bool(found.days)), watched, layout])


def _metric_card(page: Page, index: int, name: str, slices: Slices) -> Html:
    trends = _trends(page)
    modes = {"relative": "Relative lift", "absolute": "Absolute values"}
    controls = [choice("mode", modes, "relative")]
    if "daily" in trends and len(trends) > 1:
        first = "Cumulative" if "cumulative" in trends else "Completed windows"
        cadences = {"cumulative": first, "daily": "Daily"}
        controls.append(choice("cadence", cadences, "cumulative"))
    if {"cumulative", "completed"} <= trends:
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
    """Each slice's chart of each trend, in both modes, with its download; or that there is none."""
    colours, trends = page.arms, _trends(page)
    for key, group in slices:
        for trend, when in VARIANTS:
            if trend not in trends:
                continue
            rows = [r for x in group if x.spec.trend == trend for r in x.rows if r.metric == name]
            for mode in ("relative", "absolute"):
                drawn = series.draw(page.words, rows, absolute=mode == "absolute", colours=colours)
                shown = drawn or h("p", "Not available", class_="muted")
                yield _block(f"slice:{key} mode:{mode} {when}", shown)
            if rows:
                by = f" by {group[0].spec.by}" if group[0].spec.by else ""
                yield _block(f"slice:{key} {when}", csv_link(rows, f"{name}{by}, {trend}"))


def _metric_list(metrics: Sequence[incr.Metric]) -> Html:
    items: list[Html] = []
    for index, metric in enumerate(metrics):
        if index == 0 or metrics[index - 1].role != metric.role:
            items.append(h("p", tables.GROUP[metric.role], class_="metric-group"))
        items.append(pick(tables.title(metric.name), "metric", index, on=index == 0))
    return h("nav", *items, class_="metric-list", aria_label="Metrics")


def _compare(columns: Sequence[str], key: str, *, whole: bool = False) -> Html | None:
    """The bar that chooses the segments' column in the state `key`; `whole` adds the whole experiment."""
    splits = {str(at): tables.title(column) for at, column in enumerate(columns)}
    if not splits:
        return None
    options = {"all": "Whole experiment"} | splits if whole else splits
    label = h("span", "Compare by", class_="compare-label")
    return choice(key, options, next(iter(options)), label, class_="compare")


def _head(result: incr.Result) -> str:
    """That segments decide nothing, how sure their intervals are, and what allows for their number."""
    levels = {row.confidence for row in result.rows if row.confidence is not None}
    sure = [f"{confidence(*levels)} intervals"] if len(levels) == 1 else []
    rule, rate = result.spec.segment_rule
    allowed = {
        "fdr": f"false discoveries held to {confidence(rate)}",
        "bonferroni": "corrected for the number of segments",
        "none": "not corrected for the number of segments",
    }
    return " · ".join(["Exploratory", *sure, allowed[rule]])


def _block(when: str, *inside: object, class_: str | None = None) -> Html:
    """A block the script shows while every pair of `when` matches the state."""
    return h("div", *inside, data_when=when, class_=class_)
