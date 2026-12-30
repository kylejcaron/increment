"""The Explore tab: the whole row comes before a metric's segments, every block has a control, and data stays data."""

from datetime import date, timedelta
from html.parser import HTMLParser

import polars as pl

import increment as incr
from increment.dashboard import explore, shell, tables, text, views
from increment.dashboard.layout import Page

START = date(2025, 3, 1)
HOSTILE = "<img src=x onerror=alert(1)>"


def frame() -> pl.DataFrame:
    """Spend rises by three for new users in the hostile segment, and nowhere else."""
    at = range(400)
    return pl.DataFrame(
        {
            "id": list(at),
            "arm": ["old" if n % 2 == 0 else "new" for n in at],
            "country": [HOSTILE if n % 4 < 2 else "eu" for n in at],
            "arm2": [str(n % 8 < 4) for n in at],
            "spend": [10.0 + n % 5 + (3.0 if n % 4 == 1 else 0.0) for n in at],
            "refunded": [n % 7 == 0 for n in at],
            "at": [START + timedelta(days=n // 50) for n in at],
        }
    )


def spec() -> incr.Spec:
    return incr.Spec(
        arm="arm",
        control="old",
        unit="id",
        exposed="at",
        date="at",
        design=incr.Randomized(allocation={"old": 0.5, "new": 0.5}, scheme="independent"),
        metrics=[
            incr.mean("spend", role="primary", better="higher"),
            incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.08),
        ],
    )


def page() -> Page:
    found = views.of_data(frame(), spec(), ["country"], ["cumulative", "daily"])
    return Page(found, text.Words(found.metrics, {}), {}, ())


def overview() -> str:
    found = page()
    return tables.overview(found.words, found.views.whole, found.views.splits[0])


def tags(html: str) -> list[tuple[str, dict[str, str | None]]]:
    found: list[tuple[str, dict[str, str | None]]] = []

    class Tags(HTMLParser):
        def handle_starttag(self, tag, attrs):
            found.append((tag, dict(attrs)))

    Tags().feed(html)
    return found


def test_the_whole_row_of_a_metric_comes_before_its_segments():
    html = overview()
    assert html.index("Whole experiment") < html.index(">eu<")


def test_a_metric_whose_effect_differs_by_segment_says_so():
    html = overview()
    assert html.index("spend") < html.index("Differs by country") < html.index("refunded")


def test_every_state_a_block_waits_for_has_a_control():
    found = tags(explore.tab(page(), None))
    waits = {word for _, attrs in found for word in (attrs.get("data-when") or "").split()}
    controls = {attrs["data-set"] for _, attrs in found if attrs.get("data-set")}
    assert waits <= controls | {"days:all", "days:completed"}


def test_the_page_opens_on_the_first_column_of_the_first_view():
    drawn = tags(shell.draw(frame(), spec(), by=["country", "arm2"], trend=("cumulative",)))
    shown = {
        attrs["data-when"]: "hidden" not in attrs for _, attrs in drawn if "data-when" in attrs
    }
    opened = {when for when in ("view:overview", "by:0", "view:series", "by:1") if shown[when]}
    assert opened == {"view:overview", "by:0"}


def test_the_segment_card_says_the_confidence_of_its_intervals():
    one = spec().replace(
        metrics=[incr.mean("spend", role="primary", better="higher")],
        segment_correction="bonferroni",
    )
    found = views.of_data(frame(), one, ["country"], [])
    drawn = explore.tab(Page(found, text.Words(found.metrics, {}), {}, ()), None)
    assert "Exploratory · 97.5% intervals" in drawn


def test_a_segment_name_holding_markup_is_shown_as_text():
    assert all(tag != "img" for tag, _ in tags(explore.tab(page(), None)))
