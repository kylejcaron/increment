"""The Readout page: each metric's name opens that metric's evidence, and data stays data."""

import re
from datetime import date, timedelta
from html import escape
from html.parser import HTMLParser

import polars as pl
import pytest

import increment as incr
from increment.dashboard import tables, text, views

START = date(2025, 3, 1)
N = 200
HOSTILE = "<img src=x onerror=alert(1)>"


def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": range(N),
            "arm": ["old", "new"] * (N // 2),
            "spend": [10.0 + at % 5 for at in range(N)],
            "refunded": [at % 7 == 0 for at in range(N)],
            "at": [START + timedelta(days=at // 50) for at in range(N)],
        }
    )


def spec() -> incr.Spec:
    return incr.Spec(
        arm="arm",
        control="old",
        unit="id",
        exposed="at",
        design=incr.Randomized(allocation={"old": 0.5, "new": 0.5}, scheme="independent"),
        metrics=[
            incr.mean("spend", name=HOSTILE, role="primary", better="higher"),
            incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.08),
        ],
    )


class Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))


def tags(page: str) -> list[tuple[str, dict[str, str | None]]]:
    parsed = Tags()
    parsed.feed(page)
    return parsed.tags


def test_the_header_shows_the_estimate_the_arm_check_and_the_plan():
    data, plan = frame(), spec()
    found = views.of_data(data, plan, [], [])
    words = text.Words(found.metrics, {})
    assert found.whole is not None
    row = next(row for row in found.whole.rows if row.metric == HOSTILE)
    page = incr.dashboard.html(data, plan)
    assert escape(words.effect(row)) in page
    assert escape(tables.brackets(words, row)) in page
    assert "Allocation check passed" in page  # 100 and 100 of 200 at 0.5 and 0.5
    assert "Plan not passed" in page  # the guardrail's interval reaches past its margin


def test_each_primary_metric_has_a_card_naming_its_arm():
    plan = incr.Spec(
        arm="arm",
        control="old",
        unit="id",
        exposed="at",
        design=incr.Randomized(allocation={"old": 0.5, "new": 0.5}, scheme="independent"),
        metrics=[
            incr.mean("spend", name=HOSTILE, role="primary", better="higher"),
            incr.conversion("refunded", name="refund rate", role="primary", better="lower"),
        ],
    )
    hero = incr.dashboard.html(frame(), plan).split("<main", 1)[0]
    labels = re.findall(r'class="primary-label">([^<]*)<', hero)
    assert len(labels) == 2
    assert all(" · new · " in label for label in labels)


def test_the_plan_pill_says_why_in_its_title():
    page = incr.dashboard.html(frame(), spec())
    assert re.search(r'<span class="badge [a-z]+" title="[^"]+">Plan not passed</span>', page)


def test_parts_keeps_the_tabs_it_names():
    page = incr.dashboard.html(frame(), spec(), parts=["readout", "report"])
    assert re.findall(r'role="tab"[^>]*>(\w+)<', page) == ["Readout", "Report"]


@pytest.mark.parametrize(
    ("given", "code"),
    [
        ({"parts": "answr"}, "invalid_option"),
        ({"parts": "readout", "by": "arm"}, "conflicting_option"),
        ({"parts": "readout", "trend": ("daily",)}, "conflicting_option"),
    ],
)
def test_parts_that_cannot_be_honoured_are_refused(given, code):
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.dashboard.html(frame(), spec(), **given)
    assert refused.value.code == code


def test_interactions_must_come_from_the_overlap_scan():
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.dashboard.html(frame(), spec(), interactions="not a scan")
    assert refused.value.code == "invalid_option"


def test_the_page_has_no_web_address_outside_namespaces():
    page = incr.dashboard.html(frame(), spec())
    assert "http" not in re.sub(r'xmlns="[^"]*"', "", page)


def test_a_name_holding_markup_is_shown_as_text():
    page = incr.dashboard.html(frame(), spec())
    assert [tag for tag, _ in tags(page) if tag == "img"] == []
    assert escape(HOSTILE) in page


def test_the_panel_shows_the_estimate_the_table_shows():
    data, plan = frame(), spec()
    found = views.of_data(data, plan, [], [])
    words = text.Words(found.metrics, {})
    assert found.whole is not None
    row = next(row for row in found.whole.rows if row.metric == HOSTILE)
    page = incr.dashboard.html(data, plan)
    assert f"<dt>Effect</dt><dd>{escape(words.effect(row))}</dd>" in page
