"""The Report tab: a plan not passed names its metric and reason, and the CSV holds every metric."""

import base64
import re
from datetime import date, timedelta

import polars as pl

import increment as incr
from increment.dashboard import report, text, views
from increment.dashboard.layout import Page


def frame(lift: float = 0.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": range(2000),
            "arm": ["old", "new"] * 1000,
            "spend": [10.0 + at % 5 + (lift if at % 2 else 0.0) for at in range(2000)],
            "refunded": [at % 7 == 0 for at in range(2000)],
            "at": [date(2025, 3, 1) + timedelta(days=at // 500) for at in range(2000)],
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
            incr.mean("spend", role="primary", better="higher"),
            incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.08),
        ],
    )


def page_of(data: pl.DataFrame, plan: incr.Spec) -> Page:
    found = views.of_data(data, plan, [], [])
    return Page(found, text.Words(found.metrics, {}), {}, ["answer", "results"])


def test_a_plan_not_passed_names_the_metric_and_the_reason():
    out = report.tab(page_of(frame(), spec()), "Checkout")
    assert "Plan not passed. Spend is not shown to differ, or to stay within its margin." in out


def test_a_passed_plan_has_no_note_after_the_table():
    out = report.tab(page_of(frame(lift=20.0), spec()), "Checkout")
    assert "Plan not passed" not in out and 'class="sheet-note"' not in out


def test_the_csv_holds_every_metric_of_the_whole_result():
    page = page_of(frame(), spec())
    match = re.search(r"base64,([^\"]+)\"", report.tab(page, "Checkout"))
    assert match is not None and page.views.whole is not None
    csv = base64.b64decode(match.group(1)).decode()
    assert len(csv.splitlines()) == 1 + len(page.views.whole.rows)
    assert all(str(row.metric) in csv for row in page.views.whole.rows)
