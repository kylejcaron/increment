"""The metric panel: each arm's value and units are in it, and a metric's name is only ever text."""

from datetime import date, timedelta

import polars as pl

import increment as incr
from increment.dashboard import text, views
from increment.dashboard.panel import drawer
from increment.dashboard.text import Words

HOSTILE = "<img src=x onerror=alert(1)>"
N = 300


def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": range(N),
            "arm": ["old", "new", "dear"] * (N // 3),
            "spend": [10.0 + at % 5 for at in range(N)],
            "at": [date(2025, 3, 1) + timedelta(days=at // 100) for at in range(N)],
        }
    )


def spec(name: str = "spend") -> incr.Spec:
    return incr.Spec(
        arm="arm",
        control="old",
        unit="id",
        exposed="at",
        design=incr.Randomized(
            allocation={"old": 1 / 3, "new": 1 / 3, "dear": 1 / 3}, scheme="independent"
        ),
        metrics=[incr.mean("spend", name=name, role="primary", better="higher")],
    )


def test_each_arms_value_and_units_are_in_the_panel():
    found = views.of_data(frame(), spec(), [], [])
    result, words = found.whole, Words(found.metrics, {})
    assert result is not None
    page = drawer(result, found.metrics, words)
    assert len(result.rows) == 2
    for row in result.rows:
        assert (
            f'<td data-name="Value">{words.value_format(row.metric).text(row.treatment)}</td>'
            in page
        )
        assert f'<td data-name="Units">{text.count(row.n_treatment)}</td>' in page


def test_a_metric_name_with_markup_is_text_in_the_panel():
    found = views.of_data(frame(), spec(HOSTILE), [], [])
    assert found.whole is not None
    page = drawer(found.whole, found.metrics, Words(found.metrics, {}))
    assert "<img" not in page
    assert "&lt;img src=x" in page
