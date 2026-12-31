"""The Time series tab: a missing day is a gap, and every name from the data is shown as text."""

import re
from dataclasses import replace
from datetime import date, timedelta

from increment.dashboard import series
from increment.dashboard.text import Words
from increment.result import ResultRow

DAYS = [date(2025, 3, 1) + timedelta(days=n) for n in range(4)]
WORDS = Words({}, {})
COLOURS = dict.fromkeys(("old", "new", "dear", "<img src=x>"), "#3776b9")


def row(day: date, arm: str = "new", segment: str | None = None, effect: float | None = 0.1):
    """One arm's lift on a day, with an interval five points either side of it."""
    ends = (None, None) if effect is None else (effect - 0.05, effect + 0.05)
    return ResultRow(
        metric="spend",
        segment=segment,
        date=day,
        arm=arm,
        control_arm="old",
        control=10.0,
        treatment=11.0,
        effect=effect,
        effect_lower=ends[0],
        effect_upper=ends[1],
        scale="lift",
    )


def cells(html: str) -> list[str]:
    """The text of each table cell, as the reader sees it, with entities kept."""
    return [
        re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)
    ]


def test_a_day_without_an_effect_breaks_the_line_and_is_no_zero():
    whole = [row(day) for day in DAYS]
    gap = [row(day, effect=None if day == DAYS[2] else 0.1) for day in DAYS]
    whole_html = series.draw(WORDS, whole, absolute=False, colours=COLOURS)
    gap_html = series.draw(WORDS, gap, absolute=False, colours=COLOURS)
    assert len(re.findall(r"<polyline", whole_html)) == 1
    assert len(re.findall(r"<polyline", gap_html)) == 2
    assert "no value" not in whole_html
    assert "1 of 4 days have no value." in gap_html
    absent = whole + [row(day, arm="dear") for day in DAYS if day != DAYS[2]]
    absent_html = series.draw(WORDS, absent, absolute=False, colours=COLOURS)
    assert len(re.findall(r"<polyline", absent_html)) == 3  # the second arm's line in two pieces


def test_a_difference_is_drawn_in_its_units_and_not_as_a_percentage():
    lifts = [row(day) for day in DAYS]
    html = series.draw(WORDS, lifts, absolute=False, colours=COLOURS)
    assert "%<" in html
    differences = [replace(one, scale="diff") for one in lifts]
    assert "%<" not in series.draw(WORDS, differences, absolute=False, colours=COLOURS)


def test_nothing_is_drawn_when_no_day_has_an_effect():
    empty = [row(day, effect=None) for day in DAYS]
    assert series.draw(WORDS, empty, absolute=False, colours=COLOURS) is None


def test_absolute_names_the_control_and_each_arm_in_its_legend():
    rows = [row(day, arm=arm) for day in DAYS for arm in ("new", "dear")]
    html = series.draw(WORDS, rows, absolute=True, colours=COLOURS)
    for name in ("old", "new", "dear"):
        assert f">{name}<" in html


def test_each_segment_has_a_row_and_each_arm_within_it_has_its_own():
    rows = [
        row(day, arm=arm, segment=seg)
        for day in DAYS
        for seg in ("us", "eu")
        for arm in ("new", "dear")
    ]
    relative = cells(series.draw(WORDS, rows, absolute=False, colours=COLOURS))
    absolute = cells(series.draw(WORDS, rows, absolute=True, colours=COLOURS))
    assert [c for c in relative if c in ("us", "eu")] == ["us", "us", "eu", "eu"]
    assert [c for c in absolute if c in ("us", "eu")] == ["us", "eu"]


def test_a_name_from_the_data_is_escaped_as_text_in_both_tables():
    rows = [row(day, arm="<img src=x>", segment="<b>seg</b>") for day in DAYS]
    for absolute in (False, True):
        html = series.draw(WORDS, rows, absolute=absolute, colours=COLOURS)
        assert "<img" not in html and "<b>seg" not in html
        assert "&lt;img src=x&gt;" in html
        assert "&lt;b&gt;seg&lt;/b&gt;" in html
