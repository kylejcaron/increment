"""The Health tab: an arm off its share shows both shares, and a caution on many results shows once."""

import dataclasses
from datetime import date, timedelta
from html import escape

import polars as pl

import increment as incr
from increment.cells import Note
from increment.dashboard import text, views
from increment.dashboard.health import tab
from increment.dashboard.layout import Page

START = date(2025, 3, 1)
N = 200
HOSTILE = "<img src=x onerror=alert(1)>"


def frame(off: bool = False, treated: str = "new") -> pl.DataFrame:
    # Interleaved, so no day is all one arm; off, 7 in 10 units are control (70%).
    control = [at % 10 < 7 if off else at % 2 == 0 for at in range(N)]
    return pl.DataFrame(
        {
            "id": range(N),
            "arm": ["old" if one else treated for one in control],
            "spend": [10.0 + at % 5 for at in range(N)],
            "at": [START + timedelta(days=at // 50) for at in range(N)],
        }
    )


def spec(treated: str = "new") -> incr.Spec:
    return incr.Spec(
        arm="arm",
        control="old",
        unit="id",
        exposed="at",
        design=incr.Randomized(allocation={"old": 0.5, treated: 0.5}, scheme="independent"),
        metrics=[incr.mean("spend", role="primary", better="higher")],
    )


def page_of(data: pl.DataFrame, plan: incr.Spec) -> Page:
    found = views.of_data(data, plan, [], [])
    return Page(found, text.Words(found.metrics, {}), {}, ())


def test_an_arm_off_its_share_is_a_mismatch_showing_both_shares():
    out = tab(page_of(frame(off=True), spec()))
    assert "Allocation mismatch" in out
    assert "70.0%" in out and "30.0%" in out  # observed: 140 and 60 of 200, against 50% each


def test_balanced_arms_pass_the_allocation_check():
    out = tab(page_of(frame(), spec()))
    assert "Allocation check passed" in out
    assert "Allocation mismatch" not in out


def test_a_hostile_arm_name_is_escaped_and_adds_no_markup():
    out = tab(page_of(frame(treated=HOSTILE), spec(treated=HOSTILE)))
    assert "<img" not in out
    assert escape(HOSTILE) in out


def test_a_caution_on_many_results_is_shown_once_with_its_count():
    found = views.of_data(frame(), spec(), [], [])
    note = Note(code="few", message="Spend moved in one place", metric="spend")
    one = dataclasses.replace(found.results[0], notes=(note,))
    page = Page(views.Views(whole=one, days=[one]), text.Words(found.metrics, {}), {}, ())
    out = tab(page)
    assert out.count("Spend moved in one place") == 1
    assert "2 results" in out
