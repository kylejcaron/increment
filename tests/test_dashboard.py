"""The page of an experiment as a whole: its header, its tabs, what it may not do, and how it is named."""

import re
import shutil
import subprocess
from dataclasses import replace
from datetime import timedelta
from html import unescape
from pathlib import Path
from urllib.parse import unquote

import polars as pl
import pytest
from ibis import _

import increment as incr
from increment.dashboard import text
from increment.words import on_prediction

from .dashboard_support import (
    HALVES,
    START,
    N,
    Reader,
    logged,
    moved_table,
    panel,
    read,
    spec,
    table,
)

HOSTILE = '"><script>alert(1)</script><img src=x onerror=alert(1)>'
TABS = ("readout", "explore", "health", "report")
MOVED = incr.Encouragement(uptake="took", exclusion="it says nothing else", uptake_days=2)


def badges(made: str) -> list[tuple[str, str, str]]:
    """The badges of the header as (tone, words, why); why is what a reader sees on hover."""
    head = made.partition("<body>")[2].partition("<main")[0]
    found = []
    pattern = r'<(?:span|button)[^>]* class="badge (\w+)"([^>]*)>([^<]*)</(?:span|button)>'
    for tone, attrs, words in re.findall(pattern, head):
        why = re.search(r' title="([^"]*)"', attrs)
        found.append((tone, words, unescape(why[1]) if why else ""))
    return found


def everything(page: Reader) -> str:
    """All the text of the page, the tabs a reader has not opened too."""
    return " ".join(page.held.values())


def rows(page: str) -> list[list[tuple[str, ...]]]:
    """The names of the rows of each table: its metric, segment and arm, or its series and arm."""
    named = "Metric|Segment|Arm|Series"
    cell = rf'<td [^>]*headers="[^"]*({named})"[^>]*>(.*?)</td>'
    found = []
    for table_ in re.findall(r"<tbody class=.gt_table_body.>(.*?)</tbody>", page, re.S):
        metric, names = "", []
        for line in table_.split("<tr")[1:]:
            held = {
                name: re.sub("<[^>]+>", " ", text).split()
                for name, text in re.findall(cell, line, re.S)
            }
            if any(held.values()):  # the axis has a row without a name
                metric = held.get("Metric") or metric  # said on the first of its rows only
                names.append(tuple(" ".join(one) for one in (held | {"Metric": metric}).values()))
        found.append(names)
    return found


# The answer, in the header


@pytest.mark.parametrize(
    ("data", "changes", "outcome", "pill"),
    [
        (table(), {}, "Improvement detected", ("good", "Plan passed")),
        (table(new=1.0), {}, "Inconclusive", ("inconclusive", "Plan not passed")),
        (table(new=0.9), {}, "Decline detected", ("bad", "Plan not passed")),
        (table(refunds=60), {}, "Improvement detected", ("bad", "Plan not passed")),
        (table().with_columns(spend=5.0), {}, "Unavailable", None),
        (table(), {"metrics": [incr.mean("spend")]}, None, None),
    ],
)
def test_the_header_gives_the_answer_in_words(data, changes, outcome, pill):
    made = incr.dashboard.html(data, spec(**changes))
    head = Reader(made).said["header"]
    plans = [(tone, words) for tone, words, _ in badges(made) if words.startswith("Plan")]
    assert plans == ([pill] if pill else [])
    if outcome:
        assert outcome in head
    else:
        assert "Primary" not in head


def test_a_plan_that_does_not_pass_says_why_on_its_badge():
    made = incr.dashboard.html(table(refunds=60), spec())
    (why,) = [why for _, words, why in badges(made) if words == "Plan not passed"]
    assert incr.explain("guardrail_worse") in why


def test_the_allocation_is_checked_in_the_header_and_a_mismatch_is_bad():
    assert ("good", "✓ Allocation check passed", "") in badges(incr.dashboard.html(table(), spec()))
    uneven = table().filter(pl.col("arm").eq("old") | (pl.col("id") % 4 == 2))
    shown = badges(incr.dashboard.html(uneven, spec()))
    assert ("bad", "Allocation mismatch", "") in shown
    assert ("bad", "Plan not passed") in [(tone, words) for tone, words, _ in shown]
    said = read(uneven, spec()).held["health"]
    assert "old Control 200 66.7% 50.0% new Treatment 100 33.3% 50.0%" in said


@pytest.mark.parametrize("role", ["primary", "guardrail", "secondary", None])
def test_a_verdict_on_a_long_term_metric_says_that_it_rests_on_a_prediction(role):
    index = incr.surrogate.scored("spend", outcome="ltv")
    margin = {"margin_lift": 0.05} if role == "guardrail" else {}
    long_term = incr.long_term(index, role=role, better="higher", **margin)
    made = incr.dashboard.html(table(), spec(metrics=[*spec().metrics, long_term]))
    sentence = incr.explain("verdict_on_prediction")
    shown = role in ("primary", "guardrail")
    pills = [why for _, words, why in badges(made) if words.startswith("Plan")]
    assert [sentence in why for why in pills] == [shown]
    assert (sentence in Reader(made).held["report"]) is shown
    result = incr.analyze(table(), spec(metrics=[*spec().metrics, long_term]))
    assert all(one in Reader(made).held["report"] for one in on_prediction(result))


def test_an_open_result_is_no_harm_when_the_arm_sizes_were_not_checked():
    open_design = spec(design=incr.Randomized())
    shown = badges(incr.dashboard.html(table(new=1.0), open_design))
    assert ("open", "Allocation not checked", "") in shown
    assert [tone for tone, words, _ in shown if words.startswith("Plan")] == ["inconclusive"]
    worse = badges(incr.dashboard.html(table(new=0.9), open_design))
    assert [tone for tone, words, _ in worse if words.startswith("Plan")] == ["bad"]


def test_each_of_several_arms_has_its_card_and_the_plan_counts_them():
    dear = table(refunds=60).filter(pl.col("arm") == "new").with_columns(arm=pl.lit("dear"))
    fine = table().with_columns(arm=pl.col("arm").replace("new", "fine"))
    shares = incr.Randomized(allocation=dict.fromkeys(("old", "dear", "fine"), 1))
    made = incr.dashboard.html(pl.concat([dear, fine]), spec(design=shares, unit=None))
    head = Reader(made).said["header"]
    assert "1 of 2 arms pass" in head
    assert "Spend · dear" in head and "Spend · fine" in head
    assert (
        "A guardrail is shown to lose more than its margin allows: Refunded."
        in Reader(made).held["report"]
    )


SWAPPED = table(refunds=60).with_columns(pl.col("arm").replace({"old": "new", "new": "old"}))


@pytest.mark.parametrize(
    ("data", "tone", "words"),
    [
        (SWAPPED, "good", "Plan passed"),
        (table(), "inconclusive", "Plan not passed yet"),
        (table(refunds=60), "bad", "Plan not passed yet"),
    ],
)
def test_at_a_look_only_a_plan_that_did_not_pass_may_still_do_so(data, tone, words):
    refunded = incr.conversion("refunded", role="primary", better="lower")
    looks = spec(metrics=[refunded], sequential=incr.Sequential(method="exact"))
    made = incr.dashboard.html(data, looks)
    assert [one[:2] for one in badges(made) if one[1].startswith("Plan")] == [(tone, words)]
    assert (words in Reader(made).held["report"]) is (tone != "good")


# What the results say


def test_the_panel_has_the_values_the_margin_and_the_test():
    page = read(table(), spec(), symbols={"spend": "$"}, title="Checkout", about={"Owner": "Ann"})
    shown = page.held["panel"]
    assert "Effect +10.0% Interval [+7.9%, +12.2%]" in shown
    assert "Control $10.00 200" in shown and "Treatment $11.00 200" in shown
    assert "no more than an 8 pp increase" in shown
    assert "either side of no change" in shown and "above its margin" not in shown
    assert "Checkout" in page.said["header"]
    assert "2025-03-01 → 2025-03-04 · 400 units · fixed-horizon" in page.said["header"]
    assert "Owner Ann" in page.held["readout"]


def test_a_metric_shows_its_authors_words_before_the_line_from_its_options():
    told = incr.mean("spend", cap=20.0, description="Revenue in the first 14 days")
    shown = read(table(), spec(metrics=[told])).held["panel"]
    assert "Revenue in the first 14 days" in shown and "Values above 20 cut to it" in shown
    assert "Average of spend per unit" not in shown
    made = read(table(), spec(metrics=[incr.mean("spend", cap=20.0)])).held["panel"]
    assert "Average of spend per unit; values above 20 cut to it" in made


def test_every_result_can_be_saved_with_every_number_unrounded():
    result = incr.analyze(table(), spec())
    page = read(table(), spec())
    assert "sheet-note" not in {given.get("class") for _, given in page.tags}  # the plan passes
    saved = page.table("report")
    full = result.to_frame(detail="full")
    assert list(saved[0]) == full.columns
    for kept, row in zip(saved, full.to_dicts(), strict=True):
        assert kept == {name: "" if value is None else str(value) for name, value in row.items()}


@pytest.mark.parametrize("trend", [None, "cumulative"])
def test_no_two_rows_of_a_table_and_no_two_saved_files_have_one_name(trend):
    data = moved_table().with_columns(half=pl.col("id") % 16 < 8)
    if trend:
        days = pl.DataFrame({"day": [START + timedelta(days=n) for n in range(4)]})
        data = data.join(days, how="cross").filter(pl.col("day") >= pl.col("at"))
    plan = spec(design=replace(MOVED, uptake_days=None), metrics=[incr.mean("spend")])
    plan = plan.replace(date="day" if trend else None)
    made = incr.dashboard.html(data, plan, by=["country", "half"], trend=trend or ())
    tables = rows(made)
    assert len(tables) > 3 and max(map(len, tables)) > 9
    for names in tables:
        assert len(set(names)) == len(names), names
    saved = [link["download"] for link in Reader(made).links if "download" in link]
    assert len(set(saved)) == len(saved), saved


def test_each_effect_of_an_encouragement_is_named_and_only_the_first_has_a_margin():
    metric = incr.mean("spend", role="guardrail", better="higher", margin_lift=0.5)
    plan = spec(design=replace(MOVED, uptake_days=None), metrics=[metric])
    page = read(moved_table(("new",)), plan, by="country")
    for tab in ("readout", "explore", "report"):
        for said in ("effect of the encouragement", "effect on those it moved", "Uptake"):
            assert said in page.held[tab], (tab, said)
        assert page.held[tab].count("50% relative decrease") == 1
        assert "None" not in page.held[tab]
    primary = plan.replace(metrics=[incr.mean("spend", role="primary", better="higher")])
    head = incr.dashboard.html(moved_table(("new",)), primary).partition("<main")[0]
    assert head.count('class="primary-label"') == 1  # the effect of being assigned
    (split,) = [names for names in rows(page.page) if any("eu" in name for name in names)]
    effects = [metric for metric, _ in split]
    assert effects == sorted(effects, key=effects.index)  # each effect's segments stand together


def test_segments_stand_beside_the_whole_and_one_without_an_arm_is_no_zero():
    even = pl.col("country") == "us"
    data = table().with_columns(spend=pl.when(even).then(pl.col("spend") - 20).otherwise("spend"))
    median = incr.quantile("spend", 0.5, name="median")
    plan = spec(metrics=[incr.mean("spend", better="higher"), median])
    page = read(data, plan, by="country")
    said = page.held["explore"]
    assert re.search(r"us \+1 \[", said) and re.search(r"eu \+10\.0% \[", said), said
    assert "Effects by segment of country: median: a percentile" in page.held["readout"]
    lost = read(table(lost="eu"), spec(), by="country").held["explore"]
    assert "eu – No unit of the arm is here." in lost


def test_the_days_of_six_arms_have_lines_that_differ_and_a_gap_where_there_is_no_effect():
    frame, plan = panel()
    new = frame.filter(pl.col("arm") == "new")
    six = [new.with_columns(arm=pl.lit(f"a{n}"), id=pl.col("id") + N * n) for n in range(6)]
    data = pl.concat([frame.filter(pl.col("arm") == "old"), *six])
    page = read(data, plan.replace(design=None), trend="cumulative")
    absolute = page.page.partition('data-when="slice:all mode:absolute')[2].partition("</table>")[0]
    assert len(set(re.findall(r'<polyline[^>]* stroke="([^"]+)"', absolute))) == 7
    assert "2 of 5 days have no value." in page.held["explore"]


def test_a_conversion_that_nobody_in_control_has_shows_its_lowest_lift_and_each_arms_days():
    frame, plan = panel()
    frame = frame.with_columns(at=START, bought=(pl.col("arm") == "new") & (pl.col("id") % 3 == 0))
    metric = incr.conversion("bought", role="primary", better="higher")
    page = read(frame, plan.replace(metrics=[metric]))
    row = incr.analyze(frame, plan.replace(metrics=[metric])).row()
    assert row.effect is None
    assert f"[{row.effect_lower:+,.1%}, ∞)" in page.held["readout"]
    cumulative = page.held["explore"].partition("Daily")[2]
    assert "Not available" in cumulative  # no day has a lift to draw
    absolute = page.page.partition('data-when="slice:all mode:absolute')[2].partition("</table>")[0]
    assert absolute.count("<polyline") == 2  # the days of both arms are drawn all the same


def test_the_checks_say_whether_the_data_is_in_order_and_when_it_was_not():
    page = read(table(), spec())
    assert "Allocation check passed" in page.said["header"]
    assert "Units without an arm In order 0 units" in page.held["health"]
    first = [["new", "new", "new", "old"][n % 4] for n in range(200)]
    then = [["old", "old", "old", "new"][n % 4] for n in range(200)]
    day = pl.lit(START) + pl.duration(days=pl.col("id") // 50)
    units = table().sort("id").with_columns(arm=pl.Series(first + then), at=day)
    metric = incr.conversion("refunded", role="primary", better="lower")
    looks = spec(metrics=[metric], sequential=incr.Sequential(method="exact"))
    said = read(units, looks).held["health"]
    assert "Of the first 150 Observed share Target share" in said
    assert "old Control 200 24.7% 50.0% 50.0% new Treatment 200 75.3% 50.0% 50.0%" in said


@pytest.mark.parametrize("picks", [{"old": 2988, "new": 3012}, None])
def test_a_merged_list_counts_users_not_pairs(picks):
    frame = table().with_columns(id=pl.col("id") // 2, clicks=pl.col("id") % 3)
    frame = frame.with_columns(
        arm=pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit("old")).otherwise(pl.lit("new"))
    )
    design = incr.Interleaved(first_picks=picks)
    given = {"arm": "arm", "control": "old", "unit": "id", "design": design}
    page = read(frame, incr.Spec(metrics=[incr.mean("clicks")], **given))
    assert "200 users · fixed-horizon" in page.said["header"]
    if picks:
        assert "First picks" in page.held["health"]
        assert "Enrolled units" not in page.held["health"]
    else:
        assert "first_picks=" in page.held["health"]


def test_clusters_that_both_arms_may_hold_are_not_added_up():
    stores = table().with_columns(store=pl.col("id") // 4 % 20, age=pl.col("id") % 7)
    own = incr.Observational(adjust=["age"], cluster="store")  # each store has both arms
    page = read(stores, spec(design=own, metrics=[incr.mean("spend")]))
    assert "clusters" not in page.said["header"]
    assert ("details", {"id": "cautions"}) in page.tags  # closed, until the Readout's link opens it
    assert "cautions" in [given.get("data-open") for _, given in page.tags]
    assert "new Treatment 20 – old Control 20 –" in page.held["health"]
    assert "50.0%" not in page.held["health"]
    pairs = stores.with_columns(store=pl.col("arm") + (pl.col("id") // 4 % 20).cast(pl.String))
    drawn = spec(design=incr.Randomized(cluster="store"), metrics=[incr.mean("spend")])
    assert " 40 clusters ·" in read(pairs, drawn).said["header"]


def test_a_statistic_of_your_own_is_reported_as_it_is():
    windy = incr.custom("spend", lambda new, old: {"estimate": 1.0, "reason": "too windy"})
    shown = everything(read(table(), spec(metrics=[windy])))
    assert "Reported" in shown
    assert "too windy" in shown
    tested = incr.custom("spend", lambda new, old: {"estimate": 1.0, "p_value": 0.5}, name="own")
    shown = everything(read(table(), spec(metrics=[tested])))
    assert "p-value 0.5" in shown
    assert "None" not in shown
    assert "Tested" not in shown


def test_the_page_says_when_the_plan_was_saved_or_that_nothing_shows_it(tmp_path):
    assert "Plan saved Not known" in everything(read(table(), spec()))
    for by in (None, "country"):
        spec(by=by).save(tmp_path / "plan")
        plan = incr.load(tmp_path / "plan")
        assert f"Plan saved {plan.saved}" in everything(read(table(), plan))


def test_results_alone_are_drawn_and_the_page_says_what_it_lacks():
    whole, split = (incr.analyze(table(), spec(by=by)) for by in (None, "country"))
    page = read([split, whole])
    alone = read(table(), spec(), by="country")
    lacks = "Not on this page"
    assert page.held["readout"].partition(lacks)[0] == alone.held["readout"].partition(lacks)[0]
    assert page.held["explore"] == alone.held["explore"]
    assert "Effects by day: only results were given" in everything(page)
    only = incr.dashboard.html([split], title="Checkout")
    assert "Checkout ✓ Allocation check passed" in Reader(only).said["header"]
    assert 'id="view-explore"' in only
    assert 'id="view-readout"' not in only
    assert 'id="view-report"' not in only


def test_every_metric_that_can_be_clicked_opens_rows_that_say_whose_they_are():
    few = incr.analyze(table(), spec(metrics=spec().metrics[:1]))
    page = read([few, incr.analyze(table(), spec(by="country"))])
    clicked = {
        given["data-metric"]
        for tag, given in page.tags
        if tag == "button" and "data-metric" in given
    }
    opened = {
        given["data-metric"]
        for tag, given in page.tags
        if tag == "section" and "data-metric" in given
    }
    assert clicked == opened == {"spend", "refunded"}
    assert "eu · new" in page.held["panel"] and "us · new" in page.held["panel"]
    assert {row["segment"] for row in page.table("by country")} == {"eu", "us"}
    some = table().with_columns(country=pl.when(pl.col("id") >= 80).then("country"))
    panel = read(incr.analyze(some, spec(by="country"))).held["panel"]
    assert "(missing)" in panel and "__null__" not in panel


def test_a_result_by_segment_and_day_is_drawn_without_the_one_by_segment():
    frame, plan = panel()
    whole, days = incr.analyze(frame, plan), incr.analyze(frame, plan, by="country", trend="daily")
    shown = read([whole, days]).held["explore"]
    assert "Trajectory" in shown and "eu" in shown


# From a warehouse


@pytest.mark.integration
def test_a_warehouse_gives_the_page_its_table_would():
    metrics = [incr.mean("spend", role="primary", better="higher")]
    plan = incr.Spec(control="old", design=HALVES, metrics=metrics, alpha=0.1)
    page = read(logged(table()), plan, by="country")
    alone = read(table(), spec(metrics=metrics, alpha=0.1), by="country")
    assert "90% CI" in page.said["header"]
    # the log adds its own tabs and notes; the readout must still say the same
    shown = page.held["readout"].partition("Not on this page")[0].strip()
    assert shown == alone.held["readout"].partition("Not on this page")[0].strip()
    # The log has days, whose own cautions Health lists after its checks, each once.
    assert page.held["health"].count("fewer than 50 units on 2025-03-01") == 1
    assert "2025-03-01. 2 results" in page.held["health"]
    checks = [one.held["health"].partition("Results needing")[0] for one in (page, alone)]
    assert checks[0].strip() == checks[1].strip()
    assert "Time series" in page.held["explore"]
    boxes = [given.get("data-set") for _, given in page.tags]
    assert "days:completed" in boxes  # a log has its windows on the measures
    back = incr.conversion("back")  # on day 1 or later, which is never complete
    left = read(logged(table()), plan.replace(metrics=[*metrics, back]), trend="completed")
    assert "Trajectory" in left.held["explore"]
    # A trigger changes who is compared, and not whose arms are shown by day: everyone assigned.
    log = logged(table())
    fires = incr.measure.occurred(log.measures["spend"].events, where=_.amount > 10)
    health = [read(one, plan).held["health"] for one in (replace(log, trigger=fires), log)]
    assert "Days read: Spend" in health[0]  # by the name the page gives it, not the code's
    picked, every = (
        said.partition("Allocation over time")[2].partition("Other checks")[0] for said in health
    )
    assert "50.0%" in picked and picked == every
    assert "Effects by day, completed: back" in left.held["readout"]
    unnamed = table().with_columns(arm=pl.when(pl.col("id") > 2).then("arm"))
    warned = read(logged(unnamed, conflicting="skip"), plan, parts=["explore", "health"])
    assert "Look into: Units without an arm" in warned.said["header"]
    assert "Units without an arm Look into it 3 units" in warned.held["health"]


@pytest.mark.integration
def test_the_days_are_counted_without_reading_a_measure_the_plan_does_not_use():
    log = logged(table())
    con = log.table.get_backend()
    con.create_table("visits", con.table("orders"))
    seen = incr.measure.occurred(incr.measure.Events(con.table("visits"), time="at"), days=1)
    log = replace(log, measures={**log.measures, "seen": seen})
    con.drop_table("visits")
    plan = incr.Spec(control="old", design=HALVES, metrics=[incr.mean("spend")])
    assert "Allocation over time" in read(log, plan).held["health"]


# What it holds


def test_a_label_can_put_nothing_into_the_page():
    data = table().with_columns(
        pl.col("arm").replace({"new": HOSTILE}), (pl.col("country") + HOSTILE).alias(HOSTILE)
    )
    metric = incr.mean("spend", name=f"=spend{HOSTILE}", role="primary", better="higher")
    given = {"title": HOSTILE, "about": {HOSTILE: HOSTILE}, "symbols": {metric.name: HOSTILE}}
    made = incr.dashboard.html(data, spec(metrics=[metric], design=None), by=HOSTILE, **given)
    tags = Reader(made).tags
    assert [tag for tag, _ in tags].count("script") == 1
    assert not [tag for tag, _ in tags if tag == "img"]
    # the report's own Print button is the only event handler on the page
    assert {n for _, given in tags for n in given if n.startswith("on")} <= {"onclick"}
    assert Reader(made).table("report")[0]["metric"] == f"'=spend{HOSTILE}"
    framed = incr.dashboard.show(data, spec(metrics=[metric], design=None), **given)._repr_html_()
    ((tag, held),) = Reader(framed).tags
    assert tag == "iframe"
    assert held["srcdoc"].startswith("<!doctype html>") and held["srcdoc"].endswith("</html>\n")


def test_a_notebook_shows_the_table_of_any_reading():
    frame, plan = panel()
    frame = frame.with_columns(waited=pl.col("spend") * 100)
    whole, split, days = (
        incr.dashboard.table(one)._repr_html_()
        for one in (
            incr.analyze(table(), spec()),
            incr.analyze(table(), spec(), by="country"),
            incr.analyze(
                frame, plan.replace(metrics=[*plan.metrics, incr.mean("waited")]), trend="daily"
            ),
        )
    )
    assert "[+7.9%, +12.2%]" in whole and "caution" not in whole
    assert "see result.notes" in days  # few units on a day
    assert {name[-1] for name in rows(split)[0]} == {"us", "eu"}
    # A row for each metric, in its own units.
    assert [name[0] for name in rows(days)[0]] == ["Spend", "Waited"]
    assert days.count("<polyline") == 2
    moved = moved_table(("new",)).join(
        pl.DataFrame({"day": [START + timedelta(days=n) for n in range(4, 8)]}), how="cross"
    )
    plan = spec(design=replace(MOVED, uptake_days=None), metrics=[incr.mean("spend")], date="day")
    effects = incr.dashboard.table(incr.analyze(moved, plan, trend="cumulative"))._repr_html_()
    assert [name[1] for name in rows(effects)[0]] == [
        "All units", "All units, effect of the encouragement", "All units, effect on those it moved",
    ]  # fmt: skip
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.dashboard.table(incr.analyze(table(), spec()), symbols={"sales": "$"})
    assert refused.value.field == "symbols"


def test_the_page_fetches_nothing(tmp_path):
    path = tmp_path / "checkout.html"
    assert incr.dashboard.html(table(), spec(), path, by="country") is None
    made = path.read_text(encoding="utf-8")
    # the drawings' namespace is a name, not a fetch
    assert not re.search(
        r"https?:(?!//www\.w3\.org)|url\(|@import", re.sub(r"base64,[^\"]*", "", made)
    )
    for tag, given in Reader(made).tags:
        assert tag not in ("link", "img", "iframe", "object")
        assert "src" not in given
        assert unquote(given.get("href", "#")).startswith(("#", "data:text/csv"))


def test_a_style_of_your_own_comes_last_and_cannot_end_the_style():
    made = incr.dashboard.html(table(), spec(), css=":root{--text:#123}</style><b>")
    assert made.index("--text:#123") > made.index("--text: ")
    assert "</style><b>" not in made


@pytest.mark.parametrize(
    ("given", "code", "field"),
    [
        ({"symbols": {"sales": "$"}}, "invalid_option", "symbols"),
        ({"symbols": {"spend": " "}}, "invalid_option", "symbols"),
        ({"data": table(), "spec": spec(), "trend": "weekly"}, "invalid_option", "trend"),
        ({"data": "result", "spec": spec()}, "conflicting_option", "spec"),
        ({"data": "result", "by": "country"}, "conflicting_option", "by"),
        ({"data": "result", "trend": "completed"}, "conflicting_option", "trend"),
        ({"parts": ["summary"]}, "invalid_option", "parts"),
        ({"parts": []}, "invalid_option", "parts"),
        ({"parts": "segments"}, "invalid_option", "parts"),
        ({"data": table(), "spec": spec(), "parts": "days"}, "invalid_option", "parts"),
        (
            {"data": table(), "spec": spec(), "by": "country", "parts": "readout"},
            "conflicting_option",
            "parts",
        ),
        (
            {"data": table(), "spec": spec(), "trend": "daily", "parts": "readout"},
            "conflicting_option",
            "parts",
        ),
        ({"interactions": "not a scan"}, "invalid_option", "interactions"),
        ({"interactions": "a scan", "parts": "readout"}, "conflicting_option", "parts"),
        ({"data": "twice"}, "invalid_option", "data"),
        ({"data": "others"}, "invalid_option", "data"),
        ({"data": table().drop("spend"), "spec": spec()}, "unknown_column", "metrics"),
    ],
)
def test_a_call_that_cannot_be_honoured_says_the_way_on(given, code, field):
    result = incr.analyze(table(), spec())
    other = incr.analyze(table(), spec(metrics=[incr.mean("spend", cap=10.0)], by="country"))
    named = {"result": result, "twice": [result, result], "others": [result, other]}
    data = given.pop("data", result)
    with pytest.raises(incr.IncrementError) as refused:
        incr.dashboard.show(named.get(data, data) if isinstance(data, str) else data, **given)
    assert (refused.value.code, refused.value.field) == (code, field)
    assert refused.value.route


def test_only_the_tabs_that_are_named_are_shown_and_arm_sizes_that_do_not_fit_are_said_anyway():
    plan = spec()
    made = incr.dashboard.html(table(), plan, by="country", parts=["readout", "explore"])
    for name in TABS:
        assert (f'id="view-{name}"' in made) == (name in ("readout", "explore")), name
    uneven = table().filter(pl.col("arm").eq("old") | (pl.col("id") % 4 == 2))
    shown = read(uneven, plan, parts=["readout"])
    assert "Allocation mismatch" in shown.said["header"]
    assert not [given for _, given in shown.tags if "tab:health" in given.get("data-set", "")]


def test_nothing_is_read_by_segment_or_day_for_a_page_that_does_not_show_it(monkeypatch):
    asked, analyze = [], incr.analyze

    def counted(data: object, plan: incr.Spec) -> incr.Result:
        asked.append((plan.by, plan.trend))
        return analyze(data, plan)

    frame, plan = panel()
    monkeypatch.setattr(incr, "analyze", counted)
    page = read(frame, plan.replace(by="country", trend="daily"), parts=["readout", "report"])
    assert asked == [(None, None)]
    assert "Effects by" not in page.held["readout"]


@pytest.mark.parametrize(
    ("days", "within", "own"), [(None, None, False), (2, None, True), (None, 2, True)]
)
def test_completed_days_are_a_view_of_their_own_only_where_a_window_leaves_units_out(
    days, within, own
):
    frame, plan = panel()
    plan = plan.replace(metrics=[incr.mean("spend", days=days)])
    if within:
        frame = frame.with_columns(took=(pl.col("arm") == "new") & (pl.col("id") % 8 < 4))
        plan = plan.replace(design=incr.Encouragement(uptake="took", uptake_days=within))
    page = incr.dashboard.html(frame, plan)
    assert ("Completed windows only" in page) == own
    assert "Daily" in page and "Effects by day, completed" not in page
    named = incr.dashboard.html(frame, plan, trend=["daily", "completed"])
    assert "Completed windows" in named and "Cumulative" not in named


def test_completed_days_that_cannot_be_are_said_only_when_they_were_asked_for():
    frame, plan = panel()
    frame = frame.with_columns(took=(pl.col("arm") == "new") & (pl.col("id") % 8 < 4))
    anytime = plan.replace(design=incr.Encouragement(uptake="took"))
    middle = plan.replace(metrics=[*plan.metrics, incr.quantile("spend", 0.5, name="median")])
    every = ["cumulative", "daily", "completed"]
    for one in (anytime, middle):
        assert "Effects by day, completed" not in incr.dashboard.html(frame, one)
        assert "Effects by day, completed" in incr.dashboard.html(frame, one, trend=every)


def test_a_reader_is_told_that_no_day_and_no_early_look_decides():
    page = incr.dashboard.html(*panel())
    assert "The results hold for one look" in page
    assert "For watching only" in page
    looks = incr.Sequential(method="asymptotic", expected_units=400)
    assert "for one look" not in incr.dashboard.html(table(), spec(sequential=looks))
    second = [incr.mean("spend", name=name, role="secondary") for name in ("one", "two")]
    several = incr.dashboard.html(table(), spec(metrics=[*spec().metrics, *second], fdr=0.07))
    assert "at most 7% of those called different" in several
    assert "called different" not in page


def test_no_trend_asked_leaves_the_days_out_and_the_page_says_why():
    shown = read(*panel(), by="country", parts=["explore"]).held["explore"]
    assert "Cumulative" in shown and "Daily" in shown
    page = read(*panel(), by="country", trend=[], parts=["explore", "health"]).held
    body, _, said = page["explore"].partition("Not on this page")
    assert "Cumulative" not in body and "Daily" not in body
    assert "Effects by day" in said and "no trend was asked for" in said


def test_a_view_that_was_refused_is_named_also_without_the_readout():
    page = read(*panel(), by=["country", "city"], parts=["explore", "health"])
    for tab in ("explore", "health"):
        said = page.held[tab].partition("Not on this page")[2]
        assert "Effects by segment of city" in said, tab
        assert "Effects by segment of city and by day, daily" in said, tab


@pytest.mark.parametrize(
    ("form", "value", "shown"),
    [
        (text.PERCENT, 0.0561, "+5.6%"),
        (text.PERCENT, -0.0004, "−0.04%"),  # rounded it would read as no change
        (text.PERCENT, 0.0, "0.0%"),
        (text.PERCENT, 12.5, "+1,250.0%"),
        (text.POINTS, -0.0009, "−0.09\u00a0pp"),
        (text.PLAIN, 1234.5678, "+1,235"),
        (text.PLAIN, 0.000012345, "+1.23e-05"),
        (text.PLAIN, 1e300, "+1e+300"),
        (text.of_symbol("€"), 3.456, "+€3.46"),
        (text.of_symbol("ms"), 543.068, "+543.1\u00a0ms"),
        (text.of_symbol("%"), 0.5, "+50.0%"),
        (text.PLAIN, None, "–"),
    ],
)
def test_a_number_is_rounded_but_never_to_nothing(form, value, shown):
    assert form.text(value, signed=True) == shown


@pytest.mark.parametrize(
    ("level", "shown"),
    [(0.95, "95%"), (1 - 0.05 / 3, "98.33%"), (0.99999999, "99.999999%"), (1.0, "100%")],
)
def test_a_confidence_never_reads_as_certain(level, shown):
    assert text.confidence(level) == shown


CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


@pytest.mark.integration
def test_a_phone_shows_the_page_without_scrolling_sideways(tmp_path):
    names = ("chromium", "google-chrome", "chrome-headless-shell")
    browser = next(
        filter(None, map(shutil.which, names)), CHROME if Path(CHROME).exists() else None
    )
    if browser is None:
        pytest.skip("no browser is installed")
    made = incr.dashboard.html(*panel(), by="country")
    wide = "(({scrollWidth, clientWidth}) => scrollWidth - clientWidth)(document.documentElement)"
    seen = f"<script>document.title={wide}</script></body>"
    (tmp_path / "page.html").write_text(made.replace("</body>", seen), encoding="utf-8")
    ran = subprocess.run(
        [browser, "--headless", "--no-sandbox", "--window-size=500,900",
         f"--user-data-dir={tmp_path / 'user'}", "--dump-dom", (tmp_path / "page.html").as_uri()],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    if "<title>" not in ran.stdout:
        pytest.skip(f"the browser did not start: {ran.stderr[-200:]}")
    assert "<title>0</title>" in ran.stdout
