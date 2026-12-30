"""The page of an experiment: what it says and what it holds, not how it is marked up."""

import csv
import io
import re
import shutil
import subprocess
from base64 import b64decode
from dataclasses import replace
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import polars as pl
import pytest
from ibis import _

import increment as incr
from increment.dashboard import charts, text

from .warehouse_support import connect

HALVES = incr.Randomized(allocation={"old": 0.5, "new": 0.5}, scheme="independent")
START = date(2025, 3, 1)
N = 400


def table(*, new: float = 1.1, refunds: int = 10, lost: str = "") -> pl.DataFrame:
    """200 units an arm: spend averages 10 under the old way and ten times `new` under the new."""
    spend = [(9.0, 11.0)[at % 2] * (new if at % 4 > 1 else 1.0) for at in range(N)]
    frame = pl.DataFrame(
        {
            "id": range(N),
            "arm": ["old", "old", "new", "new"] * (N // 4),
            "spend": spend,
            "refunded": [at // 4 < (refunds if at % 4 > 1 else 10) // 2 for at in range(N)],
            "country": [("us", "eu")[at // 4 % 2] for at in range(N)],
            "at": [START + timedelta(days=at // 100) for at in range(N)],
        }
    )
    return frame.filter(~((pl.col("country") == lost) & (pl.col("arm") == "new")))


def spec(**changes: object) -> incr.Spec:
    given = {
        "arm": "arm",
        "control": "old",
        "unit": "id",
        "exposed": "at",
        "design": HALVES,
        "metrics": [
            incr.mean("spend", role="primary", better="higher"),
            incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.08),
        ],
    }
    return incr.Spec(**given | changes)


def panel(days: int = 5) -> tuple[pl.DataFrame, incr.Spec]:
    """A row per unit and day, spend every day; the new arm enters two days after the old.

    After five days the old arm has spent 50 a unit and the new one 33.
    """
    frame = table().with_columns(
        at=pl.when(pl.col("arm") == "new").then(START + timedelta(days=2)).otherwise(START)
    )
    frame = frame.join(
        pl.DataFrame({"day": [START + timedelta(days=n) for n in range(days)]}), how="cross"
    )
    return frame, spec(date="day", metrics=[incr.mean("spend", role="primary", better="higher")])


class Reader(HTMLParser):
    """The text of a page by section, its links, and every tag with its attributes."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.said: dict[str, str] = {}
        self.links: list[dict] = []
        self.tags: list[tuple[str, dict]] = []
        self.section, self.skipped = "header", None
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        given = dict(attrs)
        self.tags.append((tag, given))
        self.section = given["id"] if tag == "section" and "id" in given else self.section
        self.skipped = tag if tag in ("style", "script") else self.skipped
        self.links += [given] if tag == "a" else []

    def handle_endtag(self, tag: str) -> None:
        self.skipped = None if tag == self.skipped else self.skipped

    def handle_data(self, data: str) -> None:
        if self.skipped is None:
            held = f"{self.said.get(self.section, '')} {data}"
            self.said[self.section] = re.sub(r"\s+", " ", held)

    def dots(self) -> list[dict[str, list[str]]]:
        """The heights of the dots of each drawing over days, by the class of their line."""
        found = []
        for tag, given in self.tags:
            if tag == "svg":
                found.append({} if given["class"] == "days" else None)
            elif tag == "circle" and found[-1] is not None:
                found[-1].setdefault(given["class"], []).append(given["cy"])
        return [one for one in found if one is not None]

    def table(self, name: str) -> list[dict]:
        """The rows of a table the page offers to save."""
        link = next(link for link in self.links if link.get("download") == f"{name}.csv")
        data = b64decode(link["href"].partition("base64,")[2]).decode()
        return list(csv.DictReader(io.StringIO(data)))


def read(data: object, plan: incr.Spec | None = None, **options: object) -> Reader:
    return Reader(incr.dashboard.html(data, plan, **options))


# What it says


@pytest.mark.parametrize(
    ("data", "changes", "said"),
    [
        (
            table(),
            {},
            ["passes the plan", "spend +10.0% +7.9% to +12.2% (95% interval) Better"],
        ),
        (
            table(new=1.0),
            {},
            ["does not pass the plan", "A primary is not shown to differ", "Inconclusive"],
        ),
        (
            table(refunds=60),
            {},
            ["does not pass the plan", "refunded +25.00 pp", "more is lost than the plan allows"],
        ),
        (table(new=0.9), {}, ["does not pass the plan", "spend −10.0%", "Worse"]),
        (
            table().filter(pl.col("arm").eq("old") | (pl.col("id") % 4 == 2)),
            {},
            ["does not pass the plan", "Arm sizes. The arm sizes do not fit the planned shares"],
        ),
        (
            table().with_columns(spend=5.0),
            {},
            ["The plan gives no decision", "No estimate", "values are all the same"],
        ),
        (table(), {"metrics": [incr.mean("spend")]}, ["No metric is declared primary"]),
    ],
)
def test_the_answer_comes_first_in_plain_words(data, changes, said):
    page = read(data, spec(**changes))
    assert next(iter(page.said.items()))[0] == "header"
    assert list(page.said)[1] == "answer"
    for one in said:
        assert one in page.said["answer"], page.said["answer"]


@pytest.mark.parametrize("role", ["primary", "guardrail", "secondary", None])
def test_a_verdict_on_a_long_term_metric_says_that_it_rests_on_a_prediction(role):
    index = incr.surrogate.scored("spend", outcome="ltv")
    margin = {"margin_lift": 0.05} if role == "guardrail" else {}
    long_term = incr.long_term(index, role=role, better="higher", **margin)
    metrics = [*spec().metrics, long_term]
    sentence = incr.explain("verdict_on_prediction")

    page = read(table(), spec(metrics=metrics))
    printed = " ".join(str(incr.analyze(table(), spec(metrics=metrics))).split())

    assert (sentence in page.said["answer"]) is (role in ("primary", "guardrail"))
    assert (sentence in printed) is (role in ("primary", "guardrail"))


def test_an_open_result_is_no_harm_when_the_arm_sizes_were_not_checked():
    page = read(table(new=1.0), spec(design=incr.Randomized()))
    assert incr.explain("allocation_not_declared") in page.said["answer"]
    classes = {given.get("class") for _, given in page.tags}
    assert "verdict open" in classes
    assert "verdict bad" not in classes
    worse = read(table(new=0.9), spec(design=incr.Randomized()))
    assert "verdict bad" in {given.get("class") for _, given in worse.tags}


def test_each_of_several_arms_has_its_verdict_and_those_that_pass_come_first():
    dear = table(refunds=60).filter(pl.col("arm") == "new").with_columns(arm=pl.lit("dear"))
    fine = table().with_columns(arm=pl.col("arm").replace("new", "fine"))
    shares = incr.Randomized(allocation=dict.fromkeys(("old", "dear", "fine"), 1))
    page = read(pl.concat([dear, fine]), spec(design=shares, unit=None))
    said = page.said["answer"]
    parts = [
        "fine passes the plan.",
        "dear does not pass the plan.",
        incr.explain("guardrail_worse"),
    ]
    parts += ["as a whole does not pass the plan.", "spend, fine", "spend, dear", "refunded, dear"]
    assert all(part in said for part in parts), said
    assert sorted(parts, key=said.index) == parts
    result = incr.analyze(table(refunds=60), spec())
    alone = read(replace(result, decision=replace(result.decision, arms={}))).said["answer"]
    assert "Worse The whole interval lies beyond the margin" in alone


def test_at_a_look_neither_an_arm_nor_the_whole_is_told_as_final():
    lost = table(refunds=60).filter(pl.col("arm") == "new")
    lost = lost.with_columns(arm=pl.lit("dear"), id=pl.col("id") + N)
    shares = incr.Randomized(allocation=dict.fromkeys(("old", "dear", "new"), 1))
    refunded = incr.conversion("refunded", role="primary", better="lower")
    plan = incr.Sequential(method="exact")
    looks = spec(design=shares, metrics=[refunded], sequential=plan)
    said = read(pl.concat([table(), lost]), looks).said["answer"]
    assert "as a whole does not pass the plan yet." in said
    assert "not pass the plan." not in said


def test_a_margin_is_named_only_beside_a_row_that_was_tested_against_it():
    took = table(new=0.97).with_columns(took=(pl.col("arm") == "new") & (pl.col("id") % 8 < 4))
    metric = incr.mean("spend", role="guardrail", better="higher", margin_lift=0.5)
    moved = incr.Encouragement(uptake="took", exclusion="it says nothing else")
    said = read(took, spec(design=moved, metrics=[metric])).said["results"]
    assert re.search(
        r"on those it moved; higher is better .* The whole interval lies on the bad", said
    )
    assert "beyond the margin" not in said
    assert said.count("Tested above its margin") == 1
    below = table(new=0.9).with_columns(spend=pl.col("spend") - 12)  # so there is no lift to test
    said = read(below, spec(metrics=[metric])).said["results"]
    assert "The whole interval lies on the bad side" in said


@pytest.mark.parametrize("picks", [{"old": 2988, "new": 3012}, None])
def test_a_merged_list_counts_users_not_pairs(picks):
    frame = table().with_columns(id=pl.col("id") // 2, clicks=pl.col("id") % 3)
    frame = frame.with_columns(
        arm=pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit("old")).otherwise(pl.lit("new"))
    )
    design = incr.Interleaved(first_picks=picks)
    given = {"arm": "arm", "control": "old", "unit": "id", "design": design}
    page = read(frame, incr.Spec(metrics=[incr.mean("clicks")], **given))
    assert "new against old · 200 users" in page.said["header"]
    if picks:
        assert "First picks" in page.said["checks"] and "Units Share" not in page.said["checks"]


def test_the_results_name_the_arms_values_the_margin_and_the_test():
    page = read(table(), spec(), symbols={"spend": "$"}, title="Checkout", about={"Owner": "Ann"})
    results = page.said["results"]
    assert "$10.00 $11.00 +10.0%" in results
    assert "may rise by at most 8.00 pp" in results
    assert "Within margin Any loss is within its margin. That is no proof of a gain." in results
    assert "at 95%" in results and "at 90%" in results  # two levels, so each is said
    assert "either side of no change" in results
    assert "Checkout" in page.said["header"]
    assert "new against old · 400 units · entered 2025-03-01 to 2025-03-04" in page.said["header"]
    assert "Owner Ann" in page.said["about"]


def test_every_result_can_be_saved_with_every_number_unrounded():
    result = incr.analyze(table(), spec())
    saved = read(table(), spec()).table("results")
    full = result.to_frame(detail="full")
    assert list(saved[0]) == full.columns
    for kept, row in zip(saved, full.to_dicts(), strict=True):
        assert kept == {name: "" if value is None else str(value) for name, value in row.items()}


def test_segments_stand_under_all_units_and_one_without_an_arm_is_no_zero():
    page = read(table(lost="eu"), spec(), by="country")
    said = page.said["segments"]
    assert "By country" in said
    assert "All units $" not in said
    assert re.search(r"All units 10 11 \+10.0%", said)
    assert re.search(r"eu – – – – Unavailable No unit of the arm is here", said)
    assert re.search(r"us 10 11 \+10.0%", said)
    assert "leads to test, not as findings" in said


def moved_table(arms: tuple[str, ...] = ("new", "dear")) -> pl.DataFrame:
    """The arms beside the old one, in each of which half took up."""
    old = table().filter(pl.col("arm") == "old")
    new = table(new=0.9).filter(pl.col("arm") == "new")
    others = [
        new.with_columns(arm=pl.lit(arm), id=pl.col("id") + N * at) for at, arm in enumerate(arms)
    ]
    return pl.concat([old, *others]).with_columns(
        took=(pl.col("arm") != "old") & (pl.col("id") % 8 < 4)
    )


MOVED = incr.Encouragement(uptake="took", exclusion="it says nothing else", uptake_days=2)


def blocks(page: str) -> list[tuple[str, list[str]]]:
    """The names of what stands under each heading: the drawings, or the rows of a table with the
    arm where that has a column of its own."""
    found, plain = [], lambda markup: " ".join(re.sub("<[^>]+>", " ", markup).split())
    for under in re.split("<h[234]>", page.partition("</head>")[2]):
        name = plain(under.partition("</h")[0])
        found.append(
            (name, [plain(one) for one in re.findall("<figcaption><strong>(.*?)</strong>", under)])
        )
        for rows in re.findall("<tbody>(.*?)</tbody>", under):
            row = '<tr><th scope="row">(.*?)</th>(?:<td data-name="Arm">(.*?)</td>)?'
            found.append((name, [plain(" ".join(one)) for one in re.findall(row, rows)]))
    return found


@pytest.mark.parametrize("trend", [None, "cumulative"])
def test_no_two_rows_drawings_or_tables_have_one_name(trend):
    data = moved_table()
    if trend:
        days = pl.DataFrame({"day": [START + timedelta(days=n) for n in range(8)]})
        data = data.join(days, how="cross").filter(pl.col("day") >= pl.col("at"))
    plan = spec(
        design=replace(MOVED, uptake_days=2 if trend else None), date="day" if trend else None
    )
    readings = [plan] if not trend else []
    readings += [plan.replace(by=by, trend=trend) for by in ("country", "half")]
    data = data.with_columns(half=pl.col("id") % 16 < 8)
    page = incr.dashboard.html([incr.analyze(data, one) for one in readings])
    for name, inside in blocks(page):
        assert len(set(inside)) == len(inside), (name, inside)
    section = page.partition('id="days"' if trend else 'id="segments"')[2].partition("</section>")[
        0
    ]
    for part in re.split("<h3>By ", section):
        heads = re.findall("<h3>(.*?)</h3>" if trend else "<h4>(.*?)</h4>", part)
        assert len(set(heads)) == len(heads), heads
    saved = [link.get("download") for link in Reader(page).links if link.get("download")]
    assert len(set(saved)) == len(saved), saved


def test_each_effect_of_an_encouragement_is_named_wherever_it_stands():
    metric = incr.mean("spend", role="primary", better="higher")
    page = read(
        moved_table(("new",)),
        spec(design=replace(MOVED, uptake_days=None), metrics=[metric]),
        by="country",
    )
    for part in ("answer", "results", "segments"):
        assert "effect of the encouragement" in page.said[part], part
    said = page.said["segments"]
    assert "spend, effect on those it moved" in said
    kept = incr.mean("spend", role="guardrail", better="higher", margin_lift=0.5)
    kept = spec(design=replace(MOVED, uptake_days=None), metrics=[kept])
    harm = "Harm: the whole interval of spend, effect on those it moved, lies"
    assert harm in read(moved_table(("new",)), kept).said["answer"]


def test_harm_names_the_arm_it_was_done_in():
    worse = moved_table().with_columns(
        spend=pl.when(pl.col("arm") == "new").then(pl.col("spend") * 1.3).otherwise("spend")
    )
    metric = incr.mean("spend", role="secondary", better="higher")
    plan = spec(design=None, metrics=[metric], alternative="greater")
    said = read(worse, plan).said["answer"]
    assert "Harm: the whole interval of spend, dear, lies" in said


def test_a_difference_is_told_from_a_lift_beside_it():
    even = pl.col("country") == "us"
    data = table().with_columns(spend=pl.when(even).then(pl.col("spend") - 20).otherwise("spend"))
    metric = incr.mean("spend", better="higher")
    said = read(data, spec(metrics=[metric]), by="country").said["segments"]
    assert re.search(r"us −10 −9 \+1 difference", said), said
    assert re.search(r"eu 10 11 \+10.0% ", said)
    assert "effect in the metric's units differs between segments" in said
    assert "that the lift differs" in read(table(), spec(), by="country").said["segments"]


def test_the_days_of_each_arm_and_those_on_another_scale_are_told():
    frame, plan = panel()
    dear = frame.filter(pl.col("arm") == "new").with_columns(
        arm=pl.lit("dear"), id=pl.col("id") + N, at=pl.lit(START + timedelta(days=1))
    )
    shares = incr.Randomized(allocation=dict.fromkeys(("old", "new", "dear"), 1))
    three = pl.concat([frame, dear]).with_columns(
        spend=pl.when(pl.col("day") == START + timedelta(days=4))
        .then(-pl.col("spend") * 9)
        .otherwise("spend")
    )
    said = read(three, plan.replace(design=shares), trend="daily").said["days"]
    assert "new: 2 of 5." in said
    assert "dear: 1 of 5." in said
    assert "whose effect only the table has: dear: 1 of 5. new: 1 of 5." in said
    assert "(difference)" in said


def test_six_arms_have_lines_that_differ():
    frame, plan = panel()
    arms = [f"a{n}" for n in range(6)]
    new = frame.filter(pl.col("arm") == "new")
    six = [
        new.with_columns(arm=pl.lit(arm), id=pl.col("id") + N * at) for at, arm in enumerate(arms)
    ]
    data = pl.concat([frame.filter(pl.col("arm") == "old"), *six])
    page = read(data, plan.replace(design=None), trend="cumulative")
    keys = [given["class"] for tag, given in page.tags if "key" in given.get("class", "").split()]
    assert len(set(keys)) == 7


def test_several_columns_are_split_each_by_itself_and_a_metric_without_segments_is_named():
    long_term = incr.long_term(incr.surrogate.scored("spend", outcome="ltv"))
    plan = spec(metrics=[*spec().metrics, incr.quantile("spend", 0.5, name="median"), long_term])
    data = table().with_columns(half=pl.col("id") < N // 2)
    page = read(data, plan, by=["country", "half"])
    assert "By country" in page.said["segments"]
    assert "By half" in page.said["segments"]
    assert any("by an index of spend" in said for said in page.said.values())
    assert "median" not in page.said["segments"]
    assert "Effects by segment of half: median" in page.said["about"]
    assert "Effects by day, cumulative: no date= was given" in page.said["about"]


def test_days_are_drawn_with_a_gap_for_a_day_without_an_effect():
    page = read(*panel())
    said = page.said["days"]
    assert "nothing is concluded from a day" in said
    assert "Everything up to each day spend 2025-03-05: −34.0%" in said
    assert "Days without an effect: 2 of 5. No unit of the arm is here" in said
    assert "2025-03-02 20 – – –" in said
    rows = page.table("by day, daily")
    assert [row["effect"] == "" for row in rows] == [True, True, False, False, False]
    drawn = page.dots()
    assert len(drawn[0]["arm1"]) == 3  # the effect, on the days that have one
    assert len(drawn[1]["control"]) == 5  # each arm's value
    assert not set(drawn[1]["control"]) & set(drawn[1]["arm1"])
    corrected = panel()[1].replace(segment_correction="fdr")
    assert read(panel()[0], corrected, by="country").said["days"] == said
    for later in (
        read(panel()[0], panel()[1].replace(trend="completed")),
        read(*panel(), trend="completed"),
    ):
        assert "units whose window is over" in later.said["days"]
        assert "Each day by itself" not in later.said["days"]
    back = incr.retention("spend", (1, 3), role="primary", better="higher")  # not of one day
    left = read(panel()[0], panel()[1].replace(metrics=[back]), trend=("daily", "cumulative"))
    assert "Everything up to each day" in left.said["days"]
    assert "Effects by day, daily: " in left.said["about"]


def test_the_checks_say_whether_the_data_is_in_order():
    page = read(table(), spec())
    said = page.said["checks"]
    assert incr.explain("consistent") in said
    assert "new 200 50.0% 50.0%" in said
    assert "Units without an arm In order. 0 units" in said
    assert [row["units_so_far"] for row in page.table("Arm sizes by day")][-2:] == ["200", "200"]
    unplanned = read(table(), spec(design=None, exposed=None))
    assert "The arm sizes were not checked. The design does not say" in unplanned.said["checks"]
    assert "Arm sizes by day: no exposed= was given" in unplanned.said["about"]


def test_arms_that_fit_in_all_and_did_not_at_first_say_when():
    first = [["new", "new", "new", "old"][n % 4] for n in range(200)]
    then = [["old", "old", "old", "new"][n % 4] for n in range(200)]
    units = (
        table()
        .sort("id")
        .with_columns(
            arm=pl.Series(first + then), at=pl.lit(START) + pl.duration(days=pl.col("id") // 50)
        )
    )
    metric = incr.conversion("refunded", role="primary", better="lower")
    page = read(units, spec(metrics=[metric], sequential=incr.Sequential(method="exact")))
    plain = "of the first 150 24.7% were 'old', planned 50%"
    assert plain in page.said["answer"]
    assert plain in page.said["checks"]
    assert (
        "Of the first 150 old 200 50.0% 50.0% 24.7% new 200 50.0% 50.0% 75.3%"
        in (page.said["checks"])
    )
    even = read(table().filter(pl.col("arm").eq("old") | (pl.col("id") % 4 == 2)), spec())
    assert "Of the first" not in even.said["checks"]  # it does not fit now, as the totals show


def test_a_look_an_encouragement_and_a_statistic_of_your_own_have_their_words():
    plan = incr.Sequential(method="exact")
    metric = incr.conversion("refunded", role="primary", better="lower")
    look = read(table(), spec(sequential=plan, metrics=[metric]))
    assert "does not pass the plan yet" in look.said["answer"]
    assert "hold at every look" in look.said["results"]
    data = table().with_columns(took=(pl.col("arm") == "new") & (pl.col("id") % 8 < 4))
    moved = incr.Encouragement(uptake="took", exclusion="it says nothing else")
    page = read(data, spec(design=moved, metrics=[incr.mean("spend", better="higher")]))
    assert "effect of the encouragement" in page.said["results"]
    assert "effect on those it moved" in page.said["results"]
    assert "Uptake 0.0% 50.0% +50.00 pp" in page.said["results"]
    own = incr.custom("spend", lambda new, old: {"estimate": 1.0, "reason": "too windy"})
    page = read(table(), spec(metrics=[own]))
    assert "Reported" in page.said["results"]
    assert "too windy" in page.said["results"]


# From results, and from a warehouse


def test_clusters_that_both_arms_may_hold_are_not_added_up():
    stores = table().with_columns(store=pl.col("id") // 4 % 20, age=pl.col("id") % 7)
    own = incr.Observational(adjust=["age"], cluster="store")  # each store has both arms
    page = read(stores, spec(design=own, metrics=[incr.mean("spend")]))
    assert "20 clusters in new, 20 clusters in old" in page.said["header"]
    assert "40 clusters" not in page.said["header"]
    assert "50.0%" not in page.said["checks"]
    pairs = stores.with_columns(store=pl.col("arm") + (pl.col("id") // 4 % 20).cast(pl.String))
    drawn = spec(design=incr.Randomized(cluster="store"), metrics=[incr.mean("spend")])
    assert "· 40 clusters" in read(pairs, drawn).said["header"]


def test_a_statistic_that_says_no_side_was_tested_on_none():
    metric = incr.custom("spend", lambda new, old: {"estimate": 1.0, "p_value": 0.5}, name="own")
    results = read(table(), spec(metrics=[metric])).said["results"]
    assert "p-value 0.5" in results
    assert "None" not in results
    assert "Tested" not in results


def test_the_page_says_when_the_plan_was_saved_or_that_nothing_shows_it(tmp_path):
    assert "Plan saved This page does not show it" in read(table(), spec()).said["about"]
    for by in (None, "country"):
        spec(by=by).save(tmp_path / "plan")
        plan = incr.load(tmp_path / "plan")
        assert f"Plan saved {plan.saved}" in read(table(), plan).said["about"]
        assert f"Plan saved {plan.saved}" in read(incr.analyze(table(), plan)).said["about"]


def test_results_alone_are_drawn_and_the_page_says_what_it_lacks():
    whole, split = (incr.analyze(table(), spec(by=by)) for by in (None, "country"))
    page = read([split, whole])
    alone = read(table(), spec(), by="country")
    for part in ("answer", "results", "segments"):
        assert page.said[part] == alone.said[part]
    assert "Effects by day: only results were given" in page.said["about"]
    assert "This page has no overall result" in read(split).said["answer"]


def logged(users: pl.DataFrame, **given: object) -> incr.Exposures:
    """The units of a table as an exposure log, their spend as events an hour later."""
    con = connect()
    users = users.with_columns(at=pl.col("at").cast(pl.Datetime))
    con.create_table("users", users.to_arrow())
    orders = users.select("id", pl.col("at") + timedelta(hours=1), amount="spend")
    last = pl.lit(START + timedelta(days=5)).cast(pl.Datetime)  # someone else's, on the last day
    other = orders.head(1).with_columns(id=pl.lit(-1, orders["id"].dtype), at=last)
    con.create_table("orders", pl.concat([orders, other]).to_arrow())
    events = incr.measure.Events(con.table("orders"), time="at")
    return incr.Exposures(
        con.table("users"),
        unit="id",
        arm="arm",
        exposed="at",
        start=START,
        end=START + timedelta(days=3),
        observed_through=START + timedelta(days=5),
        measures={
            "spend": incr.measure.total(events, "amount", days=2),
            "back": incr.measure.occurred(events, band=1),
        },
        **given,
    )


@pytest.mark.integration
def test_a_warehouse_gives_the_page_its_table_would():
    metrics = [incr.mean("spend", role="primary", better="higher")]
    plan = incr.Spec(control="old", design=HALVES, metrics=metrics, alpha=0.1)
    page = read(logged(table()), plan, by="country")
    alone = read(table(), spec(metrics=metrics, alpha=0.1), by="country")
    assert "its 90% band" in page.said["checks"]
    for part in ("answer", "segments", "checks"):
        assert page.said[part] == alone.said[part]
    assert "Each day by itself" in page.said["days"]
    back = incr.conversion("back")  # on day 1 or later, which is never complete
    left = read(logged(table()), plan.replace(metrics=[*metrics, back]), trend="completed")
    assert "units whose window is over" in left.said["days"]
    # A trigger changes who is compared, and not whose arms are shown by day: everyone assigned.
    log = logged(table())
    fires = incr.measure.occurred(log.measures["spend"].events, where=_.amount > 10)
    picked, every = (
        read(one, plan).said["checks"].partition("Other checks")[0]
        for one in (replace(log, trigger=fires), log)
    )
    assert picked == every
    assert "Effects by day, completed: back" in left.said["about"]
    unnamed = table().with_columns(arm=pl.when(pl.col("id") > 2).then("arm"))
    warned = read(logged(unnamed, conflicting="skip"), plan)
    assert "found something to look into: Units without an arm" in warned.said["answer"]
    assert "Units without an arm Look into it. 3 units" in warned.said["checks"]


@pytest.mark.integration
def test_the_days_are_counted_without_reading_a_measure_the_plan_does_not_use():
    log = logged(table())
    con = log.table.get_backend()
    con.create_table("visits", con.table("orders"))
    seen = incr.measure.occurred(incr.measure.Events(con.table("visits"), time="at"), days=1)
    log = replace(log, measures={**log.measures, "seen": seen})
    con.drop_table("visits")
    plan = incr.Spec(control="old", design=HALVES, metrics=[incr.mean("spend")])
    assert "Arm sizes by day" in read(log, plan).said["checks"]


# What it holds

HOSTILE = '"><script>alert(1)</script><img src=x onerror=alert(1)>'


def test_a_label_can_put_nothing_into_the_page():
    data = table().with_columns(
        pl.col("arm").replace({"new": HOSTILE}), (pl.col("country") + HOSTILE).alias(HOSTILE)
    )
    metric = incr.mean("spend", name=f"=spend{HOSTILE}", role="primary", better="higher")
    given = {"title": HOSTILE, "about": {HOSTILE: HOSTILE}, "symbols": {metric.name: HOSTILE}}
    made = incr.dashboard.html(data, spec(metrics=[metric], design=None), by=HOSTILE, **given)
    tags = Reader(made).tags
    assert [tag for tag, _ in tags].count("script") == 1
    assert not [
        tag for tag, given in tags if tag == "img" or any(n.startswith("on") for n in given)
    ]
    assert Reader(made).table("results")[0]["metric"] == f"'=spend{HOSTILE}"
    framed = incr.dashboard.show(data, spec(metrics=[metric], design=None), **given)._repr_html_()
    ((tag, held),) = Reader(framed).tags
    assert tag == "iframe"
    assert held["srcdoc"].startswith("<!doctype html>")
    assert held["srcdoc"].endswith("</html>\n")


def test_the_page_fetches_nothing(tmp_path):
    path = tmp_path / "checkout.html"
    assert incr.dashboard.html(table(), spec(), path, by="country") is None
    made = path.read_text(encoding="utf-8")
    assert not re.search(r"https?:|//[a-z]|url\(|@import", re.sub(r"base64,[^\"]*", "", made))
    for tag, given in Reader(made).tags:
        assert tag not in ("link", "img", "iframe", "object")
        assert "src" not in given
        assert unquote(given.get("href", "#")).startswith(("#", "data:text/csv"))


def test_a_style_of_your_own_comes_last_and_cannot_end_the_style():
    made = incr.dashboard.html(table(), spec(), css=":root{--ink:#123}</style><b>")
    assert made.index("--ink:#123") > made.index("--ink: ")
    assert "b" not in [tag for tag, _ in Reader(made).tags]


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
            {"data": table(), "spec": spec(), "trend": (), "parts": ["answer", "days"]},
            "invalid_option",
            "parts",
        ),
        (
            {"data": table(), "spec": spec(), "by": "country", "parts": "answer"},
            "conflicting_option",
            "parts",
        ),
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


def test_only_the_parts_that_are_named_are_shown_and_a_doubt_whatever_they_are():
    plan, parts = spec(), ["segments", "answer"]
    page = read(table(), plan, by="country", parts=parts)
    assert list(page.said) == ["header", "answer", "segments"]
    whole = read(table(), plan, by="country")
    assert list(whole.said) == ["header", "answer", "results", "segments", "checks", "about"]
    assert all(page.said[part].strip() == whole.said[part].strip() for part in parts)
    uneven = table().filter(pl.col("arm").eq("old") | (pl.col("id") % 4 == 2))
    for parts in ("answer", "results"):
        shown = read(uneven, plan, parts=parts)
        assert incr.explain("mismatch") in " ".join(shown.said.values())
        ids = {given.get("id") for _, given in shown.tags}
        inside = [link["href"][1:] for link in shown.links if link["href"].startswith("#")]
        assert inside and ids.issuperset(inside)


# Numbers and drawings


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


def test_an_open_end_is_said_and_no_number_stands_for_it():
    assert text.between(text.PERCENT, None, 0.05) == "at most 5.0%"
    assert text.between(text.PERCENT, -0.05, None) == "at least −5.0%"
    assert text.between(text.PERCENT, None, None) == "–"


def test_one_wild_day_does_not_flatten_the_others():
    calm = [(0.1, 0.0, 0.2)] * 8
    frame = charts.around([one for point in calm for one in point], 100.0, keep=[0.0])
    lines = [charts.Line("new", "arm1", [(0.1, 0.0, 4.0), *calm])]
    drawing, cut = charts.over_days(range(9), lines, text.PERCENT.tick)
    assert cut == 1
    assert "20%" in drawing.replace(".0", "")
    assert frame.at(0.0) < frame.at(0.1) < frame.at(0.2)
    assert (frame.at(-9.0), frame.at(9.0)) == (0.0, 100.0)
    assert not charts.around([5.0, 6.0], 100.0, keep=[0.0, -1.0]).cuts(-1.0)


@pytest.mark.parametrize(
    "ends", [(0.0, 0.0), (-3.0, 7.0), (1e-9, 2e-9), (1e9, 1e9 + 1), (-1e30, 1e30)]
)
def test_an_axis_has_round_numbers_inside_it(ends):
    frame = charts.around(ends, 100.0)
    ticks = charts.ticks(frame)
    assert 1 <= len(ticks) <= 5
    assert ticks == sorted(set(ticks))
    assert all(frame.low <= tick <= frame.high for tick in ticks)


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
    shown = Reader(ran.stdout)
    assert "<title>0</title>" in ran.stdout
    assert "−34.0%" in shown.said["answer"]
