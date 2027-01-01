"""The arms' sizes by segment, by day and from counts, and what is known of a trigger."""

import dataclasses
import datetime as dt
import math
import sys
from fractions import Fraction

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from dateutil import tz
from scipy import optimize, stats

import increment as incr
from increment import health
from increment.cells import Arms, Reading, Trigger
from increment.errors import IncrementError
from increment.sample_ratio import evidence_by_day

from .warehouse_support import connect

HALF = {"control": 0.5, "treatment": 0.5}
SOUND = incr.Randomized(allocation=HALF, scheme="independent")
DAY = dt.date(2026, 3, 1)


def units(sizes, **columns):
    """A row per unit: `sizes` maps segment, day and arm to how many."""
    rows = [key for key, size in sizes.items() for _ in range(size)]
    table = pl.DataFrame(rows, schema=["segment", "day", "arm"], orient="row")
    return table.with_columns(y=pl.lit(1.0), unit=pl.int_range(pl.len()), **columns)


# In "eu" the arms fit; in "us" treatment lost most of its units on the second day.
SIZES = {
    ("eu", DAY, "control"): 200,
    ("eu", DAY, "treatment"): 205,
    ("us", DAY, "control"): 210,
    ("us", DAY, "treatment"): 200,
    ("us", DAY + dt.timedelta(days=2), "control"): 150,
    ("us", DAY + dt.timedelta(days=2), "treatment"): 40,
}
TABLE = units(SIZES)
SPEC = incr.Spec(
    metrics=[incr.mean("y")], arm="arm", control="control", unit="unit", exposed="day", design=SOUND
)


def rising(start, steps):
    return math.prod((start + at for at in range(steps)), start=Fraction(1))


def likelier(counts, shares, sure):
    """The multinomial's average likelihood over shares spread around the planned, by how `sure` one is
    of the plan, over that at the planned ones: in whole numbers.
    """
    ways = zip(counts, shares, strict=True)
    top = math.prod(rising(sure * share, count) / share**count for count, share in ways)
    return top / rising(Fraction(sure), sum(counts))


def e_value(counts, shares):
    """The evidence written out: a bet on all shares, and a tenth of it on one arm that is off."""
    counts, shares, sure = [*counts], [*map(Fraction, shares)], [16**at for at in range(7)]
    n = sum(counts)
    every = sum(likelier(counts, shares, one) for one in sure) / 7
    pairs = [
        ((own, n - own), (share, 1 - share)) for own, share in zip(counts, shares, strict=True)
    ]
    single = sum(likelier(*pair, one) for pair in pairs for one in sure) / 7 / len(pairs)
    return float(Fraction(9, 10) * every + Fraction(1, 10) * single)


def test_counts_you_have_against_a_plan():
    """The guide's example, and the two tests by hand."""
    counts = {"control": 5120, "treatment": 4880}
    often, once = health.arm_sizes(counts, HALF), health.arm_sizes(counts, HALF, once=True)
    assert (often.finding, once.finding) == ("consistent", "consistent")
    fewer = {"control": 512, "treatment": 488}
    by_hand = e_value(fewer.values(), (Fraction(1, 2), Fraction(1, 2)))
    found = health.arm_sizes(fewer, HALF).details["log_e_value"]
    assert found == pytest.approx(math.log(by_hand), abs=1e-9)
    assert once.p_value == pytest.approx(stats.chi2.sf(2 * 120**2 / 5000, 1), rel=1e-12)
    counts, shares = {"a": 30, "b": 5, "c": 11}, {"a": 2, "b": 1, "c": 1}
    p = 1 / e_value(counts.values(), (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)))
    found = health.arm_sizes(counts, shares, alpha=0.5)
    assert found.p_value == pytest.approx(min(p, 1), rel=1e-12)
    assert found.details["planned"] == {"a": 0.5, "b": 0.25, "c": 0.25}


def test_many_arms_that_are_all_a_little_off_do_not_pass():
    """A real headline test: chi-square gives p = 1.3e-8, and a flat bet on all shares saw chance."""
    found = {"p0": 7898, "p1": 8126, "p2": 8189, "p3": 7475}
    quarter = dict.fromkeys(found, 0.25)
    assert health.arm_sizes(found, quarter).finding == "mismatch"
    data = pl.DataFrame({"arm": [arm for arm, n in found.items() for _ in range(n)]})
    data = data.with_columns(y=pl.int_range(pl.len()) % 7 + 1.0)
    design = incr.Randomized(allocation=quarter)
    plan = STAGED.replace(control="p0", unit=None, exposed=None, design=design)
    assert "allocation_mismatch" in incr.analyze(data, plan).decision.reasons
    many = {f"p{at}": 2100 + 110 * (at % 5 - 2) for at in range(15)}
    assert health.arm_sizes(many, dict.fromkeys(many, 1)).finding == "mismatch"
    # One of many that lost a tenth of its units, the others as planned.
    broken = {f"p{at}": 10_000 - 1_000 * (at == 7) for at in range(15)}
    assert health.arm_sizes(broken, dict.fromkeys(broken, 1)).finding == "mismatch"


@pytest.mark.parametrize("shares", [(1, 1), (95, 5), (1, 1, 1), (90, 5, 5)])
def test_the_evidence_of_very_large_counts_is_as_exact_as_of_small_ones(shares):
    """No sum of huge numbers cancels: exact shares are no evidence, near ones none, others are."""
    for size in (10**4, 10**9, 9 * 10**13):
        counts = {f"a{at}": share * size for at, share in enumerate(shares)}
        planned = {f"a{at}": share for at, share in enumerate(shares)}
        n = sum(counts.values())
        fits = health.arm_sizes(counts, planned).details["log_e_value"]
        next_to = health.arm_sizes(counts | {"a0": counts["a0"] + 1}, planned).details[
            "log_e_value"
        ]
        assert -40 < fits < 0 and next_to == pytest.approx(fits, abs=2 / shares[-1] / size + 1e-6)
        last = f"a{len(shares) - 1}"
        away = counts | {last: counts[last] + round(12 * math.sqrt(n))}
        assert health.arm_sizes(away, planned).finding == "mismatch"
        nobody = health.arm_sizes(counts | {last: 0}, planned).details["log_e_value"]
        assert 0.0 < nobody < math.inf


def test_the_level_is_where_the_finding_turns():
    counts = {"control": 620, "treatment": 500}
    for once in (False, True):
        p = health.arm_sizes(counts, HALF, once=once).p_value
        assert 1e-6 < p < 0.1
        found = [health.arm_sizes(counts, HALF, alpha=a * p, once=once) for a in (0.99, 1.01)]
        assert [one.finding for one in found] == ["consistent", "mismatch"]


def test_an_arm_nobody_got_counts_as_empty_and_few_units_make_one_look_rough():
    assert health.arm_sizes({"control": 40}, HALF).finding == "mismatch"
    for total, reason in ((9, "sparse_arms"), (10, None)):
        assert health.arm_sizes({"control": total}, HALF, once=True).reason == reason
    assert health.arm_sizes({"control": 3}, HALF).reason is None  # exact at any size
    empty = health.arm_sizes({"control": 0}, HALF)
    assert (empty.finding, empty.reason) == ("unavailable", "not_counted")


def test_every_segment_is_tested_and_all_share_one_chance_of_a_false_alarm(library):
    found = health.check(library(TABLE), SPEC, by="segment")
    whole, eu, us = found.rows[:3]
    assert [row.segment for row in (whole, eu, us)] == [None, "eu", "us"]
    assert whole.details["units"] == {"control": 560, "treatment": 445}
    assert us.details["units"] == {"control": 360, "treatment": 240}
    assert [row.finding for row in (whole, eu, us)] == ["consistent", "consistent", "mismatch"]
    frame = found.to_frame()
    assert type(frame) is type(library(TABLE))
    assert nw.from_native(frame).columns == ["check", "segment", "finding", "p_value", "reason"]


def test_a_summary_answers_as_its_table_does():
    summary = incr.summarize(TABLE, SPEC)
    found = health.check(summary, control="control", design=SOUND)
    assert found.rows == health.check(TABLE, SPEC).rows


def test_the_question_needs_no_metric_and_no_outcome():
    data, spec = TABLE, SPEC.replace(metrics=None)
    unread = SPEC.replace(metrics=[incr.mean("spend"), incr.conversion("not there")])
    early = TABLE.with_columns(spend=pl.lit(None, pl.Float64))
    assert health.check(early, unread).rows == health.check(data, SPEC).rows
    for given in ({}, {"by": "segment"}):
        assert health.check(data, spec, **given).rows == health.check(data, SPEC, **given).rows
    with pytest.raises(incr.InvalidArgument) as caught:
        incr.analyze(data, spec)
    assert (caught.value.code, caught.value.field) == ("missing_option", "metrics")


def test_a_schedule_needs_no_metric_either():
    rows = [
        (shop, week, day, "ab"[(shop + day) % 2], 0)
        for shop in range(8)
        for week in (0, 1)
        for day in (0, 1)
    ]
    names = ["unit", "cycle", "period", "arm", "step"]
    law = incr.switchback.Paired(shared=False, washout=0, observe=1)
    schedule = incr.switchback.Schedule(law, control="a")
    first = health.check(pl.DataFrame(rows, schema=names, orient="row"), design=schedule).rows[0]
    assert (first.finding, first.reason) == ("not_asked", "fixed_by_design")


@pytest.mark.integration
def test_a_warehouse_needs_no_metric_either():
    con = connect()
    con.create_table("units", TABLE.to_arrow())
    table, found = con.table("units"), health.check(TABLE, SPEC).rows
    assert health.check(table, SPEC.replace(metrics=None)).rows[0] == found[0]
    days = {"start": DAY, "end": DAY + dt.timedelta(days=5)}
    days |= {"observed_through": DAY + dt.timedelta(days=6)}
    log = incr.Exposures(table, unit="unit", arm="arm", exposed="day", measures={}, **days)
    given = {"control": "control", "design": SOUND}
    assert health.check(log, **given).rows[0] == found[0]
    events = incr.measure.Events(table, time="day")
    seen = {"n": incr.measure.count(events)}
    log = dataclasses.replace(log, measures=seen, trigger=incr.measure.occurred(events))
    for metrics, named in ((None, []), ([incr.mean("n")], ["n"])):
        rows = health.check(log, metrics=metrics, **given).rows
        assert [row.metric for row in rows if row.check == "trigger_days"] == named


@pytest.mark.integration
def test_every_segment_is_tested_on_a_warehouse_table_an_exposures_and_a_summary():
    con = connect()
    con.create_table("units", TABLE.to_arrow())
    days = {"start": DAY, "end": DAY + dt.timedelta(days=5)}
    days |= {"observed_through": DAY + dt.timedelta(days=6)}
    expected = health.check(TABLE, SPEC, by="segment").rows
    given = {"control": "control", "design": SOUND, "by": "segment"}
    table = con.table("units")
    log = incr.Exposures(table, unit="unit", arm="arm", exposed="day", measures={}, **days)
    assert health.check(table, SPEC, by="segment").rows == expected
    assert health.check(log, **given).rows == expected
    summary = incr.summarize(TABLE, SPEC, by="segment")
    assert health.check(summary, **given).rows == expected


@pytest.mark.integration
def test_whole_clusters_are_counted_by_segment_from_every_source():
    con = connect()
    stores = TABLE.with_columns(store=pl.format("{}-{}", "arm", pl.col("unit") % 9))
    con.create_table("units", stores.to_arrow())
    design = incr.Randomized(allocation=HALF, cluster="store")
    given = {"control": "control", "design": design, "by": "segment"}
    expected = health.check(stores, SPEC.replace(design=design), by="segment").rows
    days = {"start": DAY, "end": DAY + dt.timedelta(days=5)}
    days |= {"observed_through": DAY + dt.timedelta(days=6)}
    table = con.table("units")
    log = incr.Exposures(table, unit="unit", arm="arm", exposed="day", measures={}, **days)
    assert health.check(table, SPEC.replace(design=design), by="segment").rows == expected
    assert health.check(log, **given).rows == expected
    summary = incr.summarize(stores, SPEC.replace(design=design), by="segment")
    assert health.check(summary, **given).rows == expected


def test_a_segments_level_is_its_part_of_a_thousandth():
    sizes = {("x", DAY, "control"): 252, ("x", DAY, "treatment"): 157}
    p = health.arm_sizes({"control": 252, "treatment": 157}, HALF).p_value
    assert 0.0005 < p < 0.001
    one = health.check(units(sizes), SPEC, by="segment")
    assert [row.finding for row in one.rows[:2]] == ["mismatch", "mismatch"]
    more = sizes | {("y", DAY, "control"): 10, ("y", DAY, "treatment"): 10}
    assert health.check(units(more), SPEC, by="segment").rows[1].finding == "consistent"


def test_whole_clusters_are_counted_in_a_segment_too():
    """Two stores an arm in each segment, whose units alone would look like a broken assignment."""
    sizes = {(at, DAY, arm): n for at in "xy" for arm, n in (("control", 90), ("treatment", 300))}
    table = units(sizes).with_columns(
        store=pl.format("{}{}{}", "segment", "arm", pl.col("unit") % 2)
    )
    design = incr.Randomized(allocation=HALF, cluster="store")
    _, x, y = health.check(table, SPEC.replace(design=design), by="segment").rows[:3]
    assert x.finding == y.finding == "consistent"
    assert x.details["clusters"] == {"control": 2, "treatment": 2}


def test_a_unit_with_many_days_is_one_unit_and_a_segment_may_be_missing():
    gap = pl.when(pl.col("segment") == "us").then(2.0).otherwise(math.nan)
    wide = TABLE.with_columns(code=gap, at=pl.lit([DAY, DAY + dt.timedelta(days=1)])).explode("at")
    spec = SPEC.replace(date="at")
    found = health.check(wide, spec, by="code")
    assert [row.segment for row in found.rows[:3]] == [None, "2", "__null__"]
    assert found.rows[2].details["units"] == {"control": 200, "treatment": 205}
    assert health.by_day(wide, spec).rows == health.by_day(TABLE, SPEC).rows


def test_a_question_nobody_raised_is_not_one_without_an_answer():
    undeclared = health.check(TABLE, SPEC.replace(design=None, unit=None))
    assert [(row.check, row.finding, row.reason) for row in undeclared.rows] == [
        ("arm_sizes", "unavailable", "allocation_not_declared"),
        ("unassigned_units", "consistent", None),
        ("units_in_two_arms", "unavailable", "not_recorded"),
        ("trigger", "not_asked", "no_trigger"),
    ]
    assert all(row.reason in str(undeclared) for row in undeclared.rows if row.reason)
    chosen = SPEC.replace(design=incr.Observational(adjust=["unit"]), unit=None)
    first = health.check(TABLE, chosen).rows[0]
    assert (first.finding, first.reason) == ("not_asked", "observational")


def test_the_arms_by_day_from_units_and_from_counts(library):
    found = health.by_day(library(TABLE), SPEC, alpha=0.1)
    counts = TABLE.group_by("day", "arm").len("new").sort("new")
    given = {"arm": "arm", "exposed": "day", "design": SOUND, "alpha": 0.1}
    assert health.by_day(library(counts), count="new", **given).rows == found.rows
    assert [(row.date, row.arm, row.units, row.units_so_far) for row in found.rows] == [
        (DAY, "control", 410, 410),
        (DAY, "treatment", 405, 405),
        (DAY + dt.timedelta(days=2), "control", 150, 560),
        (DAY + dt.timedelta(days=2), "treatment", 40, 445),
    ]
    last = found.rows[-1]
    beta = stats.beta(1 + 445, 1 + 560)
    ends = (last.share_lower, last.share_upper)
    assert ends == pytest.approx((beta.ppf(0.05), beta.isf(0.05)), rel=1e-9)
    assert (last.share, last.planned, last.confidence) == (445 / 1005, 0.5, 0.9)
    assert health.by_day(TABLE, SPEC).rows[0].confidence == 0.95
    tested = health.arm_sizes({"control": 560, "treatment": 445}, HALF)
    assert (last.p_value, last.finding) == (tested.p_value, tested.finding)
    assert found.rows[0].p_value == 1.0
    assert len(found.to_frame().columns) == 12


# 2% treated for five days, then 18%: a tenth in all, as was planned.
RAMP = units(
    {
        ("eu", DAY + dt.timedelta(days=day), arm): size
        for day in range(10)
        for arm, size in (("treatment", 8 if day < 5 else 72), ("control", 392 if day < 5 else 328))
    }
).with_columns(y=pl.col("unit") % 7 + pl.col("day").dt.day())  # and what is measured grows
TENTH = incr.Randomized(allocation={"control": 0.9, "treatment": 0.1}, scheme="independent")
STAGED = SPEC.replace(design=TENTH, metrics=[incr.mean("y", role="primary", better="higher")])


def note_codes(result):
    return [note.code for note in result.notes]


def test_a_finished_rollout_whose_share_moved_blocks_though_its_total_fits(library):
    found = incr.analyze(library(RAMP), STAGED)
    sizes = found.sample_ratio
    assert sizes.counts == {"control": 3600, "treatment": 400}
    assert (sizes.finding, sizes.then) == ("mismatch", {"control": 1960, "treatment": 40})
    assert (found.decision.verdict, found.decision.reasons) == ("block", ("allocation_mismatch",))
    assert found.row().finding == "better"  # the row stays, and is wrong: no arm did anything
    assert "of the first 2,000 2%" in repr(found) and note_codes(found) == ["arms_off_plan"]
    # The two ways out: without the days of the ramp, or a plan for each share.
    after = RAMP.filter(pl.col("day") >= DAY + dt.timedelta(days=5))
    late = incr.Randomized(allocation={"control": 0.82, "treatment": 0.18}, scheme="independent")
    alone = incr.analyze(after, STAGED.replace(design=late))
    assert alone.sample_ratio.finding == "consistent" and not alone.notes


@pytest.mark.integration
def test_whatever_returns_the_arm_sizes_says_what_a_rollout_did_to_them():
    """The same notes, once, from the gain of the whole site and from a rule for whom to treat."""
    ramp = RAMP.with_columns(age=20 + pl.col("unit") % 11)
    stored = connect().create_table("ramp", ramp.to_arrow())
    seconds = ramp.with_columns(day=pl.col("day").cast(pl.Datetime).dt.epoch("s"))
    for data, code in (
        (ramp, "arms_off_plan"),
        (stored, "arms_off_plan"),
        (seconds, "entry_not_dated"),
    ):
        whole = incr.analyze(data, STAGED)
        wanted = [note for note in whole.notes if note.code == code]
        assert len(wanted) == 1
        for asked in (data, incr.summarize(data, STAGED)):
            found = incr.sitewide.impact(asked, STAGED, site_total=1e6)
            assert [note for note in found.notes if note.code == code] == wanted
        found = incr.sitewide.impact(whole, site_total=1e6)
        assert [note for note in found.notes if note.code == code] == wanted
        rule = incr.targeting.fit(data, STAGED, vary_by=["age"])
        assert [note for note in rule.notes if note.code == code] == wanted
    sound = incr.sitewide.impact(RAMP, STAGED.replace(exposed=None), site_total=1e6)
    assert not {"arms_off_plan", "entry_not_dated"} & {note.code for note in sound.notes}


def test_every_view_of_one_rollout_says_the_same():
    whole = incr.analyze(RAMP, STAGED).sample_ratio
    last = health.by_day(RAMP, STAGED).rows[-1]
    assert (last.finding, last.p_value) == (whole.finding, whole.p_value)
    checked = health.check(RAMP, STAGED.replace(by="segment")).rows
    assert (checked[0].finding, checked[0].p_value) == (whole.finding, whole.p_value)
    assert "of the first 2,000" in repr(checked[0])
    assert checked[1].finding == "consistent"  # a segment is counted in all, and has no days
    parts = [RAMP.filter(pl.col("unit") % 3 == 0), RAMP.filter(pl.col("unit") % 3 > 0)]
    sums = [incr.summarize(part, STAGED) for part in (RAMP, *parts, RAMP.head(0))]
    for one in (sums[0], sums[1] + sums[2], sums[0] + sums[3], sums[3] + sums[0]):
        # Of two tables nobody knows whether a unit is in both.
        found = dataclasses.replace(incr.analyze(one, STAGED).sample_ratio, mixed=0)
        assert found == whole


@pytest.mark.parametrize(
    "days",
    [
        pytest.param(None, id="no-exposed"),
        pytest.param(pl.when(pl.col("unit") > 2).then("day"), id="some-empty"),
        pytest.param(pl.lit("soon"), id="words"),
        pytest.param(pl.col("day").cast(pl.Datetime).dt.epoch("s"), id="seconds-since-1970"),
    ],
)
def test_without_days_to_go_by_the_total_is_checked_as_before(days):
    data = RAMP if days is None else RAMP.with_columns(day=days)
    found = incr.analyze(data, STAGED.replace(exposed=None if days is None else "day"))
    said = [] if days is None else ["entry_not_dated"]
    assert (found.sample_ratio.finding, note_codes(found)) == ("consistent", said)
    asked = STAGED.replace(exposed=None if days is None else "day")
    assert health.check(data, asked).rows[0].reason == ("not_dated" if said else None)
    parts = [incr.summarize(data.filter((pl.col("unit") < 100) == half), asked) for half in (0, 1)]
    assert note_codes(incr.analyze(parts[0] + parts[1], asked)) == said
    nothing_planned = asked.replace(design=incr.Randomized())
    assert not note_codes(incr.analyze(data, nothing_planned))
    halves = STAGED.replace(exposed=None if days is None else "day", design=SOUND)
    off = incr.analyze(data, halves)
    assert off.sample_ratio.finding == "mismatch"
    assert note_codes(off) == [*(["arms_off_plan"] if said else []), *said]


def test_a_look_that_reads_no_day_still_says_that_the_arms_are_off_plan():
    looks = incr.Sequential(method="asymptotic", expected_units=4_000)
    seconds = RAMP.with_columns(day=pl.col("day").cast(pl.Datetime).dt.epoch("s"))
    look = incr.analyze(seconds, STAGED.replace(design=SOUND, unit="unit", sequential=looks))
    assert {"arms_off_plan", "entry_not_dated"} <= set(note_codes(look))


@pytest.mark.parametrize("zone", [None, "Asia/Tokyo"])
@pytest.mark.parametrize("text", [False, True])
def test_only_whole_days_count(zone, text):
    """A job that writes one arm in the morning and the other at noon has drawn them evenly."""
    hours = pl.when(pl.col("arm") == "control").then(1).otherwise(12)
    stamp = pl.col("day").cast(pl.Datetime).dt.replace_time_zone(zone) + pl.duration(hours=hours)
    batches = TABLE.filter(pl.col("segment") == "eu").with_columns(day=stamp)
    ramp = RAMP.with_columns(day=stamp)
    if text:
        batches, ramp = (
            one.with_columns(day=pl.col("day").dt.to_string("iso")) for one in (batches, ramp)
        )
    assert incr.analyze(batches, SPEC).sample_ratio.finding == "consistent"
    found = incr.analyze(ramp, STAGED).sample_ratio
    assert found.finding == "mismatch"
    if text or zone is None:  # of a time with a zone the day is that in UTC
        assert found.then == {"control": 1960, "treatment": 40}


def test_a_day_speaks_against_the_plan_only_as_far_as_the_next_leaves_it():
    """Each arm may have had any number between the two days' ends: the least evidence of all."""
    rng = np.random.default_rng(12)
    even, uneven = {"a": 0.5, "b": 0.5}, {"a": 0.75, "b": 0.25}
    for shares in (even, uneven, {"a": 0.5, "b": 0.25, "c": 0.25}):
        new = rng.integers(0, 8 if len(shares) == 2 else 3, (len(shares), 6))
        new[1] *= 3
        found, held = evidence_by_day(new, shares, range(6)), new.cumsum(axis=1)
        for day in range(6):
            ends = held[:, min(day + 1, 5)]
            ways = np.meshgrid(
                *(np.arange(low, high + 1) for low, high in zip(held[:, day], ends, strict=True))
            )
            least = min(
                math.log(e_value(map(int, way), [*shares.values()]))
                for way in zip(*(way.ravel() for way in ways), strict=True)
            )
            as_counted = math.log(e_value(held[:, day].tolist(), [*shares.values()]))
            if as_counted <= 0.0 or day == 5:  # nothing fails there, or nothing comes after
                assert found[day] == pytest.approx(as_counted, abs=1e-9)
            else:  # a part of a unit may fit still better
                assert least - 0.3 <= found[day] <= least + 0.02


def test_a_job_that_writes_one_arm_a_date_late_is_looked_at_on_its_own_clock():
    """Control at 01:00 and treatment at 12:00 in Tokyo, a look a day: the way out the guide names."""
    treated = pl.col("unit") % 2 == 1
    hours = pl.when(treated).then(12).otherwise(1)
    local = pl.lit(DAY).cast(pl.Datetime) + pl.duration(days=pl.col("unit") // 400, hours=hours)
    data = pl.DataFrame({"unit": range(4000)}).with_columns(
        y=pl.col("unit") % 7 + 1.0,
        arm=pl.when(treated).then(pl.lit("treatment")).otherwise(pl.lit("control")),
        day=local.dt.replace_time_zone("Asia/Tokyo"),
    )
    plan = SPEC.replace(sequential=incr.Sequential(method="asymptotic", expected_units=4000))

    def looks(clock):
        look, found = None, []
        day = pl.col("day").dt.convert_time_zone(clock).dt.date()
        for at in range(10):
            so_far = data.filter(day <= DAY + dt.timedelta(days=at))
            look = (
                incr.analyze(so_far, plan) if look is None else incr.analyze(so_far, previous=look)
            )
            found.append(look)
        return found

    assert {look.sample_ratio.finding for look in looks("Asia/Tokyo")} == {"consistent"}
    blocked = looks("UTC")
    assert {look.sample_ratio.finding for look in blocked} == {"mismatch"}
    note = next(note for note in blocked[0].notes if note.code == "arms_off_plan")
    assert "utc_offset=" in note.message and "previous=" in note.message


@pytest.mark.parametrize(
    "zone", [tz.tzlocal(), tz.tzoffset("PST", -28800), tz.tzoffset(None, -18000)], ids=str
)
def test_a_pandas_time_in_a_zone_without_a_known_name_stops_nothing(zone):
    there = RAMP.to_pandas()
    there["seen"] = pd.to_datetime(there["day"], utc=True).dt.tz_convert(zone)
    assert (
        incr.analyze(there, STAGED).rows == incr.analyze(RAMP, STAGED).rows
    )  # it is not asked for
    used = incr.analyze(there, STAGED.replace(exposed="seen"))
    assert used.sample_ratio == incr.analyze(RAMP, STAGED).sample_ratio


def test_such_a_time_is_read_where_only_pandas_is_installed(monkeypatch):
    there = RAMP.to_pandas()
    there["day"] = pd.to_datetime(there["day"], utc=True).dt.tz_convert(tz.tzlocal())
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    assert incr.analyze(there, STAGED).sample_ratio == incr.analyze(RAMP, STAGED).sample_ratio


@pytest.mark.parametrize("ahead", range(-11, 15))
def test_a_job_that_writes_arm_by_arm_is_sound_on_every_clock(ahead):
    """Control at 01:00 and treatment at 12:00 of one day, which in UTC may be two."""
    treated = pl.col("unit") % 2 == 1
    hours = pl.when(treated).then(12).otherwise(1) - ahead
    data = pl.DataFrame({"unit": range(8000)}).with_columns(
        y=pl.col("unit") % 7 + 1.0,
        arm=pl.when(treated).then(pl.lit("treatment")).otherwise(pl.lit("control")),
        day=pl.lit(DAY).cast(pl.Datetime) + pl.duration(days=pl.col("unit") // 400, hours=hours),
    )
    found = incr.analyze(data, SPEC).sample_ratio
    assert (found.finding, found.then) == ("consistent", None)
    assert {row.finding for row in health.by_day(data, SPEC).rows} == {"consistent"}


def test_of_many_arms_too_the_least_evidence_between_two_days_counts():
    """Held against a solver, as the evidence is convex in what each arm had."""
    rng, spoke = np.random.default_rng(8), 0
    for arms in (3, 4, 6) * 3:
        share = rng.dirichlet(np.full(arms, 3.0))
        shares = {f"a{at}": own for at, own in enumerate(share)}
        first, then = (rng.multinomial(n, rng.dirichlet(share * 20)) for n in (3000, 2000))

        def evidence(counts, shares=shares):
            new = np.asarray(counts, dtype=float).round().astype(int)[:, None]
            return evidence_by_day(new, shares, [0])[0]

        found = evidence_by_day(np.stack([first, then], axis=1), shares, [0, 1])[0]
        if evidence(first) <= 0.0:
            continue
        spoke += 1
        bounds = [(low, low + more) for low, more in zip(first, then, strict=True)]
        least = min(
            optimize.minimize(evidence, start, bounds=bounds, method="Powell").fun
            for start in (first, first + then / 2, first + then)
        )
        assert found <= evidence(first) and found <= max(least, 0.0) + 2.0
    assert spoke > 6


@pytest.mark.parametrize("apart", [1, 2, 7])
def test_only_the_next_date_can_explain_a_day(apart):
    """A job writes an arm a day late, not a week: cohorts of 2% and then 18% are a rollout."""
    size = pl.when(pl.col("unit") < 1000).then(20).otherwise(180)
    data = pl.DataFrame({"unit": range(2000)}).with_columns(
        y=pl.col("unit") % 7 + 1.0,
        day=pl.lit(DAY) + pl.duration(days=pl.col("unit") // 1000 * apart),
        arm=pl.when(pl.col("unit") % 1000 < size)
        .then(pl.lit("treatment"))
        .otherwise(pl.lit("control")),
    )
    found = incr.analyze(data, STAGED).sample_ratio
    assert found.finding == ("consistent" if apart == 1 else "mismatch")
    assert {row.finding for row in health.by_day(data, STAGED).rows} == {found.finding}


def test_a_job_that_rests_at_weekends_is_sound():
    """Its last arm of Friday and the first of Monday are days apart, and level."""
    weekdays = [day for day in range(28) if day % 7 < 5]
    treated = pl.col("unit") % 2 == 1
    data = pl.DataFrame({"unit": range(400 * len(weekdays))}).with_columns(
        y=pl.col("unit") % 7 + 1.0,
        arm=pl.when(treated).then(pl.lit("treatment")).otherwise(pl.lit("control")),
        day=pl.Series([weekdays[at // 400] for at in range(400 * len(weekdays))]),
    )
    for ahead in (-6, 0, 9):
        hours = pl.when(treated).then(12).otherwise(1) - ahead
        stamp = pl.lit(dt.datetime(2026, 3, 2)) + pl.duration(days="day", hours=hours)
        assert incr.analyze(data.with_columns(day=stamp), SPEC).sample_ratio.finding == "consistent"


def test_no_unit_yet_is_no_row_and_no_failure(library):
    nobody = library(TABLE.head(0))
    for design in (SOUND, incr.Randomized()):
        assert health.by_day(nobody, SPEC.replace(design=design)).rows == ()


@pytest.mark.parametrize("kind", ["zone", "midnight", "text", "seconds"])
def test_the_days_shown_are_those_the_analysis_checks(kind):
    """At 01:00 in Tokyo it is the day before in UTC; a column of midnights holds days."""
    stamp = pl.col("day").cast(pl.Datetime) + pl.duration(hours=1)
    said = {
        "zone": stamp.dt.replace_time_zone("Asia/Tokyo"),
        "midnight": pl.col("day").cast(pl.Datetime).dt.replace_time_zone("Asia/Tokyo"),
        "text": stamp.dt.to_string("%Y-%m-%d %H:%M"),
        "seconds": stamp.dt.epoch("s"),
    }[kind]
    data = RAMP.with_columns(day=said)
    whole = incr.analyze(data, STAGED)
    if kind == "seconds":
        assert "entry_not_dated" in note_codes(whole)
        with pytest.raises(IncrementError) as refusal:
            health.by_day(data, STAGED)
        assert refusal.value.code == "invalid_option"
        return
    rows = health.by_day(data, STAGED).rows
    first = DAY - dt.timedelta(days=kind == "zone")
    assert [row.date for row in rows[::2]] == [first + dt.timedelta(days=at) for at in range(10)]
    assert (rows[-1].finding, rows[-1].p_value) == ("mismatch", whole.sample_ratio.p_value)


ZONES = ["America/New_York", "America/Port-au-Prince", "Etc/GMT+5", "Europe/Berlin"]


@pytest.mark.parametrize("zone", ZONES)
def test_pandas_times_in_any_zone_are_times(zone):
    """Also in one that older releases of narwhals took for no type at all."""
    stamp = pl.col("day").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=pl.col("unit") % 20)
    here = RAMP.with_columns(day=stamp.dt.convert_time_zone(zone))
    there = here.to_pandas()
    kept = there.copy()
    assert str(there["day"].dt.tz) == zone
    for spec in (STAGED, STAGED.replace(by="segment")):
        one, other = incr.analyze(here, spec), incr.analyze(there, spec)
        assert (one.rows, one.sample_ratio) == (other.rows, other.sample_ratio)
        assert note_codes(one) == note_codes(other)
        assert health.check(here, spec).rows == health.check(there, spec).rows
    assert health.by_day(here, STAGED).rows == health.by_day(there, STAGED).rows
    by_time = STAGED.replace(by="day", exposed=None)  # whose labels are the user's own clock
    one, other = incr.analyze(here, by_time), incr.analyze(there, by_time)
    assert one.rows == other.rows and one.rows[0].segment.endswith(str(here["day"].min())[-6:])
    looks = incr.Sequential(method="asymptotic", expected_units=4000)
    one, other = (incr.analyze(data, STAGED.replace(sequential=looks)) for data in (here, there))
    assert (one.rows, one.look) == (other.rows, other.look)
    for data in (here, there):  # which day a moment is on, `date=` leaves to the user
        with pytest.raises(IncrementError) as refusal:
            incr.analyze(data, STAGED.replace(date="day", trend="daily"))
        assert refusal.value.code == "invalid_option" and "time zone" in str(refusal.value)
    assert there.equals(kept)  # the user's table is not touched


def test_the_days_of_clusters_are_not_checked():
    shops = STAGED.replace(
        design=incr.Randomized(cluster="shop", allocation=TENTH.allocation, scheme="independent")
    )
    data = RAMP.with_columns(shop=pl.col("arm") + (pl.col("unit") % 90).cast(pl.String))
    assert incr.analyze(data, shops).sample_ratio.then is None


@pytest.mark.integration
def test_a_log_of_exposures_is_counted_by_day_where_it_lies():
    """As its users are in a dataframe: on the clock of their days, whether or not a trigger fired."""
    con = connect()
    stamp = pl.col("day").cast(pl.Datetime) + pl.duration(hours=pl.col("unit") % 24)
    log = RAMP.with_columns(day=stamp)
    con.create_table("log", log.to_arrow())
    events = incr.measure.Events(con.table("log"), time="day")
    exposures = incr.Exposures(
        con.table("log"),
        unit="unit",
        arm="arm",
        exposed="day",
        start=DAY - dt.timedelta(days=1),
        observed_through=DAY + dt.timedelta(days=20),
        trigger=incr.measure.occurred(events, where=con.table("log")["arm"] == "treatment"),
        utc_offset=-5,
    )
    there = health.by_day(exposures, design=TENTH, alpha=0.1)
    local = log.with_columns(day=(pl.col("day") - pl.duration(hours=5)).dt.date())
    here = health.by_day(local, arm="arm", unit="unit", exposed="day", design=TENTH, alpha=0.1)
    assert there.rows == here.rows and there.rows[-1].finding == "mismatch"
    for given, code in (
        ({"count": "n"}, "conflicting_option"),
        ({"design": incr.Randomized(cluster="segment")}, "unsupported"),
        ({"arm": "segment"}, "conflicting_option"),
    ):
        with pytest.raises(IncrementError) as refusal:
            health.by_day(exposures, **given)
        assert refusal.value.code == code


def test_a_day_with_nobody_in_an_arm_and_a_plan_nobody_declared():
    counts = pl.DataFrame({"d": ["d2", "d10", "d2"], "arm": ["a", "b", "a"], "n": [3, 4, 0]})
    rows = health.by_day(counts, arm="arm", exposed="d", count="n").rows
    assert [(row.date, row.arm, row.units, row.units_so_far) for row in rows] == [
        ("d2", "a", 3, 3),
        ("d2", "b", 0, 0),
        ("d10", "a", 0, 3),
        ("d10", "b", 4, 4),
    ]
    assert (rows[1].share, rows[1].planned, rows[1].finding) == (0.0, None, "unavailable")
    empty = pl.DataFrame({"d": [1, 1, 2], "arm": ["a", "b", "a"], "n": [0, 0, 1]})
    first = health.by_day(empty, arm="arm", exposed="d", count="n", design=None).rows[0]
    assert (first.share, first.share_lower, first.units) == (None, None, 0)


def triggered(monkeypatch, trigger, treatment=100):
    """The rows about a trigger, whose source is a warehouse's reader."""
    units = {"control": 100, "treatment": treatment}
    assigned = Arms(units, shares=HALF, scheme="blocked", mixed=3)
    reading = Reading((), "control", assigned, {}, trigger=trigger)
    monkeypatch.setattr(health, "read", lambda data, spec, needs: reading)
    rows = health.check(None).rows
    assert (rows[2].check, rows[2].finding, rows[2].details) == (
        "units_in_two_arms",
        "warning",
        {"units": 3},
    )
    return {(row.check, row.metric or row.feed): row for row in rows[3:]}


def test_what_is_known_of_a_trigger(monkeypatch):
    certain = DAY + dt.timedelta(days=5)
    trigger = Trigger(
        Arms({"control": 90, "treatment": 20}, shares=HALF),
        days={"spend": (certain, DAY), "visits": (certain, None), "refunds": None},
        feeds={"orders": dt.datetime(2026, 3, 5), "clicks": None},
    )
    rows = triggered(monkeypatch, trigger)
    assert {key: (row.finding, row.reason) for key, row in rows.items()} == {
        ("triggered_arm_sizes", None): ("mismatch", None),
        ("trigger_rates", None): ("described", None),
        ("trigger_days", "refunds"): ("unavailable", "not_recorded"),
        ("trigger_days", "spend"): ("described", None),
        ("trigger_days", "visits"): ("warning", "not_certified"),
        ("trigger_feed", "orders"): ("described", None),
        ("trigger_feed", "clicks"): ("unavailable", "not_certified"),
    }
    assert rows["trigger_rates", None].details == {"rates": {"control": 0.9, "treatment": 0.2}}


def test_a_trigger_of_one_arm_and_one_nobody_can_count(monkeypatch):
    silent = Trigger(Arms({"treatment": 20}, shares=HALF), days={}, feeds={})
    rows = triggered(monkeypatch, silent)
    assert rows["trigger_rates", None].reason == "silent_arm"
    assert rows["trigger_feed", None].reason == "not_certified"
    lost = Trigger(Arms({}, shares=HALF, unchecked="not_counted"), days={}, feeds={})
    small = Trigger(Arms({"control": 20}, shares=HALF), days={}, feeds={})
    rates = triggered(monkeypatch, small, treatment=0)["trigger_rates", None]
    assert (rates.finding, rates.details) == ("described", {"rates": {"control": 0.2}})
    rows = triggered(monkeypatch, lost)
    for check in ("triggered_arm_sizes", "trigger_rates"):
        assert (rows[check, None].finding, rows[check, None].reason) == (
            "unavailable",
            "not_counted",
        )


def test_what_is_wrong_is_printed_with_its_counts(monkeypatch):
    found = str(health.check(TABLE, SPEC, by="segment"))
    assert "arm_sizes us: control 360, treatment 240 units; planned 50%, 50%" in found
    assert "arm_sizes eu:" not in found
    shops = Arms({"a": 90_000, "b": 9}, {"a": 1_200, "b": 1}, 12, 0, {"a": 0.75, "b": 0.25})
    silent = Trigger(Arms({"b": 9}, shares=shops.shares), days={}, feeds={})
    reading = Reading((), "a", shops, {}, trigger=silent)
    monkeypatch.setattr(health, "read", lambda data, spec, needs: reading)
    found = str(health.check(None))
    assert "arm_sizes: a 1,200, b 1 clusters; planned 75%, 25%" in found
    assert "unassigned_units: 12" in found and "units_in_two_arms:" not in found
    assert "trigger_rates: the trigger fired for this share of a 0, b 1" in found


def test_units_without_an_arm_are_counted_not_refused():
    lost = TABLE.with_columns(arm=pl.when(pl.col("unit") < 12).then(None).otherwise(pl.col("arm")))
    found = health.check(lost, SPEC).rows
    unassigned = next(row for row in found if row.check == "unassigned_units")
    assert (unassigned.finding, unassigned.details["units"]) == ("warning", 12)
    assert next(row for row in found if row.check == "arm_sizes").finding == "consistent"
    with pytest.raises(incr.InvalidData):
        incr.analyze(lost, SPEC)


def test_a_unit_with_an_arm_on_some_rows_is_not_counted_as_without_one():
    partial = pl.concat([TABLE, TABLE.head(1).with_columns(arm=pl.lit(None, pl.Utf8))])
    with pytest.raises(incr.InvalidData):
        health.check(partial, SPEC)


def test_a_check_is_read_as_a_sentence_with_its_counts():
    shown = repr(health.arm_sizes({"control": 5112, "treatment": 5047}, HALF))
    assert shown.startswith("arm_sizes: the arm sizes are not shown to differ")
    assert "control 5,112, treatment 5,047 units; planned 50%, 50%" in shown
    assert "Check(" not in shown


def test_a_check_about_units_is_not_read_as_arm_sizes():
    shown = repr(health.check(TABLE, SPEC.replace(unit=None)).rows[1])
    assert shown.startswith("unassigned_units: ") and "arm sizes" not in shown


def by_day(data=TABLE, **given):
    return health.by_day(data, **{"arm": "arm", "exposed": "day", **given})


REFUSED = [
    (lambda: health.arm_sizes([1, 2], HALF), "invalid_option", "counts"),
    (lambda: health.arm_sizes({"control": 1, None: 2}, HALF), "invalid_option", "counts"),
    (lambda: health.arm_sizes({"control": 1.5}, HALF), "out_of_range", "counts['control']"),
    (lambda: health.arm_sizes({"control": -1}, HALF), "out_of_range", "counts['control']"),
    (lambda: health.arm_sizes({"control": 10**400}, HALF), "out_of_range", "counts['control']"),
    (lambda: health.arm_sizes({"control": True}, HALF), "invalid_option", "counts['control']"),
    (lambda: health.arm_sizes({"other": 1}, HALF), "undeclared_arm", "allocation"),
    (lambda: health.arm_sizes({}, None), "invalid_option", "allocation"),
    (lambda: health.arm_sizes({}, {"control": 1, "treatment": 0}), "out_of_range", "allocation"),
    (lambda: health.arm_sizes({}, HALF, alpha=1), "out_of_range", "alpha"),
    (lambda: health.arm_sizes({}, HALF, once="yes"), "invalid_option", "once"),
    (lambda: by_day(exposed=None), "missing_option", "exposed"),
    (lambda: by_day(arm="variant"), "unknown_column", "arm"),
    (lambda: by_day(count="n"), "unknown_column", "count"),
    (lambda: by_day(alpha=1), "out_of_range", "alpha"),
    (lambda: by_day(design=incr.Randomized(cluster="unit")), "unsupported", "cluster"),
    (
        lambda: by_day(design=incr.Randomized(allocation={"control": 1, "b": 1})),
        "undeclared_arm",
        "allocation",
    ),
    (lambda: by_day(TABLE.with_columns(day=None)), "missing_values", "exposed"),
    (lambda: by_day(TABLE.with_columns(unit=1), unit="unit"), "varying_unit", "unit"),
    (lambda: by_day(TABLE.with_columns(n=pl.lit(0.5)), count="n"), "out_of_range", "count='n'"),
]


@pytest.mark.parametrize(("call", "code", "field"), REFUSED)
def test_what_cannot_be_counted_is_refused(call, code, field):
    with pytest.raises(incr.IncrementError) as caught:
        call()
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route


def test_looking_every_day_does_not_raise_the_chance_of_a_false_alarm():
    """Every path of twelve fair draws, looked at after each at a level of 5%."""
    alarms = {}
    for n in range(1, 13):
        for k in range(n + 1):
            row = health.arm_sizes({"control": k, "treatment": n - k}, HALF, alpha=0.05)
            alarms[n, k] = row.finding == "mismatch"
    paths = np.array([[path >> i & 1 for i in range(12)] for path in range(2**12)]).cumsum(axis=1)
    ever = np.mean([any(alarms[n + 1, k] for n, k in enumerate(path)) for path in paths.tolist()])
    assert 0 < ever <= 0.05


@pytest.mark.parametrize(
    ("picks", "said"),
    [({"old": 2500, "new": 3500}, "old 2,500, new 3,500 competing pairs"), (None, "first_picks=")],
)
def test_a_merged_list_is_checked_in_pairs_and_not_users(picks, said):
    table = pl.DataFrame({"user": [1, 1, 2, 2], "ranker": ["old", "new"] * 2, "y": [1, 0, 0, 1]})
    design = incr.Interleaved(first_picks=picks)
    found = health.check(table, unit="user", arm="ranker", control="old", design=design)
    assert said in repr(found) and "units" not in repr(found.rows[0])


@pytest.mark.integration
def test_a_log_under_a_plan_of_looks_is_checked_as_without_looks():
    con = connect()
    log = RAMP.with_columns(day=pl.col("day").cast(pl.Datetime))
    con.create_table("log", log.to_arrow())
    events = incr.measure.Events(con.table("log"), time="day")
    exposures = incr.Exposures(
        con.table("log"),
        unit="unit",
        arm="arm",
        exposed="day",
        start=DAY - dt.timedelta(days=1),
        observed_through=DAY + dt.timedelta(days=20),
        measures={"rows": incr.measure.count(events)},
    )
    plan = incr.Spec(
        control="control",
        metrics=[incr.mean("rows")],
        design=incr.Randomized(allocation=HALF),
        sequential=incr.Sequential(method="asymptotic", expected_units=1000),
    )
    looked = incr.health.check(exposures, plan)
    assert looked.rows == incr.health.check(exposures, plan.replace(sequential=None)).rows
