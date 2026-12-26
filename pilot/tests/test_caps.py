"""`cap` and `floor` under every option they combine with: the answer is that of the same call on
values limited by hand, and the result says how many values of each arm were moved.
"""

import datetime as dt

import ibis
import incr
import numpy as np
import polars as pl
import pytest
from scipy.stats import chi2_contingency

pytestmark = pytest.mark.filterwarnings("ignore:fetch_arrow_table:DeprecationWarning")  # from Ibis
LIMITS = {"cap": 14.0, "floor": 3.0}
HALVES = incr.Randomized(allocation={"c": 0.5, "t": 0.5}, scheme="independent")
CALL = {"arm": "arm", "control": "c", "unit": "unit"}


def users(n=480):
    rng, treated = np.random.default_rng(8), np.arange(n) % 2
    usual = rng.lognormal(2.0, 0.6, n)
    return pl.DataFrame(
        {
            "unit": np.arange(n),
            "arm": np.where(treated, "t", "c"),
            "spend": (usual * (1 + 0.2 * treated) * rng.lognormal(0.0, 0.3, n)).round(2),
            "past": usual,  # reaches far beyond the cap: a covariate is never limited
            "age": rng.normal(size=n),
            "plan": rng.choice(["free", "pro"], n),
            "store": np.arange(n) // 8 * 2 + treated,
            "took": (rng.random(n) < 0.2 + 0.5 * treated).astype(int),
            "day": [dt.date(2025, 1, 1 + i // 60) for i in range(n)],
        }
    )


USERS = users()
DAYS = pl.concat([USERS.with_columns(on=pl.col("day") + pl.duration(days=d)) for d in range(3)])
BY_HAND = pl.col("spend").clip(LIMITS["floor"], LIMITS["cap"])
WINDOW = {"date": "on", "exposed": "day"}
COMBINED = {  # options of the metric, then of the call
    "alone": ({}, {}),
    "a covariate": ({"covariate": "past"}, {}),
    "several": ({"covariate": ["past", "age"]}, {}),
    "a category": ({"covariate": "plan"}, {}),
    "a prior": ({"prior": incr.bayes.Normal(0.0, 0.1)}, {}),
    "clusters": ({}, {"design": incr.Randomized(cluster="store")}),
    "segments": ({}, {"by": "plan"}),
    "an encouragement": ({}, {"design": incr.Encouragement(uptake="took", exclusion="none")}),
    "no experiment": ({}, {"design": incr.Observational(adjust=["age"])}),
    "a look": (
        {},
        {
            "design": HALVES,
            "exposed": "day",
            "sequential": incr.Sequential(method="asymptotic", expected_units=600),
        },
    ),
}


@pytest.fixture(scope="module")
def stored():
    """The same rows in a warehouse."""
    return ibis.duckdb.connect().create_table("users", USERS.to_arrow())


def analyze(data, *, column="spend", limits=LIMITS, metric=None, **given):
    metrics = [incr.mean(column, name="spend", **limits, **(metric or {}))]
    return incr.analyze(data, metrics=metrics, **CALL, **given)


def noted(result):
    """The one note on limits; None without it."""
    notes = [note for note in result.notes if note.code == "values_limited"]
    assert len(notes) <= 1
    return notes[0] if notes else None


def moved(result):
    """The counts of that note, over all segments."""
    note = noted(result)
    return note and {
        name: note.details[name] for name in ("cap", "floor", "cut", "raised", "units")
    }


def counted(table):
    """What the note should say, counted from the rows."""

    def by_arm(hit):
        return {arm: table.filter((pl.col("arm") == arm) & hit).height for arm in "ct"}

    cut, raised = pl.col("spend") > LIMITS["cap"], pl.col("spend") < LIMITS["floor"]
    return LIMITS | {"cut": by_arm(cut), "raised": by_arm(raised), "units": by_arm(pl.lit(1) == 1)}


@pytest.mark.parametrize("name", COMBINED)
def test_a_limit_does_what_limiting_the_column_would_and_says_so(name):
    metric, given = COMBINED[name]
    found = analyze(USERS, metric=metric, **given)
    by_hand = analyze(USERS.with_columns(BY_HAND), limits={}, metric=metric, **given)
    assert found.rows == by_hand.rows and found.rows[0].effect is not None
    assert (moved(found), moved(by_hand)) == (counted(USERS), None)


def test_the_total_over_days_is_limited_and_not_each_day():
    found = analyze(DAYS, metric={"days": 2}, **WINDOW)
    totals = USERS.with_columns(spend=2 * pl.col("spend"))
    assert found.rows == analyze(totals.with_columns(BY_HAND), limits={}).rows
    assert moved(found) == counted(totals)
    with pytest.raises(incr.Unsupported) as refused:  # a day's running total has no limit
        analyze(DAYS, trend="cumulative", **WINDOW)
    assert refused.value.field == "cap" and "without cap= and floor=" in refused.value.route


def test_segments_are_counted_beside_the_total():
    parts = {name: USERS.filter(plan=name) for name in ("free", "pro")}
    whole = incr.summarize(USERS, metrics=[incr.mean("spend", **LIMITS)], by="plan", **CALL)
    for found in (analyze(USERS, by="plan"), incr.analyze(whole, control="c", by="plan")):
        for name, held in noted(found).details["segments"].items():
            assert LIMITS | held == counted(parts[name])
    assert "segments" not in noted(analyze(USERS)).details


def test_an_arm_that_is_limited_more_often_is_told():
    arm, plain = pl.col("arm") == "t", {"cap": 100.0}
    for share, differs in ((0, False), (30, True)):  # 10 of 240 against 10, or against 40
        high = pl.col("unit") // 2 < pl.when(arm).then(10 + share).otherwise(10)
        table = USERS.with_columns(spend=pl.when(high).then(200.0).otherwise("spend"))
        note = noted(analyze(table, limits=plain))
        chance = chi2_contingency([[10, 230], [10 + share, 230 - share]], correction=False).pvalue
        assert note.details["p_value"]["cut"] == pytest.approx(chance, rel=1e-9)
        assert ("may hide an effect" in note.message) == differs
        stores = incr.Randomized(cluster="store")  # whose units are limited together: no test
        clustered = noted(analyze(table, limits=plain, design=stores))
        assert clustered.details["p_value"]["cut"] is None
        assert "may hide an effect" not in clustered.message


def test_a_missing_value_is_settled_first():
    gaps = USERS.with_columns(spend=pl.when(pl.col("unit") % 5 != 0).then("spend"))
    filled, kept = gaps.with_columns(pl.col("spend").fill_null(0.0)), gaps.drop_nulls()
    assert moved(analyze(gaps, metric={"missing": "zero"})) == counted(filled)
    assert moved(analyze(gaps, metric={"missing": "skip"})) == counted(kept)


def test_a_value_at_the_limit_is_not_moved(stored):
    ends = {"cap": USERS["spend"].max(), "floor": USERS["spend"].min()}
    for table in (USERS, stored):
        found = analyze(table, limits=ends)
        assert noted(found) is None and found.rows == analyze(table, limits={}).rows


def test_parts_and_a_warehouse_count_alike(stored):
    call = {"metrics": [incr.mean("spend", **LIMITS)], **CALL}
    parts = [incr.summarize(part, by="plan", **call) for part in (USERS[:100], USERS[100:])]
    for given in ({}, {"by": "plan"}):
        assert moved(incr.analyze(parts[0] + parts[1], control="c", **given)) == counted(USERS)
    for given in ({}, {"design": incr.Randomized(cluster="store")}):
        found = analyze(stored, **given)
        assert moved(found) == counted(USERS)
        assert found.rows[0].lift == pytest.approx(analyze(USERS).rows[0].lift, rel=1e-9)


def test_a_saved_look_keeps_its_limits(tmp_path):
    given = COMBINED["a look"][1]
    analyze(USERS[:240], **given).save(tmp_path / "look")
    before = incr.load(tmp_path / "look")
    high = USERS[:240].filter(pl.col("spend") > LIMITS["cap"])["unit"][0]
    higher = USERS.with_columns(spend=pl.col("spend") + 50 * (pl.col("unit") == high))
    after = incr.analyze(higher, previous=before)  # what the look read is the same: the cap
    assert after.rows == incr.analyze(USERS, previous=before).rows
    assert moved(after) == counted(USERS)
    with pytest.raises(incr.InvalidArgument):  # so no other cap can be given
        incr.analyze(USERS, previous=before, metrics=[incr.mean("spend", cap=20.0)])
