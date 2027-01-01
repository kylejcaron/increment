"""The same analysis when the rows stay in a warehouse, on DuckDB in memory.

Identical rows give identical results as a dataframe and as a table; an exposure log with events
gives what the per-unit values worked out here, row by row in Python, give as a dataframe; and
definitions in YAML give what the same `Exposures` and `Spec` give when written by hand.
"""

import itertools
import json
import math
from collections import defaultdict
from dataclasses import fields, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import combinations
from types import SimpleNamespace

import ibis
import numpy as np
import polars as pl
import pytest
from ibis import _
from scipy import stats

import increment as incr
from increment import measure
from increment.errors import IncrementError
from increment.result import ResultRow
from increment.warehouse.api import armed
from increment.warehouse.api import pilot as sum_pilot
from increment.warehouse.api import units as fetch_units
from increment.warehouse.statement import CAREFUL, Statement

from .warehouse_support import POSTGRES, connect

RNG = np.random.default_rng(5)
N = 480
ARM = np.where(RNG.random(N) < 0.45, "a", np.where(RNG.random(N) < 0.6, "b", "c"))
Y = np.round(RNG.lognormal(2.0, 0.5, N) * (1.0 + 0.06 * (ARM == "b")), 2)
CATEGORY = np.array(["free", "pro", "team"])[RNG.integers(0, 3, N)]
HOLES = RNG.random(N) < 0.1
USERS = pl.DataFrame(
    {
        "id": [f"u{i:03d}" for i in range(N)],
        "arm": ARM,
        "y": Y,
        "w": RNG.poisson(3.0, N) + 1,
        "far": Y + 1e8,
        "few": RNG.random(N) < 0.04,
        "often": RNG.random(N) < 0.4,
        "before": np.round(Y * RNG.uniform(0.5, 1.5, N), 2),
        "gappy": pl.Series([None if hole else y for hole, y in zip(HOLES, Y, strict=True)]),
        "plan": pl.Series([None if hole else y for hole, y in zip(HOLES, CATEGORY, strict=True)]),
        "plan_known": CATEGORY,
        "shop": [f"{arm}{i % 14}" for i, arm in enumerate(ARM)],
        "took": RNG.random(N) < np.where(ARM == "a", 0.1, 0.7),
        "at": [datetime(2025, 3, 1) + timedelta(hours=i % 100, minutes=i) for i in range(N)],
    }
)
DAYS = pl.concat(
    [
        USERS.select(
            "id",
            "arm",
            "plan_known",
            "took",
            on=pl.col("at").dt.date(),
            day=pl.lit(date(2025, 3, 1) + timedelta(days=k)),
            y=pl.Series(np.round(Y * RNG.random(N), 2)),
            w=pl.lit(1),
            often=pl.Series(RNG.random(N) < 0.2),
        )
        for k in range(8)
    ]
)


def hour(day: int, at: int, minute: int = 0) -> datetime:
    return datetime(2025, 3, day, at, minute)


# Each user is exposed on 3 March at 09:00 and is one case of a step; `zz` is enrolled nowhere.
STEP_USERS = pl.DataFrame(
    {"user": [f"s{i:02d}" for i in range(1, 17)], "arm": ["a", "b"] * 8, "seen": [hour(3, 9)] * 16}
)
STEP_LOG = pl.DataFrame(
    [
        ("s01", "view", hour(3, 10), "x"),
        ("s01", "cart", hour(4, 14), "x"),
        ("s01", "buy", hour(4, 13, 59), "x"),
        ("s02", "view", hour(3, 10), "x"),
        ("s02", "cart", hour(4, 14), "x"),
        ("s02", "buy", hour(4, 14), "x"),
        ("s03", "cart", hour(3, 8), "x"),
        ("s03", "view", hour(3, 10), "x"),
        ("s03", "buy", hour(3, 11), "x"),
        ("s04", "view", hour(3, 9), "x"),
        ("s04", "cart", hour(3, 10), "x"),
        ("s05", "view", hour(3, 10), "x"),
        ("s05", "cart", hour(3, 9, 30), "x"),
        ("s05", "cart", hour(5, 12), "x"),
        ("s05", "buy", hour(5, 11), "x"),
        ("s05", "buy", hour(6, 8), "x"),
        ("s06", "view", hour(3, 10), "x"),
        ("s06", "cart", hour(10, 10), "x"),
        ("s07", "view", hour(4, 12), "x"),
        ("s07", "cart", hour(4, 12), "x"),
        ("s07", "buy", hour(4, 12), "x"),
        ("s08", "buy", hour(4, 10), "x"),
        ("s09", "view", hour(3, 10), "x"),
        ("s09", "cart", hour(3, 11), None),
        ("s09", "buy", hour(3, 12), "x"),
        ("s11", "review", hour(4, 8), "x"),
        ("s12", "review", hour(3, 23), "x"),
        ("s13", "view", hour(4, 10), "x"),
        ("s13", "review", hour(4, 9), "x"),
        ("s14", "view", hour(4, 10), "x"),
        ("s14", "review", hour(4, 11), "x"),
        ("s15", "view", hour(3, 10), "x"),
        ("s15", "cart", hour(5, 2), "x"),
        ("s16", "view", hour(3, 10), "x"),
        ("s16", "enter", hour(4, 10), "x"),
        ("s16", "cart", hour(4, 11), "x"),
        ("zz", "view", hour(12, 0), "x"),  # the log is complete through 12 March
    ],
    schema=["user", "kind", "at", "note"],
    orient="row",
)
STEP_ORDERS = pl.DataFrame(  # dates without a time
    {
        "user": ["s01", "s02", "s05", "s08", "s11", "s12", "s13", "s14", "s15", "zz"],
        "on": [date(2025, 3, d) for d in (4, 3, 5, 4, 4, 4, 4, 4, 4, 12)],
    }
)
STEP_DAYS = {
    "start": date(2025, 3, 3),
    "end": date(2025, 3, 3),
    "observed_through": date(2025, 3, 12),
}
EDGE_USERS = pl.DataFrame(
    {
        "user": ["e1", "e2", "e3", "e4"],
        "arm": ["a", "b", "a", "b"],
        "seen": [hour(14, 9)] * 2 + [hour(15, 9)] * 2,
    }
)
EDGE_LOG = pl.DataFrame(  # its last day, 21 March, may be a part of one: whole through the 20th
    [
        ("e1", "view", hour(14, 10)),
        ("e1", "cart", hour(15, 10)),
        ("e2", "view", hour(14, 10)),
        ("e3", "view", hour(15, 10)),
        ("e3", "cart", hour(16, 10)),
        ("e4", "view", hour(15, 10)),
        ("zz", "view", hour(21, 10)),
    ],
    schema=["user", "kind", "at"],
    orient="row",
)
EDGE_ORDERS = pl.DataFrame(
    {"user": ["e1", "e3", "zz"], "on": [date(2025, 3, 16), date(2025, 3, 21), date(2025, 3, 23)]}
)
# Every row after exposure and inside its window, so that the order alone decides.
STEP_RNG = np.random.default_rng(11)
RANDOM_USERS = pl.DataFrame(
    {
        "user": [f"r{i:02d}" for i in range(60)],
        "arm": ["a", "b"] * 30,
        "seen": [hour(3, 9)] * 60,
    }
)
RANDOM_LOG = pl.DataFrame(
    [
        (
            f"r{u:02d}",
            str(STEP_RNG.choice(["view", "cart", "buy"])),
            hour(3, 10) + timedelta(hours=int(STEP_RNG.integers(0, 100))),
        )
        for u in range(60)
        for _row in range(STEP_RNG.integers(0, 7))
    ]
    + [("zz", "view", hour(12, 0))],
    schema=["user", "kind", "at"],
    orient="row",
)
RANDOM_ORDERS = pl.DataFrame(
    {
        "user": [f"r{u:02d}" for u in STEP_RNG.integers(0, 60, 40)] + ["zz"],
        "on": [date(2025, 3, 3) + timedelta(days=int(d)) for d in STEP_RNG.integers(0, 5, 40)]
        + [date(2025, 3, 12)],
    }
)


@pytest.fixture(scope="module")
def con():
    con = connect()
    con.create_table("users", USERS.to_arrow())
    con.create_table("days", DAYS.to_arrow())
    con.create_table("log", LOG.to_arrow())
    con.create_table("events", EVENTS.to_arrow())
    con.create_table("step_users", STEP_USERS.to_arrow())
    con.create_table("step_log", STEP_LOG.to_arrow())
    con.create_table("step_orders", STEP_ORDERS.to_arrow())
    con.create_table("step_none", STEP_LOG.head(0).to_arrow())
    con.create_table("edge_users", EDGE_USERS.to_arrow())
    con.create_table("edge_log", EDGE_LOG.to_arrow())
    con.create_table("edge_orders", EDGE_ORDERS.to_arrow())
    con.create_table("random_users", RANDOM_USERS.to_arrow())
    con.create_table("random_log", RANDOM_LOG.to_arrow())
    con.create_table("random_orders", RANDOM_ORDERS.to_arrow())
    return con


def near(one: object, other: object) -> bool:
    if isinstance(one, float) and isinstance(other, float):
        return one == other or math.isclose(one, other, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(one, ResultRow) and isinstance(other, ResultRow):
        return all(near(getattr(one, name.name), getattr(other, name.name)) for name in fields(one))
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(near(one[name], other[name]) for name in one)
    if isinstance(one, list | tuple) and isinstance(other, list | tuple):
        return len(one) == len(other) and all(map(near, one, other))
    return one == other


# What events and their days say of the units, and a table of values cannot.
OF_EVENTS = ("window_not_over", "values_skipped", "events_skipped", "exposed_before_start")


def assert_same(found: incr.Result, expected: incr.Result, *, but: tuple[str, ...] = ()) -> None:
    """Every number, word and note of a result, except the notes named in `but`."""
    assert len(found.rows) == len(expected.rows) > 0
    for mine, theirs in zip(found.rows, expected.rows, strict=True):
        for one in fields(ResultRow):
            held = getattr(mine, one.name), getattr(theirs, one.name)
            assert near(*held), (mine.metric, mine.arm, mine.date, one.name, *held)
    assert found.decision == expected.decision
    assert found.sample_ratio.counts == expected.sample_ratio.counts
    assert near(found.sample_ratio.p_value, expected.sample_ratio.p_value)
    kept = [note.code for note in found.notes if note.code not in but]
    assert kept == [note.code for note in expected.notes if note.code not in but]


# A table with a row per unit


def gap_of_largest(treated: np.ndarray, control: np.ndarray) -> dict:
    return {"estimate": float(np.max(treated) - np.max(control))}


MEAN = incr.mean("y")
INDEX = incr.surrogate.fit(USERS, outcome="y", short_term=["w", "often"], covariate=["before"])
PLAIN = [
    incr.mean("y", role="primary", better="higher"),
    incr.ratio("y", "w", role="secondary"),
    incr.conversion("few", role="secondary"),
    incr.conversion("often", role="secondary"),
    incr.mean("far", role="secondary"),
]
SHARES = {"a": 0.45, "b": 0.33, "c": 0.22}
SHARED = {
    "plain": {"metrics": PLAIN},
    "exact": {"metrics": [incr.conversion("few", method="exact")]},
    "levels and sides": {"metrics": PLAIN, "alpha": 0.1, "fdr": 0.2, "alternative": "greater"},
    "margins": {
        "metrics": [
            incr.mean("y", role="guardrail", better="higher", margin_lift=0.1),
            incr.mean("w", role="guardrail", better="lower", margin_diff=0.3),
        ]
    },
    "segments": {"metrics": PLAIN, "by": "plan_known"},
    "segments with nulls": {"metrics": [MEAN], "by": "plan"},
    "segments, corrected": {
        "metrics": [MEAN],
        "by": "plan_known",
        "segment_correction": "fdr",
        "segment_fdr": 0.2,
    },
    "clusters": {
        "metrics": [MEAN, incr.ratio("y", "w"), incr.conversion("often")],
        "design": incr.Randomized(cluster="shop"),
    },
    "clusters by segment": {
        "metrics": [MEAN, incr.ratio("y", "w"), incr.conversion("often")],
        "design": incr.Randomized(cluster="shop"),
        "by": "plan",
    },
    "clusters with covariates": {
        "metrics": [
            incr.mean("y", covariate="before"),
            incr.ratio("y", "w", covariate=["before", "often"]),
            incr.mean("y", covariate="gappy", covariate_missing="mean", name="filled"),
        ],
        "design": incr.Randomized(cluster="shop"),
        "by": "plan_known",
    },
    "shares": {"metrics": [MEAN], "design": incr.Randomized(allocation=SHARES), "unit": "id"},
    "one covariate": {
        "metrics": [
            incr.mean("y", covariate="before"),
            incr.ratio("y", "w", covariate="before"),
            incr.conversion("often", covariate="before"),
        ]
    },
    "one covariate by segment": {
        "metrics": [incr.mean("y", covariate="before")],
        "by": "plan_known",
    },
    "gaps in a covariate": {
        "metrics": [
            incr.mean("y", covariate="gappy", covariate_missing=way, name=way)
            for way in ("mean", "zero")
        ]
    },
    "gaps that have an effect": {
        "metrics": [incr.mean("y", covariate=["gappy", "plan"], covariate_missing="indicator")]
    },
    "several covariates": {"metrics": [incr.mean("y", covariate=["before", "plan_known"])]},
    "limits": {"metrics": [incr.mean("y", cap=15.0, floor=3.0, covariate="before")]},
    "gaps skipped": {"metrics": [incr.mean("gappy", missing="skip")]},
    "gaps as zero": {"metrics": [incr.mean("gappy", missing="zero", covariate="before")]},
    "a prior": {"metrics": [incr.mean("y", prior=incr.bayes.Normal(0.0, 0.05))]},
    "a long-term index": {"metrics": [incr.long_term(INDEX, covariate="before")]},
    "a quantile": {"metrics": [incr.quantile("y", 0.9)]},
    "a statistic of your own": {"metrics": [incr.custom("y", gap_of_largest, name="largest")]},
    "looks": {
        "metrics": [incr.conversion("often")],
        "design": incr.Randomized(allocation=SHARES, scheme="independent"),
        "sequential": incr.Sequential(method="exact"),
        "unit": "id",
        "exposed": "at",
    },
    "encouraged": {
        "metrics": [MEAN, incr.conversion("often")],
        "design": incr.Encouragement(uptake="took", exclusion="it does nothing else"),
    },
    "encouraged by cluster": {
        "metrics": [MEAN, incr.conversion("often")],
        "design": incr.Encouragement(uptake="took", exclusion="none", cluster="shop"),
    },
    "chosen": {
        "metrics": [MEAN],
        "design": incr.Observational(adjust=["before", "plan_known"]),
        "unit": "id",
    },
}


IN_CLOUDS = (
    "plain",
    "segments with nulls",
    "clusters by segment",
    "clusters with covariates",
    "one covariate by segment",
    "gaps in a covariate",
    "limits",
    "looks",
    "encouraged",
)


@pytest.mark.parametrize(
    "given",
    [
        pytest.param(given, id=name, marks=[pytest.mark.cloud] if name in IN_CLOUDS else [])
        for name, given in SHARED.items()
    ],
)
def test_a_table_gives_what_the_same_dataframe_gives(given, con):
    given = {"arm": "arm", "control": "a"} | given
    found = incr.analyze(con.table("users"), **given)
    assert_same(found, incr.analyze(USERS, **given), but=("skewed_segments",))  # needs every value


def test_summaries_of_clusters_with_covariates_give_what_the_dataframe_gives(con, tmp_path):
    given = {
        "metrics": [
            incr.mean("y", covariate="before"),
            incr.ratio("y", "w", covariate=["before", "often"]),
        ],
        "arm": "arm",
        "control": "a",
        "design": incr.Randomized(cluster="shop"),
    }
    expected = incr.analyze(USERS, **given)
    incr.summarize(con.table("users"), **given).save(tmp_path / "saved")
    half = pl.col("shop").str.slice(1).cast(pl.Int64) % 2 == 0  # half of each arm's shops
    parts = [incr.summarize(USERS.filter(one), **given) for one in (half, ~half)]
    for summary in (incr.load(tmp_path / "saved"), parts[0] + parts[1]):
        assert_same(incr.analyze(summary, control="a"), expected)


def test_a_warehouse_that_loses_digits_fills_a_gap_as_the_same_value_and_adjusts_nothing(
    con, monkeypatch
):
    monkeypatch.delitem(CAREFUL, "duckdb")  # a plain SUM, as most warehouses have
    given = {"arm": "arm", "control": "a", "design": incr.Randomized(cluster="shop")}
    metric = incr.mean("y", covariate="price", covariate_missing="mean")
    gaps = pl.when(pl.int_range(pl.len()) % 5 == 0).then(None).otherwise(0.1)
    priced = USERS.with_columns(price=gaps.cast(pl.Float64))
    table = con.create_table("priced", priced.to_arrow(), overwrite=True)
    found = incr.analyze(table, metrics=[metric], **given)
    plain = incr.analyze(priced, metrics=[metric], **given)
    assert "constant_covariate" in {note.code for note in found.notes}
    shown = ("lift", "lift_lower", "lift_upper")
    for row, other in zip(found.rows, plain.rows, strict=True):
        assert [getattr(row, name) for name in shown] == pytest.approx(
            [getattr(other, name) for name in shown], rel=1e-9
        )


def test_a_category_with_whole_clusters_is_refused_before_rows_are_read(con):
    given = {"arm": "arm", "control": "a", "design": incr.Randomized(cluster="shop")}
    with pytest.raises(incr.Unsupported) as refused:
        incr.analyze(con.table("users"), metrics=[incr.mean("y", covariate="plan")], **given)
    assert refused.value.field == "covariate"


def test_a_gap_under_the_default_rule_from_a_warehouse_offers_mean_and_zero(con):
    given = {"arm": "arm", "control": "a", "design": incr.Randomized(cluster="shop")}
    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(con.table("users"), metrics=[incr.mean("y", covariate="gappy")], **given)
    offered = {rule for rule in ("indicator", "mean", "zero") if repr(rule) in refused.value.route}
    assert offered == {"mean", "zero"}


def test_gaps_more_common_in_treated_shops_are_noted_on_every_way_in_with_segments(con, tmp_path):
    shop = USERS["shop"].to_numpy()
    rng = np.random.default_rng(5)
    share = {
        one: rng.uniform(0.0, 0.2) if one[0] == "a" else rng.uniform(0.3, 0.5) for one in set(shop)
    }
    gone = rng.random(len(shop)) < np.array([share[one] for one in shop])
    data = USERS.select("arm", "shop", "y", "plan_known", "before").with_columns(
        lacking=pl.when(pl.Series(gone)).then(None).otherwise(pl.col("before"))
    )
    con.create_table("lacking", data.to_arrow(), overwrite=True)
    given = {
        "metrics": [incr.mean("y", covariate="lacking", covariate_missing="mean")],
        "arm": "arm",
        "control": "a",
        "design": incr.Randomized(cluster="shop"),
        "by": "plan_known",
    }
    whole = pl.DataFrame({"shop": shop, "gone": gone, "arm": USERS["arm"]})
    shares = whole.group_by("shop", "arm").agg(pl.col("gone").mean())
    by_arm = [shares.filter(pl.col("arm") == arm)["gone"].to_numpy() for arm in ("a", "b", "c")]
    expected = min(
        stats.ttest_ind(by_arm[j], by_arm[i], equal_var=False).pvalue
        for i, j in combinations(range(3), 2)
    )
    incr.summarize(data, **given).save(tmp_path / "saved")
    for result in (
        incr.analyze(data, **given),
        incr.analyze(con.table("lacking"), **given),
        incr.analyze(incr.load(tmp_path / "saved"), control="a", by="plan_known"),
    ):
        (note,) = [one for one in result.notes if one.code.startswith("covariate_")]
        assert note.code == "covariate_gaps_differ_by_arm" and "indicator" not in note.message
        assert note.details["p_value"] == pytest.approx(expected, rel=1e-9)


ENCOURAGED = incr.Encouragement(uptake="took", exclusion="it does nothing else")


@pytest.mark.parametrize(
    ("took", "design"),
    [
        (pl.col("took").cast(pl.Int64) * 2, ENCOURAGED),
        (pl.when(pl.col("y") > 5.0).then("took"), ENCOURAGED),
        (pl.lit("yes"), ENCOURAGED),
        (pl.col("took"), replace(ENCOURAGED, uptake_days=2)),
    ],
    ids=["not binary", "gaps", "text", "days without a day"],
)
def test_uptake_that_a_dataframe_refuses_a_table_refuses_too(took, design, con):
    users = USERS.with_columns(took=took)
    table = con.create_table("odd_uptake", users.to_arrow(), overwrite=True)
    given = {"arm": "arm", "control": "a", "metrics": [MEAN], "design": design}
    refused = []
    for data in (users, table):
        with pytest.raises(IncrementError) as caught:
            incr.analyze(data, **given)
        refused.append((caught.value.code, caught.value.field))
    assert refused[0] == refused[1]


@pytest.mark.parametrize(
    ("trend", "by"),
    [
        ("daily", "plan_known"),
        ("cumulative", None),
        pytest.param("completed", "plan_known", marks=pytest.mark.cloud),
    ],
)
def test_a_table_of_days_gives_what_the_same_dataframe_gives(trend, by, con):
    metrics = [incr.mean("y", days=3), incr.ratio("y", "w", days=3), incr.conversion("often")]
    given = {"arm": "arm", "control": "a", "unit": "id", "date": "day", "exposed": "on"}
    given |= {"metrics": metrics, "trend": trend, "by": by}
    assert_same(incr.analyze(con.table("days"), **given), incr.analyze(DAYS, **given))


@pytest.mark.cloud
def test_a_summary_made_in_the_warehouse_serves_every_split(con):
    metrics = [*PLAIN[:4], incr.long_term(INDEX, covariate="before")]
    given = {"metrics": metrics, "control": "a"}
    summary = incr.summarize(con.table("users"), arm="arm", by=["plan_known", "shop"], **given)
    for by in (None, "plan_known", "shop"):
        expected = incr.analyze(USERS, arm="arm", by=by, **given)
        assert_same(incr.analyze(summary, by=by, **given), expected, but=("skewed_segments",))


@pytest.mark.cloud
def test_a_clustered_summary_counts_each_cluster_once_in_every_row(con):
    given = {
        "metrics": [MEAN, incr.conversion("often")],
        "control": "a",
        "design": incr.Randomized(cluster="shop"),
    }
    summary = incr.summarize(con.table("users"), arm="arm", by=["plan_known", "plan"], **given)
    for by in (None, "plan_known", "plan"):
        expected = incr.analyze(USERS, arm="arm", by=by, **given)
        assert_same(incr.analyze(summary, by=by, **given), expected, but=("skewed_segments",))


@pytest.mark.parametrize("call", [incr.analyze, incr.summarize])
@pytest.mark.parametrize(
    "metric",
    [
        incr.mean("y", covariate="gappy"),
        incr.mean("gappy", covariate="empty", missing="skip"),
        incr.mean("gappy", covariate="empty", missing="zero"),
    ],
    ids=["a gap", "gaps in both", "gaps in both, one counted as zero"],
)
def test_a_gap_in_a_covariate_is_refused_as_for_a_dataframe(metric, call, con):
    """Only units that the metric counts need a covariate."""
    empty = pl.when(pl.col("y") > 5.0).then("before")
    users = USERS.with_columns(empty=empty)
    table = con.create_table("gaps", users.to_arrow(), overwrite=True)
    refused = []
    for data in (users, table):
        with pytest.raises(IncrementError) as caught:
            call(data, arm="arm", control="a", metrics=[metric])
        refused.append(caught.value)
    assert str(refused[0]) == str(refused[1])
    assert refused[0].field == "covariate" and refused[0].details["rows"] > 0


def test_a_gap_that_no_counted_unit_has_is_no_gap(con):
    users = USERS.with_columns(gappy_too=pl.when(pl.col("gappy").is_not_null()).then("before"))
    table = con.create_table("no_gaps", users.to_arrow(), overwrite=True)
    metric = incr.mean("gappy", covariate="gappy_too", missing="skip")
    given = {"arm": "arm", "control": "a", "metrics": [metric]}
    assert_same(incr.analyze(table, **given), incr.analyze(users, **given))


# An exposure log and tables of events

DAY = timedelta(days=1)
START, END, SEEN = date(2025, 3, 3), date(2025, 3, 8), date(2025, 3, 10)
HOUR = 3600


def _logged() -> pl.DataFrame:
    """Units enter over ten days, some before the first day or after the last, some again."""
    rows = []
    for i in range(260):
        first = datetime(2025, 3, 1) + timedelta(seconds=int(RNG.integers(0, 9 * 24 * HOUR)))
        times = [first, first + timedelta(hours=30)] if i % 10 == 0 else [first]
        rows += [(f"u{i}", "ab"[i % 2], at, f"s{i % 2}{i % 17}") for at in times]
    return pl.DataFrame(rows, schema=["user", "arm", "at", "shop"], orient="row")


def _happened() -> pl.DataFrame:
    rows = [
        (
            f"u{RNG.integers(0, 270)}",
            datetime(2025, 2, 24) + timedelta(seconds=int(RNG.integers(0, 20 * 24 * HOUR))),
            None if RNG.random() < 0.05 else round(float(RNG.lognormal(1.0, 0.8)), 2),
            ["paid", "seen"][RNG.integers(0, 2)],
        )
        for _row in range(5000)
    ]
    return pl.DataFrame(rows, schema=["user", "ts", "amount", "kind"], orient="row")


LOG, EVENTS = _logged(), _happened()
# Some at the instant of exposure, and some of both kinds at one instant just before it.
EVENTS = pl.concat([EVENTS, LOG[:9].select("user", ts="at", amount=50.0, kind=pl.lit("paid"))])
JUST = LOG[20:60].select("user", ts=pl.col("at") - timedelta(seconds=1), amount=1.0)
EVENTS = pl.concat([EVENTS, *(JUST.with_columns(kind=pl.lit(kind)) for kind in ("seen", "paid"))])


@pytest.fixture(scope="module")
def logs(con):
    return con.table("log"), measure.Events(con.table("events"), time="ts")


def exposures(logs, measures: dict, **given: object) -> incr.Exposures:
    log, _events = logs
    given = {"start": START, "end": END, "observed_through": SEEN} | given
    return incr.Exposures(log, unit="user", arm="arm", exposed="at", measures=measures, **given)


def enrolled(offset: float = 0.0) -> dict[str, datetime]:
    """Each unit's first exposure inside the enrolment window, on the clock of days."""
    clock = timedelta(hours=offset)
    found: dict[str, datetime] = {}
    for user, at in LOG.select("user", pl.col("at") + clock).iter_rows():
        found[user] = min(at, found.get(user, at))
    return {user: at for user, at in found.items() if START <= at.date() <= END}


def worked_out(rule: object, first: int, last: int | None, offset: float = 0.0) -> dict:
    """By unit what `rule` makes of its rows after exposure, on days `first` to `last` after it;
    null while day `last` is not over.
    """
    clock, rows = timedelta(hours=offset), defaultdict(list)
    for user, ts, amount, kind in EVENTS.iter_rows():
        rows[user].append((ts + clock, amount, kind))
    found = {}
    for user, at in enrolled(offset).items():
        day = at.date()
        edge = SEEN if last is None else day + last * DAY
        held = [
            (ts, amount, kind)
            for ts, amount, kind in rows[user]
            if ts > at and day + first * DAY <= ts.date() <= min(edge, SEEN)
        ]
        seen = (min(edge, SEEN) - day).days + 1
        found[user] = rule(held, seen) if edge <= SEEN else None
    return found


def amounts(rows: list) -> list[float]:
    return [amount for _ts, amount, _kind in rows if amount is not None]


AMOUNT = {"column": "amount", "missing": "skip"}


def by_hand(values: dict[str, dict], offset: float = 0.0) -> pl.DataFrame:
    users = list(enrolled(offset))
    arm = dict(LOG.select("user", "arm").iter_rows())
    columns = {
        name: pl.Series([held[user] for user in users], dtype=pl.Float64)
        for name, held in values.items()
    }
    return pl.DataFrame({"user": users, "arm": [arm[user] for user in users], **columns})


@pytest.mark.cloud
def test_covariates_segments_and_clusters_are_read_before_exposure(logs):
    log, events = logs
    data = exposures(
        logs,
        {
            "x": measure.total(events, days=4, **AMOUNT),
            "before": measure.total(events, pre_days=5, **AMOUNT),
            "last_kind": measure.latest(events, "kind"),
        },
    )
    before, last_kind, shop = {}, {}, {}
    for user, at in enrolled().items():
        earlier = [row for row in EVENTS.filter(user=user).iter_rows() if row[1] < at]
        recent = [amount for _u, ts, amount, _k in earlier if ts.date() >= at.date() - 5 * DAY]
        before[user] = math.fsum(amount for amount in recent if amount is not None)
        last_kind[user] = max(((ts, kind) for _u, ts, _a, kind in earlier), default=(0, None))[1]
        shop[user] = LOG.filter(user=user, at=at)["shop"][0]
    frame = by_hand(
        {"x": worked_out(lambda r, _days: math.fsum(amounts(r)), 0, 3), "before": before}
    )
    more = [
        pl.Series(name, [held[user] for user in frame["user"]], dtype=pl.String)
        for name, held in (("last_kind", last_kind), ("shop", shop))
    ]
    frame = frame.with_columns(*more)
    metric = incr.mean("x", covariate="before")
    given = {"control": "a"}
    for more in ({"by": "last_kind"}, {"design": incr.Randomized(cluster="shop")}):
        metrics = [metric] if "by" in more else [incr.mean("x")]
        skipping = [replace(one, missing="skip") for one in metrics]
        found = incr.analyze(data, metrics=metrics, **given, **more)
        expected = incr.analyze(frame, arm="arm", unit="user", metrics=skipping, **given, **more)
        assert_same(found, expected, but=OF_EVENTS)


def test_a_log_reads_an_index_covariate_before_exposure_and_the_rest_after(logs):
    _, events = logs
    data = exposures(
        logs,
        {
            "x": measure.total(events, days=4, **AMOUNT),
            "before": measure.total(events, pre_days=5, **AMOUNT),
        },
    )
    history = pl.DataFrame({"y": Y, "x": USERS["w"], "before": USERS["before"]})
    fit = {"outcome": "y", "short_term": ["x"], "covariate": ["before"]}
    metric = incr.long_term(incr.surrogate.fit(history, **fit))
    spec = incr.Spec(metrics=[metric], control="a")
    frame = data.units(spec, keep=["x", "before"])

    found = incr.analyze(data, spec)

    # As a table, a unit whose window is not over is a gap.
    skipping = [replace(metric, missing="skip")]
    expected = incr.analyze(frame, metrics=skipping, control="a", arm="arm", unit="user")
    assert_same(found, expected, but=OF_EVENTS)


def test_a_log_of_a_past_experiment_is_checked_as_its_units_are(logs):
    _, events = logs
    data = exposures(
        logs,
        {
            "y": measure.total(events, days=6, **AMOUNT),
            "x": measure.total(events, days=4, **AMOUNT),
            "before": measure.total(events, pre_days=5, **AMOUNT),
        },
    )
    history = pl.DataFrame({"y": Y, "x": USERS["w"], "before": USERS["before"]})
    index = incr.surrogate.fit(history, outcome="y", short_term=["x"], covariate=["before"])
    frame = data.units(incr.Spec(metrics=[incr.mean("y")], control="a"), keep=["x", "before"])
    given = {"control": "a", "missing": "skip"}

    [found] = incr.surrogate.check(index, {"e": data}, **given).experiments

    # A table beside the log that names its arm otherwise is checked in a call of its own.
    renamed = frame.rename(variant="arm")
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"log": data, "rows": renamed}, arm="variant", **given)
    assert (refused.value.code, refused.value.field) == ("conflicting_option", "arm")
    assert "check this one in a call of its own" in refused.value.route
    apart = incr.surrogate.check(index, {"log": data}, **given)
    apart += incr.surrogate.check(index, {"rows": renamed}, arm="variant", unit="user", **given)
    assert [one.experiment for one in apart.experiments] == ["log", "rows"]

    bare = exposures(logs, {"x": measure.total(events, days=4, **AMOUNT)})
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check(index, {"e": bare}, control="a")
    assert refused.value.code == "unknown_column" and "measures={" in refused.value.route

    check = incr.surrogate.check(index, {"e": frame}, arm="arm", unit="user", **given)
    [expected] = check.experiments
    assert found.reason is None
    for name, one, other in zip(found._fields, found, expected, strict=True):
        held = pytest.approx(other, rel=1e-9) if isinstance(other, float) else other
        assert one == held, name


@pytest.mark.cloud
@pytest.mark.parametrize(
    ("trend", "window"),
    [
        ("daily", {"days": 4}),
        ("cumulative", {"days": 4}),
        ("completed", {"days": 4}),
        ("cumulative", {"band": (1, 4)}),
        ("daily", {"band": 0}),  # from the day of entry on: no window, on both ways in
    ],
)
def test_days_since_exposure_are_those_of_a_panel(trend, window, logs):
    """The same log as a table of units and days that a user could have made."""
    users, rows = enrolled(), []
    arm = dict(LOG.select("user", "arm").iter_rows())
    totals = defaultdict(float)
    for user, ts, amount, _kind in EVENTS.iter_rows():
        if user in users and ts > users[user]:
            totals[user, ts.date()] += amount or 0.0
    for user, at in users.items():
        for k in range((SEEN - START).days + 1):
            day = START + k * DAY
            rows.append((user, arm[user], at.date(), day, totals[user, day]))
    panel = pl.DataFrame(rows, schema=["user", "arm", "on", "day", "x"], orient="row")
    found = incr.analyze(
        exposures(logs, {"x": measure.total(logs[1], column="amount", missing="zero", **window)}),
        control="a",
        metrics=[incr.mean("x")],
        trend=trend,
    )
    expected = incr.analyze(
        panel,
        arm="arm",
        control="a",
        unit="user",
        date="day",
        exposed="on",
        metrics=[incr.mean("x", **window)],
        trend=trend,
    )
    assert_same(found, expected, but=OF_EVENTS)


def test_a_unit_without_rows_before_exposure_has_what_its_measure_says(logs):
    events = logs[1]
    given = {"control": "a", "metrics": [incr.mean("spend", covariate="before")]}
    spend = measure.total(events, days=4, **AMOUNT)
    narrow = {"pre_days": 1, **AMOUNT}
    zero = exposures(logs, {"spend": spend, "before": measure.total(events, **narrow)})
    assert incr.analyze(zero, **given).rows[0].lift is not None
    no_rows, units = measure.total(events, no_rows="missing", **narrow), []
    for made, trend in ((no_rows, None), (measure.average(events, **narrow), "cumulative")):
        with pytest.raises(IncrementError) as caught:
            incr.analyze(exposures(logs, {"spend": spend, "before": made}), trend=trend, **given)
        assert (caught.value.code, caught.value.field) == ("missing_values", "covariate")
        assert ("no_rows='zero'" in caught.value.route) == (made is no_rows)
        units.append(caught.value.details["rows"])
    assert units[0] < units[1]  # by day a unit counts before its window is over


@pytest.mark.parametrize(
    "metric",
    [
        incr.mean("n"),
        incr.quantile("n", 0.5),
        incr.mean("n", covariate=["shop", "before"], covariate_missing="indicator"),
    ],
    ids=["mean", "quantile", "covariates"],
)
def test_triggered_units_are_held_to_the_planned_shares(metric, logs):
    fired = measure.occurred(logs[1], where=_.amount > 9.0)
    before = measure.count(logs[1], pre_days=7)
    data = exposures(logs, {"n": measure.count(logs[1]), "before": before}, trigger=fired)
    design = incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent")
    checks = incr.health.check(data, control="a", metrics=[metric], design=design)
    (sizes,) = (row for row in checks.rows if row.check == "triggered_arm_sizes")
    assert sizes.finding == "mismatch"


def clustered_gaps(rows=400):
    """Shops of ten users; the first few of each lack a covariate, more of them in the treated shops,
    whose first user lacks its outcome: the units that a metric keeps show in the shares."""
    rng = np.random.default_rng(3)
    shop = np.arange(rows) // 10
    pos = np.arange(rows) % 10
    treated = shop >= 20
    gappy = [
        None if p < s % (10 if t else 3) else float(v)
        for t, p, s, v in zip(treated, pos, shop, rng.normal(size=rows), strict=True)
    ]
    return pl.DataFrame(
        {
            "arm": np.where(treated, "t", "c"),
            "shop": shop,
            "y": [
                None if t and p == 0 else float(v)
                for t, p, v in zip(treated, pos, rng.normal(size=rows), strict=True)
            ],
            "s": 1.0 + rng.random(rows),
            "gappy": pl.Series(gappy, dtype=pl.Float64),
        }
    )


def test_the_gap_notes_of_whole_shops_are_the_same_on_every_way_in(con):
    metrics = [
        incr.mean("y", missing="zero", covariate="gappy", covariate_missing="mean"),
        incr.ratio("y", "s", missing="skip", covariate="gappy", covariate_missing="mean"),
    ]
    given = {"arm": "arm", "design": incr.Randomized(cluster="shop")}
    data = clustered_gaps()
    table = con.create_table("shops", data.to_arrow(), overwrite=True)

    def gap_ps(source, **given):
        notes = incr.analyze(source, metrics=metrics, control="c", **given).notes
        found = [note for note in notes if note.code == "covariate_gaps_differ_by_arm"]
        return {note.metric: note.details["p_value"] for note in found}

    lacking = data.group_by("shop", "arm").agg(pl.col("gappy").is_null().mean())
    shares = [lacking.filter(pl.col("arm") == arm)["gappy"].to_numpy() for arm in ("c", "t")]
    expected = gap_ps(data, **given)
    assert len(expected) == 2  # where a missing outcome is 0, every unit of a shop counts
    of_units = stats.ttest_ind(*shares, equal_var=False).pvalue
    assert expected["y"] == pytest.approx(of_units, rel=1e-9)
    assert gap_ps(table, **given) == pytest.approx(expected, rel=1e-9)
    summary = incr.summarize(data, metrics=metrics, control="c", **given)
    assert gap_ps(summary) == pytest.approx(expected, rel=1e-9)


def test_how_far_tables_are_loaded_can_be_read_from_them(logs):
    """The day before the last event ends what is counted, no later than `observation_end`."""
    measures = {"x": measure.total(logs[1], days=4, **AMOUNT), "n": measure.count(logs[1])}
    given = {"control": "a", "metrics": [incr.mean("x"), incr.mean("n")]}
    said = incr.analyze(exposures(logs, measures), **given)
    read = exposures(logs, measures, observed_through="latest_event", observation_end=SEEN)
    assert_same(incr.analyze(read, **given), said)
    last = EVENTS["ts"].max().date()
    open_ended = exposures(logs, measures, observed_through="latest_event")
    assert_same(
        incr.analyze(open_ended, **given),
        incr.analyze(exposures(logs, measures, observed_through=last - DAY), **given),
    )


def test_a_window_the_metric_asks_that_the_measure_does_not_have_is_refused(logs):
    """The refusal names both windows, so the analyst sees which one to change."""
    measures = {"n": measure.count(logs[1], days=7)}
    with pytest.raises(IncrementError) as caught:
        incr.analyze(exposures(logs, measures), control="a", metrics=[incr.mean("n", days=5)])
    assert "days=5" in str(caught.value) and "days=7" in str(caught.value)


def test_who_took_up_is_read_without_days_of_its_own(logs):
    """The days to take up are the design's, and a measure of uptake takes none."""
    data = exposures(logs, {"took": measure.occurred(logs[1])})
    given = {"control": "a", "design": incr.Encouragement(uptake="took", uptake_days=3)}
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, metrics=[incr.conversion("took", days=7)], **given)
    assert caught.value.route == "incr.conversion('took', ...) without days="


@pytest.mark.parametrize(
    ("plain", "windowed"),
    [
        (incr.mean("n"), incr.mean("n", days=3)),
        (incr.conversion("r"), incr.retention("r", band=(2, 4), name="r")),
        (incr.mean("later"), incr.mean("later", band=(2, 4))),
    ],
    ids=["days", "band", "band of a mean"],
)
def test_a_spec_with_its_measures_window_is_read_on_every_way_in(plain, windowed, logs, tmp_path):
    measures = {
        "n": measure.count(logs[1], days=3),
        "r": measure.occurred(logs[1], band=(2, 4)),
        "later": measure.count(logs[1], band=(2, 4)),
    }
    data = exposures(logs, measures)
    design = incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent")
    looks = incr.Sequential(method="asymptotic", expected_units=500)

    def read(metric):
        spec = incr.Spec(control="a", metrics=[metric], design=design)
        saved = incr.summarize(data, spec)
        saved.save(tmp_path / "s.json")
        beside = spec.replace(metrics=[metric, incr.quantile("n", 0.5, name="median")])
        found = [
            incr.analyze(data, spec),
            incr.analyze(saved, spec),
            incr.analyze(incr.load(tmp_path / "s.json"), spec),
            incr.analyze(data, spec, sequential=looks),
            incr.analyze(data, beside),
        ]
        incr.dashboard.html(data, spec)
        baseline = incr.Baseline.from_data(data, metric, control="a")
        return found, replace(baseline, pilot=None)

    (results, baseline), (expected, said) = read(windowed), read(plain)
    for one, other in zip(results, expected, strict=True):
        assert_same(one, other)
    assert baseline == said


@pytest.mark.parametrize(
    ("metric", "field"),
    [
        (incr.mean("spent", days=7), "days"),
        (incr.retention("spent", band=(7, 14)), "band"),
        (incr.mean("spent", band=(7, 14)), "band"),
    ],
    ids=["days", "band", "band of a mean"],
)
def test_a_window_on_a_column_of_the_log_is_refused_not_dropped(metric, field, con, logs):
    """A log column has no window, so the metric's window on it is refused, with the way to fix it."""
    spent = LOG.with_columns(spent=pl.int_range(pl.len()).cast(pl.Float64))
    log = con.create_table("log_spent", spent.to_arrow(), overwrite=True)
    with pytest.raises(IncrementError) as caught:
        incr.analyze(exposures((log, logs[1]), {}), control="a", metrics=[metric])
    assert (caught.value.code, caught.value.field) == ("conflicting_option", field)
    assert "spent" in caught.value.route
    if metric.kind == "mean":
        assert f"incr.mean('spent', ...) without {field}=" in caught.value.route
    else:  # a retention takes no call without band=
        assert "incr.mean('spent', ...)" in caught.value.route
        incr.analyze(exposures((log, logs[1]), {}), control="a", metrics=[incr.mean("spent")])


@pytest.mark.parametrize(
    "metric",
    [incr.mean("revneue", days=7), incr.retention("revneue", band=(7, 14))],
    ids=["days", "band"],
)
def test_a_window_on_a_misspelled_name_is_the_unknown_column_refusal(metric, logs):
    """A name that is neither a measure nor a column is the reader's to refuse."""
    with pytest.raises(IncrementError) as caught:
        incr.analyze(exposures(logs, {}), control="a", metrics=[metric])
    assert caught.value.code == "unknown_column"


def test_a_window_on_the_day_of_exposure_is_refused_as_a_log_column(logs):
    """The day of exposure is a column the log has, so a window on it is refused, not dropped."""
    with pytest.raises(IncrementError) as caught:
        incr.analyze(exposures(logs, {}), control="a", metrics=[incr.mean("exposed_day", days=7)])
    assert (caught.value.code, caught.value.field) == ("conflicting_option", "days")


def test_a_band_the_metric_asks_that_the_measure_does_not_have_is_refused(logs):
    """The refusal names both bands."""
    measures = {"r": measure.occurred(logs[1], band=(7, 14))}
    with pytest.raises(IncrementError) as caught:
        incr.analyze(
            exposures(logs, measures), control="a", metrics=[incr.retention("r", band=(7, 21))]
        )
    assert "band=(7, 21)" in str(caught.value) and "band=(7, 14)" in str(caught.value)


@pytest.mark.cloud
def test_a_health_check_counts_units_without_an_arm_as_of_a_dataframe(con):
    empty = pl.when(pl.int_range(pl.len()) < 12).then(None)
    rows = USERS.with_columns(arm=empty.otherwise(pl.col("arm")))
    twice = pl.concat([rows.head(1).with_columns(arm=pl.lit("a")), rows])  # an arm in one row
    for name, frame in (("armless", rows), ("half", twice)):
        con.create_table(name, frame.to_arrow(), overwrite=True)
    given = {"arm": "arm", "control": "a", "by": "plan_known"}
    for unit in ({}, {"unit": "id"}):
        found = incr.health.check(con.table("armless"), **given, **unit)
        assert found.rows == incr.health.check(rows, **given, **unit).rows
        (row,) = (row for row in found.rows if row.check == "unassigned_units")
        assert (row.finding, row.details["units"]) == ("warning", 12)
    for data in (twice, con.table("half")):  # its empty row is a fault of the table
        with pytest.raises(IncrementError) as caught:
            incr.health.check(data, **given, unit="id")
        assert caught.value.code == "missing_values"


@pytest.mark.parametrize(
    ("table", "given"),
    [
        ("users", {"metrics": [incr.quantile("y", 0.5)]}),
        ("days", {"metrics": [incr.mean("y")], "date": "day"}),
        ("users", {"metrics": [incr.mean("y")]}),
    ],
    ids=["values", "days", "sums"],
)
def test_the_statement_of_a_table_is_written_and_runs(table, given, con):
    """Also where the analysis fetches a row per unit, or per unit and day."""
    text = incr.warehouse.sql(
        con.table(table), incr.Spec(arm="arm", control="a", unit="id", **given)
    )
    fetched = given["metrics"][0].kind == "quantile" or "date" in given
    rows = con.sql(text).to_polars()
    assert (len(rows) == con.table(table).count().execute()) == fetched
    assert ({"arm", "y"} <= {*rows.columns}) == fetched


def test_a_summary_refuses_the_option_that_was_given(con):
    design = incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent")
    given = {"arm": "arm", "control": "a", "unit": "id", "metrics": [incr.conversion("often")]}
    two = {name: con.table(name).filter(_.arm != "c") for name in ("users", "days")}
    looks = {"sequential": incr.Sequential(method="exact"), "exposed": "entered", "design": design}
    entered = two["users"].mutate(entered=ibis.date("2025-03-01"))
    for data, field, more in (
        (two["days"], "date", {"date": "day"}),
        (entered, "sequential", looks),
    ):
        with pytest.raises(IncrementError) as caught:
            incr.summarize(data, **given, **more)
        assert (caught.value.code, caught.value.field) == ("unsupported", field)
    # The route of the first.
    assert incr.summarize(two["days"].to_polars(), **given, date="day").moments


def test_a_table_with_a_unit_twice_is_refused_with_code_that_finds_its_rows(con):
    rows = pl.DataFrame({"user": ["x", "y", "z", "x", "x"], "arm": [*"ababa"], "n": range(5)})
    con.create_table("twice", rows.to_arrow(), overwrite=True)
    data = con.table("twice")
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, arm="arm", control="a", unit="user", metrics=[incr.mean("n")])
    assert (caught.value.code, caught.value.details["repeated_rows"]) == ("duplicate_units", 2)
    found = eval(caught.value.details["find"], {"data": data, "ibis": ibis})
    assert sorted(found.n.to_pyarrow().to_pylist()) == [0, 3, 4]


@pytest.mark.cloud
def test_values_fetched_per_unit_are_those_of_a_dataframe(logs):
    """What needs every unit's value reads one row per unit, and leaves out open windows alike."""
    table = logs[1].table
    events = measure.Events(table.mutate(amount=table.amount / 7), time="ts")
    data = exposures(logs, {"x": measure.total(events, days=4, **AMOUNT)})
    sevenths = worked_out(lambda r, _days: math.fsum(v / 7 for v in amounts(r)), 0, 3)
    frame = by_hand({"x": sevenths})
    metrics = [incr.quantile("x", 0.8), incr.custom("x", gap_of_largest, name="largest")]
    skipping = [replace(one, missing="skip") for one in metrics]
    found = incr.analyze(data, control="a", metrics=metrics)
    expected = incr.analyze(frame, arm="arm", unit="user", control="a", metrics=skipping)
    assert_same(found, expected, but=OF_EVENTS)


def test_a_total_of_many_rows_is_the_correctly_rounded_one(con):
    """A plain sum of a million tenths is off in its last digits."""
    at = datetime(2025, 3, 3)
    log = pl.DataFrame({"user": ["u0"], "arm": ["a"], "at": [at]}).to_arrow()
    log = con.create_table("one_unit", log, overwrite=True)
    query = "SELECT 'u0' AS \"user\", TIMESTAMP '2025-03-03 01:00:00' AS ts"
    query += ", CAST(0.1 AS DOUBLE PRECISION) AS amount FROM generate_series(1, 1000000)"
    events = measure.Events(con.sql(query), time="ts")
    data = exposures((log, events), {"x": measure.total(events, "amount")}, observed_through=START)
    exact = 0.0 if con.name == "duckdb" else 1e-10  # others have a plain sum only
    assert data.units().to_polars()["x"].to_list() == [pytest.approx(100_000.0, rel=exact, abs=0)]


@pytest.mark.parametrize("refunds", [True, False])
def test_a_later_look_reads_the_same_sums_when_the_log_comes_back_in_another_order(refunds, con):
    """A unit's rows are added within each day, then its days. A refund shows the order within a
    day: s, a millionth of s, -s, three millionths of s. The order of days shows on DuckDB, whose
    threads change it, among many units with one amount a day.
    """
    users = 20 if refunds else 4_000
    unit = pl.DataFrame({"user": range(users)}).with_columns(
        arm=pl.when(pl.col("user") % 2 == 1).then(pl.lit("t")).otherwise(pl.lit("c")),
        at=datetime(2026, 1, 1) + pl.duration(days=pl.col("user") // 400, seconds=pl.col("user")),
    )
    events = unit.join(pl.DataFrame({"day": range(12)}), how="cross").select(
        "user",
        at=pl.col("at") + pl.duration(days="day", minutes=5),
        s=10.0 + pl.col("user") + pl.col("day") / 8,
    )
    if refunds:
        parts = pl.DataFrame({"part": [1.0, 1e-6, -1.0, 3e-6]})
        events = events.join(parts, how="cross").select(
            "user", "at", s=pl.col("s") * pl.col("part")
        )
    else:
        amounts = np.random.default_rng(4).gamma(2.0, 0.2, len(events))
        events = events.with_columns(s=pl.Series(amounts))
    con.create_table("order_log", unit.to_arrow(), overwrite=True)

    def said(rows):
        con.create_table("order_events", rows.to_arrow(), overwrite=True)
        measured = measure.Events(con.table("order_events"), time="at")
        return incr.Exposures(
            con.table("order_log"),
            unit="user",
            arm="arm",
            exposed="at",
            start=date(2026, 1, 1),
            observed_through=date(2026, 1, 31),
            measures={"m": measure.total(measured, "s", days=9)},
        )

    plan = {
        "design": incr.Randomized(allocation={"c": 1, "t": 1}),
        "sequential": incr.Sequential(method="asymptotic", expected_units=users),
        "metrics": [incr.mean("m")],
        "control": "c",
    }
    first = incr.analyze(said(events), **plan)
    rebuilt = said(events.reverse())
    assert incr.analyze(rebuilt, previous=first).rows == incr.analyze(rebuilt, **plan).rows


@pytest.mark.parametrize(
    ("trend", "dated"),
    [(None, False), ("cumulative", False), ("completed", False), ("completed", True)],
)
def test_who_took_up_by_each_day_is_what_a_panel_says(trend, dated, con):
    """Exposed at midnight, so that days of 24 hours are the panel's days; by date too."""
    logged = pl.DataFrame(
        {
            "user": [f"u{i}" for i in range(300)],
            "arm": ["a", "b"] * 150,
            "at": [datetime(2025, 3, 3) + (i % 5) * DAY for i in range(300)],
        }
    )
    clicks = [
        (user, at + int(RNG.integers(0, 5)) * DAY + timedelta(hours=2))
        for user, arm, at in logged.iter_rows()
        if RNG.random() < (0.7 if arm == "b" else 0.2)
    ]
    clicks = pl.DataFrame(clicks, schema=["user", "ts"], orient="row")
    said = logged.with_columns(pl.col("at").dt.date()) if dated else logged
    log = con.create_table("asked", said.to_arrow(), overwrite=True)
    clicked = measure.Events(
        con.create_table("clicks", clicks.to_arrow(), overwrite=True), time="ts"
    )
    events = measure.Events(con.table("events"), time="ts")
    first = {user: at for user, _arm, at in logged.iter_rows()}
    totals = defaultdict(float)
    for user, ts, _amount, _kind in EVENTS.iter_rows():
        if ts > first.get(user, datetime.max):
            totals[user, ts.date()] += 1.0
    took = {(user, ts.date()) for user, ts in clicks.iter_rows()}
    days = [START + k * DAY for k in range((SEEN - START).days + 1)]
    panel = [
        (user, arm, at.date(), day, totals[user, day], (user, day) in took)
        for user, arm, at in logged.iter_rows()
        for day in days
    ]
    panel = pl.DataFrame(panel, schema=["user", "arm", "on", "day", "n", "took"], orient="row")
    design = incr.Encouragement(uptake="took", uptake_days=3, exclusion="it says nothing else")
    given = {"control": "a", "design": design, "trend": trend}
    found = incr.analyze(
        exposures(
            (log, events), {"n": measure.count(events, days=2), "took": measure.occurred(clicked)}
        ),
        metrics=[incr.mean("n")],
        **given,
    )
    columns = {"arm": "arm", "unit": "user", "date": "day", "exposed": "on"}
    expected = incr.analyze(panel, metrics=[incr.mean("n", days=2)], **columns, **given)
    assert_same(found, expected, but=(*OF_EVENTS, "exposure_day_whole"))  # a log by date says so


# User, arm, day of March entered, days from entry to taking up, amount spent that day. Data run to
# 30 March: who entered on the 24th has had all of seven dates; u1 takes up on the 7th, u2 a date on.
WEEK_USERS = [
    ("u1", "a", 20, 6, 2.0), ("u2", "a", 20, 7, 4.0), ("u3", "a", 24, 6, 6.0),
    ("u4", "a", 25, 0, 100.0), ("v1", "b", 20, 0, 5.0), ("v2", "b", 21, 2, 7.0),
    ("v3", "b", 24, None, 9.0), ("v4", "b", 24, 0, 11.0), ("v5", "b", 25, 1, 100.0),
]  # fmt: skip


@pytest.mark.parametrize(
    ("exposed_by_date", "events_by_date"), [*itertools.product([True, False], repeat=2)]
)
def test_uptake_days_of_a_log_count_whole_dates(exposed_by_date, events_by_date, con):
    def moment(day, hour, dated):
        return date(2025, 3, day) if dated else datetime(2025, 3, day, hour)

    def table(name, rows, *columns):
        frame = pl.DataFrame(rows, schema=["user", *columns], orient="row")
        return con.create_table(name, frame.to_arrow(), overwrite=True)

    users = [(user, arm, moment(day, 15, exposed_by_date)) for user, arm, day, *_ in WEEK_USERS]
    last = ("zz", moment(30, 16, events_by_date))  # both tables reach the last day
    took = [
        (u, moment(day + k, 16, events_by_date)) for u, _, day, k, _ in WEEK_USERS if k is not None
    ]
    paid = [(user, moment(day, 16, events_by_date), y) for user, _, day, _, y in WEEK_USERS]
    log = table("week_log", users, "arm", "at")
    clicked = table("week_took", [*took, last], "at")
    spent = table("week_paid", [*paid, (*last, 0.0)], "at", "amount")
    data = incr.Exposures(
        log,
        unit="user",
        arm="arm",
        exposed="at",
        start=date(2025, 3, 20),
        end=date(2025, 3, 25),
        observed_through=date(2025, 3, 30),
        measures={
            "spend": measure.total(measure.Events(spent, time="at"), "amount", days=3),
            "took": measure.occurred(measure.Events(clicked, time="at")),
        },
    )
    design = incr.Encouragement(uptake="took", uptake_days=7, exclusion="it says nothing else")
    given = {"control": "a", "design": design}
    found = incr.analyze(data, metrics=[incr.mean("spend")], **given)

    # units of a and b, share of a that took up, its gain in b, and a's mean spend, which b doubles;
    # with times, 24 hours times 7 are over from the 23rd back
    whole = exposed_by_date or events_by_date
    units, share, gain, spend = ((3, 4), 2 / 3, 1 / 12, 4.0) if whole else ((2, 2), 0.5, 0.5, 3.0)
    uptake, itt = found.row(estimand="uptake"), found.row(estimand="itt")
    assert (uptake.n_control, uptake.n_treatment) == units
    assert (uptake.control, uptake.effect) == pytest.approx((share, gain))
    assert (itt.control, itt.effect) == pytest.approx((spend, 1.0))


def test_a_look_at_users_without_a_row_names_routes_that_run(con):
    """Of 200 users every fifth has no event, every third of the others two."""
    loads = [
        [10.0 + u % 7 + 5.0 * (u % 2), 30.0][: 1 + (u % 3 == 0)] * (u % 5 > 0) for u in range(200)
    ]
    entered = datetime(2025, 3, 3, 9)
    users = pl.DataFrame({"user": range(200), "arm": ["a", "b"] * 100, "at": [entered] * 200})
    rows = [(u, entered + DAY, ms) for u, values in enumerate(loads) for ms in values]
    rows.append((-1, datetime(2025, 3, 20), 0.0))  # the table reaches the last day
    rows = pl.DataFrame(rows, schema=["user", "ts", "ms"], orient="row")
    log = con.create_table("slow_users", users.to_arrow(), overwrite=True)
    events = measure.Events(con.create_table("loads", rows.to_arrow(), overwrite=True), time="ts")
    design = incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent")
    looks = incr.Sequential(method="asymptotic", expected_units=500)
    given = {"control": "a", "design": design, "sequential": looks}
    own = {"arm": "arm", "unit": "user", "exposed": "at"}
    average = measure.average(events, "ms", days=7)
    parts = {kind: getattr(measure, kind)(events, "ms", days=7) for kind in ("total", "count")}

    def logged(measures):
        window = {"start": date(2025, 3, 3), "end": date(2025, 3, 3)}
        window["observed_through"] = date(2025, 3, 20)
        return incr.Exposures(log, measures=measures, **own, **window)

    def refused(data, metric, **other):
        with pytest.raises(IncrementError) as caught:
            incr.analyze(data, metrics=[metric], **(given | other))
        assert caught.value.code == "missing_values"
        return caught.value

    def effect(data, metric, **other):
        (row,) = incr.analyze(data, metrics=[metric], **(given | other)).rows
        return row.effect

    def lift(value):
        control, treatment = (value(loads[start::2]) for start in (0, 1))
        return pytest.approx(treatment / control - 1)

    error = refused(logged({"ms": average}), incr.mean("ms"))
    assert "incr.measure.total and incr.measure.count of 'ms'" in error.route
    over_rows = effect(logged(parts), incr.ratio("total", "count"))
    assert over_rows == lift(lambda held: sum(map(sum, held)) / sum(map(len, held)))

    # where no ratio can stand in its place
    past = pl.DataFrame({"y": [1.0, 2.0, 4.0, 5.0], "ms": [1.0, 2.0, 3.0, 4.0]})
    index = incr.surrogate.fit(past, outcome="y", short_term=["ms"])
    measures = {"ms": average, "n": parts["count"], "old": measure.latest(events, "ms")}
    older = past.with_columns(old=pl.Series([1.0, 0.0, 0.0, 1.0]))
    adjusted = incr.surrogate.fit(older, outcome="y", short_term=["ms"], covariate=["old"])
    only = (incr.long_term(index), incr.long_term(adjusted))  # no input left to fit without it
    for metric in (incr.ratio("ms", "n"), incr.mean("ms", cap=20.0), *only):
        route = refused(logged(measures), metric).route
        assert route == "without this metric, or read it once without sequential="
    assert effect(logged(measures), incr.ratio("ms", "n"), sequential=None) is not None

    # an index whose input from before exposure nobody has, fitted without it
    past = past.rename({"ms": "total"}).with_columns(old=pl.Series([1.0, 0.0, 0.0, 1.0]))
    fit = {"outcome": "y", "short_term": ["total"]}
    data = logged(parts | {"old": measure.latest(events, "ms")})
    both = incr.long_term(incr.surrogate.fit(past, covariate=["old"], **fit))
    assert "an index of 'y' without 'old'" in refused(data, both).route
    assert effect(data, incr.long_term(incr.surrogate.fit(past, **fit))) is not None

    least = {"ms": measure.min(events, "ms", days=7, no_rows="missing")}
    error = refused(logged(least), incr.mean("ms"))
    assert "incr.measure.min(..., no_rows='zero')" in error.route
    zeroed = effect(logged({"ms": measure.min(events, "ms", days=7)}), incr.mean("ms"))
    assert zeroed == lift(lambda held: sum(min(one, default=0.0) for one in held) / 100)

    # a copy kept in the warehouse is sent back to the log: an empty value may be an open window
    spec = incr.Spec(metrics=[incr.mean("ms")], control="a", design=design)
    copy = logged({"ms": average}).units(spec)
    route = refused(copy, incr.mean("ms"), **own).route
    assert route == "data=<the incr.Exposures that made the table>"

    # a dataframe is told nothing that a look refuses
    frame = users.with_columns(ms=pl.Series([min(one, default=None) for one in loads]))
    route = refused(frame, incr.mean("ms"), **own).route
    assert "incr.mean('ms', ..., missing='zero')" in route and "skip" not in route
    assert effect(frame, incr.mean("ms", missing="zero"), **own) == pytest.approx(zeroed)


def test_a_look_reads_only_units_whose_window_is_over(logs):
    data = exposures(logs, {"x": measure.total(logs[1], days=4, **AMOUNT)})
    frame = by_hand({"x": worked_out(lambda r, _days: math.fsum(amounts(r)), 0, 3)}).drop_nulls()
    first = enrolled()
    frame = frame.with_columns(at=pl.Series([first[user] for user in frame["user"]]))
    given = {
        "control": "a",
        "metrics": [incr.mean("x")],
        "design": incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent"),
        "sequential": incr.Sequential(method="asymptotic", expected_units=500),
    }
    found = incr.analyze(data, **given)
    expected = incr.analyze(frame, arm="arm", unit="user", exposed="at", **given)
    assert all(near(*pair) for pair in zip(found.rows, expected.rows, strict=True))
    assert sum(found.sample_ratio.counts.values()) == len(first) > len(frame)
    with pytest.raises(IncrementError) as caught:
        incr.analyze(exposures(logs, {"x": measure.total(logs[1], **AMOUNT)}), **given)
    assert (caught.value.code, caught.value.field) == ("unsupported", "days")


@pytest.mark.cloud
def test_a_second_look_at_a_log_goes_on_from_the_first(logs):
    """As in a dataframe of the units whose windows were over at each."""
    measures = {"x": measure.total(logs[1], days=2, **AMOUNT)}
    values = worked_out(lambda r, _days: math.fsum(amounts(r)), 0, 1)
    seen, looks = enrolled(), []
    frame = by_hand({"x": values})
    frame = frame.with_columns(at=pl.Series([seen[user] for user in frame["user"]]))
    given = {
        "control": "a",
        "metrics": [incr.mean("x")],
        "design": incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent"),
        "sequential": incr.Sequential(method="asymptotic", expected_units=500),
    }
    columns = {"arm": "arm", "unit": "user", "exposed": "at"}
    for through in (END, SEEN):
        data = exposures(logs, measures, observed_through=through)
        over = frame.filter(pl.col("at").dt.date() + DAY <= through)
        if not looks:
            looks = [incr.analyze(data, **given), incr.analyze(over, **columns, **given)]
        else:
            looks = [incr.analyze(data, previous=looks[0]), incr.analyze(over, previous=looks[1])]
        assert all(near(*pair) for pair in zip(looks[0].rows, looks[1].rows, strict=True))
        assert looks[0].rows[0].n_control > 20


@pytest.mark.cloud
def test_a_unit_logged_in_two_arms_is_refused_or_left_out_and_counted(con, logs):
    again = LOG.filter(pl.col("user").is_in(["u1", "u2", "u3"])).with_columns(
        arm=pl.lit("a"), at=pl.lit(datetime(2025, 3, 5))
    )
    log = con.create_table("log_twice", pl.concat([LOG, again]).to_arrow(), overwrite=True)
    measures = {"n": measure.count(logs[1])}
    given = {"control": "a", "metrics": [incr.mean("n")]}
    with pytest.raises(IncrementError) as caught:
        incr.analyze(exposures((log, logs[1]), measures), **given)
    assert (caught.value.code, caught.value.field) == ("varying_unit", "arm")
    assert not any(user in str(caught.value) for user in ("u1", "u2", "u3"))
    found = incr.analyze(exposures((log, logs[1]), measures, conflicting="skip"), **given)
    plain = incr.analyze(exposures(logs, measures), **given)
    assert found.sample_ratio.mixed > 0
    assert "conflicting_units" in {note.code for note in found.notes}
    kept = sum(found.sample_ratio.counts.values())
    assert kept + found.sample_ratio.mixed >= sum(plain.sample_ratio.counts.values())


def test_what_is_declared_prints_in_a_line(logs):
    """Names only: an Ibis table prints its whole schema."""
    events = logs[1]
    seen = measure.occurred(events, band=(7, 14), where=_.kind == "seen")
    data = exposures(logs, {"spend": measure.total(events, days=4, **AMOUNT), "again": seen})
    for one, words in (
        (data, ["log", "user", "arm", str(START), str(END), str(SEEN), "spend", "again"]),
        (events, ["events", "ts"]),
        (data.measures["spend"], ["total", "events.amount", "days=4", "missing='skip'"]),
        (seen, ["occurred", "band=(7, 14)"]),
    ):
        text = repr(one)
        assert all(word in text for word in words) and "\n" not in text


def test_a_log_alone_gives_the_units_and_their_arms(logs):
    found = incr.Exposures(
        logs[0], unit="user", arm="arm", exposed="at", start=START, end=END, observed_through=SEEN
    )
    rows = found.units().to_polars()
    assert dict(rows.select("user", "at").iter_rows()) == enrolled()


def test_a_cluster_counts_once_in_the_segment_without_a_value(con, logs):
    third = pl.col("user").str.slice(1).cast(int) % 3
    held = pl.when(third == 0).then(None).when(third == 1).then(float("nan")).otherwise(1.0)
    log = con.create_table("log_nan", LOG.with_columns(f=held).to_arrow(), overwrite=True)
    data = exposures((log, logs[1]), {"n": measure.count(logs[1])})
    design = incr.Randomized(cluster="shop")
    spec = incr.Spec(control="a", metrics=[incr.mean("n")], design=design, by="f")
    copied = incr.analyze(data.units(spec).to_polars(), spec, arm="arm")
    assert near(incr.analyze(data, spec).rows, copied.rows)


COPIED = {
    "whole": {},
    "by segment": {"by": "shop"},
    "by cluster": {"design": incr.Randomized(cluster="shop")},
    "by exposure day": {"by": "exposed_day"},
}


@pytest.mark.parametrize(
    ("asked", "stored"),
    [
        *(
            pytest.param(asked, "table", id=name, marks=[pytest.mark.cloud] * ("day" in name))
            for name, asked in COPIED.items()
        ),
        pytest.param(COPIED["by exposure day"], "parquet", id="by exposure day, in a file"),
    ],
)
def test_a_saved_table_of_units_gives_what_the_events_give(asked, stored, tmp_path, con, logs):
    """Units whose window is not over, more for one metric than for another, stay left out."""
    events = logs[1]
    data = exposures(
        logs,
        {
            "spend": measure.total(events, days=4, **AMOUNT),
            "orders": measure.count(events, days=2),
            "again": measure.occurred(events, band=(3, 6)),
            "before": measure.total(events, pre_days=7, **AMOUNT),
        },
    )
    metrics = [
        incr.mean("spend", covariate=None if "design" in asked else "before", role="primary"),
        incr.ratio("spend", "orders", role="secondary"),
        incr.conversion("again", role="secondary"),
    ]
    metrics += [] if asked else [incr.quantile("orders", 0.7)]
    spec = incr.Spec(control="a", metrics=metrics, **asked)
    units = data.units(spec)
    if stored == "table":
        copy = con.create_table("copied", units, overwrite=True)
    else:
        units.to_parquet(tmp_path / "units.parquet")
        copy = pl.read_parquet(tmp_path / "units.parquet")
    skipping = spec.replace(metrics=[replace(one, missing="skip") for one in metrics])
    found = incr.analyze(copy, skipping, arm="arm")
    assert_same(found, incr.analyze(data, spec), but=OF_EVENTS)
    with pytest.raises(IncrementError) as caught:
        incr.analyze(copy, spec, arm="arm")
    assert caught.value.code == "missing_values"


@pytest.mark.parametrize(
    ("way", "days", "trigger"),
    [
        ("frame", None, None),
        ("table", 2, None),
        ("table", None, measure.occurred),
        ("frame", 2, measure.occurred),
    ],
    ids=["frame", "table, days", "table, triggered", "frame, days, triggered"],
)
def test_a_copy_of_an_encouragement_has_its_uptake_or_is_refused(way, days, trigger, con, logs):
    """Some take up at the very instant of exposure, which no other measure counts."""
    events = logs[1]
    data = exposures(
        logs,
        {
            "orders": measure.count(events, days=4),
            "took": measure.occurred(events, where=_.amount > 9.0),
        },
        trigger=trigger and trigger(events, where=_.kind == "seen"),
    )
    design = incr.Encouragement(uptake="took", exclusion="none", cluster="shop", uptake_days=days)
    metric = incr.mean("orders")
    spec = incr.Spec(control="a", metrics=[metric], design=design)
    reads = spec.replace(
        metrics=[replace(metric, missing="skip")], design=replace(design, uptake_days=None)
    )

    def read(units: pl.DataFrame) -> incr.Result:
        rows = units if way == "frame" else con.create_table("made", units, overwrite=True)
        return incr.analyze(rows, reads, arm="arm")

    copy, plain = data.units(spec).to_polars(), data.units(keep="shop").to_polars()
    assert near(read(copy).rows, incr.analyze(data, spec).rows)
    assert near(read(copy.drop("exposed_day", "taken_day")).rows, read(copy).rows)
    first = pl.int_range(pl.len()) == 0
    changed = copy.with_columns(took=pl.when(first).then(1.0 - pl.col("took")).otherwise("took"))
    counted = [dict(one.select("user", "took").iter_rows()) for one in (plain, copy)]
    assert counted[0] != counted[1]
    for wrong in (plain, plain.join(copy.select("user", "taken_day"), on="user"), changed):
        with pytest.raises(IncrementError) as caught:
            read(wrong)
        assert (caught.value.code, caught.value.field) == ("conflicting_option", "uptake")
        assert "exposures.units(" in caught.value.route and "exposed_day" in caught.value.route


def test_a_table_of_units_has_what_its_spec_needs(logs):
    events = logs[1]
    measures = {name: measure.count(events) for name in ("one", "two", "three")}
    data = exposures(logs, measures)
    spec = incr.Spec(control="a", metrics=[incr.mean("one")], by="shop")
    base = {"user", "arm", "at", "exposed_day"}
    assert set(data.units().columns) == base | set(measures)
    assert set(data.units(spec).columns) == base | {"one", "shop"}
    assert set(data.units(spec, keep=["two", "shop"]).columns) == base | {"one", "two", "shop"}


def test_the_rows_a_unit_fetches_are_those_an_analysis_reads(con, logs):
    """Windows not over are null and uptake is counted in time, as the spec that comes back says."""
    events = logs[1]
    measures = {
        "spend": measure.total(events, days=4, **AMOUNT),
        "took": measure.occurred(events, where=_.amount > 9.0),
    }
    design = incr.Encouragement(uptake="took", exclusion="none", cluster="shop", uptake_days=2)
    spec = incr.Spec(control="a", metrics=[incr.mean("spend")], design=design)
    data = exposures(logs, measures)
    rows, reads = fetch_units(data, spec)
    assert near(incr.analyze(rows, reads).rows, incr.analyze(data, spec).rows)
    days = {"exposed_day", "taken_day"}
    assert set(rows.column_names) == {"user", "arm", "at", "shop", "spend", "took"} | days
    for covariates in (["before"], ["before", "plan_known"]):
        metric = incr.mean("y", covariate=covariates)
        given = incr.Spec(arm="arm", control="a", metrics=[metric])
        rows, reads = fetch_units(con.table("users"), given)
        assert set(rows.column_names) == {"arm", "y", *covariates}
        assert near(incr.analyze(rows, reads).rows, incr.analyze(USERS, given).rows)
    spec = incr.Spec(control="a", metrics=[incr.mean("spend", covariate="shop")])
    rows, reads = fetch_units(data, spec)  # a category that the log names
    assert near(incr.analyze(rows, reads).rows, incr.analyze(data, spec).rows)


@pytest.mark.parametrize(
    "metric",
    [
        incr.mean("y"),
        incr.mean("y", covariate="before", cap=12.0),
        incr.mean("y", covariate="gappy", covariate_missing="mean"),
        incr.ratio("y", "w", covariate="before"),
    ],
    ids=["mean", "capped", "filled", "ratio"],
)
def test_the_products_of_three_columns_are_summed_with_the_rest(metric, con):
    spec = incr.Spec(arm="arm", control="a", metrics=[metric])
    found, cubes, _waiting = sum_pilot(con.table("users"), spec)
    alone = incr.summarize(con.table("users"), spec)
    assert (found.arms, found.fills) == (alone.arms, alone.fills)
    for at, held in alone.moments.items():  # a plain sum may end in another digit each time
        assert (found.moments[at].names, found.moments[at].n) == (held.names, held.n)
        assert np.array(found.moments[at].c2) == pytest.approx(np.array(held.c2))
    values = USERS.with_columns(pl.col("gappy").fill_null(pl.col("gappy").mean()))
    values = values.with_columns(pl.col("y").clip(upper_bound=metric.cap))
    for at, held in found.moments.items():
        rows = values.filter(arm=at.arm).select(held.names).cast(pl.Float64).to_numpy()
        left = rows - np.array(held.ref)
        size = range(len(held.names))
        want = {
            (i, j, k): math.fsum(left[:, i] * left[:, j] * left[:, k])
            for i in size for j in size for k in size if i <= j <= k
        }  # fmt: skip
        assert cubes[at.arm] == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("fires", [False, True])
@pytest.mark.parametrize("ratio", [False, True])
def test_clusters_none_of_whose_windows_is_over_are_told_to_a_pilot(ratio, fires, con, logs):
    """Of those with a unit that counts, which with a trigger is one it picked."""
    users = LOG.unique("user", keep="first", maintain_order=True).with_columns(
        store=pl.col("arm") + (pl.col("user").str.slice(1).cast(pl.Int64) % 40).cast(pl.String)
    )
    place = pl.col("store").str.slice(1).cast(pl.Int64) % 6  # a store opens on one of six days
    users = users.with_columns(at=pl.datetime(2025, 3, 3, 9) + pl.duration(days=place)).drop("shop")
    con.create_table("by_store", users.to_arrow(), overwrite=True)
    measures = {"n": measure.count(logs[1], days=4), "m": measure.count(logs[1], days=5)}
    trigger = measure.occurred(logs[1], where=_.amount > 9.0) if fires else None
    data = exposures((con.table("by_store"), None), measures, trigger=trigger)
    metric = incr.ratio("n", "m") if ratio else incr.mean("n")
    design = incr.Randomized(cluster="store")
    spec = incr.Spec(control="a", metrics=[metric], design=design)
    summary, cubes, waiting = sum_pilot(data, spec)
    over = pl.all_horizontal(pl.col(*metric.measured).is_not_null())
    stores = data.units(spec).to_polars().group_by("arm", "store").agg(over=over.any())
    assert waiting == dict(stores.group_by("arm").agg((~pl.col("over")).sum()).iter_rows())
    assert sum(waiting.values()) > 0 and cubes == {}
    assert summary.arms == incr.summarize(data, spec).arms
    table = con.table("users")
    given = incr.Spec(arm="arm", control="a", metrics=[incr.mean("y")])
    shops = given.replace(design=incr.Randomized(cluster="shop"))
    assert sum_pilot(table, shops)[2] == {"a": 0, "b": 0, "c": 0}
    assert sum_pilot(table, given)[2] == {}


def test_products_past_every_float_do_not_end_the_statement(con, logs):
    large = con.table("users").mutate(y=_.y * 1e120, same=3.0)
    spec = incr.Spec(arm="arm", control="a", metrics=[incr.mean("y")])
    found, cubes, waiting = sum_pilot(large, spec)
    assert len(found.moments) == 3 and waiting == {}
    assert not any(math.isfinite(one) for held in cubes.values() for one in held.values())
    assert set(sum_pilot(large, spec.replace(metrics=[incr.mean("same")]))[1]["a"].values()) == {
        0.0
    }
    data = exposures(logs, {"n": measure.count(logs[1])})
    log = incr.Spec(control="a", metrics=[incr.mean("n")])
    assert sum_pilot(data, log)[1]["a"][0, 0, 0] != 0.0
    stores = log.replace(design=incr.Randomized(cluster="shop"))
    rate = spec.replace(metrics=[incr.conversion("often")])
    for asked, one in ((data, stores), (large, rate), (large, spec.replace(by="plan_known"))):
        assert sum_pilot(asked, one)[1] == {}


@pytest.mark.cloud
def test_a_copy_of_triggered_units_holds_no_others(logs):
    fired = measure.occurred(logs[1], where=_.amount > 9.0)
    data = exposures(logs, {"spend": measure.total(logs[1], days=4, **AMOUNT)}, trigger=fired)
    metric = incr.mean("spend")
    found = incr.analyze(data, control="a", metrics=[metric])
    copy, skipping = data.units().to_polars(), replace(metric, missing="skip")
    copied = incr.analyze(copy, arm="arm", control="a", metrics=[skipping])
    assert near(copied.rows, found.rows)
    assert len(copy) < sum(found.sample_ratio.counts.values())


@pytest.mark.parametrize(
    ("code", "keep"),
    [
        ("unknown_column", ["shop", "shoe"]),
        ("conflicting_option", "arm"),
        ("conflicting_option", ["exposed_day"]),
        ("conflicting_option", ["kind"]),
        ("invalid_option", 3),
    ],
)
def test_a_column_that_cannot_be_kept_is_refused(code, keep, con, logs):
    log = con.table("log").mutate(kind=_.shop)
    data = exposures((log, logs[1]), {"kind": measure.count(logs[1])})
    with pytest.raises(IncrementError) as caught:
        data.units(keep=keep)
    assert (caught.value.code, caught.value.field) == (code, "keep")


def test_units_that_an_analysis_would_refuse_are_not_copied(con, logs):
    def logged(**other: object) -> tuple:
        """The log with three units logged once more, otherwise."""
        again = LOG[50:53].with_columns(**{name: pl.lit(one) for name, one in other.items()})
        table = pl.concat([LOG, again]).to_arrow()
        return con.create_table(f"torn_{next(iter(other))}", table, overwrite=True), logs[1]

    count = {"n": measure.count(logs[1])}
    clustered = incr.Randomized(cluster="shop")
    two_arms = exposures(logged(arm="c"), count)
    for data, design in (
        (exposures(logs, {"n": measure.total(logs[1], "amount")}), incr.Randomized()),
        (two_arms, incr.Randomized()),
        (exposures(logged(shop="elsewhere"), count, conflicting="skip"), clustered),
    ):
        spec = incr.Spec(control="a", metrics=[incr.mean("n")], design=design)
        with pytest.raises(IncrementError) as copying:
            data.units(spec)
        with pytest.raises(IncrementError) as reading:
            incr.analyze(data, spec)
        assert str(copying.value) == str(reading.value)
    assert replace(two_arms, conflicting="skip").units().count().execute() > 100


def test_one_statement_is_sent_and_nothing_is_created(con, logs, monkeypatch):
    before = con.list_tables()
    data = exposures(logs, {"x": measure.total(logs[1], days=4, **AMOUNT)})
    spec = incr.Spec(control="a", metrics=[incr.mean("x")])
    text = incr.warehouse.sql(data, spec)
    assert text.lstrip().upper().startswith("WITH")
    assert ";" not in text and "CREATE" not in text.upper()
    incr.analyze(data, spec)
    assert con.list_tables() == before


@pytest.mark.parametrize(
    ("code", "change"),
    [
        ("missing_option", {"observed_through": None}),
        ("invalid_option", {"observed_through": "10/3/2025"}),
        ("conflicting_option", {"end": date(2025, 3, 1)}),
        ("unknown_column", {"exposed": "when"}),
        ("out_of_range", {"utc_offset": 20}),
        ("invalid_option", {"conflicting": "first"}),
    ],
)
def test_an_impossible_log_is_refused(code, change, logs):
    log, events = logs
    given = {
        "unit": "user",
        "arm": "arm",
        "exposed": "at",
        "start": START,
        "observed_through": SEEN,
        "measures": {"n": measure.count(events)},
    }
    with pytest.raises(IncrementError) as caught:
        incr.Exposures(log, **given | change)
    assert caught.value.code == code


def test_what_events_and_their_days_do_to_units_is_told(con, logs):
    """Each fault of a table that leaves an analysis standing has its note, once and with a count."""
    amount = 7.0
    rows = pl.DataFrame(
        [("u0", date(2025, 3, 2), amount), ("u1", date(2025, 3, 6), None), ("u2", date(2099, 1, 1), amount)],
        schema=["user", "ts", "amount"],
        orient="row",
    )  # fmt: skip
    con.create_table("by_date", rows.to_arrow(), overwrite=True)
    events = measure.Events(con.table("by_date"), time="ts")
    given = {
        "few": measure.total(events, "amount", days=2, missing="skip"),
        "none": measure.occurred(events, days=2, where=_.amount > 1000.0),
    }
    data = exposures(logs, given)
    metrics = [incr.mean(name) for name in given]
    found = {}
    for note in incr.analyze(data, control="a", metrics=metrics).notes:
        found.setdefault(note.code, []).append(note)
    ((early,), (late,), (whole,)) = (
        found[code] for code in ("events_end_early", "events_in_future", "exposure_day_whole")
    )
    assert early.details == {
        "table": "by_date",
        "last_event": "2025-03-06",
        "last_day": "2025-03-05",
    }
    assert "where=" in early.message
    assert late.details == {"table": "by_date", "events": 1} and whole.details["table"] == "by_date"
    (before,) = found["exposed_before_start"]
    first = LOG.group_by("user").agg(pl.col("at").min())
    assert before.details["units"] == (first["at"].dt.date() < START).sum() > 0
    assert "none" in {note.details["measure"] for note in found["no_events"]}
    assert [note.metric for note in found["window_not_over"]] == ["few", "none"]
    assert "values_skipped" not in found  # the same units are told once


def test_events_of_nobody_enrolled_are_told_and_ids_of_another_type_refused(con, logs):
    """A daily job on an experiment's first day has no events of its units yet, and must not fail."""
    other = EVENTS.with_columns(user=pl.format("id-{}", "user"))
    con.create_table("foreign", other.to_arrow(), overwrite=True)
    events = measure.Events(con.table("foreign"), time="ts")
    data = exposures(logs, {"n": measure.count(events), "ever": measure.occurred(events)})
    metrics = [incr.mean("n"), incr.conversion("ever")]
    for trend in (None, "cumulative"):
        found = incr.analyze(data, control="a", metrics=metrics, trend=trend)
        assert {row.control for row in found.rows if row.metric == "ever"} == {0.0}
        (note,) = (note for note in found.notes if note.code == "no_events")
        assert note.details == {"table": "foreign", "measure": None, "events": len(EVENTS)}
    numbered = EVENTS.with_columns(user=pl.int_range(pl.len()))
    numbered = con.create_table("numbered", numbered.to_arrow(), overwrite=True)
    with pytest.raises(IncrementError) as caught:
        exposures(logs, {"n": measure.count(measure.Events(numbered, time="ts"))})
    assert (caught.value.code, caught.value.field) == ("invalid_option", "unit")


def test_names_that_a_warehouse_reads_as_one_are_refused(con, logs):
    count, total = measure.count(logs[1]), measure.total(logs[1], **AMOUNT)
    for measures in ({"Spend": total, "spend": count}, {"User": count}):
        with pytest.raises(IncrementError) as caught:
            exposures(logs, measures)
        assert (caught.value.code, caught.value.field) == ("conflicting_option", "measures")


def test_one_spec_reads_a_warehouse_and_the_units_saved_from_it(con, logs):
    data = exposures(logs, {"n": measure.count(logs[1], days=4)})
    spec = incr.Spec(arm="arm", control="a", metrics=[incr.mean("n", missing="skip")])
    copy = data.units(spec).to_polars()
    assert near(incr.analyze(copy, spec).rows, incr.analyze(data, spec).rows)
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, spec.replace(arm="shop"))
    assert (caught.value.code, caught.value.field) == ("conflicting_option", "arm")
    for rows in (copy, con.create_table("open", copy.to_arrow(), overwrite=True)):
        with pytest.raises(IncrementError) as caught:
            incr.analyze(rows, spec.replace(metrics=[incr.mean("n")]))
        route = caught.value.route  # a unit whose window is not over has no zero yet
        assert route.index("skip") < route.index("zero")


HALF = pl.col("user").str.slice(1).cast(pl.Int64) % 3 == 0


def taken(con, name: str, took: pl.Expr) -> object:
    """The log with a column of who took an offer up, known at exposure."""
    return con.create_table(name, LOG.with_columns(took=took).to_arrow(), overwrite=True)


@pytest.mark.parametrize("trend", [None, "daily", "cumulative", "completed"])
@pytest.mark.parametrize("kind", [pl.Boolean, pl.Int64])
def test_uptake_in_a_column_of_the_log_is_uptake_at_exposure(trend, kind, con, logs):
    column = taken(con, "offered", (HALF & (pl.col("arm") != "a")).cast(kind))
    first = LOG.group_by("user").agg(pl.col("at").min(), pl.col("arm").first())
    shown = first.filter(HALF & (pl.col("arm") != "a")).select("user", "at")
    nobody = pl.DataFrame({"user": ["nobody"], "at": [datetime(2025, 3, 12)]})
    con.create_table("shown_at", pl.concat([shown, nobody]).to_arrow(), overwrite=True)
    n = {"n": measure.count(logs[1], days=2)}
    took = {"took": measure.occurred(measure.Events(con.table("shown_at"), time="at"))}
    spec = incr.Spec(control="a", metrics=[incr.mean("n")], trend=trend)
    spec = spec.replace(design=incr.Encouragement(uptake="took", uptake_days=1))
    told = incr.analyze(exposures((column, None), n), spec)
    assert_same(told, incr.analyze(exposures(logs, n | took), spec))
    assert any(row.effect for row in told.rows if row.estimand == "uptake")


@pytest.mark.parametrize(
    ("took", "code"),
    [
        (pl.when(HALF).then(2).otherwise(0), "not_binary"),
        (pl.when(HALF).then(1), "missing_values"),
        (pl.when(HALF).then(pl.lit("yes")).otherwise(pl.lit("no")), "not_numeric"),
    ],
    ids=["two", "empty", "text"],
)
def test_a_column_of_uptake_that_is_not_0_or_1_is_refused(took, code, con, logs):
    data = exposures((taken(con, "odd", took), None), {"n": measure.count(logs[1])})
    spec = incr.Spec(control="a", metrics=[incr.mean("n")])
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, spec.replace(design=incr.Encouragement(uptake="took")))
    assert (caught.value.code, caught.value.field) == (code, "uptake")


@pytest.mark.parametrize(
    ("metric", "more"),
    [
        (incr.mean("n"), {}),
        (incr.quantile("n", 0.5), {}),
        (incr.custom("n", gap_of_largest, name="largest"), {}),
        (incr.mean("n", covariate=["before", "shop"], covariate_missing="indicator"), {}),
        (incr.mean("n"), {"design": incr.Observational(adjust=["before"], method="aipw")}),
        (incr.mean("n"), {"design": incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent"), "sequential": incr.Sequential(method="asymptotic", expected_units=300)}),
    ],
    ids=["mean", "quantile", "custom", "covariates", "observational", "looks"],
)  # fmt: skip
def test_a_spec_may_repeat_the_columns_an_exposures_names(metric, more, logs):
    measures = {"n": measure.count(logs[1], days=2), "before": measure.count(logs[1], pre_days=3)}
    log = logs[0].filter(_.arm != "c")
    data, spec = exposures((log, None), measures), incr.Spec(control="a", metrics=[metric], **more)
    repeated = spec.replace(arm="arm", unit="user", exposed="at")
    assert_same(incr.analyze(data, repeated), incr.analyze(data, spec))


def few(
    con, name: str, amounts: list, kind: object = pl.Float64, **given: object
) -> dict[str, object]:
    """The measures of one user in each arm, whose events of one day have these amounts."""
    users = pl.DataFrame({"user": ["x", "y"], "at": [datetime(2025, 3, 3)] * 2, "arm": ["a", "b"]})
    rows = [("x", datetime(2025, 3, 3, 1 + k), one) for k, one in enumerate(amounts)]
    rows += [("nobody", datetime(2025, 3, 12), None)]
    columns = {"user": pl.String, "at": pl.Datetime, "amount": kind}
    table = pl.DataFrame(rows, schema=columns, orient="row")
    log = con.create_table(f"{name}_users", users.to_arrow(), overwrite=True)
    events = measure.Events(con.create_table(name, table.to_arrow(), overwrite=True), time="at")
    kinds = ("total", "count", "occurred", "distinct", "average", "max", "min")
    measures = {kind: getattr(measure, kind)(events, column="amount", **given) for kind in kinds}
    (row,) = exposures((log, None), measures).units().filter(_.user == "x").to_pyarrow().to_pylist()
    return {kind: row[kind] for kind in kinds}


def test_an_empty_amount_read_as_zero_is_a_zero_to_every_measure(con):
    amounts = [0.0, None, 1.0]
    read = few(con, "zeros", amounts, missing="zero")
    assert read == few(con, "filled", [one or 0.0 for one in amounts])
    assert read["distinct"] == 2.0


def test_nan_is_an_empty_amount_to_every_measure(con):
    """As in a dataframe, whose library may keep either."""
    amounts, holes = [3.0, math.nan, 1.0], [3.0, None, 1.0]
    for missing in ("skip", "zero"):
        read = few(con, "nans", amounts, missing=missing)
        assert read == few(con, "nulls", holes, missing=missing)
    with pytest.raises(IncrementError) as caught:
        few(con, "nans", amounts)
    assert caught.value.code == "missing_values"


@pytest.mark.cloud
def test_numbers_of_every_type_are_read_as_plain_python_reads_them(con):
    """Ids that are one number as floats are users of their own; decimals, NaN, nulls and flags."""
    big, at, rng = 2**60, datetime(2025, 3, 3), np.random.default_rng(8)
    users = [(big + k, "ab"[k % 2], at + timedelta(minutes=k)) for k in range(60)]
    rows = [
        (
            user,
            seen + timedelta(hours=k),
            big + int(rng.integers(0, 4)),
            Decimal(int(rng.integers(1, 10_000))) / 100,
            # Two of them differ in the last digit alone.
            [None, -1.0, 0.3, 0.1 + 0.2, -0.0, 0.0][rng.integers(0, 6)],
            [None, True, False][rng.integers(0, 3)],
        )
        for user, _arm, seen in users
        for k in range(1, 6)
    ]
    kinds = {"id": pl.Int64, "at": pl.Datetime("us"), "item": pl.Int64, "price": pl.Decimal(12, 2)}
    kinds |= {"score": pl.Float64, "flag": pl.Boolean}
    # Nobody's, so that the days before are over. Ibis's loads for BigQuery take whole numbers beside
    # a null for floats, no null among decimals, and NaN for null: here -1 is NaN once it is stored.
    last = (big - 1, datetime(2025, 3, 12), big, Decimal(1), None, None)
    events = pl.DataFrame([*rows, last], schema=kinds, orient="row")
    log = pl.DataFrame(users, schema=["id", "arm", "at"], orient="row")
    log = con.create_table("big_log", log.to_arrow(), overwrite=True)
    table = con.create_table("big", events.to_arrow(), overwrite=True)
    table = table.mutate(score=ibis.ifelse(_.score == -1.0, math.nan, _.score))
    events = measure.Events(table, time="at")
    skip, zero = {"days": 2, "missing": "skip"}, {"days": 2, "missing": "zero"}
    data = incr.Exposures(
        log,
        unit="id",
        arm="arm",
        exposed="at",
        start=at.date(),
        observed_through=SEEN,
        measures={
            "items": measure.distinct(events, "item", days=2),
            "top": measure.max(events, "item", days=2),
            "spend": measure.total(events, "price", days=2),
            "each": measure.average(events, "price", days=2),
            "prices": measure.distinct(events, "price", days=2),
            "least": measure.min(events, "price", days=2),
            "score": measure.total(events, "score", **skip),
            "scores": measure.count(events, "score", **skip),
            "kinds": measure.distinct(events, "score", **skip),
            "middle": measure.average(events, "score", **zero),
            "flags": measure.total(events, "flag", **skip),
            "any": measure.occurred(events, "flag", **skip, where=_.flag),
            "last_item": measure.latest(events, "item", ever=True),
        },
    )
    held = defaultdict(list)
    for user, _at, *values in rows:
        held[user].append(values)
    want = []
    for user, arm, _seen in users:
        items, prices, scores, flags = zip(*held[user], strict=True)
        known = [one for one in scores if one not in (None, -1.0)]
        want.append(
            {
                "id": user,
                "arm": arm,
                "items": float(len({*items})),
                "top": float(max(items)),
                "spend": float(sum(prices)),
                "each": float(sum(prices)) / 5,
                "prices": float(len({*prices})),
                "least": float(min(prices)),
                "score": math.fsum(known),
                "scores": float(len(known)),
                "kinds": float(len({*known})),  # 0.0 and -0.0 are one
                "middle": math.fsum(known) / 5,
                "flags": float(sum(one is True for one in flags)),
                "any": float(True in flags),
                "last_item": items[-1],
            }
        )
    found = data.units().to_polars().sort("id").to_dicts()
    assert [{name: one[name] for name in want[0]} for one in found] == [
        {name: pytest.approx(value, rel=1e-14, abs=1e-14) if isinstance(value, float) else value
         for name, value in one.items()} for one in want
    ]  # fmt: skip
    metrics = [incr.mean("spend"), incr.ratio("score", "items"), incr.conversion("any")]
    here = incr.analyze(pl.DataFrame(want), arm="arm", unit="id", control="a", metrics=metrics)
    assert_same(incr.analyze(data, control="a", metrics=metrics), here, but=OF_EVENTS)


@pytest.mark.cloud
def test_names_keep_their_capitals_and_their_signs(con, logs):
    """Snowflake keeps capitals only in quotes, and BigQuery has no column with a bracket."""
    plans = pl.when(pl.col("y") > 8.0).then(pl.col("plan").str.to_uppercase()).otherwise("plan")
    users = USERS.with_columns(Plan=plans).rename({"y": "Spend per User"})
    stored = con.table("users").mutate(Plan=ibis.ifelse(_.y > 8.0, _.plan.upper(), _.plan))
    stored = stored.rename({"Spend per User": "y"})
    given = {"arm": "arm", "control": "a", "by": "Plan", "metrics": [incr.mean("Spend per User")]}
    found = incr.analyze(stored, **given)
    assert_same(found, incr.analyze(users, **given), but=("skewed_segments",))
    assert {"PRO", "pro"} <= (seen := {row.segment for row in found.rows}) and len(seen) == 7
    spend = {name: measure.total(logs[1], days=4, **AMOUNT) for name in ("Spend (EUR)", "plain")}
    signed, plain = (
        incr.analyze(exposures(logs, {name: one}), control="a", metrics=[incr.mean(name)])
        for name, one in spend.items()
    )
    assert signed.rows[0].metric == "Spend (EUR)"
    assert near(replace(signed.rows[0], metric="plain"), plain.rows[0])


@pytest.mark.parametrize(
    ("made", "code", "field"),
    [
        (lambda events: measure.total(events, "amount", dayz=7), "invalid_option", "dayz"),
        (lambda events: measure.count(events, days=7, band=(7, 14)), "conflicting_option", "band"),
        (lambda events: measure.latest(events, "amount", band=(7, 14)), "unsupported", "band"),
        (
            lambda events: measure.total(events, "amount", days=7, after=measure.occurred(events)),
            "unsupported",
            "after",
        ),
        (
            lambda events: measure.occurred(
                events, days=7, after=measure.occurred(events, pre_days=7)
            ),
            "invalid_option",
            "after",
        ),
        (lambda events: measure.occurred(events, after=7), "invalid_option", "after"),
        (
            lambda events: measure.occurred(events, pre_days=7, after=measure.occurred(events)),
            "conflicting_option",
            "pre_days",
        ),
    ],
    ids=[
        "a word of no measure",
        "two windows",
        "a window on a trait",
        "a step of another kind",
        "a step before exposure",
        "a step that is no measure",
        "a step that reads before exposure",
    ],
)
def test_a_measure_refuses_what_it_does_not_take_as_a_metric_does(made, code, field, logs):
    with pytest.raises(IncrementError) as caught:
        made(logs[1])
    assert (caught.value.code, caught.value.field) == (code, field) and caught.value.route


def steps_of(con: object, **options: object) -> dict[str, measure.Measure]:
    log = measure.Events(con.table("step_log"), time="at")
    orders = measure.Events(con.table("step_orders"), time="on")
    viewed = measure.occurred(log, days=7, where=_.kind == "view")
    carted = measure.occurred(log, days=7, where=_.kind == "cart", after=viewed, **options)
    paid = measure.occurred(orders, days=7)
    seen_paid = measure.occurred(orders, days=7, after=viewed)
    return {
        "viewed": viewed,
        "carted": carted,
        "bought": measure.occurred(log, days=7, where=_.kind == "buy", after=carted),
        "ordered": measure.occurred(orders, days=7, after=carted),
        "late": measure.occurred(log, band=(1, 7), where=_.kind == "buy", after=carted),
        "paid": paid,
        "reviewed": measure.occurred(log, days=7, where=_.kind == "review", after=paid),
        "seen_paid": seen_paid,
        "seen_paid_reviewed": measure.occurred(
            log, days=7, where=_.kind == "review", after=seen_paid
        ),
    }


def stepped(
    con: object, measures: dict, users: str = "step_users", **given: object
) -> incr.Exposures:
    log = con.table(users)
    return incr.Exposures(
        log, unit="user", arm="arm", exposed="seen", measures=measures, **(STEP_DAYS | given)
    )


def step_values(con: object, measures: dict, names: list[str], **given: object) -> dict[str, list]:
    """Each step's value of the users counted, in order, from the copy of the users."""
    spec = incr.Spec(control="a", metrics=[incr.conversion(name) for name in names])
    table = stepped(con, measures, **given).units(spec).to_polars().sort("user")
    return {name: table[name].to_list() for name in names}


STEPS_BY_HAND = {  # s01 to s16
    "viewed": [1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1],
    "carted": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
    "bought": [0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    "ordered": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "late": [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "paid": [1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0],
    "reviewed": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0],
    "seen_paid": [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
    "seen_paid_reviewed": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
}


@pytest.mark.cloud
def test_a_step_counts_from_where_the_step_before_was_reached(con):
    names = ["ordered", *(name for name in STEPS_BY_HAND if name != "ordered")]  # orders first
    assert step_values(con, steps_of(con), names) == STEPS_BY_HAND


def test_a_step_counts_from_the_trigger(con):
    entered = measure.occurred(
        measure.Events(con.table("step_log"), time="at"), where=_.kind == "enter"
    )
    found = step_values(con, steps_of(con), ["viewed", "carted"], trigger=entered)
    assert found == {"viewed": [0], "carted": [0]}  # s16 alone fired; its view came before


def test_a_step_named_alone_reads_its_chain(con):
    found = incr.analyze(
        stepped(con, steps_of(con)),
        control="a",
        metrics=[incr.conversion("ordered")],
        trend="completed",
    )
    (first,) = [
        row for row in found.rows if row.date == date(2025, 3, 10)
    ]  # the first day after the window
    assert (first.n_control, first.n_treatment, first.control, first.treatment) == (8, 8, 0.25, 0.0)


def test_every_step_that_another_follows_is_a_measure(con):
    measures = steps_of(con)
    with pytest.raises(IncrementError) as caught:
        stepped(con, {"ordered": measures["ordered"]})
    assert (caught.value.code, caught.value.field, caught.value.value) == (
        "invalid_option",
        "measures",
        "ordered",
    )
    assert caught.value.details["missing"] == (repr(measures["viewed"]), repr(measures["carted"]))
    named = {
        "a": measures["viewed"],
        "b": measures["carted"],
        "ordered": measures["ordered"],
    }  # the route
    assert step_values(con, named, ["ordered"]) == {"ordered": STEPS_BY_HAND["ordered"]}


def test_days_are_read_on_the_clock_given(con):
    found = [step_values(con, steps_of(con), ["ordered"], utc_offset=offset) for offset in (0, -5)]
    assert [one["ordered"][14] for one in found] == [0, 1]  # s15


@pytest.mark.parametrize("band", [(1, 4), 7])
def test_a_later_window_has_no_row_of_a_single_day_in_a_warehouse_either(band, logs):
    data = exposures(logs, {"x": measure.total(logs[1], band=band, **AMOUNT)})
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, control="a", metrics=[incr.mean("x")], trend="daily")
    assert (caught.value.code, caught.value.field) == ("unsupported", "trend")
    assert "band with an end" not in caught.value.route


def test_a_look_of_a_window_that_starts_later_names_the_band_that_ends_it(logs):
    data = exposures(logs, {"x": measure.total(logs[1], band=7, **AMOUNT)})
    looks = incr.Sequential(method="asymptotic", expected_units=500)
    design = incr.Randomized(allocation={"a": 1, "b": 1}, scheme="independent")
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, control="a", metrics=[incr.mean("x")], sequential=looks, design=design)
    assert "band=(7, <the first day left out>)" in caught.value.route


def test_different_words_have_no_zero(logs):
    with pytest.raises(IncrementError) as caught:
        measure.distinct(logs[1], "kind", missing="zero")
    assert (caught.value.code, caught.value.field) == ("invalid_option", "missing")
    empty = measure.Events(logs[1].table.mutate(kind=_.kind.nullif("paid")), time="ts")
    for kind in (measure.distinct, measure.count, measure.occurred):
        with pytest.raises(IncrementError) as caught:  # the way out is one that is taken
            data = exposures(logs, {"n": kind(empty, column="kind")})
            incr.analyze(data, control="a", metrics=[incr.mean("n")])
        assert caught.value.code == "missing_values" and "skip" in caught.value.route
        assert ("zero" in caught.value.route) == (kind is not measure.distinct)


@pytest.mark.parametrize("missing", ["zero", "skip"])
@pytest.mark.parametrize("amounts", [[True, None, False], [True, None], [None, None]])
def test_a_truth_value_is_a_number_to_every_measure(amounts, missing, con):
    numbers = [None if one is None else float(one) for one in amounts]
    read = few(con, "flags", amounts, kind=pl.Boolean, missing=missing)
    assert read == few(con, "numbers", numbers, missing=missing)


def test_a_column_without_a_type_is_an_empty_one(con):
    con.create_table("one_user", LOG[:1].to_arrow(), overwrite=True)
    events = measure.Events(con.table("one_user").mutate(amount=ibis.null()), time="at")
    kinds = ("total", "count", "occurred", "distinct", "average", "max", "min")
    for missing in ("zero", "skip"):
        measures = {
            kind: getattr(measure, kind)(events, column="amount", missing=missing, pre_days=30)
            for kind in kinds
        }
        day = LOG["at"][0].date() + DAY
        log = con.table("one_user").mutate(at=_["at"] + ibis.interval(days=1))
        data = exposures((log, None), measures, start=day, end=day, observed_through="latest_event")
        (row,) = data.units().select(*kinds).to_pyarrow().to_pylist()
        read = float(missing == "zero")
        assert row == dict.fromkeys(kinds, 0.0) | {
            "count": read, "occurred": read, "distinct": read,
            "average": 0.0 if read else None,
        }  # fmt: skip


@pytest.mark.parametrize(
    "made",
    [
        lambda events: measure.total(events, "amount", missing="skip"),
        lambda events: measure.count(events),
        lambda events: measure.latest(events, "amount"),
        lambda events: measure.occurred(events, days=3),
        lambda events: measure.occurred(events, band=(1, 3)),
        lambda events: measure.occurred(events, pre_days=3),
        lambda events: measure.occurred(events, after=measure.occurred(events)),
    ],
    ids=["total", "count", "latest", "days", "band", "before", "a step"],
)
def test_uptake_is_measured_as_whether_it_ever_occurred(made, logs):
    """No other measure says when, and the days are the design's."""
    took = made(logs[1])
    steps = {f"step {i}": one for i, one in enumerate(measure.earlier(took))}
    data = exposures(logs, {"n": measure.count(logs[1]), **steps, "took": took})
    spec = incr.Spec(
        control="a", metrics=[incr.mean("n")], design=incr.Encouragement(uptake="took")
    )
    for ask in (incr.analyze, incr.summarize, lambda data, spec: data.units(spec)):
        with pytest.raises(IncrementError) as caught:
            ask(data, spec)
        assert (caught.value.code, caught.value.field) == ("invalid_option", "uptake")


def test_a_step_cannot_follow_the_uptake_measure(logs):
    """The uptake measure's rows are not kept for a step to read, so the step is refused."""
    took = measure.occurred(logs[1])
    bought = measure.occurred(logs[1], days=7, after=took)
    data = exposures(logs, {"n": measure.count(logs[1]), "took": took, "bought": bought})
    spec = incr.Spec(
        control="a",
        metrics=[incr.mean("n"), incr.mean("bought")],
        design=incr.Encouragement(uptake="took"),
    )
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, spec)
    assert (caught.value.code, caught.value.field) == ("invalid_option", "uptake")


def ordered_choice(rows: list[list[tuple]]) -> float:
    """1 if one row of each step can be picked so that days never fall, and times never fall
    between rows of tables with times; `rows` holds, by step, its rows as (day, instant, by date).
    """
    for pick in itertools.product(*rows):
        if all(
            b[0] >= a[0] and (a[2] or b[2] or b[1] >= a[1])
            for i, a in enumerate(pick)
            for b in pick[i + 1 :]
        ):
            return 1.0
    return 0.0


def test_steps_on_a_random_log_are_what_a_search_of_every_ordered_choice_finds(con):
    log = measure.Events(con.table("random_log"), time="at")
    viewed = measure.occurred(log, days=7, where=_.kind == "view")
    ordered = measure.occurred(
        measure.Events(con.table("random_orders"), time="on"), days=7, after=viewed
    )
    bought = measure.occurred(log, days=7, where=_.kind == "buy", after=ordered)
    measures = {"viewed": viewed, "ordered": ordered, "bought": bought}
    data = stepped(con, measures, "random_users")
    spec = incr.Spec(control="a", metrics=[incr.conversion("bought")])
    copy = data.units(spec).to_polars()
    found = dict(copy.select("user", "bought").iter_rows())
    rows = defaultdict(list)
    for user, kind, at in RANDOM_LOG.iter_rows():
        rows[user, kind].append((at.date(), at, False))
    for user, on in RANDOM_ORDERS.iter_rows():
        rows[user, "order"].append((on, datetime.combine(on, datetime.min.time()), True))
    expected = {
        user: ordered_choice([rows[user, kind] for kind in ("view", "order", "buy")])
        for user in found
    }
    assert found == expected and 0 < sum(expected.values()) < len(expected)
    baseline = incr.Baseline.from_data(data, incr.conversion("bought"), control="a")
    control = [
        expected[user] for user, arm in RANDOM_USERS.select("user", "arm").iter_rows() if arm == "a"
    ]
    assert baseline.average == pytest.approx(sum(control) / len(control), rel=1e-12)


def test_a_step_that_the_call_does_not_name_is_checked(con):
    with_gap = stepped(con, steps_of(con, column="note"))  # s09's cart has no note
    with pytest.raises(IncrementError) as analysed:
        incr.analyze(with_gap, control="a", metrics=[incr.conversion("ordered")])
    with pytest.raises(IncrementError) as planned:
        incr.Baseline.from_data(with_gap, incr.conversion("ordered"), control="a")
    for caught in (analysed, planned):
        assert (caught.value.code, caught.value.value) == ("missing_values", "carted")
    skipped = stepped(con, steps_of(con, column="note", missing="skip"))
    result = incr.analyze(skipped, control="a", metrics=[incr.conversion("ordered")])
    (note,) = [note for note in result.notes if note.code == "events_skipped"]
    assert (note.details["measure"], note.details["events"]) == ("carted", 1)


def test_a_step_after_a_table_without_rows_is_never_over(con):
    nothing = measure.occurred(measure.Events(con.table("step_none"), time="at"), days=7)
    paid = measure.occurred(
        measure.Events(con.table("step_orders"), time="on"), days=7, after=nothing
    )
    measures = {"nothing": nothing, "paid": paid}
    assert step_values(con, measures, ["paid"]) == {"paid": [None] * 16}
    result = incr.analyze(stepped(con, measures), control="a", metrics=[incr.conversion("paid")])
    told = {
        (note.details["table"], note.details["measure"])
        for note in result.notes
        if note.code == "no_events"
    }
    assert ("step_none", "nothing") in told


def test_a_step_is_over_when_every_table_of_its_chain_is(con):
    log = measure.Events(con.table("edge_log"), time="at")
    viewed = measure.occurred(log, days=7, where=_.kind == "view")
    carted = measure.occurred(log, days=7, where=_.kind == "cart", after=viewed)
    bought = measure.occurred(
        measure.Events(con.table("edge_orders"), time="on"), days=7, after=carted
    )
    days = {
        "start": date(2025, 3, 14),
        "end": date(2025, 3, 15),
        "observed_through": date(2025, 3, 23),
    }
    measures = {"viewed": viewed, "carted": carted, "bought": bought}
    data = stepped(con, measures, "edge_users", **days)
    spec = incr.Spec(control="a", metrics=[incr.conversion("bought")])
    copy = data.units(spec).to_polars().sort("user")
    assert copy["bought"].to_list() == [1.0, 0.0, None, None]
    # By the orders alone, e1 and e2 would count from 21 March on, e3 and e4 from the 22nd.
    counted = {}
    for trend in ("completed", "cumulative"):
        rows = incr.analyze(
            data, control="a", metrics=[incr.conversion("bought")], trend=trend
        ).rows
        counted[trend] = {
            row.date: row.n_control + row.n_treatment
            for row in rows
            if row.n_control + row.n_treatment
        }
    assert counted["completed"] == {}
    assert max(counted["cumulative"]) == date(2025, 3, 20)
    assert counted["cumulative"][date(2025, 3, 20)] == 4


def test_a_funnel_from_the_log_is_the_funnel_of_its_users_copy(con):
    funnel = incr.funnel("viewed", "carted", "bought")
    data = stepped(con, steps_of(con))
    copy = data.units(incr.Spec(control="a", metrics=funnel)).to_polars()
    found = incr.analyze(data, control="a", metrics=funnel)
    assert_same(found, incr.analyze(copy, arm="arm", control="a", metrics=funnel), but=OF_EVENTS)


@pytest.mark.cloud
def test_a_funnel_of_twelve_steps_by_three_segments_is_summed_as_its_users_are(con):
    """About the longest statement that a user sends: each warehouse must be able to plan it."""
    users, cuts = con.table("step_users"), {"one": "s04", "two": "s08", "three": "s12"}
    users = users.mutate(
        **{name: ibis.ifelse(users.user <= last, "first", "second") for name, last in cuts.items()}
    )
    steps, before = {}, None
    for i, kind in enumerate(("view", "cart", "buy", "review") * 3):
        before = kind_of(con, kind, days=7, after=before)
        steps[f"step_{i}"] = before
    given = {"unit": "user", "arm": "arm", "exposed": "seen"}
    data = incr.Exposures(users, measures=steps, **given, **STEP_DAYS)
    spec = incr.Spec(control="a", metrics=incr.funnel(*steps))
    summary = incr.summarize(data, spec, by=[*cuts])
    for cut in (None, "two"):
        asked = {"by": cut, "control": "a", "metrics": incr.funnel(*steps)}
        copy = data.units(incr.Spec(**asked)).to_polars()
        expected = incr.analyze(copy, arm="arm", **asked)
        assert_same(incr.analyze(summary, **asked), expected, but=(*OF_EVENTS, "no_events"))


def test_a_ratio_of_two_occurrences_out_of_order_is_read_and_told(con):
    funnel = incr.funnel(
        "viewed", "bought", "carted", "paid"
    )  # out of order, and paid follows nothing
    result = incr.analyze(stepped(con, steps_of(con)), control="a", metrics=funnel)
    assert [note.metric for note in result.notes if note.code == "steps_unordered"] == [
        "carted/bought",
        "paid/carted",
    ]
    copy = stepped(con, steps_of(con)).units(incr.Spec(control="a", metrics=funnel)).to_polars()
    plain = incr.analyze(copy, arm="arm", control="a", metrics=funnel)
    assert "steps_unordered" not in {note.code for note in plain.notes}


def kind_of(con: object, kind: str, **given: object) -> measure.Measure:
    return measure.occurred(
        measure.Events(con.table("step_log"), time="at"), where=_.kind == kind, **given
    )


def test_a_step_after_the_trigger_s_own_event_is_refused_with_a_route(con):
    viewed = kind_of(con, "view")
    for first in (viewed, kind_of(con, "view", days=4)):
        carted = {"carted": kind_of(con, "cart", days=7, after=first)}
        for measures in (carted, carted | {"viewed": first}, {"viewed": first} | carted):
            with pytest.raises(incr.InvalidArgument) as refused:
                stepped(con, measures, trigger=viewed)
            assert (refused.value.field, refused.value.value) == ("measures", "carted")
            assert ("leave 'viewed' out" in refused.value.route) == ("viewed" in measures)
    paying = kind_of(con, "pay", days=7, after=viewed)
    with pytest.raises(incr.InvalidArgument) as refused:
        stepped(con, {"carted": kind_of(con, "cart", days=7, after=paying)}, trigger=viewed)
    assert refused.value.details["missing"] == (repr(paying),)


def test_a_step_may_follow_a_later_visit_than_the_trigger(con):
    carted = kind_of(con, "cart", days=7)
    measures = {
        "came_back": kind_of(con, "view", days=4),
        "late": kind_of(con, "view", band=(1, 4)),
        "carted": carted,
        "again": kind_of(con, "view", days=7, after=carted),
    }
    for name in ("late", "again"):
        measures[f"bought_{name}"] = kind_of(con, "buy", days=7, after=measures[name])
    stepped(con, measures, trigger=kind_of(con, "view"))


def test_the_steps_after_the_trigger_count_from_it(con):
    carted = kind_of(con, "cart", days=7)
    measures = {"carted": carted, "bought": kind_of(con, "buy", days=7, after=carted)}
    found = step_values(con, measures, ["carted", "bought"], trigger=kind_of(con, "view"))
    # s01 to s07, s09 and s13 to s16 viewed. The cart of s07 came at the instant of its view.
    assert found == {
        "carted": [1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1],
        "bought": [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    }


def test_a_step_after_an_equal_measure_it_does_not_list_is_the_listed_step(con):
    viewed, again = (kind_of(con, "view", days=7) for _written in range(2))
    measures = {"viewed": viewed, "carted": kind_of(con, "cart", days=7, after=again)}
    funnel = incr.funnel("viewed", "carted")
    found = incr.analyze(stepped(con, measures), control="a", metrics=funnel)
    assert "steps_unordered" not in {note.code for note in found.notes}


def test_a_step_under_two_names_keeps_the_name_the_call_used(con):
    measures = steps_of(con) | {"watched": steps_of(con)["viewed"]}
    metrics = [incr.conversion("watched"), incr.conversion("carted")]
    columns = stepped(con, measures).units(incr.Spec(control="a", metrics=metrics)).to_polars()
    assert {"watched", "carted"} <= set(columns.columns) and "viewed" not in columns.columns


def test_uptake_limits_a_step_the_same_whether_or_not_the_call_names_it(con):
    took = measure.occurred(measure.Events(con.table("step_log"), time="at"), where=_.kind == "buy")
    data = stepped(con, steps_of(con, column="note", missing="skip") | {"took": took})

    def ordered(days, *names):
        design = incr.Encouragement(uptake="took", exclusion="none", uptake_days=days)
        metrics = [incr.conversion(name) for name in names]
        found = incr.analyze(data, control="a", design=design, metrics=metrics)
        skipped = [note.details for note in found.notes if note.code == "events_skipped"]
        return [row for row in found.rows if row.metric == "ordered"], skipped

    for days, events in ((2, [1]), (30, [])):  # the time to take up is over for all, and for none
        alone = ordered(days, "ordered")
        assert near(alone, ordered(days, "viewed", "carted", "ordered"))
        assert [one["events"] for one in alone[1]] == events


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_quantile_of_very_large_totals_is_read_without_a_warning(con):
    users = LOG.unique("user", keep="first", maintain_order=True)
    rows = users.select("user", ts=pl.col("at") + timedelta(hours=1), amount=pl.lit(3e299))
    late = pl.DataFrame({"user": ["nobody"], "ts": [datetime(2025, 3, 12)], "amount": [0.0]})
    con.create_table("large", pl.concat([rows, late]).to_arrow(), overwrite=True)
    total = measure.total(measure.Events(con.table("large"), time="ts"), "amount")
    data = exposures((con.table("log"), None), {"n": total})
    row = incr.analyze(data, control="a", metrics=[incr.quantile("n", 0.5)]).rows[0]
    assert row.reason is not None or row.effect == 0.0


def test_rows_of_the_log_without_a_user_or_a_time_are_left_out_and_told(con, logs):
    at = datetime(2025, 3, 5)
    lost = pl.DataFrame({"user": [None, None, "late"], "at": [at, at, None], "arm": [*"aba"]})
    con.create_table("torn", pl.concat([LOG, lost], how="diagonal").to_arrow(), overwrite=True)
    measures = {"n": measure.count(logs[1])}
    given = {"control": "a", "metrics": [incr.mean("n")]}
    found = incr.analyze(exposures((con.table("torn"), None), measures), **given)
    assert_same(found, incr.analyze(exposures(logs, measures), **given), but=("exposures_torn",))
    (note,) = (note for note in found.notes if note.code == "exposures_torn")
    assert note.details == {"rows": 3}


def test_a_missing_amount_is_refused_by_default_and_counted(logs):
    data = exposures(logs, {"x": measure.total(logs[1], "amount")})
    with pytest.raises(IncrementError) as caught:
        incr.analyze(data, control="a", metrics=[incr.mean("x")])
    gone = worked_out(lambda r, _days: sum(one[1] is None for one in r), 0, None)
    assert caught.value.code == "missing_values"
    assert caught.value.details["rows"] == sum(gone.values()) > 0


def test_a_query_over_a_dataframe_is_refused():
    """Ibis would copy it into a table of the warehouse."""
    with pytest.raises(IncrementError) as caught:
        incr.analyze(ibis.memtable(USERS), arm="arm", control="a", metrics=[MEAN])
    assert caught.value.code == "unsupported"


# Definitions in files

FILES = """
day_boundary: UTC-05:30
fact_sources:
  - name: events
    sql: SELECT "user", ts, amount, kind AS event, 1 AS one FROM events
    timestamp_column: ts
    entities: [user]
    dims: [people]
    facts:
      - {name: paid, column: amount, missing: skip}
      - {name: seen, column: null}
    properties: [{name: kind, column: event, dtype: string}]
dim_sources:
  - name: people
    sql: SELECT id AS "user", plan_known AS plan FROM users
    entity: user
    properties: [{name: plan, column: plan, dtype: string, as_of: static}]
exposures:
  - name: log
    sql: SELECT "user" AS unit_id, "at" AS ts, arm AS group_id FROM log
metrics:
  - {name: spend, type: mean, entity: user, fact: paid, aggregation: sum, window_days: 4,
     preferred_direction: increase, description: "Spend per unit over four days"}
  - {name: bought, type: conversion, entity: user, fact: paid, window_days: 2,
     preferred_direction: decrease}
  - {name: back, type: retention, entity: user, fact: seen, threshold_days: [2, 4],
     description: " "}
  - name: per_visit
    type: ratio
    preferred_direction: increase
    entity: user
    numerator: {fact: paid, aggregation: sum, window_days: [2, 4]}
    denominator: {fact: paid, aggregation: sum, window_days: 2}
experiments:
  - name: checkout
    description: Whether the new checkout changes spend
    exposure: log
    unit: user
    start: 2025-03-03
    end: 2025-03-08
    observation_end: 2025-03-10
    control_group: a
    n_pre_periods: 5
    allocation: {a: 1, b: 1}
    plan:
      alpha: 0.1
      q: 0.2
      primary:
        metric: spend
        decision_method: {name: cuped, variance_reduction: cuped}
        sensitivity_methods: [{name: plain, variance_reduction: none}]
      secondaries: [bought, back]
      guardrails: [{metric: per_visit, margin: 0.2}]
"""


def written(tmp_path, text: str = FILES):
    path = tmp_path / "shop.yaml"
    path.write_text(text)
    return path


def test_definitions_give_what_the_same_call_gives_in_python(tmp_path, con, logs):
    held = incr.warehouse.load(written(tmp_path), con)
    told = "Spend per unit over four days"
    assert held.description("checkout") == "Whether the new checkout changes spend"
    assert {one.name: one.description for one in held.spec("checkout").metrics} == {
        "spend": told,
        "spend (plain)": told,
        "bought": None,
        "back": None,
        "per_visit": None,
    }
    log, events = logs
    paid, seen = (
        measure.Events(events.table.filter(_.kind == kind), time="ts") for kind in ("paid", "seen")
    )
    by_hand = exposures(
        logs,
        {
            "spend": measure.total(paid, days=4, **AMOUNT),
            "before": measure.total(paid, pre_days=5, **AMOUNT),
            "bought": measure.occurred(paid, days=2, **AMOUNT),
            "back": measure.occurred(seen, band=(2, 4)),
            "later": measure.total(paid, band=(2, 4), **AMOUNT),
            "first": measure.total(paid, days=2, **AMOUNT),
        },
        utc_offset=-5.5,
        observed_through="latest_event",
        observation_end=SEEN,
    )
    spec = incr.Spec(
        control="a",
        alpha=0.1,
        fdr=0.2,
        design=incr.Randomized(allocation={"a": 1, "b": 1}),
        metrics=[
            incr.mean(
                "spend",
                role="primary",
                better="higher",
                covariate="before",
                covariate_missing="zero",
            ),
            incr.mean("spend", name="spend (plain)", better="higher"),
            incr.conversion("bought", role="secondary", better="lower"),
            incr.conversion("back", role="secondary"),
            incr.ratio(
                "later",
                "first",
                name="per_visit",
                role="guardrail",
                better="higher",
                margin_lift=0.2,
            ),
        ],
    )
    mine = held.spec("checkout")
    assert mine.fdr == spec.fdr
    assert [one.better for one in mine.metrics] == [one.better for one in spec.metrics]
    assert_same(
        incr.analyze(held.exposures("checkout"), held.spec("checkout")),
        incr.analyze(by_hand, spec),
        but=("events_skipped",),  # the files make a measure for each metric
    )


@pytest.mark.parametrize(
    ("word", "kind"),
    [
        ("sum", "total"),
        ("count", "count"),
        ("count_distinct", "distinct"),
        ("avg_event", "average"),
        ("avg_calendar_day", "daily_average"),
        ("min", "min"),
        ("max", "max"),
    ],
)
def test_an_aggregation_in_a_file_is_a_measure(word, kind, tmp_path, con, logs):
    changed = FILES.replace(
        "aggregation: sum, window_days: 4,\n", f"aggregation: {word}, window_days: 4,\n"
    )
    assert changed != FILES or word == "sum"
    held = incr.warehouse.load(written(tmp_path, changed), con).exposures(observed_through=SEEN)
    events = measure.Events(logs[1].table.filter(_.kind == "paid"), time="ts")
    made = getattr(measure, kind)(events, days=4, **AMOUNT)
    by_hand = exposures(logs, {"spend": made}, utc_offset=-5.5)
    columns = ["user", "spend"]
    mine, theirs = (
        dict(one.units().to_polars().select(columns).iter_rows()) for one in (held, by_hand)
    )
    assert near(mine, theirs) and any(value is not None for value in mine.values())


@pytest.mark.parametrize("named", ["checkout", None])
def test_rows_of_another_experiment_are_left_out(named, tmp_path, con):
    """A log that names no experiment at all belongs to whoever reads it."""
    half = pl.int_range(pl.len()) % 2 == 0
    keyed = LOG.with_columns(test=pl.when(half).then(pl.lit(named, dtype=pl.String)))
    if named is not None:
        keyed = keyed.with_columns(test=pl.col("test").fill_null("other"))
    con.create_table("keyed", keyed.to_arrow(), overwrite=True)
    text = FILES.replace(
        "arm AS group_id FROM log", "arm AS group_id, test AS experiment_id FROM keyed"
    )
    held = incr.warehouse.load(written(tmp_path, text), con)
    found = set(held.exposures().units().to_polars()["user"])
    mine = keyed.filter(pl.col("test") == named) if named else keyed
    clock = timedelta(hours=-5.5)
    first = mine.group_by("user").agg(day=(pl.col("at").min() + clock).dt.date())
    assert found == set(first.filter(pl.col("day").is_between(START, END))["user"])


@pytest.mark.parametrize("dialect", ["snowflake", "bigquery"])
def test_what_is_asked_of_all_rows_is_read_over_all_of_them(dialect, tmp_path, con):
    """Ibis gives an `any` over a window only the rows so far in these two, in no known order."""
    con.create_table("keyed", LOG.with_columns(test=pl.lit("other")).to_arrow(), overwrite=True)
    text = FILES.replace(
        "arm AS group_id FROM log", "arm AS group_id, test AS experiment_id FROM keyed"
    )
    log = incr.warehouse.load(written(tmp_path, text), con).exposures().table
    unarmed = con.table("users").mutate(arm=_.arm.nullif("c"))
    rows, lost = armed(unarmed, incr.Spec(arm="arm", unit="id"))
    assert lost == (ARM == "c").sum()
    for table in (log, rows):
        sql = ibis.to_sql(table, dialect=dialect)
        assert "UNBOUNDED FOLLOWING" in sql and "CURRENT ROW" not in sql


def test_a_float_that_parts_a_window_is_a_text_where_none_may_and_has_one_zero(con):
    query = Statement(SimpleNamespace(name="bigquery"))
    table = con.table("users").select(
        "w", y=ibis.ifelse(_.w > 3, -0.0, ibis.ifelse(_.w > 2, 0.0, 0.1))
    )
    texts = table.select(y=query.key(table.y)).distinct().to_pyarrow()["y"].to_pylist()
    assert len(texts) == 2 and all(isinstance(one, str) for one in texts)
    assert query.key(table.w).equals(table.w)


def test_no_day_after_the_experiment_is_read(tmp_path, con):
    held = incr.warehouse.load(written(tmp_path), con)
    late, last = (held.exposures(observed_through=day) for day in ("2025-03-14", SEEN))
    assert_same(incr.analyze(late, held.spec()), incr.analyze(last, held.spec()))


def test_every_fault_in_the_files_is_told_at_once(tmp_path):
    text = FILES.replace("secondaries: [bought, back]", "secondaries: [bougt]")
    text = text.replace("exposure: log", "exposure: logs").replace(
        "user, fact: seen, threshold", "user, fact: sean, threshold"
    )
    with pytest.raises(IncrementError) as caught:
        incr.warehouse.load(written(tmp_path, text))
    assert caught.value.code == "invalid_definition"
    for word in ("bougt", "logs", "sean"):
        assert word in str(caught.value)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("SELECT id", "DROP TABLE users; SELECT id"),
        ('SELECT id AS "user", plan_known AS plan FROM users', "DELETE FROM users"),
        ("allocation:", "allocations:"),
        ("name: seen", "name: paid"),
        ("start: 2025-03-03", "start: 2025-03-09"),
        ("margin: 0.2", "margin: 0.2, margin_abs: 1"),
        ("day_boundary: UTC-05:30", "day_boundary: America/New_York"),
        ("plan:\n", "plan:\n      alpha: 0.05\n"),
        ("plan_known AS plan FROM users", "plan_known AS plan FROM users FOR UPDATE"),
        ("plan_known AS plan FROM users", "plan_known AS plan INTO copy FROM users"),
        ("SELECT id AS", "SELECT nextval('s'), id AS"),
        ("fact: paid, aggregation: sum, window_days: 4,\n", "fact: paid, window_days: 4,\n"),
        ("start: 2025-03-03", "start: 2025-03-03 18:00:00"),
        (
            "variance_reduction: cuped}",
            "variance_reduction: cuped_multicovariate, covariates: [{name: b, kind: continuous, "
            "measure: {fact: paid, aggregation: sum, window_days: 3}}]}",
        ),
        ("      q: 0.2\n", "      inference: {kind: asymptotic_mean}\n"),
    ],
)
def test_definitions_that_cannot_be_meant_are_refused(old, new, tmp_path, con):
    assert old in FILES
    with pytest.raises(IncrementError) as caught:
        incr.warehouse.load(written(tmp_path, FILES.replace(old, new, 1)), con)
    assert caught.value.code == "invalid_definition"
    assert con.table("users").count().execute() == N


MISSHAPEN = """
metrics:
  - {name: a, entity: user, fact: seen}
  - {name: b, type: mean, entity: user, fact: seen, filters: [{property: kind, op: like, values: [x]}]}
  - {name: c, type: mean, entity: user, fact: seen, window_days: 0}
  - {name: j, type: mean, entity: user, fact: seen, window_days: [7]}
fact_sources:
  - {name: d, sql: " ", timestamp_column: ts, entities: user, facts: []}
  - {name: e, sql: SELECT 1, timestamp_column: ts, entities: user, facts: []}
experiments:
  - &ok {name: f, exposure: log, unit: user, start: soon, control_group: a, plan: {}}
  - {<<: *ok, name: g, start: 2025-03-03, allocation: [a, b]}
  - {<<: *ok, name: h, start: 2025-03-03, allocation: {a: 1, b: 0}}
  - {<<: *ok, name: i, start: 2025-03-03, design: {mechanism: [x]}}
"""
OF_SHAPE = {
    "metrics[0] (a).type": "'type' is missing",
    "metrics[1] (b).filters[0].op": "none of equals",
    "metrics[2] (c).window_days": "below 1",
    "metrics[3] (j).window_days": "a pair such as [21, 28]",
    "fact_sources[0] (d).sql": "empty",
    "fact_sources[1] (e).entities": "not a list",
    "experiments[0] (f).start": "not a day",
    "experiments[1] (g).allocation": "a value each",
    "experiments[2] (h).allocation.b": "above 0",
    "experiments[3] (i).design.mechanism": "none of encouragement",
}
MEANINGLESS = """
fact_sources:
  - name: events
    sql: SELECT 1
    timestamp_column: ts
    entities: [user]
    facts: [{name: paid, column: amount}, {name: seen, column: null}]
    properties: [{name: kind, column: kind}, {name: plan, column: plan, as_of: static}]
  - {name: t0, sql: SELECT 1, timestamp_column: ts, entities: [user], facts: [], properties: [{name: p0, column: ts}]}
dim_sources:
  - {name: d0, sql: SELECT 1, entity: user, properties: [{name: p, column: p}]}
exposures:
  - {name: log, sql: SELECT 1}
  - {name: x0}
metrics:
  - &m {name: m, type: mean, entity: user, fact: paid, aggregation: sum}
  - {<<: *m, name: m0, margin: 0.1}
  - {<<: *m, name: m1, winsorization: {lower_value: 5, upper_value: 3}}
  - {<<: *m, name: m2, filters: [{property: kind, op: between, values: [b, a]}]}
  - {<<: *m, name: m3, filters: [{property: kind, op: equals, values: [3]}]}
  - {<<: *m, name: m4, filters: [{property: age, op: equals, values: [x]}]}
  - {name: m5, type: retention, entity: user, fact: seen, threshold_days: [4, 2]}
  - {name: m6, type: active, entity: user, fact: seen, window_days: 3}
  - {name: m7, type: total, fact: seen}
  - {name: m8, type: conversion, entity: user, fact: seen, window_days: [7, 14]}
  - {name: m9, type: mean, entity: user, fact: paid, aggregation: sum, window_days: [14, 7]}
  - {name: m10, type: conversion, entity: user, fact: seen, window_days: [7, 7]}
  - {name: m11, type: conversion, entity: user, fact: seen, window_days: [0, 7]}
  - {name: m12, type: ratio, entity: user, denominator: {fact: seen},
     numerator: {fact: paid, aggregation: sum, window_days: 7}}
  - {name: m13, type: ratio, entity: user,
     numerator: {fact: paid, aggregation: sum, window_days: 7},
     denominator: {fact: paid, aggregation: sum, window_days: [0, 7]}}
experiments:
  - &e {name: e, exposure: log, unit: user, start: 2025-03-03, control_group: a, plan: {primary: m}}
  - {<<: *e, name: e0, trigger: nope}
  - {<<: *e, name: e1, end: 2025-03-01}
  - {<<: *e, name: e2, observation_end: 2025-03-09}
  - {<<: *e, name: e3, allocation: {b: 1, c: 1}}
  - {<<: *e, name: e4, intervention_grain: cluster}
  - {<<: *e, name: e5, breakouts: [{property: kind}]}
  - {<<: *e, name: e6, plan: {primary: m7}}
  - {<<: *e, name: e7, plan: {primary: m, inference: {kind: always_valid, expected_decision_sample_size: 9}}}
  - {<<: *e, name: e8, plan: {primary: {metric: m, decision_method: {name: cuped, variance_reduction: cuped}}}}
  - {<<: *e, name: e9, plan: {primary: {metric: m, decision_method: {name: n, conversion_inference: finite_sample}}}}
  - {<<: *e, name: f0, plan: {primary: {metric: m, decision_method: {name: n, variance_reduction: cuped,
      covariates: [{name: c, kind: continuous, property: plan}]}}}}
  - {<<: *e, name: f1, plan: {primary: {metric: m, decision_method: {name: n, variance_reduction: cuped,
      covariates: [{name: c, kind: continuous, source: events}]}}}}
  - {<<: *e, name: f2, unit: shop}
"""
OF_MEANING = {
    "(t0)": "'p0' cannot be the time column",
    "(d0)": "without validity",
    "(x0)": "either sql or fact",
    "(m0)": "needs preferred_direction",
    "(m1)": "lower limit",
    "(m2)": "not in order",
    "(m3)": "does not fit the property 'kind'",
    "(m4)": "no property 'age'",
    "(m5)": "such as [7, 14]",
    "(m6)": "does not go with type: active",
    "(m8)": "type: retention with threshold_days: [7, 14]",
    "(m9)": "such as [21, 28]",
    "(m10)": "such as [21, 28]",
    "(m11)": "window_days: 7",
    "(m12)": "give the denominator a window_days",
    "(m13)": "numerator and denominator are the same",
    "(e0)": "no exposure 'nope'",
    "(e1)": "ends before it starts",
    "(e2)": "needs an end",
    "(e3)": "control included",
    "(e4)": "needs a cluster",
    "(e5)": "can change after exposure",
    "(e6)": "no value per unit",
    "(e7)": "expected_decision_sample_size does not go with kind: always_valid",
    "(e8)": "n_pre_periods is 0",
    "(e9)": "for a conversion or a retention",
    "(f0)": "is not continuous",
    "(f1)": "'c' needs either property or measure",
    "(f2)": "not per its unit 'shop'",
}


@pytest.mark.parametrize(
    ("text", "faults"), [(MISSHAPEN, OF_SHAPE), (MEANINGLESS, OF_MEANING)], ids=["shape", "meaning"]
)
def test_each_fault_is_told_once_beside_its_place(text, faults, tmp_path):
    with pytest.raises(IncrementError) as caught:
        incr.warehouse.load(written(tmp_path, text))
    refused = caught.value
    told = [f"{refused.value}: {refused.reason}", *refused.details["more"]]
    assert len({*told}) == len(told)
    for place, words in faults.items():
        assert any(place in one and words in one for one in told), (place, words, told)
    rest = [one for one in told if not any(place in one for place in faults)]
    assert not rest


def test_a_definition_that_the_warehouse_refuses_has_the_words_of_its_driver(tmp_path, con):
    held = incr.warehouse.load(written(tmp_path, FILES.replace("FROM users", "FROM userz")), con)
    with pytest.raises(IncrementError, match="userz") as caught:
        held.exposures()
    assert caught.value.value == "dim_sources[0] (people)"


@pytest.mark.skipif(POSTGRES, reason="it is about DuckDB")
@pytest.mark.parametrize("asked", ["definitions", "store", "table"])
def test_a_duckdb_that_ibis_does_not_know_yet_is_named(asked, tmp_path, monkeypatch):
    """DuckDB 2 lacks a method that Ibis 12 calls; the file, the store and the table are right."""
    con = connect()
    for name, table in (("users", USERS), ("log", LOG), ("events", EVENTS)):
        con.create_table(name, table.to_arrow())
    held, users = incr.warehouse.load(written(tmp_path), con), con.table("users")

    def lacking(*_, **__):
        raise AttributeError("the connection has no attribute 'fetch_arrow_table'")

    for name in ("sql", "list_tables", "to_pyarrow"):
        monkeypatch.setattr(con, name, lacking)
    given = {"arm": "arm", "control": "a", "metrics": [MEAN]}
    calls = {
        "definitions": held.exposures,
        "store": incr.Store(con).runs,
        "table": lambda: incr.analyze(users, **given),
    }
    with pytest.raises(IncrementError) as caught:
        calls[asked]()
    assert (caught.value.code, caught.value.field) == ("unsupported", "con")
    assert "duckdb<2" in caught.value.route


WORDS = """
fact_sources:
  - name: events
    sql: SELECT "user", ts, kind, 'worded' AS event FROM events
    timestamp_column: ts
    entities: [user]
    facts: [{name: worded, column: kind, missing: skip}]
exposures: [{name: log, sql: 'SELECT "user" AS unit_id, "at" AS ts, arm AS group_id FROM log'}]
metrics:
  - {name: words, type: mean, entity: user, fact: worded, aggregation: count_distinct,
     window_days: 4}
  - {name: rows, type: mean, entity: user, fact: worded, aggregation: count, window_days: 4}
  - {name: said, type: conversion, entity: user, fact: worded, window_days: 4}
experiments:
  - {name: x, exposure: log, unit: user, start: 2025-03-03, end: 2025-03-08, control_group: a,
     observation_end: 2025-03-10, n_pre_periods: 5, plan: {primary: words, secondaries: [said, rows]}}
"""


def test_a_file_counts_the_words_of_a_column(tmp_path, con, logs):
    data = incr.warehouse.load(written(tmp_path, WORDS), con).exposures()
    window, before = {"days": 4, "missing": "skip"}, {"pre_days": 5, "missing": "skip"}
    kinds = {"words": measure.distinct, "said": measure.occurred, "rows": measure.count}
    by_hand = {name: kind(logs[1], "kind", **window) for name, kind in kinds.items()}
    by_hand |= {"words_before": measure.distinct(logs[1], "kind", **before)}
    by_hand |= {
        f"{one}_before": measure.count(logs[1], "kind", **before) for one in ("said", "rows")
    }
    expected = exposures(logs, by_hand).units().to_polars().sort("user").select(*by_hand)
    assert data.units().to_polars().sort("user").select(*by_hand).equals(expected)
    assert expected["words"].max() > 1 and expected["words_before"].max() > 1
    with pytest.raises(IncrementError) as caught:
        summed = WORDS.replace("aggregation: count_distinct", "aggregation: sum")
        incr.warehouse.load(written(tmp_path, summed), con).exposures()
    assert caught.value.code == "invalid_definition"


@pytest.mark.parametrize(
    "source",
    [
        "duckdb_secrets()",
        "system.main.duckdb_secrets()",
        "read_text('/etc/hosts')",
        "READ_BLOB('/etc/hosts')",
        "glob('/*')",
        "(SELECT getenv('HOME'))",
        "(SELECT current_setting('s3_secret_access_key'))",
        "duckdb_settings()",
        "read_ndjson_objects('/etc/hosts')",
        "read_json_objects('/etc/hosts')",
        "sniff_csv('/etc/hosts')",
        "(SELECT which_secret('a', 's3'))",
        "query('SELECT * FROM read_text(''/etc/hosts'')')",
        "read_parquet('people.parquet'), LATERAL read_text(path)",
    ],
)
def test_sql_that_names_an_obvious_way_to_secrets_is_refused(source, tmp_path, con):
    text = FILES.replace("plan_known AS plan FROM users", f"plan_known AS plan FROM {source}")
    for bound in (None, con):
        with pytest.raises(IncrementError) as caught:
            incr.warehouse.load(written(tmp_path, text), bound)
        assert caught.value.code == "invalid_definition"


@pytest.mark.parametrize("reader", ["read_parquet", "read_csv", "read_csv_auto", "read_json"])
def test_a_file_that_is_a_table_may_be_read(reader, tmp_path, con):
    source = f"{reader}('/data/people')"
    text = FILES.replace("plan_known AS plan FROM users", f"plan_known AS plan FROM {source}")
    assert incr.warehouse.load(written(tmp_path, text), con).experiments == ("checkout",)


def test_sql_for_a_warehouse_that_nobody_can_parse_is_refused(tmp_path, con):
    ours = {"name": "mystery", "dialect": None}
    stranger = type("Stranger", (type(con),), ours)()
    with pytest.raises(IncrementError, match="mystery") as caught:
        incr.warehouse.load(written(tmp_path), stranger)
    assert caught.value.code == "invalid_definition"


@pytest.mark.parametrize("key", ["decision_method: {}", "sensitivity_methods: [{}]"])
def test_a_quantile_with_a_covariate_is_refused_when_the_files_are_read(key, tmp_path):
    median = "  - {name: med, type: quantile, quantile: 0.5, entity: user, fact: paid,\n     "
    text = FILES.replace(
        "experiments:", f"{median}aggregation: sum, window_days: 4}}\nexperiments:"
    )
    method = key.format("{name: cuped, variance_reduction: cuped}")
    text = text.replace("[bought, back]", f"[{{metric: med, {method}}}]")
    with pytest.raises(IncrementError, match="quantile") as caught:
        incr.warehouse.load(written(tmp_path, text))
    assert caught.value.code == "invalid_definition"


def test_the_clock_and_the_days_of_an_experiment_come_before_those_of_the_files(tmp_path, con):
    text = FILES.replace("unit: user\n    start: 2025-03-03", "unit: user\n    day_boundary: UTC+02:00\n"
                         "    start: 2025-03-02T22:00:00+00:00")  # fmt: skip
    text = text.replace("end: 2025-03-08", "end: 2025-03-07T22:00:00+00:00")
    text = text.replace("observation_end: 2025-03-10", "observation_end: 2025-03-09T22:00:00Z")
    found = incr.warehouse.load(written(tmp_path, text), con).exposures()
    assert (found.utc_offset, found.start, found.end) == (2.0, START, END)
    assert found.observation_end == SEEN


FILTERS = {
    "equals": ([2.0], lambda v: v == 2.0),
    "not_equals": ([2.0], lambda v: v != 2.0),
    "in": ([1.0, 2.0], lambda v: v in (1.0, 2.0)),
    "not_in": ([1.0, 2.0], lambda v: v not in (1.0, 2.0)),
    "gt": ([2.0], lambda v: v > 2.0),
    "gte": ([2.0], lambda v: v >= 2.0),
    "lt": ([2.0], lambda v: v < 2.0),
    "lte": ([2.0], lambda v: v <= 2.0),
    "between": ([1.0, 2.0], lambda v: 1.0 <= v <= 2.0),
}


def test_a_filter_in_a_file_keeps_the_events_it_says(tmp_path, con):
    """Each user has one event a day of each value; a null meets no filter."""
    values, days = [0.0, 1.0, 2.0, 3.0, None], range(8)
    users = pl.DataFrame({"user": ["x", "y"], "at": [datetime(2025, 3, 3)] * 2, "arm": ["a", "b"]})
    made = [("x", datetime(2025, 3, 3 + d, 12), "seen", v) for d in days for v in values]
    events = pl.DataFrame(made, schema=["user", "ts", "event", "size"], orient="row")
    con.create_table("few", users.to_arrow(), overwrite=True)
    con.create_table("sized", events.to_arrow(), overwrite=True)
    metrics = "".join(
        f"  - {{name: {op}, type: mean, entity: user, fact: seen, window_days: 2, "
        f"filters: [{{property: size, op: {op}, values: {given}}}]}}\n"
        for op, (given, _rule) in FILTERS.items()
    )
    metrics += (
        "  - {name: back, type: retention, entity: user, fact: seen, threshold_days: [7, 9]}\n"
    )
    text = f"""
fact_sources:
  - {{name: events, sql: SELECT * FROM sized, timestamp_column: ts, entities: [user],
     facts: [{{name: seen, column: null}}],
     properties: [{{name: size, column: size, dtype: float}}]}}
exposures:
  - {{name: log, sql: 'SELECT "user" AS unit_id, "at" AS ts, arm AS group_id FROM few'}}
metrics:
{metrics}
experiments:
  - {{name: one, exposure: log, unit: user, start: 2025-03-03, end: 2025-03-03,
     observation_end: 2025-03-10, control_group: a, plan: {{primary: gt, secondaries:
     [{", ".join(name for name in (*FILTERS, "back") if name != "gt")}]}}}}
"""
    held = incr.warehouse.load(written(tmp_path, text), con)
    (row,) = (
        held.exposures(observed_through="2025-03-10")
        .units()
        .filter(_.user == "x")
        .to_pyarrow()
        .to_pylist()
    )
    for op, (_given, rule) in FILTERS.items():
        assert row[op] == 2 * sum(rule(value) for value in values if value is not None), op
    assert row["back"] is None  # days 7 and 8 after 3 March end on the 11th
    text = text.replace("threshold_days: [7, 9]", "threshold_days: [7, 8]")
    held = incr.warehouse.load(written(tmp_path, text), con)
    (row,) = (
        held.exposures(observed_through="2025-03-10")
        .units()
        .filter(_.user == "x")
        .to_pyarrow()
        .to_pylist()
    )
    assert row["back"] == 1.0


def test_rows_of_a_dimension_hold_to_the_instant_before_the_next(tmp_path, con):
    at = datetime(2025, 3, 1, 12)
    text = FILES.replace(
        """SELECT id AS "user", plan_known AS plan FROM users
    entity: user
    properties: [{name: plan, column: plan, dtype: string, as_of: static}]""",
        """SELECT * FROM spans
    entity: user
    validity: {valid_from: valid_from, valid_to: valid_to}
    properties: [{name: plan, column: plan, dtype: string, as_of: pre_exposure}]""",
    ).replace("control_group: a", "control_group: a\n    breakouts: [{property: plan}]")
    spans = [("free", datetime(2025, 1, 1), at), ("pro", at, None)]
    rows = [(f"u{i}", *span) for i in range(260) for span in spans]
    nobody = [(None, *spans[1])] * 2  # they match no user, so they are no fault

    def read(rows: list) -> dict:
        table = pl.DataFrame(rows, schema=["user", "plan", "valid_from", "valid_to"], orient="row")
        con.create_table("spans", table.to_arrow(), overwrite=True)
        units = incr.warehouse.load(written(tmp_path, text), con).exposures().units()
        return dict(units.to_polars().select("user", "plan").iter_rows())

    last = {}
    for user, ts in EVENTS.select("user", "ts").iter_rows():
        if user in (first := enrolled(-5.5)) and ts - timedelta(hours=5.5) < first[user]:
            last[user] = max(ts, last.get(user, ts))
    assert read(rows + nobody) == {
        user: None if user not in last else "free" if last[user] < at else "pro"
        for user in enrolled(-5.5)
    }
    overlap = datetime(2024, 1, 1), datetime(2025, 1, 2)
    for twice in (("u1", "old", *overlap), ("u1", *spans[1]), ("u1", "never", at, at)):
        with pytest.raises(IncrementError) as caught:
            read([*rows, twice])
        assert (caught.value.code, caught.value.field) == ("duplicate_units", "dims")


def test_a_dimension_holds_from_one_day_to_the_next(tmp_path, con):
    """Of two rows for a user, the one that held at its last event before exposure is its segment;
    a change at the instant of that event holds already.
    """
    clock, first, last = timedelta(hours=-5.5), enrolled(-5.5), {}
    for user, ts, _amount, _kind in EVENTS.iter_rows():
        if user in first and ts + clock < first[user]:
            last[user] = max(ts, last.get(user, ts))
    changes = {f"u{i}": datetime(2025, 3, 5) for i in range(260)}
    changes |= {user: ts for user, ts in last.items() if user.endswith("3")}
    changed = [
        (user, since, plan)
        for user, change in changes.items()
        for since, plan in ((datetime(2025, 1, 1), "free"), (change, "pro"))
    ]
    table = pl.DataFrame(changed, schema=["id", "since", "plan"], orient="row")
    con.create_table("plans", table.to_arrow(), overwrite=True)
    text = FILES.replace(
        """sql: SELECT id AS "user", plan_known AS plan FROM users
    entity: user
    properties: [{name: plan, column: plan, dtype: string, as_of: static}]""",
        """sql: SELECT id AS "user", since, plan FROM plans
    entity: user
    validity: {changed_at: since}
    properties: [{name: plan, column: plan, dtype: string, as_of: pre_exposure}]""",
    ).replace("control_group: a", "control_group: a\n    breakouts: [{property: plan}]")
    held = incr.warehouse.load(written(tmp_path, text), con)
    assert "by='plan'" in repr(held)  # no call reads a breakout unasked
    rows = held.exposures().units().to_polars()
    for user, day, plan in rows.select("user", "exposed_day", "plan").iter_rows():
        assert first[user].date() == day
        expected = None
        if user in last:
            expected = "free" if last[user] < changes[user] else "pro"
        assert plan == expected


def test_the_arms_are_checked_day_by_day_in_every_source(con):
    """2% treated for five days and then 18%, declared a tenth: the total fits and no day before."""
    rows = [
        {"id": f"{day}-{at}", "arm": "b" if at < (8 if day < 5 else 72) else "a", "day": day}
        for day in range(10)
        for at in range(400)
    ]
    # One arm is written in the morning and the other at noon.
    hours = pl.when(pl.col("arm") == "a").then(1).otherwise(12)
    stamp = datetime(2025, 3, 1) + pl.duration(days="day", hours=hours)
    ramp = pl.DataFrame(rows).with_columns(y=pl.lit(1.0), at=stamp)
    ramp = ramp.with_columns(on=pl.col("at").dt.date(), late=pl.col("day") + hours / 24)
    ramp = ramp.with_columns(shop=pl.col("arm") + pl.col("id").str.slice(-1))
    table = con.create_table("ramp", ramp.to_arrow())
    then = {"a": 1960, "b": 40}
    design = incr.Randomized(allocation={"a": 0.9, "b": 0.1})
    given = {"arm": "arm", "control": "a", "unit": "id", "design": design}
    given["metrics"] = [incr.mean("y")]
    for column in ("at", "on", "day", "late"):
        here = incr.analyze(ramp, exposed=column, **given)
        there = incr.analyze(table, exposed=column, **given)
        assert here.sample_ratio.then == there.sample_ratio.then == then
        assert here.sample_ratio.p_value == there.sample_ratio.p_value
        assert [note.code for note in there.notes] == ["arms_off_plan"]
    alone = incr.analyze(table, **given).sample_ratio
    assert alone.finding == "consistent" and alone.then is None
    # Days that are not known of every user, or not days, leave the check on the total, and it is told.
    for days in (table["at"].epoch_seconds(), ibis.ifelse(table["day"] > 0, table["at"], None)):
        found = incr.analyze(table.mutate(at=days), exposed="at", **given)
        assert found.sample_ratio == alone
        assert [note.code for note in found.notes] == ["entry_not_dated"]
    shops = given | {"design": incr.Randomized(cluster="shop", allocation={"a": 0.9, "b": 0.1})}
    clustered = incr.analyze(table, exposed="at", **shops).sample_ratio
    assert clustered.clusters and clustered.then is None
    said = incr.Exposures(
        table,
        unit="id",
        arm="arm",
        exposed="at",
        start=date(2025, 3, 1),
        observed_through=date(2025, 3, 20),
    )
    given = {"control": "a", "design": design, "metrics": [incr.mean("y")]}
    assert incr.analyze(said, **given).sample_ratio.then == then
    summary = incr.summarize(said, **given)
    assert incr.analyze(summary, **given).sample_ratio.then == then
    # The way out: from the day on which the planned share was reached.
    late = replace(said, start=date(2025, 3, 6))
    given["design"] = incr.Randomized(allocation={"a": 0.82, "b": 0.18})
    assert incr.analyze(late, **given).sample_ratio.finding == "consistent"


def test_the_arms_of_triggered_units_are_checked_by_their_own_counts(con):
    """The share rose from 2% to 18% among all, and is a tenth of those whose trigger fired."""
    rows = [
        {"id": f"{day}-{at}", "arm": "b" if at < (8 if day < 5 else 72) else "a", "day": day,
         "fired": at < 5 or 72 <= at < 117}
        for day in range(10) for at in range(400)
    ]  # fmt: skip
    ramp = pl.DataFrame(rows).with_columns(at=datetime(2025, 3, 1, 9) + pl.duration(days="day"))
    con.create_table("ramped", ramp.to_arrow(), overwrite=True)
    later = {"ts": pl.col("at") + pl.duration(hours=1)}
    last = pl.DataFrame({"id": ["nobody"], "ts": [datetime(2025, 3, 20)]})
    for name, some in (("fired", ramp.filter("fired")), ("used", ramp)):
        events = pl.concat([some.select("id", **later), last])
        con.create_table(f"ramped_{name}", events.to_arrow(), overwrite=True)
    fired, used = (
        measure.Events(con.table(f"ramped_{name}"), time="ts") for name in ("fired", "used")
    )
    log = incr.Exposures(
        con.table("ramped"),
        unit="id",
        arm="arm",
        exposed="at",
        start=date(2025, 3, 1),
        end=date(2025, 3, 10),
        observed_through=date(2025, 3, 15),
        measures={"n": measure.count(used)},
        trigger=measure.occurred(fired),
    )
    given = {"control": "a", "metrics": [incr.mean("n")]}
    given["design"] = incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent")
    picked = ramp.filter("fired").with_columns(n=1.0)
    (alone, *_), checks = (
        incr.health.check(data, **given, **more).rows
        for data, more in ((picked, {"arm": "arm"}), (log, {}))
    )
    (sizes,) = (row for row in checks if row.check == "triggered_arm_sizes")
    assert (sizes.finding, sizes.p_value, sizes.details) == (
        alone.finding,
        alone.p_value,
        alone.details,
    )
    assert sizes.details["units"] == {"a": 450, "b": 50} and sizes.finding == "consistent"
    # Of all the units it is the same rollout as without a trigger, and is told so.
    whole = incr.health.check(replace(log, trigger=None), **given).rows[0]
    assert whole.finding == "mismatch" and checks[0].details == whole.details
    decided = incr.analyze(log, **given | {"metrics": [incr.mean("n", role="primary")]})
    assert (decided.sample_ratio.finding, decided.sample_ratio.reason) == ("mismatch", None)
    assert "allocation_mismatch" in decided.decision.reasons
    assert incr.sitewide.impact(log, **given).sample_ratio == decided.sample_ratio


@pytest.mark.parametrize(
    ("fires", "verdict", "reasons"),
    [(10, "pass", ()), (7, "block", ("trigger_mismatch",))],
    ids=["alike", "less in b"],
)
def test_a_trigger_that_fires_alike_in_the_arms_gets_a_verdict_and_another_blocks(
    fires, verdict, reasons, con
):
    """All 4,000 users are split in half. Those the trigger picked, as a dataframe, say the same."""
    users = pl.DataFrame({"id": range(4000)}).with_columns(
        arm=pl.when(pl.col("id") % 2 == 0).then(pl.lit("a")).otherwise(pl.lit("b")),
        at=pl.lit(datetime(2025, 3, 1, 9)),
        n=1.0 + pl.col("id") % 7 + pl.col("id") % 2,
    )
    picked = users.filter((pl.col("arm") == "a") | (pl.col("id") // 2 % 10 < fires))
    last = pl.DataFrame({"id": [-1], "at": [datetime(2025, 3, 20)], "n": [0.0]})
    # The first event of a user is what fires, and the amount comes with the second.
    events = [picked.select("id", pl.col("at") + pl.duration(hours=at), "n") for at in (1, 2)]
    con.create_table("halved", users.to_arrow(), overwrite=True)
    con.create_table("halved_events", pl.concat([*events, last]).to_arrow(), overwrite=True)
    seen = measure.Events(con.table("halved_events"), time="at")
    log = incr.Exposures(
        con.table("halved"),
        unit="id",
        arm="arm",
        exposed="at",
        start="2025-03-01",
        observed_through="2025-03-15",
        measures={"n": measure.total(seen, "n")},
        trigger=measure.occurred(seen),
    )
    spec = incr.Spec(
        control="a",
        metrics=[incr.mean("n", role="primary", better="higher")],
        design=incr.Randomized(allocation={"a": 1, "b": 1}),
    )
    assert incr.analyze(picked, spec, arm="arm").decision.verdict == verdict
    for data in (log, incr.summarize(log, spec)):
        found = incr.analyze(data, spec)
        assert (found.decision.verdict, found.decision.reasons) == (verdict, reasons)
        assert found.sample_ratio.counts == {"a": 2000, "b": 2000}
        assert found.sample_ratio.picked == {"a": 2000, "b": 200 * fires}
        (counted,) = (note for note in found.notes if note.code == "only_triggered")
        assert f"{2000 + 200 * fires:,} of 4,000 assigned" in counted.message
        told = {note.code for note in found.notes} & {"trigger_off_plan", "arms_off_plan"}
        assert told == ({"trigger_off_plan"} if reasons else set())
    site = incr.sitewide.impact(log, spec)
    assert site.sample_ratio == found.sample_ratio
    assert told == {note.code for note in site.notes} & {"trigger_off_plan", "arms_off_plan"}
    looks = spec.replace(sequential=incr.Sequential(method="asymptotic", expected_units=4000))
    log = replace(log, measures={"n": measure.total(seen, "n", days=3)})
    look = incr.analyze(log, looks)
    assert "only_triggered" in {note.code for note in look.notes}
    assert ("trigger_mismatch" in look.decision.reasons) == bool(reasons)


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_a_look_checks_the_arms_of_units_whose_windows_are_open_and_reads_no_outcome(method, con):
    """The share rose from 2% to 18%, a tenth in all. Half of the units have days to come."""
    at = pl.datetime(2025, 3, 1, 9) + pl.duration(days="day", minutes="k")
    users = (
        pl.DataFrame({"day": range(10)})
        .join(pl.DataFrame({"k": range(200)}), how="cross")
        .with_columns(at=at, id=pl.format("{}-{}", "day", "k"))
        .with_columns(arm=pl.when(pl.col("k") < pl.when(pl.col("day") < 5).then(4).otherwise(36))
                      .then(pl.lit("b")).otherwise(pl.lit("a")))
    )  # fmt: skip
    con.create_table("staged", users.to_arrow(), overwrite=True)
    through, days = date(2025, 3, 11), 7
    settled = pl.col("day") <= (through - date(2025, 3, 1)).days - (days - 1)
    exact, decides = method == "exact", {"role": "primary", "better": "higher"}
    kind, metric = (
        ("occurred", incr.conversion("n", **decides))
        if exact
        else ("count", incr.mean("n", **decides))
    )
    looks = {"method": method} | ({} if exact else {"expected_units": 2000})
    given = {
        "control": "a",
        "metrics": [metric],
        "design": incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent"),
    }

    def bought(open_ones: pl.Expr) -> incr.Exposures:
        """Every third settled unit bought, and of the others those of the expression."""
        some = pl.when(settled).then(pl.col("k") % 3 == 0).otherwise(open_ones)
        after = pl.col("at") + pl.duration(hours=1)
        events = users.filter(some).select("id", ts=after)
        last = pl.DataFrame({"id": ["nobody"], "ts": [datetime(2025, 3, 20)]})
        name = f"bought_{method}"
        con.create_table(name, pl.concat([events, last]).to_arrow(), overwrite=True)
        source = measure.Events(con.table(name), time="ts")
        return incr.Exposures(
            con.table("staged"), unit="id", arm="arm", exposed="at", start=date(2025, 3, 1),
            observed_through=through, measures={"n": getattr(measure, kind)(source, days=days)},
        )  # fmt: skip

    found = []
    for open_ones in (pl.lit(value=False), pl.col("arm") == "b"):
        data = bought(open_ones)
        look = incr.analyze(data, sequential=incr.Sequential(**looks), **given)
        found.append((look.rows, look.sample_ratio, look.notes, look.decision))
        # A mean's plan compares no more of the larger arm than it needs.
        assert look.rows[0].n_treatment == users.filter(settled & (pl.col("arm") == "b")).height
        for result in (look, incr.analyze(data, **given)):  # a finished analysis checks it too
            assert result.sample_ratio.counts == {"a": 1800, "b": 200}
            assert result.sample_ratio.then == {"a": 980, "b": 20}
            assert {"arms_off_plan", "window_not_over"} <= {note.code for note in result.notes}
            assert result.decision.verdict == "block"
    assert found[0] == found[1]  # what the open units did so far is nowhere


def test_a_look_names_the_units_waiting_for_any_metric_once(con):
    """Units enter on ten days, 200 a day, one in ten in arm b. Through day 11, the 4-day metric
    waits for days 8 and 9, the 7-day one for days 5 to 9: one note counts the 1,000 waiting."""
    at = pl.datetime(2025, 3, 1, 9) + pl.duration(days="day", minutes="k")
    users = (
        pl.DataFrame({"day": range(10)})
        .join(pl.DataFrame({"k": range(200)}), how="cross")
        .with_columns(at=at, id=pl.format("{}-{}", "day", "k"))
        .with_columns(arm=pl.when(pl.col("k") % 10 == 0).then(pl.lit("b")).otherwise(pl.lit("a")))
        .with_columns(y=1.0)  # a column of the table, which no measure makes
    )  # fmt: skip
    con.create_table("entries", users.to_arrow(), overwrite=True)
    events = users.select("id", ts=pl.col("at") + pl.duration(hours=1))
    last = pl.DataFrame({"id": ["nobody"], "ts": [datetime(2025, 3, 20)]})
    con.create_table("answers", pl.concat([events, last]).to_arrow(), overwrite=True)
    source = measure.Events(con.table("answers"), time="ts")
    data = incr.Exposures(
        con.table("entries"), unit="id", arm="arm", exposed="at", start=date(2025, 3, 1),
        observed_through=date(2025, 3, 11),
        measures={"short": measure.count(source, days=4), "long": measure.count(source, days=7)},
    )  # fmt: skip
    look = incr.analyze(
        data,
        sequential=incr.Sequential(method="asymptotic", expected_units=2000),
        control="a",
        metrics=[incr.mean("short"), incr.mean("long"), incr.mean("y")],
        design=incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent"),
    )
    (waiting,) = [note for note in look.notes if note.code == "window_not_over"]
    assert waiting.metric == "long"  # the longest window
    assert waiting.details == {"left_out": {"a": 900, "b": 100}, "units": {"a": 1800, "b": 200}}


@pytest.mark.cloud
def test_a_day_of_entry_is_one_in_utc_whatever_the_clock_of_the_session(con):
    """Of a time with a zone, where a session of its own may stand on another day."""
    rows = [(at, "ab"[at % 2], datetime(2025, 3, 1 + at // 50, 1, tzinfo=UTC)) for at in range(200)]
    table = pl.DataFrame(rows, schema=["id", "arm", "at"], orient="row").with_columns(y=1.0)
    con.create_table("zoned_entry", table.to_arrow(), overwrite=True)
    spec = incr.Spec(arm="arm", control="a", exposed="at", metrics=[incr.mean("y")])
    stored = incr.summarize(con.table("zoned_entry"), spec)
    assert stored.arms.entered == incr.summarize(table, spec).arms.entered


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("kind", ["zone", "date text", "time text", "label", "words", "flag"])
def test_the_day_of_entry_is_read_alike_in_every_source(con, kind, staged):
    """One arm is written at 01:00 and the other at 12:00 in Tokyo, which are two days in UTC."""
    share = pl.when(pl.col("day") < 5).then(0.02).otherwise(0.18) if staged else pl.lit(0.1)
    users = pl.DataFrame({"id": range(4000)}).with_columns(day=pl.col("id") // 400, y=1.0)
    treated = pl.col("id") % 400 < share * 400
    hours = pl.when(treated).then(12).otherwise(1)
    local = datetime(2025, 3, 1) + pl.duration(days="day", hours=hours, minutes=pl.col("id") % 3)
    said = {
        "zone": local.dt.replace_time_zone("Asia/Tokyo"),
        "date text": local.dt.date().cast(pl.String),
        "time text": local.dt.to_string("%Y-%m-%d %H:%M"),
        "label": pl.lit("d") + pl.col("day").cast(pl.String),
        "words": pl.lit("soon"),
        "flag": pl.lit(True),
    }[kind]
    users = users.with_columns(
        said.alias("at"), arm=pl.when(treated).then(pl.lit("b")).otherwise(pl.lit("a"))
    )
    con.create_table("entry_kinds", users.to_arrow(), overwrite=True)
    design = incr.Randomized(allocation={"a": 0.9, "b": 0.1})
    spec = incr.Spec(
        arm="arm", control="a", unit="id", exposed="at", metrics=[incr.mean("y")], design=design
    )
    here, there = (incr.analyze(data, spec) for data in (users, con.table("entry_kinds")))
    assert here.sample_ratio == there.sample_ratio
    assert [note.code for note in here.notes] == [note.code for note in there.notes]
    told = kind in ("words", "flag")
    assert ("entry_not_dated" in [note.code for note in here.notes]) == told
    seen = staged and not told
    assert here.sample_ratio.finding == ("mismatch" if seen else "consistent")
    assert (here.sample_ratio.then is not None) == seen


def test_a_look_checks_the_arms_of_users_whose_days_are_not_over(con):
    """What blocked at one look must not pass at the next: 2% treated, then 18%, a tenth in all."""
    ramp = pl.DataFrame(
        {"id": f"{day}-{at}", "arm": "b" if at < (8 if day < 5 else 72) else "a", "day": day}
        for day in range(10)
        for at in range(400)
    )
    ramp = ramp.with_columns(at=datetime(2025, 3, 1) + pl.duration(days="day", hours=5))
    paid = ramp.select("id", at=pl.col("at") + pl.duration(hours=1), amount=5.0 + pl.col("day"))
    log, events = (
        con.create_table(name, one.to_arrow()) for name, one in (("ramp_log", ramp), ("paid", paid))
    )
    said = incr.Exposures(
        log,
        unit="id",
        arm="arm",
        exposed="at",
        start=date(2025, 3, 1),
        observed_through=date(2025, 3, 8),
        measures={
            "spend": measure.total(measure.Events(events, time="at"), "amount", days=3),
        },
    )
    spec = incr.Spec(
        control="a",
        metrics=[incr.mean("spend", role="primary", better="higher")],
        design=incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent"),
        sequential=incr.Sequential(method="asymptotic", expected_units=4000),
    )
    first = incr.analyze(said, spec)
    last = incr.analyze(replace(said, observed_through=date(2025, 3, 11)), previous=first)
    for found in (first, last):
        row, sizes = found.row(), found.sample_ratio
        assert row.n_control + row.n_treatment < sum(sizes.counts.values()) == 4000
        assert sizes.then == {"a": 1960, "b": 40}
        assert "allocation_mismatch" in found.decision.reasons


# A look that blocked on the split


def day_one(until, hours=(9, 17)):
    """Users of one day: 2% treated in the morning, 18% in the afternoon, a tenth in all."""
    rows = [
        (f"{half}-{at:03}", "b" if at < (20 if half == 0 else 180) else "a", hour, 10.0 * half)
        for half, hour in enumerate(hours)
        for at in range(1000)
    ]
    users = pl.DataFrame(rows, schema=["id", "arm", "hour", "late"], orient="row")
    noise = np.random.default_rng(3).normal(10.0, 1.0, len(users))
    users = users.with_columns(
        at=pl.lit(datetime(2025, 3, 1)) + pl.duration(hours="hour"),
        y=pl.col("late") + noise,
        z=pl.lit(1.0) + noise,
    )
    return users.filter(pl.col("hour") <= until)


def as_frame(con, users):
    return users


def as_table(con, users):
    return con.create_table("one_day", users.to_arrow(), overwrite=True)


def as_log(con, users, last=date(2025, 3, 1)):
    paid = users.select("id", "y", "z", at=pl.col("at") + pl.duration(minutes=5))
    events = measure.Events(
        con.create_table("one_paid", paid.to_arrow(), overwrite=True), time="at"
    )
    measures = {
        name: measure.total(events, column, days=1) for name, column in (("y", "y"), ("z", "z"))
    }
    return incr.Exposures(
        con.create_table("one_log", users.select("id", "arm", "at").to_arrow(), overwrite=True),
        unit="id",
        arm="arm",
        exposed="at",
        start=date(2025, 3, 1),
        observed_through=last,
        measures=measures,
    )


ONE_DAY = {
    "design": incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent"),
    "sequential": incr.Sequential(method="asymptotic", expected_units=2000),
    "metrics": [
        incr.mean("y", role="primary", better="higher"),
        incr.mean("z", role="guardrail", better="higher", margin_lift=0.5),
    ],
}


def saved(look, tmp_path, change=None):
    look.save(tmp_path / "look.json")
    if change is not None:
        body = json.loads((tmp_path / "look.json").read_text())
        change(body["body"]["look"])
        (tmp_path / "look.json").write_text(json.dumps(body))
    return incr.load(tmp_path / "look.json")


@pytest.mark.parametrize("first", [as_frame, as_table, as_log])
def test_a_look_that_blocked_on_the_split_never_passes_again(con, tmp_path, first):
    """However it is continued: by the end of the day the two halves lie as planned."""
    names = {"control": "a"}
    names |= {} if first is as_log else {"arm": "arm", "unit": "id", "exposed": "at"}
    begun = incr.analyze(first(con, day_one(9)), **names, **ONE_DAY)
    assert "allocation_mismatch" in begun.decision.reasons
    # Without the first look nobody could know: the day fits.
    whole = first(con, day_one(17))
    assert incr.analyze(whole, **names, **ONE_DAY).decision.verdict == "pass"

    def still_blocks(data, previous=begun, **given):
        found = incr.analyze(data, previous=previous, **given)
        sizes = found.sample_ratio
        assert (sizes.finding, sizes.then) == ("mismatch", {"a": 980, "b": 20})
        assert "allocation_mismatch" in found.decision.reasons
        assert found.decision.verdict != "pass"
        assert "arms_off_plan" in [note.code for note in found.notes]
        return found

    again = still_blocks(whole)  # later on the same day
    still_blocks(whole, freeze="y")
    still_blocks(whole, freeze=["y", "z"])
    still_blocks(whole, saved(begun, tmp_path))
    still_blocks(whole, saved(still_blocks(whole, saved(again, tmp_path)), tmp_path))
    if first is as_log:
        # Read as of a later day, a table that stops on the first is not complete on it.
        with pytest.raises(IncrementError) as refusal:
            incr.analyze(as_log(con, day_one(17), date(2025, 3, 2)), previous=begun)
        assert refusal.value.code == "changed_look"
        more = pl.concat(
            day_one(17).with_columns(
                id=pl.lit(f"{day}-") + pl.col("id"), at=pl.col("at") + pl.duration(days=day)
            )
            for day in range(1, 8)
        )
        for last in (date(2025, 3, 2), date(2025, 3, 5), date(2025, 3, 8)):
            still_blocks(as_log(con, pl.concat([day_one(17), more]), last))
    else:
        for other in (as_frame, as_table):  # the same units from another source
            still_blocks(other(con, day_one(17)))
        # The column of entry turned into something that tells no days, in the same order.
        seconds = day_one(17).with_columns(pl.col("at").dt.epoch("s"))
        still_blocks(first(con, seconds))
        still_blocks(first(con, day_one(17).with_columns(at=pl.lit("d1"))))

    # A file is no way round either: what it says of the arms is sealed.
    whole = first(con, day_one(17))
    kept = begun.look["arms"]
    assert kept["units"] == {"a": 980, "b": 20}

    def refused(change):
        with pytest.raises(IncrementError) as refusal:
            incr.analyze(whole, previous=saved(begun, tmp_path, change))
        assert refusal.value.code in ("changed_look", "unreadable")

    refused(lambda look: look["arms"].update(evidence=-3.0))
    refused(lambda look: look["arms"].update(evidence=None))
    refused(lambda look: look["arms"].update(units={"a": 900, "b": 100}))
    refused(lambda look: look.pop("arms"))


def test_a_look_after_a_sound_one_is_as_if_it_were_the_first(con):
    """What is carried on is evidence, and there was none."""
    sound = day_one(17, hours=(9, 9))
    first = incr.analyze(sound, arm="arm", control="a", unit="id", exposed="at", **ONE_DAY)
    assert first.sample_ratio.finding == "consistent"
    more = sound.with_columns(
        id=pl.lit("later-") + pl.col("id"), at=pl.col("at") + pl.duration(days=1)
    )
    data = pl.concat([sound, more])
    then = incr.analyze(data, previous=first)
    alone = incr.analyze(data, arm="arm", control="a", unit="id", exposed="at", **ONE_DAY)
    assert then.sample_ratio.finding == alone.sample_ratio.finding == "consistent"
    assert then.sample_ratio.then is None and then.rows == alone.rows


@pytest.mark.parametrize("zone", ["America/New_York", "Etc/GMT+5", "Europe/Berlin"])
def test_a_log_fetched_into_pandas_is_read_as_it_was_stored(con, zone):
    """A session's own zone comes with its times."""
    users = day_one(17).with_columns(
        pl.col("at").dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
    )
    stored = con.create_table("zoned_log", users.to_arrow(), overwrite=True)
    fetched = stored.to_pandas()
    fetched["at"] = fetched["at"].dt.tz_convert(zone)
    given = {"arm": "arm", "control": "a", "unit": "id", "exposed": "at"} | ONE_DAY
    one, other = (incr.analyze(data, **given) for data in (users, fetched))
    assert one.rows == other.rows and one.sample_ratio == other.sample_ratio
    assert incr.analyze(stored, **given).sample_ratio == other.sample_ratio


def test_a_margin_diff_key_in_a_file_names_the_absolute_margin(tmp_path, con):
    text = FILES.replace("margin: 0.2", "margin_diff: 0.2", 1)
    with pytest.raises(IncrementError) as caught:
        incr.warehouse.load(written(tmp_path, text), con)
    assert caught.value.code == "invalid_definition"
    assert "margin_abs" in str(caught.value)


def test_a_margin_diff_key_where_no_margin_is_taken_does_not_suggest_one(tmp_path, con):
    text = FILES.replace(
        "metrics:\n", "metrics:\n  - {name: total, type: total, fact: paid, margin_diff: 0.1}\n", 1
    )
    with pytest.raises(IncrementError) as caught:
        incr.warehouse.load(written(tmp_path, text), con)
    assert "margin_diff" in str(caught.value)
    assert "margin_abs" not in str(caught.value)


def test_the_arms_inside_a_note_are_in_the_order_of_the_rows(con):
    """A warehouse gives its groups in any order."""
    units = pl.DataFrame(
        {
            "user": range(300),
            "arm": ["x", "t", "c"] * 100,
            "y": [float(i % 7) for i in range(300)],
            "past": [None if i % 4 == 0 else float(i % 5) for i in range(300)],
        }
    )
    table = con.create_table("units", units)
    metric = incr.mean("y", covariate="past", covariate_missing="zero")
    for _run in range(6):
        found = incr.analyze(table, arm="arm", control="c", unit="user", metrics=[metric])
        (note,) = [one for one in found.notes if one.code == "covariate_filled"]
        assert list(note.details["filled"]) == list(note.details["units"]) == ["c", "t", "x"]
