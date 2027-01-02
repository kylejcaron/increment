"""Every kind of summary the package makes loads again and answers as before, also from a file that
the version before wrote. A kind that is new since then has no such file.
"""

import gzip
import json
import math
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from pathlib import Path

import ibis
import numpy as np
import polars as pl
import pytest

import increment as incr
from increment.summary import Summary

from .warehouse_support import connect

pytestmark = pytest.mark.integration
BEFORE = Path(__file__).with_name("saved_summaries.json.gz")  # by kind, written by 41d416999
START = date(2025, 1, 1)
N = 60
ARMS = {"arm": "arm", "control": "a"}


def units() -> pl.DataFrame:
    rng, at = np.random.default_rng(0), np.arange(N)
    treated = at % 2 == 1
    table = pl.DataFrame(
        {
            "id": at,
            "arm": np.where(treated, "b", "a"),
            "shop": at // 6 * 2 + treated,
            "land": np.array(["eu", "uk", "us"])[at // 2 % 3],
            "y": rng.normal(5.0, 1.0, N).round(3),
            "w": rng.integers(1, 5, N).astype(float),
            "x": rng.normal(size=N).round(3),
            "hit": (rng.random(N) < 0.3).astype(int),
            "took": (treated & (rng.random(N) < 0.6)).astype(int),
            "since": [START + timedelta(int(day)) for day in at // 2 % 6],
        }
    )
    return table.with_columns(
        pl.when(pl.col("id") % 11 > 0).then(name).alias(f"{name}_gaps")
        for name in ("y", "x", "hit")
    )


UNITS = units()
DAYS = (
    UNITS.join(pl.DataFrame({"at": range(7)}), how="cross")
    .with_columns(day=pl.lit(START) + pl.duration(days="at"))
    .filter(pl.col("day") >= pl.col("since"))
)
STATED = {
    "metric": ["y", "y", "hit", "hit"],
    "arm": ["a", "b"] * 2,
    "n": [30, 30, 30, 30],
    "mean": [5.0, 6.0, None, None],
    "sd": [1.0, 1.0, None, None],
    "successes": [None, None, 3, 9],
}
TIMED = {"unit": "id", "date": "day", "exposed": "since"}
SHOPS = incr.Randomized(cluster="shop")
UPTAKE = incr.Encouragement(uptake="took", exclusion="nothing else changes")
UPTAKE_DAYS = incr.Encouragement(uptake="took", exclusion="nothing else changes", uptake_days=3)
Y, HIT, RATIO = incr.mean("y"), incr.conversion("hit"), incr.ratio("y", "w")
ADJUSTED = incr.mean("y", covariate="x", name="adjusted")
LIMITED = incr.mean("y", cap=6.0, floor=3.0, name="limited")


class Sources:
    """The units in memory and by day, and in a warehouse as a table and as a log with its events."""

    def __init__(self) -> None:
        self.con = connect()
        self.table = self.con.create_table("units", UNITS.to_arrow())
        moment = pl.col("since").cast(pl.Datetime)
        self.log = self.con.create_table(
            "log", UNITS.select("id", "arm", "shop", "land", "took", since=moment).to_arrow()
        )
        rng, parts = np.random.default_rng(1), []
        for hours in (5, 30, -5):
            events = UNITS.select("id", at=moment + pl.duration(hours=hours))
            parts.append(events.with_columns(v=pl.Series(rng.gamma(2.0, 2.0, N).round(3))))
        self.events = self.con.create_table("events", pl.concat(parts).to_arrow())

    def exposures(self, **given: object) -> incr.Exposures:
        measure, events = incr.measure, incr.measure.Events(self.events, time="at")
        said = {
            "unit": "id",
            "arm": "arm",
            "exposed": "since",
            "start": "2025-01-01",
            "observed_through": "2025-01-08",
            "measures": {
                "short": measure.total(events, "v", days=2),
                "long": measure.total(events, "v", days=5),
                "ever": measure.count(events),
                "past": measure.total(events, "v", pre_days=2),
                "bought": measure.occurred(events, days=2, where=ibis._.v > 4.0),
                "typical": measure.average(events, "v", days=2),
            },
        }
        return incr.Exposures(self.log, **(said | given))


def of_units(*metrics: object, data: pl.DataFrame = UNITS, **given: object) -> Callable:
    return lambda _: incr.summarize(data, metrics=metrics, **ARMS, **given)


def of_table(*metrics: object, **given: object) -> Callable:
    return lambda held: incr.summarize(held.table, metrics=metrics, **ARMS, **given)


def of_log(*metrics: object, said: Mapping = {}, **given: object) -> Callable:
    return lambda held: incr.summarize(
        held.exposures(**said), metrics=metrics, control="a", **given
    )


def stated(rows: int, **given: object) -> Callable:
    table = pl.DataFrame(STATED)[:rows]
    metrics = [Y, HIT][: 1 + (rows > 2)]
    return lambda _: Summary.from_stats(table, metrics=metrics, **given)


LONG, BOUGHT = incr.mean("long"), incr.conversion("bought")
GAPS = [
    incr.mean("y_gaps", missing="skip"),
    incr.mean("y_gaps", missing="zero", name="zero"),
    incr.conversion("hit_gaps", missing="skip"),
    incr.conversion("hit_gaps", missing="zero", name="none"),
]
FILLED = [
    incr.mean("y", covariate="x_gaps", covariate_missing=way, name=way) for way in ("mean", "zero")
]
LATE = {"observed_through": "2025-01-02"}
KINDS = {
    "units": of_units(Y, HIT, RATIO, incr.mean("y", role="primary", better="higher", name="goal")),
    "clusters": of_units(Y, HIT, RATIO, design=SHOPS),
    "covariates": of_units(
        ADJUSTED, incr.ratio("y", "w", covariate="x"), incr.conversion("hit", covariate="x")
    ),
    "filled covariates": of_units(*FILLED),
    "limits": of_units(LIMITED, incr.mean("y", cap=6.0)),
    "limits over clusters": of_units(LIMITED, design=SHOPS),
    "gaps": of_units(*GAPS),
    "segments": of_units(Y, HIT, by=["land"]),
    "uptake": of_units(Y, HIT, ADJUSTED, design=UPTAKE),
    "uptake and a ratio": of_units(Y, RATIO, design=incr.Encouragement(uptake="took")),
    "uptake over clusters": of_units(Y, design=incr.Encouragement(uptake="took", cluster="shop")),
    "one arm": of_units(Y, HIT, data=UNITS.filter(pl.col("arm") == "a")),
    "an arm without a value": of_units(
        *GAPS[::2],
        data=UNITS.with_columns(
            pl.when(pl.col("arm") == "a").then(name).alias(name) for name in ("y_gaps", "hit_gaps")
        ),
    ),
    "days": of_units(Y, HIT, data=DAYS, unit="id", date="day"),
    "days after exposure": of_units(Y, data=DAYS, **TIMED),
    "windows": of_units(
        *(
            make(days=3)
            for make in (
                lambda **k: incr.mean("y", **k),
                lambda **k: incr.conversion("hit", **k),
                lambda **k: incr.ratio("y", "w", **k),
            )
        ),
        data=DAYS,
        **TIMED,
    ),
    "retention": of_units(incr.retention("hit", (1, 3)), data=DAYS, **TIMED),
    "uptake within days": of_units(
        Y, incr.mean("y", days=3, name="window"), data=DAYS, design=UPTAKE_DAYS, **TIMED
    ),
    "merged": lambda held: (
        of_units(Y, HIT, data=UNITS[:30])(held) + of_units(Y, HIT, data=UNITS[30:])(held)
    ),
    "statistics": stated(4),
    "statistics of the enrolled": stated(4, enrolled={"a": 40, "b": 40}),
    "statistics without an arm": stated(3, enrolled={"a": 40, "b": 40}),
    "a table": of_table(Y, HIT, RATIO, ADJUSTED, LIMITED, GAPS[0], unit="id", exposed="since"),
    "a table by segment": of_table(Y, HIT, by="land"),
    "a table of clusters": of_table(Y, HIT, LIMITED, design=SHOPS),
    "a table with uptake": of_table(Y, HIT, design=UPTAKE),
    "a table with filled covariates": of_table(*FILLED),
    "a log": of_log(
        LONG,
        BOUGHT,
        incr.mean("typical"),
        incr.ratio("long", "ever"),
        incr.mean("short", covariate="past"),
        incr.mean("short", cap=4.0, name="limited"),
    ),
    "a log by day": of_log(incr.mean("short"), BOUGHT, trend="cumulative", by="land"),
    "a log of completed windows": of_log(LONG, BOUGHT, trend="completed"),
    "a log of single days": of_log(incr.mean("ever"), trend="daily"),
    "a log of clusters": of_log(LONG, BOUGHT, design=SHOPS),
    "a log with uptake": of_log(LONG, BOUGHT, design=UPTAKE),
    "a log with open windows": of_log(LONG, incr.mean("short"), said=LATE),
    "a log with a trigger": lambda held: of_log(
        LONG,
        BOUGHT,
        said={"trigger": incr.measure.occurred(incr.measure.Events(held.events, time="at"))},
    )(held),
}


@pytest.fixture(scope="module")
def store():
    return Sources()


@pytest.fixture(scope="module")
def before() -> dict[str, object]:
    return json.loads(gzip.decompress(BEFORE.read_bytes()))


def answers(summary: Summary) -> tuple[list, list]:
    """What the rows of an analysis say, with their differences; or why there are none."""
    try:
        rows = incr.analyze(summary, control="a").rows
    except incr.IncrementError as refused:
        assert refused.code != "unreadable"
        return [refused.code, refused.field], []
    said = [(row.metric, row.arm, row.estimand, row.finding, row.reason) for row in rows]
    return said, [math.nan if row.diff is None else row.diff for row in rows]


@pytest.mark.parametrize("kind", KINDS)
def test_a_summary_of_any_kind_loads_and_answers_the_same(kind, store, before, tmp_path):
    made = KINDS[kind](store)
    made.save(tmp_path / "now")
    now = incr.load(tmp_path / "now")
    assert now == made and str(answers(now)) == str(answers(made))
    if kind in before:
        (tmp_path / "before").write_text(json.dumps(before[kind]))
        said, differences = answers(incr.load(tmp_path / "before"))
        assert said == answers(made)[0]
        assert differences == pytest.approx(answers(made)[1], rel=1e-9, nan_ok=True)


def test_a_summary_of_whole_clusters_is_read_as_one_without_design(tmp_path):
    """Two segments that share their stores are not independent, and a prior needs a known error."""
    rows = [{"store": s, "arm": "ct"[s % 2], "half": "xz"[u % 2], "y": float(s % 7 + u)}
            for s in range(40) for u in range(6)]  # fmt: skip
    asked = {"arm": "arm", "control": "c", "design": incr.Randomized(cluster="store")}
    metric = incr.mean("y", better="higher")
    summary = incr.summarize(pl.DataFrame(rows), metrics=[metric], by="half", **asked)
    found = incr.analyze(summary, metrics=[metric], by="half")
    assert found.spec.design.cluster == "store"
    incr.Spec(metrics=[metric]).save(tmp_path / "plan")
    planned = incr.analyze(summary, incr.load(tmp_path / "plan"))
    assert planned.provenance["plan_saved"]
    with pytest.raises(incr.Unsupported, match="share no cluster"):
        incr.heterogeneity.test(found)
    believed = incr.mean("y", better="higher", prior=incr.bayes.Normal(0, 0.05))
    with pytest.raises(incr.Unsupported) as raised:
        incr.analyze(summary, metrics=[believed])
    assert raised.value.field == "prior"
    enc_rows = [row | {"took": int((row["store"] + int(row["half"] == "x")) % 2)} for row in rows]
    enc = incr.Encouragement(uptake="took", cluster="store")
    enc_sum = incr.summarize(
        pl.DataFrame(enc_rows), arm="arm", control="c", metrics=[metric], by="half", design=enc
    )
    enc_res = incr.analyze(
        enc_sum, metrics=[metric], by="half", design=incr.Encouragement(uptake="took")
    )
    assert enc_res.spec.design.cluster == "store"
    with pytest.raises(incr.Unsupported) as raised:
        incr.analyze(enc_sum, metrics=[believed], design=incr.Encouragement(uptake="took"))
    assert raised.value.field == "prior"
