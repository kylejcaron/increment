"""What every estimator owes the plan, whichever file it is in: what a test means for a cell.

A new entry of `_units.UNITS` whose module makes cells needs an example here.
"""

import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import NamedTuple

import ibis
import numpy as np
import polars as pl
import pytest

import increment as incr
from increment import _units, compare
from increment.cells import Row, Test
from increment.reading import read, schema

from .warehouse_support import connect

SIDES = ("greater", "less")
RNG = np.random.default_rng(11)
TREATED = np.repeat([0, 1], 240)
Y = RNG.lognormal(2.0, 0.4, 480) * (1.0 + 0.09 * TREATED)
WIDTH = RNG.uniform(1.0, 3.0, 480)
TABLE = pl.DataFrame(
    {
        "arm": np.where(TREATED, "b", "a"),
        "shop": np.arange(480) // 6,
        "y": Y,
        "w": WIDTH,
        "before": Y * RNG.uniform(0.5, 1.5, 480),
        "few": np.arange(480) % 240 < np.where(TREATED, 40, 24),
        "plan": np.array(["free", "pro", "team"])[np.arange(480) % 3],
        "id": np.arange(480),
        "day": np.arange(480) % 48,
        "took": np.arange(480) % 10 < np.where(TREATED, 7, 1),
    }
)
MANY = pl.DataFrame(  # so many that no level below calls for the exact test
    {
        "arm": np.repeat(["a", "b"], 20_000),
        "often": np.tile(np.arange(20_000), 2) < np.repeat([10_000, 10_185], 20_000),
    }
)
# Six shops, two cycles of two periods: 2^12 schedules, all listed, so the two tests agree.
SHOPS = [
    (f"{shop:02d}", cycle, period, "ab"[(shop + cycle + period) % 2])
    for shop in range(6)
    for cycle in (0, 1)
    for period in (0, 1)
]
ORDERS = pl.DataFrame(SHOPS, schema=["unit", "cycle", "period", "arm"], orient="row").with_columns(
    step=0, y=pl.Series(Y[:24]) + 5.0 * pl.col("arm").eq("b")
)
SCHEDULE = incr.switchback.Schedule(
    incr.switchback.Paired(probability=0.5, shared=False, washout=0, observe=1), control="a"
)

# A row per user and ranker: what a user clicks whoever ranks, and a little more from "b".
CREDIT = pl.DataFrame(
    {
        "arm": np.repeat(["a", "b"], 240),
        "id": np.tile(np.arange(240), 2),
        "clicks": np.tile(np.random.default_rng(12).poisson(1.0, 240), 2)
        + np.random.default_rng(13).poisson(np.repeat([1.0, 1.25], 240)),
    }
)

MOVED = incr.Encouragement(uptake="took", exclusion="it says nothing else")
# Fitted on the table's own rows, with an outcome made of their columns.
INDEX = incr.surrogate.fit(
    TABLE.with_columns(later=pl.col("y") + 2 * pl.col("w") + pl.Series(RNG.normal(0.0, 1.0, 480))),
    outcome="later",
    short_term=["y", "w"],
)


class Example(NamedTuple):
    """One metric that a unit serves, on data where its p-value is neither tiny nor large."""

    metric: object
    data: pl.DataFrame = TABLE
    sides: tuple[str, ...] = SIDES  # the one-sided tests it answers
    given: dict = {}  # what else the call declares
    at: int = 0  # which of the metric's cells, when there is more than one for an arm
    scale: str = "lift"  # the one whose ends its tests set
    no_error: dict = {}  # scale -> why its effect comes without a standard error


SET = {"lift": "its ends are those of a set of ratios, which no single error gives"}
COUNTS = {"lift": "its ends come from the counts themselves"}
NO_RATIO = {"lift": "the design gives no lift of this effect"}
NO_DIFF = {"diff": "a quantile is compared by its lift alone"}


def _chosen(method: str, **given: object) -> dict:
    """A call on units that chose their arm."""
    adjust = () if method == "unadjusted" else ("w", "plan")
    design = incr.Observational(adjust=adjust, method=method, **given)
    return {"design": design, "unit": "id"}


# By the word of `_units.UNITS` that serves them; the plain comparison is not one of those.
EXAMPLES = {
    "observational": {
        **{
            method: Example(incr.mean("y"), given=_chosen(method), no_error=SET)
            for method in ("iptw", "aipw", "dml")
        },
        "unadjusted": Example(incr.mean("y"), given=_chosen("unadjusted")),
        "clusters": Example(incr.mean("y"), given=_chosen("aipw", cluster="shop"), no_error=SET),
        "unadjusted, shared clusters": Example(
            incr.mean("y"), given=_chosen("unadjusted", cluster="day"), no_error=SET
        ),
    },
    "plain": {
        "mean": Example(incr.mean("y")),
        "ratio": Example(incr.ratio("y", "w", name="r")),
        "many conversions": Example(incr.conversion("often"), MANY),
        "few conversions": Example(incr.conversion("few"), no_error=COUNTS),
        "clusters": Example(
            incr.mean("y"), given={"design": incr.Randomized(cluster="shop")}, no_error=SET
        ),
    },
    "covariate": {
        "one number": Example(incr.mean("y", covariate="before")),
        "one number, a ratio": Example(incr.ratio("y", "w", covariate="before", name="r")),
        "several": Example(incr.mean("y", covariate=["before", "plan"])),
        "a category, a ratio": Example(incr.ratio("y", "w", covariate="plan", name="r")),
    },
    "long_term": {"an index": Example(incr.long_term(INDEX))},
    "switchback": {
        "paired orders": Example(
            incr.mean("y"),
            ORDERS,
            given={"design": SCHEDULE, "arm": None, "control": None},
            no_error=SET,
        ),
    },
    "encouragement": {
        "of assignment": Example(incr.mean("y"), given={"design": MOVED}),
        "on takers": Example(incr.mean("y"), given={"design": MOVED}, at=1, scale="diff"),
        "on takers, a covariate": Example(
            incr.mean("y", covariate="before"),
            given={"design": MOVED},
            at=1,
            scale="diff",
            no_error=NO_RATIO,
        ),
        "on takers, clusters": Example(
            incr.mean("y"),
            given={"design": replace(MOVED, cluster="shop")},
            at=1,
            scale="diff",
            no_error=NO_RATIO,
        ),
    },
    "interleaved": {
        "a count": Example(
            incr.mean("clicks"),
            CREDIT,
            given={"design": incr.Interleaved(), "unit": "id"},
            no_error=SET,
        ),
    },
    "quantile": {
        "median": Example(incr.quantile("y", 0.5, name="median"), sides=(), no_error=NO_DIFF)
    },
}
CASES = [(word, name) for word, examples in EXAMPLES.items() for name in examples]


def test_every_unit_that_makes_cells_has_an_example():
    """All but a statistic of your own, whose answer is the same under every test."""
    made = {word for word in _units.UNITS if _units.find(word, "cells")}
    assert made <= {*EXAMPLES, "custom"}


@pytest.fixture(scope="module", params=CASES, ids=" ".join)
def made(request):
    """An example, and the cell its estimator makes of it."""
    word, name = request.param
    example = EXAMPLES[word][name]
    given = {"arm": "arm", "control": "a"} | example.given
    spec = incr.Spec(metrics=[example.metric], **given)
    metric = spec.metrics[0]
    needs = _units.find(word, "needs")
    asks = {metric.name: needs(metric, spec, schema(example.data))} if needs else {}
    reading = (_units.find(word, "read") or read)(example.data, spec, asks)
    if word == "plain":
        return example, compare.cells(reading, metric)[example.at]
    return example, _units.require(word, "cells")(reading, metric, spec)[example.at]


@pytest.fixture
def made_of(made):
    return made[0]


@pytest.fixture
def cell(made):
    return made[1]


@pytest.fixture
def ends(made_of):
    """The ends of a row on the scale that shows its test."""

    def of(row: Row) -> tuple[float | None, float | None]:
        shown = getattr(row, made_of.scale)
        return shown.lower, shown.upper

    return of


def test_a_test_has_one_answer(cell, made_of):
    """A cell keeps what it searched for; that may not show in a later cut."""
    tests = [
        Test(level, side, use=use)
        for level in (0.1, 0.02)
        for side in ("two-sided", *made_of.sides)
        for use in ("alone", "member", "selected")
    ]
    first = [cell.cut(test) for test in tests]
    assert [cell.cut(test) for test in reversed(tests)] == first[::-1]


def test_a_level_is_the_chance_of_a_false_alarm(cell, made_of, ends):
    """The p-value is one number, the level at which the verdict turns, and so are the ends."""
    for side in ("two-sided", *made_of.sides):
        p = cell.cut(Test(0.05, side)).p_value
        if side != "less":
            assert 1e-4 < p < 0.2, "an example must be able to turn"
            looser, stricter = cell.cut(Test(1.2 * p, side)), cell.cut(Test(p / 1.2, side))
            assert (looser.rejected, stricter.rejected) == (True, False)
            assert ends(stricter)[0] < 0.0 < ends(looser)[0]
    wide, narrow = cell.cut(Test(0.01)), cell.cut(Test(0.1))
    nested = [ends(wide)[0], *ends(narrow), ends(wide)[1]]
    assert nested == sorted(set(nested))
    clustered = wide.clusters is not None
    for use in ("alone", "selected"):
        for side in ("two-sided", *made_of.sides):
            test = Test(0.04, side, use=use)
            row = cell.cut(test)
            shown = [effect for effect in (row.lift, row.diff) if effect]
            both = 1.0 - test.spent(clustered=clustered, tested=row.scale == "diff")
            for effect in shown:  # a single end is a bound of its own
                single = None in (effect.lower, effect.upper)
                assert effect.confidence == (1.0 - test.tail if single else both)


@pytest.mark.parametrize("word", ["observational", "custom"])
def test_what_no_unit_does_yet_is_refused_as_the_user_wrote_it(word):
    with pytest.raises(incr.Unsupported) as raised:
        _units.require(word, "solve")
    assert "incr." in raised.value.route


def test_a_one_sided_end_is_a_bound_at_the_whole_level(cell, made_of):
    """On the difference as well: a lift's ends are the difference's, mapped through control."""
    whole = cell.cut(Test(0.08))
    for scale in ("diff", made_of.scale):
        if getattr(whole, scale) is None:  # a quantile shows its lift alone
            continue
        lower, upper = getattr(whole, scale).lower, getattr(whole, scale).upper
        if "greater" in made_of.sides:
            one = getattr(cell.cut(Test(0.04, "greater")), scale).lower
            assert one == pytest.approx(lower, rel=1e-9)
        if "less" in made_of.sides:
            one = getattr(cell.cut(Test(0.04, "less")), scale).upper
            assert one == pytest.approx(upper, rel=1e-9)


def test_a_selected_row_opens_the_end_it_was_not_tested_at(cell, made_of, ends):
    test = Test(0.03, use="selected")
    assert ends(cell.cut(test)) == ends(cell.cut(replace(test, use="alone")))
    for side in made_of.sides:
        alone, row = (ends(cell.cut(Test(0.03, side, use=use))) for use in ("alone", "selected"))
        kept, opened = (0, 1) if side == "greater" else (1, 0)
        assert row[kept] == alone[kept] != None  # noqa: E711
        assert row[opened] is None


def test_an_effect_has_its_standard_error_or_a_stated_reason(cell, made_of):
    """What `log_lift_se` and `diff_se` of a result are filled from."""
    row = cell.cut(Test(0.05))
    lacks = {name for name in ("lift", "diff") if not getattr(getattr(row, name), "se", None)}
    assert lacks == made_of.no_error.keys()


def test_a_look_has_no_standard_error():
    """Its ends come from a boundary that holds at every look, for the lift alone."""
    halves = incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent")
    given = {"arm": "arm", "control": "a", "unit": "id", "exposed": "id", "design": halves}
    plan = incr.Sequential(method="asymptotic", expected_units=600)
    row = incr.analyze(TABLE, metrics=[incr.mean("y")], sequential=plan, **given).rows[0]
    assert row.lift_lower < row.lift < row.lift_upper
    assert (row.log_lift_se, row.diff, row.diff_se, row.se) == (None,) * 4


# A switchback in a warehouse: its first step of each period is washed out, its second is read.
ONE_READ = {"shared": False, "washout": 1, "observe": 1}
# Clocks change in New York on March 8, which a warehouse on that clock must not count.
START = datetime(2026, 3, 7, tzinfo=UTC)
CLOCK = {"first_step": START, "step_length": timedelta(hours=3)}
ROW = pl.int_range(pl.len())


def _put(value, kind, row=1):
    """A conversion with one value changed: row 0 is washed out, row 1 is read."""
    held = pl.col("w").cast(kind)
    return lambda table: table.with_columns(w=pl.when(ROW == row).then(value).otherwise(held))


# What each table is refused with by numbered steps and by timed events; None where it is read.
TABLES = {
    "as it was": (incr.conversion("w"), lambda table: table, None, None),
    "a step twice": (incr.mean("y"), lambda t: pl.concat([t, t[1:2]]), "unmatched_rows", None),
    "a 5": (incr.conversion("w"), _put(5, pl.Int64), "not_binary", None),
    "a -3": (incr.conversion("w"), _put(-3, pl.Int64), "not_binary", None),
    "a 5 washed out": (incr.conversion("w"), _put(5, pl.Int64, row=0), None, None),
    "an infinity": (incr.conversion("w"), _put(-np.inf, pl.Float64), *["missing_values"] * 2),
    "a NaN": (incr.conversion("w"), _put(np.nan, pl.Float64), None, None),
    "decimals": (
        incr.conversion("w"),
        lambda table: table.with_columns(pl.col("w").cast(pl.Decimal(10, 0))),
        "not_numeric",
        None,
    ),
    "flags in a ratio": (
        incr.ratio("y", "w"),
        lambda table: table.with_columns(pl.col("w") > 0),
        *["not_numeric"] * 2,
    ),
}


@pytest.fixture(scope="module")
def con():
    return connect()


def _drawn(*, timed):
    """A schedule and a row for each of its steps, or two events in each."""
    law = incr.switchback.Paired(**ONE_READ, **CLOCK if timed else {})
    drawn = {"units": [*range(4)], "cycles": 6, "seed": 3, "control": "c"}
    schedule = incr.switchback.draw(law, **drawn, **{"time": "at"} if timed else {})
    table = schedule.to_frame("polars").join(pl.DataFrame({"step": [0, 1]}), how="cross")
    table = table.with_columns(y=(ROW * 7 % 11).cast(pl.Float64), w=ROW * 5 % 7 % 2)
    if timed:
        hours = ((pl.col("cycle") * 2 + pl.col("period")) * 2 + pl.col("step")) * 3
        early, late = (START + pl.duration(hours=hours, minutes=m) for m in (10, 170))
        table = pl.concat([table.with_columns(at=early), table.with_columns(at=late)])
        table = table.drop("cycle", "period", "step")
    return schedule, table


def test_a_log_of_orders_is_told_how_many_steps_to_add_up_and_both_ways(con):
    schedule, table = _drawn(timed=False)
    orders = pl.concat([table, table[1:2], table[1:2], table[5:6]])
    for data in (orders, con.create_table("orders", orders, overwrite=True)):
        with pytest.raises(incr.InvalidData) as refused:
            incr.analyze(data, design=schedule, metrics=[incr.mean("y")])
        assert (refused.value.value, refused.value.details) == (len(orders), {"repeated": 2})
        grouped, timed = refused.value.route.splitlines()
        assert "unit, cycle, period, step, arm" in grouped and "time=" in timed


@pytest.mark.parametrize("timed", [False, True], ids=["steps", "events"])
@pytest.mark.parametrize("name", TABLES)
def test_a_switchback_is_read_or_refused_in_a_warehouse_as_in_a_dataframe(name, timed, con):
    metric, change, *codes = TABLES[name]
    schedule, table = _drawn(timed=timed)
    table = change(table)
    answers = []
    for data in (table, con.create_table("steps", table, overwrite=True)):
        try:
            row = incr.analyze(data, design=schedule, metrics=[metric]).rows[0]
            answers.append((None, row.control, row.effect, row.effect_lower, row.reason))
        except incr.InvalidData as error:
            answers.append((error.code, error.field, error.value, error.route))
    assert answers[0] == answers[1]
    assert answers[0][0] == codes[timed]


# The functions a switchback's statement may call: those of all four, then each one's own.
EVERYWHERE = {"COUNT", "MIN", "MAX", "SUM", "FLOOR", "ABS", "CAST"}
CALLS = {
    "duckdb": "BOOL_OR ISNAN ISINF DATE_DIFF MAKE_TIMESTAMP TIMEZONE MAKE_TIMESTAMPTZ",
    "postgres": "BOOL_OR EXTRACT TIMEZONE TIMESTAMPTZ",
    "bigquery": "LOGICAL_OR IF IS_NAN IS_INF MOD TIMESTAMP TIMESTAMP_DIFF",
    "snowflake": "BOOLOR_AGG IFF DATEDIFF CONVERT_TIMEZONE TO_TIMESTAMP_NTZ TIMESTAMP_FROM_PARTS TIMESTAMP_TZ_FROM_PARTS",
}


@pytest.mark.parametrize("timed", [False, True], ids=["steps", "events"])
@pytest.mark.parametrize("dialect", CALLS)
def test_a_switchbacks_statement_calls_what_each_warehouse_has(dialect, timed, con, monkeypatch):
    """PostgreSQL has no `FIRST`, turns no flag into a BIGINT, and reads a bare instant as a
    timestamp on the session's clock."""
    schedule, table = _drawn(timed=timed)
    table = table.with_columns(flag=pl.col("w") > 0, share=pl.col("w").cast(pl.Float64))
    stored, sent = con.create_table("four", table, overwrite=True), []

    def send(statement, **_):
        sent.append(statement.unbind())
        raise InterruptedError

    monkeypatch.setattr(type(con), "name", dialect)
    monkeypatch.setattr(ibis.Table, "to_pyarrow", send)
    asked = [incr.mean("y"), incr.mean("flag"), *map(incr.conversion, ("w", "flag", "share"))]
    for metric in asked:
        with pytest.raises(InterruptedError):
            incr.analyze(stored, design=schedule, metrics=[metric])
        sql = ibis.to_sql(sent[-1], dialect=dialect)
        assert {*re.findall(r"\b([A-Z_]+)\(", sql)} <= EVERYWHERE | {*CALLS[dialect].split()}
        assert dialect != "postgres" or not re.search(r'CAST\("t0"\."\w+" AS', sql)
