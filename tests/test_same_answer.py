"""The same bad table as a dataframe, as a table in a warehouse and as a log with its events gives the
same refusal, or the same numbers.

A fault is a change to a sound table. A log has two rules of its own, which a fault names as the
table to compare with: a user may be seen twice, and a row without a user is nobody's.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, timedelta
from functools import cache
from itertools import product
from typing import NamedTuple

import ibis
import numpy as np
import polars as pl
import pytest

import increment as incr

from .test_interleaving_credit import CLICKS, ORDERS, SHOWN
from .warehouse_support import connect

N = 160
DAY = date(2025, 1, 1)


def _sound() -> pl.DataFrame:
    rng, at = np.random.default_rng(3), np.arange(N)
    treated = at % 2 == 1
    past = np.round(rng.gamma(4.0, 2.0, N), 2)
    return pl.DataFrame(
        {
            "user": at,
            "arm": np.where(treated, "t", "c"),
            "store": at // 8 * 2 + treated,
            "since": [datetime(2025, 1, 1, 9) + timedelta(minutes=int(k)) for k in at],
            "past": past,
            "took": (rng.random(N) < 0.1 + 0.6 * treated).astype(int),
            "y": np.round(past + rng.gamma(4.0, 1.0, N) + treated, 2),
            "w": np.round(rng.uniform(1.0, 3.0, N), 2),
            "hit": (rng.random(N) < 0.3 + 0.2 * treated).astype(int),
        }
    )


SOUND = _sound()
MEASURED = ("y", "w", "hit")


class Fault(NamedTuple):
    """A bad table, and where its log is read otherwise the table whose answer that is."""

    table: pl.DataFrame
    as_log: pl.DataFrame | None = None
    log_code: str | None = None  # what a log says of it instead, as a user may be seen twice there
    skip: bool = False  # whether the metric of a dataframe says missing="skip", as a log's does


def _with(column: str, value: object, rows: object = range(40, 43)) -> pl.DataFrame:
    """The sound table with another value in some rows of a column."""
    here = pl.col("user").is_in([*rows])
    kind = pl.String if isinstance(value, str) else None
    old = pl.col(column) if kind is None else pl.col(column).cast(kind)
    return SOUND.with_columns(pl.when(here).then(pl.lit(value)).otherwise(old).alias(column))


FAULTS = {
    "none": Fault(SOUND),
    "rows twice": Fault(pl.concat([SOUND, SOUND[:5]]), as_log=SOUND),
    "two arms": Fault(
        pl.concat([SOUND, SOUND[:2].with_columns(arm=pl.lit("t"))]), log_code="varying_unit"
    ),
    "no arm": Fault(_with("arm", None)),
    "no unit": Fault(_with("user", None), as_log=SOUND.filter(~pl.col("user").is_in([40, 41, 42]))),
    "no store": Fault(_with("store", None)),
    "no value": Fault(SOUND.with_columns(_with(one, None)[one] for one in MEASURED)),
    "NaN for a value": Fault(SOUND.with_columns(_with(one, math.nan)[one] for one in ("y", "w"))),
    "no value at all": Fault(
        SOUND.with_columns(pl.lit(None, pl.Float64).alias(one) for one in MEASURED), skip=True
    ),
    "an infinite value": Fault(_with("y", math.inf)),
    "words for a value": Fault(SOUND.with_columns(_with(one, "many")[one] for one in MEASURED)),
    "two for a conversion": Fault(_with("hit", 2)),
    "no covariate": Fault(_with("past", None)),
    "NaN for a covariate": Fault(_with("past", math.nan)),
    "words for a covariate": Fault(_with("past", "much")),
    "no uptake": Fault(_with("took", None)),
    "two for uptake": Fault(_with("took", 2)),
    "words for uptake": Fault(_with("took", "yes")),
    "no rows": Fault(SOUND[:0]),
    # Not faults, but tables that a rule for a common one can get wrong.
    "two units": Fault(SOUND[:2]),
    "two units in each arm": Fault(SOUND[:4]),
    "one arm": Fault(SOUND.filter(arm="c")),
    "every value the same": Fault(SOUND.with_columns(y=pl.lit(3.0), w=pl.lit(1.0), hit=pl.lit(1))),
    "nobody took it up": Fault(SOUND.with_columns(took=pl.lit(0))),
    "one covariate for all": Fault(SOUND.with_columns(past=pl.lit(3.0))),
    "truth values": Fault(
        SOUND.with_columns(pl.col("hit", "took").cast(pl.Boolean), y=pl.col("y") > 14.0)
    ),
    "decimals": Fault(SOUND.with_columns(pl.col("y", "w", "past").cast(pl.Decimal(12, 2)))),
    "values without a type": Fault(
        SOUND.with_columns(pl.lit(None).alias(one) for one in MEASURED), skip=True
    ),
    "a covariate without a type": Fault(SOUND.with_columns(past=pl.lit(None))),
}


def _gap(treatment: np.ndarray, control: np.ndarray) -> dict:
    return {"estimate": treatment.mean() - control.mean()}


HALVES = {"allocation": {"c": 1, "t": 1}, "scheme": "independent"}
DESIGNS = {
    "randomized": {},
    "clusters": {"design": incr.Randomized(cluster="store")},
    "encouragement": {"design": incr.Encouragement(uptake="took", exclusion="nothing else")},
    "matched": {"design": incr.Observational(method="unadjusted")},
    "observational": {"design": incr.Observational(method="aipw", adjust=["past"])},
    "looks": {
        "design": incr.Randomized(**HALVES),
        "sequential": incr.Sequential(method="asymptotic", expected_units=200),
    },
    "exact looks": {
        "design": incr.Randomized(**HALVES),
        "sequential": incr.Sequential(method="exact"),
    },
}
METRICS = {
    "mean": lambda **given: incr.mean("y", **given),
    "adjusted": lambda **given: incr.mean("y", covariate="past", **given),
    "covariates": lambda **given: incr.mean("y", covariate=["past", "store"], **given),
    "ratio": lambda **given: incr.ratio("y", "w", **given),
    "conversion": lambda **given: incr.conversion("hit", **given),
    "quantile": lambda **given: incr.quantile("y", 0.5, **given),
    "custom": lambda **given: incr.custom("y", _gap, name="gap", **given),
}
CALL = {"arm": "arm", "control": "c", "unit": "user", "exposed": "since"}


@pytest.fixture(scope="module")
def con():
    con = connect()
    yield con
    con.disconnect()


def _stored(con: object, name: str, table: pl.DataFrame) -> object:
    """The table in the warehouse; a column without a type is one of its query, as no table has it."""
    untyped = [one.name for one in table if one.dtype == pl.Null]
    con.create_table(name, table.drop(untyped).to_arrow(), overwrite=True)
    return con.table(name).mutate(**{one: ibis.null() for one in untyped})


def _log(con: object, name: str, table: pl.DataFrame) -> incr.Exposures:
    """The table as a log of who entered when, and an event of each user an hour later."""
    later = pl.col("since") + timedelta(hours=1)
    events = table.unique(maintain_order=True).select("user", *MEASURED, at=later)
    # The table goes on after the last day that counts, so every day of it is over.
    after = pl.DataFrame({"user": [-1], "at": [datetime(2025, 1, 9)]})
    events = pl.concat([events, after], how="diagonal")
    if FAULTS[name].skip:  # nobody has a value where the events have not been loaded
        events = events[:0]
    source = incr.measure.Events(_stored(con, "events", events), time="at")
    return incr.Exposures(
        _stored(con, "log", table.drop(MEASURED)),
        unit="user",
        arm="arm",
        exposed="since",
        start=DAY,
        end=DAY,
        observed_through=DAY + timedelta(days=3),
        measures={one: incr.measure.total(source, one, days=2) for one in MEASURED},
    )


def answered(data: Callable[[], object], call: dict) -> str | dict:
    """The refusal's code, or the numbers of every row."""
    try:
        rows = incr.analyze(data(), **call).rows
    except incr.IncrementError as refused:
        return refused.code
    names = ("n_control", "n_treatment", "control", "effect", "effect_lower", "p_value", "reason")
    return {(row.arm, row.estimand): [getattr(row, name) for name in names] for row in rows}


def same(one: str | dict, other: str | dict) -> bool:
    if isinstance(one, str) or isinstance(other, str):
        return one == other
    return one.keys() == other.keys() and all(
        a == pytest.approx(b, rel=1e-6, abs=1e-9)
        if isinstance(a, float) and b is not None
        else a == b
        for key in one
        for a, b in zip(one[key], other[key], strict=True)
    )


@pytest.mark.integration
def test_a_bandit_reads_a_table_in_a_warehouse_as_it_reads_a_dataframe(con):
    said = {
        "arm": "arm",
        "unit": "user",
        "metrics": [incr.mean("y"), incr.conversion("hit")],
        "maximize": "y",
        "require": {"hit": {"at_least": 0.3}},
    }
    wanted = incr.assignment.bandit_weights(SOUND, **said)  # no control: a bandit has none
    found = incr.assignment.bandit_weights(_stored(con, "bandit", SOUND), **said)
    assert found.arms == wanted.arms and found.units == wanted.units == N
    assert found.unit == wanted.unit == "user"
    assert found.chance_right_pick == pytest.approx(wanted.chance_right_pick, abs=1e-4)
    assert found.chance_clears_bar == pytest.approx(wanted.chance_clears_bar, abs=1e-4)
    assert found.expected == pytest.approx(wanted.expected)


def _varied() -> pl.DataFrame:
    """Arm a says yes 60 times in 200 everywhere. Arm b depends on the price for a unit that has
    not paid and on the visits for one that has. Twelve more units each lack one property.
    """
    yes = {(False, "price", False): 10, (False, "price", True): 90}
    yes |= {(True, "visits", False): 50, (True, "visits", True): 130}
    rows = []
    for paid, high_visits, high_price, arm in product(
        (False, True), (False, True), (False, True), ("a", "b")
    ):
        visits, price = 6 if high_visits else 2, 3.78 if high_price else 3.77
        said = yes[paid, "visits", high_visits] if paid else yes[paid, "price", high_price]
        said = 60 if arm == "a" else said
        rows += [(arm, visits, paid, price, int(at < said)) for at in range(200)]
    for at in range(12):
        lacking = [2, False, 3.77]
        lacking[at % 3] = None
        rows.append(("ab"[at % 2], *lacking, at % 4 == 0))
    arm, visits, paid, price, y = zip(*rows, strict=True)
    columns = {"arm": arm, "visits": visits, "paid": paid, "price": price}
    frame = pl.DataFrame(columns | {"y": [int(one) for one in y]}).with_row_index("user")
    return frame.with_columns(pl.col("user").cast(pl.Int64))  # PostgreSQL has no unsigned type


VARIED = {"arm": "arm", "unit": "user", "metrics": [incr.conversion("y")], "maximize": "y"}


@pytest.mark.integration
def test_a_bandit_names_a_truth_column_in_a_warehouse_as_in_a_dataframe(con):
    cells = [
        (False, "a", 1900, 380),
        (False, "b", 1900, 570),
        (True, "a", 100, 60),
        (True, "b", 100, 20),
    ]
    arms, paid, y = [], [], []
    for truth, arm, n, yes in cells:
        arms += [arm] * n
        paid += [truth] * n
        y += [1] * yes + [0] * (n - yes)
    frame = pl.DataFrame({"user": range(len(y)), "arm": arms, "paid": paid, "y": y})
    said = {"arm": "arm", "unit": "user", "metrics": [incr.mean("y")], "maximize": "y"}
    wanted = incr.assignment.bandit_weights(frame, **said, vary_by=["paid"])
    stored = _stored(con, "truth", frame)
    found = incr.assignment.bandit_weights(stored, **said, vary_by=["paid"])

    assert [one.segment for one in wanted.segments] == ["paid=false", "paid=true"]
    assert [one.segment for one in found.segments] == ["paid=false", "paid=true"]
    assert [one.units for one in found.segments] == [one.units for one in wanted.segments]


@pytest.mark.integration
def test_a_bandit_reads_a_flagged_table_in_a_warehouse_as_a_dataframe(con):
    # Arm a gets four fifths of the paid units and half of the rest, so the arms are handed out by paid.
    cells = [
        (False, "a", 1000, 500),
        (False, "b", 1000, 600),
        (True, "a", 400, 240),
        (True, "b", 100, 30),
    ]
    arms, paid, y = [], [], []
    for truth, arm, n, yes in cells:
        arms += [arm] * n
        paid += [truth] * n
        y += [1] * yes + [0] * (n - yes)
    frame = pl.DataFrame({"user": range(len(y)), "arm": arms, "paid": paid, "y": y})
    said = {"arm": "arm", "unit": "user", "metrics": [incr.mean("y")], "maximize": "y"}
    wanted = incr.assignment.bandit_weights(frame, **said, vary_by=["paid"])
    found = incr.assignment.bandit_weights(_stored(con, "flagged", frame), **said, vary_by=["paid"])

    assert any(one.code == "compared_within_property" for one in wanted.notes)
    assert found.revision == wanted.revision
    assert [one.code for one in found.notes] == [one.code for one in wanted.notes]
    assert found.expected == pytest.approx(wanted.expected)
    assert [one.segment for one in found.segments] == ["paid=false", "paid=true"]
    assert [one.segment for one in wanted.segments] == ["paid=false", "paid=true"]
    for mine, theirs in zip(found.segments, wanted.segments, strict=True):
        assert mine.units == theirs.units
        assert mine.expected == pytest.approx(theirs.expected)


@pytest.mark.integration
def test_a_bandit_finds_in_a_warehouse_the_groups_of_a_dataframe(con):
    frame = _varied()
    # Digits without the point pass 2^53, where a direct cast to double is a last digit off.
    stored = _stored(con, "varied", frame.with_columns(pl.col("price").cast(pl.Decimal(38, 18))))
    said = VARIED | {"vary_by": ["visits", "paid", "price"]}
    wanted = incr.assignment.bandit_weights(frame, **said)
    found = incr.assignment.bandit_weights(stored, **said)
    assert {name for group in wanted.segments for name in group.when} == set(said["vary_by"])
    assert found.units == wanted.units == len(frame)
    assert found.arms == wanted.arms and found.revision == wanted.revision
    for mine, theirs in zip(found.segments, wanted.segments, strict=True):
        assert (mine.segment, mine.when, mine.units) == (theirs.segment, theirs.when, theirs.units)
        assert mine.arms == theirs.arms
        assert mine.chance_right_pick == pytest.approx(theirs.chance_right_pick, abs=1e-4)
    lacking = [
        [n.details for n in one.notes if n.code == "missing_property"] for one in (found, wanted)
    ]
    assert len(lacking[0]) == 3 and lacking[0] == lacking[1]
    at_cut = {"visits": 6, "paid": False, "price": 3.78}
    group = wanted.for_unit(at_cut).segment
    assert found.for_unit(at_cut).segment == group
    assert found.for_unit(at_cut | {"price": 3.77}).segment != group


@pytest.mark.integration
@pytest.mark.parametrize(
    ("column", "code"),
    [
        ("plan", "unknown_column"),
        ("arm", "conflicting_option"),
        ("user", "conflicting_option"),
        ("y", "conflicting_option"),
        ("day", "unsupported"),
        ("tags", "unsupported"),
    ],
)
def test_a_bandit_refuses_a_column_of_a_warehouse_table_from_its_schema(column, code, con):
    frame = _varied()
    twice = pl.concat([frame, frame[:2]])  # any read of its rows would refuse these instead
    twice = twice.with_columns(day=pl.lit(DAY), tags=pl.concat_list("visits"))
    stored = _stored(con, "refused", twice)
    refused = []
    for table in (stored, twice):  # as the dataframe is refused
        with pytest.raises(incr.IncrementError) as caught:
            incr.assignment.bandit_weights(table, **VARIED, vary_by=[column])
        found = caught.value
        refused.append((found.code, found.field, found.route, set(found.allowed or ())))
    assert refused[0][:2] == (code, "vary_by")
    assert refused[0] == refused[1]


@pytest.mark.integration
def test_a_bandit_counts_the_units_a_trigger_picked(con):
    said = {"metrics": [incr.mean("y"), incr.conversion("hit")], "maximize": "y"}
    log = _log(con, "none", SOUND)
    events = incr.measure.Events(con.table("events"), time="at")
    fired = replace(log, trigger=incr.measure.occurred(events, where=ibis._.user < 90))
    found = incr.assignment.bandit_weights(fired, **said)
    assert found.units == 90  # users 0 to 89 of the 160 assigned


@pytest.mark.integration
def test_saved_totals_of_a_warehouse_table_need_no_control_and_analyze_as_a_dataframe(con):
    named = {"arm": "arm", "unit": "user", "metrics": [incr.mean("y"), incr.conversion("hit")]}
    stored = _stored(con, "saved_totals", SOUND)
    held = incr.summarize(stored, **named)
    assert held.control is None
    assert held == replace(incr.summarize(stored, **named, control="c"), control=None)
    kept = answered(lambda: held, {"control": "c"})
    frame = answered(lambda: SOUND, named | {"control": "c"})
    assert isinstance(kept, dict) and isinstance(frame, dict)
    assert same(kept, frame)


@cache
def of_frame(name: str, metric: str, design: str, *, log: bool = False) -> str | dict:
    fault = FAULTS[name]
    table = fault.table if not log or fault.as_log is None else fault.as_log
    more = {"missing": "skip"} if fault.skip else {}
    return answered(lambda: table, CALL | DESIGNS[design] | {"metrics": [METRICS[metric](**more)]})


def differences(con: object, name: str, pairs: list[tuple[str, str]]) -> list[str]:
    """Where the two sources in a warehouse do not answer as the dataframe does."""
    fault, found = FAULTS[name], []
    more = {"missing": "skip"} if fault.skip else {}
    units = _stored(con, "units", fault.table)
    try:
        log, broken = _log(con, name, fault.table), None
    except incr.IncrementError as refused:  # a measure is checked when it is made
        log, broken = None, refused.code
    for metric, design in pairs:
        call = CALL | DESIGNS[design] | {"metrics": [METRICS[metric](**more)]}
        stored = answered(lambda: units, call)
        of_log = of_frame(name, metric, design, log=True)
        if of_log == "unsupported" and broken:
            continue
        logged = broken or answered(lambda: log, call)
        if of_log != "unsupported":
            of_log = fault.log_code or of_log
        for source, got, want in (
            ("table", stored, of_frame(name, metric, design)),
            ("log", logged, of_log),
        ):
            if not same(want, got):
                found.append(f"{metric}, {design}, {source}: {got} and not {want}")
    return found


# Every metric and every design once, in pairs of which some show each fault; and the other pairs.
EACH = [(metric, [*DESIGNS][(at + 5) % len(DESIGNS)]) for at, metric in enumerate(METRICS)]
OTHERS = [pair for pair in product(METRICS, DESIGNS) if pair not in EACH]


@pytest.mark.integration
@pytest.mark.parametrize("name", FAULTS)
def test_a_bad_table_has_one_answer_wherever_it_is(name, con):
    assert not differences(con, name, EACH)


@pytest.mark.integration
def test_a_ratio_of_a_column_to_itself_has_one_answer_wherever_it_is(con):
    metrics = [incr.ratio("y", "y")]
    call, seen = {"arm": "arm", "control": "c", "metrics": metrics}, set()
    held = con.create_table("itself", SOUND.to_arrow(), overwrite=True)
    events = incr.measure.Events(held.mutate(at=held.since), time="at")
    log = incr.Exposures(
        held.select("user", "arm", "since"),
        unit="user",
        arm="arm",
        exposed="since",
        start="2025-01-01",
        observed_through="2025-01-08",
        measures={"y": incr.measure.total(events, "y")},
    )
    for data, given in ((SOUND, call), (held, call), (log, {"control": "c", "metrics": metrics})):
        for ask in (incr.analyze, incr.summarize):
            with pytest.raises(incr.IncrementError) as caught:
                ask(data, **given)
            seen.add((caught.value.code, caught.value.field, str(caught.value)))
    assert len(seen) == 1 and "conflicting_option" in next(iter(seen))


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("name", FAULTS)
def test_a_bad_table_has_one_answer_under_every_design(name, con):
    assert not differences(con, name, OTHERS)


def test_an_interleaved_table_in_a_warehouse_gives_the_rows_of_a_dataframe(con):
    users = [f"u{i}" for i in range(40)]
    clicks = np.random.default_rng(8).poisson(2.0, 80)
    credit = pl.DataFrame(
        {"user": users * 2, "ranker": ["current"] * 40 + ["new"] * 40, "clicks": clicks, "spare": 0}
    )
    call = {
        "unit": "user",
        "arm": "ranker",
        "control": "current",
        "design": incr.Interleaved(first_picks={"current": 90, "new": 110}),
        "metrics": [incr.mean("clicks", cap=4.0)],
    }
    stored = con.create_table("interleaved_credit", credit.to_arrow())
    assert incr.analyze(stored, **call).rows == incr.analyze(credit, **call).rows
    pilots = [
        incr.Baseline.from_data(
            data,
            call["metrics"][0],
            unit="user",
            arm="ranker",
            control="current",
            design=incr.Interleaved(),
        )
        for data in (stored, credit)
    ]
    assert incr.sample_size(pilots[0], lift=0.1) == incr.sample_size(pilots[1], lift=0.1)
    sent = incr.warehouse.sql(
        stored, incr.Spec(**call)
    ).lower()  # the statement that fetches the rows
    assert all(name in sent for name in ("user", "ranker", "clicks")) and "spare" not in sent
    assert "group by" not in sent


@pytest.mark.integration
def test_a_stored_interleaved_table_that_cannot_be_read_is_refused(con):
    frame = pl.DataFrame(
        {"user": ["u0", "u1"] * 2, "ranker": ["current"] * 2 + ["new"] * 2, "clicks": [1, 2, 3, 4]}
    )
    held = ibis.memtable(frame.to_arrow())
    short = con.create_table("interleaved_short", frame.to_arrow())
    for data, column, code in ((held, "clicks", "unsupported"), (short, "click", "unknown_column")):
        with pytest.raises(incr.IncrementError) as raised:
            incr.analyze(
                data,
                unit="user",
                arm="ranker",
                control="current",
                design=incr.Interleaved(),
                metrics=[incr.mean(column)],
            )
        assert raised.value.code == code and raised.value.route


@pytest.mark.integration
def test_logs_in_a_warehouse_are_credited_as_dataframes_are(con):
    tables = {"shown": SHOWN, "clicks": CLICKS, "orders": ORDERS}
    stored = {name: con.create_table(name, one.to_arrow()) for name, one in tables.items()}
    there, here = (
        incr.interleaving.credit(logs.pop("shown"), logs, unit="user") for logs in (stored, tables)
    )
    assert pl.DataFrame(there.to_frame()).rows() == here.to_frame().rows()
    assert replace(there, frame=None) == replace(here, frame=None)


def test_a_warehouse_joins_ids_of_two_number_types(con):
    ids = pl.col("user", "request", "item").str.slice(-1).str.to_integer(base=16)
    shown, clicks = (table.with_columns(ids) for table in (SHOWN, CLICKS))
    shown = shown.with_columns(pl.col("user", "request", "item").cast(pl.Int32))
    never = clicks.head(1).with_columns(item=pl.lit(2**40))  # shown to nobody
    tables = {"ids_shown": shown, "ids_saves": pl.concat([clicks, never])}
    tables["ids_clicks"] = clicks.with_columns(pl.col("request", "item").cast(pl.Decimal(20, 0)))
    stored = {name: con.create_table(name, one.to_arrow()) for name, one in tables.items()}
    events = {"clicks": stored["ids_clicks"], "saves": stored["ids_saves"]}
    orders = con.create_table(
        "ids_orders",
        ORDERS.with_columns(
            pl.col("user", "item")
            .replace_strict({"z": "f"}, default=pl.col("user", "item"))
            .str.slice(-1)
            .str.to_integer(base=16)
        ).to_arrow(),
    )
    found = incr.interleaving.credit(stored["ids_shown"], events | {"orders": orders}, unit="user")
    assert [found.counts[name]["credited"] for name in ("clicks", "saves", "orders")] == [4, 4, 2]
