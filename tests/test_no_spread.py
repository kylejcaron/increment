"""A number that is one in every unit has no spread, whatever rounding leaves of it, and is not tested;
a real spread is kept, however small beside the values. Every source says the same.
"""

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

import increment as incr
from increment import overlap
from increment.errors import IncrementError
from increment.switchback import Coin, Paired, draw
from increment.warehouse.statement import CAREFUL

from .warehouse_support import WAREHOUSE, connect

NONE = {"zero_variance", "zero_relative_variance"}
HALVES = {"a": 1, "b": 1}
R = incr.Randomized(allocation=HALVES)
SHOPS = incr.Randomized(allocation=HALVES, cluster="shop")
LOOKS = {
    "unit": "id",
    "exposed": "since",
    "sequential": incr.Sequential(method="asymptotic", expected_units=600),
}


@pytest.fixture(scope="module")
def con():
    return connect()


def units(seed: int, n: int = 400) -> pl.DataFrame:
    """A fixed price per item, and a number that differs between units by its last digit alone."""
    rng, at = np.random.default_rng(seed), np.arange(n)
    treated = at % 2 == 1
    w, x = rng.integers(1, 9, n).astype(float), rng.gamma(3.0, 4.0, n).round(2)
    level = np.where(treated, 0.7, 0.3)
    return pl.DataFrame(
        {
            "id": at,
            "arm": np.where(treated, "b", "a"),
            "land": np.where(at // 2 % 2 == 0, "eu", "us"),
            "shop": at // 8 * 2 + treated,
            "store": at // 8,
            "since": [date(2025, 1, 1)] * n,
            "day": [date(2025, 1, 1 + int(k)) for k in at // 2 % 2],
            "items": w,
            "paid": np.round(np.where(treated, 10.49 if seed % 2 else 9.99, 9.99) * w, 2),
            "same": np.where(rng.random(n) < 0.5, level, np.nextafter(level, 1.0)),
            "dollars": x,
            "euros": x * 0.923,
            "both": x * 1.3 + 0.7 * w,
            "took": (rng.random(n) < 0.2 + 0.5 * treated).astype(int),
        }
    )


def answers(table, con, *, summary=False, **call):
    """The rows of a call from every source that can answer it."""
    call = {"arm": "arm", "control": "a", "design": R} | call
    found = {"frame": incr.analyze(table, **call)}
    if con is not None:
        held = con.create_table("units", table.to_arrow(), overwrite=True)
        found["warehouse"] = incr.analyze(held, **call)
    if summary:
        mixed = table.sample(fraction=1.0, shuffle=True, seed=1)
        cuts = pl.int_range(len(table), eager=True) // 57
        parts = [incr.summarize(mixed.filter(cuts == part), **call) for part in cuts.unique()]
        found["summary"] = incr.analyze(incr.summarize(table, **call))
        found["merged"] = incr.analyze(sum(parts[1:], parts[0]))
    return {source: result.rows for source, result in found.items()}


PRICE = incr.ratio("paid", "items")
SAME, EUROS = incr.mean("same"), incr.mean("euros", covariate="dollars")
CALLS = {
    "a mean": {"metrics": [SAME], "summary": True},
    "a mean over clusters": {"metrics": [SAME], "design": SHOPS},
    "a mean at a look": {"metrics": [SAME], **LOOKS},
    "a ratio": {"metrics": [PRICE], "summary": True},
    "a ratio by segment": {"metrics": [PRICE], "by": "land"},
    "a ratio by day": {
        "metrics": [PRICE],
        "unit": "id",
        "exposed": "since",
        "date": "day",
        "trend": "cumulative",
    },
    "a ratio over clusters": {"metrics": [PRICE], "design": SHOPS},
    "a ratio at a look": {"metrics": [PRICE], **LOOKS},
    "a covariate that explains all": {"metrics": [EUROS], "summary": True},
    "the same at a look": {"metrics": [EUROS], **LOOKS},
    "two that explain all": {"metrics": [incr.mean("both", covariate=["dollars", "items"])]},
    "a median": {"metrics": [incr.quantile("same", 0.5)]},
}


WEAK = pl.DataFrame(
    {
        "arm": ["a"] * 10 + ["b"] * 10,
        "y": [3.0, 8.0] * 5 + [15.0, 20.0] + [0.0] * 8,
        "w": [1.0, 2.0] * 5 + [5.0, 5.0] + [0.0] * 8,  # treatment's: 1.5 errors above zero
    }
)


def test_a_denominator_too_close_to_zero_shows_no_interval_from_any_source(con):
    call = {"metrics": [incr.ratio("y", "w")], "design": R, "summary": True}
    for source, (row,) in answers(WEAK, con, **call).items():
        assert (row.reason, row.effect_lower, row.p_value) == ("weak_denominator", None, None)
        assert (row.control, row.treatment) == pytest.approx((11 / 3, 3.5)), source


@pytest.mark.parametrize("name", CALLS)
def test_one_number_in_every_unit_is_never_tested(name, con):
    for seed in range(6):
        for source, rows in answers(units(seed), con, **CALLS[name]).items():
            found = {(row.reason in NONE, row.p_value, row.effect_lower) for row in rows}
            assert found == {(True, None, None)}, (source, seed)


@pytest.mark.parametrize("cluster", [None, "store"])
def test_nor_is_it_in_an_observational_design(cluster):
    """Stores hold units of both arms."""
    for design in (
        incr.Observational(method="unadjusted", cluster=cluster),
        incr.Observational(adjust=["dollars"], cluster=cluster),
    ):
        (row,) = answers(units(1), None, metrics=[SAME], design=design, unit="id")["frame"]
        assert row.reason in NONE and row.p_value is None


@pytest.mark.parametrize("cluster", ["shop", "store"])
@pytest.mark.parametrize("method", ["unadjusted", "iptw", "aipw", "dml"])
def test_nor_are_clusters_whose_units_all_share_a_last_digit(method, cluster):
    """Of eight units rounded alike, the rounding does not average out."""
    table = units(1)
    low = (np.random.default_rng(1).random(400) < 0.5)[table[cluster].to_numpy()]
    table = table.with_columns(same=pl.Series(np.where(low, 0.3, np.nextafter(0.3, 1.0))))
    adjust = {} if method == "unadjusted" else {"adjust": ["dollars"]}
    design = incr.Observational(method=method, cluster=cluster, **adjust)
    (row,) = answers(table, None, metrics=[SAME], design=design, unit="id")["frame"]
    assert row.reason in NONE and row.p_value is None


def test_nor_is_an_encouragement_without_an_outcome(con):
    call = {"metrics": [SAME], "design": incr.Encouragement(uptake="took")}
    table = units(2).with_columns(same=pl.col("same") - 0.4 * (pl.col("arm") == "b"))
    for rows in answers(table, con, **call).values():
        assert {row.reason for row in rows if row.metric == "same"} == {"zero_variance"}


def test_nor_are_experiments_that_overlap():
    given = {"arms": ["arm", "land"], "controls": ["a", "eu"], "metrics": [SAME]}
    rows = overlap.analyze(units(3), **given).rows
    assert {(row.reason, row.p_value, row.se) for row in rows} == {("zero_variance", None, None)}


def test_a_covariate_that_is_one_number_has_no_slope(con):
    call = {"metrics": [incr.mean("dollars", covariate="same")], "summary": True}
    for rows in answers(units(4), con, **call).values():
        assert rows[0].reason == "constant_covariate"


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("law", ["paired", "coin"])
def test_nor_is_a_switchback(law, shared, con):
    window = {"shared": shared, "washout": 0, "observe": 2}
    law = Paired(**window) if law == "paired" else Coin(probability={"b": 0.5}, **window)
    schedule = draw(law, units=["n", "s", "e", "w"], cycles=12, seed=3, control="a")
    table = schedule.to_frame("polars")
    rng, treated = np.random.default_rng(1), pl.col("arm") == "b"
    table = table.with_columns(past=pl.Series(rng.gamma(3.0, 2.0, len(table)).round(2)))
    table = table.join(pl.DataFrame({"step": [0, 1]}), how="cross")
    table = table.with_columns(items=pl.Series(rng.integers(1, 9, len(table)).astype(float)))
    table = table.with_columns(
        paid=(pl.when(treated).then(10.49).otherwise(9.99) * pl.col("items")).round(2),
        same=pl.when(pl.col("items") > 4).then(0.3).otherwise(0.1 + 0.2) + 0.4 * treated,
        line=pl.col("past") * 1.7 + 0.3 * treated,
        forecast_at=pl.lit(date(2025, 1, 1)),
        assigned_at=pl.lit(date(2025, 1, 2)),
    )
    metrics = [PRICE, SAME, incr.mean("line", covariate="past")]
    held = con.create_table("steps", table.to_arrow(), overwrite=True)
    for data in (table, held):
        rows = incr.analyze(data, metrics=metrics, design=schedule).rows
        assert [(row.reason, row.p_value) for row in rows] == [("zero_variance", None)] * 3
    baseline = incr.Baseline.from_data(table, SAME, design=schedule)
    length = {} if shared else {"cycles": 12}
    assert incr.sample_size(baseline, diff=0.1, **length).reason == "flat_baseline"


@pytest.mark.parametrize("kind", [pl.Float64, pl.Float32])
@pytest.mark.parametrize(
    "law",
    [
        Coin(probability={"b": 0.5}, washout=0, observe=1, shared=False),
        Paired(washout=0, observe=1, shared=False),
    ],
)
def test_nor_is_a_switchback_whose_windows_are_very_uneven(law, kind):
    """A few windows with thousands of items decide what rounding leaves, not the usual one."""
    for seed in range(4):
        schedule = draw(law, units=[*"abcdefgh"], cycles=200, seed=seed, control="a")
        table, rng = schedule.to_frame("polars"), np.random.default_rng(seed)
        items = np.ceil(rng.lognormal(1.0, 3.0, len(table)))
        off = 1.0 + 1e-4 * rng.normal(size=len(table))
        table = table.with_columns(
            step=pl.lit(0),
            items=items,
            paid=pl.Series(np.round(9.99 * items, 2)).cast(kind),
            varied=pl.Series(9.99 * items * off).cast(kind),
        )
        metrics = [PRICE, incr.ratio("varied", "items", name="varied")]
        flat, real = incr.analyze(table, metrics=metrics, design=schedule).rows
        assert flat.reason in ("zero_variance", "weak_denominator") and flat.p_value is None
        assert real.reason == "weak_denominator" or real.p_value is not None


@pytest.mark.parametrize("cluster", [None, "shop"])
@pytest.mark.parametrize("metric", [SAME, PRICE])
def test_no_size_is_planned_from_it(metric, cluster, con):
    call = {"arm": "arm", "control": "a", "design": R if cluster is None else SHOPS}
    for seed in range(4):
        table = units(seed)
        held = [table, con.create_table("pilot", table.to_arrow(), overwrite=True)]
        if cluster is None:
            held.append(incr.summarize(table, metrics=[metric], **call))
        for data in held:
            with pytest.raises(IncrementError) as caught:
                given = {} if data is held[-1] and cluster is None else call
                incr.Baseline.from_data(data, metric, **given)
            assert (caught.value.code, caught.value.field) == ("out_of_range", "data")


FLOAT32 = {"paid": pl.Float32, "same": pl.Float32, "euros": pl.Float32}


@pytest.mark.parametrize("metric", [PRICE, SAME, EUROS])
def test_a_spread_that_is_the_rounding_of_32_bits_has_a_note(metric, con):
    """Of a thousand items a user, that rounding is larger than what sums of doubles lose. The type
    of a column tells it; a double that once was such a float does not.
    """
    last = pl.when(pl.col("id") % 3 > 0).then(0.3).otherwise(0.30000003)
    table = units(1).with_columns(pl.col("items", "dollars") + 1000.0, same=last)
    table = table.with_columns(paid=9.99 * pl.col("items"), euros=0.923 * pl.col("dollars"))
    call = {"arm": "arm", "control": "a", "design": R, "metrics": [metric]}
    held = con.create_table("narrow", table.cast(FLOAT32).to_arrow(), overwrite=True)
    for data in (table.cast(FLOAT32), held, incr.summarize(held, **call)):
        given = {} if isinstance(data, incr.Summary) else call
        notes = [note.code for note in incr.analyze(data, **given).notes]
        assert notes.count("single_precision") == 1
    real = table.with_columns(pl.col("paid", "same", "euros") * (1 + pl.col("id") / 1e4))
    result = incr.analyze(real.cast(FLOAT32), **call)
    assert "single_precision" not in {note.code for note in result.notes}


def test_the_note_on_32_bits_is_of_the_slices_that_are_shown(con):
    """A price fixed in each country and not in all: by country the spread is rounding."""
    price = pl.when(pl.col("land") == "eu").then(9.99).otherwise(12.49)
    table = units(1).with_columns(pl.col("items") + 1000.0)
    table = table.with_columns(paid=price * pl.col("items")).cast({"paid": pl.Float32})
    held = con.create_table("narrow", table.to_arrow(), overwrite=True)
    call = {"arm": "arm", "control": "a", "design": R, "metrics": [PRICE]}
    sources = [(table, call), (held, call)]
    sources += [(incr.summarize(data, by="land", **call), {}) for data in (table, held)]
    for data, given in sources:
        for by, count in ((None, 0), ("land", 1)):
            notes = [note.code for note in incr.analyze(data, by=by, **given).notes]
            assert notes.count("single_precision") == count


def test_a_sum_of_summaries_has_the_note_on_32_bits_of_its_own_sums():
    """Not that of the part named first: another part may vary, or be the one that does not."""
    flat = units(1).with_columns(pl.col("items") + 1000.0)
    flat = flat.with_columns(paid=9.99 * pl.col("items"))
    varied = flat.with_columns(paid=pl.col("paid") * (1 + pl.col("id") / 1e4))
    call = {"arm": "arm", "control": "a", "design": R, "metrics": [PRICE], "by": "land"}

    def summed(*parts):
        return [incr.summarize(part.cast({"paid": pl.Float32}), **call) for part in parts]

    def told(summary, by):
        notes = incr.analyze(summary, by=by, design=R).notes
        return [note.code for note in notes].count("single_precision")

    eu = pl.col("land") == "eu"
    half = pl.col("id") < 200
    one, other, wild = summed(flat.filter(half), flat.filter(~half), varied.filter(~half))
    only_eu = summed(pl.concat([flat.filter(~half & eu), varied.filter(~half & ~eu)]))[0]
    for by in (None, "land"):
        assert told(one + other, by) == told(other + one, by) == 1
        assert told(one + wild, by) == told(wild + one, by) == 0
    assert (told(one + only_eu, None), told(only_eu + one, None)) == (0, 0)
    assert (told(one + only_eu, "land"), told(only_eu + one, "land")) == (1, 1)


# Real spreads


def arms_of(n: int) -> tuple[np.ndarray, pl.Series]:
    treated = np.arange(n) % 2 == 1
    return treated, pl.Series(np.where(treated, "b", "a"))


def error_of(own: np.ndarray, treated: np.ndarray) -> float:
    return math.hypot(
        *(part.std(ddof=1) / math.sqrt(len(part)) for part in (own[treated], own[~treated]))
    )


SIZES = [10, 1000, 100_000]
if (
    WAREHOUSE == "duckdb"
):  # another takes minutes to be given as many, and shows its rounding before
    SIZES.append(pytest.param(10_000_000, marks=pytest.mark.slow))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize(("offset", "sd"), [(1e9, 1e-3), (1e9, 1e-6), (1e6, 0.01), (0.3, 1e-15)])
def test_a_small_spread_beside_large_values_is_kept(offset, sd, n, con):
    treated, arm = arms_of(n)
    y = offset + sd * np.random.default_rng(n).normal(size=n)
    table = pl.DataFrame({"arm": arm, "y": y})
    error = error_of(y - offset, treated)  # that difference is exact
    call = {"metrics": [incr.mean("y")], "summary": n < 10_000}
    for source, (row,) in answers(table, con, **call).items():
        assert row.diff_se == pytest.approx(error, rel=1e-9), source
        assert row.p_value is not None


DESIGNS = {
    "unadjusted": (incr.Observational(method="unadjusted"), None),
    "unadjusted over stores": (incr.Observational(method="unadjusted", cluster="store"), None),
    "unadjusted over shops": (incr.Observational(method="unadjusted", cluster="shop"), None),
    "iptw": (incr.Observational(method="iptw", adjust=["dollars"]), None),
    "aipw": (incr.Observational(method="aipw", adjust=["dollars"]), None),
    "dml": (incr.Observational(method="dml", adjust=["dollars"]), None),
    "clusters": (SHOPS, None),
    "one covariate": (R, "dollars"),
    "several covariates": (R, ["dollars", "items"]),
}


@pytest.mark.parametrize("name", DESIGNS)
def test_every_design_keeps_a_spread_above_the_last_digit(name):
    """1e-6 beside 1e9, eight steps of a double there, as one arm against the other would."""
    design, covariate = DESIGNS[name]
    noise = 1e-6 * np.random.default_rng(1).normal(size=400)
    table = units(1).with_columns(big=pl.Series(1e9 + noise))
    call = {"arm": "arm", "control": "a", "unit": "id"}
    row = incr.analyze(
        table, metrics=[incr.mean("big", covariate=covariate)], design=design, **call
    ).rows[0]
    plain = incr.analyze(table, metrics=[incr.mean("big")], design=R, **call).rows[0]
    assert row.p_value is not None
    assert row.diff_se == pytest.approx(plain.diff_se, rel=0.3)
    if row.lift_lower is not None:  # control's own error is in it
        width = plain.lift_upper - plain.lift_lower
        assert row.lift_upper - row.lift_lower == pytest.approx(width, rel=0.3)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("size", [1.0, 1e6])
def test_a_scatter_of_millionths_about_a_ratio_is_kept(size, n, con):
    """Cents beside tens of thousands: smaller ones drown in the last digits of the squares."""
    treated, arm = arms_of(n)
    rng = np.random.default_rng(n)
    items = rng.integers(1, 9, n).astype(float)
    off = np.round(rng.normal(size=n) * 2e-6 * 2**33) / 2**33 * size
    paid = 2.0 * size * items + off
    off = paid - 2.0 * size * items  # exact
    own = np.empty(n)
    for arm_ in (treated, ~treated):
        rate = off[arm_].sum() / items[arm_].sum()
        own[arm_] = (off[arm_] - rate * items[arm_]) / items[arm_].mean()
    table = pl.DataFrame({"arm": arm, "paid": paid, "items": items})
    call = {"metrics": [PRICE], "summary": n < 10_000}
    for source, (row,) in answers(table, con, **call).items():
        assert row.diff_se == pytest.approx(error_of(own, treated), rel=0.02), source


@pytest.mark.integration
def test_a_warehouse_that_adds_floats_plainly_loses_no_digits(monkeypatch):
    """Of few values that repeat, a running sum is always rounded the same way."""
    monkeypatch.delitem(CAREFUL, "duckdb")
    n, rng = 60_000, np.random.default_rng(1)
    items = rng.integers(1, 4, n).astype(float)
    table = pl.DataFrame(
        {"arm": arms_of(n)[1], "items": items, "paid": np.round(9.99 * items, 2), "zero": 0.0}
    )
    held = connect().create_table("units", table.to_arrow())
    metrics = [PRICE, incr.mean("zero"), incr.mean("paid", covariate="items")]
    call = {"arm": "arm", "control": "a", "design": R, "metrics": metrics}
    ours, theirs = incr.summarize(table, **call).moments, incr.summarize(held, **call).moments
    for key, sums in ours.items():
        for one, other in zip(sums.c2, theirs[key].c2, strict=True):
            assert other == pytest.approx(one, rel=1e-15, abs=0.0)
    reasons = [row.reason for row in incr.analyze(held, **call).rows]
    assert reasons == ["zero_variance"] * 3
