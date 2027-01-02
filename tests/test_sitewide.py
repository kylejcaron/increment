"""What the whole site would have gained: numbers worked out by hand and by finite differences, the
same from events in a warehouse as from a table, and every reason and refusal.
"""

import math
from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from ibis import _

import increment as incr
from increment import measure
from increment.sitewide import ASSUMED, impact

from .warehouse_support import connect

T4 = 2.7764451051977987  # Student's t at 4 degrees of freedom, 2.5% beyond it
RNG = np.random.default_rng(17)
ARMS = np.repeat(["a", "b", "c"], [240, 200, 160])
# Twenty units to a shop on average, in every arm.
SHOP = np.array([f"{arm}{RNG.integers({'a': 12, 'b': 10, 'c': 8}[arm])}" for arm in ARMS])
WIDTH = RNG.poisson(3.0, 600) + 1.0
Y = RNG.gamma(3.0, 2.0, 600) * WIDTH * np.where(ARMS == "b", 1.1, 1.0)
UNITS = pl.DataFrame({"id": np.arange(600), "arm": ARMS, "shop": SHOP, "y": Y, "w": WIDTH})
MEAN, RATIO = incr.mean("y"), incr.ratio("y", "w", name="r")
SITE = {"y": 30_000.0, "w": 4_000.0}
ASKED = {"arm": "arm", "control": "a"}


def tiny(control: list, treatment: list) -> pl.DataFrame:
    arms = ["a"] * len(control) + ["b"] * len(treatment)
    return pl.DataFrame({"arm": arms, "y": [*control, *treatment]}, strict=False)


def same(found, expected) -> None:
    assert len(found.rows) == len(expected.rows) > 0
    for one, other in zip(found.rows, expected.rows, strict=True):
        for name in type(one).__dataclass_fields__:
            held, wanted = getattr(one, name), getattr(other, name)
            wanted = pytest.approx(wanted, rel=1e-9) if isinstance(wanted, float) else wanted
            assert held == wanted, name


@pytest.mark.parametrize("given", ["data", "result"])
def test_a_merged_list_is_not_scaled_to_the_site(given):
    data = tiny([0, 2, 4], [3, 5, 7]).with_columns(user=pl.int_range(pl.len()) % 3)
    names = {"arm": "arm", "control": "a", "unit": "user", "design": incr.Interleaved()}
    with pytest.raises(incr.Unsupported) as refused:
        if given == "data":
            impact(data, metrics=[MEAN], site_total=40, **names)
        else:
            impact(incr.analyze(data, metrics=[MEAN], **names), site_total=40)
    assert refused.value.field == "design"
    assert "rollout" in str(refused.value)
    assert "you multiply" not in refused.value.route


def test_a_mean_by_hand():
    """Means 2 and 5, both variances 4: six units gain 3 each, three of which are in the 40."""
    found = impact(tiny([0, 2, 4], [3, 5, 7]), metrics=[MEAN], site_total=40, **ASKED)
    row, error = found.row(arm="b"), math.sqrt(4 / 3 + 4 / 3)
    expected = {
        "baseline": 31.0,
        "shipped": 49.0,
        "diff": 18.0,
        "diff_se": 6 * error,
        "diff_df": 4.0,
        "diff_lower": 18 - T4 * 6 * error,
        "diff_upper": 18 + T4 * 6 * error,
        "lift": 18 / 31,
        "lift_se": 6 * 40 / 31**2 * error,
        "lift_upper": 18 / 31 + T4 * 6 * 40 / 31**2 * error,
    }
    assert {name: getattr(row, name) for name in expected} == pytest.approx(expected, rel=1e-12)
    assert (row.n_control, row.n_treatment, row.n_enrolled) == (3, 3, 6)
    assert found.parts[0].share == pytest.approx(21 / 40)


def by_differences(metric, arm: str, *, clustered: bool) -> dict[str, float]:
    """The same from first principles: every arm's means moved a little, and the errors of means."""
    names, sizes, means, spreads, df = metric.measured, {}, {}, {}, {}
    for one in "abc":
        own = UNITS.filter(pl.col("arm") == one)
        unit = own.group_by("shop").agg(pl.col("y", "w").sum(), n=pl.len()) if clustered else own
        values = unit.select(names).to_numpy()
        n = unit["n"].to_numpy() if clustered else np.ones(len(unit))
        sizes[one], means[one] = n.sum(), values.sum(axis=0) / n.sum()
        left = (values - np.outer(n, means[one])) / n.mean()
        spreads[one] = np.atleast_2d(np.cov(left.T)) / len(unit)
        df[one] = len(unit) - 1
    site = np.array([SITE[name] for name in names])

    def gain(at: dict) -> np.ndarray:
        baseline = site - sum(sizes[one] * (at[one] - at["a"]) for one in "abc")
        shipped = baseline + sum(sizes.values()) * (at[arm] - at["a"])
        without, given = (
            held[0] / (held[1] if len(held) > 1 else 1) for held in (baseline, shipped)
        )
        return np.array([given - without, given / without - 1])

    parts = {one: np.zeros(2) for one in "abc"}
    for one in "abc":
        slopes = []
        for j in range(len(names)):
            step = np.eye(len(names))[j] * 1e-5
            up, down = means | {one: means[one] + step}, means | {one: means[one] - step}
            slopes.append((gain(up) - gain(down)) / 2e-5)
        parts[one] = np.einsum("jx,kx,jk->x", slopes, slopes, spreads[one])
    variance = sum(parts.values())
    reference = variance**2 / sum(part**2 / df[one] for one, part in parts.items())
    diff, lift = gain(means)
    found = dict(zip(("diff_se", "lift_se"), np.sqrt(variance), strict=True))
    found |= dict(zip(("diff_df", "lift_df"), reference, strict=True))
    return found | {"diff": diff, "lift": lift}


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("metric", [MEAN, RATIO], ids=["mean", "ratio"])
def test_every_arm_is_in_the_baseline_and_in_its_error(metric, clustered):
    given = {"design": incr.Randomized(cluster="shop")} if clustered else {}
    total = SITE if metric is RATIO else SITE["y"]
    found = impact(UNITS, metrics=[metric], site_total=total, **ASKED, **given)
    for arm in "bc":
        row, expected = found.row(arm=arm), by_differences(metric, arm, clustered=clustered)
        assert {name: getattr(row, name) for name in expected} == pytest.approx(expected, rel=1e-6)
        assert row.clusters == (30 if clustered else None)
    assert ("few_clusters" in {note.code for note in found.notes}) is clustered
    assert ("clusters_fully_enrolled" in found.assumes) is clustered


def test_order_size_and_library_change_nothing():
    asked = {"metrics": [RATIO], "site_total": SITE, "alpha": 0.1, **ASKED}
    found = impact(UNITS, **asked)
    assert found.rows[0].confidence == 0.9
    mixed = UNITS.sample(fraction=1.0, shuffle=True, seed=3)
    for data in (mixed, mixed.to_pandas(), mixed.to_arrow()):
        other = impact(data, **asked)
        assert other.rows == found.rows
        assert type(other.to_frame()) is type(data)
    far = UNITS.with_columns(pl.col("y") + 1e9)
    near = impact(UNITS, metrics=[MEAN], site_total=SITE["y"], **ASKED)
    moved = impact(far, metrics=[MEAN], site_total=SITE["y"] + 600e9, **ASKED)
    for one, other in zip(near.rows, moved.rows, strict=True):
        assert (other.diff, other.diff_se) == pytest.approx((one.diff, one.diff_se), rel=1e-5)
    assert len(found.to_frame().columns) == 12
    assert found.to_frame(of="parts")["column"].to_list() == ["y", "w", "y", "w"]


GAPS = UNITS.with_columns(y=pl.when((pl.col("arm") == "b") & (pl.col("id") % 3 > 0)).then("y")
                          .when(pl.col("arm") == "a").then("y"))  # fmt: skip


@pytest.mark.parametrize("data", [UNITS, UNITS.filter(pl.col("id") % 40 == 0), GAPS],
                         ids=["many", "few", "gaps"])  # fmt: skip
def test_a_summary_and_a_result_answer_as_their_table_does(data):
    two = data.filter(pl.col("arm") != "c")
    asked = {"metrics": [incr.mean("y", missing="skip")], **ASKED}
    result = incr.analyze(two, **asked)
    of_table = impact(two, site_total=SITE["y"], **asked)
    of_summary = impact(incr.summarize(two, **asked), control="a", site_total=SITE["y"])
    of_result = impact(result, site_total=SITE["y"])
    assert of_summary.rows == of_table.rows
    row, plain = of_result.rows[0], result.rows[0]
    same(of_result, of_table)
    # The gain is the difference per unit, which `analyze` shows, times the units.
    ends = [end * row.n_enrolled for end in (plain.diff_lower, plain.diff_upper)]
    assert [row.diff_lower, row.diff_upper] == pytest.approx(ends, rel=1e-9)
    notes = [note.code for note in of_table.notes]
    assert notes == (["missing_differs_by_arm", "units_left_out"] if data is GAPS else [])
    assert [note.code for note in of_result.notes] == notes


def test_a_total_below_what_the_units_had_is_told():
    """Only numbers below zero outside the experiment could make both true."""
    for metric, total in ((MEAN, Y.sum() * 0.7), (RATIO, {"y": Y.sum(), "w": WIDTH.sum() - 9})):
        found = impact(UNITS, metrics=[metric], site_total=total, **ASKED)
        (note,) = found.notes
        assert (note.code, note.details["column"]) == ("site_total_too_small", metric.columns[-1])
        assert note.message in repr(found)
    assert not impact(UNITS, metrics=[MEAN], site_total=Y.sum(), **ASKED).notes


def test_the_print_says_what_the_number_takes_for_granted():
    design = incr.Randomized(cluster="shop", allocation={"a": 0.4, "b": 0.3, "c": 0.3},
                             scheme="independent")  # fmt: skip
    found = impact(UNITS, metrics=[MEAN], site_total=Y.sum() * 4, design=design, **ASKED)
    said = repr(found)
    assert found.assumes == ("only_enrolled_react", "same_days", "clusters_fully_enrolled")
    for text in (*(ASSUMED[word] for word in found.assumes), "25.0%", found.sample_ratio.said):
        assert text in said


# From events


START, NOON = date(2025, 3, 1), datetime(2025, 3, 1, 12)
LOG = pl.DataFrame(
    {
        "id": [f"u{i:02d}" for i in range(60)],
        "arm": ["a", "b", "c"] * 20,
        "at": [NOON + timedelta(days=i % 5) for i in range(60)],
        "shop": [f"{i % 3}-{i % 7}" for i in range(60)],
    }
)


def _events() -> pl.DataFrame:
    rng, rows = np.random.default_rng(3), []
    for unit, at in LOG.select("id", "at").iter_rows():
        rows.append((unit, at, 7.0, "paid"))  # at the instant of exposure: in the site and the unit
        for hours in rng.uniform(-60, 300, 6):  # before it, after it, and after the last day
            kind = "paid" if rng.random() < 0.8 else "refused"
            rows.append((unit, at + timedelta(hours=hours), round(rng.gamma(3, 4), 2), kind))
    others = [(None, NOON, 5.0, "paid"), ("x", NOON, 11.0, "paid"), ("x", NOON, 2.0, "refused")]
    edge = [("x", datetime(2025, 3, 8, hour), 13.0, "paid") for hour in (0, 23)]
    return pl.DataFrame([*rows, *others, *edge], schema=["id", "at", "v", "kind"], orient="row")


EVENTS = _events()
VIEWS = LOG.select("id", at=pl.col("at") + pl.duration(hours=pl.int_range(60) % 9 * 24 + 1))


@pytest.fixture(scope="module")
def con():
    con = connect()
    # A feed that goes on: what a table holds of its last day may be a part of it.
    late = pl.DataFrame({"id": ["x"], "at": [datetime(2025, 3, 25)]})
    held = {"log": LOG, "events": EVENTS}
    held["views"] = pl.concat([VIEWS.filter(pl.int_range(60) % 4 > 0), late])
    held["shown"] = pl.concat([LOG.select("id", "at"), late])
    held["gaps"] = EVENTS.with_columns(v=pl.when(pl.col("id") != "x").then("v"))
    for name, table in held.items():
        con.create_table(name, table.to_arrow())
    return con


def exposures(con, events: str = "events", **given) -> incr.Exposures:
    source = measure.Events(con.table(events), time="at")
    paid = {"where": _.kind == "paid"}
    measures = {"v": measure.total(source, "v", **paid), "n": measure.count(source, **paid)}
    options = {"unit": "id", "arm": "arm", "exposed": "at", "start": "2025-03-01"}
    options |= {"end": "2025-03-07", "observed_through": "2025-03-20", "measures": measures}
    return incr.Exposures(con.table("log"), **(options | given))


def by_row(units: pl.DataFrame, hours: int = 0) -> tuple[pl.DataFrame, dict[str, float]]:
    """Each unit's total and count after exposure, and the site's, row by row in Python."""
    held = {unit: [0.0, 0] for unit in units["id"]}
    exposed, site = dict(LOG.select("id", "at").iter_rows()), [0.0, 0]
    for unit, at, value, kind in EVENTS.iter_rows():
        day = (at + timedelta(hours=hours)).date()
        if kind != "paid" or not START <= day <= date(2025, 3, 7):
            continue
        sums = [site] + ([held[unit]] if unit in held and at >= exposed[unit] else [])
        for one in sums:
            one[0], one[1] = one[0] + value, one[1] + 1
    found = units.with_columns(
        v=pl.Series([held[unit][0] for unit in units["id"]]),
        n=pl.Series([held[unit][1] for unit in units["id"]]),
    )
    return found, {"v": site[0], "n": site[1]}


BASKET = incr.ratio("v", "n", name="basket")


@pytest.mark.parametrize(("hours", "cluster"), [(0, "shop"), (-5, None)])
def test_events_give_what_the_rows_say(con, hours, cluster):
    units, site = by_row(LOG, hours)
    data, design = exposures(con, utc_offset=hours), incr.Randomized(cluster=cluster)
    spec = incr.Spec(control="a", metrics=[BASKET], design=design)
    found = impact(data, spec)
    same(found, impact(units, spec, arm="arm", site_total=site))
    assert (found.first_day, found.last_day) == (START, date(2025, 3, 7))
    only = impact(data, control="a", metrics=[incr.mean("n")])
    same(
        only, impact(units, arm="arm", control="a", metrics=[incr.mean("n")], site_total=site["n"])
    )
    without_end = replace(data, end=None, observed_through="2025-03-07")
    same(impact(without_end, spec), found)


def test_a_trigger_chooses_units_and_moves_no_window(con):
    """Its rows count to the end of observation, and outcomes still start at exposure."""
    views = measure.occurred(measure.Events(con.table("views"), time="at"))
    fired = LOG.filter(pl.int_range(60) % 4 > 0)
    units, site = by_row(fired)
    spec = incr.Spec(control="a", metrics=[BASKET])
    shares = incr.Randomized(allocation={"a": 0.4, "b": 0.3, "c": 0.3})
    found = impact(exposures(con, trigger=views), spec, design=shares)
    same(found, impact(units, spec, arm="arm", site_total=site))
    assert "trigger_unaffected" in found.assumes
    assert found.sample_ratio.picked == dict(fired["arm"].value_counts().iter_rows())
    assert found.sample_ratio.finding == "consistent"
    spec = incr.Spec(control="a", metrics=[incr.mean("v")])
    two = exposures(con, "events", trigger=views)
    two = replace(two, table=con.table("log").filter(_.arm != "c"))
    # A result reads all days, so the totals differ; that a trigger chose its units must not.
    of_result = impact(incr.analyze(two, spec), site_total=1e6)
    assert of_result.assumes == found.assumes


def test_a_trigger_at_the_instant_of_exposure_counts(con):
    shown = measure.occurred(measure.Events(con.table("shown"), time="at"))
    spec = incr.Spec(control="a", metrics=[BASKET])
    same(impact(exposures(con, trigger=shown), spec), impact(exposures(con), spec))


def test_events_below_zero_outside_the_experiment_are_no_mistake(con):
    """The total is read, not given, so no note blames it."""
    lost = con.table("events").mutate(v=(_.id == "x").ifelse(-1e5, _.v))
    of = {"v": measure.total(measure.Events(lost, time="at"), "v")}
    found = impact(exposures(con, measures=of), control="a", metrics=[incr.mean("v")])
    assert found.rows[0].site_total < 0
    assert "site_total_too_small" not in {note.code for note in found.notes}


@pytest.mark.parametrize("cluster", [None, "shop"])
def test_a_ratio_has_the_same_units_and_days_in_both_totals(con, cluster):
    """The sessions end on the fourth, so both stop on the third: as if `end` said so."""
    events = con.table("events").filter(_.kind == "paid")
    short = events.filter(_["at"] < datetime(2025, 3, 5))
    of = {"v": measure.total(measure.Events(events, time="at"), "v"),
          "n": measure.count(measure.Events(short, time="at"))}  # fmt: skip
    design = incr.Randomized(cluster=cluster)
    spec = incr.Spec(control="a", metrics=[BASKET], design=design)
    found = impact(exposures(con, measures=of), spec)
    assert found.last_day == date(2025, 3, 3)
    same(found, impact(exposures(con, end="2025-03-03"), spec))


def test_a_total_reads_truth_values_and_passes_over_gaps_on_other_days(con):
    table = con.table("events").mutate(
        paid=_.kind == "paid", v=(_["at"] >= datetime(2025, 3, 1)).ifelse(_.v, None)
    )
    source = measure.Events(table, time="at")
    paid = {"where": _.kind == "paid"}
    of = {"v": measure.total(source, "v", **paid), "n": measure.total(source, "paid")}
    spec = incr.Spec(control="a", metrics=[BASKET])
    same(impact(exposures(con, measures=of), spec), impact(exposures(con), spec))


def test_an_events_table_without_a_row_has_no_day_that_is_over(con):
    empty = measure.Events(con.table("events").filter(_.v > 1e9), time="at")
    full = measure.Events(con.table("events"), time="at")
    metrics = (incr.mean("v"), incr.ratio("v", "n"), incr.ratio("n", "v"))
    # A day that the other table does not reach either has a note of its own to write.
    for other, through in ((empty, "2025-03-20"), (full, "2025-03-20"), (full, "2026-01-01")):
        measures = {"v": measure.total(empty, "v"), "n": measure.count(other)}
        data = exposures(con, measures=measures, observed_through=through)
        for metric in metrics:
            with pytest.raises(incr.IncrementError) as caught:
                impact(data, control="a", metrics=[metric])
            assert (caught.value.code, caught.value.field) == ("too_few_arms", "control")


def test_units_without_a_value_are_left_out_and_told(con):
    late = exposures(con, "events", observed_through="latest_event", end="2025-03-05")
    early = con.table("events").filter(_["at"] < datetime(2025, 3, 3))
    source = measure.Events(early, time="at")
    found = impact(replace(late, measures={"v": measure.total(source, "v")}), control="a",
                   metrics=[incr.mean("v")])  # fmt: skip
    assert found.rows[0].n_enrolled == 12  # the day of the last event may be a part of one
    note = next(note for note in found.notes if note.code == "units_left_out")
    assert note.details["left_out"] == {"a": 16, "b": 16, "c": 16}


# What cannot be answered


REASONS = {
    "no share of nothing": (([0, 2, 4], [3, 5, 7]), 9.0, "nonpositive_baseline", True),
    "nothing but rounding": (([0.1, 0.2, 0.3], [3.3, 3.5, 3.7]), 9.9, "nonpositive_baseline", True),
    "all the same": (([2, 2], [3, 3]), 40.0, "zero_variance", True),
    "one unit": (([1, 2, 3], [4]), 40.0, "too_few_units", False),
    "no value": (([1, 2, 3], [None, None]), 40.0, "no_values", False),
}


@pytest.mark.parametrize("name", REASONS)
def test_a_missing_number_has_its_reason(name):
    values, total, reason, has_gain = REASONS[name]
    metrics = [incr.mean("y", missing="skip")]
    found = impact(tiny(*values), metrics=metrics, site_total=total, **ASKED)
    row = found.rows[0]
    assert (row.reason, row.diff is not None, row.lift_lower) == (reason, has_gain, None)
    assert f"{reason}: " in repr(found)


def test_totals_without_a_spread_give_the_gain_without_its_error():
    table = {"metric": ["v"] * 2, "arm": ["a", "b"], "n": [50] * 2, "mean": [4.0, 5.0]}
    table = pl.DataFrame(table | {"sd": [2.0, None]})
    held = incr.Summary.from_stats(table, metrics=[incr.mean("v")])
    (row,) = impact(held, control="a", site_total=3e3).rows
    assert (row.reason, row.diff_lower) == ("unknown_spread", None)
    assert impact(held, control="a", site_total=3e3).parts[0].unit_diff_se is None
    assert (
        impact(tiny([1, 2, 3], [4]), metrics=[MEAN], site_total=4e1, **ASKED).parts[0].unit_diff_se
        is None
    )
    assert row.baseline == pytest.approx(3e3 - 50)


def test_only_the_arm_at_fault_goes_without_a_number():
    """The site's sessions under arm b would be below zero; and c's shops are larger than a's."""
    half = UNITS.with_columns(w=pl.when(arm="b").then(pl.col("w") * 0.01).otherwise("w"))
    total = {"y": 30_000.0, "w": 1_400.0}
    found = impact(half, metrics=[RATIO], site_total=total, **ASKED)
    assert [row.reason for row in found.rows] == ["nonpositive_site_denominator", None]
    larger = pl.concat([UNITS, UNITS.filter(pl.col("arm") == "c")])
    design = incr.Randomized(cluster="shop")
    found = impact(larger, metrics=[MEAN], site_total=1e5, design=design, **ASKED)
    assert [row.reason for row in found.rows] == [None, "uneven_clusters"]


@pytest.mark.parametrize("sizes", [(23, 19), (19, 23), (24, 20)])
def test_clusters_are_uneven_by_the_smaller_of_two(sizes):
    """23 is more than a fifth above 19, whichever arm has them; 24 is just a fifth above 20."""
    rows = [(arm, f"{arm}{k}", float(k)) for arm, size in zip("ab", sizes, strict=True)
            for k in range(5) for _unit in range(size)]  # fmt: skip
    data = pl.DataFrame(rows, schema=["arm", "shop", "y"], orient="row")
    design = incr.Randomized(cluster="shop")
    row = impact(data, metrics=[MEAN], site_total=1e4, design=design, **ASKED).rows[0]
    assert row.reason == ("uneven_clusters" if 19 in sizes else None)


CHOSEN = incr.Observational(adjust=["w"])
STORES = incr.Randomized(cluster="shop")
LOOKS = {
    "design": incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent"),
    "sequential": incr.Sequential(method="asymptotic", expected_units=600),
    "unit": "id",
    "exposed": "id",
}
REFUSED = {
    "looks": (LOOKS, "unsupported", "sequential"),
    "a conversion": ({"metrics": [incr.conversion("y")]}, "unsupported", "metric"),
    "a cap": ({"metrics": [incr.mean("y", cap=5.0)]}, "unsupported", "cap"),
    "units chose": ({"design": CHOSEN, "unit": "id"}, "unsupported", "design"),
    "segments": ({"by": "shop"}, "unsupported", "by"),
    "which metric": ({"metrics": [MEAN, RATIO]}, "missing_option", "metric"),
    "another metric": ({"metric": "z"}, "unknown_metric", "metric"),
    "no total": ({"site_total": None}, "missing_option", "site_total"),
    "one total of two": ({"metrics": [RATIO]}, "invalid_option", "site_total"),
    "an infinite total": ({"site_total": math.inf}, "out_of_range", "site_total"),
    "a level": ({"alpha": 1.0}, "out_of_range", "alpha"),
    "one shop in an arm": (
        {"design": STORES, "data": UNITS.with_columns(shop=pl.col("arm") + pl.col("w").eq(1))
         .filter(pl.col("shop") != "btrue")},
        "too_few_clusters",
        "cluster",
    ),
    "gaps in a clustered ratio": (
        {"design": STORES, "metrics": [incr.ratio("y", "w", missing="skip")], "site_total": SITE},
        "unsupported",
        "missing",
    ),
    "sums of a clustered ratio": (
        {"design": STORES, "metrics": [RATIO], "site_total": SITE,
         "data": incr.summarize(UNITS, metrics=[RATIO], design=STORES, **ASKED), "arm": None},
        "unsupported",
        "data",
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", REFUSED)
def test_a_refusal_says_what_is_at_fault(name):
    changed, code, field = REFUSED[name]
    given = {"data": UNITS, "metrics": [MEAN], "site_total": 3e4, **ASKED, **changed}
    with pytest.raises(incr.IncrementError) as refused:
        impact(**given)
    assert (refused.value.code, refused.value.field) == (code, field)
    assert refused.value.route


OF_RESULT = {
    "three arms": ({}, {}),
    "a ratio": ({"metrics": [RATIO]}, {"site_total": SITE}),
    "clusters": ({"design": STORES}, {}),
    "a covariate": ({"metrics": [incr.mean("y", covariate="w")]}, {}),
}


@pytest.mark.parametrize("name", OF_RESULT)
def test_a_result_that_lacks_what_is_needed_is_refused(name):
    changed, given = OF_RESULT[name]
    data = UNITS if name == "three arms" else UNITS.filter(pl.col("arm") != "c")
    result = incr.analyze(data, **{"metrics": [MEAN], **ASKED, **changed})
    with pytest.raises(incr.Unsupported) as refused:
        impact(result, **{"site_total": 3e4, **given})
    assert refused.value.field == "data" and "data=" in refused.value.route
    with pytest.raises(incr.InvalidArgument) as refused:
        impact(result, site_total=3e4, alpha=0.1)
    assert (refused.value.code, refused.value.field) == ("conflicting_option", "alpha")


def test_a_look_has_no_interval_for_the_site():
    """Its route may not lead to a call that is refused as well, nor promise a valid interval."""
    data = UNITS.filter(pl.col("arm") != "c")
    look = incr.analyze(data, metrics=[MEAN], **ASKED, **LOOKS)
    with pytest.raises(incr.Unsupported) as refused:
        impact(look, site_total=3e4)
    assert refused.value.field == "sequential"
    assert "without sequential=" in refused.value.route
    assert impact(data, look.spec.replace(sequential=None), site_total=3e4).rows[0].diff


def test_refusals_of_a_warehouse(con):
    events = measure.Events(con.table("events"), time="at")
    of = {
        "days": measure.total(events, "v", days=7),
        "largest": measure.max(events, "v"),
        "buyers": measure.total(events, "v", no_rows="missing"),
    }
    spec, mean = incr.Spec(control="a"), incr.mean
    cases = [
        *(((exposures(con, measures=of), name, {}), "unsupported", "measures") for name in of),
        ((exposures(con, observed_through="2025-03-06"), "v", {}), "conflicting_option",
         "observed_through"),
        ((exposures(con, "gaps"), "v", {}), "missing_values", "measures"),
        ((exposures(con), "at", {}), "unknown_column", "metrics"),
        ((exposures(con), "v", {"site_total": 5.0}), "conflicting_option", "site_total"),
    ]  # fmt: skip
    for (data, column, given), code, field in cases:
        with pytest.raises(incr.IncrementError) as refused:
            impact(data, spec, metrics=[mean(column)], **given)
        assert (refused.value.code, refused.value.field) == (code, field), column
