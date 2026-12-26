"""Sizing: values from R, what a size and a smallest lift promise, pilots, and refusals."""

import math
import pickle
import sys
from dataclasses import replace
from datetime import datetime
from types import ModuleType, SimpleNamespace

import ibis
import incr
import numpy as np
import polars as pl
import pytest
from incr import _units, cells
from incr.compare import compare
from incr.errors import InvalidArgument, InvalidData, OutOfRange, Unsupported
from incr.moments import bernoulli
from incr.planning import Baseline, Plan
from scipy import special, stats

SPEND = Baseline.mean(20.0, 20.0)
CLUSTERS = Baseline.mean(20.0, 20.0, cluster_size=10, icc=0.1, cluster_size_cv=0.5)
RATIO = Baseline.ratio(10.0, 4.0, 3.0, 1.0, 0.5)


# Values worked out in R at fifty digits (cases of the first pilot); `clusters` and `share` by hand
@pytest.mark.parametrize(
    ("baseline", "options", "n_treatment"),
    [
        (Baseline.mean(1.0, math.sqrt(2.0)), {"lift": 0.2}, 801),
        (RATIO, {"lift": 0.1}, 123),
        (SPEND, {"lift": -0.05}, 6289),
        (SPEND, {"lift": 0.05, "alternative": "greater"}, 4953),
        (SPEND, {"lift": -0.05, "alternative": "less"}, 4954),
        (SPEND, {"lift": 0.05, "power": 0.9}, 8418),
        (SPEND, {"lift": 0.05, "alpha": 0.01}, 9357),
        (SPEND, {"lift": 0.05, "allocation": {"control": 4, "treatment": 1}}, 3815),
        (Baseline.mean(20.0, 20.0, rho=0.6), {"lift": 0.05}, 4025),
        (Baseline.mean(20.0, 20.0, absorbed=0.36), {"lift": 0.05}, 4025),
        # The analysis withholds a lift this noisy below 417, though 316 have the power.
        (Baseline.mean(1.0, 10.0), {"lift": 4.0}, 417),
        (Baseline.conversion(0.1), {"lift": 0.05}, 57780),
    ],
)
def test_sizes(baseline, options, n_treatment):
    assert incr.sample_size(baseline, **options).n_treatment == n_treatment


@pytest.mark.parametrize(
    ("baseline", "options", "expected"),
    [
        (SPEND, {"lift": 0.05, "n_control": 5000}, 0.7048196552023839),
        (SPEND, {"lift": 0.05, "n_control": 6000, "n_treatment": 2000}, 0.4997290953045102),
        (Baseline.conversion(0.3), {"lift": 0.05, "n_control": 20_000}, 0.9014485651148488),
        (RATIO, {"lift": 0.1, "n_control": 100}, 0.7167916725229428),
    ],
)
def test_powers(baseline, options, expected):
    plan = incr.power(baseline, **options)
    assert plan.power == pytest.approx(expected, rel=1e-9)
    assert plan.n_total == plan.n_control + plan.n_treatment


@pytest.mark.parametrize(
    ("baseline", "options", "expected"),
    [
        (SPEND, {"n_control": 5000}, 0.05608029195215202),
        (SPEND, {"n_control": 5000, "alternative": "less"}, -0.04976729502653829),
        (SPEND, {"n_control": 6000, "n_treatment": 2000}, 0.07118216115711537),
        (Baseline.conversion(0.3), {"n_control": 20_000}, 0.04306050541159459),
        (RATIO, {"n_control": 100}, 0.1106527188673004),
    ],
)
def test_smallest_lifts(baseline, options, expected):
    assert incr.mde(baseline, **options).lift == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("baseline", "options"),
    [
        (SPEND, {"lift": 0.05}),
        (SPEND, {"lift": -0.07, "allocation": {"control": 0.3, "treatment": 0.7}}),
        (CLUSTERS, {"lift": 0.05, "alternative": "greater"}),
        (replace(SPEND, uptake=0.4, eligible=0.5), {"lift": 0.2}),
        (replace(CLUSTERS, eligible=0.4, clusters_eligible=0.8), {"lift": 0.1}),
        (Baseline.conversion(0.2, rho=0.5), {"lift": 0.1}),
    ],
)
def test_one_unit_fewer_is_not_enough(baseline, options):
    plan = incr.sample_size(baseline, **options, power=0.9)
    fewer = incr.power(baseline, **options, n_treatment=plan.n_treatment - 1)
    assert plan.power >= 0.9 > fewer.power
    shares = options.get("allocation", {"control": 1, "treatment": 1})
    assert plan.n_control == pytest.approx(
        plan.n_treatment * shares["control"] / shares["treatment"], abs=1.0
    )


def test_uptake_dilutes_the_lift_and_only_eligible_units_count():
    whole = incr.sample_size(SPEND, lift=0.05)
    assert incr.sample_size(replace(SPEND, uptake=0.5), lift=0.1) == replace(whole, lift=0.1)
    some = incr.sample_size(replace(SPEND, eligible=0.25), lift=0.05)
    assert abs(some.n_treatment - 4 * whole.n_treatment) <= 4
    assert (some.eligible_control, some.eligible_treatment) == (whole.n_control,) * 2
    clusters = incr.sample_size(CLUSTERS, lift=0.05)
    spread = replace(CLUSTERS, eligible=0.5, clusters_eligible=0.5)  # as large where any are
    assert abs(incr.sample_size(spread, lift=0.05).n_treatment - 2 * clusters.n_treatment) <= 20


def test_units_that_repeat_each_other_count_for_less():
    # Kish: 1 + ((1 + 0.5^2) 10 - 1) 0.1 = 2.15 times the variance of 400
    assert CLUSTERS.effective_variance == pytest.approx(860.0)
    needed = incr.sample_size(CLUSTERS, lift=0.05).n_treatment
    assert needed == pytest.approx(2.15 * incr.sample_size(SPEND, lift=0.05).n_treatment, rel=2e-3)


def test_a_size_says_when_the_error_set_it():
    noisy = Baseline.mean(1.0, 10.0)
    assert incr.sample_size(noisy, lift=4.0).set_by == "error"
    assert incr.power(noisy, lift=4.0, n_control=416).power > 0.8
    assert incr.sample_size(noisy, lift=0.4).set_by is None


def test_the_arm_left_out_is_rounded_up():
    shares = {"control": 0.3, "treatment": 0.7}
    one = incr.power(SPEND, lift=0.1, n_treatment=100, allocation=shares)
    other = incr.power(SPEND, lift=0.1, n_control=100, allocation=shares)
    assert (one.n_control, other.n_treatment) == (43, 234)


def test_a_smallest_lift_beside_a_margin_is_from_control():
    spec = incr.Spec(metrics=[incr.mean("y", better="higher", margin_lift=0.2)])
    baseline = replace(SPEND, uptake=0.5)
    plan = incr.mde(baseline, spec, n_control=5000)
    assert -0.4 < plan.lift < 0.0  # the margin is 0.4 among the half that take up
    at, nearer = (
        incr.power(baseline, spec, lift=lift, n_control=5000)
        for lift in (plan.lift, plan.lift - 1e-9)
    )
    assert at.power == plan.power >= 0.8 > nearer.power


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("baseline", [SPEND, CLUSTERS, RATIO, Baseline.conversion(0.2, rho=0.5)])
def test_a_smallest_lift_has_the_power_and_a_smaller_one_has_not(baseline, side):
    given = {"n_control": 900, "n_treatment": 600, "alternative": side}
    plan = incr.mde(baseline, power=0.7, **given)
    nearer = incr.power(baseline, lift=plan.lift * (1 - 1e-9), **given)
    assert incr.power(baseline, lift=plan.lift, **given).power == plan.power
    assert plan.power >= 0.7 > nearer.power
    assert (plan.lift < 0) == (side == "less")


@pytest.mark.parametrize(("alpha", "lift"), [(0.05, 0.4), (0.001, 0.9), (1e-6, 8.0)])
@pytest.mark.parametrize("clusters", [2, 3])
def test_few_clusters_use_the_t_distribution(clusters, alpha, lift):
    baseline = Baseline.mean(10.0, 1.0, cluster_size=5, icc=0.0)
    df, n = clusters - 1, clusters * 5
    plan = incr.power(baseline, lift=lift, n_control=n, alpha=alpha, alternative="greater")
    t, away = stats.t.isf(alpha, df), math.log1p(lift) * math.sqrt(n / 0.01)
    away /= math.sqrt(1.0 + 1.0 / (1.0 + lift) ** 2)
    if df == 1:  # by Owen's function
        across = away / math.hypot(1.0, t)
        expected = special.ndtr(across) - 2.0 * special.owens_t(across, t)
    else:
        part = t / math.sqrt(2.0 + t * t)
        expected = special.ndtr(away) - part * math.exp(-(away**2) / (2 + t * t)) * special.ndtr(
            away * part
        )
    assert plan.power == pytest.approx(expected, rel=1e-8)
    assert (plan.clusters_control, plan.clusters_treatment) == (clusters, clusters)


# Conversions decided from their counts


@pytest.mark.parametrize(
    ("side", "margin", "n_control", "n_treatment"),
    [("two-sided", None, 14, 11), ("less", 0.3, 12, 16), ("greater", None, 9, 13)],
)
def test_a_conversions_power_is_the_chance_that_the_analysis_rejects(
    side, margin, n_control, n_treatment
):
    role = {} if margin is None else {"margin_lift": margin, "better": "lower"}
    spec = incr.Spec(
        metrics=[incr.conversion("y", **role)], alternative=side if margin is None else "two-sided"
    )
    lift = 1.6 if side != "less" else -0.8
    test, expected = cells.Test(0.05, side, margin or 0.0), 0.0
    for x_c in range(n_control + 1):
        for x_t in range(n_treatment + 1):
            arms = bernoulli("y", n_control, x_c), bernoulli("y", n_treatment, x_t)
            if compare(cells.Key("y", "t"), "conversion", *arms).cut(test).rejected:
                chance = stats.binom.pmf(x_c, n_control, 0.35)
                expected += chance * stats.binom.pmf(x_t, n_treatment, 0.35 * (1 + lift))
    sizes = {"n_control": n_control, "n_treatment": n_treatment}
    plan = incr.power(Baseline.conversion(0.35), spec, lift=lift, **sizes)
    assert plan.power == pytest.approx(expected, abs=1e-9)
    assert plan.basis == "exact"


def test_a_conversion_is_sized_for_the_test_its_counts_will_get():
    rate = Baseline.conversion(0.1)
    plan = incr.sample_size(rate, lift=0.1)
    assert plan.n_treatment == 15_597
    assert plan.basis == "lower_bound" and plan.power <= plan.power_upper
    small = incr.sample_size(rate, lift=1.0)
    some = incr.sample_size(replace(rate, eligible=0.335), lift=1.0)
    assert some.eligible_treatment == pytest.approx(small.n_treatment, abs=3)
    fewer = incr.power(rate, lift=1.0, n_control=small.n_control - 1)
    assert small.power >= 0.8 > fewer.power


def test_a_conversions_smallest_lift_has_the_power():
    rate = Baseline.conversion(0.3)
    plan = incr.mde(rate, n_control=150)
    assert incr.power(rate, lift=plan.lift, n_control=150).power >= 0.8
    nearer = incr.power(rate, lift=plan.lift - 1e-6, n_control=150)
    assert nearer.power < 0.8


# With a spec


def test_a_metric_is_sized_for_its_role():
    spec = incr.Spec(
        control="c",
        design=incr.Randomized(allocation={"c": 0.5, "s": 0.2, "t": 0.3}),
        metrics=[
            incr.mean("a", role="primary", better="higher"),
            incr.mean("b", role="guardrail", better="higher", margin_lift=0.05),
            incr.mean("d", role="secondary"),
            incr.mean("e", role="secondary"),
            incr.mean("f"),
        ],
    )
    pair = {"control": 0.5, "treatment": 0.2}  # the smaller treatment arm
    for name, alpha in (("a", 0.025), ("d", 0.025), ("f", 0.05)):
        plan = incr.sample_size(SPEND, spec, metric=name, lift=0.04)
        alone = incr.sample_size(SPEND, lift=0.04, alpha=alpha, allocation=pair)
        assert plan == replace(alone, other_arms=(math.ceil(1.5 * alone.n_treatment),))
        assert plan.n_total == plan.n_control + plan.n_treatment + plan.other_arms[0]
        assert f"n_total={plan.n_total}" in repr(plan) and "other_arms=(" in repr(plan)
    guard = incr.sample_size(SPEND, spec, metric="b", lift=0.0)
    assert (guard.alpha, guard.alternative) == (0.05, "greater")
    # From -5% to 0 is as far as a lift of 1 / 0.95 - 1 from no margin, but for control's variance.
    z = special.ndtri(0.95) + special.ndtri(0.8)
    expected = (z / math.log(1 / 0.95)) ** 2 * (1 + 0.2 / 0.5)
    assert guard.n_treatment == math.ceil(expected)
    assert incr.mde(SPEND, spec, metric="b", n_control=2000).lift > -0.05


def test_a_unit_answers_for_its_own_baseline(monkeypatch):
    unit = ModuleType("unit_of_a_test")

    def solve(request):
        asked = request.diff, request.cycles, request.test.level
        return request.question, *asked, *request.baseline.answer

    def baseline(data, metric, spec):
        answer = data, metric.name, spec.design.kind
        return SimpleNamespace(kind="staggered", answer=answer, treatments=("s", "t"))

    unit.solve, unit.baseline = solve, baseline
    monkeypatch.setitem(sys.modules, "unit_of_a_test", unit)
    monkeypatch.setitem(_units.UNITS, "staggered", "unit_of_a_test")
    design = SimpleNamespace(kind="staggered")
    found = Baseline.from_data("table", incr.mean("y"), design=design)
    diffs, own = {"s": 1.0, "t": 2.0}, ("table", "y", "staggered")
    assert incr.sample_size(found, diff=diffs, cycles=[4, 8]) == ("size", diffs, [4, 8], 0.05, *own)
    spec = incr.Spec(metrics=[incr.mean("y", role="primary")])
    assert incr.power(found, spec, diff=2.0) == ("power", 2.0, None, 0.025, *own)
    with pytest.raises(Unsupported, match="units="):
        incr.mde(found, n_control=10)


# From data


@pytest.fixture(scope="module")
def pilot():
    rng = np.random.default_rng(5)
    n = 400
    before = rng.normal(5.0, 2.0, n)
    store = np.sort(rng.integers(0, 40, n))
    return pl.DataFrame(
        {
            "arm": np.where(store % 2, "control", np.where(store % 4, "a", "b")),
            "y": before + rng.normal(4.0, 2.0, n) + rng.normal(0.0, 1.0, 40)[store],
            "w": rng.integers(1, 5, n),
            "x": before,
            "won": rng.random(n) < 0.3,
            "store": store,
        }
    )


def raised(variance, df):
    return variance * df / stats.chi2.isf(0.8, df)


def test_a_baseline_from_past_units(pilot):
    y, x, w = (pilot[name].to_numpy() for name in "yxw")
    found = Baseline.from_data(pilot, incr.mean("y", covariate="x"))
    assert found.average == pytest.approx(y.mean())
    assert found.variance == pytest.approx(raised(y.var(ddof=1), 399))
    assert abs(found.rho) == pytest.approx(np.corrcoef(y, x)[0, 1])
    ratio = Baseline.from_data(pilot, incr.ratio("y", "w"))
    residual = (y - y.mean() / w.mean() * w) / w.mean()
    assert ratio.average == pytest.approx(y.mean() / w.mean())
    assert ratio.variance == pytest.approx(raised(residual.var(ddof=1), 399))
    assert Baseline.from_data(pilot, incr.conversion("won")).kind == "conversion"


def test_a_baseline_from_an_experiment_is_its_control_arm(pilot):
    metric = incr.mean("y", covariate="x")
    arms = {"arm": "arm", "control": "control"}
    found = Baseline.from_data(pilot, metric, **arms)
    held = {arm: pilot.filter(pl.col("arm") == arm) for arm in ("control", "a", "b")}
    top = sum(np.cov(one["y"], one["x"])[0, 1] / len(one) for one in held.values())
    slope = top / sum(one["x"].var() / len(one) for one in held.values())  # of every arm
    y, x = held["control"]["y"].to_numpy(), held["control"]["x"].to_numpy()
    left = (y - slope * x).var(ddof=1) / y.var(ddof=1)
    assert found.average == pytest.approx(y.mean())
    assert found.rho == pytest.approx(math.sqrt(1 - left))
    summary = incr.summarize(pilot, metrics=[metric], **arms)
    tables = [pilot.sample(fraction=1.0, shuffle=True, seed=3), pilot.to_pandas(), pilot.to_arrow()]
    for data in (*tables, summary):
        assert Baseline.from_data(data, metric, **arms) == found


@pytest.mark.filterwarnings("ignore:fetch_arrow_table:DeprecationWarning")  # from Ibis
@pytest.mark.parametrize(
    ("metric", "options"),
    [
        (incr.mean("y"), {}),
        (incr.mean("y", covariate="x"), {"arm": "arm", "control": "control"}),
        (incr.ratio("y", "w"), {"arm": "arm", "control": "a"}),
        (incr.conversion("won"), {}),
        (incr.quantile("y", 0.5), {"arm": "arm", "control": "b"}),
        (incr.quantile("y", 0.5), {}),
        (incr.mean("y"), {"design": incr.Randomized(cluster="store")}),
        (
            incr.mean("y"),
            {"arm": "two", "control": "no", "design": incr.Encouragement(uptake="took")},
        ),
    ],
)
def test_a_table_in_a_warehouse_gives_the_baseline_of_its_rows(metric, options, pilot):
    row = pl.int_range(pl.len())
    pilot = pilot.with_columns(
        two=pl.when(row % 2 == 0).then(pl.lit("yes")).otherwise(pl.lit("no")), took=row % 4 != 1
    )
    stored = ibis.duckdb.connect().create_table("pilot", pilot.to_arrow())
    found = Baseline.from_data(stored, metric, **options)
    expected = Baseline.from_data(pilot, metric, **options)
    lift = {"n_control": 5000}
    assert incr.mde(found, **lift).lift == pytest.approx(incr.mde(expected, **lift).lift, rel=1e-9)
    assert found.eligible == expected.eligible == 1.0


@pytest.mark.filterwarnings("ignore:fetch_arrow_table:DeprecationWarning")  # from Ibis
def test_a_log_with_a_trigger_gives_the_baseline_of_the_units_it_picks(pilot):
    """Sizes count assigned units; what is measured is those whose trigger fired."""
    units = pilot.with_columns(
        id=pl.int_range(pl.len()),
        shop=pl.format("{}{}", "arm", "store"),
        seen=pl.int_range(pl.len()) % 5 < 2,
        at=datetime(2025, 3, 1),
    )
    some = units.filter("seen")
    con = ibis.duckdb.connect()
    log = con.create_table("log", units.select("id", "arm", "shop", "at").to_arrow())
    other = pl.DataFrame({"id": [-1], "y": [0.0], "ts": [datetime(2025, 3, 9)]})  # the last day
    shown = pl.concat([some.select("id", ts=datetime(2025, 3, 2)), other.drop("y")])
    paid = pl.concat([some.select("id", "y", ts=datetime(2025, 3, 3)), other])
    shown = con.create_table("shown", shown.to_arrow())
    paid = con.create_table("paid", paid.to_arrow())
    data = incr.Exposures(
        log,
        unit="id",
        arm="arm",
        exposed="at",
        start="2025-03-01",
        observed_through="2025-03-09",
        measures={"y": incr.measure.total(incr.measure.Events(paid, time="ts"), "y")},
        trigger=incr.measure.occurred(incr.measure.Events(shown, time="ts")),
    )
    mean, median, by_shop = incr.mean("y"), incr.quantile("y", 0.5), incr.Randomized(cluster="shop")
    control, picked = (one.filter(arm="control") for one in (units, some))
    share = len(picked) / len(control)
    for metric, design in ((mean, None), (median, None), (mean, by_shop)):
        found = Baseline.from_data(data, metric, control="control", design=design)
        alone = Baseline.from_data(some, metric, arm="arm", control="control", design=design)
        assert found.eligible == pytest.approx(share)
        assigned, analysed = (incr.sample_size(one, lift=0.5).n_control for one in (found, alone))
        assert assigned * share == pytest.approx(analysed, abs=2)
    shops, picked_in = control["shop"].n_unique(), picked["shop"].n_unique()
    assert (found.cluster_size, found.clusters_eligible) == pytest.approx(
        (len(control) / shops, picked_in / shops)
    )
    given = {"control": "control"}
    summary = incr.summarize(data, metrics=[mean], **given)
    assert Baseline.from_data(summary, mean, **given) == Baseline.from_data(data, mean, **given)


def test_a_baseline_from_clusters(pilot):
    design = incr.Randomized(cluster="store")
    found = Baseline.from_data(pilot, incr.mean("y"), design=design)
    groups = [one["y"].to_numpy() for _, one in pilot.group_by("store")]
    sizes, k = np.array([len(one) for one in groups]), len(groups)
    f = stats.f_oneway(*groups).statistic  # the two mean squares, one over the other
    typical = (400 - (sizes**2).sum() / 400) / (k - 1)
    assert found.icc == pytest.approx((f - 1) / (f - 1 + typical))
    assert found.cluster_size == pytest.approx(sizes.mean())
    assert found.cluster_size_cv == pytest.approx(sizes.std() / sizes.mean())
    assert found.variance == pytest.approx(raised(pilot["y"].var(), k - 1))
    far = pilot.with_columns(y=pl.col("y") + 1e8)
    moved = Baseline.from_data(far, incr.mean("y"), design=design)
    assert (moved.icc, moved.variance) == pytest.approx((found.icc, found.variance), rel=1e-6)


@pytest.mark.parametrize(("stores", "codes"), [(13, ["small_pilot"]), (30, [])])
def test_a_plan_from_few_clusters_says_how_far_off_it_can_be(stores, codes):
    rng = np.random.default_rng(4)
    store = np.repeat(np.arange(stores), 40)
    y = 20.0 + rng.normal(0.0, 3.0, stores)[store] + rng.normal(0.0, 8.0, len(store))
    pilot = pl.DataFrame({"store": store, "y": y})
    found = Baseline.from_data(pilot, incr.mean("y"), design=incr.Randomized(cluster="store"))
    assert f"sd={math.sqrt(found.variance):.6g} ({y.std(ddof=1):.6g} measured)" in repr(found)
    plan = incr.sample_size(found, lift=0.1)
    assert [note.code for note in plan.notes] == codes
    if codes:  # the variance is planned as its upper bound at 80%
        details, at = plan.notes[0].details, stats.chi2(stores - 1).ppf
        ends = at(0.2) / at(0.9), at(0.2) / at(0.1)
        assert (details["least"], details["most"]) == pytest.approx(ends)


def test_uptake_is_what_the_encouragement_adds():
    table = pl.DataFrame(
        {
            "arm": ["c"] * 10 + ["t"] * 20,
            "took": [1] * 2 + [0] * 8 + [1] * 14 + [0] * 6,
            "y": [1.0, 2.0] * 15,
        }
    )
    design = incr.Encouragement(uptake="took")
    found = Baseline.from_data(table, incr.mean("y"), arm="arm", control="c", design=design)
    assert found.uptake == pytest.approx(0.5)


# Refusals

RATE = Baseline.conversion(0.8)
TABLE = pl.DataFrame(
    {"y": [1.0, 2.0, 4.0], "same": [1.0] * 3, "g": [1, 2, 3], "x": [2.0, 4.0, 8.0]}
)
SPEC = incr.Spec(metrics=[incr.mean("y"), incr.mean("z", margin_diff=1.0, better="higher")])
STORES = incr.Randomized(cluster="g")


def size(baseline=SPEND, *spec, lift=0.05, **options):
    return incr.sample_size(baseline, *spec, lift=lift, **options)


@pytest.mark.parametrize(
    ("call", "error", "field", "route"),
    [
        (lambda: Baseline.mean(-1.0, 1.0), OutOfRange, "mean", "mean="),
        (lambda: Baseline.mean(1.0, 0.0), OutOfRange, "sd", "sd="),
        (lambda: Baseline.conversion(1.0), OutOfRange, "rate", "rate="),
        (lambda: Baseline.ratio(1.0, 0.0, 1.0, 1.0, 0.0), OutOfRange, "denominator_mean", "="),
        (lambda: Baseline.ratio(1.0, 1.0, 1.0, 1.0, 1.0), OutOfRange, "correlation", "below 1"),
        (lambda: Baseline.mean(1.0, 1.0, rho=1.0), OutOfRange, "rho", "below 1"),
        (lambda: Baseline.mean(1.0, 1.0, uptake=0.0), OutOfRange, "uptake", "above 0"),
        (lambda: Baseline.mean(1.0, 1.0, icc=0.1), InvalidArgument, "cluster_size", "without icc="),
        (lambda: replace(CLUSTERS, rho=0.5), Unsupported, "rho", "without rho="),
        (lambda: replace(CLUSTERS, eligible=0.5), Unsupported, "eligible", "from_data"),
        (lambda: Baseline.mean(1.0, 1.0, sigma=2.0), InvalidArgument, "sigma", "without sigma="),
        (lambda: size(lift=-1.0), OutOfRange, "lift", "above -1"),
        (lambda: size(lift=0.0), InvalidArgument, "lift", "other than 0"),
        (lambda: size(alternative="less"), InvalidArgument, "lift", "below 0"),
        (lambda: size(RATE, lift=0.2500001), OutOfRange, "lift", "at most 0.25"),
        (lambda: size(lift=None), InvalidArgument, "lift", "lift="),
        (lambda: size(diff=2.0), InvalidArgument, "lift", "without diff="),
        (lambda: size(lift=None, diff=-20.0), OutOfRange, "diff", "above -20"),
        (lambda: size(allocation={"a": 1, "b": 1}), InvalidArgument, "allocation", "'control'"),
        (lambda: size(SPEND, SPEC), InvalidArgument, "metric", "'y'"),
        (lambda: size(SPEND, SPEC, metric="q"), InvalidArgument, "metric", "'y'"),
        (lambda: size(SPEND, SPEC, metric="z"), Unsupported, "margin_diff", "margin_lift=0.05"),
        (lambda: size(replace(SPEND, rho=0.5), SPEC, metric="y"), InvalidArgument, "rho", "covar"),
        (lambda: size(CLUSTERS, SPEC, metric="y"), InvalidArgument, "cluster_size", "Randomized"),
        (lambda: size(SPEND, SPEC.replace(by="k"), metric="y"), Unsupported, "by", "replace(by="),
        (lambda: size(cycles=4), Unsupported, "cycles", "n_control="),
        (lambda: incr.power(SPEND, lift=0.1), InvalidArgument, "n_control", "n_control="),
        (lambda: incr.power(SPEND, lift=0.1, n_control=1), OutOfRange, "n_control", "n_control=2"),
        (
            lambda: Baseline.from_data(
                pl.DataFrame({"y": [1.0, 2.0]}),
                incr.mean("y"),
                design=incr.Randomized(allocation={"a": 1, "b": 1}),
            ),
            InvalidArgument,
            "arm",
            "and control=",
        ),
        (lambda: incr.power(CLUSTERS, lift=0.1, n_control=9), InvalidData, "n_control", "clusters"),
        (lambda: incr.mde(RATE, n_control=8), OutOfRange, "power", "larger n_control="),
        (lambda: incr.mde(SPEND, n_control=50, power=0.05), OutOfRange, "power", "above 0.05"),
        (lambda: Baseline.from_data(TABLE, incr.mean("same")), OutOfRange, "data", "incr.Basel"),
        (
            lambda: Baseline.from_data(TABLE, incr.mean("y", covariate="same")),
            OutOfRange,
            "covariate",
            "typed",
        ),
        (
            lambda: Baseline.from_data(TABLE, incr.mean("y", covariate="x")),
            OutOfRange,
            "covariate",
            "typed",
        ),
        (
            lambda: Baseline.from_data(TABLE, incr.mean("y"), design=STORES),
            OutOfRange,
            "cluster",
            "typed",
        ),
    ],
)
def test_refusals_name_the_field_and_a_way_on(call, error, field, route):
    with pytest.raises(error) as raised_:
        call()
    copy = pickle.loads(pickle.dumps(raised_.value))
    assert (type(copy), copy.field, copy.route) == (error, field, raised_.value.route)
    assert route in copy.route


def test_a_rate_may_reach_one_and_a_plan_prints_as_one_line():
    assert size(RATE, lift=0.25).power >= 0.8
    text = repr(incr.power(SPEND, lift=0.02, n_control=25_000))
    assert text == (
        "Plan(n_control=25000, n_treatment=25000, n_total=50000, lift=0.02 (+2%), power=0.6087, "
        "alpha=0.05, alternative='two-sided')"
    )
    assert "lift=5.0 (+500%)" in repr(size(lift=5))  # typed for 5%
    assert isinstance(size(), Plan)


def test_an_effect_can_be_given_in_the_metrics_units():
    assert incr.sample_size(SPEND, diff=-1.0) == incr.sample_size(SPEND, lift=-0.05)
    assert incr.power(SPEND, diff=0.5, n_control=900) == incr.power(
        SPEND, lift=0.025, n_control=900
    )
    for percent in range(1, 100):  # up to a rate of 1 exactly, however the quotient rounds
        rate = Baseline.conversion(percent / 100)
        assert incr.power(rate, diff=(100 - percent) / 100, n_control=30).power <= 1.0


def test_a_baseline_prints_what_a_user_would_type():
    assert repr(Baseline.mean(16.692, 16.97, rho=0.5)) == "Baseline(mean=16.692, sd=16.97, rho=0.5)"
    assert repr(Baseline.conversion(0.0012)) == "Baseline(rate=0.0012)"
    assert "icc=0.1, cluster_size_cv=0.5" in repr(CLUSTERS)
    raised_rate = Baseline.from_data(pl.DataFrame({"won": [0, 1, 0, 0]}), incr.conversion("won"))
    assert repr(raised_rate).startswith("Baseline(rate=0.25, sd=")
