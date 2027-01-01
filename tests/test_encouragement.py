"""An encouragement's three effects, against formulas on the units themselves and against the plain
comparison of the same units.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr

RNG = np.random.default_rng(5)
WHY = "an unopened email changes nothing"
CLICKED = incr.Encouragement(uptake="clicked", exclusion=WHY)
SPEND = incr.mean("spend")


def drawn(n=1200, always=0.1, moved=0.4, effect=2.0, arms=("a", "t")):
    """Units of which some always take up, some only when encouraged; taking up adds `effect`."""
    arm, kind = np.array(arms)[np.arange(n) % len(arms)], RNG.random(n)
    took = (kind < always) | ((kind < always + moved) & (arm != "a"))
    before = RNG.normal(0.0, 1.0, n)
    spend = 5.0 + effect * took + (kind < always) + before + RNG.normal(0.0, 1.0, n)
    return pl.DataFrame(
        {
            "user": np.arange(n),
            "variant": arm,
            "clicked": took,
            "spend": spend,
            "items": RNG.integers(1, 5, n),
            "bought": RNG.random(n) < 0.3 + 0.2 * took,
            "before": before,
            "eager": (kind < always + moved) + RNG.normal(0.0, 0.1, n),
            "shop": np.arange(n) // 24 * 2 + (arm != "a"),
            "country": np.where(RNG.random(n) < 0.5, "eu", "us"),
        }
    )


TABLE = drawn()


def analyze(data=TABLE, metric=SPEND, design=CLICKED, **given):
    metrics = metric if isinstance(metric, list) else [metric]
    names = {} if isinstance(data, incr.Summary) else {"arm": "variant", "unit": "user"}
    return incr.analyze(data, metrics=metrics, control="a", design=design, **names, **given)


def close(value, rel=1e-9):
    return pytest.approx(value, rel=rel, abs=1e-12)


def same(one, other, rel=1e-9):
    """Two results with the same rows, whatever their notes."""
    frames = [found.to_frame(detail="full", backend="polars") for found in (one, other)]
    assert frames[0].columns == frames[1].columns and frames[0].height == frames[1].height
    for name in frames[0].columns:
        left, right = (frame[name].to_list() for frame in frames)
        if frames[0][name].dtype == pl.Float64:
            left, right = ([np.nan if x is None else x for x in side] for side in (left, right))
            assert left == pytest.approx(right, rel=rel, abs=1e-12, nan_ok=True), name
        else:
            assert left == right, name


def codes(result):
    return {note.code for note in result.notes}


def split(name, data=TABLE):
    """A column's values in control and in treatment."""
    return [data.filter(variant=arm)[name].to_numpy().astype(float) for arm in ("a", "t")]


def normal(effect, point, se, confidence=0.95):
    assert (effect.point, effect.se, effect.df) == (close(point), close(se), None)
    ends = stats.norm.interval(confidence, point, se)
    assert (effect.lower, effect.upper) == close(ends)


class Shown:
    """One scale of a row."""

    def __init__(self, row, scale):
        self.point, self.lower, self.upper, self.se, self.df = (
            getattr(row, name)
            for name in (scale, f"{scale}_lower", f"{scale}_upper", f"{scale}_se", "df")
        )


def error(*arms):
    """The error of a difference of means."""
    return sum(np.var(arm, ddof=1) / len(arm) for arm in arms) ** 0.5


# The numbers, by formulas on the units


@pytest.mark.parametrize("metric", [SPEND, incr.conversion("bought", method="exact")])
def test_the_effect_on_takers_is_the_effect_of_assignment_over_that_on_uptake(metric):
    y, d = split(metric.outcome), split("clicked")
    result = analyze(metric=metric)
    gain = d[1].mean() - d[0].mean()
    effect = (y[1].mean() - y[0].mean()) / gain
    left = [one - effect * took for one, took in zip(y, d, strict=True)]
    late = result.row(estimand="late")
    normal(Shown(late, "diff"), effect, error(*left) / gain)
    assert late.p_value == close(2 * stats.norm.sf(abs(late.diff / late.diff_se)))
    assert (late.first_stage, late.first_stage_z) == close((gain, gain / error(*d)))
    # The two means of the people moved, and their ratio on the log scale.
    without = [one * (1 - took) for one, took in zip(y, d, strict=True)]
    beside = [one * took for one, took in zip(y, d, strict=True)]
    base = without[0].mean() - without[1].mean()
    top = beside[1].mean() - beside[0].mean()
    assert (late.control, late.treatment) == close((base / gain, top / gain))
    assert late.treatment - late.control == close(late.diff)
    parts = [a / base + b / top for a, b in zip(without, beside, strict=True)]
    ends = np.exp(stats.norm.interval(0.95, np.log(top / base), error(*parts))) - 1
    assert (late.lift, late.lift_lower, late.lift_upper) == close((top / base - 1, *ends))


def test_one_segment_past_the_floats_costs_only_its_own_rows():
    here = pl.col("country") == "eu"
    far = TABLE.with_columns(
        spend=pl.when(here).then(pl.col("spend") * 1e152).otherwise("spend"),
        before=pl.when(here).then(pl.col("before") * 1e-160).otherwise("before"),
    )
    metric = incr.mean("spend", covariate="before")
    one, other = (analyze(data, metric, by="country") for data in (far, TABLE))
    for estimand in ("itt", "late"):
        assert (
            one.row(metric="spend", segment="eu", estimand=estimand).reason == "not_representable"
        )
        keys = {"metric": "spend", "segment": "us", "estimand": estimand}
        assert one.row(**keys) == other.row(**keys)


@pytest.mark.parametrize("cluster", [None, "shop"])
def test_the_effect_of_assignment_is_the_plain_comparison(cluster):
    metrics = [SPEND, incr.ratio("spend", "items", name="price"), incr.conversion("bought")]
    found = analyze(metric=metrics, design=incr.Encouragement(uptake="clicked", cluster=cluster))
    plain = analyze(metric=metrics, design=incr.Randomized(cluster=cluster))
    for row in plain.rows:
        mine = found.row(metric=row.metric, estimand="itt")
        assert (mine.lift, mine.lift_lower, mine.p_value) == (row.lift, row.lift_lower, row.p_value)


def test_a_later_window_beside_encouragement_is_refused_by_its_band():
    with pytest.raises(incr.Unsupported) as raised:
        analyze(metric=incr.mean("spend", band=(7, 14)))
    assert (raised.value.field, raised.value.value) == ("band", 7)
    assert "without band=" in raised.value.route


def test_a_covariate_adjusts_the_outcome_and_not_uptake():
    y, d, x = split("spend"), split("clicked"), split("before")
    cov = [np.cov(a, b) / len(a) for a, b in zip(y, x, strict=True)]
    slope = sum(c[0, 1] for c in cov) / sum(c[1, 1] for c in cov)
    gain = d[1].mean() - d[0].mean()
    adjusted = [a - slope * b for a, b in zip(y, x, strict=True)]
    effect = (adjusted[1].mean() - adjusted[0].mean()) / gain
    left = [a - effect * b for a, b in zip(adjusted, d, strict=True)]
    metric = incr.mean("spend", covariate="before")
    result = analyze(metric=metric)
    late, itt = result.row(estimand="late"), result.row(estimand="itt")
    normal(Shown(late, "diff"), effect, error(*left) / gain)
    assert late.diff * late.first_stage == close(itt.diff)
    assert (late.lift, late.control, late.reason) == (None, None, "unsupported_construction")
    assert "covariate_widens" not in codes(result)
    assert "covariate_widens" in codes(analyze(metric=incr.mean("spend", covariate="eager")))
    barely = incr.Encouragement(
        uptake="clicked", exclusion=WHY, min_first_stage_z=late.first_stage_z - 1.0
    )
    assert "near_weak_first_stage" in codes(analyze(metric=metric, design=barely))
    for change, reason in ((None, "missing_covariate"), (4.1, "constant_covariate")):
        lacking = TABLE.with_columns(before=pl.lit(change, dtype=pl.Float64))
        filled = incr.mean("spend", covariate="before", covariate_missing="mean")
        assert analyze(lacking, filled).row(estimand="late").reason == reason


def test_the_effect_on_takers_is_tested_as_that_of_assignment_but_against_no_effect():
    second = incr.mean("spend", role="secondary", better="higher")
    guard = incr.mean("spend", name="g", role="guardrail", better="higher", margin_diff=9.0)
    result = analyze(metric=[second, guard], alternative="greater")
    itt, late = (result.row(metric="spend", estimand=word) for word in ("itt", "late"))
    assert (itt.selected, itt.family_size, late.selected) == (True, 1, None)
    assert late.diff_upper is None and late.reason == "one_sided"
    assert late.confidence == close(itt.confidence) == close(0.95)
    assert late.diff_lower == close(late.diff - stats.norm.isf(0.05) * late.diff_se)
    itt, late = (result.row(metric="g", estimand=word) for word in ("itt", "late"))
    assert (itt.finding, late.finding) == ("no_worse", "better")
    assert late.p_value == close(stats.norm.sf(late.diff / late.diff_se))


def test_whole_clusters_have_the_error_of_their_totals():
    design = incr.Encouragement(uptake="clicked", exclusion=WHY, cluster="shop")
    uneven = TABLE.filter(pl.col("user") % 101 < pl.col("shop") * 3)
    result = analyze(uneven, design=design)
    totals = uneven.group_by("variant", "shop").agg(
        pl.col("spend", "clicked").sum(), size=pl.len().cast(float)
    )
    assert totals["size"].n_unique() > 3
    y, d, size = (split(name, totals) for name in ("spend", "clicked", "size"))
    rates = [a.sum() / m.sum() for a, m in zip(d, size, strict=True)]
    means = [a.sum() / m.sum() for a, m in zip(y, size, strict=True)]
    gain = rates[1] - rates[0]
    effect = (means[1] - means[0]) / gain
    own = [(b - r * m) / m.mean() for b, r, m in zip(d, rates, size, strict=True)]
    left = [
        ((a - v * m) / m.mean() - effect * u) / gain
        for a, v, m, u in zip(y, means, size, own, strict=True)
    ]
    for estimand, point, parts in (("uptake", gain, own), ("late", effect, left)):
        row = result.row(estimand=estimand)
        test = stats.ttest_ind(parts[1], parts[0], equal_var=False)
        assert (row.diff, row.diff_se, row.df) == close((point, error(*parts), test.df))
        assert row.diff_lower == close(stats.t.interval(0.95, test.df, point, error(*parts))[0])
        assert (row.n_control, row.clusters_control) == (size[0].sum(), len(size[0]))
        assert (row.lift, row.reason) == (None, "unsupported_construction")


def test_uptake_is_a_difference_of_rates_and_a_lift_where_control_took_up():
    d = split("clicked")
    row = analyze().row(estimand="uptake")
    test = stats.ttest_ind(d[1], d[0], equal_var=False)
    ends = test.confidence_interval()
    assert (row.control, row.treatment, row.scale) == (d[0].mean(), d[1].mean(), "diff")
    assert (row.diff, row.diff_lower, row.diff_upper) == close((row.treatment - row.control, *ends))
    assert (row.p_value, row.lift) == close((test.pvalue, d[1].mean() / d[0].mean() - 1))
    assert (row.metric, row.finding, row.role) == (None, "higher", None)
    nobody = drawn(always=0.0)
    result = analyze(nobody)
    d, row = split("clicked", nobody), result.row(estimand="uptake")
    normal(Shown(row, "diff"), d[1].mean(), error(*d))
    assert (row.control, row.lift, row.reason) == (0.0, None, "nonpositive_mean")
    assert [n.arm for n in result.notes if n.code == "no_uptake_in_control"] == ["t"]


def test_clusters_without_uptake_in_control_leave_the_error_to_the_other_arm():
    few = drawn(n=240, always=0.0).with_columns(pl.col("clicked") & (pl.col("user") % 7 > 1))
    rows = analyze(few, design=incr.Encouragement(uptake="clicked", exclusion=WHY, cluster="shop"))
    uptake, late = (rows.row(estimand=word) for word in ("uptake", "late"))
    shares = few.filter(variant="t").group_by("shop").agg(pl.col("clicked").mean())["clicked"]
    se = shares.std() / len(shares) ** 0.5
    assert (uptake.diff, uptake.se, uptake.df) == close((shares.mean(), se, len(shares) - 1))
    ends = stats.t.interval(0.95, len(shares) - 1, shares.mean(), se)
    assert (uptake.diff_lower, uptake.diff_upper) == close(ends)
    assert late.df is not None


# When the effect on takers may be shown


def with_uptake(control, treatment, n=1000):
    """A table with so many takers in each arm."""
    took = np.concatenate([np.arange(n) < control, np.arange(n) < treatment])
    spend = np.tile(np.arange(n) % 7, 2) + 3.0 * took
    names = {"user": np.arange(2 * n), "variant": np.repeat(["a", "t"], n)}
    return pl.DataFrame(names | {"clicked": took, "spend": spend})


def test_the_effect_on_takers_needs_uptake_to_have_moved():
    z = analyze(with_uptake(300, 390)).row(estimand="late").first_stage_z
    for least, reason, noted in (
        (z - 2.1, None, False),
        (z - 1.9, None, True),
        (z, None, True),
        (np.nextafter(z, 9), "weak_first_stage", False),
    ):
        design = incr.Encouragement(uptake="clicked", exclusion=WHY, min_first_stage_z=least)
        result = analyze(with_uptake(300, 390), design=design)
        row = result.row(estimand="late")
        assert (row.effect is None) == (reason is not None) and (not reason or row.reason == reason)
        assert ("near_weak_first_stage" in codes(result)) == noted
        assert (row.first_stage, row.n_control) == (close(0.09), 1000)
        for note in result.notes:
            assert note.code != "near_weak_first_stage" or "'itt'" in note.message
    for control, reason in ((310, "weak_first_stage"), (500, "negative_first_stage")):
        row = analyze(with_uptake(control, 300)).row(estimand="late")
        assert (row.reason, row.finding) == (reason, "unavailable")
    assert analyze(with_uptake(300, 300)).row(estimand="itt").finding == "inconclusive"


def test_uptake_without_noise_is_a_point_and_passes_any_gate(tmp_path):
    result = analyze(with_uptake(0, 1000))
    uptake, late = result.row(estimand="uptake"), result.row(estimand="late")
    assert (uptake.effect, uptake.effect_lower, uptake.p_value) == (1.0, None, None)
    assert uptake.reason == "zero_variance"
    assert (late.first_stage_z, late.first_stage_se, late.reason) == (None, 0.0, None)
    assert late.effect == close(result.row(estimand="itt").diff)
    result.save(tmp_path / "result.json")
    assert incr.load(tmp_path / "result.json").rows == result.rows


def test_without_a_word_on_exclusion_there_is_no_effect_on_takers():
    metric = incr.mean("spend", role="primary", better="higher")
    shares = {"allocation": {"a": 1, "t": 1}, "scheme": "independent"}
    weak = with_uptake(300, 310).with_columns(spend=pl.col("spend") + (pl.col("variant") == "t"))
    asked = incr.Encouragement(uptake="clicked", exclusion=WHY, **shares)
    declined = incr.Encouragement(uptake="clicked", **shares)
    result = analyze(weak, metric, declined)
    assert [row.estimand for row in result.rows] == ["uptake", "itt"]
    (note,) = (note for note in result.notes if note.code == "late_needs_exclusion")
    assert "exclusion=" in note.message
    # A primary is judged on both effects, so on the one of assignment alone without the other.
    assert result.decision.verdict == "pass"
    assert analyze(weak, metric, asked).decision.reasons == ("primary_unavailable",)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"spend": 0.1 + 0.7 * pl.col("clicked")}, "zero_variance"),
        ({"spend": pl.col("spend") - 9.0 * pl.col("clicked")}, "nonpositive_mean"),
        ({"spend": 0.05 + pl.col("spend") - 5.0 - 2.0 * pl.col("clicked")}, "unreliable_lift"),
    ],
)
def test_the_lift_on_takers_is_withheld_with_a_reason(change, reason):
    row = analyze(TABLE.with_columns(**change)).row(estimand="late")
    assert (row.lift, row.reason, row.effect is None) == (None, reason, False)
    assert (row.p_value is None) == (reason == "zero_variance")


def test_a_small_effect_far_from_zero_is_not_lost():
    far = TABLE.with_columns(spend=(pl.col("spend") * 8).round() + 2.0**50)
    near = TABLE.with_columns(spend=(pl.col("spend") * 8).round())
    one, other = (analyze(data).row(estimand="late") for data in (near, far))
    assert (other.diff, other.p_value) == (close(one.diff), close(one.p_value, 1e-6))
    assert other.lift * other.control == close(one.diff, 1e-6)


# Which units, and which days


def test_a_missing_outcome_leaves_a_unit_out_of_all_but_the_uptake_row():
    gone = TABLE["user"].to_numpy() % 5 == 0
    gaps = TABLE.with_columns(spend=pl.when(pl.Series(gone)).then(None).otherwise("spend"))
    result = analyze(gaps, incr.mean("spend", missing="skip"))
    whole, rest = analyze(), analyze(TABLE.filter(pl.Series(~gone)))
    assert result.row(estimand="uptake") == whole.row(estimand="uptake")
    for estimand in ("itt", "late"):
        assert result.row(estimand=estimand) == rest.row(estimand=estimand)


def test_a_cap_holds_for_takers_too():
    capped = TABLE.with_columns(spend=pl.col("spend").clip(3.0, 7.0))
    same(analyze(metric=incr.mean("spend", cap=7.0, floor=3.0)), analyze(capped))


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
def test_a_segment_is_the_analysis_of_its_own_units(side):
    both = [
        SPEND,
        incr.conversion("bought"),
        incr.mean("items", role="guardrail", better="higher", margin_lift=0.1),
    ]
    split_up = analyze(metric=both, by="country", alternative=side)
    for country in ("eu", "us"):
        alone = analyze(TABLE.filter(country=country), both, alternative=side)
        for row in alone.rows:
            keys = {"metric": row.metric, "estimand": row.estimand}
            found = next(
                one
                for one in split_up.rows
                if one.segment == country and all(getattr(one, k) == v for k, v in keys.items())
            )
            for name in ("effect", "effect_lower", "effect_upper"):  # a one-sided row has one end
                wanted = getattr(row, name)
                assert getattr(found, name) == (wanted if wanted is None else close(wanted))
            assert (found.p_value, found.reason) == (row.p_value, row.reason)


def test_a_guardrail_margin_holds_in_each_segment():
    """Segment eu loses 2.0 on spend beyond its margin of 0.5, us loses nothing: each row is its own."""
    n = 20000
    arm = np.arange(n) % 2
    country = np.where(RNG.random(n) < 0.5, "eu", "us")
    spend = 10.0 + RNG.normal(0.0, 1.0, n) - 2.0 * ((arm == 1) & (country == "eu"))
    data = pl.DataFrame(
        {
            "user": np.arange(n),
            "variant": np.where(arm == 1, "t", "a"),
            "clicked": (arm == 1) & (RNG.random(n) < 0.5),
            "spend": spend,
            "country": country,
        }
    )
    guard = incr.mean("spend", role="guardrail", better="higher", margin_diff=0.5)
    result = analyze(data, metric=guard, by="country")
    eu, us = (result.row(metric="spend", segment=name, estimand="itt") for name in ("eu", "us"))
    assert (eu.finding, us.finding) == ("worse", "no_worse")


START = date(2025, 1, 1)


def panel(units=900, days=8, seed=8):
    """A row per unit and day, some of which are missing; and the same units as this file reads them."""
    g = np.random.default_rng(seed)
    arm = np.array(["a", "t"])[np.arange(units) % 2]
    enters = g.integers(0, 5, units)
    first = enters + g.integers(-1, 4, units)
    moved = g.random(units) < np.where(arm == "t", 0.8, 0.2)
    rows = [
        (u, arm[u], int(enters[u]), d, float(moved[u] and d == first[u]))
        for u in range(units)
        for d in range(days)
        if d == enters[u] or g.random() < 0.8
    ]
    table = pl.DataFrame(rows, schema=["user", "variant", "enters", "d", "clicked"], orient="row")
    spend = g.normal(3.0, 1.0, len(rows)) + table["clicked"].to_numpy()
    return table.with_columns(spend=pl.Series(spend))


def dated(table):
    days = [
        (pl.lit(START) + pl.duration(days=name)).alias(to)
        for name, to in (("enters", "exposed"), ("d", "day"))
    ]
    return table.with_columns(days)


def per_unit(table, uptake_days, *, until=99, spend_days=None):
    """The table of units a panel stands for, by the rules in words."""
    since = pl.col("d") - pl.col("enters")
    counts = (since >= 0) & (pl.col("d") <= until)
    window = counts & (since < (uptake_days or 99))
    return (
        table.filter(pl.col("enters") <= until)
        .group_by("user", "variant", "enters")
        .agg(
            clicked=(pl.col("clicked") * window).max(),
            spend=(pl.col("spend") * (counts & (since < (spend_days or 99)))).sum(),
        )
        .sort("user")
    )


PANEL = panel()
DAYS = {"date": "day", "exposed": "exposed"}


@pytest.mark.parametrize("uptake_days", [None, 1, 6])
def test_a_row_per_day_adds_up_to_a_row_per_unit(uptake_days):
    design = incr.Encouragement(uptake="clicked", exclusion=WHY, uptake_days=uptake_days)
    units = per_unit(PANEL, uptake_days)
    whole = analyze(dated(PANEL), design=design, **DAYS)
    same(whole, analyze(units))
    assert "uptake_unwindowed" not in codes(whole)
    # An outcome with days of its own leaves out who has not had them all, and uptake keeps them.
    result = analyze(dated(PANEL), incr.mean("spend", days=5), design, **DAYS)
    over = per_unit(PANEL, uptake_days, spend_days=5).filter(pl.col("enters") <= 3)
    assert result.row(estimand="uptake") == analyze(units).row(estimand="uptake")
    late, alone = (one.row(estimand="late") for one in (result, analyze(over)))
    assert (late.effect, late.se, late.n_control) == close(
        (alone.effect, alone.se, alone.n_control)
    )


@pytest.mark.parametrize("uptake_days", [None, 2])
def test_each_day_is_the_analysis_of_what_was_known_by_then(uptake_days):
    design = incr.Encouragement(uptake="clicked", exclusion=WHY, uptake_days=uptake_days)
    result = analyze(dated(PANEL), design=design, trend="cumulative", **DAYS)
    assert ("uptake_unwindowed" in codes(result)) == (uptake_days is None)
    for d in (2, 5, 7):
        alone = analyze(per_unit(PANEL, uptake_days, until=d))
        for row in alone.rows:
            keys = START + timedelta(d), row.estimand
            found = next(one for one in result.rows if (one.date, one.estimand) == keys)
            assert (found.effect, found.effect_lower, found.p_value) == close(
                (row.effect, row.effect_lower, row.p_value)
            )
            assert (found.control, found.finding) == (close(row.control), "monitoring")
            assert "control_lower" not in found.extra or row.estimand == "itt"


def test_a_day_of_complete_windows_waits_for_both():
    design = incr.Encouragement(uptake="clicked", exclusion=WHY, uptake_days=3)
    given = {"design": design, "trend": "completed", **DAYS}
    result = analyze(dated(PANEL), incr.mean("spend", days=1), **given)
    day = START + timedelta(5)
    units = per_unit(PANEL, 3, spend_days=1).filter(pl.col("enters") <= 2)
    for row in analyze(units).rows:
        found = next(r for r in result.rows if (r.date, r.estimand) == (day, row.estimand))
        assert (found.effect, found.n_control) == (close(row.effect), row.n_control)


def test_rows_of_single_days_show_uptake_so_far():
    design = incr.Encouragement(uptake="clicked", uptake_days=2)
    daily, so_far = (
        analyze(dated(PANEL), design=design, trend=trend, **DAYS)
        for trend in ("daily", "cumulative")
    )
    rows = [[r for r in one.rows if r.estimand == "uptake"] for one in (daily, so_far)]
    assert rows[0] == rows[1] and len(rows[0]) == 8


# The same data in another form


@pytest.mark.parametrize("design", [CLICKED, incr.Encouragement(uptake="clicked", cluster="shop")])
def test_summaries_add_up_and_the_order_of_rows_never_shows(design):
    whole = analyze(design=design)
    names = {"metrics": [SPEND], "arm": "variant", "unit": "user", "control": "a"}
    late_word = incr.Encouragement(uptake="clicked", cluster=design.cluster)
    halves = [TABLE.filter(pl.col("shop") % 3 == 0), TABLE.filter(pl.col("shop") % 3 != 0)]
    one, other = (incr.summarize(half, design=late_word, **names) for half in halves)
    same(analyze(one + other, design=design), whole)
    same(analyze(TABLE.sample(fraction=1.0, shuffle=True, seed=1), design=design), whole)
    for data in (TABLE.to_pandas(), TABLE.to_arrow()):
        same(analyze(data, design=design), whole)


def test_a_summary_serves_only_the_uptake_it_was_made_with():
    names = {"metrics": [SPEND], "arm": "variant", "control": "a"}
    plain = incr.summarize(TABLE, **names)
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze(plain)
    assert (raised.value.field, raised.value.value) == ("uptake", "clicked")
    assert "incr.summarize" in raised.value.route
    one, other = (
        incr.summarize(
            dated(PANEL),
            unit="user",
            design=incr.Encouragement(uptake="clicked", uptake_days=days),
            **names,
            **DAYS,
        )
        for days in (1, 2)
    )
    with pytest.raises(incr.InvalidArgument):
        one + other


# Refusals


def test_the_uptake_column_must_say_0_or_1_for_everyone():
    for value, code, rows in ((None, "missing_values", "empty_rows"), (2.0, "not_binary", "rows")):
        broken = pl.when(pl.col("user") == 7).then(value).otherwise(pl.col("clicked").cast(float))
        with pytest.raises(incr.InvalidData) as raised:
            analyze(TABLE.with_columns(clicked=broken))
        assert (raised.value.code, raised.value.field) == (code, "uptake")
        assert raised.value.details == {rows: 1} and "'clicked'" in raised.value.route


def test_uptake_in_control_contradicts_one_sided():
    design = incr.Encouragement(uptake="clicked", one_sided=True)
    with pytest.raises(incr.InvalidData) as raised:
        analyze(design=design)
    assert (raised.value.code, raised.value.field) == ("control_took_up", "one_sided")
    result = analyze(drawn(always=0.0), design=design)
    assert "no_uptake_in_control" not in codes(result)


BOUND = incr.mean("spend", role="guardrail", better="higher", margin_lift=0.1)
REFUSED = [
    ("metrics", {"metrics": [incr.ratio("spend", "items")]}, {"metrics": [SPEND]}),
    ("metrics", {"metrics": [incr.retention("bought", 7)]}, {"metrics": [SPEND]}),
    (
        "segment_correction",
        {"by": "country", "segment_correction": "fdr"},
        {"segment_correction": None},
    ),
    ("trend", {"trend": "daily"}, {"trend": "cumulative"}),
    ("trend", {"trend": "completed"}, {"trend": "cumulative"}),
]


@pytest.mark.parametrize(("field", "given", "instead"), REFUSED)
def test_what_an_encouragement_cannot_answer_is_refused_when_declared(field, given, instead):
    given = {"metrics": [SPEND], "design": CLICKED} | given
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(**given)
    assert raised.value.field == field and raised.value.route
    incr.Spec(**given | instead)


def test_looks_have_rules_of_their_own():
    """Looks give no effect on takers, so a ratio beside the word on exclusion is no conflict."""
    shares = {"allocation": {"a": 1, "t": 1}, "scheme": "independent"}
    design = incr.Encouragement(uptake="clicked", exclusion=WHY, **shares)
    given = {"metrics": [incr.ratio("spend", "items")], "design": design}
    incr.Spec(**given, sequential=incr.Sequential(method="asymptotic"))


def test_a_category_or_days_without_a_date_are_refused_when_the_table_is_read():
    with pytest.raises(incr.Unsupported) as raised:
        analyze(metric=incr.mean("spend", covariate="country"))
    assert raised.value.field == "covariate"
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze(design=incr.Encouragement(uptake="clicked", uptake_days=7))
    assert raised.value.field == "date" and "uptake_days" in raised.value.route


def test_a_row_is_offered_by_the_names_that_there_are():
    """The uptake is a row about no metric."""
    with pytest.raises(incr.InvalidArgument) as raised:
        analyze().row()
    assert "'spend'" in raised.value.route and "None" not in raised.value.route
