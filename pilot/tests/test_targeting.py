"""Effect models and targeting: every number against its formula written out here.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

import copy
import json
import math
import pickle
from itertools import combinations
from zlib import crc32

import incr
import numpy as np
import polars as pl
import pytest
from incr import targeting
from scipy import linalg, stats

VARY = ["spend", "plan"]


def table(n=600, seed=3, shops=0, *, chosen=False, slope=1.5, base=1.0) -> pl.DataFrame:
    """Units whose effect grows with what they spend; in shops, each shop has one arm."""
    rng = np.random.default_rng(seed)
    shop = np.arange(n) % shops if shops else np.zeros(n, dtype=int)
    z = rng.normal(size=n) + (rng.normal(size=shops)[shop] if shops else 0.0)
    plan = np.array(["free", "pro", "team"])[rng.integers(0, 3, n)]
    treated = shop % 2 == 1 if shops and not chosen else rng.random(n) < 0.5
    if chosen:
        treated = rng.random(n) < 1.0 / (1.0 + np.exp(-0.8 * z))
    noise = rng.normal(size=n) + (rng.normal(size=shops)[shop] * 0.5 if shops else 0.0)
    y = 20.0 + z + 0.5 * (plan == "pro") + treated * (base + slope * z) + noise
    ids = [f"u{i}" for i in range(n)]
    arm = np.where(treated, "new", "old")
    columns = {"id": ids, "arm": arm, "y": y, "spend": 10.0 + 3.0 * z, "plan": plan}
    return pl.DataFrame(columns | {"shop": [f"s{one:02d}" for one in shop]})


def spec(**given) -> incr.Spec:
    known = {"arm": "arm", "control": "old", "unit": "id", "metrics": [incr.mean("y")]}
    return incr.Spec(**(known | given))


UNITS, SHOPS, CHOSEN = table(), table(shops=30), table(900, chosen=True)
BY_SHOP = incr.Randomized(cluster="shop")
ADJUSTED = incr.Observational(adjust=["spend", "plan"], min_overlap=0.05, trim=True)


def part_of(data, k, key="id") -> np.ndarray:
    """The part of each unit: the ids of an arm in the order of their hash, dealt in turn."""
    arm = dict(data.select(key, "arm").iter_rows())
    ids, part = sorted(arm, key=lambda one: (crc32(one.encode()), one)), {}
    for one in ("old", "new"):
        part |= {name: at % k for at, name in enumerate(i for i in ids if arm[i] == one)}
    return np.array([part[one] for one in data[key]])


def halves(data, vary_by=VARY, key="id", **given):
    """The model of one half, and the other half with its predictions."""
    aside = part_of(data, 2, key) == 1
    model = targeting.fit(data.filter(~aside), spec(**given), vary_by=vary_by)
    held = data.filter(aside)
    return model.predict(held), held["y"].to_numpy(), (held["arm"] == "new").to_numpy(), held


def by_t(v, d, own, alpha):
    """A difference of means with its interval, from what each cluster moves it by."""
    means, squares, freedom = [], [], []
    for side in (d, ~d) if d is not None else (np.ones(len(v), dtype=bool),):
        mean, k = v[side].mean(), len(set(own[side]))
        moves = np.array([(v[side] - mean)[own[side] == one].sum() for one in set(own[side])])
        means.append(mean)
        squares.append(k / (k - 1) * (moves @ moves) / side.sum() ** 2)
        freedom.append(k - 1)
    df = sum(squares) ** 2 / sum(q * q / f for q, f in zip(squares, freedom, strict=True))
    value, half = means[0] - sum(means[1:]), stats.t.isf(alpha / 2, df) * math.sqrt(sum(squares))
    return pytest.approx([value, value - half, value + half], rel=1e-7)


def shown(row):
    return [row.effect, row.effect_lower, row.effect_upper]


# The model (§2)


@pytest.mark.parametrize("clustered", [False, True])
def test_the_model_is_least_squares_with_a_robust_error(clustered):
    data = SHOPS.filter(pl.arange(0, 600) % 90 != 5) if clustered else UNITS
    shop, y = data["shop" if clustered else "id"].to_numpy(), data["y"].to_numpy()
    counts = data["plan"].value_counts().rows()
    levels = [name for name, _ in sorted(counts, key=lambda row: (-row[1], row[0]))]
    spend = data["spend"].to_numpy()
    known = [(spend - spend.mean()) / spend.std(ddof=1)]
    known = np.column_stack([*known, *((data["plan"] == one) * 1.0 for one in levels[1:])])
    d = (data["arm"] == "new").to_numpy() * 1.0
    z = np.column_stack([np.ones(len(d)), d, known, d[:, None] * (known - known.mean(axis=0))])
    inverse = np.linalg.inv(z.T @ z)
    b = inverse @ z.T @ y
    middle = np.zeros((8, 8))
    for one in set(shop):  # what a cluster leaves, as large as if it had not drawn the fit
        own = z[shop == one]
        free = np.eye(len(own)) - own @ inverse @ own.T
        push = own.T @ linalg.fractional_matrix_power(free, -0.5) @ (y[shop == one] - own @ b)
        middle += np.outer(push, push).real
    v, df = inverse @ middle @ inverse, 28 if clustered else len(y) - 8
    found = targeting.fit(data, spec(design=BY_SHOP) if clustered else spec(), vary_by=VARY)
    at = [1, 5, 6, 7]
    half = stats.t.isf(0.025, df) * np.sqrt(np.diag(v)[at])
    assert [row.change for row in found.rows] == pytest.approx(b[at], rel=1e-7)
    assert [row.change_upper - row.change for row in found.rows] == pytest.approx(half, rel=1e-7)
    slopes = at[1:]
    wald = b[slopes] @ np.linalg.inv(v[np.ix_(slopes, slopes)]) @ b[slopes]
    p = stats.f.sf(wald * (df - 2) / (3 * df), 3, df - 2)
    assert found.varies_p == pytest.approx(p, rel=1e-6, abs=0.0)


def test_the_effect_at_a_point_and_between_two():
    found = targeting.fit(UNITS, spec(), vary_by=VARY)
    units = [{"spend": 14.0, "plan": "pro"}, {"spend": 6.0, "plan": "free"}]
    one, other = (found.effect(unit) for unit in units)
    gap = found.effect(*units)
    assert gap.point == pytest.approx(one.point - other.point)
    assert gap.se < one.se + other.se and gap.lower < gap.point < gap.upper
    assert found.predict(pl.DataFrame(units)) == pytest.approx([one.point, other.point])
    same = found.effect(units[0], units[0])
    assert (same.point, same.lower, same.upper) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("plan", ["kiosk", "Pro", "", None, math.nan, 1])
def test_the_effect_on_a_level_nobody_had_is_refused(plan):
    found, known = targeting.fit(UNITS, spec(), vary_by=VARY), {"spend": 14.0, "plan": "pro"}
    for units in (({"spend": 14.0, "plan": plan},), (known, {"spend": 14.0, "plan": plan})):
        with pytest.raises(incr.InvalidArgument) as refused:
            found.effect(*units)
        assert set(refused.value.allowed) == {"free", "pro", "team"}
        assert refused.value.field == ("unit" if len(units) == 1 else "other")


def test_a_level_is_known_however_it_is_written():
    """A code may be text in one table, a whole number or a float in another."""
    codes = pl.col("plan").replace_strict({"free": "1", "pro": "2", "team": "3"})
    data = UNITS.with_columns(plan=codes)
    found = targeting.fit(data, spec(), vary_by=["plan"])
    first = found.predict(data)
    for kind in (pl.Int64, pl.Float64, pl.Categorical):
        assert (found.predict(data.with_columns(pl.col("plan").cast(kind))) == first).all()
    assert found.effect({"plan": 2}) == found.effect({"plan": "2"}) == found.effect({"plan": 2.0})


def test_a_prediction_says_how_many_units_have_a_level_the_model_never_saw():
    new = UNITS.with_columns(
        plan=pl.when(pl.arange(0, 600) < 7).then(pl.lit("x")).otherwise("plan")
    )
    commonest = UNITS["plan"].value_counts(sort=True)["plan"][0]
    same = new.with_columns(pl.col("plan").replace("x", commonest))
    fit = targeting.fit(UNITS, spec(), vary_by=VARY)
    rule = targeting.rule(UNITS, spec(), vary_by=VARY, fraction=0.3)
    for model in (fit, rule):
        with pytest.warns(UserWarning, match="7 of 600 units .*'plan'"):
            found = model.predict(new)
        assert (found == model.predict(same)).all()


@pytest.mark.parametrize("wobble", [0.0, 1e-5])
def test_a_covariate_that_follows_from_another_is_left_out_and_named(wobble):
    noise = np.random.default_rng(1).normal(size=600) * wobble
    data = UNITS.with_columns(twice=2.0 * pl.col("spend") + pl.Series(noise))
    found = targeting.fit(data, spec(), vary_by=["spend", "twice"])
    alone = targeting.fit(UNITS, spec(), vary_by=["spend"])
    assert [row.reason for row in found.rows] == [None, None, "redundant_covariates"]
    assert found.predict(data) == pytest.approx(alone.predict(UNITS), rel=1e-5)


def test_a_covariate_beside_those_it_varies_with_narrows_the_error():
    plain, wide = (
        targeting.fit(UNITS, spec(), vary_by=["plan"], adjust=adjust).rows[0]
        for adjust in ([], ["spend"])
    )
    assert wide.se < 0.8 * plain.se and wide.column == "average effect"


# The check on other units (§3 to §5)


@pytest.mark.parametrize("clustered", [False, True])
def test_every_number_of_the_check_comes_from_units_the_model_never_saw(clustered):
    data = SHOPS.filter(pl.arange(0, 600) % 90 != 5) if clustered else UNITS
    key, given = ("shop", {"design": BY_SHOP}) if clustered else ("id", {})
    s, y, d, held = halves(data, key=key, **given)
    found = targeting.validate(data, spec(alpha=0.1, **given), vary_by=VARY, groups=3)
    assert (found.fitted_on, found.average.n) == (len(data) - len(s), len(s))
    group = np.array([(s < one).sum() * 3 // len(s) for one in s])
    own = held[key].to_numpy()
    for g, row in enumerate(found.groups):
        inside = group == g
        assert shown(row) == by_t(y[inside], d[inside], own[inside], 0.1 / 3)
        assert (row.n, row.confidence) == (inside.sum(), pytest.approx(1.0 - 0.1 / 3))
        assert row.predicted == pytest.approx(s[inside].mean())
    assert shown(found.average) == by_t(y, d, own, 0.1)
    people = {"spend": held["spend"].to_numpy()}
    people |= {f"plan={one}": held["plan"].to_numpy() == one for one in ("free", "pro", "team")}
    assert [(row.covariate, row.highest, row.lowest) for row in found.profile] == [
        (name, pytest.approx(x[group == 2].mean()), pytest.approx(x[group == 0].mean()))
        for name, x in people.items()
    ]


def ranked(s) -> np.ndarray:
    """The weight of each unit in the area under what the top of a ranking gains more than all: the
    mean of -log(q) over the shares q that it, and those ranked with it, stand at.
    """
    s = np.round(s, 9)
    at = [((s > one).mean(), (s >= one).mean()) for one in s]
    steps = (np.arange(4000) + 0.5) / 4000
    weight = np.array([-np.log(above + steps * (upto - above)).mean() for above, upto in at])
    return weight - weight.mean()


@pytest.mark.parametrize("vary_by", ["spend", "plan"])
def test_the_ranking_is_checked_by_drawing_the_arms_again(vary_by):
    """With four shops in each arm every one of the 70 ways to draw them can be tried."""
    data = table(320, shops=16, seed=10, slope=0.4).filter(pl.arange(0, 320) % 50 != 7)
    low = pl.when(pl.col("spend") < 6).then(pl.lit("low"))
    data = data.with_columns(
        plan=low.when(pl.col("spend") < 13).then(pl.lit("mid")).otherwise(pl.lit("top"))
    )
    s, y, d, held = halves(data, [vary_by], "shop", design=BY_SHOP)
    shop, weight = held["shop"].to_numpy(), ranked(s)
    y = y - np.where(d, y[d].mean(), y[~d].mean())

    def statistic(treated):
        value, square = 0.0, 0.0
        for side, sign in ((treated, 1.0), (~treated, -1.0)):
            v = (weight * y)[side]
            moves = [(v - v.mean())[shop[side] == one].sum() for one in set(shop[side])]
            value += sign * v.mean()
            square += 4 / 3 * sum(one**2 for one in moves) / side.sum() ** 2
        return value / math.sqrt(square)

    shops = sorted(set(shop))
    ways = [statistic(np.isin(shop, one)) for one in combinations(shops, 4)]
    expected = np.mean(np.array(ways) >= statistic(d) - 1e-9)
    found = targeting.validate(data, spec(design=BY_SHOP), vary_by=[vary_by])
    assert 0.02 < expected < 0.98
    assert found.p_value == pytest.approx(expected, abs=0.02)


def test_many_units_are_drawn_in_handfuls_as_they_would_be_one_by_one():
    rng = np.random.default_rng(6)
    treated, z = rng.random(5000) < 0.96, rng.normal(size=5000)
    y = np.where(rng.random(5000) < 0.05, np.exp(1.5 * rng.normal(size=5000)), 0.0)
    columns = {"id": [f"u{i}" for i in range(5000)], "y": y, "spend": z}
    data = pl.DataFrame(columns).with_columns(arm=pl.Series(np.where(treated, "new", "old")))
    s, y, d, _ = halves(data, ["spend"])
    place = np.argsort(np.argsort(-s)) + 0.5
    v = (-np.log(place / len(s)) - 1.0) * (y - np.where(d, y[d].mean(), y[~d].mean()))

    def statistic(now):
        a, b = v[now], v[~now]
        return (a.mean() - b.mean()) / math.sqrt(a.var() / len(a) + b.var() / len(b))

    draws = np.array([statistic(rng.permutation(d)) for _ in range(3000)])
    expected = (draws >= statistic(d)).mean()
    found = targeting.validate(data, spec(), vary_by=["spend"])
    assert 0.02 < expected < 0.98
    assert found.p_value == pytest.approx(expected, abs=0.04)


def test_a_ranking_is_confirmed_when_there_is_one():
    assert targeting.validate(UNITS, spec(), vary_by=VARY).finding == "confirmed"
    flat = targeting.validate(table(slope=0.0, seed=1), spec(), vary_by=VARY)
    assert flat.finding == "inconclusive" and flat.p_value > 0.05
    many = table(6000, slope=0.4)  # drawn in handfuls
    assert targeting.validate(many, spec(), vary_by=["spend"]).finding == "confirmed"
    turned = targeting.validate(many.with_columns(y=-pl.col("y")), spec(), vary_by=["spend"])
    assert turned.finding == "confirmed"
    late = many.with_columns(plan=pl.Series(np.random.default_rng(0).choice(["a", "b"], 6000)))
    assert targeting.validate(late, spec(), vary_by=["plan"]).finding == "inconclusive"


@pytest.mark.slow
def test_false_confirmations_stay_rare_for_skewed_values_and_unequal_arms():
    """A tenth of the units treated, lognormal values, no effect on anybody (§5.3)."""
    confirmed = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        z, treated = rng.normal(size=1000), rng.random(1000) < 0.9
        y = np.exp(rng.normal(size=1000) - 0.3 * z)
        ids = [f"{seed}.{i}" for i in range(1000)]
        data = {"id": ids, "arm": np.where(treated, "new", "old"), "y": y, "spend": z}
        found = targeting.validate(pl.DataFrame(data), spec(), vary_by=["spend"])
        confirmed += found.finding == "confirmed"
    assert confirmed <= 8  # 3 expected; the Normal approximation gives about 9


def test_equal_predictions_stand_together():
    found = targeting.validate(UNITS, spec(), vary_by=["plan"])
    held = UNITS.filter(part_of(UNITS, 2) == 1)["plan"].value_counts()["count"].to_list()
    sizes = [row.n for row in found.groups]
    assert sorted(size for size in sizes if size) == sorted(held)
    empty = found.groups[sizes.index(0)]
    assert (empty.effect, empty.reason) == (None, "empty_group")
    copied = UNITS.with_columns(seen=0.1 * (pl.col("arm") == "new") + 3.0)
    tied = targeting.validate(copied, spec(), vary_by=["seen"])
    assert (tied.finding, tied.reason) == ("unavailable", "tied_predictions")
    # Shops with the same mix of plans have the same mean, but for rounding.
    shop = np.repeat(np.arange(60), 21 * (1 + np.arange(60) % 7))
    names, plans = np.char.add("s", shop.astype(str)), np.array(["free", "pro", "team"])
    mixed = table(len(shop)).with_columns(
        shop=pl.Series(names), plan=pl.Series(np.resize(plans, len(shop)))
    )
    mixed = mixed.with_columns(arm=pl.Series(np.where(shop % 2, "new", "old")))
    rule = targeting.rule(mixed, spec(design=BY_SHOP), vary_by=["plan"], fraction=0.5)
    assert rule.validation.reason == "tied_predictions" and rule.treated.n == 0


# Units that chose their arm (§4)


class Chance:
    """The true chance of the new arm; it counts its models."""

    made = 0

    def __init__(self):
        type(self).made += 1

    def fit(self, x, y):
        pass

    def predict(self, x):
        return 1.0 / (1.0 + np.exp(-0.5 * x[:, 0] - 0.7))


class Blind:
    """No idea of the outcome."""

    def fit(self, x, y):
        pass

    def predict(self, x):
        return np.zeros(len(x))


class Apart:
    """It keeps what it learned from, and may be asked of nothing among it."""

    def fit(self, x, y):
        self.seen, self.level = set(x[:, 0].tolist()), y.mean()

    def predict(self, x):
        assert not self.seen & set(x[:, 0].tolist())
        return np.full(len(x), self.level)


@pytest.mark.parametrize("cluster", [None, "shop"])
def test_no_unit_is_judged_by_a_model_that_saw_it(cluster):
    data = table(900, shops=30, chosen=True)
    models = {"propensity": Apart, "outcome": Apart, "method": "aipw", "cluster": cluster}
    design = incr.Observational(adjust=["spend"], **models)
    targeting.rule(data, spec(design=design), vary_by=["plan"], fraction=[0.3, 0.6])


@pytest.mark.parametrize("cluster", [None, "shop"])
def test_a_rule_for_units_that_chose_weighs_them_by_their_chance(cluster):
    data = table(900, shops=30, chosen=True)
    blind = {"propensity": Chance, "outcome": Blind, "min_overlap": 0.3, "trim": True}
    design = incr.Observational(adjust=["spend"], method="aipw", folds=3, cluster=cluster, **blind)
    data = data.with_columns(spend=(pl.col("spend") - 10.0) / 3.0)
    Chance.made = 0
    rule = targeting.rule(data, spec(design=design), vary_by=["spend"], fraction=0.4, cost=0.5)
    assert Chance.made == 3
    found = rule.validation
    # The half that is held out is known by what a rule for all of it takes.
    y, d, x = data["y"].to_numpy(), (data["arm"] == "new").to_numpy(), data["spend"].to_numpy()
    e = Chance().predict(x[:, None])
    says = np.where(d, y / e, -y / (1.0 - e))
    own = data["shop" if cluster else "id"].to_numpy()
    if cluster is None:
        inside = (part_of(data, 2) == 1) & (e >= 0.3) & (e <= 0.7)
        assert shown(found.average) == by_t(says[inside], None, own[inside], 0.05)
        top = rule.predict(data, unconfirmed=True) & inside
        assert shown(rule.treated) == by_t(says[top], None, own[top], 0.05)
        assert found.left_out == ((part_of(data, 2) == 1) & ~inside).sum()
        # Each unit chooses again by its chance, as if all had the average effect.
        s = targeting.fit(data.filter(part_of(data, 2) == 0), spec(), vary_by=["spend"])
        weight, e, effect = ranked(s.predict(data.filter(inside))), e[inside], says[inside].mean()
        y, d, rng = y[inside], d[inside], np.random.default_rng(1)

        def statistic(now):
            again = y + effect * (now * 1.0 - d)
            v = weight * (np.where(now, again / e, -again / (1.0 - e)) - effect)
            return v.mean() / v.std()

        draws = np.array([statistic(rng.random(len(e)) < e) for _ in range(2000)])
        assert found.p_value == pytest.approx((draws >= statistic(d)).mean(), abs=0.04)
    assert found.average.clusters == (None if cluster is None else 15)
    assert "'spend' explains every reason" in repr(rule)


def test_a_level_that_only_the_held_out_half_has_is_told():
    rare = pl.Series(part_of(UNITS, 2) == 1) & (pl.arange(0, 600) < 30)
    data = UNITS.with_columns(plan=pl.when(rare).then(pl.lit("x")).otherwise("plan"))
    count = data["plan"].eq("x").sum()
    for given in ({}, {"design": ADJUSTED}):
        found = targeting.validate(data, spec(**given), vary_by=VARY)
        assert found.unseen == count and f"{count} units have a level" in repr(found)
    assert not targeting.validate(UNITS, spec(), vary_by=VARY).unseen
    shops, given = table(1800, shops=60), {"design": BY_SHOP}
    own = pl.Series(part_of(shops, 2, "shop") == 1) & (pl.arange(0, 1800) < 60)
    shops = shops.with_columns(plan=pl.when(own).then(pl.lit("x")).otherwise("plan"))
    rule = targeting.rule(shops, spec(**given), vary_by=VARY, fraction=0.4)
    assert rule.validation.unseen == shops["plan"].eq("x").sum() > 0


def test_a_confounded_comparison_is_corrected():
    raw = targeting.validate(CHOSEN, spec(), vary_by=["plan"])
    found = targeting.validate(CHOSEN, spec(design=ADJUSTED), vary_by=["spend"])
    assert abs(found.average.effect - 1.0) < 0.3 < raw.average.effect - 1.0
    assert found.finding == "confirmed"
    rare = CHOSEN.with_columns(
        plan=pl.when(pl.arange(0, 900) < 4).then(pl.lit("x")).otherwise("plan")
    )
    odd = targeting.validate(rare, spec(design=ADJUSTED), vary_by=["spend"])
    assert odd.unseen > 0 and f"{odd.unseen} units have a level" in repr(odd)
    flat = targeting.validate(
        table(900, slope=0.0, chosen=True), spec(design=ADJUSTED), vary_by=["spend"]
    )
    assert flat.finding == "inconclusive"
    # Whole shops that chose: the chance of a shop decides, and what it says is one thing.
    whole = table(1800, shops=60, seed=5)
    grouped = incr.Observational(adjust=["plan"], cluster="shop", trim=True)
    assert targeting.validate(whole, spec(design=grouped), vary_by=["spend"]).p_value < 0.2


# The rule (§7)


def test_a_rule_treats_the_top_share_and_is_judged_on_other_units():
    s, y, d, held = halves(UNITS)
    rule = targeting.rule(UNITS, spec(), vary_by=VARY, fraction=0.3)
    treated, own = s >= np.sort(s)[-int(0.3 * len(s))], held["id"].to_numpy()
    assert rule.finding == "target"
    assert shown(rule.treated) == by_t(y[treated], d[treated], own[treated], 0.05)
    assert shown(rule.others) == by_t(y[~treated], d[~treated], own[~treated], 0.05)
    assert rule.everybody == targeting.validate(UNITS, spec(), vary_by=VARY).average
    assert (rule.predict(held) == treated).all()
    whole = targeting.rule(UNITS, spec(), vary_by=VARY, fraction=1.0)
    assert whole.predict(held).all() and whole.treated.effect == rule.everybody.effect
    assert list(rule.to_frame()["group"]) == ["treated", "others", "everybody"]


@pytest.mark.parametrize(
    ("base", "slope", "ask", "finding", "says"),
    [
        (3.0, 1.0, {}, "target", "the others gain too"),
        (0.0, 1.5, {}, "target", "harms the others"),
        (1.0, 1.0, {"cost": 1.0}, "target", "gain more than the cost"),
        (-6.0, 1.0, {}, "treat_nobody", "harms them"),
        (1.0, 1.0, {"cost": 9.0}, "treat_nobody", "less than the cost"),
        (-1.1, 1.0, {}, "inconclusive", "not shown that those it treats gain"),
        (1.0, 0.0, {}, "treat_alike", "treat everybody alike"),
        (-6.0, 0.0, {}, "treat_alike", "treat everybody alike"),
        (1.0, 1.0, {"cost": 9.0, "fraction": [0.2, 0.4]}, "treat_nobody", "no share gained"),
    ],
)
def test_a_rule_says_what_to_do_and_predicts_accordingly(base, slope, ask, finding, says):
    data = table(1200, base=base, slope=slope)
    rule = targeting.rule(data, spec(), **({"vary_by": ["spend"], "fraction": 0.4} | ask))
    assert rule.finding == finding and says in repr(rule)
    if finding == "target":
        assert rule.predict(data).mean() == pytest.approx(0.4, abs=0.05)
    elif finding == "treat_nobody":
        assert not rule.predict(data).any()
    else:
        with pytest.raises(incr.Unsupported) as refused:
            rule.predict(data)
        assert "unconfirmed=True" in refused.value.route
    if rule.fraction:
        assert 0.3 < rule.predict(data, unconfirmed=True).mean() < 0.5


def test_a_rule_never_treats_more_than_the_share():
    rng = np.random.default_rng(2)
    pro = rng.random(4000) < 0.3
    treated = rng.random(4000) < 0.5
    y = np.where(pro, 3.0, -1.0) * treated + rng.normal(size=4000)
    columns = {"id": np.arange(4000), "arm": np.where(treated, "new", "old"), "y": y}
    data = pl.DataFrame(columns | {"plan": np.where(pro, "pro", "free")})
    rule = targeting.rule(data, spec(), vary_by=["plan"], fraction=0.4)
    assert (rule.predict(data) == pro).all() and rule.others.effect_upper < 0.0
    assert f"treats {100 * rule.treated.share:.3g}% and not 40%" in repr(rule)
    none = targeting.rule(data, spec(), vary_by=["plan"], fraction=0.2)
    assert none.finding == "inconclusive" and none.treated.n == 0
    assert not none.predict(data, unconfirmed=True).any()


def test_whole_clusters_are_treated_by_their_mean_prediction():
    data = table(1800, shops=60, slope=2.5).filter(pl.arange(0, 1800) % 90 != 5)
    rule = targeting.rule(data, spec(design=BY_SHOP), vary_by=["spend"], fraction=0.5)
    s, y, d, held = halves(data, ["spend"], "shop", design=BY_SHOP)
    means = held.with_columns(s=s).group_by("shop").agg(pl.col("s").mean(), n=pl.len())
    means = means.sort("s", descending=True).with_columns(upto=pl.col("n").cum_sum() / len(s))
    picked = held["shop"].is_in(means.filter(pl.col("upto") <= 0.5)["shop"].to_list()).to_numpy()
    assert rule.finding == "target" and (rule.predict(held) == picked).all()
    shop = held["shop"].to_numpy()
    assert shown(rule.treated) == by_t(y[picked], d[picked], shop[picked], 0.05)
    assert "in 30 clusters" in repr(rule)


@pytest.mark.parametrize("which", ["units", "shops"])
def test_a_share_is_chosen_on_one_half_and_judged_on_the_other(which):
    data, key = (UNITS, "id") if which == "units" else (table(1200, shops=60), "shop")
    given = {} if which == "units" else {"design": BY_SHOP}
    shares, cost = (0.0, 0.2, 0.5, 0.9), 0.8
    rule = targeting.rule(data, spec(**given), vary_by=VARY, fraction=shares[1:], cost=cost)
    inner = data.filter(part_of(data, 2, key) == 0)
    fold, s = part_of(inner, 5, key), np.empty(len(inner))
    for f in range(5):
        model = targeting.fit(inner.filter(fold != f), spec(**given), vary_by=VARY)
        s[fold == f] = model.predict(inner.filter(fold == f))
    y, d = inner["y"].to_numpy(), (inner["arm"] == "new").to_numpy()
    if which == "shops":
        shop = inner["shop"].to_numpy()
        s = np.array([s[shop == one].mean() for one in shop])
    benefit = [0.0]
    for share in shares[1:]:
        order = np.argsort(-s, kind="stable")
        ends = [
            k for k in range(1, len(s) + 1) if k == len(s) or s[order[k - 1]] - s[order[k]] > 1e-9
        ]
        taken = order[: max(k for k in ends if k <= share * len(s))]
        effect = y[taken][d[taken]].mean() - y[taken][~d[taken]].mean()
        benefit.append(len(taken) / len(s) * (effect - cost))
    assert [one.net_benefit for one in rule.shares] == pytest.approx(benefit)
    assert rule.fraction == shares[int(np.argmax(benefit))]
    assert [one.fraction for one in rule.shares if one.chosen] == [rule.fraction]
    assert rule.chosen_on == len(inner) and rule.everybody.n == len(data) - len(inner)


def test_a_saved_rule_acts_as_before_and_cannot_be_broken(tmp_path):
    path = tmp_path / "vip.rule"
    for data, given in ((UNITS, {}), (table(1800, shops=60), {"design": BY_SHOP})):
        rule = targeting.rule(data, spec(**given), vary_by=VARY, fraction=0.4)
        rule.save(path)
        again = incr.load(path)
        assert again == rule and repr(again) == repr(rule)
        picked = (one.predict(data, unconfirmed=True) for one in (again, rule))
        assert (next(picked) == next(picked)).all()
    whole = json.loads(path.read_text())
    for part, broken in (("predictor", {"slopes": [1.0]}), (None, {"cutoff": None, "fraction": 2})):
        for name, value in broken.items():
            saved = copy.deepcopy(whole)
            (saved["body"] if part is None else saved["body"][part])[name] = value
            path.write_text(json.dumps(saved))
            with pytest.raises(incr.InvalidData) as refused:
                incr.load(path)
            assert refused.value.code == "unreadable"


# What makes the comparison doubtful (§6)


def test_a_covariate_that_the_treatment_moved_gives_no_rule():
    rng = np.random.default_rng(3)
    arm, visits = UNITS["arm"], rng.poisson(4, 600) + 2.0 * (UNITS["arm"] == "new").to_numpy()
    data = UNITS.with_columns(visits=visits, y=2.0 * visits + rng.normal(size=600))
    rule = targeting.rule(data, spec(), vary_by=["visits"], fraction=0.4)
    assert rule.finding == "unavailable" == rule.validation.finding
    (note,) = (one for one in rule.validation.notes if one.code == "covariate_imbalance")
    assert note.details["covariates"] == ["visits"] and "do not act on it" in repr(rule)
    late = targeting.fit(data, spec(), vary_by=["spend"], adjust=["visits"])
    assert "covariate_imbalance" in [one.code for one in late.notes]
    shops = table(1800, shops=60).with_columns(late=(arm.head(1) == "") | (pl.col("shop") > ""))
    assert not targeting.fit(shops.drop("late"), spec(design=BY_SHOP), vary_by=VARY).notes


def test_what_the_reader_found_comes_along():
    row = pl.arange(0, 600)
    gone = UNITS.with_columns(
        y=pl.when((pl.col("arm") == "new") & (row % 3 == 0)).then(None).otherwise(pl.col("y"))
    )
    skipped = spec(metrics=[incr.mean("y", missing="skip")])
    rule = targeting.rule(gone, skipped, vary_by=VARY, fraction=0.4)
    assert "missing_differs_by_arm" in [one.code for one in rule.validation.notes]
    assert "values are missing more often" in repr(rule)
    lost = table(4000).filter((pl.col("arm") == "old") | (pl.arange(0, 4000) % 5 > 0))
    planned = spec(design=incr.Randomized(allocation={"old": 1, "new": 1}))
    rule = targeting.rule(lost, planned, vary_by=VARY, fraction=0.4)
    assert rule.finding == "unavailable" and "arm sizes: mismatch" in repr(rule)
    assert "arm sizes: mismatch" in repr(targeting.fit(lost, planned, vary_by=VARY))


def test_groups_whose_intervals_are_too_narrow_are_noted():
    def codes(data, **given):
        return {
            one.code for one in targeting.validate(data, spec(**given), vary_by=["spend"]).notes
        }

    many = table(6000)
    assert codes(many) == set()
    assert codes(UNITS) == {"small_segments"}
    assert "few_clusters" in codes(SHOPS, design=BY_SHOP)
    few = many.filter((pl.col("arm") == "new") | (pl.arange(0, 6000) % 9 == 0))
    assert "skewed_segments" not in codes(few)
    skewed = few.with_columns(y=(pl.col("y") - 20.0).exp())
    assert "skewed_segments" in codes(skewed)
    told = [targeting.fit(one, spec(), vary_by=["spend"]).notes for one in (skewed, few)]
    assert [[one.code for one in notes] for notes in told] == [["skewed_segments"], []]


# What is printed

CONFIRMED = """\
treat at most 40% of units: those with the highest predicted effect of 'new' on 'y'
target: those it treats gain more than the cost of 0.5
fitted on 1002 units, measured on 1001 others
confirmed: units ranked higher do gain more (p = 0.0002, tested at 0.05)
group      n     share   predicted  effect  effect_lower  effect_upper  confidence
treated    400   0.3996  2.4276     2.6436  2.3579        2.9294        0.95
others     601   0.6004  -0.0025    0.0778  -0.1832       0.3388        0.95
everybody  1001  1.0000  0.9686     1.1485  0.8774        1.4195        0.95
the others gain less than the cost: treating them as well loses
a confirmed ranking looks better than it is: in a small experiment the treated can seem to gain \
two or three times as much above the average as they do. A new experiment on them settles it
arm sizes: consistent with each unit drawn on its own at these shares
"""


def test_the_whole_print_of_a_rule():
    planned = spec(design=incr.Randomized(allocation={"old": 1, "new": 1}))
    rule = targeting.rule(table(2003), planned, vary_by=["spend"], fraction=0.4, cost=0.5)
    assert repr(rule) == CONFIRMED.strip()


def test_a_print_tells_what_differs_from_what_does_not():
    differs, alike = (
        repr(targeting.fit(table(slope=slope), spec(), vary_by=["spend"])) for slope in (1.5, 0.0)
    )
    assert "the effect differs between units" in differs
    assert "the effect is not shown to differ" in alike
    found = repr(targeting.validate(UNITS, spec(), vary_by=["plan"]))
    assert "confirmed" in found or "inconclusive" in found
    assert "empty_group: nobody is in the group" in found


# Invariants


@pytest.mark.parametrize("which", ["units", "shops", "chosen"])
def test_neither_order_nor_library_nor_level_changes_an_answer(which):
    data, given = {
        "units": (UNITS, {}),
        "shops": (table(900, shops=60), {"design": BY_SHOP}),
        "chosen": (CHOSEN, {"design": ADJUSTED}),
    }[which]

    def numbers(rule):
        found = [rule.fraction, rule.validation.p_value, *shown(rule.everybody)[1:]]
        found += [*shown(rule.treated), *(one.net_benefit for one in rule.shares)]
        return [math.nan if one is None else one for one in found]

    first = numbers(targeting.rule(data, spec(**given), vary_by=VARY, fraction=[0.3, 0.6]))
    shuffled = data.sample(fraction=1.0, shuffle=True, seed=1)
    raised = data.with_columns(y=pl.col("y") + 2.0**30)
    for other in (shuffled, data.to_pandas(), data.to_arrow(), raised):
        again = numbers(targeting.rule(other, spec(**given), vary_by=VARY, fraction=[0.3, 0.6]))
        assert again == pytest.approx(first, rel=1e-5, nan_ok=True)
    whole = targeting.validate(data, spec(**given), vary_by=VARY)
    for size in (1e-160, 1e140):
        scaled = data.with_columns(y=pl.col("y") * size)
        small = targeting.validate(scaled, spec(**given), vary_by=VARY)
        assert small.average.effect_upper / size == pytest.approx(whole.average.effect_upper)
        assert small.p_value == whole.p_value


def test_a_frame_comes_back_in_the_library_of_the_data():
    found = targeting.validate(UNITS.to_pandas(), spec(), vary_by=VARY)
    frame = found.to_frame()
    assert type(frame).__module__.startswith("pandas") and len(frame) == 5
    assert len(found.to_frame("profile")) == 4
    assert targeting.fit(UNITS, spec(), vary_by=VARY).to_frame().shape[0] == 4


# Refusals


def _with(**columns) -> pl.DataFrame:
    return UNITS.with_columns(**columns)


ROW = pl.arange(0, 600)
TWO = {"metrics": [incr.mean("y"), incr.mean("spend")]}
NEW = np.flatnonzero((UNITS["arm"] == "new").to_numpy()).tolist()
FEW = pl.when(ROW.is_in([*NEW[:1], *(at for at in range(9) if at not in NEW)]))
THREE = pl.when(ROW % 3 == 0).then(pl.lit("third")).otherwise(pl.col("arm"))
TWIN = SHOPS.with_columns(
    plan=pl.when(pl.col("shop") < "s02").then(pl.lit("rare")).otherwise("plan")
)
LIMITED = incr.Observational(adjust=["spend"], max_imbalance=0.1)
STRICT = incr.Observational(adjust=["spend"], min_overlap=0.3)
LOWER = [incr.mean("y", better="lower")]
OF_SHOP = incr.Observational(adjust=["shop"], cluster="shop")
ONE_NEW = UNITS.filter((pl.col("arm") == "old") | (ROW == NEW[0]))
WIDE = {f"x{i}": pl.Series(np.random.default_rng(i).normal(size=80)) for i in range(5)}
REFUSED = {  # the call, its table, its spec, its options, the code
    "a ratio": ("fit", UNITS, {"metrics": [incr.ratio("y", "spend")]}, {}, "unsupported"),
    "which metric": ("fit", UNITS, TWO, {}, "missing_option"),
    "an unknown metric": ("fit", UNITS, {}, {"metric": "z"}, "unknown_metric"),
    "nothing to vary by": ("fit", UNITS, {}, {"vary_by": []}, "missing_option"),
    "a name for a list": ("fit", UNITS, {}, {"vary_by": "spend"}, "invalid_option"),
    "the outcome": ("fit", UNITS, {}, {"vary_by": ["y"]}, "conflicting_option"),
    "the clusters": (
        "fit",
        SHOPS,
        {"design": BY_SHOP},
        {"vary_by": ["shop"]},
        "conflicting_option",
    ),
    "clusters that explain": ("validate", SHOPS, {"design": OF_SHOP}, {}, "conflicting_option"),
    "no such column": ("fit", UNITS, {}, {"vary_by": ["age"]}, "unknown_column"),
    "chosen arms": ("fit", CHOSEN, {"design": ADJUSTED}, {}, "unsupported"),
    "rows by segment": ("validate", UNITS, {"by": "plan"}, {"vary_by": ["spend"]}, "unsupported"),
    "one side": ("validate", UNITS, {"alternative": "greater"}, {}, "unsupported"),
    "one group": ("validate", UNITS, {}, {"groups": 1}, "out_of_range"),
    "no ids": ("validate", UNITS, {"unit": None}, {}, "missing_option"),
    "three arms": ("fit", _with(arm=THREE), {}, {}, "unsupported"),
    "a gap": ("fit", _with(spend=pl.when(ROW > 0).then("spend")), {}, {}, "missing_values"),
    "a constant": ("fit", _with(spend=pl.lit(1.0)), {}, {}, "unusable_model"),
    "nothing to explain": ("fit", _with(y=pl.lit(2.0)), {}, {}, "unusable_model"),
    "a copy of the metric": ("fit", _with(spend=pl.col("y") * 2.0), {}, {}, "unusable_model"),
    "a level of one shop an arm": ("fit", TWIN, {"design": BY_SHOP}, {}, "unusable_model"),
    "too wide": (
        "fit",
        UNITS[:80].with_columns(**WIDE),
        {},
        {"vary_by": [*WIDE]},
        "unusable_model",
    ),
    "too few units": ("validate", ONE_NEW, {}, {}, "too_few_units"),
    "no overlap": ("validate", CHOSEN, {"design": STRICT}, {}, "no_overlap"),
    "a balance rule": ("validate", CHOSEN, {"design": LIMITED}, {}, "unsupported"),
    "a share above one": ("rule", UNITS, {}, {"fraction": 40}, "out_of_range"),
    "a share of nobody": ("rule", UNITS, {}, {"fraction": 0.0}, "out_of_range"),
    "a share twice": ("rule", UNITS, {}, {"fraction": [0.2, 0.2]}, "invalid_option"),
    "a metric that should fall": ("rule", UNITS, {"metrics": LOWER}, {}, "unsupported"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_request_without_an_answer_is_refused_with_a_way_on(name):
    call, data, declared, ask, code = REFUSED[name]
    ask = {"vary_by": VARY} | ({"fraction": 0.4} if call == "rule" else {}) | ask
    with pytest.raises(incr.IncrError) as refused:
        getattr(targeting, call)(data, spec(**declared), **ask)
    error = refused.value
    assert error.code == code and error.route
    for again in (copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
        assert (again.code, again.route, str(again)) == (error.code, error.route, str(error))


def test_a_level_that_one_unit_decides_is_named():
    data = _with(plan=FEW.then(pl.lit("few")).otherwise(pl.col("plan")))
    with pytest.raises(incr.InvalidData, match="plan=few"):
        targeting.fit(data, spec(), vary_by=VARY)


def test_new_units_need_what_the_model_knows():
    rule = targeting.rule(UNITS, spec(), vary_by=VARY, fraction=0.4)
    with pytest.raises(incr.InvalidArgument):
        rule.predict(UNITS.drop("plan"))
    with pytest.raises(incr.InvalidData):
        rule.predict(_with(plan=pl.lit(None, dtype=pl.String)))
    steep = targeting.rule(_with(y=pl.col("y") * 1e9), spec(), vary_by=VARY, fraction=0.4)
    with pytest.raises(incr.OutOfRange):
        steep.predict(_with(spend=pl.lit(1e305)))
