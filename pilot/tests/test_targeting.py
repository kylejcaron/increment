"""Effect models and targeting: every number against its formula written out here.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

import copy
import json
import math
import pickle
from zlib import crc32

import incr
import numpy as np
import polars as pl
import pytest
from incr import targeting
from scipy import stats

VARY = ["spend", "plan"]


def table(n=600, seed=3, shops=0, *, chosen=False, slope=1.5) -> pl.DataFrame:
    """Units whose effect grows with what they spend; in shops, each shop has one arm."""
    rng = np.random.default_rng(seed)
    shop = np.arange(n) % shops if shops else np.zeros(n, dtype=int)
    z = rng.normal(size=n) + (0.5 * rng.normal(size=shops)[shop] if shops else 0.0)
    plan = np.array(["free", "pro", "team"])[rng.integers(0, 3, n)]
    treated = shop % 2 == 1 if shops and not chosen else rng.random(n) < 0.5
    if chosen:
        treated = rng.random(n) < 1.0 / (1.0 + np.exp(-0.8 * z))
    noise = rng.normal(size=n) + (rng.normal(size=shops)[shop] * 0.5 if shops else 0.0)
    y = 20.0 + z + 0.5 * (plan == "pro") + treated * (1.0 + slope * z) + noise
    ids = [f"u{i}" for i in range(n)]
    arm = np.where(treated, "new", "old")
    columns = {"id": ids, "arm": arm, "y": y, "spend": 10.0 + 3.0 * z, "plan": plan}
    return pl.DataFrame(columns | {"shop": [f"s{one:02d}" for one in shop]})


def spec(**given) -> incr.Spec:
    known = {"arm": "arm", "control": "old", "unit": "id", "metrics": [incr.mean("y")]}
    return incr.Spec(**(known | given))


UNITS, SHOPS, CHOSEN = table(), table(shops=30), table(900, chosen=True)
MANY = table(900, shops=60, slope=2.5)
BY_SHOP = incr.Randomized(cluster="shop")
ADJUSTED = incr.Observational(adjust=["spend", "plan"], min_overlap=0.05, trim=True)


def held_out(keys) -> np.ndarray:
    return np.array([crc32(key.encode()) % 2 == 1 for key in keys])


def apart(a, b) -> tuple[float, float]:
    """Two means' difference and its error."""
    return a.mean() - b.mean(), math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def design(data, w) -> np.ndarray:
    """The regression's columns: 1, arm, covariates less their mean, and those times the arm."""
    spend = data["spend"].to_numpy()
    levels = [
        name for name, _ in sorted(data["plan"].value_counts().rows(), key=lambda r: (-r[1], r[0]))
    ]
    known = [(spend - spend.mean()) / spend.std(ddof=1)]
    known += [(data["plan"] == level).to_numpy() * 1.0 for level in levels[1:]]
    known = np.column_stack(known)
    known -= w @ known / w.sum()
    d = (data["arm"] == "new").to_numpy() * 1.0
    return np.column_stack([np.ones(len(d)), d, known, d[:, None] * known])


# The model (§2)


@pytest.mark.parametrize("weigh", [None, "units", "clusters"])
def test_the_model_is_least_squares_with_a_robust_error(weigh):
    """`weigh` None: units assigned one by one, HC2; else sums by cluster."""
    data = UNITS if weigh is None else SHOPS.filter(pl.arange(0, 600) % 90 != 5)
    shop, y = data["shop"].to_numpy(), data["y"].to_numpy()
    size = np.array([(shop == one).sum() for one in shop])
    w = 1.0 / size if weigh == "clusters" else np.ones(len(y))
    z = design(data, w)
    inverse = np.linalg.inv(z.T @ (w[:, None] * z))
    b = inverse @ z.T @ (w * y)
    left = y - z @ b
    if weigh is None:
        hat = np.einsum("ij,jk,ik->i", z, inverse, z)
        middle, df = z.T @ ((left**2 / (1.0 - hat))[:, None] * z), len(y) - z.shape[1]
        found = targeting.fit(data, spec(), vary_by=VARY)
    else:
        sums = [((w * left)[shop == one, None] * z[shop == one]).sum(axis=0) for one in set(shop)]
        middle, df = 30 / 29 * sum(np.outer(one, one) for one in sums), 29
        found = targeting.fit(data, spec(design=BY_SHOP), vary_by=VARY, weigh=weigh)
    v = inverse @ middle @ inverse
    at = [1, 5, 6, 7]
    half = stats.t.isf(0.025, df) * np.sqrt(np.diag(v)[at])
    assert [row.change for row in found.rows] == pytest.approx(b[at], rel=1e-9)
    assert [row.change_upper - row.change for row in found.rows] == pytest.approx(half, rel=1e-9)
    wald = b[at[1:]] @ np.linalg.inv(v[np.ix_(at[1:], at[1:])]) @ b[at[1:]]
    p = stats.chi2.sf(wald, 3) if weigh is None else stats.f.sf(wald / 3, 3, 29)
    assert found.varies_p == pytest.approx(p, rel=1e-6, abs=0.0)


def test_the_effect_at_a_point_and_between_two():
    found = targeting.fit(UNITS, spec(), vary_by=VARY)
    units = [{"spend": 14.0, "plan": "pro"}, {"spend": 6.0, "plan": "free"}]
    one, other = (found.effect(unit) for unit in units)
    gap = found.effect(*units)
    assert gap.point == pytest.approx(one.point - other.point)
    assert gap.se < one.se + other.se and gap.lower < gap.point < gap.upper
    assert found.predict(pl.DataFrame(units)) == pytest.approx([one.point, other.point])
    kiosk = found.effect({"spend": 14.0, "plan": "kiosk"})  # never seen: as the commonest level
    commonest = UNITS["plan"].value_counts(sort=True)["plan"][0]
    assert kiosk == found.effect({"spend": 14.0, "plan": commonest})
    same = found.effect(units[0], units[0])
    assert (same.point, same.lower, same.upper) == (0.0, 0.0, 0.0)


def test_a_slope_that_bends():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 10.0, 4000)
    treated = rng.random(4000) < 0.5
    y = treated * np.where(x > 5.0, 3.0 * (x - 5.0), 0.0) + rng.normal(0.0, 0.1, 4000)
    data = pl.DataFrame(
        {"id": np.arange(4000), "arm": np.where(treated, "new", "old"), "y": y, "x": x}
    )
    for knots in ([5.0], 1):  # one knot is put at the median
        found = targeting.fit(data, spec(), vary_by=["x"], knots={"x": knots})
        effects = [found.effect({"x": x}).point for x in (2.0, 5.0, 8.0)]
        assert effects == pytest.approx([0.0, 0.0, 9.0], abs=0.15)
    assert found.rows[2].column == f"x above {np.median(x):.6g}"
    sharp = data.with_columns(y=treated * np.maximum(x - 5.0, 0.0) + rng.normal(0.0, 1e-3, 4000))
    found = targeting.fit(sharp, spec(), vary_by=["x"], knots={"x": [2.0, 5.0]})
    effects = [found.effect({"x": x}).point for x in (4.5, 5.0, 5.5)]
    assert effects == pytest.approx([0.0, 0.0, 0.5], abs=1e-3)


def test_a_covariate_that_follows_from_another_is_left_out_and_named():
    data = UNITS.with_columns(twice=2.0 * pl.col("spend"))
    found = targeting.fit(data, spec(), vary_by=["spend", "twice"])
    alone = targeting.fit(UNITS, spec(), vary_by=["spend"])
    assert [row.reason for row in found.rows] == [None, None, "redundant_covariates"]
    assert found.predict(data) == pytest.approx(alone.predict(UNITS))


# The check on other units (§3 to §5)


def by_hand(data, vary_by=VARY):
    """The held-out half in the order of its predictions, with what each unit says."""
    aside = held_out(data["id"])
    model = targeting.fit(data.filter(~aside), spec(), vary_by=vary_by)
    held = data.filter(aside)
    s, y = model.predict(held), held["y"].to_numpy()
    d = (held["arm"] == "new").to_numpy()
    says = (y - y.mean()) * (d - d.mean()) / (d.mean() * (1.0 - d.mean()))
    return s, y, d, says, held


def test_every_number_of_the_check_comes_from_units_the_model_never_saw():
    s, y, d, says, held = by_hand(UNITS)
    found = targeting.validate(UNITS, spec(alpha=0.1), vary_by=VARY, groups=4)
    assert (found.fitted_on, found.held_out) == (600 - len(s), len(s))
    group = np.digitize(s, np.quantile(s, [0.25, 0.5, 0.75]), right=True)
    for g, row in enumerate(found.groups):
        inside = group == g
        change, se = apart(y[inside & d], y[inside & ~d])
        half = stats.norm.isf(0.1 / 4 / 2) * se
        assert (row.n, row.confidence) == (inside.sum(), 0.975)
        assert [row.effect, row.effect_lower, row.effect_upper] == pytest.approx(
            [change, change - half, change + half]
        )
    change, se = apart(y[d], y[~d])
    assert (found.average.value, found.average.se) == pytest.approx((change, se))
    people = {"spend": held["spend"].to_numpy()}
    people |= {
        f"plan={one}": (held["plan"] == one).to_numpy() * 1.0 for one in ("free", "pro", "team")
    }
    assert [row.covariate for row in found.profile] == list(people)
    for row, x in zip(found.profile, people.values(), strict=True):
        change, se = apart(x[group == 3], x[group == 0])
        assert (row.diff, row.se) == pytest.approx((change, se))
        assert row.diff_upper - row.diff == pytest.approx(stats.norm.isf(0.1 / 4 / 2) * se)


def test_the_ranking_is_the_area_under_what_its_top_gains():
    s, _, _, says, _ = by_hand(UNITS)
    top = says[np.argsort(-s)]
    m = len(top)
    gains = np.array([top[:j].mean() - top.mean() for j in range(1, m + 1)])
    found = targeting.validate(UNITS, spec(), vary_by=VARY)
    assert found.autoc.value == pytest.approx(gains.mean())
    assert found.qini.value == pytest.approx((gains * np.arange(1, m + 1) / m).mean())
    # The weight of each rank is what one unit more at it adds to the area.
    weight = np.array([sum(1.0 / j for j in range(k, m + 1)) for k in range(1, m + 1)]) - 1.0
    moves = weight * top
    se = moves.std(ddof=1) / math.sqrt(m)
    assert found.autoc.p_value == pytest.approx(
        stats.norm.sf(found.autoc.value / se), rel=1e-6, abs=0.0
    )
    assert found.finding == "confirmed"
    flat = targeting.validate(table(slope=0.0), spec(), vary_by=VARY)
    assert flat.finding == "inconclusive"


def test_equal_predictions_stand_together():
    found = targeting.validate(UNITS, spec(), vary_by=["plan"])
    sizes = [row.n for row in found.groups]
    held = UNITS.filter(held_out(UNITS["id"]))["plan"].value_counts()["count"].to_list()
    assert sorted(size for size in sizes if size) == sorted(held)
    s = by_hand(UNITS, ["plan"])[0]
    group = np.digitize(s, np.quantile(s, [0.2, 0.4, 0.6, 0.8]), right=True)
    assert sizes == np.bincount(group, minlength=5).tolist()  # those at a cut are below it
    empty = found.groups[sizes.index(0)]
    assert (empty.effect, empty.reason) == (None, "empty_group")
    turned = targeting.validate(UNITS[::-1], spec(), vary_by=["plan"])
    assert turned.autoc.value == pytest.approx(found.autoc.value, rel=1e-9)


class Chance:
    """The true chance of the new arm."""

    def fit(self, x, y):
        pass

    def predict(self, x):
        return 1.0 / (1.0 + np.exp(-0.5 * x[:, 0]))


class Line:
    """The outcome of an arm, a line in the only covariate."""

    def fit(self, x, y):
        self.line = np.polyfit(x[:, 0], y, 1)

    def predict(self, x):
        return np.polyval(self.line, x[:, 0])


def test_units_that_chose_their_arm_are_weighed_by_the_choice():
    """With next to no noise the model of an arm is right, and a unit says its own effect."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=800)
    treated = Chance().predict(x[:, None]) > rng.random(800)
    ids = [f"a{i}" for i in range(800)]
    columns = {
        "id": ids,
        "arm": np.where(treated, "new", "old"),
        "y": x + treated * (2.0 + x) + rng.normal(0.0, 1e-7, 800),
        "x": x,
    }
    data = pl.DataFrame(columns)
    chosen = incr.Observational(adjust=["x"], method="aipw", propensity=Chance, outcome=Line)
    found = targeting.validate(data, spec(design=chosen), vary_by=["x"])
    effect = 2.0 + np.sort(x[held_out(ids)])
    group = np.digitize(effect, np.quantile(effect, [0.2, 0.4, 0.6, 0.8]), right=True)
    assert found.average.value == pytest.approx(effect.mean(), rel=1e-5)
    assert found.average.se == pytest.approx(effect.std(ddof=1) / math.sqrt(len(effect)), rel=1e-5)
    expected = [effect[group == g].mean() for g in range(5)]
    assert [row.effect for row in found.groups] == pytest.approx(expected, rel=1e-5)
    # A model of the outcome that knows nothing leaves the weights alone to correct the choice.
    blind = incr.Observational(adjust=["x"], method="aipw", propensity=Chance, outcome=Blind)
    rough = targeting.validate(data, spec(design=blind), vary_by=["x"]).average
    y, d, p = (
        one[held_out(ids)] for one in (data["y"].to_numpy(), treated, Chance().predict(x[:, None]))
    )
    says = np.where(d, y / p, -y / (1.0 - p))
    assert rough.value == pytest.approx(says.mean())
    # Units without a chance of either arm are left out, at both ends.
    chances = {"min_overlap": 0.4, "trim": True, "propensity": Chance, "outcome": Blind}
    some = incr.Observational(adjust=["x"], method="aipw", **chances)
    trimmed = targeting.validate(data, spec(design=some), vary_by=["x"])
    inside = (p >= 0.4) & (p <= 0.6)
    assert (trimmed.left_out, trimmed.held_out) == ((~inside).sum(), inside.sum())
    assert trimmed.average.value == pytest.approx(says[inside].mean())


class Apart(Line):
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
    ask = {"vary_by": ["plan"], "fraction": [0.3, 0.6], "seed": 2}
    targeting.rule(data, spec(design=design), **ask, **({"draws": 20} if cluster else {}))


class Blind(Line):
    """No idea of the outcome."""

    def predict(self, x):
        return np.zeros(len(x))


def test_a_confounded_comparison_is_corrected_and_says_what_it_rests_on():
    raw = targeting.validate(CHOSEN, spec(), vary_by=["spend"])
    found = targeting.validate(CHOSEN, spec(design=ADJUSTED), vary_by=["spend"])
    assert abs(found.average.value - 1.0) < 0.25 < raw.average.value - 1.0
    assert "'spend', 'plan' explain every reason" in repr(found)
    strict = incr.Observational(adjust=["spend"], min_overlap=0.3, trim=True)
    trimmed = targeting.validate(CHOSEN, spec(design=strict), vary_by=["spend"])
    assert trimmed.left_out > 0
    assert trimmed.held_out + trimmed.left_out == held_out(CHOSEN["id"]).sum()
    assert "left out" in repr(trimmed)


# Over clusters (§6)


def of_clusters(y, d, says, s, w, shop, x):
    """Every number for one set of units, from its definition: value and error."""
    p = w / w.sum()
    values = np.unique(s)
    share = np.array([w[s <= value].sum() for value in values]) / w.sum()
    cuts = [values[np.flatnonzero(share >= q - 1e-9)[0]] for q in (1 / 3, 2 / 3)]
    group = np.digitize(s, cuts, right=True)

    def moves(v, inside):
        own = np.where(inside, w, 0.0) / w[inside].sum()
        return own @ v, {one: (own * (v - own @ v))[shop == one].sum() for one in set(shop[inside])}

    def error(own):
        return math.sqrt(len(own) / (len(own) - 1) * sum(one**2 for one in own.values()))

    def gap(v, a, b):
        (one, of_a), (other, of_b) = moves(v, a), moves(v, b)
        if set(of_a) & set(of_b):
            both = {k: of_a.get(k, 0.0) - of_b.get(k, 0.0) for k in {*of_a, *of_b}}
            return one - other, error(both)
        return one - other, math.hypot(error(of_a), error(of_b))

    found = []
    for weigh in (lambda q: -np.log(q) - 1.0, lambda q: 0.5 - q):
        # A block of equal predictions covers the ranks a to b, and has their average weight.
        ranks = np.empty(len(s))
        for value in values:
            a, b = p[s > value].sum(), p[s >= value].sum()
            q = a + (b - a) * (np.arange(4000) + 0.5) / 4000
            ranks[s == value] = weigh(q).mean()
        products = (ranks - p @ ranks) * (says - p @ says)
        value, own = moves(products, w > 0)
        found.append((value, error(own)))
    found += [gap(y, (group == g) & d, (group == g) & ~d) for g in range(3)]
    return [*found, gap(x, group == 2, group == 0)]


@pytest.mark.parametrize("weigh", ["units", "clusters"])
def test_an_interval_over_clusters_is_the_wider_of_two_resamplings(weigh):
    data = SHOPS.filter(pl.arange(0, 600) % 90 != 5)
    keys = np.array(sorted(set(data["shop"])))
    aside = held_out(data["shop"])
    ask = {"vary_by": ["spend"], "weigh": weigh}
    model = targeting.fit(data.filter(~aside), spec(design=BY_SHOP), **ask)
    held, keys = data.filter(aside), keys[held_out(keys)]
    s, y, x = model.predict(held), held["y"].to_numpy(), held["spend"].to_numpy()
    d, shop = (held["arm"] == "new").to_numpy(), held["shop"].to_numpy()

    def of(drawn):
        """The numbers of these clusters, one that was drawn twice being two."""
        rows = [np.flatnonzero(shop == one) for one in drawn]
        at, place = np.concatenate(rows), np.repeat(np.arange(len(rows)), list(map(len, rows)))
        size = np.bincount(place)[place]
        w = 1.0 / size if weigh == "clusters" else np.ones(len(at))
        mean, share = w @ y[at] / w.sum(), w @ d[at] / w.sum()
        says = (y[at] - mean) * (d[at] - share) / (share * (1.0 - share))
        return np.array(of_clusters(y[at], d[at], says, s[at], w, place, x[at]))

    known, draws, rng = of(keys), 39, np.random.default_rng(5)
    arms = {one: d[shop == one][0] for one in keys}
    strata = [[k for k in keys if arms[k] == arm] for arm in dict.fromkeys(arms.values())]
    places = [np.array([list(keys).index(one) for one in own]) for own in strata]
    again = np.array(
        [
            of(keys[np.concatenate([rng.choice(own, len(own)) for own in places])])
            for _ in range(draws)
        ]
    )
    without = np.array([of([k for k in keys if k != gone])[:, 0] for gone in keys])
    ends = []
    df, count = min(map(len, strata)) - 1, len(keys)
    for j, family in enumerate([1, 1, 3, 3, 3, 1]):
        (value, se), alpha = known[j], 0.4
        roots = np.sort((again[:, j, 0] - value) / again[:, j, 1])
        tail = math.floor((draws + 1) * alpha / (2 * family) + 1e-9)
        deleted = math.sqrt((count - 1) / count * ((value - without[:, j]) ** 2).sum())
        half = stats.t.isf(alpha / (2 * family), df) * deleted
        p = max((1 + (roots >= value / se).sum()) / (draws + 1), stats.t.sf(value / deleted, df))
        lower = min(value - se * roots[-tail], value - half)
        ends.append((value, lower, max(value - se * roots[tail - 1], value + half), p))
    found = targeting.validate(
        data, spec(design=BY_SHOP, alpha=0.4), groups=3, draws=draws, seed=5, **ask
    )
    ranks = [(one.value, one.lower, one.upper, one.p_value) for one in (found.autoc, found.qini)]
    assert ranks == [pytest.approx(one, rel=2e-3, abs=2e-3) for one in ends[:2]]
    rows = [(row.effect, row.effect_lower, row.effect_upper) for row in found.groups]
    rows += [(row.diff, row.diff_lower, row.diff_upper) for row in found.profile]
    assert rows == [pytest.approx(one[:3], rel=1e-9) for one in ends[2:]]
    shares = [row.confidence for row in (found.autoc, *found.groups, *found.profile)]
    assert shares == pytest.approx([0.6, *[1.0 - 0.4 / 3] * 3, 0.6])
    assert found.clusters == count
    # The average effect has its plain interval, on what each shop moves the two means by.
    size = np.array([(shop == one).sum() for one in shop])
    w, squares, freedom = 1.0 / size if weigh == "clusters" else np.ones(len(y)), 0.0, 0.0
    for arm in (d, ~d):
        own = w[arm] / w[arm].sum()
        left = own * (y[arm] - own @ y[arm])
        moves = np.array([left[shop[arm] == one].sum() for one in set(shop[arm])])
        square = len(moves) / (len(moves) - 1) * (moves @ moves)
        squares, freedom = squares + square, freedom + square**2 / (len(moves) - 1)
    half = stats.t.isf(0.2, squares**2 / freedom) * math.sqrt(squares)
    average = found.average
    assert average.se == pytest.approx(math.sqrt(squares))
    assert average.upper - average.value == pytest.approx(half)


def test_a_number_over_clusters_that_cannot_be_given_says_why():
    few = targeting.validate(SHOPS, spec(design=BY_SHOP), vary_by=["spend"], draws=20)
    assert few.autoc.reason == "too_few_draws"  # the level needs 40, and there is still a p-value
    assert few.autoc.lower is None and few.autoc.p_value is not None
    tied = SHOPS.with_columns(
        plan=pl.when(pl.col("shop") < "s15").then(pl.lit("a")).otherwise(pl.lit("b"))
    )
    found = targeting.validate(tied, spec(design=BY_SHOP), vary_by=["plan"], groups=3, draws=60)
    assert {row.reason for row in found.groups} >= {"empty_group"}
    aside = pl.Series(held_out(SHOPS["shop"]))
    alike = SHOPS.with_columns(plan=pl.when(aside).then(pl.lit("a")).otherwise(pl.col("plan")))
    found = targeting.validate(alike, spec(design=BY_SHOP), vary_by=["plan"], draws=60)
    assert (found.finding, found.autoc.reason) == ("unavailable", "tied_predictions")
    odd = [shop for shop in sorted(set(SHOPS["shop"])) if held_out([shop])[0]]
    treated = [shop for shop in odd if int(shop[1:]) % 2]
    small = SHOPS.filter(~pl.col("shop").is_in(treated[1:]))
    found = targeting.validate(small, spec(design=BY_SHOP), vary_by=["spend"], draws=99)
    assert found.finding == "unavailable" and found.autoc.reason == "too_few_clusters"
    assert found.average.value is not None and found.average.lower is None


def test_a_draw_of_one_shop_alone_does_not_break_an_interval():
    """Three shops of an arm are at times one drawn three times, which then has no error."""
    odd = [shop for shop in sorted(set(SHOPS["shop"])) if held_out([shop])[0]]
    kept = [[shop for shop in odd if int(shop[1:]) % 2 == arm][:3] for arm in (0, 1)]
    data = SHOPS.filter(~pl.Series(held_out(SHOPS["shop"])) | pl.col("shop").is_in(sum(kept, [])))
    found = targeting.validate(data, spec(design=BY_SHOP), vary_by=["spend"], groups=2, draws=199)
    ends = [end for row in found.groups for end in (row.effect_lower, row.effect_upper)]
    assert found.clusters == 6 and all(map(math.isfinite, ends))


def test_clusters_that_hold_both_arms_move_them_together():
    data = table(900, shops=30, chosen=True)
    grouped = incr.Observational(
        adjust=["spend", "plan"], cluster="shop", min_overlap=0.02, trim=True
    )
    found = targeting.validate(data, spec(design=grouped), vary_by=["spend"], draws=99)
    aside = held_out(data["shop"])
    assert found.held_out + found.left_out == aside.sum()
    assert abs(found.average.value - 1.0) < 0.4 and found.finding == "confirmed"
    assert found.average.reason is None


# The rule (§7)


def test_a_rule_treats_the_top_share_and_is_judged_on_other_units():
    s, y, d, says, held = by_hand(UNITS)
    rule = targeting.rule(UNITS, spec(), vary_by=VARY, fraction=0.3)
    treated = s >= np.quantile(s, 0.7)
    assert rule.finding == "target" and rule.reached == pytest.approx(treated.mean())
    assert rule.effect == pytest.approx(y[treated & d].mean() - y[treated & ~d].mean())
    assert rule.gain == pytest.approx(says[treated].mean() - says.mean())
    assert (rule.predict(held) == treated).all()
    for share, answer in ((0.0, False), (1.0, True)):
        assert (
            targeting.rule(UNITS, spec(), vary_by=VARY, fraction=share).predict(held) == answer
        ).all()


def test_an_unconfirmed_rule_acts_only_when_told_to():
    data = table(slope=0.0)
    rule = targeting.rule(data, spec(), vary_by=VARY, fraction=0.3)
    assert (rule.finding, rule.effect, rule.gain) == ("treat_alike", None, None)
    with pytest.raises(incr.Unsupported) as refused:
        rule.predict(data)
    assert "unconfirmed=True" in refused.value.route
    assert 0.2 < rule.predict(data, unconfirmed=True).mean() < 0.4


def test_whole_clusters_are_treated_until_one_does_not_fit():
    rule = targeting.rule(MANY, spec(design=BY_SHOP), vary_by=["spend"], fraction=0.5, draws=99)
    assert rule.whole_clusters and rule.finding == "target"
    # The mean predictions fall from shop a to d; c has three units and does not fit.
    new = pl.DataFrame(
        {"shop": list("ddcccbaaaa"), "spend": [11.0] * 2 + [15] * 3 + [18] + [19] * 4}
    )
    assert rule.predict(new).tolist() == [False] * 5 + [True] * 5
    ask = {"vary_by": ["spend"], "draws": 99, "weigh": "clusters"}
    alike = targeting.rule(MANY, spec(design=BY_SHOP), fraction=0.25, **ask)
    assert alike.predict(new).tolist() == [False] * 6 + [True] * 4
    tied = new.with_columns(spend=pl.lit(5.0))
    assert set(tied.filter(rule.predict(tied))["shop"]) == {"a", "b"}


def test_a_rule_over_clusters_may_treat_their_units_one_by_one():
    data = MANY.filter(pl.arange(0, 900) % 90 != 5)
    ask = {"vary_by": ["spend"], "weigh": "clusters"}
    rule = targeting.rule(data, spec(design=BY_SHOP), fraction=0.3, draws=99, deploy="units", **ask)
    aside = held_out(data["shop"])
    model = targeting.fit(data.filter(~aside), spec(design=BY_SHOP), **ask)
    held = data.filter(aside)
    s, shop = model.predict(held), held["shop"].to_numpy()
    w = np.array([1.0 / (shop == one).sum() for one in shop])
    order = np.argsort(s)
    least = s[order][np.flatnonzero(np.cumsum(w[order]) / w.sum() >= 0.7 - 1e-12)[0]]
    assert (rule.predict(held) == (s >= least)).all()
    assert rule.reached == pytest.approx(w[s >= least].sum() / w.sum())


def test_the_finding_is_that_of_autoc_whatever_qini_says():
    for seed in range(20):
        data = table(seed=seed, slope=0.2)
        found = targeting.validate(data, spec(), vary_by=["spend"])
        between = (found.autoc.p_value + found.qini.p_value) / 2
        found = targeting.validate(data, spec(alpha=between), vary_by=["spend"])
        assert (found.finding == "confirmed") == (found.autoc.p_value < between)


def test_a_share_is_chosen_on_one_half_and_judged_on_the_other():
    shares, cost, seed, k = (0.2, 0.5, 0.9), 0.8, 11, 3
    rule = targeting.rule(
        UNITS, spec(), vary_by=VARY, fraction=shares, cost=cost, folds=k, seed=seed
    )
    ids, arm = np.array(sorted(UNITS["id"])), dict(UNITS.select("id", "arm").iter_rows())

    def dealt(keys):
        """The keys of each arm, shuffled by one generator, control's first."""
        rng = np.random.default_rng(seed)
        for one in ("old", "new"):
            own = np.array([at for at, key in enumerate(keys) if arm[key] == one])
            rng.shuffle(own)
            yield keys[own]

    aside = {key for own in dealt(ids) for key in own[: round(len(own) / 2)]}
    rest = np.array([key for key in ids if key not in aside])
    fold = {key: at % k for own in dealt(rest) for at, key in enumerate(own)}
    inner = UNITS.filter(~pl.col("id").is_in(list(aside)))
    place = np.array([fold[key] for key in inner["id"]])
    benefit = np.zeros(3)
    for f in range(k):
        held = inner.filter(place == f)
        s = targeting.fit(inner.filter(place != f), spec(), vary_by=VARY).predict(held)
        y, d = held["y"].to_numpy(), (held["arm"] == "new").to_numpy()
        says = (y - y.mean()) * (d - d.mean()) / (d.mean() * (1.0 - d.mean()))
        benefit += [((says - cost) * (s >= np.quantile(s, 1.0 - share))).sum() for share in shares]
    assert [one.net_benefit for one in rule.shares] == pytest.approx(benefit / len(inner))
    assert (
        rule.fraction
        == shares[benefit.argmax()]
        == next(o.fraction for o in rule.shares if o.chosen)
    )
    assert (rule.chosen_on, rule.validation.fitted_on) == (len(inner), len(inner))
    assert rule.validation.held_out == len(aside)
    model = targeting.fit(inner, spec(), vary_by=VARY)
    held = UNITS.filter(pl.col("id").is_in(list(aside)))
    s = model.predict(held)
    assert (rule.predict(held) == (s >= np.quantile(s, 1.0 - rule.fraction))).all()


def test_a_costly_treatment_says_that_nobody_gains():
    rule = targeting.rule(UNITS, spec(), vary_by=["spend"], fraction=[0.5, 0.9], cost=50.0, seed=1)
    assert "treating nobody" in repr(rule)


def test_a_saved_rule_acts_as_before_and_cannot_be_talked_up(tmp_path):
    path = tmp_path / "vip.rule"
    grouped = spec(design=BY_SHOP)
    for data, given in ((UNITS, {}), (MANY, {"draws": 99, "seed": 2})):
        plan = grouped if given else spec()
        rule = targeting.rule(data, plan, vary_by=VARY, knots={"spend": 2}, fraction=0.4, **given)
        rule.save(path)
        again = incr.load(path)
        assert again == rule and repr(again) == repr(rule)
        assert (again.predict(data) == rule.predict(data)).all()
    targeting.rule(table(slope=0.0), spec(), vary_by=VARY, fraction=0.4).save(path)
    saved = json.loads(path.read_text())
    saved["body"]["finding"] = "target"
    path.write_text(json.dumps(saved))
    with pytest.raises(incr.InvalidData) as refused:
        incr.load(path)
    assert refused.value.code == "unreadable"


# Invariants


@pytest.mark.parametrize("which", ["units", "shops", "chosen"])
def test_neither_order_nor_library_nor_level_changes_an_answer(which):
    data, given = {
        "units": (UNITS, {}),
        "shops": (MANY, {"design": BY_SHOP, "alpha": 0.3}),
        "chosen": (CHOSEN, {"design": ADJUSTED}),
    }[which]
    ask = {"vary_by": VARY, "fraction": [0.3, 0.6], "seed": 4}
    ask |= {"draws": 60} if which == "shops" else {}

    def numbers(rule):
        found = [rule.fraction, rule.validation.average.value, rule.validation.autoc.p_value]
        found += [row.effect_upper for row in rule.validation.groups]
        return [*found, *(one.net_benefit for one in rule.shares)]

    first = numbers(targeting.rule(data, spec(**given), **ask))
    shuffled = data.sample(fraction=1.0, shuffle=True, seed=1)
    raised = data.with_columns(y=pl.col("y") + 2.0**30)
    for other in (shuffled, data.to_pandas(), data.to_arrow(), raised):
        again = numbers(targeting.rule(other, spec(**given), **ask))
        assert again == pytest.approx(first, rel=1e-6)
    scaled = data.with_columns(y=pl.col("y") * 1e-9)
    small = targeting.validate(scaled, spec(**given), vary_by=VARY).average
    whole = targeting.validate(data, spec(**given), vary_by=VARY).average
    assert small.upper * 1e9 == pytest.approx(whole.upper, rel=1e-6)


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
ALONE = pl.when(ROW == 0).then(pl.lit("rare")).otherwise(pl.col("plan"))
NEW, OLD = (np.flatnonzero((UNITS["arm"] == arm).to_numpy()).tolist() for arm in ("new", "old"))
FEW = pl.when(ROW.is_in([*NEW[:1], *OLD[:3]])).then(pl.lit("few")).otherwise(pl.col("plan"))
THREE = pl.when(ROW % 3 == 0).then(pl.lit("third")).otherwise(pl.col("arm"))
CALM = incr.Randomized()
REFUSED = {
    "a ratio": ("fit", UNITS, {"metrics": [incr.ratio("y", "spend")]}, {}, "unsupported"),
    "a covariate on the metric": (
        "fit",
        UNITS,
        {"metrics": [incr.mean("y", covariate="spend")]},
        {},
        "unsupported",
    ),
    "which metric": (
        "fit",
        UNITS,
        {"metrics": [incr.mean("y"), incr.mean("spend")]},
        {},
        "missing_option",
    ),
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
    "no such column": ("fit", UNITS, {}, {"vary_by": ["age"]}, "unknown_column"),
    "knots of a category": ("fit", UNITS, {}, {"knots": {"plan": 2}}, "conflicting_option"),
    "falling knots": ("fit", UNITS, {}, {"knots": {"spend": [9.0, 8.0]}}, "invalid_option"),
    "chosen arms": ("fit", CHOSEN, {"design": ADJUSTED}, {}, "unsupported"),
    "rows by segment": ("validate", UNITS, {"by": "plan"}, {"vary_by": ["spend"]}, "unsupported"),
    "one side": ("validate", UNITS, {"alternative": "greater"}, {}, "unsupported"),
    "equal weight": ("validate", UNITS, {}, {"weigh": "clusters"}, "conflicting_option"),
    "a seed for nothing": ("validate", UNITS, {}, {"seed": 7}, "conflicting_option"),
    "one group": ("validate", UNITS, {}, {"groups": 1}, "out_of_range"),
    "no ids": ("validate", UNITS, {"unit": None}, {}, "missing_option"),
    "three arms": ("fit", _with(arm=THREE), {}, {}, "unsupported"),
    "a gap": ("fit", _with(spend=pl.when(ROW > 0).then("spend")), {}, {}, "missing_values"),
    "a constant": ("fit", _with(spend=pl.lit(1.0)), {}, {}, "unusable_model"),
    "a rare level": ("fit", _with(plan=ALONE), {}, {}, "unusable_model"),
    "a unit alone": ("fit", _with(spend=(ROW == 0) * 1.0), {}, {}, "unusable_model"),
    "nothing to explain": ("fit", _with(y=pl.lit(2.0)), {}, {}, "unusable_model"),
    "too wide": ("fit", UNITS, {}, {"knots": {"spend": 40}}, "unusable_model"),
    "a level in one shop of each arm": (
        "fit",
        SHOPS.with_columns(
            plan=pl.when(pl.col("shop") < "s02").then(pl.lit("rare")).otherwise("plan")
        ),
        {"design": BY_SHOP},
        {},
        "unusable_model",
    ),
    "a level with one treated unit": ("fit", _with(plan=FEW), {}, {}, "unusable_model"),
    "a level with one unit": (
        "fit",
        _with(plan=ALONE),
        {},
        {"vary_by": ["spend"], "adjust": ["plan"]},
        "unusable_model",
    ),
    "a copy of the metric": ("fit", _with(spend=pl.col("y") * 2.0), {}, {}, "unusable_model"),
    "the clusters among what explains the choice": (
        "validate",
        SHOPS,
        {"design": incr.Observational(adjust=["shop"], cluster="shop")},
        {},
        "conflicting_option",
    ),
    "a twin over shops": (
        "fit",
        SHOPS.with_columns(twin=pl.col("spend") * 2.0),
        {"design": BY_SHOP},
        {"vary_by": ["spend", "twin"]},
        "unusable_model",
    ),
    "too few units": ("validate", UNITS[:6], {}, {}, "too_few_units"),
    "no overlap": (
        "validate",
        CHOSEN,
        {"design": incr.Observational(adjust=["spend"], min_overlap=0.3)},
        {},
        "no_overlap",
    ),
    "a balance rule": (
        "validate",
        CHOSEN,
        {"design": incr.Observational(adjust=["spend"], max_imbalance=0.1)},
        {},
        "unsupported",
    ),
    "a share above one": ("rule", UNITS, {}, {"fraction": 40}, "out_of_range"),
    "a share twice": ("rule", UNITS, {}, {"fraction": [0.2, 0.2], "seed": 1}, "invalid_option"),
    "a choice without a seed": ("rule", UNITS, {}, {"fraction": [0.2, 0.4]}, "missing_option"),
    "a cost for one share": ("rule", UNITS, {}, {"cost": 1.0}, "conflicting_option"),
    "a metric that should fall": (
        "rule",
        UNITS,
        {"metrics": [incr.mean("y", better="lower")]},
        {},
        "unsupported",
    ),
    "clusters nobody named": ("rule", UNITS, {}, {"deploy": "clusters"}, "conflicting_option"),
    "a cut through clusters": (
        "rule",
        table(900, shops=30, chosen=True),
        {
            "design": incr.Observational(
                adjust=["spend"], cluster="shop", min_overlap=0.3, trim=True
            )
        },
        {"deploy": "clusters"},
        "no_overlap",
    ),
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


def test_a_rare_level_is_named():
    with pytest.raises(incr.InvalidData, match="plan=few.*1 treated and 3 control"):
        targeting.fit(_with(plan=FEW), spec(), vary_by=VARY)


def test_new_units_need_what_the_model_knows():
    rule = targeting.rule(UNITS, spec(), vary_by=VARY, fraction=0.4)
    with pytest.raises(incr.InvalidArgument):
        rule.predict(UNITS.drop("plan"))
    with pytest.raises(incr.InvalidData):
        rule.predict(_with(plan=pl.lit(None, dtype=pl.String)))
