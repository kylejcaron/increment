"""Units that chose their arm: estimates and errors against formulas written out here, who is
compared, what is said, and what is refused.
"""

import json
import math
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats
from scipy.special import expit

import increment as incr

RNG = np.random.default_rng(5)
N = 900
AGE, PAST = RNG.normal(40.0, 9.0, N), RNG.normal(0.0, 1.0, N)
PLAN = np.array(["free", "pro", "team"])[RNG.integers(0, 3, N)]
PRONE = expit((AGE - 40.0) / 12.0 + 0.4 * PAST + 0.5 * (PLAN == "pro") - 0.3)
CHOSE = RNG.random(N) < PRONE
SPEND = 20.0 + 0.2 * AGE + 2.0 * PAST + 3.0 * (PLAN == "pro") + 1.5 * CHOSE + RNG.normal(0, 2, N)
USERS = pl.DataFrame(
    {
        "id": np.arange(N),
        "arm": np.where(CHOSE, "in", "out"),
        "age": AGE,
        "past": PAST,
        "plan": PLAN,
        "shop": np.arange(N) % 60,
        "chance": PRONE,
        "guess": 25.0 + 0.1 * AGE,
        "spend": SPEND,
        "bought": RNG.random(N) < 0.3 + 0.1 * CHOSE + 0.05 * (PAST > 0),
    }
)
WHOLE = ["age", "past", "plan"]


class First:
    """A model that repeats its first column, whatever it is shown."""

    at = 0

    def fit(self, x, y):
        pass

    def predict(self, x):
        return x[:, self.at]


class Last(First):
    at = -1


KNOWN = {"adjust": ["chance", "guess"], "propensity": First}


def analyze(data=USERS, metrics=None, given=None, **design):
    call = {"arm": "arm", "control": "out", "unit": "id"} | (given or {})
    design = ({} if design.get("method") == "unadjusted" else {"adjust": WHOLE}) | design
    metrics = metrics or [incr.mean("spend")]
    return incr.analyze(data, metrics=metrics, design=incr.Observational(**design), **call)


def noted(result, code):
    return [note for note in result.notes if note.code == code]


# Estimates and errors


def clustered(one, other, cluster):
    """The covariance of two sums, over units or over whole clusters."""
    if cluster is None:
        return float(one @ other)
    found, of = np.unique(cluster, return_inverse=True)
    k, (one, other) = len(found), (np.bincount(of, moves) for moves in (one, other))
    return float(k / (k - 1) * (one @ other))


def reach(cluster):
    """How many errors an interval of 95% extends: Normal, or Student's t over clusters."""
    return stats.norm.ppf(0.975) if cluster is None else stats.t.ppf(0.975, len(set(cluster)) - 1)


def by_hand(method, y, d, e, m, cluster):
    """The change, control's mean and their joint error when the models are known, term by term."""
    ones, zeros, n = d / e, (1 - d) / (1 - e), len(y)
    if method == "iptw":
        m = np.zeros(n)
    rests = [np.sum(w * (y - m)) / w.sum() for w in (zeros, ones)]
    moves = [
        (m - m.mean()) / n + w * (y - m - rest) / w.sum()
        for w, rest in zip((zeros, ones), rests, strict=True)
    ]
    change, moved = rests[1] - rests[0], moves[1] - moves[0]
    if method == "dml":
        left = d - e
        change = np.sum(left * (y - m)) / np.sum(left**2)
        moved = left * (y - m - left * change) / np.sum(left**2)
    errors = [
        clustered(*pair, cluster) for pair in ((moved, moved), (moves[0],) * 2, (moved, moves[0]))
    ]
    return change, m.mean() + rests[0], *errors


@pytest.mark.parametrize(
    ("method", "cluster", "least"),
    [
        ("iptw", None, 0.2),
        ("iptw", "shop", 1e-9),
        ("aipw", None, 1e-9),
        ("aipw", "shop", 0.2),
        ("dml", None, 0.2),
        ("dml", "shop", 1e-9),
    ],
)
def test_the_estimate_is_the_formula_when_the_models_are_known(method, cluster, least):
    given = KNOWN | ({} if method == "iptw" else {"outcome": Last})
    row = analyze(method=method, cluster=cluster, min_overlap=least, trim=True, **given).row()
    kept = (least <= PRONE) & (1 - least >= PRONE)
    labels = None if cluster is None else USERS[cluster].to_numpy()[kept]
    y, d, e, m = (x[kept] for x in (SPEND, CHOSE * 1.0, PRONE, USERS["guess"].to_numpy()))
    change, control, var_change, var_control, cov = by_hand(method, y, d, e, m, labels)
    assert row.diff == pytest.approx(change, rel=1e-10)
    assert row.diff_se == pytest.approx(math.sqrt(var_change), rel=1e-10)
    assert row.lift == pytest.approx(change / control, rel=1e-10)
    z = reach(labels)
    for end in (row.lift_lower, row.lift_upper):  # where the change less that lift is z errors
        error = math.sqrt(var_change - 2 * end * cov + end**2 * var_control)
        assert abs(change - end * control) == pytest.approx(z * error, rel=1e-8)
    assert row.diff_upper - row.diff == pytest.approx(z * math.sqrt(var_change), rel=1e-10)
    assert (row.unadjusted_control, row.n_control) == (y[d == 0].mean(), (d == 0).sum())
    assert row.unadjusted_treatment == y[d == 1].mean()
    if method == "dml":
        assert (row.control, row.treatment) == (None, None)
    else:
        assert row.control == pytest.approx(control, rel=1e-10)
        assert row.treatment / row.control - 1 == pytest.approx(row.lift, rel=1e-9)
        # Kish's size, over units or clusters
        w = d / e if labels is None else np.bincount(labels, d / e)
        assert row.effective_n_treatment == pytest.approx(w.sum() ** 2 / (w @ w), rel=1e-10)
        assert row.largest_weight_treatment == pytest.approx(w.max() / w.sum(), rel=1e-10)


class Linear:
    """Least squares with an intercept, the solution the reference generator also takes."""

    def fit(self, x, y):
        self.b = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]

    def predict(self, x):
        return np.column_stack([np.ones(len(x)), x]) @ self.b


CASES = json.loads((Path(__file__).parent / "references" / "adjustment.json").read_text())["cases"]
FIELD = {"diff": "diff", "diff_se": "diff_se", "lower": "diff_lower", "upper": "diff_upper"}
ADJUSTED = [
    pytest.param(case, method, id=f"{case['name']} / {method}")
    for case in CASES
    for method in case["expected"]
]


@pytest.mark.parametrize(("case", "method"), ADJUSTED)
def test_the_adjusted_results_are_doubleml_and_statsmodels_on_the_same_folds(case, method):
    """Frozen by validation/references/adjustment.py: DoubleML's partially linear model (dml) and
    its interactive model with the ATE score (aipw), and statsmodels' weighted least squares with
    HC0 errors (iptw), all on the same folds. The aipw error is not compared: both sides normalise
    the weights, but the package also centres the residual in the influence (section 2.2 of the
    method note), which DoubleML does not.
    """
    inputs = case["inputs"]
    table = pl.DataFrame({name: values for name, values in inputs.items() if name != "alpha"})
    crossfit = {} if method == "iptw" else {"outcome": Linear, "folds": case["folds"]}
    row = analyze(
        table,
        metrics=[incr.mean("y")],
        given={"alpha": inputs["alpha"]},
        method=method,
        adjust=case["adjust"],
        propensity=First,
        **crossfit,
    ).row()
    for name, value in case["expected"][method].items():
        assert getattr(row, FIELD[name]) == pytest.approx(value, rel=1e-9, abs=0.0)


def test_what_happens_in_one_shared_cluster_moves_the_difference_by_its_shares():
    """Unadjusted, the error is right for each cluster's own noise, so it is exact with one noisy
    cluster: the difference of the shares of the two arms that it holds.
    """
    shop = np.where(np.arange(N) % 7 < 3, np.arange(N) % 60, np.arange(N) // 9 % 50)
    here = shop == 4
    data = USERS.with_columns(shop=shop, spend=10.0 + 3.0 * here)
    row = analyze(data, method="unadjusted", cluster="shop").row()
    shares = [here[chose].mean() for chose in (CHOSE, ~CHOSE)]
    assert row.diff_se == pytest.approx(3.0 * abs(shares[0] - shares[1]), rel=1e-9)
    assert row.diff == pytest.approx(3.0 * (shares[0] - shares[1]), rel=1e-9)
    # The one source of noise moves both arms, so the lift ends where it lies as many errors off.
    arms = [[10 + 3 * (1 + z) * share for share in shares] for z in (-reach(shop), reach(shop))]
    ends = [treatment / control - 1 for treatment, control in arms]
    assert sorted([row.lift_lower, row.lift_upper]) == pytest.approx(sorted(ends), rel=1e-6)


ONE_IN_TEN = np.arange(N) % 10 == 0
SPLIT = {
    "two unequal clusters": (np.where(np.arange(N) % 5 == 0, 1, 2), SPEND),
    # One holds nine tenths of both arms, the others move them against each other.
    "variances of no two numbers": (
        shop := np.where(ONE_IN_TEN, 1 + np.arange(N) // 10 % 6, 0),
        np.where(shop > 0, 10.0 + 2.0 * np.where(CHOSE, 1, -1) * (shop % 2 - 0.5), 10.0),
    ),
}


@pytest.mark.parametrize("shop, spend", SPLIT.values(), ids=SPLIT)
def test_shared_clusters_without_an_exact_error_have_the_plain_one(shop, spend):
    data = USERS.with_columns(shop=shop, spend=spend)
    row = analyze(data, method="unadjusted", cluster="shop").row()
    moves = 0.0
    for arm, sign in ((CHOSE, 1), (~CHOSE, -1)):
        moves = moves + sign * np.where(arm, spend - spend[arm].mean(), 0.0) / arm.sum()
    error = math.sqrt(clustered(moves, moves, shop))
    assert row.diff_se == pytest.approx(error, rel=1e-9)
    assert row.diff_upper - row.diff == pytest.approx(reach(shop) * error, rel=1e-9)
    assert row.p_value is not None


def test_arms_that_share_no_cluster_are_the_cores_comparison():
    data = USERS.with_columns(shop=np.arange(N) % 60 + 100 * CHOSE)
    row = analyze(data, method="unadjusted", cluster="shop").row()
    design = {"design": incr.Randomized(cluster="shop"), "arm": "arm", "control": "out"}
    assigned = incr.analyze(data, metrics=[incr.mean("spend")], **design).row()
    assert (row.lift, row.lift_lower, row.p_value) == (
        assigned.lift,
        assigned.lift_lower,
        assigned.p_value,
    )


ODDS = np.exp(np.column_stack([np.zeros(N), PAST, 0.5 * PAST + 0.2]))
AMONG = ODDS / ODDS.sum(axis=1, keepdims=True)  # the chance of each of three arms
THIRD = (RNG.random(N)[:, None] > np.cumsum(AMONG, axis=1)).sum(axis=1).clip(0, 2)
THREE = USERS.with_columns(
    arm=np.array(["out", "a", "b"])[THIRD],
    **{f"to_{a}": ODDS[:, a] / (1 + ODDS[:, a]) for a in (1, 2)},  # against control alone
)


@pytest.mark.parametrize("cluster", [None, "shop"])
@pytest.mark.parametrize("arms", [2, 3])
def test_the_default_error_counts_the_fitting_of_the_chances(arms, cluster):
    """Against the sandwich of all estimating equations together, from numerical derivatives."""
    x = np.column_stack([np.ones(N), (AGE - 40.0) / 9.0, PAST])
    data, arm = (USERS, CHOSE.astype(int)) if arms == 2 else (THREE, THIRD)
    size = 4 * arms - 3  # three coefficients for each treatment, a mean for each arm

    def equations(theta):
        odds = np.column_stack([np.zeros(N), x @ theta[: size - arms].reshape(-1, 3).T])
        chance = np.exp(odds) / np.exp(odds).sum(axis=1, keepdims=True)
        fits = [
            x * (((arm == a) - expit(odds[:, a])) * ((arm == 0) | (arm == a)))[:, None]
            for a in range(1, arms)
        ]
        at = np.arange(N), arm
        means = np.zeros((N, arms))
        means[at] = (SPEND - theta[size - arms :][arm]) / chance[at]
        return np.column_stack([*fits, means])

    theta = np.zeros(size)
    for _ in range(40):
        slopes = [
            (equations(theta + h).sum(axis=0) - equations(theta - h).sum(axis=0)) / 2e-6
            for h in 1e-6 * np.eye(size)
        ]
        theta = theta - np.linalg.solve(np.array(slopes).T, equations(theta).sum(axis=0))
    moves = equations(theta) @ np.linalg.inv(np.array(slopes).T).T
    # Shops of the last arm alone: its units helped to fit the chances, so they count for both.
    shop = np.where(arm == arms - 1, 100 + np.arange(N) % 10, np.arange(N) % 20)
    data, shops = data.with_columns(shop=shop), None if cluster is None else shop
    rows = analyze(data, adjust=["age", "past"], min_overlap=1e-9, cluster=cluster).rows
    assert len(rows) == arms - 1
    for row, name in zip(rows, ("a", "b") if arms == 3 else ("in",), strict=True):
        at = size - arms + (2 if name == "b" else 1)
        change, error = theta[at] - theta[size - arms], moves[:, at] - moves[:, size - arms]
        assert row.arm == name
        assert row.diff == pytest.approx(change, rel=1e-4)
        assert row.diff_se == pytest.approx(math.sqrt(clustered(error, error, shops)), rel=1e-4)


def three(data=THREE, **design):
    """The rows for "a" and "b" when every chance is known."""

    class Each(First):
        made = 0

        def __init__(self):
            self.at, Each.made = Each.made % 2, Each.made + 1

    result = analyze(data, adjust=["to_1", "to_2"], propensity=Each, **design)
    return [result.row(arm=name) for name in ("a", "b")]


@pytest.mark.parametrize("cluster", [None, "shop"])
def test_two_treatments_share_one_population_and_who_is_left_of_it(cluster):
    shop = np.where(THIRD == 2, 100 + np.arange(N) % 9, np.arange(N) % 20)  # "b" has its own
    data = THREE.with_columns(shop=shop)
    for least in (1e-9, 0.2):
        kept = (AMONG >= least).all(axis=1)
        weights = [(kept & (THIRD == a)) / AMONG[:, a] for a in range(3)]
        means = [np.sum(w * SPEND) / w.sum() for w in weights]
        moves = [w * (SPEND - mean) / w.sum() for w, mean in zip(weights, means, strict=True)]
        rows = three(data, cluster=cluster, min_overlap=least, trim=True)
        for a, row in enumerate(rows, start=1):
            pair = kept & (THIRD != 3 - a)
            own, shops = (moves[a] - moves[0])[pair], None if cluster is None else shop[pair]
            assert row.diff == pytest.approx(means[a] - means[0], rel=1e-9)
            assert row.diff_se == pytest.approx(math.sqrt(clustered(own, own, shops)), rel=1e-9)
            assert row.diff_upper - row.diff == pytest.approx(reach(shops) * row.diff_se, rel=1e-9)
            assert row.n_control + row.n_treatment == pair.sum()


@pytest.mark.parametrize("method", ["iptw", "aipw", "dml"])
def test_what_one_treatment_did_does_not_move_the_other(method):
    """Every model of the outcome keeps to the arms it is about."""
    moved = THREE.with_columns(spend=pl.col("spend") + 50.0 * (pl.col("arm") == "b") * PAST**2)
    rows = [analyze(data, adjust=["age", "past"], method=method) for data in (THREE, moved)]
    assert rows[0].row(arm="a").diff == pytest.approx(rows[1].row(arm="a").diff, rel=1e-9)
    assert rows[0].row(arm="b").diff != pytest.approx(rows[1].row(arm="b").diff, rel=0.1)


def test_the_slope_of_one_treatment_leaves_the_other_arm_out():
    class Zero(First):
        def predict(self, x):
            return np.zeros(len(x))

    class ByFold(First):
        """Five folds of one treatment's model, then five of the other's."""

        made = 0

        def __init__(self):
            self.at, ByFold.made = ByFold.made // 5, ByFold.made + 1

    given = {"adjust": ["to_1", "to_2"], "propensity": ByFold, "outcome": Zero, "method": "dml"}
    result = analyze(THREE, min_overlap=1e-9, **given)
    for a, name in ((1, "a"), (2, "b")):
        pair = THIRD != 3 - a
        left = (THIRD[pair] == a) - THREE[f"to_{a}"].to_numpy()[pair]
        assert result.row(arm=name).diff == pytest.approx(left @ SPEND[pair] / (left @ left))


def test_each_arm_has_an_outcome_model_of_its_own():
    """The arms differ in level and slope, and the models explain nearly all of it."""
    noise = np.random.default_rng(1).normal(0.0, 0.01, N)
    spend = 50.0 + 2.0 * PAST + CHOSE * (5.0 + 3.0 * PAST) + noise
    row = analyze(USERS.with_columns(spend=spend), adjust=["past"], method="aipw").row()
    assert row.diff == pytest.approx(5.0 + 3.0 * PAST.mean(), abs=0.01)
    assert row.diff_se == pytest.approx(3.0 * PAST.std() / math.sqrt(N), rel=0.01)


@pytest.mark.parametrize(
    ("method", "cluster"),
    [("iptw", None), ("dml", None), ("aipw", "shop"), ("unadjusted", "shop")],
)
def test_an_effect_is_found_whatever_the_rows_order_the_library_and_the_level(method, cluster):
    users = USERS.with_columns((pl.col("spend") * 64).round() / 64)  # exact when shifted, too
    rows = analyze(users, method=method, cluster=cluster).rows
    shuffled = users.sample(fraction=1.0, shuffle=True, seed=1)
    level = 2.0 ** (33 if method == "unadjusted" else 45)  # the core adds up whole clusters
    shifted = users.with_columns(pl.col("spend") + level)
    for data in (shuffled, users.to_pandas(), users.to_arrow(), shifted):
        (row,) = analyze(data, method=method, cluster=cluster).rows
        for name in ("diff", "diff_se", "diff_lower"):
            assert getattr(row, name) == pytest.approx(getattr(rows[0], name), rel=1e-6), name
    if method != "unadjusted":
        assert rows[0].diff_lower < 1.5 < rows[0].diff_upper < 3.0


def test_no_unit_is_judged_by_a_model_that_saw_it_or_its_cluster():
    class Watched(First):
        def fit(self, x, y):
            self.seen, self.level = set(x[:, 0]), y.mean()

        def predict(self, x):
            assert not self.seen & set(x[:, 0])
            return np.full(len(x), self.level)

    data = USERS.with_columns(own=pl.col("id") * 1.0, shop_number=pl.col("shop") * 1.0)
    models = {"propensity": Watched, "outcome": Watched, "method": "aipw", "min_overlap": 1e-6}
    assert analyze(data, adjust=["own"], **models).row().diff is not None
    assert analyze(data, adjust=["shop_number"], cluster="shop", **models).row().diff is not None


# Who is compared, and what is said


@pytest.mark.parametrize("method", ["iptw", "aipw", "dml", "unadjusted"])
def test_no_result_can_be_taken_for_an_experiments(method):
    metrics = [incr.mean("spend", role="primary", better="higher"), incr.conversion("bought")]
    result = analyze(metrics=metrics, method=method)
    assert result.decision.verdict != "pass"
    assert result.decision.reasons == ("allocation_not_checked",)
    assert result.row(metric="spend").finding == "better"
    (note,) = noted(result, "not_randomized")
    assert repr(result).count(note.message) == 1 and "not an experiment" in note.message
    assert note.details["adjusted_for"] == ([] if method == "unadjusted" else WHOLE)
    row = result.to_frame("full").row(0, named=True)  # and without the note
    assert row["estimand"] == "unadjusted" if method == "unadjusted" else row["method"] == method
    assert bool(noted(result, "weighted_effect")) == (method == "dml")


@pytest.mark.parametrize("method", ["iptw", "unadjusted"])
def test_fewer_than_forty_clusters_are_noted(method):
    for clusters in (39, 40):
        data = USERS.with_columns(shop=pl.col("id") % clusters)
        said = noted(analyze(data, method=method, cluster="shop"), "few_clusters")
        assert [note.details["clusters"] for note in said] == ([39] if clusters == 39 else [])


def test_who_trims_reads_who_is_left_and_how_many_are_not():
    with pytest.raises(incr.InvalidData) as refused:
        analyze(min_overlap=0.2)
    assert refused.value.code == "no_overlap" and "trim=True" in refused.value.route
    assert "min_overlap" not in refused.value.route  # a smaller one covers 64% (its report)
    result = analyze(min_overlap=0.2, trim=True)
    (note,), row = noted(result, "units_left_out"), result.row()
    out = note.details["left_out"]
    assert refused.value.details["outside"] == sum(out.values()) > 0
    assert (row.n_treatment, row.n_control) == (
        CHOSE.sum() - out["in"],
        (~CHOSE).sum() - out["out"],
    )
    assert str(row.n_control + row.n_treatment) in row.population
    kept = "every unit with a value"
    assert analyze(min_overlap=1e-4).row().population == kept != row.population


def test_metrics_with_other_units_are_told_apart():
    """One metric lacks some units: its chances, its answer and its notes are its own."""
    data = USERS.with_columns(late=pl.when(pl.col("id") % 4 > 0).then("spend"))
    metrics = [incr.mean("spend"), incr.mean("late", missing="skip")]
    both = analyze(data, metrics=metrics, min_overlap=0.2, trim=True)
    for metric in metrics:
        alone = analyze(data, metrics=[metric], min_overlap=0.2, trim=True)
        assert both.row(metric=metric.name) == alone.row()
    assert [note.metric for note in noted(both, "units_left_out")] == [None, "late"]


def test_once_units_are_left_out_the_chances_count_as_known():
    from increment.observational.models import Logistic

    fitted, given = analyze(), analyze(propensity=Logistic)
    assert fitted.row().diff_se < 0.9 * given.row().diff_se
    fitted, given = (
        analyze(min_overlap=0.2, trim=True, **own) for own in ({}, {"propensity": Logistic})
    )
    assert fitted.row().diff_se == given.row().diff_se
    assert noted(fitted, "chances_taken_as_known")


def test_a_unit_at_the_least_chance_stays():
    for chance in (0.2, 0.8):
        data = USERS.with_columns(chance=pl.when(pl.col("id") < 5).then(chance).otherwise(0.5))
        given = {"adjust": ["chance"], "propensity": First, "trim": True}
        assert not noted(analyze(data, min_overlap=0.2, **given), "units_left_out")
        assert noted(analyze(data, min_overlap=0.201, **given), "units_left_out")


GAPPED = USERS.with_columns(
    age=pl.when(pl.col("id") % 5 == 0).then(None).otherwise("age"),
    plan=pl.when(pl.col("id") % 3 == 0).then(None).otherwise("plan"),
)


def test_each_rule_for_a_missing_covariate():
    with pytest.raises(incr.InvalidData) as refused:
        analyze(GAPPED)
    assert refused.value.details == {"age": 180, "plan": 300}
    left = analyze(GAPPED, missing="skip")
    whole = GAPPED.drop_nulls()
    assert left.row().n_control + left.row().n_treatment == len(whole)
    assert left.row().diff == pytest.approx(analyze(whole).row().diff, rel=1e-9)
    filled = GAPPED.with_columns(
        pl.col("age").fill_null(pl.col("age").mean()),
        pl.col("plan").fill_null(pl.col("plan").drop_nulls().mode().sort().first()),
        no_age=pl.col("age").is_null(),
        no_plan=pl.col("plan").is_null(),
    )
    marked = analyze(filled, adjust=[*WHOLE, "no_age", "no_plan"]).row()
    found = analyze(GAPPED, missing="indicator")
    assert found.row().diff == pytest.approx(marked.diff, rel=1e-6)
    assert noted(found, "covariate_gaps")[0].details["units"] == {"age": 180, "plan": 300}


def test_units_that_lack_the_same_covariates_have_a_model_of_their_own():
    from increment.observational.models import Logistic

    ids = np.arange(N)
    has = {"age": ids % 5 > 0, "past": ids % 3 > 0}
    data = USERS.with_columns(
        **{name: pl.when(pl.Series(own)).then(name).otherwise(None) for name, own in has.items()}
    )
    chance = np.zeros(N)
    for pattern in ((True, True), (True, False), (False, True), (False, False)):
        rows = (has["age"] == pattern[0]) & (has["past"] == pattern[1])
        x = np.column_stack([AGE, PAST])[rows][:, list(pattern)]
        chance[rows] = CHOSE[rows].mean()  # where nothing is known
        if any(pattern):
            model = Logistic()
            model.fit(x, CHOSE[rows].astype(float))
            chance[rows] = model.predict(x)
    known = analyze(data.with_columns(chance=chance), adjust=["chance"], propensity=First).row()
    row = analyze(data, adjust=["age", "past"], missing="pattern").row()
    assert (row.diff, row.diff_se) == (pytest.approx(known.diff), pytest.approx(known.diff_se))


def test_a_model_of_your_own_sees_the_gaps():
    class Filling(First):
        def fit(self, x, y):
            assert np.isnan(x).any()
            self.level = y.mean()

        def predict(self, x):
            return np.full(len(x), self.level)

    plain = analyze(method="unadjusted").row().diff
    for adjust in (WHOLE, ["plan"]):
        row = analyze(GAPPED, adjust=adjust, missing="model", propensity=Filling).row()
        assert row.diff == pytest.approx(plain, rel=1e-9)


class Flat(First):
    def predict(self, x):
        return np.full(len(x), CHOSE.mean())


def apart(x):
    """The gap of two arms' means in standard deviations."""
    one, other = x[CHOSE], x[~CHOSE]
    return (one.mean() - other.mean()) / math.sqrt((one.var(ddof=1) + other.var(ddof=1)) / 2)


def test_balance_with_gaps_is_of_filled_values_and_of_what_the_gaps_change():
    """Of a category's levels the one furthest apart is told, below or above, but for the commonest,
    which fills the gaps.
    """
    ids = np.arange(N)
    kind = np.where(ids % 10 < 5, "m", np.where(ids % 10 < np.where(CHOSE, 6, 8), "a", "z"))
    data = GAPPED.with_columns(plan=pl.when(pl.col("plan").is_not_null()).then(pl.Series(kind)))
    with pytest.raises(incr.InvalidData) as refused:
        analyze(data, missing="model", propensity=Flat, max_imbalance=0.0)
    gone, unknown = ids % 5 == 0, ids % 3 == 0
    held = {
        "age": np.where(gone, AGE[~gone].mean(), AGE),
        "plan": (kind == "a") & ~unknown,
        "age missing": gone * 1.0,
        "age missing x past": gone * PAST,
    }
    found = refused.value.details
    assert {name: found[name] for name in held} == pytest.approx(
        {name: apart(x) for name, x in held.items()}, rel=1e-9
    )
    assert found["plan"] < 0 < apart((kind == "z") & ~unknown) < -found["plan"]
    # A limit that the worst of them meets is met.
    worst = max(map(abs, found.values()))
    given = {"missing": "model", "propensity": Flat}
    assert not noted(analyze(data, max_imbalance=worst, **given), "unbalanced")
    with pytest.raises(incr.InvalidData) as refused:
        analyze(data, max_imbalance=worst * (1 - 1e-9), **given)
    assert refused.value.code == "unbalanced"


def test_balance_is_read_after_weighting():
    noise = np.random.default_rng(2).normal(size=N)
    data = USERS.with_columns(slight=noise + 0.2 * CHOSE)
    assert 0.1 < apart(data["slight"].to_numpy()) < 0.2
    (note,) = noted(analyze(data, adjust=["age", "slight"], propensity=Flat), "unbalanced")
    assert note.details["differs"] == pytest.approx(
        {name: apart(data[name].to_numpy()) for name in ("age", "slight")}, rel=1e-9
    )
    assert not noted(analyze(), "unbalanced")


def test_weights_worth_few_units_are_noted():
    strong = 3.0 * (AGE - 40.0) / 9.0
    chose = np.random.default_rng(3).random(N) < expit(strong)
    data = USERS.with_columns(arm=np.where(chose, "in", "out"))
    for method in ("iptw", "aipw"):
        given = {"adjust": ["age"], "min_overlap": 1e-9, "method": method}
        result = analyze(data, **given)
        said, row = noted(result, "uneven_weights"), result.row()
        assert {note.arm: note.details["effective_n"] for note in said} == {
            "out": row.effective_n_control,
            "in": row.effective_n_treatment,
        }
        assert not noted(analyze(method=method, propensity=Flat), "uneven_weights")


def test_models_that_learn_from_few_units_are_noted():
    for size, few in ((60, True), (N, False)):
        for method in ("aipw", "dml"):
            result = analyze(USERS.head(size), method=method, min_overlap=1e-9)
            assert bool(noted(result, "small_training")) == few


def test_a_rare_level_counts_as_the_commonest_and_is_not_named():
    data = USERS.with_columns(plan=pl.when(pl.col("id") == 7).then(pl.lit("x-1")).otherwise("plan"))
    result = analyze(data, method="aipw")
    assert noted(result, "unseen_levels")[0].details == {"units": 1}
    assert "x-1" not in repr(result)

    from increment.observational.covariates import Encoding, covariates

    held = covariates(["plan"], {"plan": np.array(["b", "a", "b", "c", "new"], dtype=object)})
    shown = Encoding(held.rows(held.x[:, 0] < 3)).design(held.x)
    assert (shown[4] == shown[0]).all() and len({*map(tuple, shown[:4])}) == 3


def test_an_arm_too_thin_to_model_fails_alone():
    late = pl.when(pl.col("id") < 3).then(pl.lit("late")).otherwise("arm")
    data = USERS.with_columns(arm=late)
    result = analyze(data, method="aipw")
    assert result.row(arm="late").reason == "too_few_units"
    without = analyze(data.filter(pl.col("arm") != "late"), method="aipw")
    assert result.row(arm="in").diff == without.row().diff
    one_shop = pl.when(pl.col("arm") == "late").then(1).otherwise("shop")
    result = analyze(data.with_columns(shop=one_shop), cluster="shop")
    assert result.row(arm="late").reason == "too_few_units"
    assert result.row(arm="in").diff is not None
    two_shops = data.with_columns(
        shop=pl.when(pl.col("arm") == "late").then(pl.col("id") % 2).otherwise("shop"),
        age=pl.when(pl.col("id") == 1).then(None).otherwise("age"),
    )
    result = analyze(two_shops, cluster="shop", missing="skip", propensity=Flat)
    assert result.row(arm="late").reason == "too_few_units"


def test_an_arm_of_one_unit_is_not_compared():
    known, thin = KNOWN["adjust"], np.arange(N) == np.flatnonzero(~CHOSE)[0]
    given = {"adjust": known, "propensity": First, "trim": True, "min_overlap": 0.2}
    lone = USERS.with_columns(chance=np.where(CHOSE | thin, 0.5, 0.1))
    with pytest.raises(incr.InvalidData) as refused:
        analyze(lone, **given)
    assert refused.value.code == "no_overlap" and "min_overlap" not in refused.value.route
    gaps = USERS.with_columns(age=pl.when(pl.Series(CHOSE | thin)).then("age"))
    with pytest.raises(incr.InvalidData) as refused:
        analyze(gaps, missing="skip")
    assert refused.value.code == "missing_values"
    few = THREE.filter((pl.col("arm") != "out") | (pl.col("id") < 12))
    assert {row.reason for row in analyze(few, method="aipw").rows} == {"too_few_units"}


def test_a_fold_that_leaves_an_arm_nobody_to_learn_from_is_not_used():
    """Both clusters of the last arm are put in one fold, as each holds others that it lacks."""
    from increment.observational.cohort import TooFew
    from increment.observational.models import deal

    units = np.array([[27, 22, 10], [24, 0, 18], [25, 0, 0], [0, 22, 0]])
    orders = [np.array(order) for order in permutations(range(4))]
    found = []
    for order in orders:
        try:
            fold = deal(units, order, 2)
        except TooFew as thin:
            found.append(thin.arms)
        else:
            assert all(units[fold != f].any(axis=0).all() for f in range(2))
    assert found and all(found)


def test_values_all_alike_have_no_error():
    row = analyze(USERS.with_columns(spend=7.0)).row()
    assert (row.reason, row.diff, row.p_value) == ("zero_variance", None, None)


def test_a_constant_column_changes_nothing():
    for method in ("iptw", "aipw"):
        with_one = analyze(USERS.with_columns(same=3.0), adjust=[*WHOLE, "same"], method=method)
        assert with_one.row().diff == pytest.approx(analyze(method=method).row().diff, rel=1e-6)


def test_a_posterior_needs_a_control_mean_four_errors_above_zero():
    noise = np.random.default_rng(4).normal(size=N)
    prior = incr.bayes.Normal(0.0, 1.0)
    for errors in (3.0, 5.0):
        spend = noise - noise[~CHOSE].mean() + errors * noise[~CHOSE].std() / (~CHOSE).sum() ** 0.5
        data = USERS.with_columns(spend=spend)
        metric = [incr.mean("spend", prior=prior)]
        row = analyze(data, metrics=metric, adjust=["age"], propensity=Flat).row()
        assert (row.extra["_lift_delta_se"] is None) == (errors < 4)


def test_a_difference_stands_where_control_is_not_above_zero():
    data = USERS.with_columns(pl.col("spend") - 100.0)
    row, plain = analyze(data).row(), analyze().row()
    assert (row.lift, row.reason, row.scale) == (None, "nonpositive_mean", "diff")
    assert row.effect == pytest.approx(plain.diff, rel=1e-9)
    assert row.p_value == pytest.approx(plain.p_value, rel=1e-6)


@pytest.mark.parametrize("cluster", [None, "shop"])
def test_a_margin_on_the_lift_is_met_where_the_interval_ends(cluster):
    def guard(margin):
        metric = incr.mean("spend", role="guardrail", better="lower", margin_lift=margin)
        return analyze(metrics=[metric], cluster=cluster).row()

    end = guard(0.2).lift_upper
    assert guard(end).p_value == pytest.approx(0.05, rel=1e-9)
    assert (guard(1.01 * end).finding, guard(0.99 * end).finding) == ("no_worse", "inconclusive")


def test_covariates_of_a_table_by_unit_and_day():
    days = pl.concat([USERS.with_columns(day=day, spend=pl.col("spend") / 2) for day in (1, 2)])
    days, given = days.sort("id", "day", descending=True), {"date": "day", "exposed": None}
    assert analyze(days, given=given).row().diff == pytest.approx(analyze().row().diff, rel=1e-9)
    with pytest.raises(incr.InvalidData) as refused:
        analyze(days.with_columns(age=pl.col("age") + pl.col("day")), given=given)
    assert refused.value.code == "varying_unit"


# Refusals


class Wrong(First):
    def predict(self, x):
        return x[:, 0] * 0.0 + 1.2


class Endless(First):
    def predict(self, x):
        return np.where(x[:, 0] > 60, np.inf, x[:, 0])


DAYS = USERS.with_columns(day=pl.lit(1), entered=pl.lit(1))
BOUGHT = [incr.conversion("bought")]
REFUSED = [
    ("unsupported", "by", {"given": {"by": "plan"}}, "without by="),
    (
        "unsupported",
        "trend",
        {"data": DAYS, "given": {"trend": "daily", "date": "day", "exposed": "entered"}},
        "without trend=",
    ),
    ("conflicting_option", "adjust", {"method": "unadjusted", "adjust": ["agee"]}, "'iptw'"),
    ("invalid_option", "outcome", {"method": "aipw", "outcome": Endless}, "one number"),
    (
        "missing_values",
        "adjust",
        {
            "data": USERS.with_columns(age=pl.when(pl.col("id") > 5).then("age").otherwise(np.inf)),
            "missing": "model",
            "propensity": Flat,
        },
        "null",
    ),
    *(
        ("not_representable", "adjust", {"data": USERS.with_columns(pl.col("age") * size)}, "ten")
        for size in (1e200, 1e-200)
    ),
    ("unsupported", "metrics", {"metrics": [incr.ratio("spend", "guess")]}, "incr.mean('guess')"),
    ("unsupported", "design", {"metrics": [incr.quantile("spend", 0.5)]}, "without"),
    ("unsupported", "covariate", {"metrics": [incr.mean("spend", covariate="past")]}, "adjust="),
    ("unsupported", "method", {"metrics": [incr.conversion("bought", method="exact")]}, "method="),
    ("conflicting_option", "adjust", {"adjust": ["arm", "age"]}, "without 'arm'"),
    ("conflicting_option", "adjust", {"adjust": ["spend"]}, "without 'spend'"),
    ("unknown_column", "adjust", {"adjust": ["agee"]}, "adjust="),
    ("missing_option", "unit", {"given": {"unit": None}, "method": "aipw"}, "unit="),
    ("invalid_option", "propensity", {"propensity": Wrong}, "one chance"),
    ("unbalanced", "max_imbalance", {"max_imbalance": 0.0}, "max_imbalance="),
    (
        "missing_values",
        "adjust",
        {"data": USERS.with_columns(age=None), "missing": "indicator"},
        "",
    ),
    ("unsupported", "missing", {"data": GAPPED.head(60), "missing": "pattern"}, "'indicator'"),
]


class Classifier(First):
    """Its chances are its first column; it has one column for each class it learned from."""

    def fit(self, x, y):
        self.classes_ = np.unique(y)

    def predict(self, x):
        return x[:, 0] > 0.5

    def predict_proba(self, x):
        return np.column_stack([1.0 - x[:, 0], x[:, 0]])[:, : len(self.classes_)]


class Chance(First):
    """The same chances, given by `predict`."""

    def fit(self, x, y):
        self.most = y.max()

    def predict(self, x):
        return self.most * x[:, 0]


def test_a_classifier_answers_with_its_chances_and_not_its_classes():
    """Nobody in control bought, so that control's outcome model knows one class alone."""
    data = USERS.with_columns(bought=pl.Series((SPEND > 30) & CHOSE).cast(int))
    given = KNOWN | {"metrics": [incr.conversion("bought")], "method": "aipw"}
    own = analyze(data, **given | {"propensity": Classifier, "outcome": Classifier})
    assert own.row() == analyze(data, **given | {"outcome": Chance}).row()

    class Wrong(Classifier):
        def predict_proba(self, x):
            return x[:, 0]

    with pytest.raises(incr.InvalidArgument) as refused:
        analyze(data, **given | {"propensity": Wrong, "outcome": Chance})
    assert (refused.value.code, refused.value.field) == ("invalid_option", "propensity")


@pytest.mark.parametrize(("code", "field", "given", "route"), REFUSED)
def test_what_is_refused_names_the_way_out(code, field, given, route):
    with pytest.raises(incr.IncrementError) as refused:
        analyze(**given)
    assert (refused.value.code, refused.value.field) == (code, field)
    assert route in refused.value.route


def test_a_summary_serves_two_arms_side_by_side_only():
    call = {"arm": "arm", "control": "out", "unit": "id"}
    summary = incr.summarize(USERS, metrics=[incr.mean("spend")], **call)
    side = incr.Observational(method="unadjusted")
    row = incr.analyze(summary, control="out", design=side).row()
    assert row.lift == analyze(method="unadjusted").row().lift
    with pytest.raises(incr.Unsupported):
        incr.analyze(summary, control="out", design=incr.Observational(adjust=WHOLE))


# An unmeasured cause


def test_how_strong_an_unmeasured_cause_must_be():
    """A lift that doubles the rate needs both rates off by the root of 2 (Ding, VanderWeele)."""
    result = analyze(metrics=BOUGHT)
    (found,) = incr.observational.sensitivity(result).rows
    row, root = result.row(), math.sqrt
    bias = root(1.0 + row.lift)
    assert found.strength == pytest.approx(bias + root(bias * (bias - 1.0)))
    assert found.nearest == row.lift_lower
    assert 1.0 <= found.strength_nearest < found.strength
    (past,) = incr.observational.sensitivity(result, lift=2.0 * row.lift).rows
    assert past.nearest == row.lift_upper
    bias = root((1.0 + 2.0 * row.lift) / (1.0 + row.lift))
    assert past.strength == pytest.approx(bias + root(bias * (bias - 1.0)))
    (inside,) = incr.observational.sensitivity(result, lift=(row.lift + row.lift_lower) / 2).rows
    assert inside.strength_nearest == 1.0


def test_the_answer_on_an_unmeasured_cause_reads_by_itself():
    fewer = USERS.with_columns(lost=pl.Series(CHOSE).not_() | pl.col("bought"))
    metrics = [incr.mean("spend"), *BOUGHT, incr.conversion("lost")]
    result = analyze(fewer, metrics=metrics)
    found = incr.observational.sensitivity(result)
    up, down = found.rows
    assert up.lift > 0 > down.lift
    frame = found.to_frame()
    assert frame.columns[:4] == ["metric", "arm", "lift", "strength"]
    assert frame["strength"].to_list() == [up.strength, down.strength]
    said = repr(found)
    assert f"{up.strength:.2f} times as likely" in said and f"{down.strength:.2f} times" in said
    assert "both choosing 'in'" in str(up) and "both not choosing 'in'" in str(down)
    assert found.without == ("spend",) and "spend" in said and "adjust=" in said
    inside = incr.observational.sensitivity(result, lift=(up.lift + up.nearest) / 2)
    assert "already holds" in str(inside.rows[0])


def test_the_bound_is_for_the_rates_of_an_average_effect():
    for metrics, method in (
        (BOUGHT, "dml"),
        (BOUGHT, "unadjusted"),
        ([incr.mean("spend")], "iptw"),
    ):
        with pytest.raises(incr.Unsupported):
            incr.observational.sensitivity(analyze(metrics=metrics, method=method))


def test_a_result_is_saved_and_read_back(tmp_path):
    result = analyze(metrics=BOUGHT, min_overlap=0.2, trim=True)
    result.save(tmp_path / "look")
    again = incr.load(tmp_path / "look")
    assert again == result
    assert incr.observational.sensitivity(again) == incr.observational.sensitivity(result)


def test_a_truth_value_with_gaps_is_a_covariate_in_every_library():
    data = USERS.with_columns(vip=pl.when(pl.col("id") % 6 == 0).then(None).otherwise(PAST > 0))
    rows = [
        analyze(held, adjust=["age", "vip"], missing="indicator").row().diff
        for held in (data, data.to_arrow(), pd.DataFrame(data.to_dict(as_series=False)))
    ]
    assert rows == pytest.approx([rows[0]] * 3, rel=1e-5)
