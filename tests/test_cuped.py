"""What a user notices of `covariate=`: the effect and its error, the gaps, and what costs a row.

One number is checked against the delta method with numerical derivatives, several and categories
against the dense matrices of the weighted regression.
"""

import json
import math
import re
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment.cuped import residuals
from increment.moments import centred

RNG = np.random.default_rng(7)
N = 240
ARM = np.array(["c", "a", "b"])[np.repeat([0, 1, 2], [100, 60, 80])]
X, Z = RNG.normal(10.0, 2.0, N), RNG.normal(0.0, 1.0, N)
PLAN = np.array(["free", "pro", "team"])[RNG.choice(3, N, p=[0.5, 0.3, 0.2])]
Y = 5.0 + 0.8 * X + Z + 2.0 * (PLAN == "pro") + 0.9 * (ARM == "a") + RNG.normal(0.0, 1.0, N)
W = 2.0 + 0.1 * X + RNG.normal(0.0, 0.3, N)
TABLE = pl.DataFrame(
    {
        "arm": ARM,
        "y": Y,
        "w": W,
        "x": X,
        "z": Z,
        "plan": PLAN,
        "won": Y > np.median(Y),
        "gap": pl.Series(np.where(Z > 1.2, np.nan, X)).fill_nan(None),
        "hole": pl.Series([None if z > 1.2 else p for z, p in zip(Z, PLAN, strict=True)]),
        "flat": np.full(N, 4.1),
        "twice": 2.0 * X + 1.0,
        "id": [f"u{i}" for i in range(N)],
        "where": np.where(np.arange(N) % 2, "eu", "us"),
    }
)


def analyze(*metrics, data=TABLE, **given):
    return incr.analyze(data, metrics=metrics, **{"arm": "arm", "control": "c", **given})


def numbers(result):
    """Every number of every row, to compare two ways to the same answer."""
    names = ("metric", "arm", "reason", "lift", "lift_lower", "lift_upper", "diff", "diff_lower")
    names += ("diff_upper", "df", "p_value", "n_control", "control", "treatment")
    found = [[getattr(row, name) for name in names[3:]] for row in result.rows]
    return [[math.nan if one is None else one for one in row] for row in found]


def same(one, other, rel=1e-9):
    np.testing.assert_allclose(numbers(one), numbers(other), rtol=rel, atol=1e-11)


def close(value, rel=1e-6):
    return pytest.approx(value, rel=rel)


# One number


def by_derivatives(contrast, columns, arm):
    """A contrast of two arms at one mean of the last column, and its error by the delta method.

    The slopes are the ones that leave the plain difference of each column the least variance.
    """
    held = [np.array([column[ARM == a] for column in columns]) for a in ("c", arm)]
    sizes = np.array([one.shape[1] for one in held])
    cov = [np.cov(one) / n for one, n in zip(held, sizes, strict=True)]
    slopes = (cov[0][:-1, -1] + cov[1][:-1, -1]) / (cov[0][-1, -1] + cov[1][-1, -1])

    def at(means):
        means = means.reshape(2, -1)
        middle = sizes @ means[:, -1] / sizes.sum()
        return contrast(*(means[:, :-1] - slopes * (means[:, -1:] - middle)))

    means = np.concatenate([one.mean(axis=1) for one in held])
    step = 1e-5 * np.eye(len(means))
    slope = np.array([(at(means + h) - at(means - h)) / 2e-5 for h in step]).reshape(2, -1)
    parts = [math.sqrt(g @ c @ g) for g, c in zip(slope, cov, strict=True)]
    df = (parts[0] ** 2 + parts[1] ** 2) ** 2 / sum(
        part**4 / (n - 1) for part, n in zip(parts, sizes, strict=True)
    )
    return at(means), math.hypot(*parts), df


def value(means):
    return means[0] / means[1] if len(means) > 1 else means[0]


CONTRASTS = {
    "lift": lambda one, other: math.log(value(other) / value(one)),
    "diff": lambda one, other: value(other) - value(one),
}


@pytest.mark.parametrize(
    ("metric", "columns"),
    [
        (incr.mean("y", covariate="x"), [Y, X]),
        (incr.ratio("y", "w", covariate="x"), [Y, W, X]),
        (incr.conversion("won", covariate="x"), [(Y > np.median(Y)) * 1.0, X]),
    ],
    ids=["mean", "ratio", "conversion"],
)
def test_one_number_is_adjusted_for_as_the_delta_method_says(metric, columns):
    for row, scale in product(analyze(metric).rows, CONTRASTS):
        point, se, df = by_derivatives(CONTRASTS[scale], columns, row.arm)
        half = stats.t.isf(0.025, df) * se
        ends = np.array([point, point - half, point + half])
        ends = np.expm1(ends) if scale == "lift" else ends
        shown = [getattr(row, scale + end) for end in ("", "_lower", "_upper")]
        assert shown == close(ends)
        held = [columns[0][row.arm == ARM].mean(), columns[0][ARM == "c"].mean()]
        if metric.kind != "ratio":  # the arms keep their plain averages
            assert [row.treatment, row.control] == close(held)


def test_a_covariate_that_varies_in_one_arm_only_still_adjusts():
    columns = [Y, np.where(ARM == "c", 10.0, X)]
    row = analyze(incr.mean("y", covariate="x"), data=TABLE.with_columns(x=columns[1])).rows[0]
    point, se, df = by_derivatives(CONTRASTS["diff"], columns, "a")
    half = stats.t.isf(0.025, df) * se
    assert [row.diff, row.diff_lower] == close([point, point - half])


REFERENCE = json.loads((Path(__file__).parent / "references" / "covariate.json").read_text())


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=[c["name"] for c in REFERENCE["cases"]])
def test_one_number_matches_r_t_test_of_the_outcome_less_the_slope_times_it(case):
    """Frozen by validation/references/covariate.R: R's cov and var, then t.test."""
    inputs, expected = case["inputs"], case["expected"]
    arms = [("c", inputs["control_y"], inputs["control_x"])]
    arms += [("a", inputs["treatment_y"], inputs["treatment_x"])]
    data = pl.DataFrame(
        {
            "arm": [name for name, y, _ in arms for _ in y],
            "y": [one for _, y, _ in arms for one in y],
            "x": [one for _, _, x in arms for one in x],
        },
        schema_overrides={"y": pl.Float64, "x": pl.Float64},
    )
    given = {"data": data, "alpha": inputs["alpha"]}
    (row,) = analyze(incr.mean("y", covariate="x"), **given).rows
    shown = [row.diff, row.diff_lower, row.diff_upper]
    names = ["difference", "lower", "upper"]
    assert shown == pytest.approx([expected[name] for name in names], rel=1e-9, abs=0.0)
    # `df` is the difference's only where the difference is tested, as under a margin on it.
    metric = incr.mean("y", covariate="x", better="higher", margin_diff=1.0)
    (row,) = analyze(metric, **given).rows
    assert row.df == pytest.approx(expected["df"], rel=1e-9, abs=0.0)


# Several numbers, and categories


def by_matrices(jacobian, outcomes, columns):
    """The weighted regression with every matrix written out: HC2 and Bell and McCaffrey's df.

    `jacobian(means)` gives the contrast and its derivative by outcome and arm.
    """
    arms = np.array([ARM == a for a in ("c", "a", "b")]).T.astype(float)
    n = arms.sum(axis=0)
    root = np.sqrt(arms @ (1.0 / (n * (n - 1.0))))
    design = np.column_stack([arms, columns])
    inverse = np.linalg.pinv(root[:, None] * design) * root
    centre = columns.mean(axis=0)
    middle = np.column_stack([np.eye(3), np.tile(centre, (3, 1))])
    fits = [inverse @ y for y in outcomes]
    point, weights = jacobian(np.array([middle @ one for one in fits]))
    rest = np.eye(N) - design @ inverse
    shrink = np.sqrt(np.diag(rest))
    parts, traces, squares = np.zeros(N), 0.0, 0.0
    for y, one, weight in zip(outcomes, fits, weights, strict=True):
        influence = weight @ middle @ inverse / shrink
        # The common mean of the covariates is estimated from the same units.
        parts += influence * (y - design @ one)
        within = columns - arms @ (arms.T @ columns / n[:, None])
        parts += weight.sum() / N * (within @ one[3:])
        spread = influence[:, None] * (rest @ rest.T) * influence
        traces, squares = traces + np.trace(spread), squares + (spread * spread).sum()
    leverage = 1.0 - np.diag(rest).min()  # the most a unit weighs in its own fitted value
    return point, math.sqrt(parts @ parts), traces**2 / squares, leverage


def derivative(scale, at):
    """The contrast of arm `at` with the first, and its derivative by outcome and arm."""

    def jacobian(means):
        found = np.zeros_like(means)
        for arm, sign in ((0, -1.0), (at, 1.0)):
            top, bottom = means[0, arm], means[1, arm] if len(means) > 1 else 1.0
            own = (1 / top, -1 / bottom) if scale == "lift" else (1 / bottom, -top / bottom**2)
            found[:, arm] = sign * np.array(own[: len(means)])
        return CONTRASTS[scale](means[:, 0], means[:, at]), found

    return jacobian


LEVELS = np.column_stack([PLAN == "pro", PLAN == "team"]).astype(float)
SEEN = np.where(Z > 1.2, 0.0, X)


@pytest.mark.parametrize(
    ("outcome", "covariate", "rule", "columns"),
    [
        ("mean", ["x", "z"], "refuse", [X, Z]),
        ("ratio", "plan", "refuse", [LEVELS]),
        ("mean", ["x", "plan", "z"], "refuse", [X, LEVELS, Z]),
        ("mean", "gap", "indicator", [SEEN, Z > 1.2]),
        ("ratio", "gap", "indicator", [SEEN, Z > 1.2]),
        ("ratio", "hole", "indicator", [LEVELS * (Z <= 1.2)[:, None], Z > 1.2]),
    ],
    ids=["numbers", "category", "both", "gap", "gap of a ratio", "gap in a category"],
)
def test_several_are_one_regression_of_all_arms(outcome, covariate, rule, columns):
    given = {"covariate": covariate, "covariate_missing": rule}
    metric = incr.mean("y", **given) if outcome == "mean" else incr.ratio("y", "w", **given)
    outcomes = [Y] if outcome == "mean" else [Y, W]
    rows = {row.arm: row for row in analyze(metric).rows}
    for (at, arm), scale in product(((1, "a"), (2, "b")), CONTRASTS):
        found = by_matrices(derivative(scale, at), outcomes, np.column_stack(columns).astype(float))
        half = stats.t.isf(0.025, found[2]) * found[1]
        ends = np.array([found[0], found[0] - half, found[0] + half])
        ends = np.expm1(ends) if scale == "lift" else ends
        assert [getattr(rows[arm], scale + end) for end in ("", "_lower", "_upper")] == close(ends)
        assert (rows[arm].n_control, rows[arm].n_treatment) == (100, (ARM == arm).sum())
        width = np.column_stack(columns).shape[1]
        assert (rows[arm].covariate_columns, rows[arm].max_leverage) == (width, close(found[3]))
        shown = [value([one[ARM == own].mean() for one in outcomes]) for own in ("c", arm)]
        assert [rows[arm].control, rows[arm].treatment] == close(shown)


METRICS = {
    "number": incr.mean("y", covariate="x"),
    "ratio": incr.ratio("y", "w", covariate="x"),
    "several": incr.mean("y", covariate=["x", "plan", "z"]),
}


def test_several_are_read_from_every_library(library):
    same(analyze(METRICS["several"], data=library(TABLE)), analyze(METRICS["several"]))


@pytest.mark.parametrize("metric", METRICS.values(), ids=METRICS)
def test_neither_the_order_nor_a_far_origin_of_a_covariate_matters(metric):
    want = analyze(metric)
    same(analyze(metric, data=TABLE.sample(fraction=1.0, shuffle=True, seed=3)), want)
    moved = TABLE.with_columns(x=1e6 + pl.col("x") / 8.0, plan=pl.lit("the ") + pl.col("plan"))
    same(analyze(metric, data=moved), want)
    assert numbers(analyze(incr.mean("y", covariate=["x"]))) == numbers(analyze(METRICS["number"]))


def test_a_segment_is_adjusted_on_its_own_units():
    for covariate in ("x", ["x", "plan"]):
        metric = incr.mean("y", covariate=covariate)
        split = analyze(metric, by="where", segment_correction="none")
        for where in ("eu", "us"):
            rows = [row for row in split.rows if row.segment == where]
            alone = analyze(metric, data=TABLE.filter(pl.col("where") == where))
            assert [row.diff_lower for row in rows] == close(
                [row.diff_lower for row in alone.rows], 1e-9
            )


# Gaps


def test_a_gap_is_filled_as_the_rule_says():
    gap = np.where(Z > 1.2, np.nan, X)
    by_hand = {"zero": np.nan_to_num(gap), "mean": np.where(Z > 1.2, np.nanmean(gap), gap)}
    for rule, column in by_hand.items():
        for others in ([], ["z"]):
            metric = incr.mean("y", covariate=["gap", *others], covariate_missing=rule)
            table = TABLE.with_columns(gap=pl.Series(column))
            filled = analyze(incr.mean("y", covariate=["gap", *others]), data=table)
            found = analyze(metric)
            same(found, filled)
            assert [note.code for note in found.notes] == ["covariate_filled"]
    # A category has no mean, and a column without a value none either: that metric has no row.
    empty = TABLE.with_columns(gap=pl.lit(None, dtype=pl.Float64))
    for covariate, data in (("hole", TABLE), (["x", "hole"], TABLE), ("gap", empty)):
        lost = incr.mean("y", covariate=covariate, covariate_missing="mean", name="lost")
        result = analyze(lost, incr.mean("y"), data=data)
        assert [row.reason for row in result.rows] == ["missing_covariate"] * 2 + [None] * 2


def gaps(control, others, **also):
    """TABLE where so many units of control and of each other arm lack `x`, and `also` shares it."""
    first = {"c": 0, "a": 100, "b": 160}
    counts = {"c": control, "a": others, "b": others}
    gone = pl.int_range(pl.len()).is_in(
        [first[arm] + at for arm in first for at in range(counts[arm])]
    )
    names = [pl.when(~gone).then(name).alias(new) for new, name in {"few": "x", **also}.items()]
    return TABLE.with_columns(names, gone=gone)


def test_marked_gaps_of_a_number_and_of_a_category_are_noted_alike():
    for column in ("gap", "hole"):
        metric = incr.mean("y", covariate=column, covariate_missing="indicator")
        (note,) = analyze(metric).notes
        counts = {arm: int((Z[arm == ARM] > 1.2).sum()) for arm in ("c", "a", "b")}
        assert (note.code, note.details["covariate"]) == ("covariate_filled", column)
        assert note.details["filled"] == counts


@pytest.mark.parametrize("counts", [(1, 0), (2, 0), (1, 1)], ids=["one", "two", "one in each"])
def test_a_gap_of_one_or_two_units_does_not_cost_the_metric(counts):
    """They keep the average, or a category's most common level, and the result says so."""
    data = gaps(*counts, rarely="plan").filter(pl.col("arm") != "b")
    common = data["rarely"].mode()[0]
    whole = data.with_columns(
        few=pl.col("few").fill_null(pl.col("few").mean()), rarely=pl.col("rarely").fill_null(common)
    )
    for covariate in ("few", "rarely", ["few", "rarely"], ["z", "few"]):
        metric = incr.mean("y", covariate=covariate, covariate_missing="indicator")
        found = analyze(metric, data=data)
        same(found, analyze(metric, data=whole))
        assert found.rows[0].effect is not None
        names = [name for name in np.atleast_1d(covariate).tolist() if name != "z"]
        (told,) = small(found, "covariate_gap_filled")
        assert told.details == {"covariates": names, "segments": []}
    split = analyze(metric, data=data, by="where", segment_correction="none")
    assert all(row.effect is not None for row in split.rows)
    assert len(small(split, "covariate_gap_filled")) == 1


def test_a_gap_has_an_effect_of_its_own_only_where_no_unit_sets_it_alone():
    """One unit of a small arm sets it, whatever a large arm adds; so does the one unit by which the
    gaps of two covariates differ.
    """
    tiny = TABLE.filter((pl.col("arm") == "c") | pl.int_range(pl.len()).is_between(100, 119))
    first = pl.int_range(pl.len())
    beside = [
        tiny.with_columns(few=pl.when(~first.is_in([*range(8), *others])).then("x"))
        for others in ([100], [100, 101, 102, 103])
    ]
    one_more = (pl.col("z") > 1.2) | (first == np.argmin(Z))
    differ = TABLE.with_columns(few=pl.when(~one_more).then("z"))
    for data, covariate, columns, names in (
        (beside[0], ["few"], 1, [["few"]]),
        (beside[1], ["few"], 2, []),
        (differ, ["gap", "few"], 3, [["few"]]),
    ):
        metric = incr.mean("y", covariate=covariate, covariate_missing="indicator")
        found = analyze(metric, data=data)
        assert found.rows[0].effect is not None
        assert found.rows[0].covariate_columns == columns
        told = small(found, "covariate_gap_filled")
        assert [note.details["covariates"] for note in told] == names


def test_only_the_gap_that_a_unit_sets_alone_loses_its_effect():
    """Neither one that an outlier happens to share, nor a rarer one that others of its arm have."""
    at, seen = pl.int_range(pl.len()), set()
    metric = incr.mean("y", covariate=["x", "few"], covariate_missing="indicator")
    for far in [*np.linspace(40.0, 42.5, 11), 1e4]:  # first with its gap at the limit
        shared = TABLE.with_columns(
            x=pl.when(at == 3).then(far).otherwise("x"), few=pl.when(at % 10 != 3).then("z")
        )
        result = analyze(metric, data=shared)
        named = [note.details["covariate"] for note in small(result, "high_leverage")]
        assert not small(result, "covariate_gap_filled")
        assert named == ["x"] if result.rows[0].reason else result.rows[0].covariate_columns == 3
        seen.add(result.rows[0].reason)
    assert seen == {None, "high_leverage"}
    # Unit 100 alone of its arm lacks "often"; two others of that arm lack "few" with it.
    two = TABLE.filter(pl.col("arm") != "b").with_columns(
        few=pl.when(~at.is_between(100, 102)).then("z"),
        often=pl.when(~at.is_in([0, 1, 2, 100])).then("x"),
    )
    metric = incr.mean("y", covariate=["few", "often"], covariate_missing="indicator")
    result = analyze(metric, data=two)
    (note,) = small(result, "covariate_gap_filled")
    assert note.details["covariates"] == ["often"] and result.rows[0].effect is not None


def test_a_number_and_a_category_that_share_their_gaps_have_one_column_for_them():
    metric = incr.mean("y", covariate=["gap", "hole"], covariate_missing="indicator")
    filled = TABLE.with_columns(
        gap=pl.col("gap").fill_null(0.0), hole=pl.col("hole").fill_null("free"), gone=Z > 1.2
    )
    same(analyze(metric), analyze(incr.mean("y", covariate=["gap", "hole", "gone"]), data=filled))


LOOKS = {
    "design": incr.Randomized(allocation={"c": 1, "a": 1}, scheme="independent"),
    "sequential": incr.Sequential(method="asymptotic", expected_units=400),
    "unit": "id",
    "exposed": "enter",
}
REMINDED = {"design": incr.Encouragement(uptake="won")}


@pytest.mark.parametrize("rule", ["mean", "zero"])
def test_gaps_of_one_arm_that_are_filled_with_a_number_are_warned_of(rule):
    """A true effect of 1 read 4.2 with the mean of the others, in 200 of 200 such experiments."""
    data = TABLE.with_columns(gap=pl.when((pl.col("arm") != "a") | (pl.col("z") < 0.0)).then("x"))
    metric = incr.mean("y", covariate="gap", covariate_missing=rule)
    summary = incr.summarize(data, metrics=[metric], arm="arm", control="c")
    marked, plain = (
        "use covariate_missing='indicator', or leave out covariate=",
        "leave out covariate=",
    )
    again = "summarize the units again without covariate=, or analyze them with "
    for table, given, way in (
        (data, {}, marked),
        (summary, {"arm": None}, again + "covariate_missing='indicator'"),
        (data, {"design": incr.Encouragement(uptake="won")}, plain),  # it takes no 'indicator'
    ):
        result = analyze(metric, data=table, **given)
        (note,) = [note for note in result.notes if "gap" in note.code or "filled" in note.code]
        assert note.code == "covariate_gaps_differ_by_arm" and note.details["p_value"] < 0.001
        gone = note.details["filled"]["a"]
        assert f"{gone} of 60 in 'a'" in note.message and "0 of 100 in 'c'" in note.message
        assert note.message.endswith(f": {way}")
    # The units of a cluster go missing together, so they are not tested as if each stood alone.
    clusters = replace(summary.arms, clusters={"a": 6, "b": 8, "c": 10})
    result = incr.analyze(replace(summary, arms=clusters), control="c")
    (note,) = [note for note in result.notes if "gap" in note.code or "filled" in note.code]
    assert (note.code, note.details["p_value"]) == ("covariate_filled", None)


@pytest.mark.parametrize(
    ("covariate", "given", "ways"),
    [
        ("gap", {}, ("indicator", "mean")),
        (["z", "gap"], {}, ("indicator", "mean")),
        ("hole", {}, ("indicator",)),
        ("gap", LOOKS, ("zero",)),
        ("gap", REMINDED, ("mean", "zero")),
    ],
    ids=["one", "several", "a category", "looks", "an encouragement"],
)
def test_a_gap_without_a_rule_refuses_the_call_and_each_way_out_works(covariate, given, ways):
    data = TABLE.filter(pl.col("arm") != "b").with_columns(enter=pl.int_range(pl.len()) % 7)
    with pytest.raises(incr.InvalidData) as raised:
        analyze(incr.mean("y", covariate=covariate), incr.mean("y", name="b"), data=data, **given)
    column = "hole" if covariate == "hole" else "gap"
    error = raised.value
    assert (error.code, error.field, error.value) == ("missing_values", "covariate", column)
    assert error.details == {"rows": int((Z[ARM != "b"] > 1.2).sum())}
    assert tuple(re.findall(r"covariate_missing='(\w+)'", error.route)) == ways  # the safest first
    for way in ways:
        metric = incr.mean("y", covariate=covariate, covariate_missing=way)
        assert any(row.effect is not None for row in analyze(metric, data=data, **given).rows)


def test_true_and_false_beside_none_in_pandas_are_refused_with_a_way_that_works():
    """Such a column holds Python's objects, which are read as a category."""
    data = TABLE.with_columns(seen=pl.when(pl.col("z") <= 1.2).then(pl.col("x") > 10.0))
    with pytest.raises(incr.InvalidData) as raised:
        analyze(incr.mean("y", covariate="seen"), data=data.to_pandas())
    assert raised.value.code == "missing_values" and "'indicator'" in raised.value.route
    metric = incr.mean("y", covariate="seen", covariate_missing="indicator")
    same(analyze(metric, data=data.to_pandas()), analyze(metric, data=data))


def test_a_summary_names_the_ways_that_it_can_hold():
    with pytest.raises(incr.InvalidData) as raised:
        incr.summarize(TABLE, metrics=[incr.mean("y", covariate="gap")], arm="arm", control="c")
    assert "'mean'" in raised.value.route and "'indicator'" not in raised.value.route


def test_a_gap_of_a_unit_that_is_left_out_is_no_gap():
    lost = TABLE.with_columns(y=pl.when(pl.col("z") <= 1.2).then("y"))
    for covariate in ("gap", ["z", "gap"], "hole"):
        found = analyze(incr.mean("y", covariate=covariate, missing="skip"), data=lost)
        same(found, analyze(incr.mean("y", covariate=covariate), data=lost.drop_nulls("y")))


def test_a_unit_without_an_outcome_is_left_out_with_its_covariates():
    lost = TABLE.with_columns(y=pl.when(pl.col("z") < 1.0).then("y"))
    for covariate in ("x", ["x", "plan"]):
        for make in (incr.mean, lambda y, **given: incr.ratio(y, "w", **given)):
            found = analyze(make("y", covariate=covariate, missing="skip"), data=lost)
            same(found, analyze(make("y", covariate=covariate), data=lost.drop_nulls("y")))


# Days


@pytest.mark.parametrize("covariate", ["x", "plan", ["x", "plan"]], ids=["one", "category", "both"])
def test_a_window_of_days_is_adjusted_as_its_totals_are(covariate):
    """The same rows as a table of each unit's total, or whether it came back, made by hand."""
    days = pl.DataFrame({"day": range(4)})
    table = TABLE.join(days, how="cross").with_columns(
        enter=0, y=pl.col("y") * (1 + pl.col("day")), back=(pl.col("z") > 0.5 - pl.col("day"))
    )
    in_days = {"unit": "id", "date": "day", "exposed": "enter"}
    whole = TABLE.with_columns(y=pl.col("y") * 3, back=(pl.col("z") > -1.5))
    makes = (
        (lambda **own: incr.mean("y", days=2, **own), lambda **own: incr.mean("y", **own)),
        (
            lambda **own: incr.retention("back", (1, 3), **own),
            lambda **own: incr.conversion("back", **own),
        ),
    )
    for window, total in makes:
        found = analyze(window(covariate=covariate), data=table, **in_days)
        same(found, analyze(total(covariate=covariate), data=whole))
    for trend in ("daily", "cumulative"):
        with pytest.raises(incr.Unsupported) as raised:
            analyze(incr.mean("y", covariate=covariate), data=table, trend=trend, **in_days)
        assert raised.value.field == "covariate" and raised.value.route


# What costs a row


LONE = TABLE.filter((pl.col("arm") != "b") | (pl.int_range(pl.len()) == N - 1))
FEW = TABLE.group_by("arm", maintain_order=True).head(9)
NEAR = TABLE.with_columns(w=pl.col("z") + 0.3 * pl.col("x") - 2.5)
SPLIT = TABLE.with_columns(site=pl.col("arm").replace_strict({"c": 1.0, "a": 2.0, "b": 2.0}))
FEWER = pl.int_range(pl.len()).is_in([0, 1, 2, 100, 101, 170])  # two or more, but one unit in "b"
RARE = TABLE.with_columns(plan=pl.when(FEWER).then(pl.lit("few")).otherwise("plan"))
FEWEST = pl.int_range(pl.len()).is_in([0, 100, 101, 160, 161])  # one unit in control
NOWHERE = TABLE.with_columns(plan=pl.when(FEWEST).then(pl.lit("few")).otherwise("plan"))
FAR = TABLE.with_columns(x=pl.when(pl.int_range(pl.len()) == 3).then(1e4).otherwise("x"))
MINUS = TABLE.with_columns(down=-pl.col("y"))
LOW = TABLE.with_columns(w=pl.when(pl.col("arm") == "b").then(-1.0).otherwise("w"))


@pytest.mark.parametrize(
    ("metric", "data", "reasons"),
    [
        (incr.mean("y", covariate="flat"), TABLE, ["constant_covariate"] * 2),
        (incr.mean("y", covariate=["x", "twice"]), TABLE, ["redundant_covariates"] * 2),
        (incr.mean("y", covariate="id"), TABLE, ["rare_category"] * 2),
        (incr.mean("y", covariate=["x", "z"]), FEW, ["too_many_covariates"] * 2),
        (incr.mean("y", covariate=["x", "z"]), FAR, ["high_leverage"] * 2),
        (incr.mean("y", covariate="x"), LONE, [None, "too_few_units"]),
        (incr.mean("y", covariate=["x", "z"]), LONE, [None, "too_few_units"]),
        (incr.ratio("y", "w", covariate="x"), LOW, [None, "nonpositive_denominator"]),
        (incr.ratio("y", "w", covariate=["x", "z"]), LOW, [None, "nonpositive_denominator"]),
        (incr.ratio("y", "w", covariate=["x", "plan"]), NEAR, ["unreliable_lift"] * 2),
        (incr.mean("y", covariate=["x", "site"]), SPLIT, ["redundant_covariates"] * 2),
        (incr.mean("y", covariate="plan"), RARE, [None, "rare_category"]),
        (incr.mean("y", covariate="plan"), NOWHERE, ["rare_category"] * 2),
    ],
)
def test_a_row_that_cannot_be_adjusted_says_why_and_the_others_stand(metric, data, reasons):
    result = analyze(metric, incr.mean("z", name="other"), data=data)
    assert [row.reason for row in result.rows if row.metric == metric.name] == reasons
    lost = [row for row in result.rows if row.metric == metric.name and row.reason]
    assert {row.diff for row in lost} == {None} and {row.finding for row in lost} == {"unavailable"}
    assert "u7" not in repr(result)  # nor does a note print what a column holds


THIN = TABLE.filter((pl.col("arm") != "b") | (pl.int_range(pl.len()) >= N - 8))
HALF = TABLE.with_columns(half=pl.when((pl.col("arm") != "b") | (pl.col("z") < 1)).then("plan"))
VAGUE = TABLE.with_columns(w=pl.when(pl.col("arm") == "b").then(pl.col("z") + 0.5).otherwise("w"))


@pytest.mark.parametrize(
    ("metric", "data", "reason"),
    [
        (incr.mean("y", covariate=["x", "z"]), THIN, "too_many_covariates"),
        (incr.mean("y", covariate="plan"), RARE, "rare_category"),
        (incr.ratio("y", "w", covariate=["x", "z"]), VAGUE, "unreliable_lift"),
        (
            incr.mean("y", covariate=["x", "half"], covariate_missing="mean"),
            HALF,
            "missing_covariate",
        ),
    ],
    ids=["few units", "a rare level", "a vague denominator", "a gap"],
)
def test_an_arm_that_cannot_be_adjusted_leaves_the_others_as_without_it(metric, data, reason):
    result = analyze(metric, data=data)
    assert [row.reason for row in result.rows] == [None, reason]
    alone = analyze(metric, data=data.filter(pl.col("arm") != "b")).rows[0]
    assert (result.rows[0].diff, result.rows[0].p_value) == (alone.diff, alone.p_value)
    assert [(note.code, note.arm) for note in result.notes] == [(reason, "b")]


def test_the_regression_answers_only_where_its_coverage_was_simulated():
    """At the limits of `regression.py` and `columns.py`: one step further there is no row."""

    def reason(arm, **columns):
        data = pl.DataFrame({"arm": arm, "y": RNG.normal(5.0, 1.0, len(arm)), **columns})
        result = analyze(incr.mean("y", covariate=[*columns]), data=data)
        crowds.extend(small(result, lost))
        return result.rows[0].reason

    lost, crowds = "too_many_covariates", []
    for few, want in ((10, None), (9, lost)):  # two columns for the units of the smaller arm
        p, q = np.arange(100 + few) % 2, np.arange(100 + few) // 2 % 2
        assert reason(["c"] * 100 + ["a"] * few, p=p, q=q) == want
    for far, want in ((3.0, None), (12.0, "high_leverage")):  # one unit weighs under 0.45, or 0.6
        p = np.array([-1.0, 1.0] * 50 + [far])
        assert reason(["c", "c", "a", "a"] * 25 + ["c"], p=p, q=RNG.normal(size=101)) == want
    arm = ["c"] * 1200 + ["a"] * 1200
    for levels, want in ((200, None), (201, lost)):
        assert reason(arm, p=[f"l{i % levels}" for i in range(2400)]) == want
    for levels, want in ((55, None), (56, lost)):  # 149 columns, and 54 or 55 beside them
        p, q = (
            [f"l{i // step % most}" for i in range(2400)] for step, most in ((1, 150), (7, levels))
        )
        assert reason(arm, p=p, q=q) == want
    told = [tuple(note.details.items()) for note in crowds]
    limits = ((None, 2, 1), ("p", 200, 199), (None, 204, 203))
    assert told == [
        tuple(zip(("covariate", "columns", "most"), one, strict=True)) for one in limits
    ]


def test_two_units_beside_covariates_that_never_change_are_compared_plainly():
    """In a small segment too, which must not take the others with it, and in a pilot."""
    at = pl.int_range(pl.len())
    data = TABLE.filter((pl.col("arm") == "c") | at.is_between(100, 101)).with_columns(
        same=pl.lit("one"), rare=pl.when(at > 0).then(3.0)
    )
    for covariate in (["flat", "same"], "same", "rare", ["rare", "same"]):
        metric = incr.mean("y", covariate=covariate, covariate_missing="indicator")
        plain = analyze(incr.mean("y"), data=data).rows[0]
        (row,) = analyze(metric, data=data).rows
        assert (row.diff, row.diff_se) == (close(plain.diff), close(plain.diff_se))
        assert row.reason is None and 1.0 <= row.df < 1.2  # the spread of two units
        incr.Baseline.from_data(data, metric, arm="arm", control="c")
        for arms in ("c", "a"):  # the small one may be either
            turned = analyze(metric, data=data, control=arms).rows[0]
            assert abs(turned.diff) == close(abs(plain.diff))
    changes = TABLE.with_columns(
        where=pl.when(at.is_in([0, 1, 100, 101, 160, 161])).then(pl.lit("tiny")).otherwise("where"),
    ).with_columns(x=pl.when(pl.col("where") == "tiny").then(1.0).otherwise("x"))
    split = analyze(incr.mean("y", covariate=["x", "flat"]), data=changes, by="where")
    assert len(split.rows) == 6 and all(row.effect is not None for row in split.rows)


def test_a_unit_that_carries_the_fit_is_named_by_its_covariate_and_costs_one_metric():
    lost = incr.mean("y", covariate=["z", "x"], name="lost", role="secondary")
    result = analyze(lost, incr.mean("y", covariate="z", role="secondary"), data=FAR)
    (note,) = [note for note in result.notes if note.code == "high_leverage"]
    assert note.details["covariate"] == "x" and note.details["leverage"] > 0.45
    # Beside another secondary it only counts as one that is not selected.
    assert [row.selected for row in result.rows] == [None, None, True, False]


@pytest.mark.parametrize("covariate", ["x", ["x", "z"]], ids=["one", "several"])
def test_a_metric_that_its_covariates_give_exactly_has_no_finding(covariate):
    """What is left of it is rounding, while a small effect in small noise is still found."""
    arm = np.repeat(["c", "a"], 100)
    for scale, seed in product([1e-6, 1e-3, 1.0, 1e4, 1e9], range(10)):
        x, z, noise = scale * np.random.default_rng(seed).normal(size=(3, 200))
        for far in (0.0, 100.0, 1e8):
            exact = 2.0 * x + 3.0 * z * (covariate != "x") + far * scale
            data = pl.DataFrame({"arm": arm, "x": x, "z": z, "y": exact, "w": 2.0 * exact})
            metric = incr.mean("y", covariate=covariate)
            (row,) = analyze(metric, data=data).rows
            assert (row.finding, row.reason, row.p_value) == ("unavailable", "zero_variance", None)
        ratio = incr.ratio("y", "w", covariate=covariate)
        (row,) = analyze(ratio, data=data).rows  # the same in every unit
        assert (row.finding, row.p_value) == ("unavailable", None)
        exact = 2.0 * x + 3.0 * z * (covariate != "x") + 100.0 * scale
        small = 1e-5 * (noise + 2.0 * scale * (arm == "a"))
        (row,) = analyze(metric, data=data.with_columns(y=exact + small)).rows
        assert row.finding == "higher" and row.diff == close(2e-5 * scale, 0.3)


@pytest.mark.parametrize("half", [32, 64])
def test_a_denominator_that_adjusting_takes_to_nothing_is_zero(half):
    """Worked by hand: the slope is 1, and the treated denominator is `x` less the common mean, 2.

    What the regression leaves of it is rounding, of one sign with 32 units and the other with 64.
    """
    x = np.concatenate([np.tile([-1.0, 1.0], half), np.tile([3.0, 5.0], half)])
    treated = np.repeat([False, True], 2 * half)
    data = pl.DataFrame({"arm": np.where(treated, "a", "c"), "x": x, "y": 20.0 + x + x % 3})
    for below, reason in ((2.0, "zero_denominator"), (3.0, "nonpositive_denominator")):
        data = data.with_columns(w=np.where(treated, x - below, x + 16.0))
        for rule in ("refuse", "indicator"):  # one number, and the regression
            metric = incr.ratio("y", "w", covariate="x", covariate_missing=rule)
            (row,) = analyze(metric, data=data).rows
            assert (row.reason, row.diff) == (reason, None)


def test_a_secondary_that_cannot_be_adjusted_stays_in_its_family():
    lost = incr.mean("y", covariate="flat", name="lost", role="secondary")
    result = analyze(incr.mean("y", covariate="x", role="secondary"), lost)
    assert [row.selected for row in result.rows] == [True, False, None, None]


@pytest.mark.parametrize("covariate", ["x", ["x", "z"]], ids=["one", "several"])
def test_a_mean_that_adjusting_takes_below_zero_leaves_the_difference(covariate):
    moved = TABLE.with_columns(y=pl.col("y") - 13.9)
    row = analyze(incr.mean("y", covariate=covariate), data=moved).rows[1]
    whole = analyze(incr.mean("y", covariate=covariate)).rows[1]
    assert (row.lift, row.reason, row.scale) == (None, "nonpositive_mean", "diff")
    assert row.diff_upper == close(whole.diff_upper, 1e-9)
    # Turned round, a ratio's difference is the same with the other sign, and so is its test.
    row = analyze(incr.ratio("down", "w", covariate=covariate), data=MINUS).rows[1]
    whole = analyze(incr.ratio("y", "w", covariate=covariate)).rows[1]
    assert (row.lift, row.reason, row.scale) == (None, "nonpositive_mean", "diff")
    assert [row.diff, row.diff_lower] == close([-whole.diff, -whole.diff_upper], 1e-9)
    assert row.p_value is not None and row.finding != "unavailable"


@pytest.mark.parametrize("covariate", ["x", ["x", "z"]], ids=["one", "several"])
def test_so_it_does_by_segment(covariate):
    metric = incr.ratio("down", "w", covariate=covariate)
    split = analyze(metric, data=MINUS, by="where", segment_correction="none")
    alone = analyze(metric, data=MINUS.filter(pl.col("where") == "eu"))
    rows = [row for row in split.rows if row.segment == "eu"]
    assert [row.reason for row in rows] == ["nonpositive_mean"] * 2
    assert [row.diff_lower for row in rows] == close([row.diff_lower for row in alone.rows], 1e-9)
    assert [row.p_value for row in rows] == close([row.p_value for row in alone.rows], 1e-9)


@pytest.mark.parametrize("covariate", ["x", ["x", "z"]], ids=["one", "several"])
def test_a_lift_over_a_mean_near_zero_is_withheld(covariate):
    near = TABLE.with_columns(y=0.2 * pl.col("y") - 2.6)
    for row in analyze(incr.mean("y", covariate=covariate), data=near).rows:
        assert min(row.control, row.treatment) > 0
        assert (row.lift, row.reason, row.scale) == (None, "unreliable_lift", "diff")
        assert row.diff_lower < row.diff < row.diff_upper and row.p_value is not None


def test_a_number_past_the_floats_costs_one_segment_and_not_the_call():
    metric = incr.ratio("y", "w", covariate=["x", "z"])
    huge = pl.when(pl.col("where") == "us")
    past = TABLE.with_columns(
        y=huge.then(pl.col("y") * 1e150).otherwise("y"), w=huge.then(1e-159).otherwise("w")
    )
    rows = analyze(metric, data=past, by="where").rows
    assert [row.reason for row in rows] == [None, None, *["not_representable"] * 2]
    with pytest.raises(incr.OutOfRange):
        analyze(metric, data=past.filter(pl.col("where") == "us"))
    # So strict a level has no end for the lift; the difference still has its own.
    few = TABLE.group_by("arm", maintain_order=True).head(12)
    for row in analyze(
        incr.mean("y", covariate=["x"], covariate_missing="indicator"), data=few, alpha=1e-90
    ).rows:
        assert (row.lift, row.reason) == (None, "not_representable") and row.diff_upper > row.diff


# Notes and refusals


def test_what_a_reader_should_know_is_noted():
    moved = TABLE.with_columns(x=pl.col("x") + 1.5 * (pl.col("arm") == "a"))
    for covariate in ("x", ["x", "z"]):
        (note,) = analyze(incr.mean("y", covariate=covariate), data=moved).notes
        assert (note.code, note.arm) == ("covariate_imbalance", "a")
    (note,) = analyze(incr.mean("y", covariate=["x", "flat"])).notes
    assert (note.code, note.details["covariates"]) == ("constant_covariate", ["flat"])
    same(analyze(incr.mean("y", covariate=["x", "z", "flat"])), analyze(SEVERAL))


def of_two_arms(columns, arm):
    """Hotelling's test that two arms have the same means, from the textbook."""
    held = [np.column_stack(columns)[ARM == one] for one in ("c", arm)]
    (n, p), m = held[0].shape, len(held[1])
    pooled = ((n - 1) * np.cov(held[0].T) + (m - 1) * np.cov(held[1].T)) / (n + m - 2)
    gap = held[1].mean(axis=0) - held[0].mean(axis=0)
    size = n * m / (n + m) * gap @ np.linalg.solve(pooled, gap)
    return stats.f.sf(size * (n + m - p - 1) / (p * (n + m - 2)), p, n + m - p - 1)


def test_an_imbalance_is_noted_from_one_in_a_thousand():
    seen = set()
    for shift in np.linspace(-1.5, 1.5, 25):
        x = X + shift * (ARM == "a")
        data = TABLE.with_columns(x=x)
        single = stats.ttest_ind(x[ARM == "a"], x[ARM == "c"], equal_var=False).pvalue
        for covariate, p in (("x", single), (["x", "z"], of_two_arms([x, Z], "a"))):
            result = analyze(incr.mean("y", covariate=covariate), data=data)
            found = [note.details["p_value"] for note in result.notes if note.arm == "a"]
            assert found == ([close(p)] if p < 0.001 else [])
            seen.add("below" if p < 0.001 else "just above" if p < 0.05 else "above")
    assert seen == {"below", "just above", "above"}


def test_a_result_with_notes_reads_back_as_it_was(tmp_path):
    moved = TABLE.with_columns(x=pl.col("x") + 1.5 * (pl.col("arm") == "a"))
    result = analyze(SEVERAL, data=moved)
    result.save(tmp_path / "result.json")
    assert result.notes and incr.load(tmp_path / "result.json") == result


def small(result, code):
    return [note for note in result.notes if note.code == code]


def test_one_covariate_beside_a_small_arm_is_noted():
    """Its error takes the slope as known, which the regression of several does not."""
    for units, noted in ((30, []), (29, ["a"])):
        data = TABLE.filter(
            (pl.col("arm") == "c") | (pl.int_range(pl.len()).is_between(100, 99 + units))
        )
        for metric in (incr.mean("y", covariate="x"), incr.ratio("y", "w", covariate="x")):
            found = small(analyze(metric, data=data), "adjusted_small_arm")
            assert [note.arm for note in found] == noted
        assert not small(
            analyze(SEVERAL, incr.mean("y", name="plain"), data=data), "adjusted_small_arm"
        )
    split = analyze(incr.mean("y", covariate="x"), data=data, by="where")
    (note,) = small(split, "adjusted_small_arm")  # one for all segments
    assert note.details == {"rows": 2, "units": 14, "segments": ["eu", "us"]}
    design = incr.Encouragement(uptake="went", exclusion="it only reminds")
    data = data.with_columns(went=(pl.col("arm") == "a") & (pl.col("z") > -0.5))
    (note,) = small(
        analyze(incr.mean("y", covariate="x"), data=data, design=design), "adjusted_small_arm"
    )
    assert note.details["rows"] == 2  # of assignment, and on takers


def converted(control, treatment, units):
    """Two arms of conversions, and a covariate that says nothing of them."""
    index = np.arange(units)
    arms = {"arm": np.repeat(["c", "a"], units), "x": np.tile(index % 2, 2)}
    return pl.DataFrame(arms | {"won": np.concatenate([index < control, index < treatment])})


@pytest.mark.parametrize(
    ("counts", "given", "role"),
    [
        ((10, 22, 1000), {}, None),
        ((2500, 2600, 9000), {"alpha": 0.01}, None),
        ((1500, 1586, 10000), {"alternative": "greater"}, None),
        ((1500, 1586, 10000), {"alternative": "greater", "fdr": 0.05}, "secondary"),
        ((1500, 1700, 10000), {"alternative": "greater", "fdr": 0.05}, "secondary"),
        ((900, 1000, 10000), {"alternative": "greater", "fdr": 0.05}, "secondary"),
        ((900, 1000, 10000), {"alternative": "greater", "fdr": 0.05}, "on its difference"),
        ((2500, 2629, 9000), {}, "secondary"),
        ((2500, 2800, 9000), {}, None),
    ],
)
def test_a_conversion_whose_exact_test_the_covariate_takes_away_is_noted(counts, given, role):
    """It is noted just where the same call without the covariate is tested exactly."""
    data, options = converted(*counts), {"role": role}
    if role == "on its difference":
        options = {"role": "secondary", "better": "higher", "margin_diff": 0.001}
    (plain,) = analyze(incr.conversion("won", **options), data=data, **given).rows
    for covariate, rule in (("x", "refuse"), ("x", "indicator")):
        metric = incr.conversion("won", covariate=covariate, covariate_missing=rule, **options)
        result = analyze(metric, data=data, **given)
        found = small(result, "adjusted_small_counts")
        assert len(found) == (plain.method == "exact")
        assert result.rows[0].successes_control == counts[0]
        for note in found:
            assert "incr.conversion('won')" in note.message


@pytest.mark.parametrize("margin", [{}, {"better": "higher", "margin_diff": 0.1}])
def test_a_covariate_that_explains_every_conversion_leaves_an_answer(margin):
    """Beside a shift between the arms the lift alone, or nothing, is left with an error."""
    data = converted(500, 480, 1000).with_columns(x=2 * pl.col("won") + (pl.col("arm") == "a"))
    result = analyze(incr.conversion("won", covariate="x", **margin), data=data)
    row = result.rows[0]
    assert row.diff_se is None and row.lift_lower < row.lift < row.lift_upper
    assert (row.p_value is None) == bool(margin)
    assert len(small(result, "adjusted_small_counts")) == 1


def test_a_ratio_is_doubted_for_its_adjusted_denominator():
    result = analyze(incr.ratio("y", "w", covariate="x"), data=NEAR)
    columns = [Y, NEAR["w"].to_numpy(), X]
    for note in (one for one in result.notes if one.code == "imprecise_denominator"):
        for at, arm in enumerate(("control", "treatment")):
            mean, se, _ = by_derivatives(lambda *arms, at=at: arms[at][1], columns, note.arm)
            assert note.details[arm] == close(se / mean)
    assert {one.arm for one in result.notes if one.code == "imprecise_denominator"} == {"a", "b"}


SEVERAL = incr.mean("y", covariate=["x", "z"])
MARKED = incr.mean("y", covariate="gap", covariate_missing="indicator")
HALVES = incr.Randomized(allocation={"c": 1, "a": 1}, scheme="independent")
LOOKS = {"sequential": incr.Sequential(method="asymptotic"), "design": HALVES}


@pytest.mark.parametrize(
    ("metric", "given"),
    [
        (SEVERAL, LOOKS),
        (MARKED, LOOKS),
        (SEVERAL, {"design": incr.Encouragement(uptake="clicked")}),
        (SEVERAL, {"design": incr.Randomized(cluster="where")}),
    ],
    ids=["looks", "looks, marked", "encouragement", "clusters"],
)
def test_several_beside_what_they_do_not_serve_are_refused_before_any_data(metric, given):
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[metric], **given)
    assert raised.value.field == "covariate" and "covariate" in raised.value.route


def test_a_summary_serves_one_number_and_nothing_else():
    same(
        incr.analyze(
            incr.summarize(TABLE, metrics=[METRICS["ratio"]], arm="arm", control="c"), control="c"
        ),
        analyze(METRICS["ratio"]),
    )
    for metric in (SEVERAL, MARKED, incr.mean("y", covariate="plan")):
        with pytest.raises(incr.Unsupported) as raised:
            incr.summarize(TABLE, metrics=[metric], arm="arm", control="c")
        assert raised.value.route


def _arms(data, names):
    """The arms' moments and unit rows, as planning hands them to `residuals`."""
    arm = data["arm"].to_numpy()
    values = {name: data[name].to_numpy() for name in data.columns}
    rows = [np.flatnonzero(arm == name) for name in names]
    sums = [centred({"y": values["y"][own]}) for own in rows]
    return sums, rows, values


@pytest.mark.parametrize("names", [("c", "a", "b"), ("c", "a"), ("c",)], ids=["arms", "two", "one"])
def test_residuals_leave_nothing_that_the_covariates_explain(names):
    exact = TABLE.with_columns(
        y=2.0 * pl.col("x") + pl.when(pl.col("arm") == "a").then(1.0).otherwise(0.0)
    )
    sums, rows, values = _arms(exact, names)
    found, slopes = residuals(incr.mean("y", covariate="x"), sums, rows, values)
    assert found.shape == (1, len(rows[0])) and slopes == 1
    np.testing.assert_allclose(found, 0.0, atol=1e-9)


def test_residuals_follow_the_units_of_the_first_arm_in_their_order():
    sums, rows, values = _arms(TABLE, ("c", "a"))
    metric = incr.mean("y", covariate=["x", "z"])
    found, _ = residuals(metric, sums, rows, values)
    backwards, _ = residuals(metric, sums, [rows[0][::-1], rows[1]], values)
    np.testing.assert_allclose(backwards, found[:, ::-1], rtol=1e-9, atol=1e-11)


def test_a_covariate_that_cannot_be_fitted_refuses_the_residuals_by_name():
    sums, rows, values = _arms(RARE, ("c", "a", "b"))
    with pytest.raises(incr.OutOfRange) as raised:
        residuals(incr.mean("y", covariate="plan"), sums, rows, values)
    assert raised.value.code == "out_of_range" and raised.value.field == "covariate"
    assert "'plan'" in raised.value.reason
