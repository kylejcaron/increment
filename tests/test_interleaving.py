"""What a user notices of an interleaved experiment: its numbers, its check and its refusals."""

import math

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr

RNG = np.random.default_rng(5)
N = 80
BOTH = RNG.poisson(1.0, N)  # what a user clicks whoever ranks
CURRENT = BOTH + RNG.poisson(1.0, N)
NEW = BOTH + RNG.poisson(1.3, N)


def close(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def table(current=CURRENT, new=NEW):
    """One row per user and ranker."""
    users = [f"u{i}" for i in range(len(current))]
    return pl.DataFrame(
        {
            "user": users * 2,
            "ranker": ["current"] * len(current) + ["new"] * len(new),
            "clicks": [*current, *new],
            "any": [*(current > 0), *(new > 0)],
        }
    )


def analyze(data=None, metrics=None, design=None, **given):
    names = {"unit": "user", "arm": "ranker", "control": "current"} | given
    design = incr.Interleaved() if design is None else design
    data = table() if data is None else data
    metrics = [incr.mean("clicks")] if metrics is None else metrics
    return incr.analyze(data, design=design, metrics=metrics, **names)


def test_a_count_is_compared_within_each_user():
    mixed = table().sample(fraction=1.0, shuffle=True, seed=1)
    found = stats.ttest_rel(NEW, CURRENT)
    for result in (analyze(), analyze(mixed)):
        row = result.row(metric="clicks")
        assert (row.arm, row.n_control, row.n_treatment) == ("new", N, N)
        assert (row.control, row.treatment) == close((CURRENT.mean(), NEW.mean()))
        assert (row.diff, row.diff_se) == close(((NEW - CURRENT).mean(), stats.sem(NEW - CURRENT)))
        assert (row.diff_lower, row.diff_upper) == close(tuple(found.confidence_interval(0.95)))
        assert row.p_value == close(found.pvalue)


def test_the_lift_of_a_count_is_what_the_joint_error_of_both_rankers_leaves():
    row = analyze().row(metric="clicks")
    t, c, q = NEW.mean(), CURRENT.mean(), stats.t.isf(0.025, N - 1)
    (vt, vtc), (_, vc) = np.cov(NEW, CURRENT) / N
    assert (row.method, row.lift) == ("fieller", close(t / c - 1))
    for end in (row.lift_lower, row.lift_upper):  # t - (1 + end) c is just rejected
        ratio = 1 + end
        assert abs(t - ratio * c) / math.sqrt(vt - 2 * ratio * vtc + ratio**2 * vc) == close(q)


@pytest.mark.parametrize(
    "picks", [{"current": 5}, {"current": 5, "new": -1}, {"current": 5, "new": 2.5}, [5, 5]]
)
def test_first_picks_that_are_not_two_counts_are_refused(picks):
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.Interleaved(first_picks=picks)
    assert (raised.value.code, raised.value.field) == ("invalid_option", "first_picks")
    assert "first_picks={" in raised.value.route


def codes(result):
    return {note.code for note in result.notes}


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
def test_a_yes_or_no_is_compared_like_a_count_of_nought_or_one(side):
    row = analyze(metrics=[incr.conversion("any")], alternative=side).row(metric="any")
    new, current = (NEW > 0).astype(float), (CURRENT > 0).astype(float)
    assert row.p_value == close(stats.ttest_rel(new, current, alternative=side).pvalue)
    assert (row.control, row.treatment) == close((current.mean(), new.mean()))
    assert (row.successes_control, row.successes_treatment) == (current.sum(), new.sum())
    assert row.lift == close(new.mean() / current.mean() - 1)


def test_a_control_that_earned_nothing_has_no_lift_and_is_tested_on_the_difference():
    new = np.array([0, 1, 2, 0, 1, 3, 1, 0])
    row = analyze(table(current=np.zeros(8, dtype=int), new=new)).row(metric="clicks")
    assert (row.lift, row.reason) == (None, "nonpositive_mean")
    assert (row.diff, row.p_value) == close((new.mean(), stats.ttest_1samp(new, 0).pvalue))


def test_one_user_is_too_few():
    result = analyze(table(CURRENT[:1], NEW[:1]), metrics=[incr.conversion("any")])
    assert result.row(metric="any").reason == "too_few_units"
    assert "approximate_t" not in codes(result)


def test_users_who_all_differ_by_the_same_amount_leave_nothing_to_test():
    current = np.array([1, 0, 2, 1, 3])
    row = analyze(table(current, current + 1)).row(metric="clicks")
    assert (row.diff, row.lift) == close((1.0, 1 / 1.4))
    assert (row.p_value, row.reason, row.finding) == (None, "zero_relative_variance", "unavailable")
    assert (row.lift_lower, row.lift_upper, row.diff_lower, row.diff_upper) == (None,) * 4


FAIR = incr.Interleaved(first_picks={"current": 500, "new": 500})
PRIMARY = incr.mean("clicks", role="primary", better="higher")
HALF = (np.arange(N) < N // 2).astype(int)


def sparse(first, events):
    """1,000 users of whom `events` have one event, the first of them user `first`."""
    return ((np.arange(1000) >= first) & (np.arange(1000) < first + events)).astype(int)


@pytest.mark.parametrize(
    ("current", "new", "finding", "reason"),
    [  # one ranker's values a multiple of the other's: the lift has no error
        (HALF, 0 * HALF, "worse", "zero_relative_variance"),
        (HALF, 2 * HALF, "better", "zero_relative_variance"),
        # control earned so little that the set of lifts has no two ends
        (sparse(0, 3), sparse(3, 15), "better", "disconnected_interval"),
        (sparse(3, 15), sparse(0, 3), "worse", None),
    ],
)
def test_a_difference_is_tested_where_the_lift_cannot_decide(current, new, finding, reason):
    result = analyze(table(current, new), metrics=[PRIMARY], design=FAIR)
    row, found = result.row(metric="clicks"), stats.ttest_rel(new, current)
    assert row.p_value == close(found.pvalue)
    assert (row.diff_lower, row.diff_upper) == close(tuple(found.confidence_interval(0.95)))
    assert (row.finding, row.reason) == (finding, reason)
    assert result.decision.verdict == ("pass" if finding == "better" else "block")


@pytest.mark.parametrize(
    ("current", "new", "side", "finding"),
    [(3, 15, "greater", "better"), (15, 3, "less", "worse")],
)
def test_a_selection_does_not_hang_on_which_ranker_is_control(current, new, side, finding):
    current, new = sparse(0, current), sparse(current, new)
    four = [incr.mean("clicks", name=f"m{i}", role="secondary", better="higher") for i in range(4)]
    result = analyze(table(current, new), metrics=four, alternative=side, fdr=0.05)
    p = stats.ttest_rel(new, current, alternative=side).pvalue
    assert [row.p_value for row in result.rows] == [close(p)] * 4
    assert {row.finding for row in result.rows} == {finding}


ABSENT = [f"u{i}" for i in range(0, N, 4)]  # users with no row for "new"


def written_nought(data):
    gone = len(ABSENT)
    rows = pl.DataFrame(
        {"user": ABSENT, "ranker": ["new"] * gone, "clicks": [0] * gone, "any": [False] * gone}
    )
    return pl.concat([data, rows])


def without_new_rows(data):
    return data.filter(~((pl.col("ranker") == "new") & pl.col("user").is_in(ABSENT)))


@pytest.mark.parametrize(
    ("limit", "clip"), [({"floor": 1.0}, np.maximum), ({"cap": 1.0}, np.minimum)]
)
def test_an_absent_row_is_a_written_nought_under_a_limit(limit, clip):
    metric = incr.mean("clicks", **limit)
    left_out = without_new_rows(table())
    written = analyze(written_nought(left_out), metrics=[metric])
    kept = analyze(left_out, metrics=[metric])
    assert (written.rows, written.notes) == (kept.rows, kept.notes)
    (note,) = [note for note in kept.notes if note.code == "values_limited"]
    assert note.details["units"]["new"] == N  # the users without a row count too
    new = np.where(np.arange(N) % 4 == 0, 0, NEW)
    row = written.row(metric="clicks")
    assert (row.control, row.treatment) == close((clip(CURRENT, 1.0).mean(), clip(new, 1.0).mean()))


def test_first_picks_name_boolean_rankers_as_the_control_does():
    flags = table().with_columns(ranker=pl.col("ranker") == "new")
    design = incr.Interleaved(first_picks={"False": 500, "True": 500})
    assert analyze(flags, design=design, control="False").sample_ratio.finding == "consistent"


def test_refusals_count_the_rows_they_find():
    with pytest.raises(incr.IncrementError) as repeated:
        analyze(pl.concat([table(), table().head(1)]))
    assert repeated.value.details["repeated_rows"] == 1
    with pytest.raises(incr.IncrementError) as few:
        analyze(table().filter(pl.col("ranker") == "current"))
    assert few.value.details["rows"] == N


def nan_ids(data):
    ids = pl.col("user").str.slice(1).cast(pl.Float64)
    gone = pl.col("user").is_in(["u3", "u4"]) & (pl.col("ranker") == "current")
    return data.with_columns(user=pl.when(gone).then(float("nan")).otherwise(ids))


def gap(data):
    return data.with_columns(clicks=pl.when(pl.col("user") == "u2").then(None).otherwise("clicks"))


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda t: pl.concat([t, t.head(1)]), "duplicate_units"),
        (lambda t: t.filter(pl.col("ranker") == "current"), "too_few_arms"),
        (lambda t: pl.concat([t, t.head(1).with_columns(ranker=pl.lit("third"))]), "unsupported"),
        (nan_ids, "missing_values"),
        (
            lambda t: t.with_columns(
                user=pl.when((pl.col("ranker") == "current") & pl.col("user").is_in(["u3", "u4"]))
                .then(None)
                .otherwise("user")
            ),
            "missing_values",
        ),
        (
            lambda t: t.with_columns(
                ranker=pl.when(pl.col("user") == "u3").then(None).otherwise("ranker")
            ),
            "missing_values",
        ),
    ],
)
def test_data_that_is_not_one_row_per_user_and_ranker_is_refused(change, code):
    with pytest.raises(incr.IncrementError) as raised:
        analyze(change(table()))
    assert raised.value.code == code and raised.value.route


@pytest.mark.parametrize(
    ("given", "code"),
    [
        ({"control": "old"}, "unknown_control"),
        ({"unit": None}, "missing_option"),
        ({"metrics": [incr.conversion("clicks")]}, "not_binary"),
        ({"metrics": [incr.mean("click")]}, "unknown_column"),
        ({"unit": "usr"}, "unknown_column"),
        ({"arm": "rankers"}, "unknown_column"),
    ],
)
def test_a_call_that_does_not_fit_the_table_is_refused(given, code):
    with pytest.raises(incr.IncrementError) as raised:
        analyze(**given)
    assert raised.value.code == code and raised.value.route


def test_saved_totals_are_refused_with_the_table_to_pass():
    totals = incr.summarize(table(), arm="ranker", control="current", metrics=[incr.mean("clicks")])
    with pytest.raises(incr.IncrementError) as raised:
        analyze(totals)
    assert raised.value.code == "unsupported" and raised.value.route


def test_values_too_large_for_a_float_are_refused():
    with pytest.raises(incr.IncrementError) as raised:
        analyze(table().with_columns(clicks=pl.col("clicks") * 1e200))
    assert raised.value.code == "not_representable" and raised.value.route


def test_a_gap_counts_as_nothing_when_the_metric_says_so():
    row = analyze(gap(table()), metrics=[incr.mean("clicks", missing="zero")]).row(metric="clicks")
    new, current = (np.where(np.arange(N) == 2, 0, one) for one in (NEW, CURRENT))
    assert row.p_value == close(stats.ttest_rel(new, current).pvalue)


def test_an_amount_gets_no_numbers_and_costs_the_other_rows_nothing():
    money = table().with_columns(value=pl.col("clicks") * 1.5)
    result = analyze(money, metrics=[incr.mean("clicks"), incr.mean("value", cap=2.0)])
    assert "values_limited" not in codes(result)  # no number is on the limited values
    row = result.row(metric="value")
    assert (row.reason, row.lift, row.p_value) == ("not_a_count", None, None)
    assert result.row(metric="clicks").p_value == close(stats.ttest_rel(NEW, CURRENT).pvalue)


@pytest.mark.parametrize(
    ("design", "finding", "verdict", "reason"),
    [
        (FAIR, "consistent", "pass", None),
        (
            incr.Interleaved(first_picks={"current": 400, "new": 600}),
            "mismatch",
            "block",
            "allocation_mismatch",
        ),
        (incr.Interleaved(), "unavailable", "not_evaluated", "allocation_not_checked"),
    ],
)
def test_the_first_picks_decide_whether_there_is_a_verdict(design, finding, verdict, reason):
    strong = table(new=CURRENT + 1 + np.arange(N) % 2)  # one or two clicks more, user by user
    result = analyze(strong, metrics=[PRIMARY], design=design)
    assert result.sample_ratio.finding == finding
    assert result.decision.verdict == verdict
    assert reason is None or reason in result.decision.reasons
    assert result.row(metric="clicks").diff == close(1.5)
    assert {"merged_lists", "first_picks"} <= codes(result)


def test_first_picks_of_other_rankers_are_refused():
    with pytest.raises(incr.IncrementError) as raised:
        analyze(design=incr.Interleaved(first_picks={"current": 5, "other": 5}))
    assert raised.value.code == "undeclared_arm" and raised.value.value == "other"


@pytest.mark.parametrize(
    ("of_metric", "of_call", "field"),
    [
        ({}, {"by": "country"}, "by"),
        (
            {},
            {"sequential": incr.Sequential(method="asymptotic", expected_units=600)},
            "sequential",
        ),
        ({"covariate": "past"}, {}, "covariate"),
        ({"covariate": "past", "covariate_missing": "mean"}, {}, "covariate_missing"),
        ({"prior": incr.bayes.Normal(0, 0.1)}, {}, "prior"),
        ({"days": 7}, {}, "days"),
        ({"band": (1, 4)}, {}, "band"),
        ({"role": "guardrail", "better": "lower", "margin_diff": 0.1}, {}, "margin_diff"),
        ({"missing": "skip"}, {}, "missing"),
    ],
)
def test_an_option_without_an_estimate_here_is_refused_before_data(of_metric, of_call, field):
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[incr.mean("clicks", **of_metric)], design=incr.Interleaved(), **of_call)
    assert raised.value.field == field and raised.value.route


def test_a_margin_without_a_guardrail_role_is_routed_without_the_role():
    metric = incr.mean("clicks", role="primary", better="lower", margin_diff=0.1)
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[metric], design=incr.Interleaved())
    assert raised.value.field == "margin_diff" and "role='guardrail'" not in raised.value.route


@pytest.mark.parametrize(
    "metric", [incr.quantile("clicks", 0.5), incr.retention("clicks", (2, 4))], ids=str
)
def test_a_kind_without_an_estimate_here_is_not_routed_to_a_conversion_of_a_count(metric):
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[metric], design=incr.Interleaved())
    assert raised.value.field == "metrics" and "incr.conversion('clicks')" not in raised.value.route


@pytest.mark.parametrize(
    "ask",
    [
        lambda spec, base: incr.sample_size(base, spec, lift=0.05),
        lambda spec, base: incr.power(base, spec, lift=0.05, n_total=1000),
        lambda spec, base: incr.mde(base, spec, n_total=1000),
        lambda spec, base: incr.Baseline.from_data(
            table(), spec.metrics[0], design=incr.Interleaved()
        ),
    ],
    ids=["sample_size", "power", "mde", "from_data"],
)
def test_sizing_is_refused_without_a_route_to_the_size_of_an_ab_test(ask):
    spec = incr.Spec(metrics=[incr.mean("clicks")], design=incr.Interleaved())
    with pytest.raises(incr.Unsupported) as raised:
        ask(spec, incr.Baseline.mean(2.0, 1.5))
    assert raised.value.field == "design"
    assert "without design" not in raised.value.route


def test_the_split_of_by_is_routed_to_one_call_each():
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[incr.mean("clicks")], design=incr.Interleaved(), by="country")
    assert "'country'" in raised.value.route and "first_picks" in raised.value.route


@pytest.mark.parametrize(
    ("picks", "said"),
    [((2988, 3012), ["current 2,988", "new 3,012"]), ((0, 0), ["no competing pair"])],
)
def test_the_note_on_first_picks_says_the_counts(picks, said):
    design = incr.Interleaved(first_picks=dict(zip(("current", "new"), picks, strict=True)))
    result = analyze(design=design)
    (note,) = (note for note in result.notes if note.code == "first_picks")
    assert all(words in note.message for words in said), note.message


def test_one_user_who_differs_is_counted_as_one():
    new = np.where(np.arange(N) < 1, 1 - (CURRENT > 0), CURRENT)
    result = analyze(table(new=new), metrics=[incr.conversion("any")])
    (note,) = (note for note in result.notes if note.code == "approximate_t")
    assert "on 1 user whose" in note.message


@pytest.mark.parametrize("extra", [{}, {"exposed_day": 1}])  # the column reorders the words
def test_a_gap_is_refused_with_a_route_that_names_no_skip(extra):
    data = gap(table()).with_columns(**{name: pl.lit(value) for name, value in extra.items()})
    with pytest.raises(incr.IncrementError) as raised:
        analyze(data, metrics=[incr.mean("clicks")])
    assert raised.value.code == "missing_values"
    assert "missing='zero'" in raised.value.route and "skip" not in raised.value.route


def test_first_picks_that_spell_one_boolean_ranker_twice_are_refused():
    flags = table().with_columns(ranker=pl.col("ranker") == "new")
    picks = {"True": 5, "true": 5}
    with pytest.raises(incr.IncrementError) as raised:
        analyze(flags, design=incr.Interleaved(first_picks=picks), control="False")
    assert raised.value.code == "undeclared_arm" and raised.value.route


def test_rankers_named_by_numbers_are_read_as_any_label():
    numbered = table().with_columns(ranker=(pl.col("ranker") == "new").cast(pl.Int64))
    design = incr.Interleaved(first_picks={0: 500, 1: 500})
    result = analyze(numbered, design=design, control=0)
    assert result.sample_ratio.finding == "consistent"
    assert result.row(metric="clicks").p_value == close(stats.ttest_rel(NEW, CURRENT).pvalue)


@pytest.mark.parametrize(("differ", "noted"), [(0, False), (19, True), (20, False)])
def test_a_yes_or_no_on_which_few_users_differ_is_noted_on_its_metric(differ, noted):
    new = np.where(np.arange(N) < differ, 1 - (CURRENT > 0), CURRENT)
    result = analyze(table(new=new), metrics=[incr.conversion("any")])
    found = [note.metric for note in result.notes if note.code == "approximate_t"]
    assert found == (["any"] if noted else [])


def test_few_users_get_one_note_without_a_metric_whatever_the_metrics():
    few = table(CURRENT[:12], NEW[:12]).with_columns(value=pl.col("clicks") * 1.5)
    result = analyze(few, metrics=[incr.mean("clicks"), incr.mean("value")])
    assert [note.metric for note in result.notes if note.code == "approximate_t"] == [None]
    yes = analyze(table(CURRENT[:12], NEW[:12]), metrics=[incr.conversion("any")])
    assert [note.metric for note in yes.notes if note.code == "approximate_t"].count(None) == 1


def test_a_result_is_saved_and_read_back(tmp_path):
    result = analyze(design=FAIR)
    result.save(tmp_path / "saved")
    assert incr.load(tmp_path / "saved") == result
