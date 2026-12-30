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


def test_a_yes_or_no_on_which_few_users_differ_is_noted():
    few = analyze(metrics=[incr.conversion("any")])  # 9 of the 80 users differ
    assert "approximate_t" in codes(few)
    many = table(new=np.where(np.arange(N) < 30, 1 - (CURRENT > 0), NEW))  # 30 or more differ
    assert "approximate_t" not in codes(analyze(many, metrics=[incr.conversion("any")]))


@pytest.mark.parametrize("side", ["greater", "less"])
def test_one_side_of_a_count_is_tested_when_asked(side):
    row = analyze(alternative=side).row(metric="clicks")
    assert row.p_value == close(stats.ttest_rel(NEW, CURRENT, alternative=side).pvalue)


def test_a_control_that_earned_nothing_has_no_lift_and_is_tested_on_the_difference():
    new = np.array([0, 1, 2, 0, 1, 3, 1, 0])
    row = analyze(table(current=np.zeros(8, dtype=int), new=new)).row(metric="clicks")
    assert (row.lift, row.reason) == (None, "nonpositive_mean")
    assert (row.diff, row.p_value) == close((new.mean(), stats.ttest_1samp(new, 0).pvalue))


def test_one_user_is_too_few():
    assert analyze(table(CURRENT[:1], NEW[:1])).row(metric="clicks").reason == "too_few_units"


def test_users_who_all_differ_by_the_same_amount_leave_nothing_to_test():
    current = np.array([1, 0, 2, 1, 3])
    row = analyze(table(current, current + 1)).row(metric="clicks")
    assert (row.diff, row.lift) == close((1.0, 1 / 1.4))
    assert (row.p_value, row.reason, row.finding) == (None, "zero_relative_variance", "unavailable")
    assert (row.lift_lower, row.lift_upper, row.diff_lower, row.diff_upper) == (None,) * 4


@pytest.mark.parametrize(("times", "finding"), [(0, "worse"), (2, "better")])
def test_a_lift_without_an_error_leaves_the_difference_to_be_tested(times, finding):
    current = (np.arange(N) < N // 2).astype(int)
    new = times * current  # the same multiple of control's for every user
    row = analyze(table(current, new), metrics=[incr.mean("clicks", better="higher")]).rows[0]
    found = stats.ttest_rel(new, current)
    assert (row.scale, row.effect, row.lift) == ("diff", close((new - current).mean()), times - 1.0)
    assert row.p_value == close(found.pvalue)
    assert (row.diff_lower, row.diff_upper) == close(tuple(found.confidence_interval(0.95)))
    assert (row.lift_lower, row.lift_upper) == (None, None)
    assert (row.finding, row.reason) == (finding, "zero_relative_variance")


FAIR = incr.Interleaved(first_picks={"current": 500, "new": 500})
PRIMARY = incr.mean("clicks", role="primary", better="higher")


def test_a_user_without_a_row_for_one_ranker_earned_nothing_from_it():
    lost = (pl.col("ranker") == "new") & (pl.col("user") == "u0")
    row = analyze(table().filter(~lost)).row(metric="clicks")
    new = np.where(np.arange(N) == 0, 0, NEW)
    assert (row.n_treatment, row.treatment) == (N, close(new.mean()))
    assert row.p_value == close(stats.ttest_rel(new, CURRENT).pvalue)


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


def test_a_column_the_table_lacks_is_refused_by_name():
    with pytest.raises(incr.IncrementError) as raised:
        analyze(metrics=[incr.mean("click")])
    assert raised.value.code == "unknown_column" and raised.value.route


@pytest.mark.parametrize("given", [{"unit": "usr"}, {"arm": "rankers"}])
def test_a_key_column_the_table_lacks_is_refused_by_name(given):
    with pytest.raises(incr.IncrementError) as raised:
        analyze(**given)
    assert raised.value.code == "unknown_column" and raised.value.route


def test_a_gap_is_refused_with_a_route_that_names_no_skip():
    with pytest.raises(incr.IncrementError) as raised:
        analyze(gap(table()), metrics=[incr.mean("clicks")])
    assert raised.value.code == "missing_values"
    assert "missing='zero'" in raised.value.route and "skip" not in raised.value.route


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
        (gap, "missing_values"),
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
        (
            lambda t: t.with_columns(
                user=pl.when(pl.col("user") == "u3").then(None).otherwise("user")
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


def test_a_gap_counts_as_nothing_when_the_metric_says_so():
    row = analyze(gap(table()), metrics=[incr.mean("clicks", missing="zero")]).row(metric="clicks")
    new, current = (np.where(np.arange(N) == 2, 0, one) for one in (NEW, CURRENT))
    assert row.p_value == close(stats.ttest_rel(new, current).pvalue)


def test_an_amount_gets_no_numbers_and_costs_the_other_rows_nothing():
    money = table().with_columns(value=pl.col("clicks") * 1.5)
    result = analyze(money, metrics=[incr.mean("clicks"), incr.mean("value")])
    row = result.row(metric="value")
    assert (row.reason, row.lift, row.p_value) == ("not_a_count", None, None)
    assert result.row(metric="clicks").p_value == close(stats.ttest_rel(NEW, CURRENT).pvalue)


def test_a_cap_limits_each_users_value_for_each_ranker():
    result = analyze(metrics=[incr.mean("clicks", cap=3.0)])
    new, current = np.minimum(NEW, 3), np.minimum(CURRENT, 3)
    row = result.row(metric="clicks")
    assert row.diff == close((new - current).mean())
    assert row.p_value == close(stats.ttest_rel(new, current).pvalue)
    assert "values_limited" in codes(result)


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


def test_a_long_term_route_names_no_input_of_its_index():
    rng = np.random.default_rng(9)
    units = pl.DataFrame({"clicks": rng.poisson(2.0, 200), "early": rng.poisson(2.0, 200)})
    index = incr.surrogate.fit(units, outcome="clicks", short_term=["early"])
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[incr.long_term(index)], design=incr.Interleaved())
    assert raised.value.field == "metrics"
    assert "'clicks'" not in raised.value.route and "'early'" not in raised.value.route


def test_a_yes_or_no_that_skips_a_missing_value_is_refused_too():
    with pytest.raises(incr.Unsupported) as raised:
        incr.Spec(metrics=[incr.conversion("any", missing="skip")], design=incr.Interleaved())
    assert raised.value.field == "missing" and raised.value.route


def test_sizing_is_refused_and_does_not_crash():
    spec = incr.Spec(metrics=[incr.mean("clicks")], design=incr.Interleaved())
    with pytest.raises(incr.Unsupported) as raised:
        incr.sample_size(incr.Baseline.mean(2.0, 1.5), spec, lift=0.05)
    assert raised.value.route


def test_a_gap_with_an_exposure_column_is_refused_with_a_route_that_names_no_skip():
    data = gap(table()).with_columns(exposed_day=pl.lit(1))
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


def test_users_who_all_differ_alike_are_not_noted_as_few_to_test():
    alike = table(current=np.zeros(12, dtype=int), new=np.ones(12, dtype=int))
    result = analyze(alike, metrics=[incr.conversion("any")])
    assert "any" not in [note.metric for note in result.notes if note.code == "approximate_t"]


def test_one_user_gets_no_approximate_t_note():
    result = analyze(table(CURRENT[:1], NEW[:1]), metrics=[incr.conversion("any")])
    assert "approximate_t" not in codes(result)


def test_rankers_named_by_numbers_are_read_as_any_label():
    numbered = table().with_columns(ranker=(pl.col("ranker") == "new").cast(pl.Int64))
    design = incr.Interleaved(first_picks={0: 500, 1: 500})
    result = analyze(numbered, design=design, control=0)
    assert result.sample_ratio.finding == "consistent"
    assert result.row(metric="clicks").p_value == close(stats.ttest_rel(NEW, CURRENT).pvalue)


def test_few_users_are_noted():
    assert "approximate_t" in codes(analyze(table(CURRENT[:12], NEW[:12])))
    assert "approximate_t" not in codes(analyze())


@pytest.mark.parametrize(("differ", "noted"), [(19, True), (20, False)])
def test_a_yes_or_no_on_which_few_users_differ_is_noted_on_its_metric(differ, noted):
    new = np.where(np.arange(N) < differ, 1 - (CURRENT > 0), CURRENT)
    result = analyze(table(new=new), metrics=[incr.conversion("any")])
    found = [note.metric for note in result.notes if note.code == "approximate_t"]
    assert found == (["any"] if noted else [])


def test_a_yes_or_no_on_which_nobody_differs_is_not_noted():
    result = analyze(table(new=CURRENT), metrics=[incr.conversion("any")])
    assert "approximate_t" not in codes(result)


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
