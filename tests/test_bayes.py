"""A prior on a metric: the posterior against integrals over a grid, which rows get one, refusals."""

import math

import numpy as np
import polars as pl
import pytest
from scipy import integrate, stats

import increment as incr
from increment import bayes
from increment.bayes import Mixture, Normal, StudentT

G = np.random.default_rng(5)
N = 1500
ARM = np.repeat(["a", "b"], N)
SPEND = G.gamma(4.0, 2.5, 2 * N) * np.repeat([1.0, 1.09], N)
TABLE = pl.DataFrame(
    {
        "arm": ARM,
        "spend": SPEND,
        "again": SPEND,
        "loss": SPEND - 12.0,
        "bought": np.arange(2 * N) % N < np.repeat([30, 45], N),
        "rare": np.arange(2 * N) % N < np.repeat([3, 5], N),
        "never": np.zeros(2 * N),
        "age": G.normal(40.0, 9.0, 2 * N),
        "size": G.normal(0.0, 1.0, 2 * N),
        "land": G.choice(["eu", "us"], 2 * N),
        "took": (ARM == "b") & (G.random(2 * N) < 0.8),
    }
)
SHAPES = {
    "normal": lambda unit, on: Normal(0.02 * unit, 0.05 * unit, on=on),
    "student": lambda unit, on: StudentT(3.0, 0.04 * unit, on=on),
    "mixture": lambda unit, on: Mixture(
        [0.7, 0.3], [0.0, 0.1 * unit], [0.01 * unit, 0.08 * unit], on=on
    ),
}


def analyze(*metrics, **given):
    return incr.analyze(TABLE, **{"arm": "arm", "control": "a", "metrics": metrics} | given)


def density(prior, at):
    if isinstance(prior, Normal):
        return stats.norm.pdf(at, prior.mean, prior.sd)
    if isinstance(prior, StudentT):
        return stats.t.pdf(at / prior.scale, prior.df) / prior.scale
    parts = zip(prior.weights, prior.means, prior.sds, strict=True)
    return sum(weight * stats.norm.pdf(at, mean, sd) for weight, mean, sd in parts)


def on_grid(prior, point, se):
    """The effects of a fine grid and the mass of each, from the prior times the likelihood."""
    at = np.linspace(point - 14.0 * se, point + 14.0 * se, 200_001)
    mass = density(prior, at) * stats.norm.pdf(point, at, se)
    return at, mass / mass.sum()


# What a posterior says


@pytest.mark.parametrize(
    ("shape", "on", "better"),
    [
        ("normal", "lift", "higher"),
        ("student", "log_ratio", "lower"),
        ("mixture", "diff", "higher"),
        ("mixture", "lift", "lower"),
        ("normal", "log_ratio", "higher"),
        ("student", "diff", "lower"),
    ],
)
def test_a_posterior_is_the_prior_times_the_likelihood(shape, on, better):
    prior = SHAPES[shape](10.0 if on == "diff" else 1.0, on)
    result = analyze(incr.mean("spend", prior=prior, better=better))
    row, found = result.rows[0], bayes.posterior(result)
    point, se = {
        "lift": (row.lift, (1.0 + row.lift) * row.log_lift_se),
        "log_ratio": (math.log1p(row.lift), row.log_lift_se),
        "diff": (row.diff, row.diff_se),
    }[on]
    at, mass = on_grid(prior, point, se)
    shown = np.expm1(at) if on == "log_ratio" else at
    below = np.cumsum(mass) - mass / 2.0
    ends = list(np.interp([0.5, 0.025, 0.975], below, shown))
    assert (row.posterior, row.posterior_lower, row.posterior_upper) == pytest.approx(
        ends, rel=2e-3
    )
    good = shown > 0.0 if better == "higher" else shown < 0.0
    assert row.chance_better == pytest.approx(mass[good].sum(), rel=1e-3)
    assert row.expected_loss == pytest.approx((mass * np.abs(shown))[~good].sum(), rel=1e-3)
    assert row.chance_higher == pytest.approx(mass[shown > 0.0].sum(), rel=1e-3)
    assert row.posterior_scale == found.scale == ("diff" if on == "diff" else "lift")
    low, high = ends[1], ends[0]
    inside = mass[(shown > low) & (shown < high)].sum()
    assert found.between(low, high) == pytest.approx(inside, rel=1e-3)
    assert found.quantile(0.1) == pytest.approx(np.interp(0.1, below, shown), rel=1e-3)
    assert "posterior_reason" not in row.extra


@pytest.mark.parametrize("df", [1.0, 200.0])
def test_a_student_t_is_exact_far_from_its_centre(df):
    """An estimate ten errors out, where a sum over too few Normals goes wrong."""
    prior, point, se = StudentT(df, 0.01), 0.2, 0.02

    def mass(at):
        return density(prior, at) * stats.norm.pdf(point, at, se)

    points = [0.0, 0.01, 0.05, point]
    whole = integrate.quad(mass, -0.2, 0.6, points=points, limit=500, epsabs=0.0, epsrel=1e-11)[0]
    above = integrate.quad(mass, 0.15, 0.6, points=[point], limit=500, epsabs=0.0, epsrel=1e-11)[0]
    found = bayes.Posterior("lift", "higher", False, prior.updated(point, se))
    assert found.above(0.15) == pytest.approx(above / whole, rel=1e-9)


def test_small_chances_and_losses_keep_their_digits():
    """Beside 1 they would be lost; and a sure gain has a loss of 0, not NaN."""
    normal = bayes.Parts(np.ones(1), np.array([0.2]), np.array([0.02]))
    gain = bayes.Posterior("lift", "higher", False, normal)
    logs = bayes.Posterior("lift", "higher", True, normal)
    assert gain.below(0.0) == pytest.approx(stats.norm.sf(10.0), rel=1e-12, abs=0.0)
    assert gain.between(0.4, 0.5) == pytest.approx(stats.norm.sf(10.0), rel=1e-9, abs=0.0)
    assert gain.quantile(1.0 - 1e-9) == pytest.approx(0.2 + 0.02 * stats.norm.isf(1e-9), rel=1e-6)
    for one, rate in ((gain, lambda at: -at), (logs, lambda at: -math.expm1(at))):
        loss = integrate.quad(
            lambda at, rate=rate: rate(at) * stats.norm.pdf(at, 0.2, 0.02),
            -0.05,
            0.0,
            epsabs=0.0,
            epsrel=1e-10,
        )[0]
        assert one.loss() == pytest.approx(loss, rel=1e-7, abs=0.0)
    sure = bayes.Parts(np.ones(1), np.array([0.2]), np.array([1e-6]))
    assert [bayes.Posterior("lift", "higher", on_log, sure).loss() for on_log in (0, 1)] == [0, 0]


def test_without_a_good_side_nothing_says_better_or_loss():
    """A higher latency would read as a sure win."""
    result = analyze(incr.mean("spend", prior=Normal(0.0, 0.1)))
    row, found = result.rows[0], bayes.posterior(result)
    assert (row.chance_better, row.expected_loss) == (None, None)
    assert row.chance_higher == found.above(0.0) > 0.9
    assert f"chance higher {row.chance_higher:.3f}" in repr(found)
    with pytest.raises(incr.InvalidArgument) as raised:
        found.loss()
    assert (raised.value.code, raised.value.field) == ("missing_option", "better")
    lower = bayes.posterior(analyze(incr.mean("spend", prior=Normal(0.0, 0.1), better="lower")))
    assert f"chance better {lower.below(0.0):.3f}" in repr(lower)


def test_no_lift_is_below_minus_one():
    found = bayes.posterior(analyze(incr.mean("spend", prior=Normal(0.0, 0.1, on="log_ratio"))))
    assert (found.above(-1.0), found.below(-2.0)) == (1.0, 0.0)


def test_two_humps_apart_have_ends_and_a_chance_and_no_median():
    row = analyze(incr.mean("spend", prior=Mixture([0.5, 0.5], [-0.3, 0.45], [1e-4, 1e-4]))).rows[0]
    middle = row.lift  # the humps weigh the same where the estimate lies in their middle
    far = Mixture([0.5, 0.5], [middle - 0.1, middle + 0.1], [1e-4, 1e-4])
    result = analyze(incr.mean("spend", prior=far))
    row = result.rows[0]
    assert (row.posterior, row.posterior_reason) == (None, "two_humps")
    ends = row.posterior_lower, row.posterior_upper
    assert ends == pytest.approx((middle - 0.1, middle + 0.1), abs=1e-3)
    assert row.chance_higher == pytest.approx(0.5)
    assert "none" in repr(bayes.posterior(result))
    near = bayes.Parts(np.array([0.5, 0.5]), np.array([0.0, 8.0]), np.ones(2))
    assert bayes.Posterior("diff", "higher", False, near).quantile(0.5) == pytest.approx(4.0)


# What it follows from


def test_the_interval_leaves_out_what_the_rows_own_does():
    """One-sided rows spend their level twice, a selected one the family's level once."""
    prior = Normal(0.0, 0.1)
    metrics = [
        incr.mean("spend", role="secondary", prior=prior),
        incr.mean("again", role="secondary", prior=prior),
        incr.mean("size", role="secondary"),
        incr.conversion("bought", role="secondary"),
    ]
    levels = set()
    for given in ({}, {"alternative": "greater"}, {"fdr": 0.04}):
        result = analyze(*metrics, **given)
        for name in ("spend", "again"):
            row, found = result.row(metric=name), bayes.posterior(result, metric=name)
            assert row.selected
            levels.add(round(row.confidence, 6))
            tails = found.below(row.posterior_lower), found.above(row.posterior_upper)
            assert tails == pytest.approx([(1.0 - row.confidence) / 2.0] * 2, rel=1e-9)
    prior_on_diff = Normal(0.0, 1.0, on="diff")
    options = {"role": "secondary", "better": "higher", "margin_diff": 5.0}
    result = analyze(incr.mean("spend", prior=prior_on_diff, **options))
    row, found = result.rows[0], bayes.posterior(result)
    assert row.selected and row.scale == "diff"
    assert found.below(row.posterior_lower) == pytest.approx((1.0 - row.confidence) / 2.0, rel=1e-9)
    # A margin of the lift where control has no conversion: tested on the lift, with a prior beside it.
    table = pl.DataFrame({"arm": ["a"] * 90 + ["b"] * 90, "new": [False] * 90 + [True, False] * 45})
    options = {"role": "secondary", "better": "higher", "margin_lift": 0.2}
    new = incr.conversion("new", prior=prior_on_diff, **options)
    result = incr.analyze(table, arm="arm", control="a", metrics=[new])
    row, found = result.rows[0], bayes.posterior(result)
    assert (row.selected, row.scale) == (True, "lift")
    assert found.below(row.posterior_lower) == pytest.approx((1.0 - row.confidence) / 2.0, rel=1e-9)
    alone = analyze(incr.mean("spend", prior=prior), alternative="greater").rows[0]
    assert alone.confidence == pytest.approx(0.9) and len(levels) > 1
    assert alone.posterior_lower == pytest.approx(
        bayes.posterior(analyze(incr.mean("spend", prior=prior))).quantile(0.05)
    )


def test_a_prior_moves_no_other_column():
    for metric in (incr.mean, incr.conversion):
        column = "spend" if metric is incr.mean else "bought"
        plain = analyze(metric(column)).to_frame("full")
        given = analyze(metric(column, prior=Normal(0.5, 0.01))).to_frame("full")
        assert given.select(plain.columns).equals(plain)


def test_a_conversion_tested_exactly_is_updated_from_its_counts():
    prior = Normal(0.0, 0.1, on="log_ratio")
    row = analyze(incr.conversion("bought", prior=prior)).rows[0]
    assert (row.method, row.log_lift_se) == ("exact", None)
    log = math.log(45 / 30)
    variance = sum((1.0 - x / N) / (x / N) / (N - 1) for x in (30, 45))
    centre = log * 0.01 / (0.01 + variance)
    assert row.posterior == pytest.approx(math.expm1(centre), rel=1e-9)


@pytest.mark.parametrize("on", ["lift", "diff"])
def test_an_adjusted_comparison_is_updated_by_its_own_error(on):
    """A prior that knows nothing gives the row's estimate, and nearly its interval."""
    design = incr.Observational(adjust=["age"])
    result = analyze(incr.mean("spend", prior=Normal(0.0, 1e4, on=on)), design=design)
    row = result.rows[0]
    assert row.method == "iptw" and row.posterior_scale == on
    assert row.posterior == pytest.approx(getattr(row, on), rel=1e-6)
    width = row.posterior_upper - row.posterior_lower
    ends = getattr(row, f"{on}_lower"), getattr(row, f"{on}_upper")
    assert width == pytest.approx(ends[1] - ends[0], rel=0.01)


def test_the_error_behind_an_adjusted_posterior_is_saved_and_not_shown(tmp_path):
    design = incr.Observational(adjust=["age"])
    result = analyze(incr.mean("spend", prior=Normal(0.0, 0.1)), design=design)
    result.save(tmp_path / "result")
    loaded = incr.load(tmp_path / "result")
    assert bayes.posterior(loaded).above(0.05) == bayes.posterior(result).above(0.05)
    for one in (result, loaded):
        assert "posterior" in one.to_frame("full").columns
        assert "posterior=" in repr(one.rows[0])
        assert not [name for name in one.to_frame("full").columns if "delta_se" in name]
        assert "delta_se" not in repr(one) + one._repr_html_() + repr(one.rows[0])


def test_an_adjusted_comparison_has_no_log_ratio():
    prior, design = Normal(0.0, 0.1, on="log_ratio"), incr.Observational(adjust=["age"])
    row = analyze(incr.mean("spend", prior=prior), design=design).rows[0]
    assert (row.posterior, row.posterior_reason) == (None, "needs_on_lift")


def test_an_effect_on_takers_has_its_own_posterior():
    design = incr.Encouragement(uptake="took", exclusion="nothing else moves")
    prior = Normal(0.0, 5.0, on="diff")
    result = analyze(incr.mean("spend", prior=prior), design=design)
    late, itt = (result.row(estimand=name, metric="spend") for name in ("late", "itt"))
    assert itt.diff * 1.1 < late.posterior < late.diff
    assert "posterior" not in result.row(estimand="uptake").extra


@pytest.mark.parametrize(("better", "side"), [("higher", 1.0), ("lower", -1.0)])
def test_a_margin_has_a_chance_of_its_own(better, side):
    prior, bad = Normal(0.0, 0.1), Normal(0.0, 2.0, on="diff")
    spend = {"better": better, "name": "own"}
    guard = {"role": "guardrail", "better": better, "margin_lift": 0.05}
    result = analyze(
        incr.mean("spend", prior=prior, margin_lift=0.05, **spend),
        incr.mean("again", prior=bad, margin_diff=0.4, better=better),
        incr.mean("spend", name="other", prior=prior, margin_diff=0.4, better=better),
        incr.quantile("spend", 0.5, name="median", prior=prior, **guard),
    )
    plain = analyze(incr.quantile("spend", 0.5, name="median", **guard)).rows[0]
    assert result.row(metric="median").finding == plain.finding  # a prior adds, and decides nothing
    for name, null in (("own", 0.05), ("again", 0.4), ("median", 0.05)):
        found = bayes.posterior(result, metric=name)
        chance = found.above(-null) if side > 0 else found.below(null)
        assert result.row(metric=name).chance_no_worse == chance > 0.0
    other = result.row(metric="other")
    assert (other.chance_no_worse, other.posterior_reason) == (None, "margin_needs_on_diff")
    assert other.posterior is not None


# Rows without one

NONE = [
    ("a mean below zero", incr.mean("loss", prior=Normal(0, 1)), "needs_on_diff"),
    ("no spread", incr.mean("never", prior=Normal(0, 1)), "zero_variance"),
    ("nothing converted", incr.conversion("never", prior=Normal(0, 1)), "zero_variance"),
    ("few converted", incr.conversion("rare", prior=Normal(0, 1)), "needs_on_diff"),
    ("a median", incr.quantile("spend", 0.5, prior=Normal(0, 1, on="diff")), "needs_on_lift"),
    (
        "several covariates",
        incr.mean("spend", covariate=["age", "size"], prior=Normal(0, 1)),
        "needs_one_covariate",
    ),
]


@pytest.mark.parametrize(
    ("metric", "reason"), [case[1:] for case in NONE], ids=[c[0] for c in NONE]
)
def test_a_row_without_the_priors_scale_says_what_to_do(metric, reason):
    """It has its own numbers all the same, and so have the other metrics."""
    result = analyze(metric, incr.mean("again", prior=Normal(0, 1)))
    row, other = result.rows
    assert (row.posterior, row.chance_higher, row.posterior_reason) == (None, None, reason)
    assert other.posterior is not None and "posterior_reason" not in other.extra
    with pytest.raises(incr.Unsupported) as raised:
        bayes.posterior(result, metric=row.metric)
    assert raised.value.route and raised.value.details["posterior_reason"] == reason
    assert incr.explain(reason)


def test_a_lift_that_no_float_holds_is_the_rows_reason():
    wild = incr.mean("spend", prior=Normal(1000.0, 0.01, on="log_ratio"))
    row, other = analyze(wild, incr.mean("again", prior=Normal(0, 1))).rows
    assert (row.posterior, row.posterior_reason) == (None, "not_representable")
    assert row.effect == other.effect and other.posterior is not None


def test_a_conversion_of_one_unit_has_no_posterior():
    table = pl.DataFrame({"arm": ["a", *["b"] * 9], "bought": [1, 1, 1, 0, 1, 1, 1, 1, 1, 0]})
    metrics = [incr.conversion("bought", prior=Normal(0.0, 1.0))]
    row = incr.analyze(table, arm="arm", control="a", metrics=metrics).rows[0]
    assert row.effect is not None
    assert (row.posterior, row.posterior_reason) == (None, "zero_variance")


@pytest.mark.parametrize(("fewest", "noted"), [(bayes.FEW - 1, True), (bayes.FEW, False)])
def test_a_posterior_from_few_units_is_noted_once_per_metric(fewest, noted, tmp_path):
    small = pl.concat(
        [TABLE.filter(pl.col("arm") == "a"), TABLE.filter(pl.col("arm") == "b")[:fewest]]
    )
    median = incr.quantile("spend", 0.5, name="median", prior=Normal(0.0, 0.1))
    metrics = [incr.mean("spend", prior=Normal(0.0, 0.1)), incr.mean("again"), median]
    result = incr.analyze(small, arm="arm", control="a", metrics=metrics)
    found = [
        (n.metric, n.details["units"]) for n in result.notes if n.code == "few_units_posterior"
    ]
    assert result.row(metric="median").posterior is not None
    assert found == ([("spend", fewest)] if noted else [])
    result.save(tmp_path / "result")
    assert incr.load(tmp_path / "result").notes == result.notes


# By segment, saved, refused


def test_segments_are_updated_each_alone():
    prior = StudentT(4, 0.05)
    result = analyze(
        incr.mean("spend", prior=prior, better="higher"), by="land", segment_correction="none"
    )
    for land in ("eu", "us"):
        part = TABLE.filter(pl.col("land") == land)
        metrics = [incr.mean("spend", prior=prior, better="higher")]
        alone = incr.analyze(part, arm="arm", control="a", metrics=metrics).rows[0]
        row = result.row(segment=land)
        for name in ("posterior", "posterior_lower", "chance_better", "expected_loss"):
            assert getattr(row, name) == pytest.approx(getattr(alone, name), rel=1e-9)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_saved_result_answers_the_same(shape, tmp_path):
    prior = SHAPES[shape](1.0, "log_ratio")
    result = analyze(incr.mean("spend", prior=prior))
    result.save(tmp_path / "result")
    loaded = incr.load(tmp_path / "result")
    assert loaded.spec == result.spec and loaded.spec.metrics[0].prior == prior
    assert loaded.rows == result.rows
    assert bayes.posterior(loaded).above(0.05) == bayes.posterior(result).above(0.05)


REFUSED = [
    ("out_of_range", "sd", lambda: Normal(0.0, 0.0)),
    ("out_of_range", "mean", lambda: Normal(math.nan, 1.0)),
    ("invalid_option", "sd", lambda: Normal(0.0, "wide")),
    ("invalid_option", "on", lambda: Normal(0.0, 1.0, on="log")),
    ("out_of_range", "df", lambda: StudentT(0.0, 1.0)),
    ("out_of_range", "df", lambda: StudentT(201.0, 1.0)),
    ("out_of_range", "scale", lambda: StudentT(4.0, math.inf)),
    ("invalid_option", "weights", lambda: Mixture([], [], [])),
    ("invalid_option", "means", lambda: Mixture([0.5, 0.5], [0.0], [1.0, 1.0])),
    ("invalid_option", "sds", lambda: Mixture([1.0], [0.0], 1.0)),
    ("out_of_range", "weights", lambda: Mixture([1.5, -0.5], [0.0, 0.0], [1.0, 1.0])),
    ("out_of_range", "weights", lambda: Mixture([0.5, 0.4], [0.0, 0.0], [1.0, 1.0])),
    (
        "unsupported",
        "prior",
        lambda: analyze(
            incr.mean("spend", prior=Normal(0, 1)), design=incr.Randomized(cluster="age")
        ),
    ),
    (
        "unsupported",
        "method",
        lambda: analyze(incr.conversion("bought", method="exact", prior=Normal(0, 1))),
    ),
    ("missing_option", "prior", lambda: bayes.posterior(analyze(incr.mean("spend")))),
]


@pytest.mark.parametrize(("code", "field", "call"), REFUSED)
def test_refusals_name_a_way_that_works(code, field, call):
    with pytest.raises(incr.IncrementError) as raised:
        call()
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route
