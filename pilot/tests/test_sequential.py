"""Looks: the tests that hold at any of them against outside truths, the plan's levels and families,
what one look owes the next, and every refusal with a route that works.
"""

import math
from itertools import product

import incr
import numpy as np
import polars as pl
import pytest
from incr.cells import Test
from incr.moments import centred
from incr.sequential.boundary import LEAST, Boundary, contrast
from incr.sequential.counts import Counts

Test.__test__ = False  # not one of pytest's
RNG = np.random.default_rng(5)
N = 600
TREATED = RNG.permutation(N) % 2 == 1
PRE = RNG.normal(0.0, 1.0, N)
TABLE = pl.DataFrame(
    {
        "id": RNG.permutation(N),
        "arm": np.where(TREATED, "b", "a"),
        "day": RNG.integers(0, 20, N),
        "bought": RNG.random(N) < np.where(TREATED, 0.35, 0.15),
        "spend": 10.0 + 2.0 * PRE + RNG.normal(0.0, 1.0, N) + 1.0 * TREATED,
        "visits": RNG.poisson(3, N) + 1.0,
        "pre": PRE,
        "land": np.array(["us", "eu"])[RNG.integers(0, 2, N)],
        "click": (RNG.random(N) < np.where(TREATED, 0.6, 0.2)).astype(int),
    }
)
HALVES = {"allocation": {"a": 0.5, "b": 0.5}, "scheme": "independent"}
BASE = {"arm": "arm", "control": "a", "unit": "id", "exposed": "day"}
BASE |= {"design": incr.Randomized(**HALVES)}
EXACT = incr.Sequential(method="exact")
ROUGH = incr.Sequential(method="asymptotic", expected_units=N)
BOUGHT = incr.conversion("bought", role="primary", better="higher")
SPEND = incr.mean("spend", role="primary", better="higher")


def look(data=TABLE, metrics=(BOUGHT,), sequential=EXACT, **given):
    return incr.analyze(data, metrics=list(metrics), sequential=sequential, **BASE | given)


def until(day, data=TABLE):
    return data.filter(pl.col("day") <= day)


# The asymptotic method


def statistic(kind, columns, covariate):
    """Each arm's value from its columns' means, written out: both arms' means in one vector."""

    def values(means, slopes, share):
        (y0, *_), (y1, *_) = means
        x0, x1 = (m[-1] if covariate else 0.0 for m in means)
        centre = share * x1 + (1 - share) * x0
        found = []
        for m, x in zip(means, (x0, x1), strict=True):
            top = m[0] - slopes[0] * (x - centre)
            found.append(top / (m[1] - slopes[1] * (x - centre)) if kind == "ratio" else top)
        return found

    return values


@pytest.mark.parametrize("covariate", [None, "x"])
@pytest.mark.parametrize("kind", ["mean", "ratio"])
def test_the_set_is_every_lift_within_the_boundary(kind, covariate):
    """Against the delta method with numerical derivatives, and the published boundary."""
    size, rng = (70, 130), np.random.default_rng(3)
    arms = []
    for n, move in zip(size, (1.0, 1.3), strict=True):
        x, w = rng.normal(size=n), rng.uniform(1.0, 3.0, n)
        y = move * (w if kind == "ratio" else 4.0) + x + rng.normal(0, 0.5, n)
        arms.append(
            {"y": y} | ({"w": w} if kind == "ratio" else {}) | ({"x": x} if covariate else {})
        )
    rows = [np.array(list(arm.values())) for arm in arms]
    covs = [np.cov(r, bias=True).reshape(len(r), len(r)) for r in rows]
    parts = [c / (n - 1) for c, n in zip(covs, size, strict=True)]
    slopes = [
        sum(p[j, -1] for p in parts) / sum(p[-1, -1] for p in parts) for j in range(len(rows[0]))
    ]
    values = statistic(kind, rows, covariate)
    means = np.array([r.mean(axis=1) for r in rows])
    share = size[1] / sum(size)

    def gap(m, lift):
        control, treatment = values(m.reshape(2, -1), slopes, share)
        return treatment - (1 + lift) * control

    def square(lift):
        """How many squared errors the gap lies from 0 at a lift."""
        flat, step, slope = means.ravel(), 1e-5, []
        for j in range(flat.size):
            moved = np.eye(flat.size)[j] * step
            slope.append((gap(flat + moved, lift) - gap(flat - moved, lift)) / (2 * step))
        by_arm = np.array(slope).reshape(2, -1)
        variance = sum(s @ c @ s / n for s, c, n in zip(by_arm, covs, size, strict=True))
        return gap(flat, lift) ** 2 / variance

    alpha, expected, units = 0.05, 400, sum(size)
    boundary = Boundary.tuned(alpha, expected, units)
    x = boundary.information
    bound = (1 + 1 / x) * (math.log(1 + x) - 2 * math.log(alpha))
    made = contrast(kind, tuple(map(centred, arms)), covariate, boundary, alpha)
    ((lower, upper),) = made.cut(Test(alpha)).pieces
    assert lower < float(made.lift) < upper
    for end in (lower, upper):
        assert square(end) == pytest.approx(bound, rel=1e-6)
    control, treatment = values(means, slopes, share)
    assert float(made.lift) == pytest.approx(treatment / control - 1, rel=1e-12)
    evidence = (square(0.1) * x / (1 + x) - math.log(1 + x)) / 2
    assert made.log_e(Test(alpha, null=0.1)) == pytest.approx(evidence, rel=1e-6)
    for test in (Test(alpha, "greater"), Test(alpha, "less")):  # one tail of twice the level
        ends = made.cut(Test(2 * alpha)).pieces[0]
        kept = (ends[0], None) if test.side == "greater" else (None, ends[1])
        assert made.cut(test).pieces == (kept,)


FAIR = Boundary.tuned(0.05, 60, 60)


def pair(control, treatment, names=("y",)):
    return tuple(
        centred(dict(zip(names, np.atleast_2d(arm), strict=True))) for arm in (control, treatment)
    )


def test_a_ratio_waits_for_the_less_certain_of_its_denominators():
    """At 40 units an arm, the squared mean over variance of one is 4 times 40, of the other 400."""
    y, steady = np.arange(40.0), np.tile([0.9, 1.1], 20) * 5
    shaky = np.tile([0.5, 1.5], 20) * 5
    boundary = Boundary.tuned(0.05, 80, 80)
    assert 4 * 40 > boundary.square(0.05) > 4 * 40 * boundary.square(0.05) / 4000
    for arms in ((steady, shaky), (shaky, steady)):
        made = contrast("ratio", pair(*((y, w) for w in arms), ("y", "w")), None, boundary, 0.05)
        assert float(made.steady) == pytest.approx(4 * 40)
    # Values that follow their denominator tell two ratios apart far better than it is known.
    sharp = pair((shaky + y / 1e3, shaky), (shaky * 2 + y / 1e3, shaky), ("y", "w"))
    made = contrast("ratio", sharp, None, boundary, 0.05)
    assert made.log_e(Test(0.05)) == boundary.log_e(made.steady)


def test_evidence_counts_only_on_the_side_tested():
    lower, higher = np.arange(30.0), np.arange(30.0) + 20
    made = contrast("mean", pair(lower, higher), None, FAIR, 0.05)
    assert made.log_e(Test(0.05, "greater")) == made.log_e(Test(0.05)) > 0
    assert made.log_e(Test(0.05, "less")) == -math.inf


def test_a_one_sided_member_of_a_family_spends_its_level_once():
    """Its set must hold the null exactly when its evidence does not reach the level."""
    made = contrast("mean", pair(np.arange(30.0) + 50, np.arange(30.0) + 58), None, FAIR, 0.05)
    for use in ("member", "selected"):
        cut = made.cut(Test(0.04, "greater", use=use))
        assert cut.pieces[0][0] == made.cut(Test(0.04)).pieces[0][0]
    at = math.exp(-made.log_e(Test(0.05, "greater")))
    assert made.cut(Test(1.01 * at, "greater", use="member")).rejected
    assert not made.cut(Test(0.99 * at, "greater", use="member")).rejected
    assert not made.cut(Test(1.01 * at, "less", use="member")).rejected


def test_where_control_may_be_negative_only_some_margins_say_which_way_it_moved():
    made = contrast("mean", pair(np.arange(30.0) - 14, np.arange(30.0) + 30), None, FAIR, 0.05)
    ways = [made.cut(Test(0.05, null=null)) for null in (-0.2, 0.0, 0.2)]
    assert all(way.rejected for way in ways)
    assert [way.direction for way in ways] == ["higher", "higher", None]


def test_with_nothing_in_control_only_the_side_of_the_gap_is_known():
    """Control's mean is 0, so any lift leaves the gap as it is: above 0, all are ruled out or none."""
    flat, above = np.tile([-1.0, 1.0], 20), np.tile([-1.0, 1.2], 20)
    boundary = Boundary.tuned(0.05, 80, 80)
    made = contrast("mean", pair(flat, above), None, boundary, 0.05)
    assert made.lift is None
    assert made.cut(Test(0.05, "less")).pieces == made.cut(Test(0.1)).pieces
    below = contrast("mean", pair(flat, flat - 5), None, boundary, 0.05)
    assert below.cut(Test(0.05, "greater")).pieces == ((None, None),)


def test_the_boundary_is_narrowest_at_the_units_expected():
    def width(units, expected):
        return float(Boundary.tuned(0.05, expected, units).square(0.05))

    assert width(1000, 1000) < min(width(1000, 700), width(1000, 1400))


@pytest.mark.parametrize("skewed", [False, True])
def test_a_true_null_is_seldom_rejected_at_any_look(skewed):
    """400 looks after 5 units each, from the first at which a verdict is given."""
    rng, paths, looks = np.random.default_rng(8), 1500, np.arange(5, 2001, 5)
    values = rng.lognormal(0, 1, (paths, 2000)) if skewed else rng.normal(1, 1, (paths, 2000))
    treated = rng.random((paths, 2000)) < 0.5
    arms = []
    for arm in (treated, ~treated):
        n, one, two = (
            np.cumsum(arm * values**k, axis=1)[:, looks - 1].astype(float) for k in range(3)
        )
        mean = one / np.maximum(n, 1)
        arms.append((n, mean, (two / np.maximum(n, 1) - mean**2) / np.maximum(n, 1)))
    (n1, m1, v1), (n0, m0, v0) = arms
    with np.errstate(divide="ignore", invalid="ignore"):
        square = (m1 - m0) ** 2 / (v1 + v0)
    bound = [float(Boundary.tuned(0.05, 200, int(units)).square(0.05)) for units in looks]
    wrong = ((square > bound) & (np.minimum(n0, n1) >= LEAST)).any(axis=1).mean()
    assert wrong <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / paths)


def test_an_arm_needs_twenty_units_and_no_look_is_lost_before():
    few = TABLE.sort("day", "id").with_columns(day=pl.int_range(N))
    first, second = look(until(24, few), [SPEND], ROUGH), until(99, few)
    row = first.row()
    assert min(row.n_control, row.n_treatment) < 20 and row.reason == "too_few_units"
    count = np.minimum.accumulate(
        np.cumsum([few["arm"] == a for a in "ab"], axis=1).min(axis=0)[::-1]
    )
    enough = N - int((count >= 20).sum())
    assert look(until(enough - 1, few), [SPEND], ROUGH).row().reason == "too_few_units"
    assert look(until(enough, few), [SPEND], ROUGH).row().reason != "too_few_units"
    assert row.finding == "unavailable" and row.lift is not None and row.lift_lower is None
    assert incr.analyze(second, previous=first).rows == look(second, [SPEND], ROUGH).rows


STARTS = {
    "control alone": pl.col("arm") == "a",
    "the treated alone": pl.col("arm") == "b",
    "nobody": pl.lit(False),
}


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
@pytest.mark.parametrize(("metric", "plan"), [(BOUGHT, EXACT), (SPEND, ROUGH)])
@pytest.mark.parametrize("start", STARTS)
def test_a_first_day_without_an_arm_is_a_look_like_any_other(
    tmp_path, start, metric, plan, backend
):
    came = STARTS[start]
    early = TABLE.with_columns(day=pl.when(came).then(0).otherwise(pl.col("day") + 1))
    day = early.filter(pl.col("day") == 0 if start != "nobody" else pl.lit(False))
    data = {"polars": day, "pandas": day.to_pandas(), "pyarrow": day.to_arrow()}[backend]
    first = look(data, [metric], plan)
    row = first.row()
    assert (row.arm, row.reason, row.finding) == ("b", "too_few_units", "unavailable")
    assert (row.n_control, row.n_treatment) == tuple((day["arm"] == arm).sum() for arm in "ab")
    assert first.decision.verdict == "not_evaluated"
    first.save(tmp_path / "look")
    again = incr.analyze(early, previous=incr.load(tmp_path / "look"))
    assert again.rows == look(early, [metric], plan).rows
    assert again.row().lift is not None and again.look == look(early, [metric], plan).look


def test_a_first_day_does_not_excuse_an_arm_nobody_declared():
    for label in ("c", "A"):
        with pytest.raises(incr.InvalidData) as refused:
            look(until(0).with_columns(arm=pl.lit(label)))
        assert refused.value.code == "undeclared_arm"


# The exact method


def test_the_prior_gives_every_outcome_a_chance_and_all_of_them_one():
    for expected in (None, 0.1):
        total = sum(
            math.comb(4, x)
            * math.comb(5, y)
            * math.exp(Counts((x, 4), (y, 5), expected).log_predicted)
            for x, y in product(range(5), range(6))
        )
        assert total == pytest.approx(1.0, rel=1e-12)
    one = Counts((1, 1), (0, 1), 0.2)  # the rate expected is the chance of a first success
    assert one.log_predicted == pytest.approx(math.log(0.2 * 0.8))


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
def test_the_evidence_is_the_prior_against_the_best_of_the_null(side):
    rates = np.linspace(0.001, 0.999, 700)
    for counts, null in product(
        [((3, 40), (9, 35)), ((0, 9), (4, 9)), ((9, 9), (7, 9))], (0.0, -0.2)
    ):
        (x, n), (y, m) = counts
        pair = Counts(*counts, None)
        control, treatment = np.meshgrid(rates, rates, indexing="ij")
        if side == "two-sided":
            control, treatment = rates, rates * (1 + null)
        inside = treatment < 1
        inside &= treatment <= (1 + null) * control if side == "greater" else inside
        inside &= treatment >= (1 + null) * control if side == "less" else inside
        with np.errstate(divide="ignore", invalid="ignore"):
            chance = x * np.log(control) + (n - x) * np.log(1 - control)
            chance += y * np.log(treatment) + (m - y) * np.log(1 - treatment)
        best = np.nanmax(np.where(inside, chance, np.nan))
        assert pair.log_e(Test(0.05, side, null)) == pytest.approx(
            pair.log_predicted - best, abs=0.01
        )


@pytest.mark.parametrize("rate", [0.5, 0.05])
def test_every_path_of_looks_counted_out_rarely_rejects_a_true_null(rate):
    """Every order of outcomes over eight pairs, a look after each: Ville's bound, exactly."""
    alpha, test = 0.2, Test(0.2)
    alive, wrong = {(0, 0): 1.0}, 0.0
    for n in range(1, 9):
        reached = {}
        for (x, y), chance in alive.items():
            for a, b in product((0, 1), repeat=2):
                step = (rate if a else 1 - rate) * (rate if b else 1 - rate)
                reached[x + a, y + b] = reached.get((x + a, y + b), 0.0) + chance * step
        alive = {}
        for (x, y), chance in reached.items():
            if Counts((x, n), (y, n), None).cut(test).rejected:
                wrong += chance
            else:
                alive[x, y] = chance
    assert 0.0 < wrong <= alpha or rate == 0.05 and wrong <= alpha


def test_an_end_is_the_last_lift_the_evidence_does_not_rule_out():
    pair, needed = Counts((30, 200), (55, 210), 0.2), -math.log(0.05)
    ((lower, upper),) = pair.cut(Test(0.05)).pieces
    for end, side, inward in ((lower, "greater", 3e-8), (upper, "less", -3e-8)):
        assert (
            pair.log_e(Test(0.05, side, end)) >= needed > pair.log_e(Test(0.05, side, end + inward))
        )
    assert pair.cut(Test(0.05, "greater")).pieces == ((lower, None),)
    assert pair.cut(Test(0.05, "less")).pieces == ((-1.0, upper),)
    assert Counts((0, 20), (5, 20), None).cut(Test(0.05)).pieces[0][1] is None
    assert Counts((1, 5), (2, 5), None).cut(Test(1e-9)).pieces[0][1] > 1e9
    assert Counts((5, 20), (0, 20), None).cut(Test(0.05)).pieces[0][0] == -1.0


# The plan


THREE = {"design": incr.Randomized(allocation={"a": 2, "b": 1, "c": 1}, scheme="independent")}
CLICK = incr.conversion("click", role="secondary")
EITHER = {
    "by": "land",
    "sequential": incr.Sequential(method="exact", segments={"land": ["us", "eu"]}),
}


@pytest.mark.parametrize(
    ("metrics", "given", "levels"),
    [
        ([BOUGHT], {"alpha": 0.04}, [0.04]),
        ([BOUGHT], {"alternative": "greater"}, [0.05]),
        ([BOUGHT], THREE, [0.025, 0.025]),  # a primary shares alpha over the arms planned
        ([CLICK], THREE | {"fdr": 0.06}, [0.03, 0.03]),  # a member starts at its share of fdr
        ([CLICK], {"fdr": 0.5}, [0.05]),  # and never above alpha
        ([BOUGHT], EITHER | {"segment_correction": "bonferroni"}, [0.025, 0.025]),
        ([BOUGHT], EITHER | {"segment_correction": "none"}, [0.05, 0.05]),
        ([BOUGHT, CLICK], EITHER | {"segment_fdr": 0.04}, [0.01] * 4),
        (
            [SPEND],
            {
                "by": "land",
                "sequential": incr.Sequential(
                    method="asymptotic", expected_units=600, segments={"land": ["us", "eu"]}
                ),
            }
            | {"fdr": 0.03},
            [0.015, 0.015],
        ),
    ],
)
def test_each_row_has_the_level_the_plan_gave_it(metrics, given, levels):
    """On one arm's units under both labels nothing is found, so no row is selected and cut again."""
    same = TABLE.with_columns(bought=pl.col("day") % 5 == 0, click=pl.col("day") % 5 == 0)
    found = look(same.with_columns(spend=pl.col("id") * 1.0), metrics, **given)
    seen = [1 - row.confidence for row in found.rows if row.confidence]
    assert seen == pytest.approx(levels[: len(seen)]) and seen


def test_selected_rows_are_cut_again_at_the_level_of_the_family():
    """By hand: R is the most rows with evidence of m / (q R) or more; their level is q R / m."""
    noise = [pl.Series(f"n{i}", RNG.random(N) < 0.3) for i in range(3)]
    metrics = [
        incr.conversion(name, role="secondary") for name in ("bought", "click", "n0", "n1", "n2")
    ]
    found = look(TABLE.with_columns(noise), metrics, fdr=0.1)
    evidence = sorted((row.log_evidence for row in found.rows), reverse=True)
    r = max(k for k in range(1, 6) if evidence[k - 1] >= math.log(5 / (0.1 * k)))
    chosen = [row for row in found.rows if row.selected]
    assert len(chosen) == r == 2 and {row.family_size for row in found.rows} == {5}
    for row in chosen:
        assert (
            1 - row.confidence == pytest.approx(0.1 * r / 5) == pytest.approx(row.family_threshold)
        )
        assert row.finding == "higher"
    assert all(row.finding == "inconclusive" for row in found.rows if not row.selected)


def test_a_wide_rate_never_widens_a_row_beyond_alpha():
    found = look(metrics=[incr.conversion("bought", role="secondary"), CLICK], fdr=0.8)
    assert [(row.selected, row.confidence) for row in found.rows] == [(True, 0.95)] * 2


def test_a_segment_reads_as_its_own_units_alone():
    found = look(**EITHER, segment_correction="none")
    for land in ("us", "eu"):
        alone, row = look(TABLE.filter(pl.col("land") == land)).row(), found.row(segment=land)
        for name in ("lift", "lift_lower", "n_control"):
            assert getattr(row, name) == getattr(alone, name)


def test_a_result_reads_as_any_other_and_says_what_it_lacks():
    found = look(
        metrics=[
            BOUGHT,
            incr.conversion("click", role="guardrail", better="higher", margin_lift=0.5),
        ]
    )
    assert found.decision.verdict == "pass"
    assert found.row(metric="click").finding == "no_worse"
    assert not {"p_value", "control", "treatment"} & set(found.to_frame().columns)
    one_sided = look(alternative="greater").row()
    assert (one_sided.lift_upper, one_sided.reason) == (None, "one_sided")


# From one look to the next


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_the_next_look_continues_a_saved_one_whatever_the_library_or_the_order(tmp_path, backend):
    metrics = [SPEND, incr.ratio("spend", "visits", covariate="pre", name="r")]
    look(until(9), metrics, ROUGH).save(tmp_path / "look")
    table = TABLE.sample(fraction=1.0, shuffle=True, seed=1)
    table = {"polars": table, "pandas": table.to_pandas(), "pyarrow": table.to_arrow()}[backend]
    again = incr.analyze(table, previous=incr.load(tmp_path / "look"))
    assert again.rows == look(metrics=metrics, sequential=ROUGH).rows


def test_ids_and_days_go_by_their_size_and_not_by_their_spelling():
    """Units 9 and 10 of one day, and days d9 and d10: a later one may come later."""
    table = TABLE.with_columns(id=pl.int_range(N), day=pl.format("d{}", pl.int_range(N) // 50))
    for units in (10, 500):
        first = look(table.head(units))
        assert incr.analyze(table, previous=first).rows == look(table).rows


FIRST = TABLE.sort("day", "id").row(0, named=True)["id"]
IS_FIRST = pl.col("id") == FIRST
OTHER_ARM = pl.when(pl.col("arm") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
CHANGES = {
    "arm": TABLE.with_columns(arm=pl.when(IS_FIRST).then(OTHER_ARM).otherwise("arm")),
    "values": TABLE.with_columns(bought=pl.col("bought") ^ IS_FIRST),
    "missing": TABLE.filter(~IS_FIRST),
    "renamed": TABLE.with_columns(id=pl.when(IS_FIRST).then(-1).otherwise("id")),
    "order": pl.concat([TABLE, TABLE.filter(IS_FIRST).with_columns(id=pl.lit(-1, pl.Int64))]),
}


def test_the_two_zeros_are_one_number():
    plus, minus = (
        TABLE.with_columns(spend=pl.when(IS_FIRST).then(zero).otherwise("spend"))
        for zero in (0.0, -0.0)
    )
    assert incr.analyze(minus, previous=look(until(9, plus), [SPEND], ROUGH)).rows


@pytest.mark.parametrize("change", CHANGES)
def test_what_a_look_has_read_may_not_change(change):
    with pytest.raises(incr.InvalidData) as refused:
        incr.analyze(CHANGES[change], previous=look(until(9)))
    said = "missing" if change == "renamed" else change
    assert (refused.value.code, refused.value.field) == ("changed_look", "data")
    assert refused.value.details == {"changed": said, "unit_number": 1} and str(FIRST) not in str(
        refused.value
    )


def test_an_edited_file_is_noticed(tmp_path):
    path, first = tmp_path / "look", look(until(9), alpha=0.05)
    frozen = incr.analyze(until(9), previous=first, freeze="bought")
    kept = first.look["marks"]
    for saved, old, new, code in (
        (first, '"alpha": 0.05', '"alpha": 0.2', "changed_look"),
        (frozen, '"bought": ' + str(first.look["units"]), '"bought": 9', "changed_look"),
        (first, kept, kept[:-8], "unreadable"),
    ):
        saved.save(path)
        path.write_text(path.read_text().replace(old, new))
        with pytest.raises(incr.InvalidData) as refused:
            incr.analyze(TABLE, previous=incr.load(path))
        assert (refused.value.code, refused.value.field) == (code, "previous")


def test_a_frozen_metric_keeps_its_evidence_while_the_others_go_on():
    metrics = [incr.conversion("bought", role="secondary"), CLICK]
    first = look(until(9), metrics)
    held = incr.analyze(TABLE, previous=first, freeze="click")
    later = incr.analyze(TABLE, previous=held)
    for found in (held, later):
        assert found.row(metric="click").log_evidence == first.row(metric="click").log_evidence
        assert found.row(metric="bought").n_control > first.row(metric="bought").n_control
        assert found.row(metric="bought").family_size == 2


# Other tables


def test_only_units_whose_windows_are_all_over_are_read():
    days = TABLE.join(pl.DataFrame({"after": range(4)}), how="cross")
    days = days.with_columns(
        ds=pl.col("day") + pl.col("after"), spend=pl.col("spend") * (pl.col("after") + 1)
    )
    metrics = [incr.mean("spend", days=3), incr.conversion("bought", days=1)]
    found = look(days.filter(pl.col("ds") <= 10), metrics, ROUGH, date="ds")
    final = until(8)
    whole = look(
        final.with_columns(pl.col("spend") * 6),
        [incr.mean("spend"), incr.conversion("bought")],
        ROUGH,
    )
    assert [(row.n_control, row.lift, row.lift_upper) for row in found.rows] == [
        (row.n_control, row.lift, row.lift_upper) for row in whole.rows
    ]
    assert (
        incr.analyze(days, previous=found).row(metric="spend").n_control > found.rows[0].n_control
    )


def test_an_encouragement_gives_the_effect_of_assignment_and_uptake():
    rate = incr.Sequential(method="exact", baseline_rate=0.15)
    found = look(design=incr.Encouragement(uptake="click", **HALVES), sequential=rate)
    assert [(row.metric, row.estimand) for row in found.rows] == [
        ("bought", "itt"),
        (None, "uptake"),
    ]
    assert found.row(estimand="itt").log_evidence == look(sequential=rate).row().log_evidence
    assert found.row(estimand="itt").log_evidence != look().row().log_evidence
    click = look(metrics=[incr.conversion("click")]).row()  # the rate expected is the outcome's
    uptake = found.row(estimand="uptake")
    assert (uptake.lift_lower, uptake.lift_upper) == (click.lift_lower, click.lift_upper)
    assert found.row(estimand="uptake").role is None
    assert [note.code for note in found.notes] == ["late_not_sequential"]


def test_notes_name_what_a_reader_must_know():
    uneven = {"design": incr.Randomized(allocation={"a": 0.8, "b": 0.2}, scheme="independent")}
    skewed = TABLE.with_columns(
        spend=pl.col("spend").exp() ** 0.6,
        arm=pl.when(pl.col("id") % 5 == 0).then(pl.lit("b")).otherwise(pl.lit("a")),
    )
    note = look(skewed, [SPEND], ROUGH, **uneven).notes[0]
    assert (note.code, note.metric) == ("skewed_for_looks", "spend")
    assert note.details["skewness"] > 2 and note.details["n_control"] > note.details["n_treatment"]
    even = {
        note.code
        for note in look(TABLE.with_columns(pl.col("spend").exp() ** 0.6), [SPEND], ROUGH).notes
    }
    assert "skewed_for_looks" not in even
    moved = TABLE.with_columns(pre=pl.col("pre") + 2.0 * (pl.col("arm") == "b"))
    assert not look(TABLE, [incr.mean("spend", covariate="pre")], ROUGH).notes
    codes = [note.code for note in look(moved, [incr.mean("spend", covariate="pre")], ROUGH).notes]
    assert codes == ["covariate_imbalance"]
    plan = incr.Sequential(method="exact", segments={"land": ["us", "uk"]})
    found = look(by="land", sequential=plan)
    assert found.row(segment="uk").reason == "too_few_units"
    assert "eu" in next(n.message for n in found.notes if n.code == "unplanned_segments")


@pytest.mark.parametrize(
    ("table", "metric", "reason"),
    [
        (TABLE.with_columns(spend=1.0), incr.mean("spend"), "zero_variance"),
        (
            TABLE.with_columns(spend=pl.col("pre") * 3 + 9),
            incr.mean("spend", covariate="pre", better="higher", margin_lift=0.1),
            "zero_variance",
        ),
        (
            TABLE.with_columns(visits=pl.col("spend") * 3),
            incr.ratio("spend", "visits", name="m"),
            "zero_variance",
        ),
        (TABLE.with_columns(pre=1.0), incr.mean("spend", covariate="pre"), "constant_covariate"),
        (
            TABLE.with_columns(visits=0.0),
            incr.ratio("spend", "visits", name="m"),
            "zero_denominator",
        ),
        (
            TABLE.with_columns(visits=pl.col("pre") + 0.1),
            incr.ratio("spend", "visits", name="m"),
            "weak_denominator",
        ),
        (
            TABLE.with_columns(spend=pl.col("spend") * (pl.col("arm") == "b")),
            incr.mean("spend"),
            "zero_variance",
        ),
        (TABLE.with_columns(spend=pl.col("pre")), incr.mean("spend"), "disconnected_interval"),
    ],
)
def test_a_row_without_a_number_says_why(table, metric, reason):
    assert look(table, [metric], ROUGH).row().reason == reason


def test_a_column_that_never_varies_has_no_error_whatever_its_last_digit():
    rng = np.random.default_rng(1)
    for value in rng.normal(0, 100, 300):
        arms = [{"y": np.full(n, value), "x": rng.normal(size=n)} for n in rng.integers(20, 90, 2)]
        made = contrast("mean", tuple(map(centred, arms)), "x", FAIR, 0.05)
        assert made.cut(Test(0.05)).reason == "zero_variance"


# What is refused


DAYS = TABLE.with_columns(ds=pl.col("day"))
PLAN = {"metrics": [SPEND], "sequential": ROUGH}
REFUSED = {
    "a mean, exactly": ({"metrics": [SPEND]}, "metrics", {"sequential": ROUGH}),
    "a covariate, exactly": (
        {"metrics": [incr.conversion("bought", covariate="pre")]}, "covariate", {"sequential": ROUGH}
    ),
    "the exact test within a rough plan": (
        {"metrics": [incr.conversion("bought", method="exact")], "sequential": ROUGH}, "method", {"sequential": EXACT}
    ),
    "two arms, roughly": (PLAN | THREE, "allocation", {"metrics": [BOUGHT], "sequential": EXACT}),
    "a margin in units": (
        PLAN | {"metrics": [incr.mean("spend", better="higher", margin_diff=0.1)]},
        "margin_diff",
        {"metrics": [incr.mean("spend", better="higher", margin_lift=0.1)]},
    ),
    "units left out": (
        PLAN | {"metrics": [incr.mean("spend", missing="skip")]}, "missing", {"metrics": [incr.mean("spend", missing="zero")]}
    ),
    "a covariate's mean": (
        PLAN | {"metrics": [incr.mean("spend", covariate="pre", covariate_missing="mean")]},
        "covariate_missing",
        {"metrics": [incr.mean("spend", covariate="pre", covariate_missing="zero")]},
    ),
    "a category": (
        PLAN | {"metrics": [incr.mean("spend", covariate="land")]}, "covariate", {"metrics": [incr.mean("spend", covariate="pre")]}
    ),
    "clusters": ({"design": incr.Randomized(cluster="land", **HALVES)}, "cluster", {"design": incr.Randomized(**HALVES)}),
    "a day's rows": ({"date": "ds", "trend": "cumulative"}, "days", {"date": None, "trend": None}),
    "a total without an end": (
        PLAN | {"date": "ds"}, "days", {"metrics": [incr.mean("spend", days=1)]}
    ),
    "segments not asked for": (
        {"sequential": incr.Sequential(method="exact", segments={"land": ["us"]})}, "segments", {"by": "land"}
    ),
    "rough segments selected together": (
        PLAN | {"by": "land", "sequential": incr.Sequential(method="asymptotic", expected_units=600, segments={"land": ["us"]})}
        | {"segment_correction": "fdr"}, "segment_correction", {"segment_correction": "bonferroni"}
    ),
    "an encouragement's segments selected together": (
        EITHER | {"design": incr.Encouragement(uptake="click", **HALVES), "segment_correction": "fdr"},
        "segment_correction", {"segment_correction": "none"},
    ),
    "a margin with an encouragement": (
        {"design": incr.Encouragement(uptake="click", **HALVES)}
        | {"metrics": [incr.conversion("bought", better="higher", margin_lift=0.1)]},
        "margin_lift", {"metrics": [BOUGHT]},
    ),
    "uptake control cannot have": (
        {"design": incr.Encouragement(uptake="click", one_sided=True, **HALVES)},
        "one_sided", {"design": incr.Encouragement(uptake="click", **HALVES)},
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", REFUSED)
def test_a_plan_with_no_test_for_looks_is_refused_with_a_way_that_works(case):
    given, field, mended = REFUSED[case]
    with pytest.raises(incr.Unsupported) as refused:
        look(DAYS, **given)
    assert refused.value.field == field and refused.value.route
    assert look(DAYS, **given | mended).rows


def test_a_rate_too_small_to_divide_is_refused():
    metrics = [incr.conversion("bought", role="secondary"), CLICK]
    with pytest.raises(incr.OutOfRange) as refused:
        look(metrics=metrics, fdr=5e-324)
    assert refused.value.field == "fdr"


def test_rough_looks_need_the_users_expected_which_sizing_finds():
    plan = incr.Sequential(method="asymptotic")
    with pytest.raises(incr.InvalidArgument) as refused:
        look(metrics=[SPEND], sequential=plan)
    assert (refused.value.code, refused.value.field) == ("missing_option", "expected_units")
    assert "incr.sample_size(" in refused.value.route
    spec = incr.Spec(metrics=[SPEND], sequential=plan, **BASE)
    sized = incr.sample_size(incr.Baseline.mean(10.0, 2.0), spec, lift=0.1)
    assert look(metrics=[SPEND], sequential=sized.sequential).rows


def test_the_look_before_carries_the_plan():
    first = look(until(9))
    plain = incr.analyze(TABLE, metrics=[BOUGHT], arm="arm", control="a")
    for given, code, field in (
        ({"previous": first, "alpha": 0.1}, "conflicting_option", "alpha"),
        ({"previous": first, "spec": first.spec}, "conflicting_option", "spec"),
        ({"previous": plain}, "invalid_option", "previous"),
        ({"spec": first.spec, "freeze": ["bought"]}, "missing_option", "previous"),
        ({"previous": first, "freeze": ["sold"]}, "unknown_metric", "freeze"),
    ):
        with pytest.raises(incr.InvalidArgument) as refused:
            incr.analyze(TABLE, **given)
        assert (refused.value.code, refused.value.field) == (code, field)
