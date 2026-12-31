"""What a user notices of the plan: levels, selection, findings, the verdict and the arm-size check."""

import itertools
import math
import sys
from dataclasses import replace
from fractions import Fraction
from types import ModuleType

import pytest
from scipy import stats

from increment import _units, conversion, custom, mean
from increment.cells import Arms, Cell, Effect, Key, Row
from increment.compare import compare
from increment.design import Encouragement, Randomized, Sequential
from increment.errors import IncrementError
from increment.moments import bernoulli, centred
from increment.plan import decide, first_test, planned_test, select, settle
from increment.sample_ratio import check_arms
from increment.spec import Spec

FAIR = check_arms(Arms({"c": 500, "t": 500}, shares={"c": 1, "t": 1}, scheme="independent"))
DAYS = {"trend": "cumulative", "date": "day", "exposed": "start", "unit": "u"}


def cell(metric, z=None, arm="t", segment=None, date=None, *, reason=None, **given):
    """A cell whose estimate lies `z` standard errors of 1 above zero; without `z` it has none."""
    key = Key(metric, arm, segment, date, given.pop("estimand", None))

    def cut(test):
        if z is None:
            return Row(key=key, method="z", scale="diff", reason=reason)
        tail = test.level / (2 if test.side == "two-sided" else 1)
        half = stats.norm.isf(tail)
        low, high = z - half > test.null, z + half < test.null
        rejected = {"two-sided": low or high, "greater": low, "less": high}[test.side]
        at = z - test.null
        p = {"two-sided": 2 * stats.norm.sf(abs(at)), "greater": stats.norm.sf(at)}
        return Row(
            key=key,
            method="z",
            diff=Effect(z, 1.0, None, z - half, z + half, 1 - test.level),
            p_value=p.get(test.side, stats.norm.cdf(at)),
            rejected=rejected,
            direction=("higher" if low else "lower") if rejected else None,
            reason=reason,
        )

    counted = reason if reason in ("no_units", "no_values", "too_few_units") else None
    return Cell(key, cut, reason=counted, **given)


def level(row):
    return 1 - row.diff.confidence


def close(value):
    return pytest.approx(value, rel=1e-9)


def z_of(p):
    return stats.norm.isf(p / 2)


# Levels and sides

UP = mean("up", role="primary", better="higher")
TWO = [UP, mean("up2", role="primary"), mean("s", role="secondary"), mean("plain")]
GUARD = conversion("g", role="guardrail", better="lower", margin_diff=0.01)
KEEP = mean("k", role="guardrail", better="higher", margin_lift=0.05)
# A migration's question: is it no worse?
NO_LOSS = mean("move", role="primary", better="higher", margin_lift=0.05)
CORRECTED = {"by": "seg", "segment_correction": "bonferroni"}


@pytest.mark.parametrize(
    ("metric", "given", "asked", "expected"),
    [
        (UP, {}, (3, 1), (0.05 / 6, "two-sided", 0.0, "lift")),
        (UP, {"alternative": "greater"}, (1, 1), (0.025, "greater", 0.0, "lift")),
        (TWO[3], {"alternative": "less"}, (3, 1), (0.05, "less", 0.0, "lift")),
        (GUARD, {}, (3, 1), (0.05, "less", 0.01, "diff")),
        (KEEP, {"alternative": "less"}, (3, 1), (0.05, "greater", -0.05, "lift")),
        (NO_LOSS, {}, (1, 1), (0.05 / 3, "greater", -0.05, "lift")),
        (replace(TWO[2], better="lower", margin_diff=2.0), {"alternative": "greater"}, (1, 1), (0.05, "less", 2.0, "diff")),
        (UP, {"by": "seg"}, (3, 1), (0.05, "two-sided", 0.0, "lift")),
        (UP, CORRECTED, (3, 4), (0.0125, "two-sided", 0.0, "lift")),
        (UP, CORRECTED | DAYS, (3, 4), (0.05 / 24, "two-sided", 0.0, "lift")),
        (UP, {"by": "seg", "alternative": "greater", "design": Encouragement(uptake="d")}, (1, 1), (0.05, "greater", 0.0, "lift")),
    ],
)  # fmt: skip
def test_the_test_a_role_gets(metric, given, asked, expected):
    """Primaries share alpha with each other and the arms; a guardrail tests its margin at all of it."""
    metrics = [*(one for one in TWO if one.role == "primary" or one is metric)]
    metrics += [] if metric in metrics else [metric]
    if given.get("alternative") == "less":
        metrics = [metric]
    test = first_test(metric, Spec(metrics=metrics, **given), *asked)
    assert (test.side, test.null, test.scale) == expected[1:]
    assert test.level == close(expected[0])


LOOKS = {
    "design": Randomized(allocation={"c": 1, "t": 1}, scheme="independent"),
    "sequential": Sequential(method="asymptotic"),
}


@pytest.mark.parametrize(
    ("metric", "given", "arms", "expected"),
    [
        (TWO[2], {}, 1, (0.05, "two-sided", 0.0)),  # 0.10 over two secondaries
        (TWO[2], {"fdr": 0.3, "alternative": "less"}, 1, (0.05, "less", 0.0)),  # never above alpha
        (TWO[2], {"fdr": 0.02} | LOOKS, 1, (0.01, "two-sided", 0.0)),
        (UP, {}, 3, (0.05 / 3, "two-sided", 0.0)),
        (KEEP, {}, 3, (0.05, "greater", -0.05)),
    ],
)
def test_the_test_a_metric_is_sized_for(metric, given, arms, expected):
    """A secondary is sized to be selected when it is the only one that is."""
    others = [mean("s2", role="secondary")] if metric.role == "secondary" else []
    test = planned_test(metric, Spec(metrics=[metric, *others], **given), arms)
    assert (test.level, test.side, test.null) == (close(expected[0]), *expected[1:])


def test_a_rate_too_small_to_divide_is_refused_before_there_is_data():
    with pytest.raises(IncrementError) as refused:
        planned_test(FOUR[0], Spec(metrics=FOUR, fdr=5e-324))
    assert (refused.value.code, refused.value.field) == ("out_of_range", "fdr")


def test_a_divided_level_never_spends_more_than_alpha():
    for parts in range(1, 60):
        test = first_test(UP, Spec(metrics=[UP]), parts)
        assert Fraction(test.level) * parts <= Fraction(0.05)


# Selection


@pytest.mark.parametrize(
    ("p_values", "rate", "chosen", "cut"),
    [
        # The example of Benjamini and Hochberg (1995): four of fifteen at 0.05.
        (
            [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344]
            + [0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0],
            0.05,
            4,
            0.05 * 4 / 15,
        ),
        ([0.04, 0.04, 0.9], 0.1, 2, 0.1 * 2 / 3),
        ([0.05, None], 0.1, 1, 0.05),  # a p-value on its cut is selected, and None counts
        ([0.051, None], 0.1, 0, None),
        ([], 0.1, 0, None),
    ],
)
def test_the_step_up_by_hand(p_values, rate, chosen, cut):
    won, found = select(p_values, rate)
    assert won == [i < chosen for i in range(len(p_values))]
    assert found == (None if cut is None else close(cut))
    assert select(p_values[::-1], rate) == (won[::-1], found)


FOUR = [mean(name, role="secondary", better="higher") for name in "abcd"]


def test_selected_secondaries_are_shown_at_the_familys_level():
    """Two of four pass at 0.10, so theirs are 95% intervals at most and 1 - 0.10 * 2 / 4 here."""
    ps = {"a": 0.01, "b": 0.04, "c": 0.3, "d": 0.8}
    cells = [cell(name, z_of(p)) for name, p in ps.items()] + [cell("free", z_of(0.04))]
    spec = Spec(metrics=[*FOUR, mean("free")], alpha=0.2, fdr=0.1)
    rows = settle(spec, cells)
    assert [row.selected for row in rows] == [True, True, False, False, None]
    assert [level(row) for row in rows] == close([0.05, 0.05, 0.2, 0.2, 0.2])
    assert [row.p_value for row in rows[:4]] == close([*ps.values()])
    assert [row.finding for row in rows] == ["better", "better", *["inconclusive"] * 2, "higher"]
    # 0.3 is not below 0.2, so its own interval already says it is inconclusive.
    assert not any(row.reason for row in rows)
    for order in itertools.permutations(range(5)):
        assert settle(spec, [cells[i] for i in order]) == [rows[i] for i in order]


@pytest.mark.parametrize("by", [None, "seg"])
def test_a_row_that_is_not_selected_against_its_own_interval_says_why(by):
    """A number missing from the row keeps its own reason: there is room for one."""
    at = {"segment": "x"} if by else {}
    cells = [cell("a", z_of(0.04), **at), cell("b", z_of(0.9), **at)]
    cells += [cell("c", z_of(0.04), reason="nonpositive_mean", **at), cell("d", 9.0, **at)]
    rows = settle(Spec(metrics=FOUR, by=by, fdr=0.05, segment_fdr=0.05 if by else None), cells)
    assert [row.reason for row in rows] == ["not_selected", None, "nonpositive_mean", None]
    assert [row.finding for row in rows] == [*["inconclusive"] * 3, "better"]


def test_a_selected_row_is_never_shown_at_more_than_alpha():
    (row,) = settle(Spec(metrics=FOUR[:1], fdr=0.9), [cell("a", z_of(0.3))])
    assert (row.selected, row.finding) == (True, "inconclusive")
    assert level(row) == close(0.05)


@pytest.mark.parametrize(("method", "shown"), [("welch", 0.01), ("exact", 0.002)])
def test_a_selected_row_keeps_the_p_value_it_was_selected_by_unless_it_is_exact(method, shown):
    key, p = Key("a", "t"), {"member": 0.01, "selected": 0.002}
    only = Cell(
        key, lambda test: Row(key=key, method=method, lift=Effect(1.0), p_value=p[test.use])
    )
    assert settle(Spec(metrics=FOUR[:1]), [only])[0].p_value == shown


def test_a_member_near_the_exact_tests_counts_reads_at_most_the_level_where_they_begin():
    """3,000 against 3,116 of 6,000: the exact p-value alone would be 0.0349710."""
    metric = conversion("a", role="secondary")
    pair = compare(Key("a", "t"), "conversion", *(bernoulli("a", 6000, x) for x in (3000, 3116)))
    (row,) = settle(Spec(metrics=[metric]), [pair])
    assert row.p_value == pytest.approx(0.0347019, abs=5e-8)


def test_a_selected_row_that_its_stricter_level_withholds_has_no_p_value():
    """A quantile's error depends on the level, so it can be shown at one and withheld at another."""
    key = Key("a", "t")
    shown = Row(key=key, method="z", lift=Effect(1.0), p_value=0.001, rejected=True)
    withheld = Row(key=key, method="z", scale="diff", reason="unreliable_lift")
    only = Cell(key, lambda test: withheld if test.use == "selected" else shown)
    (row,) = settle(Spec(metrics=FOUR[:1]), [only])
    assert (row.p_value, row.reason, row.finding) == (None, "unreliable_lift", "unavailable")


class Prior:
    kind = "made_up"


def test_a_prior_adds_its_columns_once_under_the_test_a_row_is_shown_at(monkeypatch):
    unit = ModuleType("made_up_unit")
    unit.add = lambda row, metric, test: {"asked": (row.key.metric, test.level, test.use)}
    monkeypatch.setitem(sys.modules, "made_up_unit", unit)
    monkeypatch.setitem(_units.UNITS, "made_up", "made_up_unit")
    metrics = [replace(one, prior=Prior()) for one in FOUR[:2]] + [mean("free")]
    cells = [cell("a", z_of(0.01)), cell("b", z_of(0.9)), cell("free", 1.0)]
    first, second, free = settle(Spec(metrics=metrics, fdr=0.04), cells)
    assert first.extra["asked"] == ("a", close(0.02), "selected")
    assert second.extra["asked"] == ("b", 0.05, "member")
    assert first.extra["family_size"] == 2 and "asked" not in free.extra


def test_a_margin_over_clusters_is_selected_by_the_t_value_its_row_does_not_show():
    metrics = [replace(one, margin_diff=1.0) for one in FOUR[:2]]
    cells = [replace(one, cut=hide_p_value(one.cut)) for one in (cell("a", 1.0), cell("b", 0.0))]
    rows = settle(Spec(metrics=metrics, fdr=2 * stats.norm.sf(1.9)), cells)
    # Their p-values are those of 2 and 1 standard errors above -1; the cut is 1.9's.
    assert [(row.selected, row.p_value) for row in rows] == [(True, None), (False, None)]


def hide_p_value(cut):
    given = {"p_value": None, "reason": "interval_only", "clusters": (9, 9)}
    return lambda test: replace(cut(test), **given)


def test_who_counts_among_the_secondaries():
    """An arm nobody entered does not; one without a value does, and is never selected."""
    cells = [cell("a", z_of(0.09)), cell("a", arm="u", reason="no_units"), cell("b", z_of(0.08))]
    spec = Spec(metrics=FOUR[:2])
    assert [row.selected for row in settle(spec, cells)] == [True, None, True]
    cells[1] = cell("a", arm="u", reason="no_values")
    rows = settle(spec, cells)
    assert [row.selected for row in rows] == [False, None, False]
    assert [row.finding for row in rows] == ["inconclusive", "unavailable", "inconclusive"]


def test_a_secondary_that_cannot_be_judged_refuses_the_selection_and_the_route_works():
    cells = [cell("a", 3.0), cell("b", reason="zero_denominator")]
    with pytest.raises(IncrementError) as refused:
        settle(Spec(metrics=FOUR[:2]), cells)
    error = refused.value
    assert (error.code, error.field, error.value) == ("incomplete_family", "metrics", "b")
    assert "without role=" in error.route
    rows = settle(Spec(metrics=[FOUR[0], mean("b")]), cells)
    assert [row.finding for row in rows] == ["better", "unavailable"]


def ten(*values):
    """Ten units: these values, then zeros."""
    return [*values, *[0.0] * (10 - len(values))]


# Both arms' mean denominators lie 2.449 of their errors above zero: not too close at the first
# cut, t(0.025, 9) = 2.262, but at 0.0333, two selected of three at 0.05, t(0.0167, 9) = 2.510.
WEAK_AT_THE_CUT = [
    {"y": ten(2, 3, 2, 3), "w": ten(2, 2, 2, 2)},
    {"y": ten(6, 7, 6, 7), "w": ten(2, 2, 2, 2)},
]
# Treatment's lies 1.5 of its errors above zero: too close at the first cut already.
WEAK_AT_ONCE = [{"y": [3.0, 8.0] * 5, "w": [1.0, 2.0] * 5}, {"y": ten(15, 20), "w": ten(5, 5)}]


@pytest.mark.parametrize(
    ("ratio", "by"), [(WEAK_AT_THE_CUT, None), (WEAK_AT_ONCE, None), (WEAK_AT_THE_CUT, "seg")]
)
def test_a_ratio_too_weak_at_its_familys_level_is_not_selected_and_lets_none_in(ratio, by):
    """Without the ratio's p-value, 0.03 is above 0.05 * 1 / 3."""
    segment = "eu" if by else None
    pair = compare(Key("a", "t", segment), "ratio", *map(centred, ratio))
    cells = [pair, cell("b", z_of(0.03), segment=segment), cell("c", z_of(0.9), segment=segment)]
    spec = Spec(metrics=FOUR[:3], by=by, fdr=0.05, segment_fdr=0.05 if by else None)
    rows = settle(spec, cells)
    found = [(row.selected, row.p_value is None, row.reason) for row in rows]
    assert found == [
        (False, True, "weak_denominator"),
        (False, False, "not_selected"),
        (False, False, None),
    ]


def test_a_selection_made_again_is_judged_again_at_its_new_cut():
    """All pass at 0.03, where the first ratio is weak; 0.025 > 0.02 then leaves the second alone
    at 0.01, where it is weak too: its mean denominators lie 3 errors above zero, t(0.005, 9) = 3.25.
    """
    later = [
        {"y": ten(2, 3, 2, 3, 2), "w": ten(2, 2, 2, 2, 2)},
        {"y": ten(6, 7, 6, 7, 6), "w": ten(2, 2, 2, 2, 2)},
    ]
    pairs = [(Key("a", "t"), WEAK_AT_THE_CUT), (Key("b", "t"), later)]
    cells = [compare(key, "ratio", *map(centred, arms)) for key, arms in pairs]
    rows = settle(Spec(metrics=FOUR[:3], fdr=0.03), [*cells, cell("c", z_of(0.025))])
    found = [(row.selected, row.p_value is None, row.reason) for row in rows]
    assert found == [
        (False, True, "weak_denominator"),
        (False, True, "weak_denominator"),
        (False, False, "not_selected"),
    ]


def test_constant_clusters_are_refused_with_a_margin_in_units_and_never_selected_without():
    """Nothing gives such a margin a p-value; without one the member only counts."""
    key, constant = Key("a", "t"), {"clusters": (9, 9), "reason": "zero_relative_variance"}
    cells = [Cell(key, lambda _: Row(key=key, method="z", diff=Effect(1.0), **constant))]
    cells += [cell("b", 9.0)]
    assert [row.selected for row in settle(Spec(metrics=FOUR[:2]), cells)] == [False, True]
    with pytest.raises(IncrementError) as refused:
        settle(Spec(metrics=[replace(FOUR[0], margin_diff=0.1), FOUR[1]]), cells)
    assert (refused.value.code, refused.value.value) == ("incomplete_family", "a")


@pytest.mark.parametrize(
    ("metrics", "given", "field"),
    [([UP], {"alpha": 5e-324}, "alpha"), (FOUR[:2], {"fdr": 5e-324}, "fdr")],
)
def test_a_level_too_small_to_divide_is_refused(metrics, given, field):
    cells = [cell(metric.name, 0.1, arm) for metric in metrics for arm in "tu"]
    with pytest.raises(IncrementError) as refused:
        settle(Spec(metrics=metrics, **given), cells)
    assert (refused.value.code, refused.value.field) == ("out_of_range", field)


# Beyond a margin

HALF = stats.norm.isf(0.05)


@pytest.mark.parametrize(
    ("role", "z", "finding", "side"),
    [
        ("primary", -9.0, "no_worse", "less"),
        ("primary", 1.0, "inconclusive", "less"),  # its interval holds the margin of 0.01
        ("primary", 1.7, "worse", "greater"),  # and here it does not: 1.7 - 1.645 > 0.01
        ("guardrail", 1.7, "worse", "greater"),
        (None, 1.7, "worse", "greater"),
    ],
)
def test_a_loss_beyond_the_margin_is_worse_and_the_row_is_of_the_test_that_says_so(
    role, z, finding, side
):
    metric = replace(GUARD, role=role)
    (row,) = settle(Spec(metrics=[metric]), [cell("g", z)])
    assert (row.finding, row.alternative) == (finding, side)
    p = stats.norm.sf(z - 0.01)
    assert row.p_value == close(p if side == "greater" else 1 - p)
    assert (row.diff.lower, row.diff.upper) == close((z - HALF, z + HALF))


@pytest.mark.parametrize("by", [None, "seg"])
def test_a_loss_beyond_a_margin_in_a_family_is_claimed_at_the_familys_strictest_level(by):
    """Four at 0.10 leave 0.025 for each: 1.96 standard errors, not 1.645."""
    metrics = [replace(one, margin_diff=1.0) for one in FOUR]
    at = {"segment": "x"} if by else {}
    cells = [
        cell(name, z - 1, **at) for name, z in zip("abcd", (-1.8, -2.0, 9.0, 0.0), strict=True)
    ]
    rows = settle(Spec(metrics=metrics, by=by, segment_fdr=0.1 if by else None), cells)
    assert [row.finding for row in rows] == ["inconclusive", "worse", "no_worse", "inconclusive"]
    assert [row.selected for row in rows] == [False, False, True, False]
    assert (rows[1].extra["family_size"], rows[1].reason, level(rows[1])) == (4, None, close(0.025))


def test_a_day_is_shown_as_it_was_asked_even_beyond_the_margin():
    (row,) = settle(Spec(metrics=[GUARD], **DAYS), [cell("g", 9.0, date=1)])
    assert (row.finding, row.alternative) == ("monitoring", "less")


# Rows by segment and by day


def test_segments_of_all_metrics_are_selected_together_and_those_without_a_role_apart():
    spec = Spec(metrics=[UP, KEEP, mean("free")], by="seg", segment_fdr=0.2)
    cells = [cell("up", z_of(0.08), segment="x"), cell("up", z_of(0.5), segment="y")]
    cells += [cell("k", 9.0, segment="x"), cell("k", segment="y", reason="too_few_units")]
    cells += [cell("free", z_of(0.18), segment="x")]
    rows = settle(spec, cells)
    # Three count beside `free`, which is a family of its own: 0.08 <= 0.2 * 2 / 3, 0.18 <= 0.2.
    assert [row.selected for row in rows] == [True, False, True, None, True]
    assert [row.finding for row in rows] == [
        *("inconclusive", "inconclusive", "no_worse", "unavailable", "inconclusive")
    ]
    assert level(rows[1]) == close(0.05)
    assert decide(spec, rows, FAIR).reasons == ("incomplete_scope",)


@pytest.mark.parametrize("reason", ["beyond_exact_test", "no_values"])
def test_a_segment_without_a_test_counts_and_refuses_nothing(reason):
    cells = [cell("a", z_of(0.06), segment="x"), cell("a", segment="y", reason=reason)]
    rows = settle(Spec(metrics=FOUR[:1], by="seg"), cells)
    assert [row.selected for row in rows] == [False, False]
    assert rows[1].reason == reason


@pytest.mark.parametrize("split", [{}, {"by": "seg"}])
def test_a_mean_that_is_not_positive_is_selected_by_its_difference(split):
    only = cell("a", 9.0, segment="x" if split else None, reason="nonpositive_mean")
    (row,) = settle(Spec(metrics=FOUR[:1], **split), [only])
    assert (row.diff.point, row.selected, row.finding) == (9.0, True, "better")
    assert row.reason == "nonpositive_mean"


def test_bonferroni_divides_over_the_segments_each_metric_has():
    spec = Spec(metrics=FOUR[:2], **CORRECTED)
    cells = [cell("a", 1.0, segment=s) for s in "wxy"] + [cell("b", 1.0, segment="w")]
    cells += [cell("a", segment="z", reason="no_units"), cell("b", segment="x", reason="no_values")]
    rows = settle(spec, cells)
    assert [level(row) for row in rows if row.diff] == close([0.05 / 3] * 3 + [0.025])
    assert not any(row.selected is not None for row in rows)


def test_an_arm_without_a_value_still_takes_its_share_of_a_primary():
    cells = [cell("up", 1.0), cell("up", arm="u", reason="no_values")]
    assert level(settle(Spec(metrics=[UP]), cells)[0]) == close(0.025)


def test_days_by_segment_divide_over_the_segments_of_every_day():
    """Two segments, however many days each has rows for."""
    cells = [cell("up", 1.0, segment=at, date=day) for at, day in (("x", 1), ("x", 2), ("y", 2))]
    rows = settle(Spec(metrics=[UP], **CORRECTED, **DAYS | {"trend": "completed"}), cells)
    assert [level(row) for row in rows] == close([0.025] * 3)


def test_which_p_values_must_hold_at_stricter_levels():
    """Those a selection will compare: secondaries, and all by segment; none of a day's."""
    asked = [(FOUR[0], {}), (UP, {}), (UP, {"by": "seg"}), (UP, CORRECTED), (FOUR[0], DAYS)]
    uses = [first_test(metric, Spec(metrics=[metric], **given)).use for metric, given in asked]
    assert uses == ["member", "alone", "member", "alone", "alone"]


def test_a_day_shares_a_primarys_level_among_the_arms_seen_by_then():
    """And a day decides nothing: its rows are for watching, secondaries are not selected."""
    cells = [cell("up", 9.0, "t", date=1), cell("up", arm="u", date=1, reason="no_units")]
    cells += [cell("up", 9.0, arm, date=2) for arm in "tu"] + [cell("a", 9.0, date=2)]
    spec = Spec(metrics=[UP, FOUR[0]], **DAYS)
    rows = settle(spec, cells)
    assert [level(row) for row in rows if row.diff] == close([0.05, 0.025, 0.025, 0.05])
    assert {(row.finding, row.selected) for row in rows} == {("monitoring", None)}
    assert decide(spec, rows, FAIR).verdict == "not_evaluated"


# An encouragement's three effects


def encouraged(metric, itt, late, **given):
    cells = [cell(metric.name, itt, estimand="itt")]
    cells += [cell(metric.name, late, estimand="late", family="follows", leader="itt")]
    cells += [cell(metric.name, 9.0, estimand="uptake", family="apart")]
    spec = Spec(metrics=[metric, UP], design=Encouragement(uptake="d"), **given)
    return spec, settle(spec, cells)


def test_the_effect_on_takers_takes_the_test_of_assignment_and_uptake_takes_none():
    _, rows = encouraged(FOUR[0], z_of(0.01), 3.0, alpha=0.2, fdr=0.05)
    assert [level(row) for row in rows] == close([0.05, 0.05, 0.2])
    assert [row.selected for row in rows] == [True, None, None]
    _, rows = encouraged(FOUR[0], z_of(0.3), 9.0)
    assert [row.finding for row in rows] == ["inconclusive", "inconclusive", "higher"]
    # The margin moves the null of the effect of assignment alone: -0.04 is within it, not above 0.
    _, rows = encouraged(replace(KEEP, margin_lift=3.0), -0.04, -0.04, alternative="greater")
    assert [row.finding for row in rows] == ["no_worse", "inconclusive", "higher"]
    assert [(row.role, row.alternative) for row in rows][1:] == [
        ("guardrail", "greater"),
        (None, "two-sided"),
    ]


def test_a_statistic_of_your_own_is_reported_and_names_no_side_of_ours():
    """Whatever its p-value says; without an estimate it is unavailable."""
    key, spec = Key("mine", "t"), Spec(metrics=[custom("mine", max)], alternative="greater")
    for own, p, finding in ((Effect(2.0), 0.03, "reported"), (None, None, "unavailable")):
        made = Row(key=key, method="custom", scale="own", own=own, p_value=p)
        (row,) = settle(spec, [Cell(key, lambda _, made=made: made, family="apart")])
        assert (row.finding, row.alternative, row.role, row.selected) == (finding, None, None, None)
        assert row.p_value == p


def test_a_primary_needs_both_effects_and_a_guardrail_only_that_of_assignment():
    for metric, late, verdict in ((UP, 0.0, "block"), (UP, 9.0, "pass")):
        spec = Spec(metrics=[metric], design=Encouragement(uptake="d"))
        cells = [cell("up", 9.0, estimand="itt")]
        cells += [cell("up", late, estimand="late", family="follows", leader="itt")]
        cells += [cell(None, 0.0, estimand="uptake", family="apart")]
        assert decide(spec, settle(spec, cells), FAIR).verdict == verdict
    # A primary with a margin asks for "no worse" of assignment, and nothing of takers.
    kept = replace(UP, margin_lift=3.0)
    for itt, late, verdict in ((0.0, 0.0, "pass"), (0.0, -9.0, "pass"), (-9.0, 0.0, "block")):
        spec = Spec(metrics=[kept], design=Encouragement(uptake="d"))
        cells = [cell("up", itt, estimand="itt")]
        cells += [cell("up", late, estimand="late", family="follows", leader="itt")]
        found = decide(spec, settle(spec, cells), FAIR)
        assert (found.verdict, found.arms["t"].verdict) == (verdict, verdict)
    spec, rows = encouraged(replace(KEEP, margin_lift=3.0), 0.0, 0.0)
    rows += settle(Spec(metrics=[UP]), [cell("up", 9.0)])
    assert decide(spec, rows, FAIR).verdict == "pass"


# The decision


BIASED = check_arms(Arms({"c": 700, "t": 300}, shares={"c": 1, "t": 1}, scheme="independent"))
UNDECLARED = check_arms(Arms({"c": 500, "t": 500}))
BLOCKED = check_arms(Arms({"c": 500, "t": 500}, shares={"c": 1, "t": 1}, scheme="blocked"))
WATCHED = check_arms(Arms({"c": 500, "t": 500}, unchecked="observational"))
NO_SIDE = mean("up", role="primary")
MISSING = {"g": None, "up": 9.0}


@pytest.mark.parametrize(
    ("metrics", "at", "sizes", "verdict", "reasons"),
    [
        ([UP], {"up": 9.0}, FAIR, "pass", ()),
        ([UP, GUARD], {"up": 9.0, "g": -9.0}, FAIR, "pass", ()),
        ([replace(UP, margin_lift=2.0)], {"up": 0.0}, FAIR, "pass", ()),
        ([replace(UP, margin_lift=2.0)], {"up": -1.0}, FAIR, "block", ("primary_inconclusive",)),
        ([replace(UP, margin_lift=2.0)], {"up": -4.0}, FAIR, "block", ("primary_worse",)),
        ([mean("up")], {"up": 9.0}, FAIR, "not_evaluated", ("primary_unavailable",)),
        ([UP], {"up": -9.0}, FAIR, "block", ("primary_worse",)),
        ([NO_SIDE], {"up": 9.0}, FAIR, "not_evaluated", ("direction_unspecified",)),
        ([NO_SIDE], {"up": 0.1}, FAIR, "block", ("primary_inconclusive",)),
        ([UP, GUARD], {"up": 0.1, "g": None}, FAIR, "block", ("primary_inconclusive",)),
        ([UP, GUARD], MISSING, FAIR, "not_evaluated", ("guardrail_unavailable",)),
        ([UP, GUARD], {"up": 9.0, "g": 0.0}, FAIR, "block", ("guardrail_inconclusive",)),
        ([UP, GUARD], {"up": 9.0, "g": 1.7}, FAIR, "block", ("guardrail_worse",)),
        ([NO_SIDE, GUARD], {"up": 9.0, "g": 9.0}, FAIR, "block", ("guardrail_worse",)),
        ([UP, GUARD], {"up": None, "g": 9.0}, FAIR, "not_evaluated", ("guardrail_worse", "primary_unavailable")),
        ([UP], {"up": 9.0}, BIASED, "block", ("allocation_mismatch",)),
        ([UP], {"up": 9.0}, UNDECLARED, "not_evaluated", ("allocation_not_declared",)),
        ([UP], {"up": 0.1}, UNDECLARED, "block", ("allocation_not_declared", "primary_inconclusive")),
        ([UP], {"up": 9.0}, BLOCKED, "not_evaluated", ("allocation_not_checked",)),
        ([UP], {"up": 9.0}, WATCHED, "not_evaluated", ("allocation_not_checked",)),
        ([UP], {"up": None}, BIASED, "not_evaluated", ("allocation_mismatch", "primary_unavailable")),
    ],
)  # fmt: skip
def test_the_first_line_that_holds_gives_the_verdict(metrics, at, sizes, verdict, reasons):
    spec = Spec(metrics=metrics)
    rows = settle(spec, [cell(name, z, reason="zero_variance") for name, z in at.items()])
    found = decide(spec, rows, sizes)
    assert (found.verdict, found.reasons) == (verdict, reasons)


def test_each_arm_has_a_verdict_and_every_arm_must_pass():
    """Its own rows alone, and what is wrong with the arm sizes, which is about them all."""
    spec, zs = Spec(metrics=[UP, GUARD]), {"t": (9.0, -9.0), "u": (9.0, 9.0), "v": (0.0, 9.0)}
    cells = [
        cell(name, z, arm)
        for arm, at in zs.items()
        for name, z in zip(("up", "g"), at, strict=True)
    ]
    found = decide(spec, settle(spec, cells), FAIR)
    assert (found.verdict, found.metrics) == (
        "block",
        {"guardrail_worse": ("g",), "primary_inconclusive": ("up",)},
    )
    assert {arm: (one.verdict, one.metrics) for arm, one in found.arms.items()} == {
        "t": ("pass", {}),
        "u": ("block", {"guardrail_worse": ("g",)}),
        "v": ("block", {"guardrail_worse": ("g",), "primary_inconclusive": ("up",)}),
    }
    found = decide(spec, settle(spec, cells), UNDECLARED).arms["t"]
    assert (found.verdict, found.reasons) == ("not_evaluated", ("allocation_not_declared",))


def test_all_that_blocks_is_listed():
    spec = Spec(metrics=[UP])
    rows = settle(spec, [cell("up", z, arm) for z, arm in ((9.0, "t"), (-9.0, "u"), (0.0, "v"))])
    assert decide(spec, rows, FAIR).reasons == ("primary_inconclusive", "primary_worse")
    both_sides = replace(rows[0], direction=None)  # as a set in two pieces can reject
    assert decide(spec, [both_sides], FAIR).reasons == ("direction_not_established",)


def test_a_one_sided_call_names_the_good_side_of_a_primary_that_names_none():
    spec = Spec(metrics=[NO_SIDE], alternative="greater")
    assert decide(spec, settle(spec, [cell("up", 9.0)]), FAIR).verdict == "pass"


# The arm-size check


def test_the_evidence_of_a_table_worked_by_hand():
    """Counts 2, 1, 0 at equal shares, for each s of 1, 16, 256, ...: over all shares the evidence is
    s (s + 3) / m with m = (s + 1) (s + 2); over the share of the first arm alone the same, of the
    second s (2s + 3) / 2m, and of the third (s + 3) (2s + 3) / 2m.
    """
    plan = {"c": 5, "t": 5.0, "u": 5}
    found = check_arms(Arms({"c": 2, "t": 1}, shares=plan, scheme="independent"))
    evidence = 0.0
    for s in (16**at for at in range(7)):
        first, second, third = s * (s + 3), s * (2 * s + 3) / 2, (s + 3) * (2 * s + 3) / 2
        evidence += (0.9 * first + 0.1 * (first + second + third) / 3) / (s + 1) / (s + 2) / 7
    assert found.log_e_value == close(math.log(evidence))
    assert (found.finding, found.p_value) == ("consistent", 1.0)
    assert found.counts == {"c": 2, "t": 1, "u": 0}
    assert found.expected == {arm: close(1 / 3) for arm in "ctu"}


def test_a_mismatch_is_called_from_one_in_a_thousand_on():
    found = [
        check_arms(Arms({"c": n, "t": 100}, shares={"c": 0.5, "t": 0.5}, scheme="independent"))
        for n in range(100, 200)
    ]
    assert [one.finding == "mismatch" for one in found] == [one.p_value <= 0.001 for one in found]
    assert {one.finding for one in found} == {"consistent", "mismatch"}


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ({"unchecked": "observational"}, "observational"),
        ({"unchecked": "not_counted"}, "not_counted"),
        ({"scheme": "blocked", "unchecked": "not_counted"}, "scheme_not_independent"),
        ({"shares": None}, "allocation_not_declared"),
    ],
)
def test_why_a_check_was_not_made(given, reason):
    arms = Arms({"c": 900, "t": 100}, shares={"c": 1, "t": 1}, scheme="independent")
    found = check_arms(replace(arms, **given))
    assert (found.finding, found.reason, found.p_value) == ("unavailable", reason, None)
    counted = given.get("unchecked") != "not_counted"
    assert found.counts == (arms.units if counted else {})


def test_whole_clusters_are_what_is_counted():
    arms = Arms({"c": 9000, "t": 1000}, {"c": 20, "t": 21}, shares={"c": 1, "t": 1})
    found = check_arms(replace(arms, scheme="independent"))
    assert (found.finding, found.counts, found.clusters) == ("consistent", arms.clusters, True)
    assert "each cluster drawn on its own" in found.said


def test_planned_shares_alone_mean_each_unit_was_drawn_on_its_own():
    for counts in ({"c": 500, "t": 500}, {"c": 700, "t": 300}):
        arms = Arms(counts, shares={"c": 1, "t": 1})
        assert check_arms(arms) == check_arms(replace(arms, scheme="independent"))
    assert "each unit drawn on its own" in FAIR.said


def test_a_share_too_small_to_hold_is_refused():
    shares = Randomized(allocation={"c": 1e300, "t": 1e-300}).allocation
    with pytest.raises(IncrementError) as refused:
        check_arms(Arms({"c": 5, "t": 5}, shares=shares, scheme="independent"))
    assert (refused.value.code, refused.value.field) == ("out_of_range", "allocation")
