"""What every estimator owes the plan, whichever file it is in: what a test means for a cell.

A new entry of `_units.UNITS` whose module makes cells needs an example here.
"""

from dataclasses import replace
from typing import NamedTuple

import incr
import numpy as np
import polars as pl
import pytest
from incr import _units, compare
from incr.cells import Row, Test
from incr.reading import read, schema

SIDES = ("greater", "less")
RNG = np.random.default_rng(11)
TREATED = np.repeat([0, 1], 240)
Y = RNG.lognormal(2.0, 0.4, 480) * (1.0 + 0.09 * TREATED)
WIDTH = RNG.uniform(1.0, 3.0, 480)
TABLE = pl.DataFrame(
    {
        "arm": np.where(TREATED, "b", "a"),
        "shop": np.arange(480) // 6,
        "y": Y,
        "w": WIDTH,
        "before": Y * RNG.uniform(0.5, 1.5, 480),
        "few": np.arange(480) % 240 < np.where(TREATED, 40, 24),
        "plan": np.array(["free", "pro", "team"])[np.arange(480) % 3],
        "id": np.arange(480),
        "day": np.arange(480) % 48,
        "took": np.arange(480) % 10 < np.where(TREATED, 7, 1),
    }
)
MANY = pl.DataFrame(  # so many that no level below calls for the exact test
    {
        "arm": np.repeat(["a", "b"], 20_000),
        "often": np.tile(np.arange(20_000), 2) < np.repeat([10_000, 10_185], 20_000),
    }
)
# Eighty shops that run "a" and "b" in one of the two orders, for one cycle of two periods.
SHOPS = [
    (f"{shop:02d}", period, "ab"[(shop % 2) ^ period]) for shop in range(80) for period in (0, 1)
]
ORDERS = pl.DataFrame(SHOPS, schema=["unit", "period", "arm"], orient="row").with_columns(
    cycle=0, step=0, y=pl.Series(Y[:160]) + 0.6 * pl.col("arm").eq("b")
)
SCHEDULE = incr.switchback.Schedule(
    incr.switchback.Paired(shared=False, washout=0, observe=1), control="a"
)

MOVED = incr.Encouragement(uptake="took", exclusion="it says nothing else")


class Example(NamedTuple):
    """One metric that a unit serves, on data where its p-value is neither tiny nor large."""

    metric: object
    data: pl.DataFrame = TABLE
    sides: tuple[str, ...] = SIDES  # the one-sided tests it answers
    given: dict = {}  # what else the call declares
    at: int = 0  # which of the metric's cells, when there is more than one for an arm
    scale: str = "lift"  # the one whose ends its tests set
    no_error: dict = {}  # scale -> why its effect comes without a standard error


SET = {"lift": "its ends are those of a set of ratios, which no single error gives"}
COUNTS = {"lift": "its ends come from the counts themselves"}
NO_RATIO = {"lift": "the design gives no lift of this effect"}
NO_DIFF = {"diff": "a quantile is compared by its lift alone"}


def _chosen(method: str, **given: object) -> dict:
    """A call on units that chose their arm."""
    adjust = () if method == "unadjusted" else ("w", "plan")
    design = incr.Observational(adjust=adjust, method=method, **given)
    return {"design": design, "unit": "id"}


# By the word of `_units.UNITS` that serves them; the plain comparison is not one of those.
EXAMPLES = {
    "observational": {
        **{
            method: Example(incr.mean("y"), given=_chosen(method), no_error=SET)
            for method in ("iptw", "aipw", "dml")
        },
        "unadjusted": Example(incr.mean("y"), given=_chosen("unadjusted")),
        "clusters": Example(incr.mean("y"), given=_chosen("aipw", cluster="shop"), no_error=SET),
        "unadjusted, shared clusters": Example(
            incr.mean("y"), given=_chosen("unadjusted", cluster="day"), no_error=SET
        ),
    },
    "plain": {
        "mean": Example(incr.mean("y")),
        "ratio": Example(incr.ratio("y", "w", name="r")),
        "many conversions": Example(incr.conversion("often"), MANY),
        "few conversions": Example(incr.conversion("few"), no_error=COUNTS),
        "clusters": Example(
            incr.mean("y"), given={"design": incr.Randomized(cluster="shop")}, no_error=SET
        ),
    },
    "covariate": {
        "one number": Example(incr.mean("y", covariate="before")),
        "one number, a ratio": Example(incr.ratio("y", "w", covariate="before", name="r")),
        "several": Example(incr.mean("y", covariate=["before", "plan"])),
        "a category, a ratio": Example(incr.ratio("y", "w", covariate="plan", name="r")),
    },
    "switchback": {
        "paired orders": Example(
            incr.mean("y"),
            ORDERS,
            given={"design": SCHEDULE, "arm": None, "control": None},
            no_error=SET,
        ),
    },
    "encouragement": {
        "of assignment": Example(incr.mean("y"), given={"design": MOVED}),
        "on takers": Example(incr.mean("y"), given={"design": MOVED}, at=1, scale="diff"),
        "on takers, a covariate": Example(
            incr.mean("y", covariate="before"),
            given={"design": MOVED},
            at=1,
            scale="diff",
            no_error=NO_RATIO,
        ),
        "on takers, clusters": Example(
            incr.mean("y"),
            given={"design": replace(MOVED, cluster="shop")},
            at=1,
            scale="diff",
            no_error=NO_RATIO,
        ),
    },
    "quantile": {
        "median": Example(incr.quantile("y", 0.5, name="median"), sides=(), no_error=NO_DIFF)
    },
}
CASES = [(word, name) for word, examples in EXAMPLES.items() for name in examples]


def test_every_unit_that_makes_cells_has_an_example():
    """All but a statistic of your own, whose answer is the same under every test."""
    made = {word for word in _units.UNITS if _units.find(word, "cells")}
    assert made <= {*EXAMPLES, "custom"}


@pytest.fixture(scope="module", params=CASES, ids=" ".join)
def made(request):
    """An example, and the cell its estimator makes of it."""
    word, name = request.param
    example = EXAMPLES[word][name]
    given = {"arm": "arm", "control": "a"} | example.given
    spec = incr.Spec(metrics=[example.metric], **given)
    metric = spec.metrics[0]
    needs = _units.find(word, "needs")
    asks = {metric.name: needs(metric, spec, schema(example.data))} if needs else {}
    reading = (_units.find(word, "read") or read)(example.data, spec, asks)
    if word == "plain":
        return example, compare.cells(reading, metric)[example.at]
    return example, _units.require(word, "cells")(reading, metric, spec)[example.at]


@pytest.fixture
def made_of(made):
    return made[0]


@pytest.fixture
def cell(made):
    return made[1]


@pytest.fixture
def ends(made_of):
    """The ends of a row on the scale that shows its test."""

    def of(row: Row) -> tuple[float | None, float | None]:
        shown = getattr(row, made_of.scale)
        return shown.lower, shown.upper

    return of


def test_a_test_has_one_answer(cell, made_of):
    """A cell keeps what it searched for; that may not show in a later cut."""
    tests = [
        Test(level, side, use=use)
        for level in (0.1, 0.02)
        for side in ("two-sided", *made_of.sides)
        for use in ("alone", "member", "selected")
    ]
    first = [cell.cut(test) for test in tests]
    assert [cell.cut(test) for test in reversed(tests)] == first[::-1]


def test_a_level_is_the_chance_of_a_false_alarm(cell, made_of, ends):
    """The p-value is one number, the level at which the verdict turns, and so are the ends."""
    for side in ("two-sided", *made_of.sides):
        p = cell.cut(Test(0.05, side)).p_value
        if side != "less":
            assert 1e-4 < p < 0.2, "an example must be able to turn"
            looser, stricter = cell.cut(Test(1.2 * p, side)), cell.cut(Test(p / 1.2, side))
            assert (looser.rejected, stricter.rejected) == (True, False)
            assert ends(stricter)[0] < 0.0 < ends(looser)[0]
    wide, narrow = cell.cut(Test(0.01)), cell.cut(Test(0.1))
    nested = [ends(wide)[0], *ends(narrow), ends(wide)[1]]
    assert nested == sorted(set(nested))
    clustered = wide.clusters is not None
    for use in ("alone", "selected"):
        for side in ("two-sided", *made_of.sides):
            test = Test(0.04, side, use=use)
            row = cell.cut(test)
            shown = [effect for effect in (row.lift, row.diff) if effect]
            both = 1.0 - test.spent(clustered=clustered, tested=row.scale == "diff")
            for effect in shown:  # a single end is a bound of its own
                single = None in (effect.lower, effect.upper)
                assert effect.confidence == (1.0 - test.tail if single else both)


@pytest.mark.parametrize("word", ["observational", "custom"])
def test_what_no_unit_does_yet_is_refused_as_the_user_wrote_it(word):
    with pytest.raises(incr.Unsupported) as raised:
        _units.require(word, "solve")
    assert "incr." in raised.value.route


def test_a_one_sided_end_is_a_bound_at_the_whole_level(cell, made_of, ends):
    lower, upper = ends(cell.cut(Test(0.08)))
    if "greater" in made_of.sides:
        assert ends(cell.cut(Test(0.04, "greater")))[0] == pytest.approx(lower, rel=1e-9)
    if "less" in made_of.sides:
        assert ends(cell.cut(Test(0.04, "less")))[1] == pytest.approx(upper, rel=1e-9)


def test_a_selected_row_opens_the_end_it_was_not_tested_at(cell, made_of, ends):
    test = Test(0.03, use="selected")
    assert ends(cell.cut(test)) == ends(cell.cut(replace(test, use="alone")))
    for side in made_of.sides:
        alone, row = (ends(cell.cut(Test(0.03, side, use=use))) for use in ("alone", "selected"))
        kept, opened = (0, 1) if side == "greater" else (1, 0)
        assert row[kept] == alone[kept] != None  # noqa: E711
        assert row[opened] is None


def test_an_effect_has_its_standard_error_or_a_stated_reason(cell, made_of):
    """What `log_lift_se` and `diff_se` of a result are filled from."""
    row = cell.cut(Test(0.05))
    lacks = {name for name in ("lift", "diff") if not getattr(getattr(row, name), "se", None)}
    assert lacks == made_of.no_error.keys()


def test_a_look_has_no_standard_error():
    """Its ends come from a boundary that holds at every look, for the lift alone."""
    halves = incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent")
    given = {"arm": "arm", "control": "a", "unit": "id", "exposed": "id", "design": halves}
    plan = incr.Sequential(method="asymptotic", expected_units=600)
    row = incr.analyze(TABLE, metrics=[incr.mean("y")], sequential=plan, **given).rows[0]
    assert row.lift_lower < row.lift < row.lift_upper
    assert (row.log_lift_se, row.diff, row.diff_se, row.se) == (None,) * 4
