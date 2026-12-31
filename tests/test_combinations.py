"""Every two options together, on one small table: an answer that keeps both, or a refusal that says
what to write. An option that no list of the package has yet fails the first test.
"""

import inspect
import math
import random
from collections.abc import Mapping
from dataclasses import fields, replace
from datetime import date, timedelta
from functools import cache, partial
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import ibis
import numpy as np
import polars as pl
import pytest

import increment as incr
from increment import bayes, design, errors, metrics
from increment import spec as specs
from increment.metrics import KINDS
from increment.switchback.declare import LAWS

from .warehouse_support import connect

# The data: units in two arms, their days, and the same as events in a warehouse


def _units(n: int = 240) -> pl.DataFrame:
    rng = np.random.default_rng(11)
    at, past = np.arange(n), rng.gamma(4.0, 2.0, n)
    treated = at % 2 == 1
    return pl.DataFrame(
        {
            "user": at,
            "arm": np.where(treated, "t", "c"),
            "store": at // 6 * 2 + treated,
            "country": np.array(["br", "us"])[at // 2 % 2],
            "since": [date(2025, 1, 1) + timedelta(int(day)) for day in at // 2 % 4],
            "y": past + rng.gamma(4.0, 1.0, n) + treated,
            "w": rng.uniform(1.0, 3.0, n),
            "hit": rng.random(n) < 0.3 + 0.2 * treated,
            "took": rng.random(n) < 0.1 + 0.6 * treated,
            "past": past,
            "older": rng.normal(5.0, 1.0, n),
            "plan": np.array(["free", "pro", "team"])[rng.integers(0, 3, n)],
        }
    ).with_columns(
        gap=pl.when(pl.col("user") % 9 > 1).then("older"),
        hole=pl.when(pl.col("user") % 11 > 1).then("y"),
        lapse=pl.when(pl.col("user") % 11 > 1).then(pl.col("hit").cast(int)),
        rare=pl.when(pl.col("user") > 1).then("older"),
        moved=pl.col("older") + 3 * (pl.col("arm") == "t"),
    )


UNITS = _units()
SHARE = 1 + pl.col("at") % 3  # of a unit's total that a day has
DAYS = (
    UNITS.join(pl.DataFrame({"at": range(10)}), how="cross")
    .with_columns(day=pl.lit(date(2025, 1, 1)) + pl.duration(days="at"))
    .filter(pl.col("day") >= pl.col("since"))
    .with_columns(
        *(pl.col(name) * SHARE / SHARE.sum().over("user") for name in ("y", "w", "hole")),
        *(pl.col(name) & (pl.col("at") % 4 == pl.col("user") % 4) for name in ("hit", "took")),
    )
    .drop("at")
)
LAW = LAWS["paired"](shared=False, washout=0, observe=2)
SCHEDULE = incr.switchback.draw(LAW, units=[*range(12)], cycles=10, seed=3, control="c")


def _steps(schedule: incr.switchback.Schedule) -> pl.DataFrame:
    steps = schedule.to_frame("polars").join(pl.DataFrame({"step": [0, 1]}), how="cross")
    values = UNITS.sample(len(steps), with_replacement=True, seed=1).drop("arm")
    held = pl.concat([steps, values], how="horizontal")
    return held.with_columns(forecast_at=-1, assigned_at=0)


STEPS = _steps(SCHEDULE)


def _credit() -> pl.DataFrame:
    """Two rows per user, one for each ranker, with whole counts in `y` and `hole`: a mean of
    them has an answer, and `cap=` and `floor=` move some of them.
    """
    rng = np.random.default_rng(23)
    rows = UNITS.drop("arm", "y", "hole", "hit", "lapse").join(
        pl.DataFrame({"arm": ["c", "t"]}), how="cross"
    )
    treated = (rows["arm"] == "t").to_numpy()
    rate, chance = np.where(treated, 6.5, 4.0), 0.3 + 0.2 * treated
    rows = rows.with_columns(
        y=pl.Series(rng.poisson(rate)),
        raw=pl.Series(rng.poisson(rate)),
        hit=pl.Series(rng.random(len(rows)) < chance),
    )
    return rows.with_columns(
        hole=pl.when(pl.col("user") % 11 > 1).then("raw"),
        lapse=pl.when(pl.col("user") % 11 > 1).then(pl.col("hit").cast(int)),
    ).drop("raw")


CREDIT = _credit()


# The options, by where a user writes them


def mean_gain(treatment, control):
    return {"estimate": treatment.mean() - control.mean()}


def counted(units, control):
    return {"t": {"estimate": float(len(units["value"]))}}


HALVES = {"c": 1, "t": 1}
MOVED = {"uptake": "took", "exclusion": "it changes nothing else"}
LOOKS = {
    "exact": incr.Sequential(method="exact"),
    "asymptotic": incr.Sequential(method="asymptotic", expected_units=300),
}
PRIORS = {
    "Normal": bayes.Normal(0.0, 0.1),
    "StudentT": bayes.StudentT(4, 0.1),
    "Mixture": bayes.Mixture([0.5, 0.5], [0.0, 0.0], [0.05, 0.3]),
}
SECOND = {  # the option of a metric's function or of a spec that needs another beside it
    "guardrail": {"better": "higher"},
    "primary": {"better": "higher"},
    "margin_lift": {"better": "higher"},
    "margin_diff": {"better": "higher"},
}


INDEX = incr.surrogate.fit(UNITS, outcome="y", short_term=["w", "older"])
GAPPY = incr.surrogate.fit(UNITS, outcome="past", short_term=["hole", "w"], missing="skip")


def options() -> dict[str, dict]:
    """Each by its name: keywords for the metric, the call and the design, the last two perhaps
    with the function or class they are of. The words come from the package's own lists.
    """
    found = {kind: {"kind": kind} for kind in KINDS if kind != "mean"}
    metric = {f"role={word}": {"role": word, **SECOND.get(word, {})} for word in metrics.ROLES}
    metric["role=guardrail"]["margin_lift"] = 0.1
    metric |= {f"better={word}": {"better": word} for word in metrics.BETTER}
    metric |= {f"missing={word}": {"missing": word} for word in metrics.MISSING}
    metric |= {"name": {"name": "another"}, "description": {"description": "what it measures"}}
    metric |= {"cap": {"cap": 7.0}, "floor": {"floor": 6.0}}
    metric |= {"days": {"days": 3}, "method": {"method": "exact"}, "takes": {"takes": "units"}}
    metric["band"] = {"band": (1, 4)}
    metric |= {f"prior={word}": {"prior": prior} for word, prior in PRIORS.items()}
    metric |= {"prior on diff": {"prior": bayes.Normal(0.0, 1.0, on="diff")}}
    metric |= {name: {name: 0.2, **SECOND[name]} for name in ("margin_lift", "margin_diff")}
    metric |= {"covariate": {"covariate": "past"}, "category": {"covariate": "plan"}}
    metric |= {"covariates": {"covariate": ["past", "older"]}}
    metric |= {
        f"covariate_missing={word}": {
            "covariate": "past" if word == "refuse" else "gap",
            "covariate_missing": word,
        }
        for word in metrics.COVARIATE_MISSING
    }
    metric["a rare gap"] = {"covariate": "rare", "covariate_missing": "indicator"}
    metric |= {"moved": {"covariate": "moved"}, "moved, of two": {"covariate": ["past", "moved"]}}
    found |= {name: {"metric": given} for name, given in metric.items()}

    call = {"by": {"by": "country"}, "date": {"date": "day"}, "unit": {"unit": "user"}}
    call |= {"exposed": {"exposed": "since"}, "alpha": {"alpha": 0.2}, "fdr": {"fdr": 0.2}}
    call |= {f"trend={word}": {"trend": word} for word in specs.TRENDS}
    call |= {f"alternative={word}": {"alternative": word} for word in errors.ALTERNATIVES}
    call |= {
        f"segment_correction={word}": {"by": "country", "segment_correction": word}
        for word in specs.CORRECTIONS
    }
    call |= {"segment_fdr": {"by": "country", "segment_fdr": 0.2}}
    found |= {name: {"call": given} for name, given in call.items()}
    for word, looks in LOOKS.items():
        found[f"looks={word}"] = {"call": {"sequential": looks}, "with": {"allocation": HALVES}}

    found |= {f"scheme={word}": {"with": {"scheme": word}} for word in design.SCHEMES}
    found |= {
        "allocation": {"with": {"allocation": HALVES}},
        "cluster": {"with": {"cluster": "store"}},
    }
    encouraged = incr.Encouragement
    found["encouragement"] = {"design": encouraged, "with": {"uptake": "took"}}
    found["on takers"] = {"design": encouraged, "with": MOVED}
    found["uptake_days"] = {"design": encouraged, "with": {**MOVED, "uptake_days": 3}}
    for word in design.ADJUSTMENTS:
        given = {} if word == "unadjusted" else {"adjust": ["past", "country"]}
        found[word] = {"design": incr.Observational, "with": {"method": word, **given}}
    found["trim"] = {"design": incr.Observational, "with": {"adjust": ["past"], "trim": True}}
    found["interleaved"] = {"design": incr.Interleaved}
    found["switchback"] = {"design": SCHEDULE}
    return found


OPTIONS = options()


def together(*names: str) -> dict | None:
    """The options as one; None when they give one keyword two values, which nobody can write."""
    found = {"metric": {}, "call": {}, "with": {}}
    for name in names:
        for place, given in OPTIONS[name].items():
            if isinstance(given, Mapping):
                if any(found[place].get(one, value) != value for one, value in given.items()):
                    return None
                found[place] |= given
            elif found.setdefault(place, given) is not given:
                return None
    own = found.get("design", incr.Randomized)
    if found["with"].keys() - {one.name for one in fields(own)} or (
        own is SCHEDULE and found["with"]
    ):
        return None
    return found


@cache
def data_of(shape: str) -> pl.DataFrame:
    return {"units": UNITS, "days": DAYS, "steps": STEPS, "credit": CREDIT}[shape]


def written(found: dict) -> tuple[str, dict]:
    """The shape of the table a user would have, and the keywords of `analyze` for it."""
    kind, given, call = found.get("kind", "mean"), found["metric"], dict(found["call"])
    own = found.get("design", incr.Randomized)
    gaps = given.get("missing", "refuse") != "refuse"
    binary = kind in ("conversion", "retention")
    first = ("lapse" if gaps else "hit") if binary else ("hole" if gaps else "y")
    columns = {"ratio": (first, "w"), "quantile": (first, 0.5)}
    columns["custom"] = (first, counted if "takes" in given else mean_gain)
    columns["long_term"] = (GAPPY if gaps else INDEX,)
    # On a table by day the long-term row needs its window, as it needs unit= and exposed=.
    if kind == "long_term" and "date" in call:
        given = {"days": 7} | given
    if kind == "retention":
        given = {"band": (2, 4)} | given
    call["design"] = own if own is SCHEDULE else own(**found["with"])
    call["metrics"] = [KINDS[kind](*columns.get(kind, (first,)), **given)]
    if own is SCHEDULE:
        return "steps", call
    call |= {"arm": "arm", "control": "c"}
    if own is incr.Interleaved:  # one row per user and ranker, the shape it reads
        call["unit"] = "user"
        return "credit", call
    if "sequential" in call and "by" in call:  # a plan names its segments before the first look
        call["sequential"] = replace(call["sequential"], segments={"country": ["br", "us"]})
    by_day = "trend" in call or "date" in call or "days" in given or "band" in given
    if by_day or "sequential" in call or "uptake_days" in found["with"]:
        call |= {"unit": "user", "exposed": "since"}
    if own is incr.Observational:
        call["unit"] = "user"
    if by_day or "uptake_days" in found["with"]:
        call["date"] = "day"
    return ("days" if "date" in call else "units"), call


# What an answer must keep


def kept(result: incr.Result, spec: incr.Spec) -> list[str]:
    """The options that a result does not show, though it could not answer them otherwise."""
    (metric,), rows = spec.metrics, [row for row in result.rows if row.metric is not None]
    shown = {
        "the spec": result.spec == spec,
        "the metric": {row.metric for row in rows} == {metric.name},
        "role": all(row.role == metric.role for row in rows),
        "by": spec.by is None or {row.segment for row in rows} >= {"br", "us"},
        "trend": spec.trend is None or None not in {row.date for row in rows},
        "sequential": (spec.sequential is None) == (result.look is None),
        "prior": metric.prior is None or all("posterior_scale" in row.extra for row in rows),
        "a reason": all(row.effect is not None or row.reason for row in rows),
    }
    if getattr(spec.design, "cluster", None) and metric.kind != "custom":
        shown["cluster"] = all(row.clusters_control or row.reason for row in rows)
    if spec.alternative != "two-sided" and metric.margin_lift is metric.margin_diff is None:
        tested = [row for row in rows if row.alternative is not None and row.estimand != "late"]
        shown["alternative"] = all(row.alternative == spec.alternative for row in tested)
    return [name for name, there in shown.items() if not there]


# Refusals that mean the table does not fit the call: here it always does.
MISFIT = {"unknown_column", "missing_values", "not_numeric", "duplicate_units", "varying_unit"}
MISFIT |= {"stale_artifact", "unreadable", "unknown_control", "missing_option"}


def answer(ask, call: dict) -> tuple[incr.Result | None, str | None]:
    """The result, or what is wrong; neither for a refusal that says what to write."""
    try:
        spec = incr.Spec(**call)
        result = ask(call)
    except incr.IncrementError as refused:
        said = refused.route and refused.code in errors.CODES and refused.code not in MISFIT
        return None, None if said else repr(refused)
    except Exception as broken:
        return None, f"{type(broken).__name__}: {broken}"
    lost = kept(result, spec)
    return result, f"the answer does not show {', '.join(lost)}" if lost else None


def apart(one: incr.Result, other: incr.Result) -> list[str]:
    """Where two sources of the same data give other rows or numbers."""
    names = ("effect", "effect_lower", "effect_upper", "p_value", "control", "n_control")
    rows, others = ({row[:3]: row[3] for row in map(keyed, held.rows)} for held in (one, other))
    if rows.keys() != others.keys():
        return ["rows"]
    pairs = [
        (name, getattr(rows[key], name), getattr(others[key], name))
        for key in rows
        for name in names
    ]
    return [
        f"{name} {a} {b}"
        for name, a, b in pairs
        if (a is None) != (b is None)
        or not math.isclose(a or 0.0, b or 0.0, rel_tol=1e-6, abs_tol=1e-9)
    ]


def keyed(row) -> tuple:
    return row.segment, row.date, row.estimand, row


@cache
def asked(ask, names: tuple[str, ...]) -> tuple[incr.Result | None, str | None]:
    """`answer` to some options; `ask` takes the shape of the table and the keywords."""
    joined = together(*names)
    if joined is None:
        return None, None
    try:
        shape, call = written(joined)
    except incr.IncrementError as refused:  # by the metric or the design alone
        return None, None if refused.route else repr(refused)
    return answer(partial(ask, shape), call)


def faults(ask, tuples, beside=None) -> list[str]:
    """What is wrong with the answers to these options; with `beside`, another way to ask the same
    data, also where that gives other numbers.
    """
    found = []
    for names in tuples:
        result, wrong = asked(ask, names)
        other, _ = asked(beside, names) if beside and result and not wrong else (None, None)
        if other is not None and (differ := apart(result, other)):
            wrong = f"the other source gives another {differ[0]}"
        found += [f"{names}: {wrong}"] if wrong else []
    return found


def of_table(shape: str, call: dict) -> incr.Result:
    return incr.analyze(data_of(shape), **call)


def of_summary(shape: str, call: dict) -> incr.Result:
    return incr.analyze(loaded(incr.summarize(data_of(shape), **call)), **call)


def loaded(summary: incr.Summary) -> incr.Summary:
    """The summary as its own file gives it back: that it loads is no question of the options."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "saved"
        summary.save(path)
        try:
            found = incr.load(path)
        except errors.IncrementError as refused:
            raise AssertionError(f"its own file does not load: {refused}") from refused
    assert found == summary
    return found


def of_days(shape: str, call: dict) -> incr.Result:
    """What a log with events holds, as a table of days."""
    rows = {"unit": "user", "exposed": "since", "date": "day"}
    return incr.analyze(data_of("steps" if shape == "steps" else "days"), **call | rows)


@pytest.fixture(scope="module")
def warehouse():
    """Asks the same of the tables where they are stored, and of a log with its events."""
    con = connect()
    for shape in ("units", "days", "steps", "credit"):
        con.create_table(shape, data_of(shape))
    moment = pl.col("since").cast(pl.Datetime) + pl.duration(hours=9)
    con.create_table("log", UNITS.select("user", "arm", "store", "country", "plan", since=moment))
    later = pl.col("day").cast(pl.Datetime) + pl.duration(hours=15)
    con.create_table(
        "events", DAYS.select("user", "y", "w", "hole", "hit", "lapse", "took", at=later)
    )
    earlier = moment - pl.duration(days=1)
    con.create_table(
        "before", UNITS.select("user", "past", "older", "gap", "rare", "moved", at=earlier)
    )
    events, before = (
        incr.measure.Events(con.table(one), time="at") for one in ("events", "before")
    )
    measures = {name: incr.measure.total(events, name) for name in ("y", "w")}
    measures |= {
        name: incr.measure.total(before, name, pre_days=7) for name in ("past", "older", "moved")
    }
    measures |= {
        name: incr.measure.occurred(events, where=ibis._[name]) for name in ("hit", "took")
    }
    measures |= {
        name: incr.measure.max(events, name, missing="skip", no_rows="missing")
        for name in ("hole", "lapse")
    }
    measures |= {
        name: incr.measure.max(before, name, pre_days=7, missing="skip", no_rows="missing")
        for name in ("gap", "rare")
    }
    log = incr.Exposures(
        con.table("log"),
        unit="user",
        arm="arm",
        exposed="since",
        start="2025-01-01",
        end="2025-01-04",
        observed_through="2025-01-10",
        measures=measures,
    )

    def written_out(source: str, shape: str, call: dict) -> pl.DataFrame:
        """What the statement of `incr.warehouse.sql` gives."""
        data = con.table(shape) if source == "stored" else log
        return con.sql(incr.warehouse.sql(data, incr.Spec(**call))).to_polars()

    def stored(shape: str, call: dict) -> incr.Result:
        return incr.analyze(con.table(shape), **call)

    def logged(shape: str, call: dict) -> incr.Result:
        """The log names these columns itself; a spec that names them too serves both."""
        return incr.analyze(log, **call)

    def sources(shape: str) -> tuple[object, ...]:
        return con.table(shape), log

    yield {"stored": stored, "logged": logged, "written out": written_out, "sources": sources}
    con.disconnect()


PAIRS = [*combinations(OPTIONS, 2)]
DRAW = random.Random(5)
TRIPLES = [tuple(sorted(DRAW.sample([*OPTIONS], 3), key=[*OPTIONS].index)) for _ in range(4000)]
STATEMENTS = (  # the options that change what a warehouse is asked
    *("ratio", "conversion", "custom", "by", "date", "cluster", "missing=skip", "covariate"),
    *("covariates", "category", "covariate_missing=mean", "encouragement", "on takers", "aipw"),
    *("looks=asymptotic", *(f"trend={word}" for word in specs.TRENDS)),
    "long_term",
)
KIND = {"method": "conversion", "looks=exact": "conversion", "takes": "custom"}  # of its metric


def test_every_option_the_package_has_is_among_these():
    given = {"metric": set(), "call": set(), "with": set()}
    for option in OPTIONS.values():
        for place, keywords in given.items():
            keywords.update(option.get(place, {}))
    of_metric = {name for make in KINDS.values() for name in inspect.signature(make).parameters}
    always = {"column", "numerator", "denominator", "q", "fn", "others", "index"}
    assert of_metric - always == given["metric"]
    assert set(specs.KEYWORDS) - {"metrics", "arm", "control", "design"} == given["call"]
    assert {type(prior).__name__ for prior in PRIORS.values()} == bayes.SHAPES.keys()
    designs = {option["design"].kind for option in OPTIONS.values() if "design" in option}
    assert designs | {"randomized", "sequential"} == specs.VALUES.keys() | {"switchback"}


@pytest.mark.parametrize("name", OPTIONS)
def test_an_option_alone_is_answered(name):
    result, wrong = asked(of_table, tuple(filter(None, [KIND.get(name), name])))
    assert result is not None and result.rows and not wrong


def test_two_options_of_a_table_are_answered_or_refused():
    assert not faults(of_table, PAIRS)


def test_two_options_of_a_summary_are_answered_as_the_table_or_refused():
    assert not faults(of_summary, PAIRS, of_table)


@cache
def answers() -> list[incr.Result]:
    """Those to every pair, and to the laws of a switchback that differ in what they show."""
    results = [asked(ask, names)[0] for ask in (of_table, of_summary) for names in PAIRS]
    for law, chance, shared in (("coin", 0.5, True), ("coin", 0.2, False), ("paired", None, True)):
        given = {} if chance is None else {"probability": chance}
        drawn = LAWS[law](shared=shared, washout=0, observe=2, **given)
        drawn = incr.switchback.draw(drawn, units=[*range(12)], cycles=9, seed=3, control="c")
        results.append(incr.analyze(_steps(drawn), design=drawn, metrics=[incr.mean("y")]))
    return [result for result in results if result]


def shapes(results) -> dict[str, set[tuple[str, ...]]]:
    """The names of a note's details, by its code: a reader looks them up without asking first."""
    found = {}
    for note in (note for result in results for note in result.notes):
        found.setdefault(note.code, set()).add(tuple(note.details))
    return found


def test_every_note_of_a_code_has_the_same_details():
    found = shapes(answers())
    assert {"covariate_filled", "covariate_gap_filled", "covariate_imbalance"} < found.keys()
    assert {"approximate_t", "units_left_out", "values_limited"} < found.keys()
    assert not {code: kinds for code, kinds in found.items() if len(kinds) > 1}


def test_every_word_of_these_answers_is_explained():
    """The columns, also those a feature adds, and what stands in them for a person to read."""
    words = set()
    for result in answers():
        words |= {*result.columns("full"), *result.decision.reasons, result.decision.verdict}
        words |= {result.sample_ratio.finding, result.sample_ratio.reason}
        words |= {note.code for note in result.notes}
        for row in result.rows:
            words |= {row.reason, row.finding, row.method, row.role, row.alternative, row.scale}
            words |= {
                row.estimand,
                *(row.extra[one] for one in row.extra if one.endswith("_reason")),
            }
    assert {"posterior_reason", "windows_control", "margin_needs_on_diff"} < words
    unknown = {word for word in words - {None} if not _is_explained(word)}
    assert not unknown


def _is_explained(word: str) -> bool:
    try:
        return bool(incr.explain(word))
    except incr.InvalidArgument:
        return False


def silent(own: str, other: str) -> bool:
    """Whether an option rightly changes nothing beside another."""
    asked_for = [written(together(*names)) for names in ((other,), (own, other))]
    # Two that hold anyway: these days add up to the units, and segments are selected by "fdr".
    if asked_for[0] == asked_for[1] or own in ("date", "segment_correction=fdr"):
        return True
    if own.startswith("better="):  # which shows in findings alone
        return True
    if other == "custom" and own.startswith(("alpha", "alternative=")):
        return True  # a statistic of your own chooses its test itself
    return own.startswith("alternative=") and "margin" in str(OPTIONS[other])  # which has a side


def test_an_option_that_changes_the_answer_does_so_beside_any_other():
    def shown(*names: str) -> str | None:
        result, _ = asked(of_table, names)
        return result and repr((result.rows, result.decision, result.sample_ratio))

    plain, dropped = shown(), []
    for pair in PAIRS:
        both = shown(*pair)
        for own, other in (pair, pair[::-1]):
            alone, without = shown(own), shown(other)
            if both and both == without and alone not in (None, plain) and not silent(own, other):
                dropped.append((own, other))
    assert not dropped


@pytest.mark.integration
@pytest.mark.parametrize(("place", "beside"), [("stored", of_table), ("logged", of_days)])
def test_two_options_in_a_warehouse_are_answered_as_the_table_or_refused(place, beside, warehouse):
    assert not faults(warehouse[place], combinations(STATEMENTS, 2), beside)


@pytest.mark.integration
def test_a_summary_of_two_options_in_a_warehouse_loads(warehouse):
    count = 0
    for names, which in product(combinations(STATEMENTS, 2), (0, 1)):
        if (found := together(*names)) is None:
            continue
        try:
            shape, call = written(found)
            summary = incr.summarize(warehouse["sources"](shape)[which], **call)
        except errors.IncrementError:
            continue
        loaded(summary)
        count += 1
    assert count > 50


@pytest.mark.integration
@pytest.mark.parametrize(("place", "beside"), [("stored", of_table), ("logged", of_days)])
def test_a_note_from_a_warehouse_has_the_details_of_its_code(place, beside, warehouse):
    pairs = [*combinations(STATEMENTS, 2)]
    results = [asked(ask, names)[0] for ask in (warehouse[place], beside) for names in pairs]
    found = shapes(filter(None, results))
    assert found and not {code: kinds for code, kinds in found.items() if len(kinds) > 1}


@pytest.mark.slow
def test_three_options_are_answered_or_refused():
    assert not faults(of_table, TRIPLES) + faults(of_summary, TRIPLES[:2000], of_table)


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize(("place", "beside"), [("stored", of_table), ("logged", of_days)])
def test_three_options_in_a_warehouse_are_answered_or_refused(place, beside, warehouse):
    assert not faults(warehouse[place], TRIPLES[:300], beside)


@pytest.mark.integration
@pytest.mark.parametrize("source", ["stored", "logged"])
def test_every_analysis_of_a_warehouse_shows_its_statement(source, warehouse):
    """Whatever the design and the metric: where there is an answer there is SQL, and it runs."""
    written_out, seen = warehouse["written out"], set()
    for name in OPTIONS:
        joined = together(*filter(None, [KIND.get(name), name]))
        shape, call = written(joined)
        if source == "logged" and shape != "units":
            continue
        result, _ = answer(partial(warehouse[source], shape), call)
        if result is not None:
            assert len(written_out(source, shape, call)) > 0, name
            seen.add(call["design"].kind)
    kinds = {"randomized", "encouragement", "observational"}
    assert seen == kinds | ({"switchback", "interleaved"} if source == "stored" else set())
