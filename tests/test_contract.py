"""What users and other files rely on in the declarations, the refusals, moments and numerics."""

import copy
import itertools
import json
import math
import pickle
import random
import re
import sys
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from fractions import Fraction
from types import ModuleType
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

import increment as incr
from increment import (
    Encouragement,
    Observational,
    Randomized,
    Sequential,
    Spec,
    _units,
    conversion,
    custom,
    mean,
    moments,
    numerics,
    quantile,
    ratio,
    retention,
)
from increment.cells import Test
from increment.design import in_order, label
from increment.errors import CODES, check_alpha, check_number, hidden, refuse
from increment.metrics import as_call

HALVES = {"control": 0.5, "treatment": 0.5}
DRAWN = Randomized(allocation=HALVES)  # shares alone: each unit drawn on its own
EXACT = Sequential(method="exact")
GUARD = {"role": "guardrail", "better": "lower", "margin_diff": 0.01}


@dataclass(frozen=True)
class Toy:
    """A value of a unit, as a schedule or a prior is: a kind, what it declares, and plain data."""

    size: int = 1
    kind = "toy"
    declares = {"arm": "arm", "control": "off", "unit": "store"}

    def to_dict(self):
        return {"size": self.size}


@pytest.fixture
def toy(monkeypatch):
    """The unit behind Toy: it reads its values back, and refuses a call split by segment."""
    unit = ModuleType("toy_unit")
    unit.load = lambda saved: Toy(saved["size"])
    unit.check = lambda spec: (
        spec.by and refuse("unsupported", field="by", value=spec.by, route="the call without by=")
    )
    monkeypatch.setitem(sys.modules, "toy_unit", unit)
    monkeypatch.setitem(_units.UNITS, "toy", "toy_unit")


def names(**given):
    """The columns of a declaration, as `analyze` asks for them."""
    return Spec(**given).names()


def from_data(**given):
    """The same, for data that names its own columns."""
    return Spec(**given).names({"arm": "variant", "unit": "user", "exposed": "at", "date": "day"})


def to_dict(**given):
    return Spec(**given).to_dict()


def spec(*metrics, **given):
    return Spec(metrics=list(metrics) or [mean("y")], **given)


Y, X = mean("y"), mean("y", covariate="x")
CLUSTERS = Randomized(cluster="store")
FDR = {"by": "c", "segment_correction": "fdr"}
WHERE = {"metrics": [mean("y", days=7)], "arm": "a", "control": "c", "date": "d", "unit": "u"}
LOOKS = {
    "metrics": [conversion("y")],
    "arm": "a",
    "control": "control",
    "sequential": EXACT,
    "design": DRAWN,
}
UP = mean("y", role="primary", better="higher")
DOWN = mean("w", role="primary", better="lower")
NO_WORSE = mean("z", role="primary", better="lower", margin_lift=0.02)

# What is refused: code, field, value, the function and its keywords; then what to write for a
# `<...>` of the route, where 0.5 will not do.
REFUSALS = [
    ("invalid_option", "column", "<int>", mean, {"column": 5}),
    ("invalid_option", "description", " ", mean, {"column": "y", "description": " "}),
    ("invalid_option", "description", "<int>", mean, {"column": "y", "description": 5}),
    ("invalid_option", "covariate", "x", mean, {"column": "y", "covariate": ["x", "x"]}),
    ("invalid_option", "covariate", [], mean, {"column": "y", "covariate": []}),
    ("invalid_option", "covariate", "<list>", mean, {"column": "y", "covariate": ["x", "x", [1]]}),
    ("conflicting_option", "covariate", "y", mean, {"column": "y", "covariate": "y"}),
    (
        *("conflicting_option", "covariate", "w"),
        *(ratio, {"numerator": "y", "denominator": "w", "covariate": ["x", "w"]}),
    ),
    ("invalid_option", "missing", "drop", mean, {"column": "y", "missing": "drop"}),
    (
        *("conflicting_option", "covariate_missing", "zero"),
        *(mean, {"column": "y", "covariate_missing": "zero"}),
    ),
    ("conflicting_option", "floor", 5, mean, {"column": "y", "cap": 5, "floor": 5}),
    ("out_of_range", "cap", math.inf, mean, {"column": "y", "cap": math.inf}),
    ("out_of_range", "days", 0, mean, {"column": "y", "days": 0}),
    ("conflicting_option", "band", (7, 14), mean, {"column": "y", "days": 7, "band": (7, 14)}),
    ("unsupported", "band", (7, 14), conversion, {"column": "y", "band": (7, 14)}),
    ("unsupported", "band", (0, 7), conversion, {"column": "y", "band": (0, 7)}),
    ("unsupported", "band", 0, conversion, {"column": "y", "band": 0}),
    ("unsupported", "band", (7, 7), conversion, {"column": "y", "band": (7, 7)}),
    ("unsupported", "band", None, conversion, {"column": "y", "band": None}),
    ("invalid_option", "band", 7, retention, {"column": "y", "band": (7, 7)}),
    ("invalid_option", "band", None, retention, {"column": "y", "band": None}),
    ("out_of_range", "q", 1, quantile, {"column": "y", "q": 1}),
    ("invalid_option", "prior", 0.1, mean, {"column": "y", "prior": 0.1}, "Toy()"),
    ("invalid_option", "prior", 0.1, quantile, {"column": "y", "q": 0.9, "prior": 0.1}, "Toy()"),
    ("invalid_option", "prior", "<type>", mean, {"column": "y", "prior": Toy}, "Toy()"),
    ("invalid_option", "fn", "mean", custom, {"column": "y", "fn": "mean"}, "max"),
    (
        *("missing_option", "better", None),
        *(mean, {"column": "y", "role": "guardrail", "margin_diff": 1}),
    ),
    ("missing_option", "better", None, mean, {"column": "y", "margin_diff": 0.1}),
    ("missing_option", "margin_lift", None, mean, {"column": "y", "role": "guardrail"}),
    (
        *("unsupported", "margin_lift", 0.1),
        *(custom, {"column": "y", "fn": max, "margin_lift": 0.1}),
    ),
    (
        *("missing_option", "margin_lift", None),
        *(mean, {"column": "y", "role": "guardrail", "better": "lower"}),
    ),
    ("conflicting_option", "margin_lift", 0.1, mean, {"column": "y", "margin_lift": 0.1, **GUARD}),
    (
        *("out_of_range", "margin_lift", 1.0),
        *(mean, {"column": "y", "role": "guardrail", "better": "higher", "margin_lift": 1.0}),
    ),
    ("unsupported", "covariate", "x", quantile, {"column": "y", "q": 0.9, "covariate": "x"}),
    ("unsupported", "margin_diff", 0.01, quantile, {"column": "y", "q": 0.9, **GUARD}),
    ("unsupported", "days", 7, quantile, {"column": "y", "q": 0.9, "days": 7}),
    ("unsupported", "role", "guardrail", quantile, {"column": "y", "q": 0.9, "role": "guardrail"}),
    ("unsupported", "cap", 5, ratio, {"numerator": "y", "denominator": "w", "cap": 5}),
    ("unsupported", "role", "primary", custom, {"column": "y", "fn": max, "role": "primary"}),
    (
        *("unsupported", "covariate", "x"),
        *(retention, {"column": "y", "band": 7, "method": "exact", "covariate": "x"}),
    ),
    ("invalid_option", "colour", 1, mean, {"column": "y", "colour": 1}),
    (
        *("invalid_option", "upper_percentile", 0.95),
        *(mean, {"column": "y", "upper_percentile": 0.95}),
    ),
    ("invalid_option", "allocation", "<dict>", Randomized, {"allocation": {True: 1, "true": 1}}),
    ("out_of_range", "allocation", 0, Randomized, {"allocation": {"a": 0, "b": 1}}),
    ("invalid_option", "uptake", " ", Encouragement, {"uptake": " "}),
    ("invalid_option", "adjust", "age", Observational, {"adjust": "age"}),
    ("invalid_option", "adjust", "<list>", Observational, {"adjust": ["age", 5]}),
    ("out_of_range", "min_overlap", 0.5, Observational, {"adjust": ["age"], "min_overlap": 0.5}),
    ("out_of_range", "max_imbalance", -1, Observational, {"adjust": ["age"], "max_imbalance": -1}),
    ("conflicting_option", "folds", 5, Observational, {"adjust": ["age"], "folds": 5}),
    (
        *("conflicting_option", "missing", "pattern"),
        *(Observational, {"adjust": ["age"], "missing": "pattern", "method": "aipw"}),
    ),
    (
        *("missing_option", "propensity", None),
        *(Observational, {"adjust": ["age"], "missing": "model", "method": "dml"}, "max"),
    ),
    (
        *("unsupported", "propensity", "<builtin_function_or_method>"),
        *(to_dict, {"design": Observational(adjust=["age"], propensity=max)}),
    ),
    ("invalid_option", "takes", "all", custom, {"column": "y", "fn": max, "takes": "all"}),
    ("invalid_option", "method", "fast", conversion, {"column": "y", "method": "fast"}),
    (
        *("invalid_option", "missing", "drop"),
        *(Observational, {"adjust": ["age"], "missing": "drop", "propensity": max}),
    ),
    ("invalid_option", "one_sided", "yes", Encouragement, {"uptake": "d", "one_sided": "yes"}),
    (
        *("invalid_option", "segment_correction", "holm"),
        *(Spec, {"by": "country", "segment_correction": "holm"}),
    ),
    (
        *("invalid_option", "segments", "country"),
        *(Sequential, {"method": "exact", "segments": {"country": "us"}}),
    ),
    (
        *("conflicting_option", "expected_units", 9),
        *(Sequential, {"method": "exact", "expected_units": 9}),
    ),
    (
        *("out_of_range", "expected_units", 1),
        *(Sequential, {"method": "asymptotic", "expected_units": 1}),
    ),
    ("out_of_range", "alpha", 1.0, Spec, {"alpha": 1.0}),
    ("invalid_option", "design", "blocked", Spec, {"design": "blocked"}),
    ("invalid_option", "design", "<type>", Spec, {"design": Randomized, "control": "c"}),
    ("conflicting_option", "unit", "id", Spec, {"design": Toy(), "unit": "id"}),
    ("unknown_control", "control", "ctrl", Spec, {"design": DRAWN, "control": "ctrl"}),
    ("invalid_option", "metrics", "spend", Spec, {"metrics": ["spend"]}),
    ("invalid_option", "metrics", "spend", Spec, {"metrics": "spend"}),
    ("invalid_option", "metrics", [], Spec, {"metrics": []}),
    ("invalid_option", "by", "<list>", Spec, {"by": ["country", "plan"]}),
    ("invalid_option", "by", [1, 2], Spec, {"by": [1, 2]}),
    ("duplicate_metric_name", "metrics", "y", Spec, {"metrics": [Y, Y]}),
    ("conflicting_option", "alternative", "less", Spec, {"metrics": [UP], "alternative": "less"}),
    (
        "conflicting_option",
        "alternative",
        "less",
        Spec,
        {"metrics": [UP, DOWN], "alternative": "less"},
    ),
    (
        *("conflicting_option", "alternative", "greater"),
        *(Spec, {"metrics": [NO_WORSE], "alternative": "greater"}),
    ),
    ("out_of_range", "alpha", 0.5, Spec, {"metrics": [NO_WORSE], "alpha": 0.5}),
    ("unsupported", "date", "d", Spec, {"design": CLUSTERS, "date": "d"}),
    ("unsupported", "trend", "daily", Spec, {"design": CLUSTERS, "trend": "daily"}),
    ("unsupported", "days", 7, Spec, {"design": CLUSTERS, "metrics": [mean("y", days=7)]}),
    (
        "unsupported",
        "band",
        7,
        names,
        {"arm": "a", "control": "c", "design": CLUSTERS, "metrics": [mean("y", band=7)]},
    ),
    (
        "unsupported",
        "method",
        "exact",
        Spec,
        {"design": CLUSTERS, "metrics": [conversion("y", method="exact")]},
    ),
    (
        "unsupported",
        "metrics",
        "r",
        names,
        {"arm": "a", "control": "c", "design": CLUSTERS, "metrics": [Y, retention("r", 7)]},
    ),
    (
        *("unsupported", "covariate_missing", "indicator", Spec),
        {"design": CLUSTERS, "metrics": [mean("y", covariate="x", covariate_missing="indicator")]},
    ),
    ("unsupported", "metrics", "p", Spec, {"design": CLUSTERS, "metrics": [Y, quantile("p", 0.5)]}),
    ("unsupported", "missing", "skip", Spec, {"date": "d", "metrics": [mean("y", missing="skip")]}),
    (
        *("unsupported", "cap", 5),
        *(Spec, {"trend": "cumulative", "metrics": [mean("y", cap=5, floor=1)]}),
    ),
    ("unsupported", "band", 7, Spec, {"trend": "daily", "metrics": [Y, retention("r", 7)]}, "14"),
    (
        "unsupported",
        "band",
        21,
        Spec,
        {"trend": "completed", "metrics": [mean("y", band=21)]},
        "28",
    ),
    ("unsupported", "segment_correction", "fdr", Spec, {"trend": "daily", **FDR}),
    ("conflicting_option", "metrics", "a", Spec, {"arm": "a", "metrics": [mean("a")]}),
    ("conflicting_option", "metrics", "d", Spec, {"date": "d", "metrics": [ratio("y", "d")]}),
    ("conflicting_option", "metrics", "e", Spec, {"exposed": "e", "metrics": [mean("e")]}),
    (
        "conflicting_option",
        "metrics",
        "store",
        Spec,
        {"design": CLUSTERS, "metrics": [mean("store")]},
    ),
    ("conflicting_option", "covariate", "x", Spec, {"arm": "x", "metrics": [X]}),
    (
        *("conflicting_option", "covariate", "x"),
        *(Spec, {"design": Encouragement(uptake="x"), "metrics": [X]}),
    ),
    ("conflicting_option", "metrics", "at", from_data, {"control": "c", "metrics": [mean("at")]}),
    (
        "conflicting_option",
        "by",
        "variant",
        from_data,
        {"control": "c", "metrics": [Y], "by": "variant"},
    ),
    ("conflicting_option", "by", "arm", names, {"design": Toy(), "metrics": [Y], "by": "arm"}),
    ("conflicting_option", "by", "d", Spec, {"design": Encouragement(uptake="d"), "by": "d"}),
    ("conflicting_option", "by", "a", Spec, {"arm": "a", "by": "a"}),
    ("conflicting_option", "by", "u", Spec, {"unit": "u", "by": "u"}),
    ("conflicting_option", "by", "x", Spec, {"metrics": [X], "by": "x"}),
    (
        *("conflicting_option", "segment_fdr", 0.2),
        *(Spec, {"segment_fdr": 0.2, "segment_correction": "none"}),
    ),
    ("conflicting_option", "segment_fdr", 0.2, Spec, {"segment_fdr": 0.2, "trend": "cumulative"}),
    (
        *("unsupported", "segment_correction", "fdr"),
        *(
            Spec,
            {"by": "c", "trend": "cumulative", "segment_correction": "fdr", "segment_fdr": 0.2},
        ),
    ),
    ("missing_option", "allocation", None, Spec, {"sequential": EXACT}),
    (
        *("missing_option", "allocation", None),
        *(Spec, {"sequential": EXACT, "design": Encouragement(uptake="d")}),
    ),
    (
        *("unsupported", "sequential", "blocked"),
        *(Spec, {"sequential": EXACT, "design": Randomized(allocation=HALVES, scheme="blocked")}),
    ),
    (
        *("unsupported", "sequential", "observational"),
        *(Spec, {"sequential": EXACT, "design": Observational(adjust=["x"])}),
    ),
    ("missing_option", "segments", None, Spec, {"sequential": EXACT, "design": DRAWN, "by": "c"}),
    ("invalid_option", "level", 0.1, Spec().replace, {"level": 0.1}),
    ("missing_option", "exposed", None, names, WHERE),
    ("missing_option", "unit", None, names, {**LOOKS, "exposed": "e"}),
    (
        *("unsupported", "fn", "<builtin_function_or_method>"),
        *(to_dict, {"metrics": [Y, custom("y", max, name="own")]}),
    ),
]


def test_a_conversion_is_sent_to_the_window_its_band_names():
    for band, way in ((7, "incr.retention('y', band=7)"), ((0, 7), "days=7")):
        with pytest.raises(incr.Unsupported) as raised:
            conversion("y", band=band)
        assert way in raised.value.route


class Said(NamedTuple):
    """A call as a route writes it."""

    name: str
    args: tuple
    keywords: dict

    def made(self, held, dropped):
        """What the call makes, where `...` is what `held` had."""
        make = getattr(incr, self.name)
        if ... not in self.args:
            return make(*self.args, **self.keywords)
        if isinstance(held, incr.Metric):
            given = {name: value for name, value in as_call(held).items() if name != "kind"}
            given |= zip(given, self.args[:-1], strict=False)
        else:
            given = {one.name: getattr(held, one.name) for one in fields(held)}
        return make(**{k: v for k, v in given.items() if k not in dropped} | self.keywords)


class Speaker:
    """`incr`, as far as reading a route goes."""

    def __getattr__(self, name):
        return lambda *args, **keywords: Said(name, args, keywords)


def ways(route, fill):
    """Every way a route offers, with its `<...>` filled in."""
    for way in route.split(" or "):
        choice = re.search("<one of ([^<>]*)>", way)
        for word in choice[1].split(", ") if choice else [""]:
            chosen = way.replace(choice[0], word) if choice else way
            for name in dict.fromkeys(re.findall("'<[^<>]*>'", chosen)):  # two names are two
                chosen = chosen.replace(name, "'z'" if "'z'" not in chosen else "'z1'")
            yield re.sub("<[^<>]*>", fill, chosen)


def follow(way, function, given):
    """The refused call again, changed as the way says."""
    change, _, without = way.partition("without ")
    dropped = re.findall(r"(\w+)=", without)
    told = {"incr": Speaker(), "Toy": Toy}
    if change.startswith("incr.") or without.startswith("incr."):
        *others, last = given.get("metrics", [None])
        if change:
            others.append(eval(change, told).made(last, dropped))
        return function(**given | {"metrics": others}) if "metrics" in given else others
    changed = {name: value for name, value in given.items() if name not in dropped}
    held = {"design": Randomized(), **given}
    for name, value in eval(f"dict({change})", told).items():
        listed = [one.made(None, ()) for one in value] if name == "metrics" else value
        changed[name] = value.made(held[name], ()) if isinstance(value, Said) else listed
    return function(**changed)


@pytest.mark.parametrize("refusal", REFUSALS, ids=lambda row: f"{row[0]}-{row[1]}")
def test_a_refusal_names_the_fault_and_each_way_it_offers_works(refusal):
    code, field, value, function, given, *fill = refusal
    with pytest.raises(incr.IncrementError) as raised:
        function(**given)
    error = raised.value
    assert (error.code, error.field, error.value) == (code, field, value)
    assert type(error) is CODES[code][0]
    for way in ways(error.route, *(fill or ["0.5"])):
        follow(way, function, given)
    for same in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert type(same) is type(error) and vars(same) == vars(error)
        assert str(same) == str(error)


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ((7, None), (7, None)),  # band=7 as it is stored
        ([101, 102, 103], "<list>"),  # more than a pair may be ids
        ([Decimal("1." + "3" * 3000)], "<list>"),
    ],
)
def test_a_refusal_prints_a_pair_of_numbers_and_no_longer_list(value, shown):
    with pytest.raises(incr.IncrementError) as raised:
        refuse("invalid_option", field="band", value=value, route="band=(0, 7)")
    assert raised.value.value == shown and len(str(raised.value)) < 300


def test_a_short_list_of_huge_numbers_is_shown_as_floats_not_refused_by_the_printer():
    with pytest.raises(incr.IncrementError) as raised:
        Spec(by=[Fraction(10**5000, 3), 2])
    assert raised.value.value == [math.inf, 2]


def test_a_refusal_carries_several_values_and_never_a_units_id_or_data():
    with pytest.raises(incr.InvalidData) as raised:
        unit, seen = hidden("user-42"), {"rows": 3, "frame": object()}
        refuse("duplicate_units", field="unit", value=unit, route="one row a unit", details=seen)
    error = pickle.loads(pickle.dumps(raised.value))
    assert error.details == {"rows": 3, "frame": "<object>"}
    assert "3" in str(error) and "<str>" in str(error) and "user-42" not in str(error)
    data = ["user-42", "user-43"]
    for call in (
        lambda: Spec(unit=data),
        lambda: Spec(control=data),
        lambda: Spec(alpha=data),
        lambda: Spec(metrics=data),
        lambda: Spec(by=data),
        lambda: Spec(unit="u").adding(unit=data),
        lambda: mean(data),
        lambda: mean("y", role=data),
        lambda: mean("y", covariate=[data]),
        lambda: quantile(data, 0.9, margin_diff=1),
    ):
        with pytest.raises(incr.InvalidArgument) as raised:
            call()
        assert "user-4" not in str(raised.value)


@pytest.mark.parametrize("alpha", [5e-324, 0.999999])
def test_every_level_between_zero_and_one_is_accepted(alpha):
    assert check_alpha(alpha) == alpha


def test_a_refused_lift_is_also_said_in_percent():
    """Someone who types 5 for 5% sees what it means."""
    for value, said in ((5, "(+500%)"), (-1.0, "(-100%)"), (0, "(0%)")):
        for field in ("lift", "margin_lift"):
            with pytest.raises(incr.OutOfRange) as raised:
                refuse("out_of_range", field=field, value=value, route="another")
            assert said in str(raised.value) and raised.value.value == value
    with pytest.raises(incr.OutOfRange) as raised:
        mean("y", better="higher", margin_lift=1)
    assert "(+100%)" in str(raised.value)


def test_one_metric_needs_no_list():
    assert Spec(metrics=Y) == Spec(metrics=[Y])


def test_a_declaration_prints_as_the_call_that_makes_it():
    looks = Sequential(method="asymptotic", expected_units=63452)
    said = "incr.Sequential(method='asymptotic', expected_units=63452, looks=14)"
    assert repr(looks) == said and repr(Spec()) == "incr.Spec()"
    metric = mean("spend", covariate="before", role="primary", better="higher")
    said = "incr.mean('spend', covariate='before', role='primary', better='higher')"
    assert repr(metric) == said and repr(custom("y", max)) == "incr.custom('y', fn=max)"
    for one in (looks, *(declared for declared in SPECS if "Toy" not in repr(declared))):
        assert eval(repr(one)) == one


def test_a_design_can_be_set_beside_its_unadjusted_comparison():
    for given in ({"missing": "pattern"}, {"missing": "model", "propensity": max}):
        design = Observational(adjust=["age"], **given)
        assert replace(design, method="unadjusted", adjust=()).missing == design.missing


@pytest.mark.parametrize("size", [-(10**5000), Fraction(10**5000, 3)], ids=type)
def test_a_number_past_the_floats_is_refused_and_can_be_printed(size):
    for check in (check_alpha, lambda value: check_number("diff", value, above=0.0)):
        with pytest.raises(incr.OutOfRange) as raised:
            check(size)
        assert raised.value.value == (math.inf if size > 0 else -math.inf)
        with pytest.raises(incr.OutOfRange):  # above 0, and yet 0 as a float
            check(Fraction(1, 10**400))


SPECS = [
    Spec(),
    spec(mean("y", cap=9.0, description="Revenue in the first 14 days")),
    spec(
        mean("y", covariate=["x", "plan"], covariate_missing="mean", cap=np.int64(9), days=7),
        ratio("y", "w", role="primary", better="higher"),
        conversion("bought", method="exact", **GUARD),
        retention("active", (7, 14), missing="zero"),
        retention("active", 7, name="ever"),
        control=True,
        alpha=0.01,
        design=Randomized(allocation={True: 3, False: 1}),
    ),
    spec(quantile("ms", 0.9, role="secondary", better="lower")),
    spec(design=Encouragement(uptake="clicked", exclusion="only by the click", scheme="quota")),
    spec(design=Observational(adjust=["age"], method="dml", folds=3, trim=True, max_imbalance=0)),
    spec(mean("y", days=7), trend="completed", by="c", segment_correction="bonferroni"),
    spec(mean("y", band=(21, 28)), ratio("y", "w", band=7)),
    spec(
        design=DRAWN,
        by="country",
        sequential=Sequential(method="asymptotic", segments={"country": ["us", "eu"]}),
    ),
]


@pytest.mark.parametrize("declared", SPECS)
def test_a_saved_spec_is_the_same_spec(declared, tmp_path):
    declared.save(tmp_path / "plan")
    for same in (incr.load(tmp_path / "plan"), Spec.from_dict(declared.to_dict())):
        assert same == declared
        said = [[one.description for one in each.metrics or ()] for each in (same, declared)]
        assert said[0] == said[1]  # equal metrics may differ in it
        assert same.replace(fdr=0.2) == declared.replace(fdr=0.2)


def test_a_saved_spec_still_knows_what_was_declared_and_can_be_edited(tmp_path):
    path = tmp_path / "plan"
    spec(alpha=0.05).save(path)
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.load(path).adding(alpha=0.1)
    replaced, dropped = raised.value.route.split(" or ")
    assert eval(replaced.replace("...", "0.1"), {"spec": incr.load(path)}).alpha == 0.1
    assert dropped == "without alpha=" and incr.load(path).adding(fdr=0.2).fdr == 0.2
    saved = json.loads(path.read_text())
    saved["body"] |= {"alpha": 0.01, "by": "country"}
    path.write_text(json.dumps(saved))
    edited = incr.load(path).adding(unit="u").replace(fdr=0.2)
    assert (edited.alpha, edited.by) == (0.01, "country")


def test_the_plain_data_of_a_spec_is_a_copy():
    declared = spec(design=DRAWN)
    declared.to_dict()["design"]["allocation"]["control"] = 9.0
    assert declared == spec(design=Randomized(allocation=HALVES, scheme="independent"))


def test_a_units_values_and_rules_reach_a_spec(toy, tmp_path):
    declared = spec(mean("y", prior=Toy(2)), design=Toy(3))
    for saved in (declared, spec(quantile("ms", 0.9, prior=Toy(4)))):
        saved.save(tmp_path / "plan")
        assert incr.load(tmp_path / "plan") == saved
    assert declared.names()["unit"] == "store"
    with pytest.raises(incr.Unsupported):
        declared.replace(by="country")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"format": 0}, incr.StaleArtifact),
        ({"format": True}, incr.StaleArtifact),
        ({"holds": "result"}, incr.InvalidData),
        (
            {"body": {"design": {"kind": "randomized", "colour": 1}}},
            incr.InvalidData,
        ),
        ({"body": {"design": {"kind": "unheard of"}}}, incr.Unsupported),
        ({"body": {"alpha": 7}}, incr.OutOfRange),
        ({"body": {"metrics": [{"kind": "medain", "column": "y"}]}}, incr.InvalidArgument),
        ({"body": {"metrics": [{"kind": "mean", "column": "y", "q": 0.5}]}}, incr.Unsupported),
        ({"body": {"metrics": [{"kind": "mean"}]}}, incr.InvalidData),
        (None, incr.InvalidData),
    ],
)
def test_a_file_that_is_not_a_spec_of_this_release_is_refused(change, error, tmp_path):
    path = tmp_path / "plan"
    Spec(metrics=[Y]).save(path)
    path.write_text("{" if change is None else json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(error) as raised:
        incr.load(path)
    assert raised.value.route


def test_a_file_that_is_not_text_is_refused(tmp_path):
    (tmp_path / "plan").write_bytes(b'{"format": 1, "holds": "spec", "body": {"arm": "\xff"}}')
    with pytest.raises(incr.InvalidData) as raised:
        incr.load(tmp_path / "plan")
    assert raised.value.code == "unreadable"


def test_an_unknown_keyword_in_a_saved_spec_is_named():
    with pytest.raises(incr.InvalidData) as raised:
        Spec.from_dict({"alpha": 0.1, "colour": 1})
    assert raised.value.value == "colour"


def test_a_name_is_taken_from_wherever_it_is_declared_once():
    exposures = {"arm": "variant", "unit": "user", "exposed": "at", "date": "day"}
    found = spec(mean("y", days=7), control="c").names(exposures)
    assert (found["arm"], found["control"], found["exposed"], found["by"]) == (
        "variant",
        "c",
        "at",
        None,
    )
    # A spec for a table saved from the data names what the data says as well, and must agree.
    assert spec(mean("y", days=7), control="c", arm="variant").names(exposures) == found
    with pytest.raises(incr.InvalidArgument) as raised:
        spec(control="c", arm="group").names(exposures)
    assert raised.value.code == "conflicting_option"


@pytest.mark.parametrize(
    ("given", "rule"),
    [
        ({}, ("fdr", 0.10)),
        ({"segment_fdr": 0.2}, ("fdr", 0.2)),
        ({"design": Encouragement(uptake="d")}, ("none", 0.10)),
        ({"design": DRAWN, "sequential": Sequential(method="asymptotic")}, ("bonferroni", 0.10)),
        ({"design": DRAWN, "sequential": EXACT}, ("fdr", 0.10)),
        ({"design": DRAWN, "sequential": EXACT, "fdr": 0.05}, ("fdr", 0.05)),  # looks share it
        ({"trend": "cumulative"}, ("none", 0.10)),
        ({"trend": "cumulative", "segment_correction": "bonferroni"}, ("bonferroni", 0.10)),
    ],
)
def test_segments_are_selected_as_the_design_calls_for(given, rule):
    assert spec(conversion("y"), **given).segment_rule == rule


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1.0, "1"),
        (np.float32(3), "3"),
        (-0.0, "0"),
        (1e16, "10000000000000000"),
        (0.5, "0.5"),
        (math.nan, None),
        (True, "true"),
        ("1.0", "1.0"),
        (None, None),
    ],
)
def test_a_label_reads_the_same_from_every_library(value, text):
    assert label(value) == text


def test_labels_are_ordered_as_numbers_then_as_text():
    ordered = ["-3", "0.5", "1", "1.0", "2", "10", "9007199254740992", "9007199254740993"]
    ordered += ["1_0", "b", "inf", "nan", "true"]
    assert in_order(reversed(ordered)) == ordered


@pytest.mark.parametrize(
    ("side", "use", "tail", "of_units", "of_clusters", "ends"),
    [
        ("two-sided", "alone", 0.02, 0.04, 0.04, (1, 2)),
        ("greater", "alone", 0.04, 0.08, 0.08, (1, 2)),
        ("greater", "selected", 0.04, 0.04, 0.08, (1, None)),
        ("less", "selected", 0.04, 0.04, 0.08, (None, 2)),
    ],
)
def test_a_level_of_four_percent_means(side, use, tail, of_units, of_clusters, ends):
    test = Test(0.04, side, use=use)
    assert (test.tail, test.spent(), test.spent(clustered=True)) == (tail, of_units, of_clusters)
    assert test.shown(1, 2) == ends


@pytest.mark.parametrize("kind", [int, float, str])
def test_a_number_names_an_arm_or_a_segment_however_it_is_written(kind):
    names = [kind(value) for value in (10, 1, 2)]
    pairs = [(arm, place) for arm in names for place in names for _ in range(4)]
    arms, places = zip(*pairs, strict=True)
    data = pl.DataFrame({"arm": arms, "place": places, "y": [float(i % 7) for i in range(36)]})
    for one in (int, float, str):
        design = Randomized(allocation={one(1): 0.5, one(2): 0.25, one(10): 0.25})
        given = {"arm": "arm", "control": one(1), "by": "place", "design": design}
        result = incr.analyze(data, metrics=[mean("y")], **given)
        assert [(row.arm, row.segment) for row in result.rows] == [
            (arm, place) for place in ("1", "2", "10") for arm in ("2", "10")
        ]
        assert result.row(arm=one(2), segment=one(10)).n_control == 4


def test_a_metric_knows_its_columns_and_its_days():
    metric = ratio("y", "w", covariate=["x", "plan"])
    assert (metric.outcome, metric.denominator, metric.covariates) == ("y", "w", ("x", "plan"))
    assert (Y.denominator, Y.covariates, X.covariates) == (None, (), ("x",))
    assert (retention("y", 7).band, retention("y", (7, 14)).band) == ((7, None), (7, 14))


@pytest.mark.parametrize(
    ("steps", "options", "field"),
    [
        (("viewed",), {}, "steps"),
        (("viewed", "carted", "viewed"), {}, "steps"),
        ((pl.Series(["viewed", "paid"]), "carted"), {}, "column"),
        (("viewed", "carted"), {"days": 7}, "days"),
        (("viewed", "carted"), {"name": "x"}, "name"),
    ],
    ids=["one step", "a step twice", "a step that is no name", "days", "a name"],
)
def test_a_funnel_refuses_what_it_cannot_read(steps, options, field):
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.funnel(*steps, **options)
    assert refused.value.field == field


def test_a_funnel_is_the_share_of_each_step_and_the_rate_between_steps():
    rows = incr.funnel(
        "viewed",
        "carted",
        "bought",
        role="primary",
        better="higher",
        covariate="visits",
        covariate_missing="indicator",
        missing="skip",
    )
    assert [row.name for row in rows] == [
        "viewed",
        "carted",
        "bought",
        "carted/viewed",
        "bought/carted",
    ]
    assert [row.kind for row in rows] == ["conversion"] * 3 + ["ratio"] * 2
    assert [row.role for row in rows] == [None, None, "primary", None, None]
    assert {(row.better, row.covariate_missing, row.missing, row.covariates) for row in rows} == {
        ("higher", "indicator", "skip", ("visits",))
    }
    _, last, _ = incr.funnel("viewed", "carted", method="exact")
    assert last.method == "exact"


# Moments


def summed(rows, **counts):
    columns = dict(zip(("y", "w", "x"), rows.T, strict=True))
    ones = int((rows[:, 0] > 0).sum())
    return moments.centred(columns, third=True, successes=ones, units=2 * len(rows), **counts)


@pytest.mark.parametrize("offset", [0.0, 1e9])
def test_moments_add_up_in_any_order_and_split(offset):
    rows = np.random.default_rng(3).normal(size=(60, 3)) * [1.0, 5.0, 0.01] + offset
    whole = summed(rows, clipped=(3, 6))
    parts = [summed(part, clipped=(1, 2)) for part in (rows[:1], rows[1:20], rows[20:])]
    for order in itertools.permutations([*parts, summed(rows[:0])]):
        total = sum(order[1:], order[0])
        assert (total.n, total.successes, total.units, total.clipped) == (
            60,
            whole.successes,
            120,
            (3, 6),
        )
        assert total.ref == pytest.approx(whole.ref, rel=1e-15)
        assert np.array(total.c2) == pytest.approx(
            np.array(whole.c2), rel=1e-7 if offset else 1e-12
        )
        assert total.c3 == pytest.approx(whole.c3, rel=1e-6 if offset else 1e-10)
    assert parts[1] + parts[2] == parts[2] + parts[1]
    shuffled = summed(np.random.default_rng(1).permutation(rows), clipped=(3, 6))
    assert shuffled == whole


def test_moments_that_lack_a_sum_lack_it_in_total():
    rows = np.arange(12.0).reshape(4, 3)
    bare = moments.centred(dict(zip("ywx", rows.T, strict=True)))
    total = bare + summed(rows)
    assert (total.n, total.c3, total.successes, total.units, total.clipped) == (
        8,
        None,
        None,
        None,
        None,
    )


def test_moments_past_the_floats_add_up_to_infinity():
    one, other = (moments.centred({"y": np.array([at, at])}) for at in (1e154, -1e154))
    assert (one + other).c2 == ((math.inf,),)


def test_counts_give_the_moments_of_their_zeros_and_ones():
    counted = moments.bernoulli("y", 7, 3)
    listed = moments.centred({"y": np.array([1.0] * 3 + [0.0] * 4)})
    assert moments.exact_mean(counted) == Fraction(3, 7)
    assert moments.covariance(counted) == pytest.approx(moments.covariance(listed), rel=1e-15)
    assert counted.successes == 3


def test_means_and_covariances_are_those_of_the_rows():
    rows = [[1e6 + 0.1, 3.0], [1e6 + 0.7, 5.0], [1e6 - 0.4, 4.0], [1e6, 1.0]]
    exact = [[Fraction(x) for x in column] for column in zip(*rows, strict=True)]
    about = [[x - at for x in column] for column, at in zip(exact, (10**6, 2), strict=True)]
    held = moments.Moments(  # centred away from the means, so every sum counts
        ("y", "w"),
        4,
        (1e6, 2.0),
        tuple(float(sum(column)) for column in about),
        tuple(tuple(float(math.sumprod(one, two)) for two in about) for one in about),
    )
    for i, one in enumerate(exact):
        assert moments.mean(held, i) == pytest.approx(float(sum(one) / 4), rel=1e-15)
        assert moments.exact_mean(held, i) == pytest.approx(sum(one) / 4, rel=1e-15)
        for j, two in enumerate(exact):
            pairs = ((x - sum(one) / 4) * (y - sum(two) / 4) for x, y in zip(one, two, strict=True))
            want = float(sum(pairs) / 3)
            assert moments.covariance(held, i, j) == pytest.approx(want, rel=1e-12)


# Numerics: the edge cases of docs/development/methods/plain.md, against closed forms


@pytest.mark.parametrize(
    ("values", "total"),
    [
        ([1e100, 1.0, -1e100], 1.0),
        ([1.7e308, 1.7e308, -1.7e308], 1.7e308),
        ([1.7e308, 1.7e308], math.inf),
        ([math.inf, 1.0], math.inf),
        ([math.inf, -math.inf], math.nan),
        ([], 0.0),
    ],
)
def test_sums_are_correctly_rounded(values, total):
    found = moments.exact_sum(np.array(values, dtype=float))
    assert found == total or (math.isnan(found) and math.isnan(total))


@pytest.mark.parametrize(
    ("z", "df"), [(-3.0, 2.0), (30.0, 2.0), (-3.0, None), (0.0, None), (30.0, None)]
)
def test_a_p_value_is_the_tail_on_its_side(z, df):
    def above(z):
        """The upper tail in closed form."""
        root = math.sqrt(2.0 + z * z)
        return special.ndtr(-z) if df is None else 1 / (root * (root + z))

    want = {"greater": above(z), "less": above(-z), "two-sided": 2 * above(abs(z))}
    for side, tail in want.items():
        assert numerics.p_value(z, df, side) == pytest.approx(tail, rel=1e-12), side


@pytest.mark.parametrize("df", [7.5, None])
def test_an_interval_is_the_reference_s_own(df):
    law = stats.norm(3.0, 0.5) if df is None else stats.t(df, 3.0, 0.5)
    assert numerics.interval(3.0, 0.5, df, 0.01) == pytest.approx(law.interval(0.98), rel=1e-12)


@pytest.mark.parametrize("tail", [0.4, 0.025, 1e-9, 1e-16, 1e-99])
def test_t_quantile_with_two_degrees_of_freedom_has_a_closed_form(tail):
    want = (1 - 2 * tail) / math.sqrt(2 * (1 - tail)) / math.sqrt(tail)
    # SciPy before 1.17 is off by about 1e-11.
    assert numerics.t_quantile(tail, 2.0) == pytest.approx(want, rel=1e-10)


def test_a_tail_without_a_critical_value_is_refused():
    with pytest.raises(incr.OutOfRange) as raised:
        numerics.critical(1e-320, 1.0)
    assert (raised.value.code, raised.value.field) == ("not_representable", "tail")
    assert raised.value.route


@pytest.mark.parametrize(
    ("coefficients", "pieces"),
    [
        ((1, 0, -4), ((-2.0, 2.0),)),
        ((-1, 0, 4), ((None, -2.0), (2.0, None))),
        ((-1, 0, -1), ((None, None),)),
        ((1, 0, 1), ()),
        ((0, 2, -4), ((None, 2.0),)),
        ((0, -2, 4), ((2.0, None),)),
        ((0, 0, 1), ()),
        ((0, 0, 0), ((None, None),)),
        ((1, -2, 1), ((1.0, 1.0),)),
    ],
)
def test_a_quadratic_set_has_the_right_shape(coefficients, pieces):
    assert numerics.quadratic_set(*map(Fraction, coefficients)) == pieces


def test_the_ends_of_a_set_are_the_nearest_floats_outside_it():
    lower, upper = numerics.quadratic_set(Fraction(1), Fraction(0), Fraction(-2))[0]
    for end, inward in ((lower, 0.0), (upper, 0.0)):
        assert Fraction(end) ** 2 > 2 > Fraction(math.nextafter(end, inward)) ** 2


def test_a_ratio_is_rejected_exactly_when_it_lies_outside_its_set():
    draw = random.Random(5)
    for _ in range(300):
        a, c = Fraction(draw.gauss(0, 1)), Fraction(draw.gauss(1, 1))
        own, shared = Fraction(draw.random()), Fraction(draw.random())
        joint = (a, c, own + shared, shared, -shared)
        quantile = numerics.critical(0.05, 9.0)
        pieces = numerics.fieller_set(*joint, quantile)
        null = draw.gauss(0, 1)
        inside = any((lo is None or lo <= null) and (hi is None or null <= hi) for lo, hi in pieces)
        p = numerics.fieller_p_value(*joint, 9.0, null, "two-sided")
        assert inside == (p > 0.10)
        # A one-sided null is a half-line: its p-value is the largest of any point on it.
        for side, away in (("greater", -1), ("less", 1)):
            p = numerics.fieller_p_value(*joint, 9.0, null, side)
            points = [null + away * 1.6**k / 50 for k in range(16)] + [null]
            each = [numerics.fieller_p_value(*joint, 9.0, at, "two-sided") for at in points]
            assert p >= max(each) / 2 * (1 - 1e-12)


@pytest.mark.parametrize("gap", [3.0, 35.0])
def test_a_ratio_with_a_sure_denominator_has_the_normal_p_value(gap):
    sure = Fraction(gap), Fraction(1), Fraction(1), Fraction(0), Fraction(0)
    for side in ("two-sided", "greater"):
        p, exact = (
            f(*a, side)
            for f, a in (
                (numerics.fieller_p_value, (*sure, None, 0.0)),
                (numerics.p_value, (gap, None)),
            )
        )
        assert p == pytest.approx(exact, rel=1e-11)


def test_a_set_of_ratios_with_an_end_past_the_floats_says_so():
    huge, tiny = Fraction(10) ** 300, Fraction(1, 10**20)
    for var_c in (Fraction(0), tiny**2 / 100):
        with pytest.raises(ArithmeticError):
            numerics.fieller_set(huge, tiny, huge, var_c, Fraction(0), 2.0)


def test_a_ratio_far_from_its_null_keeps_a_p_value():
    apart = Fraction(200), Fraction(1), Fraction(1), Fraction(0), Fraction(0)
    p = numerics.fieller_p_value(*apart, 5.0, 0.0, "greater")
    assert p == pytest.approx(numerics.p_value(200.0, 5.0, "greater"), rel=1e-12)


def test_a_lift_and_its_interval():
    lift, lower, upper = numerics.lift_interval(math.log(1.25), 0.1, None, 0.025)
    assert lift == pytest.approx(0.25, rel=1e-15)
    ends = (1.25 * math.exp(side * 1.959963984540054 * 0.1) - 1 for side in (-1, 1))
    assert (lower, upper) == pytest.approx(tuple(ends), rel=1e-12)
    for log in (800.0, -800.0):
        with pytest.raises(incr.OutOfRange):
            numerics.lift_interval(log, 0.1, None, 0.025)


def test_degrees_of_freedom_of_two_arms():
    assert numerics.welch_df(1.0, 9, 1.0, 9) == pytest.approx(18.0)
    assert numerics.welch_df(1.0, 9, 0.0, 4) == pytest.approx(9.0)


def test_metrics_that_differ_only_in_their_description_are_the_same():
    assert mean("y", description="Revenue in the first 14 days") == mean("y")
