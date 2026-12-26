"""What the scripts of today's package are given in place of its classes: declarations that hold what
was written, views, and a run's results. ``plain_support`` turns them into calls."""

import copy
import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from types import SimpleNamespace

import narwhals as nw
import polars as pl

from .compare_support import (
    LeftOut,
    NotExpressible,
    leave_out,
)

# Today's words and the new ones; a word not listed is passed on as it is.
GAPS = {"impute": "mean", "impute-indicator": "indicator"}  # CupedCovariate(missing=)
CATEGORIES = "$categories"  # columns the user casts to text, so that they are read as categories
BY = " adjusted by "  # joins a metric and the label of a sensitivity method, a metric of its own here
# New notes that no row or warning a script records stands for; the first is the column ``thin``.
NEW_NOTES = {
    *("no_uptake_in_control", "uptake_unwindowed", "late_needs_exclusion", "covariate_widens"),
    *(
        "values_skipped",
        "segments_differ_by_arm",
        "segment_without_value",
        "table_starts_late",
        "few_units_posterior",
        "small_days",
        "adjusted_small_arm",
        "adjusted_small_counts",
    ),
    *(
        "small_segments",
        "covariate_filled",
        "constant_covariate",
        "redundant_covariates",
    ),
    *("rare_category", "too_many_covariates", "missing_covariate"),
}
# New column -> today's, where the value is the same.
SAME = {
    "metric": "metric",
    "arm": "group_id",
    "segment": "dimension_value",
    "dimension": "dimension",
    "date": "ds",
    "control_arm": "control_group",
    "alternative": "alternative",
    "selected": "discovery",
    "control": "mean_control",
    "treatment": "mean_treat",
    "lift": "lift",
    "lift_lower": "lb",
    "lift_upper": "ub",
    "diff": "abs_diff",
    "diff_lower": "abs_lb",
    "diff_upper": "abs_ub",
    "p_value": "p_value",
    "n_control": "n_control",
    "n_treatment": "n_treat",
    "n_clusters": "n_clusters",
}
TODAY = {today: name for name, today in SAME.items()}
ROW_METHODS = {
    *("require_lift", "rejection_side", "metric_rejection_side", "control_sign"),
    *("decision_available", "construction_cause", "reintervalize", "excludes"),
}


class Declared(Mapping):
    """One of today's declarations. A script may build it far from the call today refuses, so what
    the surface refuses in it is raised when it is used; recorded, it reads as that refusal."""

    def __init__(self, build: Callable[[], object], **given: object) -> None:
        self.given, self.refused, self.built = given, None, None
        try:
            self.built = build()
        except Exception as refused:
            self.refused = refused

    __hash__ = object.__hash__

    def __iter__(self) -> Iterator[str]:
        return iter(["$raised"] * (self.refused is not None))

    def __getitem__(self, key: str) -> dict:
        code = getattr(self.refused, "code", None)
        return {"class": type(self.refused).__name__, "code": code}

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        """The rows of a summary, which one call counts."""
        return len(self.held)

    @property
    def held(self) -> object:
        if self.refused is not None:
            raise self.refused
        return self.built

    @property
    def name(self) -> object:
        return self.given["name"]

    def model_copy(self, *, update: Mapping) -> "Declared":
        return type(self)(**{**self.given, **update})

    def model_dump(self, **_: object) -> dict:
        """What a script hands on to a source outside this comparison."""
        return {}


def _numbers(given: Mapping) -> None:
    """Today reads "0.05" as a number; the new surface takes numbers only."""
    for name, value in given.items():
        if isinstance(value, str) and re.fullmatch(r"[\d.]+", value):
            raise NotExpressible(f"{name}=: a number as text")


def as_text(frame: object, names: Iterable[str]) -> object:
    """The frame with these columns cast to text, as the user marks a category."""
    frame = nw.from_native(frame)
    kinds = {name: frame.schema[name] for name in names if name in frame.columns}
    numbers = [name for name, kind in kinds.items() if kind.is_numeric()]
    return (
        frame.with_columns(nw.col(*numbers).cast(nw.String)).to_native()
        if numbers
        else (frame.to_native())
    )


def _listed(entries: object) -> list:
    return list(entries) if isinstance(entries, (list, tuple)) else [entries]


def _as_table(rows: list) -> pl.DataFrame:
    """Rows as a table. A column has one type, so rows that mix types cannot be passed as one."""
    if not all(isinstance(row, Mapping) for row in rows):
        raise NotExpressible("a summary row that is no mapping")
    table = {}
    for name in dict.fromkeys(name for row in rows for name in row):
        values = [row.get(name) for row in rows]
        kinds = {
            next(
                (kind for kind in (bool, str, Integral, Real) if isinstance(value, kind)),
                None,
            )
            for value in values
            if value is not None
        }
        if name in ("mean", "sd") and kinds <= {Integral, Real}:
            kinds = set()
            try:
                values = [value if value is None else float(value) for value in values]
            except OverflowError:
                raise NotExpressible("a whole number no float column can hold") from None
        if len(kinds) > 1:
            raise NotExpressible("a summary row whose value has another type than its column")
        table[name] = values
    return pl.DataFrame(table)


class Absent(type):
    """A class of today's package the adapter does not have; so are its constructors."""

    reason: str

    def __getattr__(cls, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *_, **__: Declared(functools.partial(leave_out, cls.reason))


class Elsewhere(metaclass=Absent):
    """What such a class builds, also where a script extends it."""

    def __new__(cls, *_: object, **__: object) -> Declared:
        return Declared(functools.partial(leave_out, cls.reason))


class CupedCovariate(Declared):
    """A covariate with its kind and its rule for gaps."""

    def __init__(self, *, name=None, kind=None, missing: object = "refuse", **more: object):
        if any(value is not None for value in more.values()):
            super().__init__(functools.partial(leave_out, "unit: warehouse"), name=name)
            return
        if kind not in ("continuous", "categorical") or not isinstance(name, str) or not name:
            raise NotExpressible("a covariate without a name or a kind")
        words = {"name": name, "kind": kind, "missing": missing}
        super().__init__(lambda: words, **words)


class Method(Declared):
    """An estimator under a label of its own; ``held`` is its words on a metric."""

    portable = False  # ``MethodSpec``, which a plan's entry takes, is

    def __init__(
        self,
        *,
        name: object,
        conversion_inference: object = "auto",
        variance_reduction: object = "none",
        covariates: object = None,
        **more: object,
    ) -> None:
        def build() -> dict:
            if name in ("iptw", "aipw", "dml") or "procedure" in more:
                raise LeftOut("unit: observational")
            if conversion_inference not in ("auto", "finite_sample") or more:
                raise NotExpressible(f"Method({conversion_inference=}, {sorted(more)})")
            exact = {"method": "exact"} if conversion_inference == "finite_sample" else {}
            if variance_reduction == "none":
                return exact
            return exact | covariate_words(covariates, regression=variance_reduction != "cuped")

        super().__init__(build, name=name)

    @staticmethod
    def unadjusted(name: str = "naive", conversion_inference: object = "auto") -> "Method":
        return Method(name=name, conversion_inference=conversion_inference)

    @staticmethod
    def cuped(*, covariates: object = None, name: str = "cuped") -> "Method":
        return Method(name=name, variance_reduction="cuped", covariates=covariates)

    @staticmethod
    def cuped_multicovariate(
        *, covariates: object = None, name: str = "cuped_multicovariate"
    ) -> "Method":
        return Method(name=name, variance_reduction="cuped_multicovariate", covariates=covariates)


def as_method(given: object) -> object:
    return Method(**given) if type(given) is dict else given


class MethodSpec(Method):
    portable = True


def covariate_words(given: object, *, regression: bool) -> dict:
    """``covariate=`` and ``covariate_missing=``; the new surface picks the method by what it gets:
    one number is adjusted for by its slope, anything else by a regression."""
    entries = [
        CupedCovariate(name=one, kind="continuous") if isinstance(one, str) else one
        for one in _listed(given)
    ]
    entries = [CupedCovariate(**one) if type(one) is dict else one for one in entries]
    if not entries or not all(isinstance(one, CupedCovariate) for one in entries):
        raise NotExpressible("covariates=<no covariate>")
    held = [one.held for one in entries]
    rules = {one["missing"] for one in held}
    if len(rules) > 1:
        raise NotExpressible("a rule for gaps per covariate")
    marked = rules == {"impute-indicator"}
    one_number = len(held) == 1 and held[0]["kind"] == "continuous" and not marked
    if one_number == regression:
        raise NotExpressible("one number by regression, or several covariates by one slope")
    names, rule = [one["name"] for one in held], rules.pop()
    words = {"covariate": names[0] if len(names) == 1 else names}
    words["covariate_missing"] = GAPS.get(rule, rule)
    return words | {CATEGORIES: [one["name"] for one in held if one["kind"] == "categorical"]}


@dataclass(frozen=True)
class BreakoutIdentity:
    """A column to split by."""

    property: str
    source: object = None


@dataclass(frozen=True)
class Named:
    """A metric as a view names it."""

    name: str


@dataclass(frozen=True)
class View:
    """A reading of an experiment, in today's fields: over the whole window, by segment, by day."""

    view: str = "run"
    segment: tuple[BreakoutIdentity, ...] = ()  # none is all the declared columns
    metrics: tuple = ()
    population: str = "assigned"
    values: object = False
    time_basis: object = None
    through_day: object = None
    day_domain: object = None
    completion_policy: object = False
    grain: object = None

    def __post_init__(self) -> None:
        named = isinstance(self.segment, tuple) and all(
            isinstance(one, BreakoutIdentity) and one.source is None for one in self.segment
        )
        if not named:
            raise NotExpressible("a segment that is not a column of the table")
        if self.population not in ("assigned", "triggered"):
            raise NotExpressible(f"View(population={self.population!r})")
        if self.view in ("run", "breakout") and self.by_day:
            raise NotExpressible(f"a day's options on View(view={self.view!r})")

    @property
    def by_day(self) -> dict:
        """The options of a reading by day that are not left at their defaults."""
        names = (
            "values",
            "time_basis",
            "through_day",
            "day_domain",
            "completion_policy",
            "grain",
        )
        return {name: getattr(self, name) for name in names if getattr(self, name)}

    def model_copy(self, *, update: Mapping) -> "View":
        return replace(self, **update)

    @staticmethod
    def overall(**given: object) -> "View":
        return View(**given)

    @staticmethod
    def breakout(segment: tuple = (), **given: object) -> "View":
        return View("breakout", segment, **given)

    @staticmethod
    def daily(**given: object) -> "View":
        return View("daily", **given)

    @staticmethod
    def asof(**given: object) -> "View":
        return View("asof", **given)

    @property
    def trend(self) -> str | None:
        if self.view == "asof":
            return "completed" if self.completion_policy else "cumulative"
        return "daily" if self.view == "daily" else None

    def supported(self) -> None:
        if self.population == "triggered":
            raise LeftOut("unit: warehouse")
        if self.time_basis is not None:
            raise LeftOut("unit: warehouse")
        if others := set(self.by_day) - {"values", "completion_policy"}:
            raise NotExpressible(f"View.{self.view}({min(others)}=)")


OVERALL = View()


class Bound:
    """Today's experiment and reader at once: the analyses it can give, one per segment column."""

    def __init__(
        self,
        analyze: Callable,
        *,
        planned: bool,
        clustered: bool,
        names,
        columns=(),
        eager=True,
    ) -> None:
        self.analyze, self.names, self.columns = analyze, names, columns
        self.planned, self.clustered, self.views = planned, clustered, (OVERALL,)
        for column in (columns if eager else ()) or (
            None,
        ):  # so that a fault is refused where today binds
            analyze(names, by=column)

    @property
    def result(self) -> object:
        return self.analyze(self.names)

    def with_views(self, *views: View) -> "Bound":
        bound = copy.copy(self)
        bound.views = (*self.views, *views)
        for view in views:
            self.over(view)
        return bound

    def over(self, view: View) -> Sequence[str | None]:
        """The columns a view splits by; one call of the new surface splits by one."""
        view.supported()
        if view.view != "breakout" and not view.segment:
            return (None,)
        chosen = tuple(one.property for one in view.segment) or self.columns
        if not chosen or not set(chosen) <= set(self.columns) or len(set(chosen)) < len(chosen):
            raise NotExpressible("a view of a column that the experiment does not declare once")
        return chosen

    def __enter__(self) -> "Bound":
        return self

    def __exit__(self, *raised: object) -> None:
        """Nothing stays open."""

    close = __exit__

    def __getattr__(self, name: str) -> object:
        raise (AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}"))


@dataclass
class Program:
    """Today's verdict on the experiment."""

    status: str
    reason_codes: list[str]


@dataclass
class Decisions:
    program: Program

    def __getattr__(self, name: str) -> object:
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}")


class Row(dict):
    """One full-detail row; its values answer to today's names too."""

    binomial_set = None  # today's exact set as an object

    def __getattr__(self, name: str) -> object:
        if name == "lift":
            return SimpleNamespace(value=self[name], lb=self["lift_lower"], ub=self["lift_upper"])
        if name == "failure_context":
            return {"first_stage_z": self.get("first_stage_z")}
        if name in ROW_METHODS:
            return functools.partial(leave_out, "today only: methods of a row")
        if name not in TODAY and name not in self:
            raise AttributeError(name)
        return self[TODAY.get(name, name)]

    def p_value(self) -> float | None:
        return self["p_value"]

    def stat_sig(self) -> None:
        """Compared as the row's finding, so no script's answer to it is."""


def by_arm(frame: nw.DataFrame) -> nw.DataFrame:
    """A row for each arm with its own value and interval, control's from its first comparison."""
    keys = [nw.col(name) for name in ("metric", "date", "segment", "dimension", "sensitivity")]
    sides = []
    for side, arm in (("control", "control_arm"), ("treatment", "arm")):
        given = {"arm": arm, "value": side, "n": f"n_{side}"}
        given |= {f"value_{end}": f"{side}_{end}" for end in ("lower", "upper")}
        sides.append(frame.select(*keys, *(nw.col(one).alias(name) for name, one in given.items())))
    key = [*("metric", "date", "segment", "dimension", "sensitivity"), "arm"]
    return nw.concat(sides, how="vertical").unique(subset=key, keep="first", maintain_order=True)


def told_apart(frame: nw.DataFrame, result: object) -> nw.DataFrame:
    """A metric of its own that stands for a method beside, back under its metric's name."""
    names = {row.metric: row.metric.split(BY) for row in result.rows if row.metric}
    parts = {"metric": {name: part[0] for name, part in names.items()}}
    parts["sensitivity"] = {name: part[1] if part[1:] else None for name, part in names.items()}
    return frame.with_columns(
        nw.col("metric")
        .replace_strict(list(words), list(words.values()), return_dtype=nw.String)
        .alias(name)
        for name, words in parts.items()
    )


class Ran:
    """Today's run result over the new ones, a list for each view: its rows, verdict and notes."""

    def __init__(self, parts: Mapping[View, list[tuple[str | None, object]]]) -> None:
        self.parts = parts

    def readout(self, view: View = OVERALL) -> "Ran":
        if view not in self.parts:
            raise NotExpressible("a readout of a view the run did not make")
        return type(self)({view: self.parts[view]})

    def __iter__(self) -> Iterable:
        return (Row(row) for row in pl.DataFrame(self.to_frame(backend="polars")).to_dicts())

    def __len__(self) -> int:
        return len(list(iter(self)))

    def to_frame(self, *, backend: str | None = None, columns: object = None) -> object:
        """The full-detail frame, with what today shows of a row beside it; for a view of the arms'
        own values, a row per arm."""
        if columns is not None:
            raise LeftOut("today only: a choice of columns")
        frames = [
            (by_arm if view.values else lambda frame: frame)(self.frame(column, result, backend))
            for view, listed in self.parts.items()
            for column, result in listed
        ]
        return (nw.concat(frames, how="diagonal") if len(frames) > 1 else frames[0]).to_native()

    @staticmethod
    def frame(column: str | None, result: object, backend: str | None) -> nw.DataFrame:
        """One result: the clusters of both arms added up, the split and its small segments."""
        frame = nw.from_native(result.to_frame(detail="full", backend=backend))
        clusters = nw.col("clusters_control") + nw.col("clusters_treatment")
        frame = frame.with_columns(clusters.alias("n_clusters"))
        by_day = "date" in frame.columns
        none = nw.lit(None, dtype=nw.String)
        if not by_day:
            frame = frame.with_columns(none.alias("date"))
        if column is None:
            names = ("segment", "dimension") if by_day else ("segment", "dimension", "thin")
            frame = frame.with_columns(*(none.alias(name) for name in names))
            if not by_day:
                return told_apart(frame, result)
        thin = nw.lit(False)
        for note in result.notes:
            if note.code == "small_days":
                days = nw.col("date").cast(nw.String).is_in(list(note.details["days"]))
                thin = thin | ((nw.col("metric") == note.metric) & days)
            if note.code == "small_segments":
                for segment, arms in note.details["units"].items():
                    keys = (nw.col("metric") == note.metric) & (nw.col("segment") == segment)
                    thin = thin | (keys & nw.col("arm").is_in(list(arms)))
        if column is not None:
            frame = frame.with_columns(nw.lit(column).alias("dimension"))
        return told_apart(frame.with_columns(thin.fill_null(value=False).alias("thin")), result)

    @property
    def first(self) -> object:
        return next(iter(self.parts.values()))[0][1]

    @property
    def decisions(self) -> "Decisions":
        decision = self.first.decision
        return Decisions(Program(decision.verdict, list(decision.reasons)))

    @property
    def metadata(self) -> dict:
        parts = [part for listed in self.parts.values() for part in listed]
        notes = {"notes": set(), "segment_notes": set()}
        for column, result in parts:
            notes["notes" if column is None else "segment_notes"] |= {
                " ".join(filter(None, (note.code, (note.metric or "").split(BY)[0], note.arm)))
                for note in result.notes
                if note.code not in NEW_NOTES
            }
        return {name: sorted(given) for name, given in notes.items()}

    def __getattr__(self, name: str) -> object:
        raise (AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}"))
