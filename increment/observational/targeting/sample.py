"""The units a question is about, read from the user's table, and how they are split.

Section numbers are those of docs/development/methods/cate_targeting.md.
"""

import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NoReturn

import narwhals as nw
import numpy as np

from increment.cells import Needs, Note, Reading, Schema
from increment.columns import as_labels, missing, open_table, read_numbers
from increment.errors import refuse
from increment.metrics import Metric
from increment.observational.cohort import TooFew
from increment.observational.covariates import Covariates, covariates
from increment.observational.models import by_hash, deal
from increment.observational.targeting.model import Known, Predictor, Recipe
from increment.reading import read, schema
from increment.sample_ratio import SampleRatio, check_all, notes_on
from increment.spec import Spec


@dataclass(frozen=True, slots=True, eq=False)
class Sample:
    """The units of a question, or some of them, in one order throughout."""

    y: np.ndarray
    treated: np.ndarray
    known: Known
    # The place of each unit's cluster among all of them, in an order that a hash of the ids gives;
    # a unit that no cluster holds is one of its own. None when the call names no ids.
    cluster: np.ndarray | None
    clustered: bool
    held: Covariates | None  # what is to explain the choice of arm; None when it was drawn

    def rows(self, kept: np.ndarray) -> "Sample":
        """Some of the units."""
        held = None if self.held is None else self.held.rows(kept)
        cluster = np.unique(self.cluster[kept], return_inverse=True)[1]
        own = self.y[kept], self.treated[kept], self.known.rows(kept), cluster
        return Sample(*own, self.clustered, held)

    def dealt(self, k: int, route: str = "more units") -> np.ndarray:
        """The part of each unit, clusters whole, each part with its share of both arms (§3)."""
        if self.cluster is None:
            reason = "units are split by their ids, so that the order of the rows changes nothing"
            route = "unit='<the column of unit ids>'"
            refuse("missing_option", field="unit", value=None, route=route, reason=reason)
        count = int(self.cluster.max()) + 1
        units = np.bincount(self.cluster * 2 + self.treated, minlength=2 * count).reshape(-1, 2)
        try:
            return deal(units, np.arange(count), k)[self.cluster]
        except TooFew:
            too_few(f"to split into {k} parts", route)

    def fewest(self) -> int:
        """How many clusters the arm with the fewest is in."""
        return min(len(np.unique(self.cluster[own])) for own in (self.treated, ~self.treated))


def too_few(
    part: str, route: str = "more units, or incr.analyze for the average effect"
) -> NoReturn:
    """Refuse a part of the units that lacks an arm."""
    reason = f"an arm has too few units {part}"
    refuse("too_few_units", field="data", value=None, route=route, reason=reason)


@dataclass(frozen=True, slots=True, eq=False)
class Question:
    """What is asked, with its units and what the reader found of them."""

    sample: Sample
    recipe: Recipe
    metric: Metric
    arms: tuple[str, str]  # control, treatment
    design: object
    alpha: float
    backend: str | None  # the library the data came in
    notes: tuple[Note, ...]
    arm_sizes: SampleRatio


def asked(data: object, spec: Spec, recipe: Recipe) -> Question:
    """The units that `spec`, with its one metric, asks about."""
    (metric,), design = spec.metrics, spec.design
    columns = (*recipe.every, *getattr(design, "adjust", ()))
    _check_columns(schema(data), recipe, columns)
    needs = Needs(columns=tuple(dict.fromkeys(columns)), moments=False, values=True)
    reading = read(data, spec, {metric.name: needs})
    others = [arm for arm, units in reading.arms.units.items() if units and arm != reading.control]
    if len(others) > 1:
        reason = "several treatments together would be read as one"
        route = "data=<the table with control and one other arm>, a call for each"
        details = {"arms": tuple(others)}
        given = {"field": "arm", "value": len(others)}
        refuse("unsupported", **given, route=route, reason=reason, details=details)
    sample = _sample(reading, others[0], metric, recipe, design)
    arms, sizes = (reading.control, others[0]), check_all(reading.arms, reading.trigger)
    notes = (*reading.notes, *notes_on(sizes, reading.arms, spec.exposed))
    own = metric, arms, design, spec.alpha, reading.backend, notes, sizes
    return Question(sample, recipe, *own)


def _check_columns(held: Schema, recipe: Recipe, columns: Iterable[str]) -> None:
    """Refuse a covariate that the table lacks or that no model can use."""
    for name in columns:
        if held.get(name) in (None, "time"):
            allowed = tuple(column for column, holds in held.items() if holds != "time")
            field = "vary_by" if name in recipe.vary_by else "adjust"
            route = f"{field}=[<columns of numbers, truth values or text>]"
            refuse("unknown_column", field=field, value=name, allowed=allowed, route=route)


def _sample(
    reading: Reading, treatment: str, metric: Metric, recipe: Recipe, design: object
) -> Sample:
    """The units with a value of the metric, refused when one lacks a covariate."""
    values, units = reading.values(metric, None), reading.units
    rows = ~np.isnan(values[metric.outcome])
    x, levels = {}, {}
    for name in recipe.every:
        x[name], own = _column(values[name][rows], name)
        levels |= {name: own} if own is not None else {}
    held = None
    if design.kind == "observational":
        for name in design.adjust:
            _column(values[name][rows], name)
        held = covariates(design.adjust, {name: values[name][rows] for name in design.adjust})
    treated, y = units.arm[rows] == treatment, values[metric.outcome][rows]
    clustered = units.cluster is not None
    ids = units.cluster if clustered else units.id
    cluster = None if ids is None else _places(ids[rows].astype(str))
    return Sample(y, treated, Known(x, levels), cluster, clustered, held)


def _places(ids: np.ndarray) -> np.ndarray:
    """The place of each id among those there are, in the order of a hash."""
    labels, own = np.unique(ids, return_inverse=True)
    place = np.empty(len(labels), dtype=np.int64)
    place[by_hash(labels)] = np.arange(len(labels))
    return place[own]


def _column(held: np.ndarray, name: str) -> tuple[np.ndarray, tuple[str, ...] | None]:
    """A covariate as numbers, or as places among the levels of a category."""
    text = held.dtype == object
    gone = np.array([one is None for one in held.tolist()]) if text else ~np.isfinite(held)
    if gone.any():
        details, route = {"rows": int(gone.sum())}, f"data=<the table with every {name!r} filled>"
        refuse("missing_values", field="data", value=name, route=route, details=details)
    if not text:
        return held.astype(float), None
    levels = tuple(sorted(set(held.tolist())))
    place = {level: at for at, level in enumerate(levels)}
    return np.fromiter(map(place.__getitem__, held.tolist()), np.int64, len(held)), levels


def known_of(data: object, predictor: Predictor) -> Known:
    """What new units show of the model's covariates."""
    frame, x, levels = open_table(data), {}, {}
    for term in predictor.terms:
        name = term.covariate
        column = named(frame, name)
        x[name], own = _column(as_labels(column) if term.levels else read_numbers(column), name)
        levels |= {name: own} if own is not None else {}
    return Known(x, levels)


def scores_of(data: object, predictor: Predictor) -> np.ndarray:
    """The predicted effect of each unit of a user's table. It warns of levels the model never saw:
    one is no reason to score nobody, and many are a column that is spelled another way.
    """
    known = known_of(data, predictor)
    found, unseen = predictor.predict(known), predictor.unseen(known)
    if unseen.any():
        names = [repr(one.covariate) for one in predictor.terms if one.unseen(known).any()]
        says = (
            f"{int(unseen.sum())} of {len(unseen)} units have a level of {', '.join(names)} that "
        )
        says += "nobody had when the model was fitted: it counted as the commonest one"
        warnings.warn(says, stacklevel=3)
    return found


def named(frame: nw.DataFrame, name: str) -> nw.Series:
    """A column of the user's table, refused when it is not there or has gaps."""
    if name not in frame.columns:
        allowed, route = tuple(frame.columns), f"data=<the table with a column {name!r}>"
        refuse("unknown_column", field="data", value=name, allowed=allowed, route=route)
    if missing(frame[name]).any():
        _column(np.array([None], dtype=object), name)
    return frame[name]
