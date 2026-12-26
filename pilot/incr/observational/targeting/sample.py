"""The units a question is about, read from the user's table.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import narwhals as nw
import numpy as np

from incr.cells import Needs, Reading, Schema
from incr.columns import as_labels, missing, open_table, read_numbers
from incr.errors import refuse
from incr.metrics import Metric
from incr.observational.covariates import Covariates, covariates
from incr.observational.targeting.model import Known, Predictor, Recipe
from incr.reading import read, schema
from incr.spec import Spec


@dataclass(frozen=True, slots=True, eq=False)
class Sample:
    """The units of a question, or some of them, in one order throughout."""

    y: np.ndarray
    treated: np.ndarray
    known: Known
    ids: np.ndarray | None  # as text; None when the call names no unit column
    cluster: np.ndarray | None  # as its place in `labels`
    labels: np.ndarray  # every cluster's id as text, in order
    alike: bool  # whether clusters count alike, whatever their size
    held: Covariates | None  # what is to explain the choice of arm; None when it was drawn

    def rows(self, kept: np.ndarray) -> "Sample":
        """Some of the units."""
        ids, cluster = (None if one is None else one[kept] for one in (self.ids, self.cluster))
        held = None if self.held is None else self.held.rows(kept)
        own = self.y[kept], self.treated[kept], self.known.rows(kept), ids, cluster
        return Sample(*own, self.labels, self.alike, held)

    def groups(self) -> tuple[np.ndarray, np.ndarray]:
        """The clusters that have units here, in order, and each unit's place among them."""
        return np.unique(self.cluster, return_inverse=True)

    def weights(self) -> np.ndarray:
        """What each unit counts for."""
        if not self.alike:
            return np.ones(len(self.y))
        _, place, sizes = np.unique(self.cluster, return_inverse=True, return_counts=True)
        return 1.0 / sizes[place]

    def keys(self) -> tuple[np.ndarray, np.ndarray]:
        """What was drawn to an arm together, as text and in order, and each unit's place in it."""
        if self.cluster is not None:
            present, place = self.groups()
            return self.labels[present], place
        if self.ids is None:
            reason = "units are split by their ids, so that the order of the rows changes nothing"
            route = "unit='<the column of unit ids>'"
            refuse("missing_option", field="unit", value=None, route=route, reason=reason)
        return np.unique(self.ids, return_inverse=True)


@dataclass(frozen=True, slots=True, eq=False)
class Question:
    """What is asked, with its units."""

    sample: Sample
    recipe: Recipe
    metric: Metric
    arms: tuple[str, str]  # control, treatment
    design: object
    alpha: float
    backend: str | None  # the library the data came in


def asked(data: object, spec: Spec, recipe: Recipe, weigh: str) -> Question:
    """The units that `spec`, with its one metric, asks about."""
    (metric,), design = spec.metrics, spec.design
    columns = (*recipe.adjust, *recipe.vary_by, *getattr(design, "adjust", ()))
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
    sample = _sample(reading, others[0], metric, recipe, design, alike=weigh == "clusters")
    arms = reading.control, others[0]
    return Question(sample, recipe, metric, arms, design, spec.alpha, reading.backend)


def _check_columns(held: Schema, recipe: Recipe, columns: Iterable[str]) -> None:
    """Refuse a covariate that the table lacks or that no model can use."""
    for name in columns:
        if held.get(name) in (None, "time"):
            allowed = tuple(column for column, holds in held.items() if holds != "time")
            field = "vary_by" if name in recipe.vary_by else "adjust"
            route = f"{field}=[<columns of numbers, truth values or text>]"
            refuse("unknown_column", field=field, value=name, allowed=allowed, route=route)
    for name in recipe.knots:
        if held[name] == "category":
            route, reason = f"knots=<without {name!r}>", "each level of a category is free already"
            refuse("conflicting_option", field="knots", value=name, route=route, reason=reason)


def _sample(
    reading: Reading, treatment: str, metric: Metric, recipe: Recipe, design: object, *, alike: bool
) -> Sample:
    """The units with a value of the metric, refused when one lacks a covariate."""
    values, units = reading.values(metric, None), reading.units
    rows = ~np.isnan(values[metric.outcome])
    x, levels = {}, {}
    for name in (*recipe.adjust, *recipe.vary_by):
        x[name], own = _column(values[name][rows], name)
        levels |= {name: own} if own is not None else {}
    held, cluster, labels = None, None, np.empty(0, dtype=str)
    if design.kind == "observational":
        for name in design.adjust:
            _column(values[name][rows], name)
        held = covariates(design.adjust, {name: values[name][rows] for name in design.adjust})
    if units.cluster is not None:
        labels, cluster = np.unique(units.cluster[rows].astype(str), return_inverse=True)
    ids = None if units.id is None else units.id[rows].astype(str)
    treated = units.arm[rows] == treatment
    y = values[metric.outcome][rows]
    return Sample(y, treated, Known(x, levels), ids, cluster, labels, alike, held)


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


def named(frame: nw.DataFrame, name: str) -> nw.Series:
    """A column of the user's table, refused when it is not there or has gaps."""
    if name not in frame.columns:
        allowed, route = tuple(frame.columns), f"data=<the table with a column {name!r}>"
        refuse("unknown_column", field="data", value=name, allowed=allowed, route=route)
    if missing(frame[name]).any():
        _column(np.array([None], dtype=object), name)
    return frame[name]
