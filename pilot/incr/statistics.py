"""A statistic of your own: `incr.custom(column, fn)`.

incr picks the units and their values, asks `fn`, and shows its answer beside the other rows. It
concludes nothing from it: an answer at one level can be neither selected with others nor decided on.
Section numbers are those of pilot/features/custom_comparisons/method.md.
"""

import math
from collections.abc import Iterator, Mapping
from dataclasses import replace
from numbers import Real
from typing import NoReturn

import numpy as np

from incr.cells import Cell, Effect, Key, Needs, Reading, Row, Schema
from incr.errors import refuse
from incr.metrics import Metric, written
from incr.spec import Spec

NUMBERS = ("estimate", "p_value", "lower", "upper", "confidence")
ARMS = ("control", "treatment")  # what the statistic is in each arm, where that means something
KEYS = (*NUMBERS, *ARMS, "reason")


def check(spec: Spec) -> None:
    """Refuse what makes a function of independent units no comparison of the arms (§6)."""
    metric = next(metric for metric in spec.metrics if metric.kind == "custom")
    cluster = getattr(spec.design, "cluster", None)
    if spec.design.kind != "randomized":
        field, value, route = "design", spec.design.kind, "design=incr.Randomized()"
        reason = "it compares units assigned at random, one by one"
    elif cluster is not None:
        field, value = "cluster", cluster
        route = f"data=<the table added up by {cluster!r}> with unit={cluster!r}, without cluster="
        reason = "it takes units for independent, and those of one cluster are not"
    elif spec.sequential is not None:
        field, value, route = "sequential", spec.sequential, "without sequential="
        reason = "its p-value holds for one look, at the end"
    else:
        return
    route = f"{route} or without {written(metric)}"
    refuse("unsupported", field=field, value=value, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Every unit's value, and no sums."""
    return Needs(moments=False, values=True)


def cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """A cell per treatment arm, by day, then segment; `fn` is asked here, once for each."""
    arm, segment = reading.units.arm, reading.units.segment
    places = {}  # segment -> arm -> its units
    for label in reading.segments or (None,):
        inside = np.arange(len(arm)) if label is None else np.flatnonzero(segment == label)
        places[label] = {one: inside[arm[inside] == one] for one in reading.arms.units}
    found = []
    for date in reading.dates or (None,):
        values = reading.values(metric, date)[metric.outcome]
        for label, arms in places.items():
            about = Key(metric.name, None, label, date)
            rows = _rows(reading, metric, about, values, arms)
            found += [Cell(row.key, lambda _, row=row: row, family="apart") for row in rows]
    return found


def _rows(
    reading: Reading,
    metric: Metric,
    about: Key,
    values: np.ndarray,
    arms: Mapping[str, np.ndarray],
) -> Iterator[Row]:
    """The rows of one segment and day; `arms` has the places of each arm's units."""
    kept = {arm: units[~np.isnan(values[units])] for arm, units in arms.items()}
    control = reading.control
    asked = [arm for arm in arms if arm != control and len(kept[arm]) and len(kept[control])]
    answers = {}
    if asked and metric.takes == "units":
        answers = _together(reading, metric, about, values, {a: kept[a] for a in (control, *asked)})
    for arm in arms:
        if arm == control:
            continue
        key = about._replace(arm=arm)
        known = Row(
            key=key,
            method="custom",
            scale="own",
            n_control=len(kept[control]),
            n_treatment=len(kept[arm]),
        )
        if arm not in asked:
            empty = arms[arm if len(kept[control]) else control]
            there = len(empty) and about.date is None  # on a day, a unit that does not count yet
            yield replace(known, reason="no_values" if there else "no_units")
            continue
        if metric.takes == "arms":  # copies, so that `fn` may sort or change what it is given
            answers[arm] = _ask(metric, key, values[kept[arm]], values[kept[control]])
        yield _answered(metric, known, answers[arm])


def _together(
    reading: Reading,
    metric: Metric,
    about: Key,
    values: np.ndarray,
    arms: Mapping[str, np.ndarray],
) -> dict[str, object]:
    """The answers for all treatment arms at once; `arms` has the units of each, control first."""
    rows = np.sort(np.concatenate([*arms.values()]))
    units = {"arm": reading.units.arm[rows], "value": values[rows]}
    if reading.units.id is not None:
        units["unit"] = reading.units.id[rows]
    control, *treatments = arms
    answers = _ask(metric, about, units, control)
    if not isinstance(answers, Mapping) or {*answers} != {*treatments}:
        route = "fn=<a function that returns {'<treatment arm>': <its answer>, ...}>"
        reason = "it has to answer for each treatment arm it is given, and for no other"
        _refuse(metric, about, route, reason)
    return dict(answers)


def _ask(metric: Metric, about: Key, *given: object) -> object:
    """What `fn` returns; an error it raises is refused, with that error behind the refusal."""
    try:
        return metric.fn(*given)
    except Exception as error:
        route = "fn=<a function that returns {'reason': '<why>'} where it has no answer>"
        _refuse(metric, about, route, f"it raised {type(error).__name__}")


def _answered(metric: Metric, known: Row, answer: object) -> Row:
    """The row with an answer on it, refused when the answer contradicts itself (§4)."""

    def wrong(reason: str) -> NoReturn:
        names = ", ".join(KEYS)
        _refuse(metric, known.key, f"fn=<a function that returns a dict of {names}>", reason)

    if not isinstance(answer, Mapping):
        wrong("it returned no dict")
    if others := [key for key in answer if key not in KEYS]:
        # A longer dict is no slip of the pen: its keys may be units, which are not printed.
        named = len(answer) <= len(KEYS) and all(isinstance(key, str) for key in others)
        listed = ", ".join(map(repr, others)) if named else f"{len(others)} other keys"
        wrong(f"the dict it returned holds {listed}")
    reason = answer.get("reason")
    if reason is not None and not (isinstance(reason, str) and reason.strip()):
        wrong("the reason has to be text")
    reason = reason and str(reason)  # NumPy's text and numbers become Python's own
    given = {name: answer[name] for name in (*NUMBERS, *ARMS) if answer.get(name) is not None}
    for name, value in given.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            wrong(f"{name} is not a number")
    given = {name: _float(value) for name, value in given.items()}
    if not all(map(math.isfinite, given.values())):
        return replace(known, reason=reason or "not_finite")
    known = replace(known, **{name: given.get(name) for name in ARMS})
    estimate, p_value, lower, upper, confidence = map(given.get, NUMBERS)
    if estimate is None and p_value is None:
        if lower is not None or upper is not None or confidence is not None or reason is None:
            wrong("it holds neither an estimate, nor a p_value, nor only the reason for that")
        return replace(known, reason=reason)
    if p_value is not None and not 0.0 <= p_value <= 1.0:
        wrong("p_value lies outside 0 to 1")
    ends = (lower, upper, confidence)
    if any(end is not None for end in ends):
        if None in ends:
            wrong("lower, upper and confidence come together")
        if not 0.0 < confidence < 1.0:
            wrong("confidence has to lie between 0 and 1, such as 0.95")
        if not lower <= (upper if estimate is None else estimate) <= upper:
            wrong("the estimate lies outside lower to upper, or these are the wrong way round")
    if reason is None and None in (estimate, lower):
        reason = "not_stated"
    own = Effect(estimate, lower=lower, upper=upper, confidence=confidence)
    return replace(known, own=own, p_value=p_value, reason=reason)


def _float(value: Real) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf


def _refuse(metric: Metric, about: Key, route: str, reason: str) -> NoReturn:
    """Refuse what `fn` did, with the row it was asked for."""
    asked = {name: value for name, value in about._asdict().items() if value is not None}
    refuse(
        "unusable_statistic",
        field="fn",
        value=asked.pop("metric"),
        route=route,
        reason=reason,
        details=asked,
    )
