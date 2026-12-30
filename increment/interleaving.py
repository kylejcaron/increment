"""Every user saw two rankers' items in one merged list: each user's two values are compared."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from functools import partial

import numpy as np

from increment.cells import Arms, Cell, Key, Needs, Note, Reading, Row
from increment.columns import open_table, read_numbers
from increment.compare import Estimate, as_float, joint_row, unavailable
from increment.design import label
from increment.errors import refuse
from increment.metrics import Metric
from increment.moments import Moments, centred, covariance, exact_mean, spread
from increment.numerics import root
from increment.spec import Spec

FEW_USERS = 20  # below this many, a t test is noted as an approximation


def read(data: object, spec: Spec, needs: Mapping[str, Needs]) -> Reading:
    """The table of one row per user and ranker, as each metric's two values per user."""
    names = spec.names()
    if names["unit"] is None:
        route, reason = "unit='<the column of user ids>'", "each user's two values are compared"
        refuse("missing_option", field="unit", value=None, route=route, reason=reason)
    frame = open_table(data)
    control = label(names["control"])
    rankers = np.array([label(value) for value in frame[names["arm"]].to_list()])
    (other,) = set(rankers.tolist()) - {control}
    n, found = _lined_up(frame[names["unit"]].to_list(), rankers == control, frame, spec.metrics)
    both, notes = {}, []
    for metric in spec.metrics:
        columns, successes = found[metric.name], None
        if metric.kind == "conversion":
            new, current = columns["treatment"], columns["control"]
            successes = int(current.sum()), int(new.sum())
            differ = int(np.count_nonzero(new != current))
            if differ < FEW_USERS:
                message = (
                    f"the test of {metric.name} rests on the {differ} users whose two values differ: "
                    "so few that intervals can be too narrow and false alarms too frequent"
                )
                notes.append(Note("approximate_t", message, metric=metric.name))
        both[metric.name] = centred(columns), successes
    return Reading(
        metrics=spec.metrics,
        control=control,
        arms=Arms(
            units={control: n, other: n},
            shares={control: 1.0, other: 1.0},
            scheme="independent",
            unchecked="not_counted",
        ),
        moments={},
        backend=str(frame.implementation),
        payload=both,
        notes=tuple(notes),
    )


def _lined_up(
    users: list, of_control: np.ndarray, frame: object, metrics: Sequence[Metric]
) -> tuple[int, dict[str, dict[str, np.ndarray]]]:
    """The users, and each metric's two columns in one order of them; an absent row counts 0."""
    place: dict[object, int] = {}
    at = np.array([place.setdefault(user, len(place)) for user in users])
    found = {}
    for metric in metrics:
        values = read_numbers(frame[metric.columns[0]])
        columns = {"treatment": np.zeros(len(place)), "control": np.zeros(len(place))}
        for column, rows in zip(columns.values(), (~of_control, of_control), strict=True):
            column[at[rows]] = values[rows]
        found[metric.name] = columns
    return len(place), found


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """A metric's one comparison, of the other ranker with control."""
    if metric is None:
        return []
    (other,) = (arm for arm in reading.arms.units if arm != reading.control)
    both, successes = reading.payload[metric.name]
    return [_within(Key(metric.name, other), both, successes=successes)]


def _within(key: Key, both: Moments, *, successes: tuple[int, int] | None = None) -> Cell:
    """The cell of two columns of the same units: the first is treatment's, the second control's."""
    n = both.n
    if n < 2:
        return unavailable(key, "too_few_units")
    t, c = exact_mean(both, 0), exact_mean(both, 1)
    change = t - c
    var_change = spread(both, [(0, Fraction(1)), (1, Fraction(-1))]) / n
    var_base = Fraction(covariance(both, 1, 1)) / n
    cov = (Fraction(covariance(both, 0, 1)) - Fraction(covariance(both, 1, 1))) / n
    if not var_change:  # every unit differs alike: no error to test against, whatever control's is
        var_base = cov = Fraction(0)
    joint = change, c, var_change, var_base, cov
    diff = Estimate(as_float(change), root(var_change) or 0.0, n - 1)
    known = Row(
        key=key,
        method="fieller",
        n_control=n,
        n_treatment=n,
        control=float(c),
        treatment=float(t),
        successes=successes,
    )
    return Cell(key, partial(joint_row, known, joint, float(n - 1), diff, on_diff="paired_t"))
