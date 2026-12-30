"""Every user saw two rankers' items in one merged list: each user's two values are compared."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from functools import partial
from typing import Any

import narwhals as nw
import numpy as np

from increment.cells import Arms, Cell, Key, Needs, Note, Reading, Row
from increment.columns import missing, open_table, read_labels
from increment.compare import Estimate, as_float, joint_row, unavailable
from increment.design import label
from increment.errors import refuse
from increment.metrics import Metric
from increment.moments import Moments, centred, covariance, exact_mean, spread
from increment.numerics import root
from increment.reading import limited, source_of
from increment.spec import Spec
from increment.stored import name_of
from increment.summary import Summary
from increment.table_checks import check_table, known_control
from increment.unit_table import UnitTable

FEW_USERS = 20  # below this many, a t test is noted as an approximation
FEW_WORDS = "so few that intervals can be too narrow and false alarms too frequent"
MERGED = (
    "every user saw both arms in one list: an effect says whose items users chose there, "
    "not what a rollout would change"
)


def sql(data: object, spec: Spec) -> str:
    """The statement that `read` sends for a warehouse table."""
    return str(_selected(data, spec).compile())


def read(data: object, spec: Spec, needs: Mapping[str, Needs]) -> Reading:
    """The table of one row per user and ranker, as each metric's two values per user."""
    names = spec.names()
    unit, arm = names["unit"], names["arm"]
    if unit is None:
        route, reason = "unit='<the column of user ids>'", "each user's two values are compared"
        refuse("missing_option", field="unit", value=None, route=route, reason=reason)
    word = source_of(data)
    if isinstance(data, Summary) or (word is not None and word != "ibis"):
        route = "data=<the table of credit per user and ranker>"
        reason = "a summary holds sums per arm, not a row per user and ranker"
        refuse("unsupported", field="data", value=type(data).__name__, route=route, reason=reason)
    if word == "ibis":
        frame = open_table(_selected(data, spec).to_pyarrow())
        source = f"{name_of(data)} ({len(frame)} rows)"
    else:
        frame, source = open_table(data), None
    if missing(frame[arm]).any():
        route = f"data=<the table without the rows whose {arm!r} is null>"
        refuse(
            "missing_values", field="arm", value=arm, route=route, reason="a row names its ranker"
        )
    labels = read_labels(frame[arm])
    control = known_control(label(names["control"]), labels, arm)
    if len(labels) < 2:
        route = "data=<the table with the rows of both rankers>"
        refuse(
            "too_few_arms", field="arm", value=control, route=route, reason="a ranker has no rows"
        )
    if len(labels) > 2:
        route = "data=<a table of two rankers>"
        reason = "a merged list places the items of two rankers"
        refuse("unsupported", field="arm", value=len(labels), route=route, reason=reason)
    (other,) = (text for text in labels if text != control)
    if len(frame.unique(subset=[unit, arm])) < len(frame):
        route = "data=<one row per user and ranker: add a user's rows up for each ranker first>"
        reason = "a user has two rows for one ranker"
        refuse("duplicate_units", field="unit", value=unit, route=route, reason=reason)
    picks = spec.design.first_picks
    if picks is not None and (gone := [text for text in picks if text not in labels]):
        route = f"first_picks={{{control!r}: <pairs>, {other!r}: <pairs>}}"
        reason = "the table has no rows of that ranker"
        refuse("undeclared_arm", field="first_picks", value=gone[0], route=route, reason=reason)

    tables = {
        text: check_table(frame.filter(nw.col(arm) == value), spec, {}, (), control=None)
        for text, value in labels.items()
    }
    control_table, other_table = tables[control], tables[other]
    n, found = _lined_up(control_table, other_table, spec.metrics)
    both, notes = _metrics(spec.metrics, found, (control_table, other_table), n)
    return Reading(
        metrics=spec.metrics,
        control=control,
        arms=_arms(control, other, n, picks),
        moments={},
        backend=None if word == "ibis" else str(frame.implementation),
        source=source,
        payload=both,
        notes=(
            Note("merged_lists", MERGED),
            Note("first_picks", _first_picks_message(picks)),
            *notes,
        ),
    )


def _metrics(
    metrics: Sequence[Metric],
    found: Mapping[str, Mapping[str, np.ndarray]],
    tables: tuple[UnitTable, UnitTable],
    n: int,
) -> tuple[dict[str, Any], list[Note]]:
    """Each metric's centred columns and successes, and the notes on its tests and caps."""
    control_table, other_table = tables
    both: dict[str, Any] = {}
    notes: list[Note] = []
    for metric in metrics:
        columns = found[metric.name]
        new, current = columns["treatment"], columns["control"]
        successes = None
        if metric.kind == "conversion":
            successes = int(current.sum()), int(new.sum())
            differ = int(np.count_nonzero(new != current))
            if differ < FEW_USERS:
                message = (
                    f"the test of {metric.name} rests on the {differ} users whose two values "
                    f"differ: {FEW_WORDS}"
                )
                notes.append(Note("approximate_t", message, metric.name))
        elif n < FEW_USERS:
            message = f"tests are t approximations on {n} users: {FEW_WORDS}"
            notes.append(Note("approximate_t", message, metric.name))
        if metric.cap is not None or metric.floor is not None:
            sums = [
                pair
                for table in (control_table, other_table)
                for pair in table.moments([metric], None).items()
            ]
            notes += limited(metric, sums, clustered=False)
        if metric.kind == "mean" and not (
            _counts(control_table, metric) and _counts(other_table, metric)
        ):
            both[metric.name] = None
        else:
            both[metric.name] = centred(columns), successes
    return both, notes


def _arms(control: str, other: str, n: int, picks: Mapping[str, int] | None) -> Arms:
    """Each ranker's units: all users, or the first-pick counts when they were given."""
    if picks is None:
        return Arms(
            units={control: n, other: n},
            shares={control: 1.0, other: 1.0},
            scheme="independent",
            unchecked="not_counted",
        )
    counts = {control: picks[control], other: picks[other]}
    return Arms(units=counts, shares={control: 1.0, other: 1.0}, scheme="independent")


def _selected(data: Any, spec: Spec) -> Any:
    """The table with the columns `read` needs: the unit, the arm and each metric's."""
    names = spec.names()
    columns = [names["unit"], names["arm"], *(c for metric in spec.metrics for c in metric.columns)]
    return data.select(*dict.fromkeys(columns))


def _first_picks_message(picks: Mapping[str, int] | None) -> str:
    if picks is None:
        return (
            "first_picks= was not given, so nothing shows that the merge was fair and there is "
            "no verdict"
        )
    return "the arm sizes are the competing pairs in which each arm's item was placed first"


def _counts(table: UnitTable, metric: Metric) -> bool:
    """Whether a mean's values are whole numbers as given, before any `cap=`."""
    values = table.columns(metric)[metric.outcome]
    return bool(np.all(values == np.floor(values)))


def _lined_up(
    control: UnitTable, other: UnitTable, metrics: Sequence[Metric]
) -> tuple[int, dict[str, dict[str, np.ndarray]]]:
    """The users of both rankers in one order, and each metric's two columns in it; a user with no
    row for a ranker has 0 there.
    """
    place: dict[object, int] = {}
    at = {}
    for role, table in (("control", control), ("treatment", other)):
        at[role] = np.array(
            [place.setdefault(user, len(place)) for user in table.units(None, None).id]
        )
    found = {}
    for metric in metrics:
        columns = {}
        for role, table in (("treatment", other), ("control", control)):
            column = np.zeros(len(place))
            column[at[role]] = table.values(None, metric)[metric.outcome]
            columns[role] = column
        found[metric.name] = columns
    return len(place), found


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """A metric's one comparison, of the other ranker with control."""
    if metric is None:
        return []
    (other,) = (arm for arm in reading.arms.units if arm != reading.control)
    found = reading.payload[metric.name]
    if found is None:
        return [unavailable(Key(metric.name, other), "not_a_count")]
    both, successes = found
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
