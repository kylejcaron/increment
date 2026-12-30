"""Every user saw two rankers' items in one merged list: each user's two values are compared."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial
from typing import Any

import narwhals as nw
import numpy as np

from increment.cells import Arms, Cell, Key, Needs, Note, Reading, Row, Test
from increment.columns import absent, missing, open_table, read_labels
from increment.compare import Estimate, as_float, joint_row, unavailable
from increment.design import label
from increment.errors import refuse
from increment.metrics import Metric, written
from increment.moments import Moments, centred, covariance, exact_mean, spread
from increment.numerics import root
from increment.reading import limited, source_of
from increment.spec import Spec
from increment.stored import check_table as check_stored
from increment.stored import name_of
from increment.summary import Summary
from increment.table_checks import as_spelled, check_present_columns, check_table, known_control
from increment.unit_table import UnitTable

FEW_USERS = 20  # below this many, a t test is noted as an approximation
FEW_WORDS = "so few that intervals can be too narrow and false alarms too frequent"
MERGED = (
    "every user saw both arms in one list: an effect says whose items users chose there, "
    "not what a rollout would change"
)


# Keywords of `analyze` that ask for an analysis a merged list does not have.
UNUSED = ("by", "exposed", "date", "trend", "segment_correction", "segment_fdr")
# Options with no estimate in a merged list, and the value each keeps when it is not given.
OPTIONS = {"covariate_missing": "refuse", "prior": None, "days": None, "method": None}


def check(spec: Spec) -> None:
    """Refuse what an interleaved experiment does not combine with, before any data is read."""
    for name in UNUSED:
        value = getattr(spec, name)
        if value is not None:
            reason = "an interleaved experiment is read once, as a whole"
            shown = value if isinstance(value, str | float) else getattr(value, "kind", None)
            refuse("unsupported", field=name, value=shown, route=f"without {name}=", reason=reason)
    for metric in spec.metrics or ():
        _check_metric(metric)


def _check_metric(metric: Metric) -> None:
    call = written(metric)
    if metric.kind not in ("mean", "conversion") or metric.band is not None:
        if metric.kind == "ratio":
            route = f"incr.mean({metric.outcome!r})"
        else:  # the metric's own column may be neither, and an index names its inputs
            route = "incr.mean('<a column of counts>') or incr.conversion('<a yes or no column>')"
        reason = "a merged list compares means and yes or no values"
        refuse("unsupported", field="metrics", value=metric.name, route=route, reason=reason)
    for name, unset in OPTIONS.items():
        if (value := getattr(metric, name)) != unset:
            reason = "a merged list has no estimate with it"
            route, shown = f"{call} without {name}=", getattr(value, "kind", value)
            refuse("unsupported", field=name, value=shown, route=route, reason=reason)
    if metric.covariates:
        reason = "a merged list has no adjustment by a covariate"
        value, route = ", ".join(metric.covariates), f"{call} without covariate="
        refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    for name in ("margin_lift", "margin_diff"):
        if (value := getattr(metric, name)) is not None:
            reason = "the effect inside one merged list is not the effect of a rollout"
            route = f"{call} without {name}="
            if metric.role == "guardrail":  # a guardrail with no margin is refused by the core
                route += " and without role='guardrail'"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    if metric.missing == "skip":
        reason = "a user's two values are compared, so a missing one cannot be left out"
        route = " or ".join(written(metric, f"missing={word!r}") for word in ("zero", "refuse"))
        refuse("unsupported", field="missing", value="skip", route=route, reason=reason)


def sql(data: object, spec: Spec) -> str:
    """The statement that `read` sends for a warehouse table."""
    return str(_stored(data, spec).compile())


def read(data: object, spec: Spec, needs: Mapping[str, Needs]) -> Reading:
    """The table of one row per user and ranker, as each metric's two values per user."""
    names = spec.names()
    unit, arm = _named_unit(spec), names["arm"]
    word = source_of(data)
    if word == "ibis":
        frame = open_table(_stored(data, spec).to_pyarrow())
        source = f"{name_of(data)} ({len(frame)} rows)"
    else:
        if isinstance(data, Summary) or word is not None:
            route = "data=<the table of credit per user and ranker>"
            reason = "it does not hold one row per user and ranker"
            refuse(
                "unsupported", field="data", value=type(data).__name__, route=route, reason=reason
            )
        frame, source = open_table(data), None
        check_present_columns(frame.columns, {"unit": unit, "arm": arm}, (), spec.metrics)
    if (gone := missing(frame[arm])).any():
        route = f"data=<the table without the rows whose {arm!r} is null>"
        refuse(
            "missing_values",
            field="arm",
            value=arm,
            route=route,
            reason="a row names its ranker",
            details={"rows": int(gone.sum())},
        )
    labels = read_labels(frame[arm])
    control = known_control(label(names["control"]), labels, arm)
    if len(labels) < 2:
        route = "data=<the table with the rows of both rankers>"
        refuse(
            "too_few_arms",
            field="arm",
            value=control,
            route=route,
            reason="a ranker has no rows",
            details={"rows": len(frame)},
        )
    if len(labels) > 2:
        route = "data=<a table of two rankers>"
        reason = "a merged list places the items of two rankers"
        refuse("unsupported", field="arm", value=len(labels), route=route, reason=reason)
    (other,) = (text for text in labels if text != control)
    keyed = frame.filter(~absent(frame[unit]))  # a missing id is refused where the rows are checked
    if repeated := len(keyed) - len(keyed.unique(subset=[unit, arm])):
        route = "data=<one row per user and ranker: add a user's rows up for each ranker first>"
        reason = "a user has two rows for one ranker"
        refuse(
            "duplicate_units",
            field="unit",
            value=unit,
            route=route,
            reason=reason,
            details={"repeated_rows": repeated},
        )
    given = spec.design.first_picks
    picks = None if given is None else {as_spelled(t, labels): n for t, n in given.items()}
    if picks is not None and set(picks) != set(labels):  # a spelling two labels share drops one
        lacking = sorted(set(picks) - set(labels)) or sorted(set(labels) - set(picks))
        route = f"first_picks={{{control!r}: <pairs>, {other!r}: <pairs>}}"
        reason = "first_picks names each ranker of the table once, and no other"
        refuse("undeclared_arm", field="first_picks", value=lacking[0], route=route, reason=reason)

    tables = {
        text: check_table(
            frame.filter(nw.col(arm) == value), spec, {}, (), control=None, words=("zero",)
        )
        for text, value in labels.items()
    }
    control_table, other_table = _completed(tables[control], tables[other])
    n = len(control_table.arm)
    both, notes = _metrics(spec.metrics, (control_table, other_table))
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
            *_few_users(n),
            *notes,
        ),
    )


def _named_unit(spec: Spec) -> str:
    """The column of user ids: each user's two values are compared, so it is needed."""
    unit = spec.names()["unit"]
    if unit is None:
        route, reason = "unit='<the column of user ids>'", "each user's two values are compared"
        refuse("missing_option", field="unit", value=None, route=route, reason=reason)
    return unit


def _stored(data: object, spec: Spec) -> Any:
    """The stored table with the columns `read` needs, checked as `read` checks a dataframe."""
    unit, arm = _named_unit(spec), spec.names()["arm"]
    check_stored("data", data)
    check_present_columns(data.columns, {"unit": unit, "arm": arm}, (), spec.metrics)
    columns = [unit, arm, *(c for metric in spec.metrics for c in metric.columns)]
    return data.select(*dict.fromkeys(columns))


def _completed(control: UnitTable, other: UnitTable) -> tuple[UnitTable, UnitTable]:
    """Both rankers' tables over the users of either, in one order. A user with no row for a
    ranker has 0 there, before any limit: a written 0 and an absent row are the same to a limit.
    """
    place: dict[object, int] = {}
    at = {
        role: np.array([place.setdefault(user, len(place)) for user in table.units(None, None).id])
        for role, table in (("control", control), ("treatment", other))
    }
    size = len(place)

    def completed(role: str, table: UnitTable) -> UnitTable:
        numbers = {}
        for name, column in table.numbers.items():
            full = np.zeros(size)
            full[at[role]] = column
            numbers[name] = full
        return replace(table, numbers=numbers, arm=np.zeros(size, dtype=np.int64))

    return completed("control", control), completed("treatment", other)


def _metrics(
    metrics: Sequence[Metric], tables: tuple[UnitTable, UnitTable]
) -> tuple[dict[str, Any], list[Note]]:
    """Each metric's centred columns, successes and users who differ, and the notes on its caps."""
    control_table, other_table = tables
    both: dict[str, Any] = {}
    notes: list[Note] = []
    for metric in metrics:
        columns = {
            "treatment": other_table.values(None, metric)[metric.outcome],
            "control": control_table.values(None, metric)[metric.outcome],
        }
        new, current = columns["treatment"], columns["control"]
        successes, differ = None, None
        if metric.kind == "conversion":
            successes = int(current.sum()), int(new.sum())
            differ = int(np.count_nonzero(new != current))
        sums = [pair for table in tables for pair in table.moments([metric], None).items()]
        if metric.cap is not None or metric.floor is not None:
            notes += limited(metric, sums, clustered=False)
        if metric.kind == "mean" and not (
            _counts(control_table, metric) and _counts(other_table, metric)
        ):
            both[metric.name] = None
        else:
            both[metric.name] = centred(columns), successes, differ
    return both, notes


def _few_users(n: int) -> tuple[Note, ...]:
    """The t tests of the reading are approximations below FEW_USERS users, whatever the metric."""
    if not 2 <= n < FEW_USERS:
        return ()
    return (Note("approximate_t", f"tests are t approximations on {n} users: {FEW_WORDS}"),)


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


def _first_picks_message(picks: Mapping[str, int] | None) -> str:
    if picks is None:
        return (
            "first_picks= was not given, so nothing shows that the merge was fair, and no "
            "verdict can be pass"
        )
    return "the arm sizes are the competing pairs in which each arm's item was placed first"


def _counts(table: UnitTable, metric: Metric) -> bool:
    """Whether a mean's values are whole numbers as given, before any `cap=`."""
    values = table.columns(metric)[metric.outcome]
    return bool(np.all(values == np.floor(values)))


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """A metric's one comparison, of the other ranker with control."""
    if metric is None:
        return []
    (other,) = (arm for arm in reading.arms.units if arm != reading.control)
    found = reading.payload[metric.name]
    if found is None:
        return [unavailable(Key(metric.name, other), "not_a_count")]
    both, successes, differ = found
    return [_within(Key(metric.name, other), both, successes=successes, differ=differ)]


def _within(
    key: Key,
    both: Moments,
    *,
    successes: tuple[int, int] | None = None,
    differ: int | None = None,
) -> Cell:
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
    notes: tuple[Note, ...] = ()
    if var_change and differ is not None and differ < FEW_USERS:  # no spread: nothing to test
        message = (
            f"the test of {key.metric} rests on the {differ} users whose two values "
            f"differ: {FEW_WORDS}"
        )
        notes = (Note("approximate_t", message, key.metric),)
    cut = partial(joint_row, known, joint, float(n - 1), diff, on_diff="paired_t")
    return Cell(key, partial(_tested, cut, spread_in_change=bool(var_change)), notes=notes)


def _tested(cut: Callable[[Test], Row], test: Test, *, spread_in_change: bool) -> Row:
    """The row of `cut`, tested on the difference where it has an error and the lift has none: one
    ranker's values are the same multiple of the other's for every user, 0 included.
    """
    row = cut(test)
    if row.p_value is not None or not spread_in_change:
        return row
    return replace(cut(replace(test, scale="diff")), reason=row.reason)
