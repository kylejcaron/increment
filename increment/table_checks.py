"""The checks of a table in memory, each fault refused with the way to mend it.

A table is checked whole before anything is summed, in the order of docs/development/methods/plain.md
§7.1, whose section numbers these are.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import NoReturn

import narwhals as nw
import numpy as np

from increment.cells import TAKEN, UPTAKE, Needs
from increment.columns import (
    absent,
    as_labels,
    holds,
    missing,
    numbered,
    open_table,
    places,
    read_labels,
    read_numbers,
)
from increment.days import check as check_days
from increment.days import read_panel
from increment.errors import SHOWN, one_of, refuse
from increment.metrics import Metric, conversion, written
from increment.segments import Split, split
from increment.spec import Spec
from increment.stored import EXPOSED_DAY, TAKEN_DAY
from increment.summary import refuse_summed
from increment.unit_table import UnitTable


def check_table(
    data: object,
    spec: Spec,
    needs: Mapping[str, Needs],
    by: Sequence[str],
    *,
    control: str | None,
    words: tuple[str, ...] = ("zero", "skip"),  # what a missing value may be given, in order
) -> UnitTable:
    """The table, refused at its first fault; without `control` a part of an experiment will do."""
    frame = open_table(data)
    if spec.date is not None:
        check_days(spec)
    names = {role: getattr(spec, role) for role in ("unit", "arm", "exposed", "date")}
    names |= {role: getattr(spec.design, role, None) for role in ("cluster", "uptake")}
    metrics = spec.metrics
    _check_columns(frame, names, by, metrics)
    labels = read_labels(frame[names["arm"]])
    numbers, uptake = {}, None
    if names["uptake"] is not None:
        uptake = conversion(UPTAKE, days=spec.design.uptake_days)
        numbers[UPTAKE] = _taken_up(frame, names["uptake"], spec)
    for metric in metrics:
        for name in metric.columns:
            if name not in metric.measured and holds(frame[name]) == "category":
                if not needs.get(metric.name, Needs()).values:
                    refuse_summed(metric)
            elif name not in numbers:
                # A spec refuses a metric of the unit's or the cluster's column, so this is no id.
                numbers[name] = read_numbers(frame[name], shown=name in metric.measured)
    check_present(frame, names, "unit")
    for name, column in numbers.items():
        if np.isinf(column).any():
            route = f"data=<the table with a number or a null for each infinite {name!r}>"
            _refuse_missing("metrics", name, np.isinf(column), route, "it holds infinite values")
    check_present(frame, names, "arm")
    check_present(frame, names, "date")
    if spec.sequential is not None or spec.date is not None:  # nothing else here uses it
        check_present(frame, names, "exposed")
    if names["unit"] is not None and spec.date is None:
        repeated = len(frame) - frame[names["unit"]].n_unique()
        if repeated:
            route = one_row_each("data=<the table with one row per unit", names["cluster"])
            _refuse_repeated(repeated, route, names["unit"])
    if control is not None:
        known_control(control, known_arms(labels, spec), names["arm"])
    for metric in metrics:
        _check_missing(metric, numbers, frame.columns, words, looks=spec.sequential is not None)
    for metric in metrics:
        if metric.kind == "conversion" and metric.band is None:
            _check_binary(metric, numbers[metric.outcome])
    arm = places(frame[names["arm"]], list(labels.values()))
    cluster = None
    if names["cluster"] is not None:
        check_present(frame, names, "cluster")
        whole = spec.design.kind != "observational"  # units that chose their arm share clusters
        cluster = numbered(frame[names["cluster"]])
        if whole:
            _check_whole(frame, names, cluster, arm)
    splits = {name: split(frame[name], absent(frame[name])) for name in by}
    given = (frame, metrics, names, numbers, tuple(labels), arm, cluster, splits)
    table = UnitTable(*given, uptake=uptake, asked=_asked(frame, needs))
    table = table if spec.date is None else _one_per_unit(table, spec)
    for metric in metrics:
        _check_gaps(table, metric, spec, summed=control is None)
    return table


def _asked(frame: nw.DataFrame, needs: Mapping[str, Needs]) -> dict[str, np.ndarray]:
    """The columns of no metric that units ask for, with their gaps and infinities as they are."""
    columns = dict.fromkeys(name for need in needs.values() for name in need.columns)
    return {
        name: as_labels(frame[name])
        if holds(frame[name]) == "category"
        else read_numbers(frame[name])
        for name in columns
        if name not in (UPTAKE, TAKEN)
    }


def one_row_each(table: str, cluster: object) -> str:
    """The route for a unit with more rows than one; `table` opens it and `>` may close it."""
    end = ">" if "<" in table else ""
    if cluster is None:
        return f"{table}{end} or date='<the column of each row's day>'"
    return f"{table}, its days added up{end}"  # whole clusters have no date=


def _repeats(cell: np.ndarray, cells: int) -> int:
    """The rows beyond the first of each of `cells` possible places."""
    if cells > 4 * len(cell):  # mostly empty: sorting takes less memory than a mark for each
        return int(np.count_nonzero(np.diff(np.sort(cell)) == 0))
    seen = np.zeros(cells, dtype=bool)
    seen[cell] = True
    return len(cell) - int(np.count_nonzero(seen))


def _refuse_repeated(rows: int, route: str, unit: str, *day: str) -> NoReturn:
    """Refuse a unit with more rows than one, or than one a day, with code that finds them."""
    found = f"nw.len().over({', '.join(map(repr, (unit, *day)))}) > 1"
    details = {"repeated_rows": rows, "find": _filtered(found)}
    refuse("duplicate_units", field="unit", value=unit, route=route, details=details)


def _filtered(condition: str) -> str:
    """Code that shows the rows of a table of any library that meet a condition."""
    return f"import narwhals as nw; nw.from_native(data).filter({condition})"


def _one_per_unit(table: UnitTable, spec: Spec) -> UnitTable:
    """A table of unit-days as one of units, each with its days; refused when they do not fit."""
    frame, names, uptake = table.frame, table.names, table.uptake
    own = {c for m in (*table.metrics, *filter(None, [uptake])) for c in m.measured}
    unit = numbered(frame[names["unit"]])
    first = np.full(unit.max(initial=-1) + 1, len(unit), dtype=np.int64)  # each unit's first row
    np.minimum.at(first, unit, np.arange(len(unit)))
    exposed = None if names["exposed"] is None else frame[names["exposed"]]
    panel, enters = read_panel(frame[names["date"]], exposed, unit, first, spec.trend)
    repeated = _repeats(unit * len(panel.labels) + panel.day, len(first) * len(panel.labels))
    if repeated:
        route = "data=<the table with one row per unit and day>"
        _refuse_repeated(repeated, route, names["unit"], names["date"])
    held = [("arm", names["arm"], table.arm), ("exposed", names["exposed"], enters)]
    held += [("by", column, by.place) for column, by in table.splits.items()]
    covariates = [("covariate", name) for metric in table.metrics for name in metric.covariates]
    for role, name in [*covariates, *(("design", name) for name in table.asked)]:
        if name in table.numbers:
            column = np.unique(table.numbers[name], return_inverse=True)[1]
        else:
            column = split(frame[name], absent(frame[name])).place
        held.append((role, name, column))
    for role, column, value in held:
        if value is not None and (value != value[first][unit]).any():
            route = f"data=<the table with the same {column!r} in every row of a unit>"
            refuse("varying_unit", field=role, value=column, route=route)
    return replace(
        table,
        frame=frame[first],
        numbers={name: column[first] for name, column in table.numbers.items()},
        arm=table.arm[first],
        splits={name: Split(by.labels, by.place[first]) for name, by in table.splits.items()},
        panel=panel,
        daily={name: column for name, column in table.numbers.items() if name in own},
        took=None if uptake is None else panel.first(uptake, table.numbers[UPTAKE]),
        asked={name: column[first] for name, column in table.asked.items()},
    )


def check_present_columns(
    columns: Sequence[str],
    names: Mapping[str, str | None],
    by: Sequence[str],
    metrics: Sequence[Metric],
) -> list[tuple[str, str]]:
    """Refuse a column that the table lacks, named by the role that needs it; returns the columns
    that roles name, each with its role.
    """
    named = [(role, column) for role, column in names.items() if column is not None]
    named += [("by", column) for column in by]
    indexed = {c for m in metrics if m.index is not None for c in m.columns}
    for field_name, column in [*named, *(("metrics", c) for m in metrics for c in m.columns)]:
        if column not in columns:
            present, route = tuple(columns), f"{field_name}=<one of the table's columns>"
            if field_name == "metrics" and column in indexed:  # its index names its columns
                route = f"data=<the table with a column {column!r}>"
            refuse("unknown_column", field=field_name, value=column, allowed=present, route=route)
    return named


def _check_columns(
    frame: nw.DataFrame,
    names: Mapping[str, str | None],
    by: Sequence[str],
    metrics: Sequence[Metric],
) -> None:
    """Refuse a column of the wrong kind, or a ratio to itself."""
    for role, column in check_present_columns(frame.columns, names, by, metrics):
        if holds(frame[column]) is None:
            route = f"{role}='<a column of text, numbers or dates>'"
            value = str(frame.schema[column])
            refuse("invalid_option", field=role, value=value, route=route)
    for metric in metrics:
        refuse_itself(metric)


def refuse_itself(metric: Metric) -> None:
    """Refuse a ratio of a column to itself."""
    if metric.denominator == metric.outcome:
        value = metric.outcome
        route = f"incr.ratio({value!r}, '<another column>', ...)"
        reason = "a column over itself is always 1"
        refuse("conflicting_option", field="metrics", value=value, route=route, reason=reason)


def check_present(frame: nw.DataFrame, names: Mapping[str, str | None], role: str) -> None:
    """Refuse a unit without an id, an arm, a first exposure or a cluster."""
    column = names[role]
    if column is not None and (gone := missing(frame[column])).any():
        route = f"data=<the table with a {role} in every row of {column!r}>"
        if role in ("arm", "exposed"):
            route = f"data=<the table without the rows whose {column!r} is null>"
        _refuse_missing(role, column, gone, route)


def known_control(control: str, arms: Iterable[str], column: str | None) -> str:
    """The control as the arms spell it, refused when it is none of them."""
    control, arms = as_spelled(control, arms), tuple(arms)
    if not arms:
        route, reason = "data=<a table with a row for every unit>", "it has no rows"
        refuse("too_few_arms", field="data", value="an empty table", route=route, reason=reason)
    if control not in arms and len(arms) > SHOWN:
        route = "arm='<the column of each unit's arm>' or control=<one of its labels>"
        reason, details = f"none of its labels is {control!r}", {"labels": len(arms)}
        refuse(
            "unknown_control",
            field="arm",
            value=column,
            route=route,
            reason=reason,
            details=details,
        )
    if control not in arms:
        route = one_of("control", arms)
        refuse("unknown_control", field="control", value=control, allowed=arms, route=route)
    return control


def known_arms(labels: Iterable[str], spec: Spec) -> tuple[str, ...]:
    """The arms of the data, and for a plan of looks those declared, whose units may yet come."""
    labels = tuple(labels)
    declared = () if spec.sequential is None else spec.design.allocation
    return tuple(dict.fromkeys([*labels, *(as_spelled(arm, labels) for arm in declared)]))


def as_spelled(name: str, arms: Iterable[str]) -> str:
    """Python's spelling of a truth value as the label of a boolean column (§1.3)."""
    boolean = {*arms} <= {"true", "false"}
    return name.lower() if boolean and name in ("True", "False") else name


def value_routes(
    metric: Metric,
    columns: Collection[str],
    words: tuple[str, ...] = ("zero", "skip"),
    *,
    looks: bool = False,
) -> tuple[str, str | None]:
    """The ways to say what a missing outcome means, and what it is in a table of units."""
    reason = None
    if EXPOSED_DAY in columns:  # `Exposures.units` made it
        words = words[::-1]
        reason = "an empty value there is a unit whose window is not over, or that has no value"
        if looks:
            return "data=<the incr.Exposures that made the table>", reason
    if looks:  # a look refuses missing="skip", as who is left out may depend on the outcome
        later = " at the first look, or data=<the table with 0 for each missing value> later"
        return written(metric, "missing='zero'") + later, reason
    return " or ".join(written(metric, f"missing={word!r}") for word in words), reason


def _check_missing(
    metric: Metric,
    numbers: Mapping[str, np.ndarray],
    columns: Collection[str],
    words: tuple[str, ...],
    *,
    looks: bool,
) -> None:
    """Refuse a missing outcome that the metric has no rule for."""
    for name in metric.measured if metric.missing == "refuse" else ():
        gone = np.isnan(numbers[name])
        if gone.any():
            routes = value_routes(metric, columns, words, looks=looks)
            _refuse_missing("metrics", name, gone, *routes)


def _check_gaps(table: UnitTable, metric: Metric, spec: Spec, *, summed: bool) -> None:
    """Refuse a covariate without a value or a rule for it, for a unit that the metric counts."""
    for name in metric.covariates if metric.covariate_missing == "refuse" else ():
        number = name in table.numbers
        gone = np.isnan(table.numbers[name]) if number else missing(table.frame[name])
        if gone.any():
            gone = gone & ~np.isnan(table.columns(metric)[metric.outcome])
        if gone.any():
            route = gap_routes(metric, spec, category=not number, summed=summed)
            _refuse_missing("covariate", name, gone, route)


def gap_routes(metric: Metric, spec: Spec, *, category: bool, summed: bool = False) -> str:
    """The ways to say what a covariate's gap means that work beside the rest of a call, the one that
    also holds where the arms differ in their gaps first; `summed` if only sums per arm are kept.
    """
    clustered = getattr(spec.design, "cluster", None) is not None
    sums = summed or clustered or spec.design.kind != "randomized"
    words = ("mean", "zero") if sums else ("indicator", "mean")
    if spec.sequential is not None:  # beside `previous` the metrics stay as they were declared
        gaps = " and ".join(metric.covariates)
        route = written(metric, "covariate_missing='zero'")
        return (
            f"{route} at the first look, or data=<the table with 0 for each missing {gaps}> later"
        )
    if category:
        words = ("indicator",)
    return " or ".join(written(metric, f"covariate_missing={word!r}") for word in words)


def _check_binary(metric: Metric, column: np.ndarray) -> None:
    """Refuse a conversion of anything but zeros and ones."""
    wrong = int(np.count_nonzero((column != 0.0) & (column != 1.0) & ~np.isnan(column)))
    if wrong:
        route = f"metrics=[incr.mean({metric.outcome!r})]"
        route += f" or data=<the table with {metric.outcome!r} as 0 and 1>"
        value, details = metric.outcome, {"rows": wrong}
        refuse("not_binary", field="metrics", value=value, route=route, details=details)


def check_uptake_days(spec: Spec) -> None:
    """Refuse `uptake_days` for a table that does not say on which day a unit took up."""
    for role in ("date", "exposed") if spec.design.uptake_days is not None else ():
        if getattr(spec, role) is None:
            route = f"{role}='<column>' or design=incr.Encouragement(...) without uptake_days="
            reason = "uptake_days= counts days from exposure, in a table by unit and day"
            refuse("missing_option", field=role, value=None, route=route, reason=reason)


def refuse_uptake(name: str, wrong: int, empty: int = 0) -> None:
    """Refuse a column of who took up with `empty` rows, or `wrong` ones of neither 0 nor 1."""
    if empty:
        route = f"data=<the table with 0 in {name!r} for each unit that did not take it up>"
        reason, details = "it is empty where it must say 0 or 1", {"empty_rows": empty}
        given = {"value": name, "route": route, "reason": reason, "details": details}
        refuse("missing_values", field="uptake", **given)
    if wrong:
        route = f"data=<the table with 0 or 1 in every row of {name!r}>"
        details = {"rows": wrong}
        refuse("not_binary", field="uptake", value=name, route=route, details=details)


def check_copied(columns: Collection[str], uptake: str) -> bool:
    """Whether `Exposures.units` made a table, refused if it was not made for this uptake: that
    counts from the instant of exposure, as no other measure does.
    """
    if EXPOSED_DAY in columns and TAKEN_DAY not in columns:
        refuse_copy(uptake, "the table of units was made without the spec that names it")
    return EXPOSED_DAY in columns


def refuse_copy(uptake: str, reason: str, rows: int | None = None) -> NoReturn:
    """Refuse a table of units whose column of who took up is another measure."""
    route = "data=exposures.units(<the spec of this analysis>)"
    route += f", or your own table without {EXPOSED_DAY!r}"
    details = None if rows is None else {"rows": rows}
    refuse(
        "conflicting_option",
        field="uptake",
        value=uptake,
        route=route,
        reason=reason,
        details=details,
    )


def _taken_up(frame: nw.DataFrame, name: str, spec: Spec) -> np.ndarray:
    """The column of who took up an encouragement, refused unless 0 or 1 in every row."""
    check_uptake_days(spec)
    found = read_numbers(frame[name], "uptake", shown=True)
    empty = np.isnan(found)
    wrong = (found != 0.0) & (found != 1.0) & ~empty
    refuse_uptake(name, int(np.count_nonzero(wrong)), int(np.count_nonzero(empty)))
    if spec.date is None and check_copied(frame.columns, name):
        apart = int(np.count_nonzero(missing(frame[TAKEN_DAY]) == (found == 1.0)))
        if apart:
            refuse_copy(name, f"it disagrees with {TAKEN_DAY!r}", apart)
    return found


def refuse_split(name: str, count: int, find: str) -> None:
    """Refuse `count` clusters with units in two arms, unnamed, as a cluster may be a person.

    `find` is code that finds their rows. Without `cluster=` the call would run, and its intervals
    be far too narrow, so the route does not offer that.
    """
    route = f"data=<the table with every cluster of {name!r} in one arm>"
    details = {"clusters": count, "find": find}
    refuse("split_cluster", field="cluster", value=name, route=route, details=details)


def _check_whole(frame: nw.DataFrame, names: Mapping, cluster: np.ndarray, arm: np.ndarray) -> None:
    """Refuse clusters with units in more than one arm."""
    home = np.zeros(cluster.max(initial=-1) + 1, dtype=np.int64)
    home[cluster] = arm
    astray = np.flatnonzero(home[cluster] != arm)
    if astray.size:
        name = names["cluster"]
        find = f"nw.col({names['arm']!r}).n_unique().over({name!r}) > 1"
        refuse_split(name, np.unique(cluster[astray]).size, _filtered(find))


def _refuse_missing(
    field_name: str, column: str, rows: np.ndarray, route: str, reason: str | None = None
) -> NoReturn:
    details = {"rows": int(rows.sum())}
    refuse(
        "missing_values",
        field=field_name,
        value=column,
        route=route,
        reason=reason,
        details=details,
    )
