"""The public calls of switchback analysis: analyze, diagnose, draw_schedule, and the Result."""

import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from importlib.util import find_spec
from typing import get_args

import narwhals as nw

from incr.errors import check_choice
from incr.reading import BACKENDS
from incr.switchback import declare, row
from incr.switchback.declare import SwitchbackObservationSchedule, no
from incr.switchback.panel import declared, eager, forecasts, panel
from incr.switchback.schedule import Diagnostic, admit, check_cycles, diagnostic, draw
from incr.switchback.types import DEFAULT, FULL, Panel, Procedure, Row

COLUMNS = {"default": DEFAULT, "full": FULL}
KINDS = {float: nw.Float64, int: nw.Int64, str: nw.String, bool: nw.Boolean}
# The type of each column: the one type its Row field holds besides None.
TYPES = {column.name: KINDS[(get_args(column.type) or [column.type])[0]] for column in fields(Row)}
ROLES = ("unit", "cycle", "period", "group")
PLAN = ("alpha", "alternative", "primary", "secondaries", "guardrails")


@dataclass(frozen=True, slots=True)
class Result:
    """The rows of a switchback analysis: one per metric and treatment arm.

    `advisories` says which references the tests rest on that are approximations: a tuple of
    mappings with "code", "reference" and "message".
    """

    rows: tuple[Row, ...]
    backend: str | None = None
    advisories: tuple[Mapping[str, str], ...] = field(default=(), hash=False)  # mappings: no hash

    def __iter__(self) -> Iterator[Row]:
        """The rows in order."""
        return iter(self.rows)

    def __len__(self) -> int:
        """The number of rows."""
        return len(self.rows)

    def to_dicts(self, detail: str = "default") -> list[dict]:
        """One dictionary per row, keyed by column name; detail is "default" or "full"."""
        check_choice("detail", detail, tuple(COLUMNS))
        return [{name: getattr(made, name) for name in COLUMNS[detail]} for made in self.rows]

    def to_frame(self, detail: str = "default", backend: str | None = None) -> object:
        """A dataframe of the rows, in the analyzed data's library unless a backend is named."""
        rows = self.to_dicts(detail)
        backend = backend or self.backend or next(filter(find_spec, BACKENDS), None)
        check_choice("backend", backend, BACKENDS)
        columns = {name: [made[name] for made in rows] for name in COLUMNS[detail]}
        # pandas holds a null in an integer or boolean column only untyped: those stay as built.
        typed = [
            nw.col(name).cast(TYPES[name])
            for name, values in columns.items()
            if backend != "pandas" or None not in values
        ]
        return nw.from_dict(columns, backend=backend).with_columns(typed).to_native()


def _analysis(given: Mapping[str, object]) -> tuple[Panel, dict[str, Procedure], dict]:
    """The admitted panel of a call's keywords, its procedures and its estimates.

    A drawn schedule supplies an omitted assignment, identification or column name; a
    declaration passed beside it must equal the one it was drawn under. Refusals come in
    today's order: the declarations, the metrics, the references and the plan before any row is
    read; then the data, the roster and the realized schedule; the forecast table; and last the
    estimates, so `diagnose` refuses a number that cannot be held as `analyze` does.
    """
    log, given = given["schedule"], dict(given)
    if log is not None and not isinstance(log, SwitchbackObservationSchedule):
        route = "pass a SwitchbackObservationSchedule, or the schedule draw_schedule returned"
        no("observation_schedule", "schedule", log, "the schedule is not a schedule log", route)
    for name in ("assignment", "identification"):
        drawn = getattr(log, name, None)
        if given[name] is None and drawn is None:
            no(name, name, None, f"the {name} is not declared", "pass it, or a drawn schedule")
        if drawn is not None and given[name] not in (None, drawn):
            reason = f"the {name} differs from the one the schedule was drawn under"
            no("observation_schedule", name, given[name], reason, "omit it, or pass the drawn one")
        given[name] = given[name] or drawn
    declare.declared(given["assignment"], given["identification"])
    drawn = dict(zip(ROLES, getattr(log, "columns", None) or (), strict=False))
    if given["assignment"].sequence.scheme == "bernoulli_window":
        drawn.pop("period", None)  # a window is its own period unless a period column is named
    for name in ROLES:
        given[name] = given[name] or drawn.get(name)
        if given[name] is None and name != "period":
            reason = f"the {name} column is not named"
            no("columns", name, None, reason, f"pass {name}=<column>, or a drawn schedule")
    plan = {name: given.pop(name, None) for name in PLAN}
    plan["alpha"], guards = declare.spelled(plan["alpha"]), plan["guardrails"]
    if isinstance(guards, list | tuple):  # a margin written as text or a decimal is its number
        plan["guardrails"] = [
            {**entry, "margin_abs": declare.spelled(entry["margin_abs"])}
            if isinstance(entry, Mapping) and "margin_abs" in entry
            else entry
            for entry in guards
        ]
    frame, table = given.pop("frame"), given.pop("pre_assignment_forecasts")
    references, metrics = given.pop("contrast_references"), given.pop("metrics")
    eager(frame, "frame")
    early, specs = declared(**given, metrics=metrics, forecasts=table is not None)
    procedures = row.procedures(early, **plan, references=declare.references(references))
    data = panel(frame, specs, **given, on_cycles=lambda cycles: check_cycles(procedures, cycles))
    admit(data, procedures)
    keys = {name: given[name] for name in ("unit", "cycle", "period")}
    data = forecasts(data, table, **keys)
    return data, procedures, row.estimates(data, procedures)


def analyze(  # noqa: PLR0913
    frame: object,
    *,
    unit: str | None = None,
    cycle: str | None = None,
    group: str | None = None,
    period: str | None = None,
    step: str | None = None,
    timestamp: str | None = None,
    assignment: object = None,
    identification: object = None,
    metrics: object,
    contrast_references: Mapping[str, object] | None = None,
    schedule: SwitchbackObservationSchedule | None = None,
    pre_assignment_forecasts: object = None,
    alpha: float | None = None,
    alternative: str | None = None,
    primary: object = None,
    secondaries: object = None,
    guardrails: object = None,
) -> Result:
    """Analyse a switchback panel: one row per metric and treatment arm.

    `frame` holds one row per unit, cycle, period and step (or timestamped events under a
    calendar) with the arm and the outcome columns. A schedule from `draw_schedule` supplies
    the assignment, the identification and the unit, cycle, period and group columns when
    they are omitted. The last five keywords are the plan; with none of them every metric is
    tested two-sided at 0.05.
    """
    rows = row.rows(*_analysis(locals()))
    advisories, notes = row.reliability_notes(rows)
    for note in notes:
        warnings.warn(note, stacklevel=2)
    library = eager(frame, "frame").implementation.name.lower()
    return Result(rows, library if library in BACKENDS else None, advisories)


def diagnose(  # noqa: PLR0913
    frame: object,
    *,
    unit: str | None = None,
    cycle: str | None = None,
    group: str | None = None,
    period: str | None = None,
    step: str | None = None,
    timestamp: str | None = None,
    assignment: object = None,
    identification: object = None,
    metrics: object,
    contrast_references: Mapping[str, object] | None = None,
    schedule: SwitchbackObservationSchedule | None = None,
    pre_assignment_forecasts: object = None,
) -> Diagnostic:
    """The assignment diagnostic of a panel `analyze` would admit: what the schedule realized."""
    return diagnostic(_analysis(locals())[0])


def draw_schedule(
    assignment: object,
    identification: object,
    *,
    units: object,
    cycles: int,
    seed: int,
    unit: str = "unit",
    cycle: str = "cycle",
    period: str = "period",
    group: str = "group",
    complete_event_metrics: object = (),
    backend: str | None = None,
) -> SwitchbackObservationSchedule:
    """Draw the arm of every unit, cycle and period from the seed, as a schedule log.

    The draw depends only on the seed, the roster and the declared design. The log has one row
    per unit, cycle and period under the given column names, then `draw_seed` and
    `draw_procedure`, and on a calendar `period_start` and `period_end`.
    """
    law = declare.law(assignment, identification)
    names, taken = (unit, cycle, period, group), {"draw_seed", "draw_procedure"}
    taken |= {"period_start", "period_end"} if assignment.calendar else set()
    text = all(isinstance(name, str) and name for name in names)
    if not text or len(set(names)) != 4 or taken & set(names):
        reason = f"the four column names must be distinct text other than {sorted(taken)}"
        no("observation_schedule", "columns", names, reason, "rename the columns")
    complete = declare.names(complete_event_metrics, "complete_event_metrics", required=False)
    backend = backend or next(filter(find_spec, BACKENDS), None)
    check_choice("backend", backend, BACKENDS)
    drawn = draw(law, units, cycles, seed)
    cells = [
        (label, c, at, arm)
        for label, by_cycle in zip(drawn.units, drawn.labels, strict=True)
        for c, arms in enumerate(by_cycle)
        for at, arm in enumerate(arms)
    ]
    columns = dict(zip(names, map(list, zip(*cells, strict=True)), strict=True))
    columns |= {
        "draw_seed": [int(seed)] * len(cells),
        "draw_procedure": [drawn.procedure] * len(cells),
    }
    kinds = [nw.String, nw.Int64, nw.Int64, nw.String, nw.Int64, nw.String]
    if assignment.calendar:
        declare.horizon(assignment, cycles)
        span = assignment.calendar.step * assignment.window.steps_per_period
        starts = [
            assignment.calendar.start + span * (c * law.periods + at) for _, c, at, _ in cells
        ]
        columns |= {"period_start": starts, "period_end": [start + span for start in starts]}
        kinds += [nw.Datetime("us", "UTC")] * 2
    log = nw.from_dict(columns, schema=dict(zip(columns, kinds, strict=True)), backend=backend)
    return SwitchbackObservationSchedule(
        assignments=log.to_native(),
        units=drawn.units,
        cycles=cycles,
        complete_event_metrics=complete,
        draw_attempts=drawn.attempts,
        assignment=assignment,
        identification=identification,
        seed=int(seed),
        procedure=drawn.procedure,
        columns=names,
    )
