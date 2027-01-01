"""Who was exposed, when, and what is measured on them, as tables of a warehouse."""

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from datetime import date, datetime, timedelta
from numbers import Real
from typing import Any, ClassVar

from increment.errors import check_choice, refuse
from increment.spec import Spec
from increment.stored import EXPOSED_DAY, TAKEN_DAY, check_table, name_of
from increment.warehouse.measure import Measure, earlier, plain_occurred, same, same_event
from increment.warehouse.statement import check_column, check_spelling

LATEST = "latest_event"
DAY = EXPOSED_DAY  # a unit's day of exposure, a column that `by=` may name
CONFLICTING = ("refuse", "skip")


def _repeats(step: Measure, trigger: Measure) -> bool:
    """Whether a step counts the trigger's own event from exposure, whatever its window ends."""
    return step.first == 0 and step.follows is None and same_event(step, trigger)


@dataclass(frozen=True, slots=True, eq=False)
class Exposures:
    """A log of exposures, the days it covers and the measures of each unit.

    A unit is enrolled if its first row is from `start` to `end`, both included, and has the arm all
    of its rows up to `end` name. Rows without a unit or a time are ignored. Other columns of the log can be
    named as covariates or in `by=`: a unit has the value of its first row.
    """

    table: object
    _: KW_ONLY
    unit: str  # the column of unit ids, here and in every events table
    arm: str
    exposed: str  # the column of when: a timestamp, read as UTC when it names no zone, or a date
    start: date | str
    end: date | str | None = None  # None: enrolment goes on
    observed_through: date | str | None = None
    # The last day for which the events tables are complete; a unit whose window is not over by then
    # is left out of that metric. A table that stops earlier counts to the day before its last row,
    # and with "latest_event" every table does: its last day may be a part of one
    observation_end: date | str | None = None
    # With "latest_event" only: the last day whose events count, whatever comes later
    measures: Mapping[str, Measure] = field(default_factory=dict)  # name -> measure
    trigger: Measure | None = None
    # `occurred`: only units with such a row at or after exposure count, and from then on
    utc_offset: float = 0.0  # hours the clock that days are counted on is ahead of UTC
    conflicting: str = "refuse"  # units whose rows name two arms or none: one of CONFLICTING

    kind: ClassVar[str] = "exposures"

    def __post_init__(self) -> None:
        check_table("exposures", self.table)
        for role in ("unit", "arm", "exposed"):
            check_column(role, getattr(self, role), self.table)
        check_column("exposed", self.exposed, self.table, "time")
        self._check_days()
        self._check_measures()
        check_choice("conflicting", self.conflicting, CONFLICTING)
        offset = self.utc_offset
        number = isinstance(offset, Real) and not isinstance(offset, bool)
        if not number or not -14 <= offset <= 14 or offset * 60 % 1:
            allowed = "hours from -14 to 14, to the minute"
            route = "utc_offset=<such as -5 or 5.5>"
            code = "out_of_range" if number and not -14 <= offset <= 14 else "invalid_option"
            refuse(code, field="utc_offset", value=offset, allowed=allowed, route=route)

    def __repr__(self) -> str:
        days = f"{self.start} to {self.end}" if self.end else f"from {self.start}"
        parts = [
            f"{name_of(self.table)}: {self.unit}, {self.arm}, {self.exposed}",
            f"{days}, observed through {self.observed_through}",
        ]
        parts += [f"measures: {', '.join(self.measures)}"] if self.measures else []
        parts += [] if self.trigger is None else [f"trigger: {self.trigger!r}"]
        return f"Exposures({'; '.join(parts)})"

    @property
    def declares(self) -> dict[str, str]:
        """The names this data gives, by the words of `Spec`."""
        return {"arm": self.arm, "unit": self.unit, "exposed": self.exposed, "date": "(day)"}

    @property
    def offset(self) -> timedelta:
        return timedelta(minutes=round(self.utc_offset * 60))

    def units(self, spec: Spec | None = None, *, keep: str | Sequence[str] = ()) -> Any:
        """An Ibis table with a row per enrolled unit, to read or to save.

        With the spec of a later `incr.analyze(<the table>, spec, arm=...)` it has the columns that
        analysis needs; without one, every measure. `keep` adds measures, and columns of the log: a
        unit has the value of its first row. The rows of an encouragement say who took up in time,
        so they are read without `uptake_days=`, and only if its spec made them.

        A measure is null for a unit whose window is not over, or whose value is undefined, so an
        analysis of these rows needs `missing="skip"`. A short query first checks for units and
        events that `incr.analyze` would refuse.
        """
        from increment.warehouse.units import unit_table  # it reads this file

        if spec is not None and not isinstance(spec, Spec):
            route = "exposures.units(<an incr.Spec>, keep=['<another column>'])"
            refuse("invalid_option", field="spec", value=spec, route=route)
        return unit_table(self, spec, self._kept(keep))

    def _kept(self, keep: object) -> tuple[str, ...]:
        """The names given in `keep`, each once."""
        names = (keep,) if isinstance(keep, str) else keep
        if not isinstance(names, Sequence):
            route = "keep=['<a measure or a column of the exposures>']"
            refuse("invalid_option", field="keep", value=keep, route=route)
        for name in names:
            measured = name in tuple(self.measures)
            if name in self._own or (measured and name in self.table.columns):
                route = "keep= without it, or the measure under another name"
                reason = "the table of units has another column of that name"
                refuse("conflicting_option", field="keep", value=name, route=route, reason=reason)
            if not measured:
                check_column("keep", name, self.table)
        return tuple(dict.fromkeys(names))

    @property
    def _own(self) -> tuple[str, ...]:
        """The columns every table of units has, or an encouragement's."""
        return (self.unit, self.arm, self.exposed, DAY, TAKEN_DAY)

    def _check_days(self) -> None:
        if self.observed_through is None:
            route = f"observed_through='<YYYY-MM-DD>' or observed_through={LATEST!r}"
            reason = "it is the last day for which the events tables are complete"
            refuse(
                "missing_option", field="observed_through", value=None, route=route, reason=reason
            )
        for name in ("start", "end", "observed_through", "observation_end"):
            value = getattr(self, name)
            if value is not None and not (name == "observed_through" and value == LATEST):
                object.__setattr__(self, name, read_day(name, value))
        if self.observation_end is not None and self.observed_through != LATEST:
            route = "observed_through=<the earlier of the two days> without observation_end="
            refuse(
                "conflicting_option",
                field="observation_end",
                value=self.observation_end,
                route=route,
            )
        limits = [(name, getattr(self, name)) for name in ("end", "observed_through")]
        for name, value in [*limits, ("observation_end", self.observation_end)]:
            least = self.end if name == "observation_end" and self.end else self.start
            if isinstance(value, date) and value < least:
                route, reason = f"{name}=<a day from {least} on>", "no unit could be measured"
                refuse("conflicting_option", field=name, value=value, route=route, reason=reason)

    def _check_measures(self) -> None:
        given = self.measures
        route = "measures={'<name>': incr.measure.total(<events>, '<column>', days=7)}"
        named = isinstance(given, Mapping) and all(isinstance(name, str) for name in given)
        if not named or not all(isinstance(one, Measure) for one in given.values()):
            refuse("invalid_option", field="measures", value=given, route=route)
        object.__setattr__(self, "measures", dict(given))
        check_spelling("measures", (*self._own, *given))
        for name in given:
            if name in self._own:
                reason = "the table of units has another column of that name"
                refuse(
                    "conflicting_option", field="measures", value=name, route=route, reason=reason
                )
        if self.trigger is not None:
            one = self.trigger
            plain = isinstance(one, Measure) and plain_occurred(one)
            if not plain:
                route = "trigger=incr.measure.occurred(<events>) without days=, band= and after="
                refuse("invalid_option", field="trigger", value=one, route=route)
            for name, step in given.items():
                after = step.follows
                if after is not None and _repeats(after, one):
                    listed = next((n for n, other in given.items() if same(other, after)), None)
                    if listed is None:
                        route = f"drop {name!r}'s after=, so it counts from the trigger"
                    else:
                        route = (
                            f"leave {listed!r} out of measures= and the funnel, and {name!r} has "
                            "no after=, so it counts from the trigger"
                        )
                    reason = (
                        f"{name!r} follows the trigger's own event, which counts from the trigger"
                    )
                    refuse(
                        "invalid_option", field="measures", value=name, route=route, reason=reason
                    )
        for name, one in given.items():
            lacking = tuple(
                step
                for step in earlier(one)
                if not any(same(step, other) for other in given.values())
                and not (self.trigger is not None and _repeats(step, self.trigger))
            )
            if lacking:
                route = f"measures={{'<a name>': <each step of details['missing']>, {name!r}: ...}}"
                reason = f"each step that {name!r} follows is a measure of its own"
                details = {"missing": tuple(repr(step) for step in reversed(lacking))}
                refuse(
                    "invalid_option",
                    field="measures",
                    value=name,
                    route=route,
                    reason=reason,
                    details=details,
                )
        mine = self.table[self.unit].type()
        for one in filter(None, [*given.values(), self.trigger]):
            check_column("unit", self.unit, one.events.table)
            theirs = one.events.table[self.unit].type()
            whole = theirs.is_integer() and mine.is_integer()
            if not whole and theirs.copy(nullable=True) != mine.copy(nullable=True):
                route = f"the events table with {self.unit!r} cast to {mine}"
                reason = "units are matched by it"
                details = {"exposures": str(mine), "events": str(theirs)}
                refuse(
                    "invalid_option",
                    field="unit",
                    value=self.unit,
                    route=route,
                    reason=reason,
                    details=details,
                )


def read_day(name: str, value: object) -> date:
    """A day, given as a date or as YYYY-MM-DD."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        found = date.fromisoformat(value)
    except (TypeError, ValueError):
        found = None
    if found is None or found.isoformat() != value:
        route, reason = f"{name}='<YYYY-MM-DD>'", "it is a day on the clock of utc_offset="
        refuse("invalid_option", field=name, value=value, route=route, reason=reason)
    return found
