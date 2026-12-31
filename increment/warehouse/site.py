"""What `incr.sitewide` asks of a warehouse: each arm's sums, and the same totals over the whole site,
in one statement, so that both see the same rows.

Section numbers are those of docs/development/methods/sitewide.md.
"""

import math
from datetime import date
from functools import reduce

import ibis

from increment.cells import Reading
from increment.errors import refuse
from increment.metrics import written
from increment.reading import read
from increment.spec import Spec
from increment.warehouse.api import _Exposed
from increment.warehouse.exposures import Exposures
from increment.warehouse.measure import Measure
from increment.warehouse.statement import local_day
from increment.warehouse.units import UnitSteps, _counts, _fits, as_float, without_nan


def read_site(
    data: Exposures, spec: Spec
) -> tuple[Reading, dict[str, float], tuple[date, date | None]]:
    """The arms, each measure's total over every row of its events, and the first and last day."""
    source = _Site(data, spec, {}, (), ())
    reading = read(source.summary(), spec, {})
    return reading, source.site_totals(), (data.start, source.fact["horizon"])


class _Days(UnitSteps):
    """Units whose outcomes end with the experiment. A trigger says who counts, not from when."""

    def _loaded(self) -> object:
        """The last day that counts is at most `end`, and one for all measures: a ratio needs the
        same days, and so the same units, in both totals. A trigger's table has a last day of its own.
        """
        said, one = self.said, super()._loaded()
        last = [one[f"edge_{self.source(measure)}"] for measure in self.measures.values()]
        last += [] if said.end is None else [ibis.literal(said.end)]
        last = reduce(_earlier, last)
        cut = {f"edge_{self.source(measure)}": last for measure in self.measures.values()}
        if said.trigger is not None:
            cut["watched"] = one[f"edge_{self.source(said.trigger)}"]
        return self.query.step("site_days", one.mutate(horizon=last, **cut))

    def _triggered(self, units: object) -> object:
        """The units whose trigger fired, each from its exposure on (§2.1)."""
        rows = self._rows("trigger", self.said.trigger)
        found = rows.join(units.select("unit", "exposed", "exposed_day", "watched"), "unit")
        day = local_day(found["at"], self.said.offset)
        before = self._before(self.source(self.said.trigger), found, day)
        fired = found.filter(~before, day <= found.watched)
        starts = fired.group_by("unit").aggregate(start=fired.exposed.min())
        return self.query.step("triggered", starts)


def _earlier(one: object, other: object) -> object:
    """The earlier of two days, and none where a table has no day that is over."""
    return ibis.ifelse(one.isnull() | (one < other), one, other)


class _Site(_Exposed):
    """An `Exposures`, with the totals of the whole site beside its units."""

    reader = _Days
    counted_from = "from their exposure on"

    def __init__(self, *given: object) -> None:
        said, spec = given[:2]
        named = (name for metric in spec.metrics for name in metric.measured)
        self.names = tuple(dict.fromkeys(named))
        for metric in spec.metrics:
            for name in metric.measured:
                _check_measure(said, written(metric), name)
        through = said.observed_through
        if said.end is not None and isinstance(through, date) and through < said.end:
            route = f"observed_through='{said.end}' or later, once the events are complete"
            reason = "a total is over the days up to end=, and the events stop before it"
            refuse(
                "conflicting_option",
                field="observed_through",
                value=through,
                route=route,
                reason=reason,
            )
        super().__init__(*given)

    def _facts(self) -> object:
        found = super()._facts()
        for at, name in enumerate(self.names):
            found = found.cross_join(self._of_site(at, self.data.measures[name]))
        return found

    def _of_site(self, at: int, one: Measure) -> object:
        """One row: a measure's total over all rows from `start` on, whoever they belong to (§2.2)."""
        query, table, said = self.query, one.events.table, self.data
        value = ibis.literal(1.0)
        if one.kind == "total":
            held = table[one.column]
            value = as_float(without_nan(held)).coalesce(0.0)
        gap = ibis.literal(False)
        if one.column is not None and one.missing == "refuse":
            gap = _fits(one, table) & without_nan(table[one.column]).isnull()
        day = local_day(query.instant(table[one.events.time]), said.offset)
        rows = table.select(day=day, value=value, counts=_counts(one, table), gap=gap)
        rows = query.step(f"site_{at}_rows", rows).cross_join(
            self.found.loaded.select(edge=f"edge_{self.found.source(one)}")
        )
        inside = (rows.day >= ibis.literal(said.start)) & (rows.day <= rows.edge)
        total = query.total(rows.value, inside & rows.counts).coalesce(0.0)
        gaps = rows.count(where=inside & rows.gap)
        return query.step(f"site_{at}", rows.aggregate(**{f"site_{at}": total, f"lost_{at}": gaps}))

    def site_totals(self) -> dict[str, float]:
        """The totals by measure, refused when a row has no value or no number holds the sum."""
        found = {}
        for at, name in enumerate(self.names):
            one, total = self.data.measures[name], float(self.fact[f"site_{at}"])
            if rows := int(self.fact[f"lost_{at}"] or 0):
                route = f"incr.measure.{one.kind}(..., missing='zero') or missing='skip'"
                reason = "rows of the whole site are added up, also of people never enrolled"
                details = {"column": one.column, "rows": rows}
                refuse(
                    "missing_values",
                    field="measures",
                    value=name,
                    route=route,
                    reason=reason,
                    details=details,
                )
            if not math.isfinite(total):
                route = f"events with finite numbers in {one.column!r}"
                refuse("missing_values", field="measures", value=name, route=route)
            found[name] = total
        return found


def _check_measure(said: Exposures, metric: str, name: str) -> None:
    """Refuse a measure whose values, added over units, are no part of the site's total (§5)."""
    one = said.measures.get(name)
    if one is None:
        reason = "the site's total is read from the events behind a measure"
        allowed, route = tuple(said.measures), f"{metric} of a measure of the exposures"
        refuse(
            "unknown_column",
            field="metrics",
            value=name,
            allowed=allowed,
            route=route,
            reason=reason,
        )
    adds_up = one.kind in ("total", "count") and one.no_rows == "zero"
    if not adds_up or (one.first, one.after, one.pre_days) != (0, None, None):
        kind = one.kind if one.kind in ("total", "count") else "count"
        route = f"incr.measure.{kind}(...) without days=, band=, pre_days= and no_rows="
        reason = "only a sum or a count over all the experiment's days adds up to the site's total"
        refuse("unsupported", field="measures", value=name, route=route, reason=reason)
