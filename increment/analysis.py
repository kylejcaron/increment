"""The one entry: what was declared and the data go in, a result comes out, or first a summary."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Never, Unpack

from increment import __version__, _units, compare
from increment.cells import Cell, Needs, Note, Reading, Row
from increment.days import with_arms
from increment.design import Sequential
from increment.errors import refuse
from increment.metrics import Kinded, Metric
from increment.plan import decide, settle
from increment.reading import read, schema, summary_of
from increment.result import Result, result_row
from increment.sample_ratio import check_all, notes_on
from increment.segments import many_segments, skewed_segments, small_groups
from increment.spec import Spec, Unsplit, check_names, now
from increment.summary import Summary

PLAIN = ("randomized", "mean", "ratio", "conversion")  # the words the core itself serves


def analyze(  # noqa: PLR0913
    data: object,
    spec: Spec | None = None,
    *,
    metrics: Iterable[Metric] | None = None,
    arm: str | None = None,
    control: str | float | None = None,
    unit: str | None = None,
    by: str | None = None,
    exposed: str | None = None,
    date: str | None = None,
    trend: str | None = None,
    design: Kinded | None = None,
    alpha: float | None = None,
    alternative: str | None = None,
    fdr: float | None = None,
    segment_correction: str | None = None,
    segment_fdr: float | None = None,
    sequential: Sequential | None = None,
    previous: Result | None = None,
    freeze: str | Sequence[str] = (),
    **others: Never,
) -> Result:
    """Compare every arm with control on each metric, and decide if the metrics have roles.

    `data` is a polars, pandas or pyarrow table with one row per unit, or per unit and
    day when `date` names the column of days, or per unit and ranker with `incr.Interleaved`; a
    `Summary`; or for a switchback schedule a table of its steps or events, which may lie in a
    warehouse. The keywords are those of `Spec`, whose
    defaults they take: `arm` is the column of arms and `control` the arm the others are compared
    with. A `spec` holds them as one value; what it leaves out may be given.

    With `date` a day without a row counts as 0, and a unit without any row is not counted at all:
    give everyone who entered at least one, such as a 0 on the day they did.

    With `sequential` a result is a look, and `previous` is the look before: it carries the plan, so
    no spec or keyword is given beside it but `freeze`, the metrics that keep to its units.
    """
    check_names(others)  # each is one too many
    given = {
        "metrics": metrics,
        "arm": arm,
        "control": control,
        "unit": unit,
        "by": by,
        "exposed": exposed,
        "date": date,
        "trend": trend,
        "design": design,
        "alpha": alpha,
        "alternative": alternative,
        "fdr": fdr,
        "segment_correction": segment_correction,
        "segment_fdr": segment_fdr,
        "sequential": sequential,
    }
    if previous is None and freeze:
        reason = "it keeps metrics to the units an earlier look has read"
        route = "previous=<the look before> or without freeze="
        refuse("missing_option", field="previous", value=None, route=route, reason=reason)
    spec = _declared(data, spec, **given) if previous is None else _planned(previous, spec, **given)
    _check_kinds(spec)
    reading = read(data, spec, needs_of(data, spec))
    sizes = check_all(reading.arms, reading.trigger)
    if spec.sequential is None:
        (rows, notes), state = _rows(reading, spec), None
    else:
        before = None if previous is None else previous.look
        frozen = (freeze,) if isinstance(freeze, str) else tuple(freeze)
        look = _units.require("sequential", "look")
        rows, notes, state, sizes = look(reading, spec, before, frozen, sizes)
    looks = spec.sequential is not None
    notes = _of_findings(rows, notes)
    notes = [*notes, *notes_on(sizes, reading.arms, spec.exposed, looks=looks)]
    return Result(
        rows=tuple(result_row(row, reading.control) for row in rows),
        spec=spec,
        decision=decide(spec, rows, sizes),
        sample_ratio=sizes,
        notes=(
            *reading.notes,
            *notes,
            *skewed_segments(rows, reading.skewness, notes),
            *small_groups(rows),
            *many_segments(rows, spec.by),
        ),
        provenance={
            "release": __version__,
            "created": now(),
            "source": reading.source,
            "plan_saved": spec.saved,
        },
        backend=reading.backend,
        unfilled=_units.find(_lead(spec), "unfilled") or (),
        look=state,
    )


def _of_findings(rows: Sequence[Row], notes: Sequence[Note]) -> list[Note]:
    """The notes on long-term rows, as their findings leave them: a slope that gave one is not said
    to give none, and a change beyond the checked ones is said once for its metric."""
    found = {row.key.metric for row in rows if row.rejected}
    notes = [
        note for note in notes if note.code != "slope_cannot_settle" or note.metric not in found
    ]
    beyond = defaultdict(list)
    for row in rows:
        if row.extra.get("beyond_checked"):
            beyond[row.key.metric].append({"arm": row.key.arm, "segment": row.key.segment})
    message = (
        "this change moved the index further than any checked one did in its direction, so the "
        "interval may be too narrow: check the index on experiments of this size, or wait for the "
        "outcome"
    )
    return notes + [
        Note("beyond_checked", message, metric, details={"rows": marked})
        for metric, marked in beyond.items()
    ]


def _rows(reading: Reading, spec: Spec) -> tuple[list[Row], list[Note]]:
    """The rows of a table that is read once, and the notes on their estimates."""
    of_design = _units.find(spec.design.kind, "cells")
    cells = of_design(reading, None, spec) if of_design else []  # those about no metric
    cells += [cell for metric in reading.metrics for cell in _cells(reading, metric, spec)]
    if reading.dates and reading.segments:
        cells = _by_series(cells, reading)
    rows = settle(spec, cells)
    if reading.dates:
        rows = with_arms(rows, reading, spec)
    notes: list[Note] = []
    for note in (note for cell in cells for note in cell.notes):
        # One about the whole result, such as who is compared, comes from each metric alike.
        if note.metric is not None or note not in notes:
            notes.append(note)
    priors = [metric.prior.kind for metric in spec.metrics if metric.prior is not None]
    for kind in dict.fromkeys([*(metric.kind for metric in spec.metrics), *priors]):
        remarks = _units.find(kind, "remarks")
        notes += remarks(rows) if remarks else []
    notes += compare.adjusted_notes(reading, rows)
    return rows, notes


def _by_series(cells: list[Cell], reading: Reading) -> list[Cell]:
    """Cells made a day at a time, in the order of a frame's keys: each segment's days together."""
    metric = {one.name: at for at, one in enumerate(reading.metrics)}
    segment = {one: at for at, one in enumerate(reading.segments)}
    return sorted(cells, key=lambda c: (metric.get(c.key.metric, -1), segment[c.key.segment]))


def summarize(
    data: object,
    spec: Spec | None = None,
    *,
    by: str | Sequence[str] | None = None,
    **given: Unpack[Unsplit],
) -> Summary:
    """The summary of a table of units, or of units and days: what `analyze` needs once the rows
    are gone.

    It takes `analyze`'s spec or keywords, and in `by` one column or several: the summary then
    serves the analysis without `by` and the one by each of them. The table may be a part of the
    experiment, even one without its control: summaries of different units add up.
    """
    spec = _declared(data, spec, **given)
    _check_kinds(spec)
    return summary_of(data, spec, by, needs_of(data, spec))


def _declared(data: object, spec: Spec | None, **given: object) -> Spec:
    """The spec with the keywords beside it; a summary knows its own metrics."""
    if spec is not None and not isinstance(spec, Spec):
        route = "spec=incr.Spec(...) or each option by its keyword"
        refuse("invalid_option", field="spec", value=spec, route=route)
    spec = (spec or Spec()).adding(**given)
    if isinstance(data, Summary) and spec.metrics is None:
        return spec.adding(metrics=data.metrics)
    return spec


def _planned(previous: Result, spec: Spec | None, **given: object) -> Spec:
    """The plan of the look before, which nothing given beside it may change."""
    if isinstance(previous, Result) and previous.look is None:
        route = "analyze today's table cut to the days of the earlier result, to see why numbers"
        route += " moved, or plan looks with sequential= for the next test"
        reason = "an ordinary result is not continued"
        refuse("invalid_option", field="previous", value=previous, route=route, reason=reason)
    if not isinstance(previous, Result):
        route = "previous=<the result of a call with sequential=, or incr.load(<its file>)>"
        refuse("invalid_option", field="previous", value=previous, route=route)
    for name, value in {"spec": spec, **given}.items():
        if value is not None:
            route, reason = f"without {name}=", "the look before carries the plan"
            refuse("conflicting_option", field=name, value=value, route=route, reason=reason)
    return previous.spec


def _lead(spec: Spec) -> str:
    """The word of the unit that leads: looks do, whatever the design."""
    return spec.design.kind if spec.sequential is None else spec.sequential.kind


def _unit(spec: Spec, metric: Metric) -> str | None:
    """The word of the unit that estimates a metric: the leading one's, its kind's, then its
    covariate's; None for the plain comparison.
    """
    words = [_lead(spec), metric.kind, *(["covariate"] if metric.adjusted else [])]
    return next((word for word in words if word not in PLAIN), None)


def needs_of(data: object, spec: Spec) -> dict[str, Needs]:
    """What the units ask the reader to collect, by metric."""
    served = [(metric, _unit(spec, metric)) for metric in spec.metrics or ()]
    asks = [(metric, _units.find(word, "needs")) for metric, word in served if word]
    asks = [(metric, ask) for metric, ask in asks if ask]
    if not asks:
        return {}
    known = {} if isinstance(data, Summary) else schema(data)
    return {metric.name: ask(metric, spec, known) for metric, ask in asks}


def _cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """A metric's cells, from the unit that serves it or the plain comparison."""
    word = _unit(spec, metric)
    if word is None:
        return compare.cells(reading, metric)
    return _units.require(word, "cells")(reading, metric, spec)


def _check_kinds(spec: Spec) -> None:
    """Refuse, before any data is read, a unit's value given where one of another unit belongs."""
    kind = spec.design.kind
    if kind not in PLAIN and _units.find(kind, "cells") is None:
        route, reason = "design=incr.Randomized(...)", "it is no design"
        refuse("invalid_option", field="design", value=kind, route=route, reason=reason)
    for metric in spec.metrics or ():
        if metric.prior is not None and _units.find(metric.prior.kind, "add") is None:
            route = "prior=<a prior of incr.bayes> or without prior="
            value, reason = metric.prior.kind, "it is no prior"
            refuse("invalid_option", field="prior", value=value, route=route, reason=reason)
