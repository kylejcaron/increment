"""The one entry: what was declared and the data go in, a result comes out, or first a summary."""

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import NoReturn

from narwhals.dependencies import is_ibis_table

from incr import _units, compare
from incr.cells import Cell, Needs, Reading
from incr.days import small_days, with_arms
from incr.design import Randomized, Sequential
from incr.errors import refuse
from incr.metrics import Metric, written
from incr.plan import decide, settle
from incr.reading import Summary, open_table, read, schema, summary_of
from incr.result import Result, result_row
from incr.sample_ratio import check_arms
from incr.segments import small_segments
from incr.spec import RELEASE, Spec

PLAIN = ("randomized", "mean", "ratio", "conversion")  # the words the core itself serves
NOT_YET = "this version does not do this yet"


def analyze(  # noqa: PLR0913
    data: object,
    spec: Spec | None = None,
    *,
    metrics: Iterable[Metric] | None = None,
    arm: str | None = None,
    control: object = None,
    unit: str | None = None,
    by: str | None = None,
    exposed: str | None = None,
    date: str | None = None,
    trend: str | None = None,
    design: Randomized | object = None,
    alpha: float | None = None,
    alternative: str | None = None,
    fdr: float | None = None,
    segment_correction: str | None = None,
    segment_fdr: float | None = None,
    sequential: Sequential | None = None,
    previous: Result | None = None,
) -> Result:
    """Compare every arm with control on each metric, and decide if the metrics have roles.

    `data` is a polars, pandas or pyarrow table with one row per unit, or per unit and
    day when `date` names the column of days; a `Summary`; or for a switchback schedule a table of
    its steps or events, which may lie in a warehouse. The keywords are those of `Spec`, whose
    defaults they take: `arm` is the column of arms and `control` the arm the others are compared
    with. A `spec` holds them as one value; what it leaves out may be given.
    """
    spec = _declared(
        data,
        spec,
        metrics=metrics,
        arm=arm,
        control=control,
        unit=unit,
        by=by,
        exposed=exposed,
        date=date,
        trend=trend,
        design=design,
        alpha=alpha,
        alternative=alternative,
        fdr=fdr,
        segment_correction=segment_correction,
        segment_fdr=segment_fdr,
        sequential=sequential,
    )
    _check_served(data, spec, previous)
    own_read = _units.find(spec.design.kind, "read")  # a schedule's table has a shape of its own
    reading = own_read(data, spec, {}) if own_read else read(data, spec, _needs(data, spec))
    cells = [cell for metric in reading.metrics for cell in _cells(reading, metric, spec)]
    rows, sizes = settle(spec, cells), check_arms(reading.arms)
    if reading.dates:
        rows = with_arms(rows, reading, spec)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    return Result(
        rows=tuple(result_row(row, reading.control) for row in rows),
        spec=spec,
        decision=decide(spec, rows, sizes),
        sample_ratio=sizes,
        notes=(
            *reading.notes,
            *(note for cell in cells for note in cell.notes),
            *small_segments(rows),
            *small_days(rows),
        ),
        provenance={"release": RELEASE, "created": now, "source": reading.source},
        backend=reading.backend,
        unfilled=_units.find(spec.design.kind, "unfilled") or (),
    )


def summarize(
    data: object,
    spec: Spec | None = None,
    *,
    by: str | Sequence[str] | None = None,
    **given: object,
) -> Summary:
    """The summary of a table of units, or of units and days: what `analyze` needs once the rows
    are gone.

    It takes `analyze`'s spec or keywords, and in `by` one column or several: the summary then
    serves the analysis without `by` and the one by each of them. The table may be a part of the
    experiment, even one without its control: summaries of different units add up.
    """
    spec = _declared(data, spec, **given)
    if _units.find(spec.design.kind, "read"):
        _not_yet("design", spec.design.kind, "incr.analyze(<the table>, design=<the schedule>)")
    _check_served(data, spec)
    return summary_of(data, spec, by)


def _declared(data: object, spec: Spec | None, **given: object) -> Spec:
    """The spec with the keywords beside it; a summary knows its own metrics."""
    if spec is not None and not isinstance(spec, Spec):
        route = "spec=incr.Spec(...) or each option by its keyword"
        refuse("invalid_option", field="spec", value=spec, route=route)
    spec = (spec or Spec()).adding(**given)
    if isinstance(data, Summary) and spec.metrics is None:
        return spec.adding(metrics=data.metrics)
    return spec


def _unit(spec: Spec, metric: Metric) -> str | None:
    """The word of the unit that estimates a metric: its design's, its kind's, then its
    covariate's; None for the plain comparison.
    """
    words = [spec.design.kind, metric.kind, *(["covariate"] if metric.adjusted else [])]
    return next((word for word in words if word not in PLAIN), None)


def _needs(data: object, spec: Spec) -> dict[str, Needs]:
    """What the units ask the reader to collect, by metric."""
    served = [(metric, _unit(spec, metric)) for metric in spec.metrics or ()]
    asks = [(metric, _units.find(word, "needs")) for metric, word in served if word]
    if not asks:
        return {}
    known = {} if isinstance(data, Summary) else schema(open_table(data))
    return {metric.name: ask(metric, spec, known) for metric, ask in asks if ask}


def _cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """A metric's cells, from the unit that serves it or the plain comparison."""
    word = _unit(spec, metric)
    if word is None:
        return compare.cells(reading, metric)
    return _units.require(word, "cells")(reading, metric, spec)


def _check_served(data: object, spec: Spec, previous: object = None) -> None:
    """Refuse, before any data is read, what no part of this version serves: the one place that does."""
    if previous is not None:
        _not_yet("previous", "a result", "without previous=")
    if _units.find(spec.design.kind, "read"):
        return  # it reads tables of its own, a warehouse's too, and its `check` has judged the rest
    if is_ibis_table(data):
        _not_yet("data", "an Ibis table", "data=<the table in memory, such as .to_polars()>")
    if spec.sequential is not None:
        _not_yet("sequential", spec.sequential, "without sequential=")
    if _served_by_none(spec.design.kind):
        _not_yet("design", spec.design.kind, "design=incr.Randomized(...)")
    for metric in spec.metrics or ():
        if _served_by_none(metric.kind):
            _not_yet("metrics", metric.name, f"without {written(metric)}")
        if metric.prior is not None:
            _not_yet("prior", metric.prior, f"{written(metric)} without prior=")


def _served_by_none(word: str) -> bool:
    return word not in PLAIN and _units.find(word, "cells") is None


def _not_yet(field: str, value: object, route: str) -> NoReturn:
    refuse("unsupported", field=field, value=value, route=route, reason=NOT_YET)
